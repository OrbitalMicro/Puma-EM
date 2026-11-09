#include "mpi_idle_wait.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <time.h>

namespace {

double clockSeconds(const clockid_t clock_id)
{
  struct timespec value;
  clock_gettime(clock_id, &value);
  return static_cast<double>(value.tv_sec)
      + static_cast<double>(value.tv_nsec) * 1.0e-9;
}

void sleepMicroseconds(const unsigned long long sleep_us)
{
  struct timespec requested;
  requested.tv_sec = static_cast<time_t>(sleep_us / 1000000ULL);
  requested.tv_nsec = static_cast<long>((sleep_us % 1000000ULL) * 1000ULL);
  struct timespec remaining = requested;
  while (nanosleep(&remaining, &remaining) != 0 && errno == EINTR) {}
}

bool parserTests()
{
  unsigned long long value = 99;
  std::string error;
  if (!parseMpiIdleSleepUs(NULL, value, error) || value != 0 || !error.empty())
    return false;
  if (!parseMpiIdleSleepUs("0", value, error) || value != 0) return false;
  if (!parseMpiIdleSleepUs("2500", value, error) || value != 2500) return false;

  const char* invalid[] = {"", "-1", "+1", " 1", "1 ", "1.0", "12x"};
  for (unsigned int index = 0;
       index < sizeof(invalid) / sizeof(invalid[0]);
       ++index) {
    if (parseMpiIdleSleepUs(invalid[index], value, error) || error.empty())
      return false;
  }
  if (parseMpiIdleSleepUs(
          "18446744073709551616", value, error) || error.empty())
    return false;

  unsetenv("PUMA_MPI_IDLE_SLEEP_US");
  if (!readMpiIdleSleepUsEnvironment(value, error) || value != 0) return false;
  setenv("PUMA_MPI_IDLE_SLEEP_US", "17", 1);
  if (!readMpiIdleSleepUsEnvironment(value, error) || value != 17) return false;
  setenv("PUMA_MPI_IDLE_SLEEP_US", "invalid", 1);
  if (readMpiIdleSleepUsEnvironment(value, error) || error.empty()) return false;
  unsetenv("PUMA_MPI_IDLE_SLEEP_US");
  return true;
}

struct WaitMeasurement {
  double wall_seconds;
  double cpu_seconds;
  unsigned long long sleep_count;
  int mpi_error;
};

WaitMeasurement measureWait(
    const int rank,
    const bool idle_wait,
    const unsigned long long delayed_rank_us,
    const unsigned long long idle_sleep_us)
{
  MPI_Barrier(MPI_COMM_WORLD);
  const double wall_start = MPI_Wtime();
  const double cpu_start = clockSeconds(CLOCK_PROCESS_CPUTIME_ID);
  if (rank == 0) sleepMicroseconds(delayed_rank_us);

  unsigned long long sleep_count = 0;
  int mpi_error = MPI_SUCCESS;
  if (idle_wait) {
    mpi_error = waitForPostRhsRanks(
        idle_sleep_us, MPI_COMM_WORLD, &sleep_count);
  }
  else {
    mpi_error = MPI_Barrier(MPI_COMM_WORLD);
  }

  WaitMeasurement measurement;
  measurement.wall_seconds = MPI_Wtime() - wall_start;
  measurement.cpu_seconds =
      clockSeconds(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
  measurement.sleep_count = sleep_count;
  measurement.mpi_error = mpi_error;
  MPI_Barrier(MPI_COMM_WORLD);
  return measurement;
}

}  // namespace

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int local_failure = parserTests() ? 0 : 1;
  if (size != 2) {
    if (rank == 0) std::cerr << "test_mpi_idle_wait requires two ranks" << std::endl;
    local_failure = 1;
  }

  unsigned long long zero_sleep_count = 99;
  if (rank == 0
      && (waitForPostRhsRanks(
              0, MPI_COMM_WORLD, &zero_sleep_count) != MPI_SUCCESS
          || zero_sleep_count != 0)) {
    local_failure = 1;
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const unsigned long long delayed_rank_us = 600000;
  const WaitMeasurement busy =
      measureWait(rank, false, delayed_rank_us, 0);
  const WaitMeasurement idle =
      measureWait(rank, true, delayed_rank_us, 5000);
  if (busy.mpi_error != MPI_SUCCESS || idle.mpi_error != MPI_SUCCESS)
    local_failure = 1;

  const double busy_cpu_send = rank == 1 ? busy.cpu_seconds : 0.0;
  const double idle_cpu_send = rank == 1 ? idle.cpu_seconds : 0.0;
  const double busy_wall_send = rank == 1 ? busy.wall_seconds : 0.0;
  const double idle_wall_send = rank == 1 ? idle.wall_seconds : 0.0;
  const unsigned long long idle_sleeps_send =
      rank == 1 ? idle.sleep_count : 0;
  double busy_waiting_cpu = 0.0;
  double idle_waiting_cpu = 0.0;
  double busy_waiting_wall = 0.0;
  double idle_waiting_wall = 0.0;
  unsigned long long idle_sleeps = 0;
  MPI_Reduce(
      &busy_cpu_send,
      &busy_waiting_cpu, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(
      &idle_cpu_send,
      &idle_waiting_cpu, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(
      &busy_wall_send,
      &busy_waiting_wall, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(
      &idle_wall_send,
      &idle_waiting_wall, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(
      &idle_sleeps_send,
      &idle_sleeps, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    const bool synchronized =
        busy_waiting_wall >= 0.5 && idle_waiting_wall >= 0.5;
    const bool material_cpu_drop =
        busy_waiting_cpu >= 0.1
        && idle_waiting_cpu < busy_waiting_cpu * 0.5;
    if (!synchronized || !material_cpu_drop || idle_sleeps == 0)
      local_failure = 1;
    std::cout << "busy-wait-cpu-seconds=" << busy_waiting_cpu
              << " idle-wait-cpu-seconds=" << idle_waiting_cpu
              << " busy-wait-wall-seconds=" << busy_waiting_wall
              << " idle-wait-wall-seconds=" << idle_waiting_wall
              << " idle-sleeps=" << idle_sleeps << std::endl;
  }

  int global_failure = 0;
  MPI_Allreduce(
      &local_failure, &global_failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global_failure;
}
