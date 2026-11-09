#ifndef MPI_IDLE_WAIT_H
#define MPI_IDLE_WAIT_H

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <time.h>

#include <mpi.h>

inline bool parseMpiIdleSleepUs(
    const char* text,
    unsigned long long& sleep_us,
    std::string& error)
{
  sleep_us = 0;
  error.clear();
  if (text == NULL) return true;
  if (text[0] == '\0') {
    error = "value is empty";
    return false;
  }

  const unsigned long long maximum =
      std::numeric_limits<unsigned long long>::max();
  unsigned long long value = 0;
  for (const char* character = text; *character != '\0'; ++character) {
    if (*character < '0' || *character > '9') {
      error = "value must contain decimal digits only";
      return false;
    }
    const unsigned int digit = static_cast<unsigned int>(*character - '0');
    if (value > (maximum - digit) / 10) {
      error = "value is too large";
      return false;
    }
    value = value * 10 + digit;
  }

  const unsigned long long seconds = value / 1000000ULL;
  if (seconds >
      static_cast<unsigned long long>(std::numeric_limits<time_t>::max())) {
    error = "value exceeds the nanosleep time range";
    return false;
  }
  sleep_us = value;
  return true;
}

inline bool readMpiIdleSleepUsEnvironment(
    unsigned long long& sleep_us,
    std::string& error)
{
  return parseMpiIdleSleepUs(
      std::getenv("PUMA_MPI_IDLE_SLEEP_US"), sleep_us, error);
}

inline int waitForPostRhsRanks(
    const unsigned long long sleep_us,
    MPI_Comm communicator,
    unsigned long long* sleep_count)
{
  if (sleep_count != NULL) *sleep_count = 0;
  if (sleep_us == 0) return MPI_SUCCESS;

  MPI_Request request;
  int mpi_error = MPI_Ibarrier(communicator, &request);
  if (mpi_error != MPI_SUCCESS) return mpi_error;

  const unsigned long long seconds = sleep_us / 1000000ULL;
  const unsigned long long remaining_us = sleep_us % 1000000ULL;
  struct timespec requested;
  requested.tv_sec = static_cast<time_t>(seconds);
  requested.tv_nsec = static_cast<long>(remaining_us * 1000ULL);

  int complete = 0;
  while (!complete) {
    mpi_error = MPI_Test(&request, &complete, MPI_STATUS_IGNORE);
    if (mpi_error != MPI_SUCCESS) return mpi_error;
    if (complete) break;

    struct timespec remaining = requested;
    while (nanosleep(&remaining, &remaining) != 0) {
      if (errno != EINTR) return MPI_ERR_OTHER;
    }
    if (sleep_count != NULL) ++(*sleep_count);
  }
  return MPI_SUCCESS;
}

#endif
