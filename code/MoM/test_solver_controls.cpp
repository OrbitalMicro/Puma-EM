#include "solver_controls.h"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>

int main()
{
  const char* name = "PUMA_TEST_TRUE_RESIDUAL_TOL";
  double value = 0.0;
  std::string error;

  unsetenv(name);
  assert(readPositiveEnvironmentDouble(name, 1.0e-5, value, error));
  assert(value == 1.0e-5);
  assert(error.empty());

  setenv(name, "3e-6", 1);
  assert(readPositiveEnvironmentDouble(name, 1.0e-5, value, error));
  assert(value == 3.0e-6);

  const char* invalid_values[] = {
      "", " 3e-6", "3e-6 ", "0", "-1e-5", "nan", "inf", "3e-6x"};
  for (unsigned int index = 0;
       index < sizeof(invalid_values) / sizeof(invalid_values[0]);
       ++index) {
    setenv(name, invalid_values[index], 1);
    assert(!readPositiveEnvironmentDouble(name, 1.0e-5, value, error));
    assert(!error.empty());
  }

  unsetenv(name);
  std::cout << "solver-control tests passed" << std::endl;
  return 0;
}
