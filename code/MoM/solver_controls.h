#ifndef PUMA_SOLVER_CONTROLS_H
#define PUMA_SOLVER_CONTROLS_H

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

inline bool readPositiveEnvironmentDouble(
    const char* name,
    const double default_value,
    double& value,
    std::string& error)
{
  value = default_value;
  error.clear();
  const char* text = std::getenv(name);
  if (text == NULL) return true;
  if (*text == '\0') {
    error = "value is empty";
    return false;
  }
  bool has_digit = false;
  for (const char* character = text; *character != '\0'; ++character) {
    if (std::isspace(static_cast<unsigned char>(*character))) {
      error = "whitespace is not allowed";
      return false;
    }
    if (std::isdigit(static_cast<unsigned char>(*character))) {
      has_digit = true;
      continue;
    }
    if (*character != '+' && *character != '-' && *character != '.' &&
        *character != 'e' && *character != 'E') {
      error = "value contains an invalid character";
      return false;
    }
  }
  if (!has_digit) {
    error = "value must contain a digit";
    return false;
  }
  char* end = NULL;
  errno = 0;
  const double parsed = std::strtod(text, &end);
  if (errno != 0 || end == text || *end != '\0' ||
      !std::isfinite(parsed) || parsed <= 0.0) {
    error = "value must be a finite positive number";
    return false;
  }
  value = parsed;
  return true;
}

#endif
