#pragma once

namespace twintilt {

inline constexpr double kPi = 3.14159265358979323846;

constexpr double DegToRad(double deg) noexcept { return deg * kPi / 180.0; }

}  // namespace twintilt
