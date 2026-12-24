#pragma once

// Match the signed FFT bins of the compact projection. At exactly L/2
// the two signs are indistinguishable, so neither is a resolved mode.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool swe_ring_resolves_mode(int m, long long points) {
  const long long order = m < 0 ? -static_cast<long long>(m) : m;
  return 2 * order < points;
}
