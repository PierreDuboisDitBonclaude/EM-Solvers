#pragma once
#include <cstddef>
#include <cstdint>

// Versioned POD boundary shared by the CPU binding and the CUDA library.
struct SWECurrentRequest {
  int action, limbs, N, ring_batch, workers;
  std::size_t points, rings, modes, wire_count;
  const double *wire, *m;
  const std::int64_t *starts;
};
struct SWECurrentOutput {
  double *geometry, *energy, *q1r, *q1i, *q2r, *q2i;
  double *q1rl, *q1il, *q2rl, *q2il;
  std::int64_t *q1re, *q1ie, *q2re, *q2ie;
  double shift, seconds, preparation_seconds, spectrum_seconds, projection_seconds;
  int workers_used, batch_used;
};
using SWECurrentAccelerated = int (*)(const SWECurrentRequest *, SWECurrentOutput *, char *, int);
