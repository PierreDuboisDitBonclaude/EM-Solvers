#pragma once
#include <cstddef>
#include <cstdint>

// Solver-local ABI. Q layout: [family, selected m, n, limb], never all m <= N.
struct SweSparsePrecisionJob {
  int N, modes, limbs, farfield;
  long long points, batch_points;
  const int *m;
  const double *qr, *qi, *geometry, *theta, *phi;
  const long long *qre, *qie;
  double *er, *ei, *hr, *hi, *erc, *eic, *hrc, *hic;
  long long *ere, *eie, *hre, *hie;
  double seconds;
};
using SweSparsePrecisionFunction = int (*)(SweSparsePrecisionJob *, char *, int);
