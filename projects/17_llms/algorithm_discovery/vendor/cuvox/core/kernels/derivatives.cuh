// A stated derivative against the differences of its function, prepended to
// the derivative checks of coupling.py: f at v and at v + h, v - h; status 0
// within 1e-3 of the central, forward or backward difference, 1 not, 2 where
// anything is not finite

__device__ __forceinline__ int derivative_status(const double at,
                                                 const double up,
                                                 const double down,
                                                 const double d, const double h,
                                                 const double v) {
  if (!(isfinite(at) && isfinite(up) && isfinite(down) && isfinite(d)))
    return 2;
  const double c = (up - down) / (2 * h);
  const double e = fmin(fabs(d - c),
                        fmin(fabs(d - (up - at) / h), fabs(d - (at - down) / h)));
  const double scale = fabs(d) + fabs(c) + fabs(at) / (1 + fabs(v));
  return e <= 1e-3 * scale ? 0 : 1;
}
