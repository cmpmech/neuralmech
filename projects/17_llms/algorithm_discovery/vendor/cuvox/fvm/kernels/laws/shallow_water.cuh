// The shallow water equations of (h, hu, hv) on a flat bed, HLLC flux.
// Prepended: GRAVITY.

#define NC 3

// HLLC flux through a face normal to axis d: the states in the frame (h, normal
// momentum, tangential momentum), the flux back in the cell components
__device__ __forceinline__ void flux(double *F, const double *L,
                                     const double *R, int d) {
  const int n = 1 + d, t = 2 - d;
  const double hl = L[0], ul = L[n] / L[0], vl = L[t] / L[0];
  const double hr = R[0], ur = R[n] / R[0], vr = R[t] / R[0];
  const double pl = GRAVITY * (hl * hl) / 2, pr = GRAVITY * (hr * hr) / 2;
  const double cl = sqrt(GRAVITY * hl), cr = sqrt(GRAVITY * hr);
  const double sl = fmin(ul - cl, ur - cr), sr = fmax(ul + cl, ur + cr);
  const double ml = hl * (sl - ul), mr = hr * (sr - ur);
  const double star = (pr - pl + ml * ul - mr * ur) / (ml - mr);

  // the physical flux F of one side, or its star flux F + s (U* - U)
  const bool left = sl >= 0 || star >= 0;
  const double *U = left ? L : R;
  const double h = left ? hl : hr, u = left ? ul : ur, v = left ? vl : vr;
  const double p = left ? pl : pr, s = left ? sl : sr, m = left ? ml : mr;
  double G[NC] = {h * u, h * (u * u) + p, h * u * v};
  if (left ? !(sl >= 0) : sr > 0) {
    const double q = m / (s - star);
    G[0] = G[0] + s * (q - U[0]);
    G[1] = G[1] + s * (q * star - U[n]);
    G[2] = G[2] + s * (q * v - U[t]);
  }
  F[0] = G[0], F[n] = G[1], F[t] = G[2];
}

// the mirror image of the inside state: its normal momentum reversed
__device__ __forceinline__ void wall(double *own, const double *inside, int d) {
  own[0] = inside[0], own[1 + d] = -inside[1 + d], own[2 - d] = inside[2 - d];
}

// |u| + |v| + 2 c, of the time step
__device__ __forceinline__ double speed(const double *U) {
  const double u = U[1] / U[0], v = U[2] / U[0];
  return fabs(u) + fabs(v) + 2 * sqrt(GRAVITY * U[0]);
}
