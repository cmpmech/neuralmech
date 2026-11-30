// The Euler equations of an ideal gas, (rho, rho u, rho v, E), HLLC flux.
// Prepended: GAMMA.

#define NC 4

// velocities and pressure of a state, u along the momentum component n
__device__ __forceinline__ void primitives(const double *U, int n, int t,
                                           double &u, double &v, double &p) {
  u = U[n] / U[0], v = U[t] / U[0];
  p = (GAMMA - 1) * (U[3] - U[0] * (u * u + v * v) / 2);
}

// HLLC flux through a face normal to axis d: the states in the frame (rho,
// normal momentum, tangential momentum, E), the flux back in the cell
// components
__device__ __forceinline__ void flux(double *F, const double *L,
                                     const double *R, int d) {
  const int n = 1 + d, t = 2 - d;
  double ul, vl, pl, ur, vr, pr;
  primitives(L, n, t, ul, vl, pl);
  primitives(R, n, t, ur, vr, pr);
  const double rl = L[0], rr = R[0];
  const double cl = sqrt(GAMMA * pl / rl), cr = sqrt(GAMMA * pr / rr);
  const double sl = fmin(ul - cl, ur - cr), sr = fmax(ul + cl, ur + cr);
  const double ml = rl * (sl - ul), mr = rr * (sr - ur);
  const double star = (pr - pl + ml * ul - mr * ur) / (ml - mr);

  // the physical flux F of one side, or its star flux F + s (U* - U)
  const bool left = sl >= 0 || star >= 0;
  const double *U = left ? L : R;
  const double rho = left ? rl : rr, u = left ? ul : ur, v = left ? vl : vr;
  const double p = left ? pl : pr, s = left ? sl : sr, m = left ? ml : mr;
  double G[NC] = {rho * u, rho * (u * u) + p, rho * u * v, (U[3] + p) * u};
  if (left ? !(sl >= 0) : sr > 0) {
    const double q = m / (s - star);
    const double energy = U[3] / rho + (star - u) * (star + p / m);
    G[0] = G[0] + s * (q - U[0]);
    G[1] = G[1] + s * (q * star - U[n]);
    G[2] = G[2] + s * (q * v - U[t]);
    G[3] = G[3] + s * (q * energy - U[3]);
  }
  F[0] = G[0], F[n] = G[1], F[t] = G[2], F[3] = G[3];
}

// the mirror image of the inside state: its normal momentum reversed
__device__ __forceinline__ void wall(double *own, const double *inside, int d) {
  own[0] = inside[0], own[1 + d] = -inside[1 + d], own[2 - d] = inside[2 - d];
  own[3] = inside[3];
}

// |u| + |v| + 2 c, of the time step
__device__ __forceinline__ double speed(const double *U) {
  double u, v, p;
  primitives(U, 1, 2, u, v, p);
  return fabs(u) + fabs(v) + 2 * sqrt(GAMMA * p / U[0]);
}
