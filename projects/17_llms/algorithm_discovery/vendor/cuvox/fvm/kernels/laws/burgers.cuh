// Burgers' equation u_t + div(e u^2 / 2) = 0 along a direction e >= 0.
// Prepended: EX, EY (e per axis).

#define NC 1

// Godunov's flux of e_d u^2 / 2 through a face normal to axis d
__device__ __forceinline__ void flux(double *F, const double *L,
                                     const double *R, int d) {
  const double l = fmax(L[0], 0.0), r = fmin(R[0], 0.0);
  F[0] = (d ? EY : EX) * fmax(l * l, r * r) / 2;
}

// a wall cell keeps its own state
__device__ __forceinline__ void wall(double *own, const double *inside, int d) {
}

// the sum of the speeds per axis, of the time step
__device__ __forceinline__ double speed(const double *U) {
  return fabs(U[0]) * (EX + EY);
}
