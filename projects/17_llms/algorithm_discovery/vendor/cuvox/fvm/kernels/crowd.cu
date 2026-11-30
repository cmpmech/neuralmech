// Compile-time configuration: none; double precision, compiled without fused
// multiply-adds, so every operation rounds as in composed array code.

// -------------------------------------- the flux
// the flow rho f(rho) = rho (1 - rho) of a density at or below 1/2 (demand)
// or above (supply)
__device__ __forceinline__ double flow(double r) { return r * (1 - r); }

// Godunov's flux of rho (1 - rho) e from cell a to cell b: the demand of the
// upwind cell capped by the supply of the other, zero through a wall
__device__ __forceinline__ double face_flux(const double *rho, const double *e,
                                            const unsigned char *wall, int a,
                                            int b) {
  const double v = (e[a] + e[b]) / 2 * (!wall[a] && !wall[b] ? 1.0 : 0.0);
  const double F =
      fmax(v, 0.0) * fmin(flow(fmin(rho[a], 0.5)), flow(fmax(rho[b], 0.5)));
  return F +
         fmin(v, 0.0) * fmin(flow(fmin(rho[b], 0.5)), flow(fmax(rho[a], 0.5)));
}

// d rho / dt of a room cell, axis 0 then axis 1
__device__ __forceinline__ double rate(const double *rho, const double *d,
                                       const unsigned char *wall, int idx,
                                       int nx, int ny, double h) {
  const double *d0 = d, *d1 = d + nx * ny;
  return (face_flux(rho, d0, wall, idx - ny, idx) -
          face_flux(rho, d0, wall, idx, idx + ny)) /
             h +
         (face_flux(rho, d1, wall, idx - 1, idx) -
          face_flux(rho, d1, wall, idx, idx + 1)) /
             h;
}

// ------------------------------------- directions
// a component of the descent of phi, from the upwind of its two neighbours
__device__ __forceinline__ double descent(double p, double lower,
                                          double upper) {
  const double step = fmax(p - fmin(lower, upper), 0.0);
  return upper < lower ? step : -step;
}

#define CELL_OR_RETURN                                                         \
  const int j = blockIdx.x * blockDim.x + threadIdx.x;                         \
  const int i = blockIdx.y * blockDim.y + threadIdx.y;                         \
  if (i >= nx || j >= ny)                                                      \
    return;                                                                    \
  const int idx = i * ny + j;

extern "C" {
// ------------------------------------------------------------------------------------
// f = h / max(1 - smooth / weight, least) in the room, infinite elsewhere
__global__ void slowness_kernel(const double *__restrict__ smooth,
                                const double *__restrict__ weight,
                                const unsigned char *__restrict__ room,
                                double *__restrict__ f, const double h,
                                const double least, const int nx,
                                const int ny) {
  CELL_OR_RETURN
  f[idx] = room[idx] ? h / fmax(1 - smooth[idx] / weight[idx], least)
                     : __longlong_as_double(0x7ff0000000000000LL);
}

// ------------------------------------------------------------------------------------
// d (2, nx, ny): the unit descent of phi in the room, the outward normal of
// the edge at the exits, zero elsewhere
__global__ void direction_kernel(const double *__restrict__ phi,
                                 const unsigned char *__restrict__ room,
                                 const unsigned char *__restrict__ exits,
                                 double *__restrict__ d, const int nx,
                                 const int ny) {
  CELL_OR_RETURN
  double g0 = 0.0, g1 = 0.0;
  if (i > 0 && i < nx - 1)
    g0 = descent(phi[idx], phi[idx - ny], phi[idx + ny]);
  if (j > 0 && j < ny - 1)
    g1 = descent(phi[idx], phi[idx - 1], phi[idx + 1]);
  const double norm = hypot(g0, g1);
  const bool on = room[idx] && norm > 0;
  d[idx] = on ? g0 / norm : 0.0;
  d[nx * ny + idx] = on ? g1 / norm : 0.0;
  if (exits[idx]) {
    d[idx] = (i == nx - 1) - (i == 0);
    d[nx * ny + idx] = (j == ny - 1) - (j == 0);
  }
}

// ------------------------------------------------------------------------------------
// the first stage of SSP-RK2, rho1 = rho + dt r(rho)
__global__ void first_kernel(const double *__restrict__ rho,
                             double *__restrict__ rho1,
                             const double *__restrict__ d,
                             const unsigned char *__restrict__ wall,
                             const unsigned char *__restrict__ room,
                             const double dt, const double h, const int nx,
                             const int ny) {
  CELL_OR_RETURN
  if (room[idx])
    rho1[idx] = rho[idx] + dt * rate(rho, d, wall, idx, nx, ny, h);
}

// ------------------------------------------------------------------------------------
// the second stage, rho = (rho + rho1 + dt r(rho1)) / 2
__global__ void second_kernel(double *__restrict__ rho,
                              const double *__restrict__ rho1,
                              const double *__restrict__ d,
                              const unsigned char *__restrict__ wall,
                              const unsigned char *__restrict__ room,
                              const double dt, const double h, const int nx,
                              const int ny) {
  CELL_OR_RETURN
  if (room[idx])
    rho[idx] =
        (rho[idx] + rho1[idx] + dt * rate(rho1, d, wall, idx, nx, ny, h)) / 2;
}

// ------------------------------------------------------------------------------------
// out = d rho / dt in the room, zero elsewhere
__global__ void rate_kernel(const double *__restrict__ rho,
                            const double *__restrict__ d,
                            const unsigned char *__restrict__ wall,
                            const unsigned char *__restrict__ room,
                            double *__restrict__ out, const double h,
                            const int nx, const int ny) {
  CELL_OR_RETURN
  out[idx] = room[idx] ? rate(rho, d, wall, idx, nx, ny, h) : 0.0;
}
}
