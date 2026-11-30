// Compile-time configuration (set via -D flags from conservation.py):
//   WALL, STEPPED, OUTFLOW   the cell kinds, held cells 0
//   TIME, DT, STOP, SPEED, STEPS   the slots of the clock
// Prepended: the law's constants and header (NC, flux, wall, speed).
// Compiled without fused multiply-adds, so every operation rounds as in
// composed array code.

// ----------------------------------- limited faces
// the minmod slope of cell idx, k of n along an axis of stride s; zero at the
// array's edge and next to a wall
__device__ __forceinline__ double slope(const double *u,
                                        const unsigned char *cells, int idx,
                                        int k, int n, int s) {
  if (k == 0 || k == n - 1 ||
      ((cells[idx - s] | cells[idx] | cells[idx + s]) & WALL))
    return 0.0;
  const double a = u[idx] - u[idx - s], b = u[idx + s] - u[idx];
  return a * b > 0 ? copysign(fmin(fabs(a), fabs(b)), a) : 0.0;
}

// the law's flux through the face from cell a, k of n along axis d, to cell
// a + s; a wall side takes the law's wall state
__device__ __forceinline__ void face_flux(double *F, const double *U,
                                          const unsigned char *cells, int a,
                                          int k, int n, int s, int d,
                                          int size) {
  double L[NC], R[NC];
#pragma unroll
  for (int c = 0; c < NC; c++) {
    const double *u = U + c * size;
    L[c] = u[a] + slope(u, cells, a, k, n, s) / 2;
    R[c] = u[a + s] - slope(u, cells, a + s, k + 1, n, s) / 2;
  }
  if (cells[a] & WALL)
    wall(L, R, d);
  if (cells[a + s] & WALL)
    wall(R, L, d);
  flux(F, L, R, d);
}

// the rate of component c of a stepped cell, axis 0 then axis 1
__device__ __forceinline__ double rate(const double *F, int c, int idx, int ny,
                                       int size, double h) {
  const double *Fx = F + c * size, *Fy = F + (NC + c) * size;
  return (Fx[idx - ny] - Fx[idx]) / h + (Fy[idx - 1] - Fy[idx]) / h;
}

// the new state of a stepped cell, into its outflow neighbours as well
__device__ __forceinline__ void store(double *U, const unsigned char *cells,
                                      int idx, int ny, int size, int c,
                                      double v) {
  U[c * size + idx] = v;
  const int nb[4] = {idx - ny, idx + ny, idx - 1, idx + 1};
#pragma unroll
  for (int k = 0; k < 4; k++)
    if (cells[nb[k]] & OUTFLOW)
      U[c * size + nb[k]] = v;
}

#define CELL_OR_RETURN                                                         \
  const int j = blockIdx.x * blockDim.x + threadIdx.x;                         \
  const int i = blockIdx.y * blockDim.y + threadIdx.y;                         \
  if (i >= nx || j >= ny || clock[DT] == 0)                                    \
    return;                                                                    \
  const int idx = i * ny + j, size = nx * ny;

extern "C" {
// ------------------------------------------------------------------------------------
// F[d][c] at cell idx: the flux of component c through its face up axis d,
// for the faces of a stepped cell
__global__ void faces_kernel(const double *__restrict__ U,
                             const unsigned char *__restrict__ cells,
                             double *__restrict__ F,
                             const double *__restrict__ clock, const int nx,
                             const int ny) {
  CELL_OR_RETURN
  double G[NC];
  if (i + 1 < nx && ((cells[idx] | cells[idx + ny]) & STEPPED)) {
    face_flux(G, U, cells, idx, i, nx, ny, 0, size);
#pragma unroll
    for (int c = 0; c < NC; c++)
      F[c * size + idx] = G[c];
  }
  if (j + 1 < ny && ((cells[idx] | cells[idx + 1]) & STEPPED)) {
    face_flux(G, U, cells, idx, j, ny, 1, 1, size);
#pragma unroll
    for (int c = 0; c < NC; c++)
      F[(NC + c) * size + idx] = G[c];
  }
}

// ------------------------------------------------------------------------------------
// the first stage of SSP-RK2, U1 = U + dt r(U)
__global__ void first_kernel(const double *__restrict__ U,
                             double *__restrict__ U1,
                             const double *__restrict__ F,
                             const unsigned char *__restrict__ cells,
                             const double *__restrict__ clock, const double h,
                             const int nx, const int ny) {
  CELL_OR_RETURN
  if (!(cells[idx] & STEPPED))
    return;
  const double dt = clock[DT];
#pragma unroll
  for (int c = 0; c < NC; c++)
    store(U1, cells, idx, ny, size, c,
          U[c * size + idx] + dt * rate(F, c, idx, ny, size, h));
}

// ------------------------------------------------------------------------------------
// the second stage, U = (U + U1 + dt r(U1)) / 2
__global__ void second_kernel(double *__restrict__ U,
                              const double *__restrict__ U1,
                              const double *__restrict__ F,
                              const unsigned char *__restrict__ cells,
                              const double *__restrict__ clock, const double h,
                              const int nx, const int ny) {
  CELL_OR_RETURN
  if (!(cells[idx] & STEPPED))
    return;
  const double dt = clock[DT];
#pragma unroll
  for (int c = 0; c < NC; c++)
    store(U, cells, idx, ny, size, c,
          (U[c * size + idx] + U1[c * size + idx] +
           dt * rate(F, c, idx, ny, size, h)) /
              2);
}

// ------------------------------------------------------------------------------------
// the largest speed of all cells into the clock while t < stop, as the bits of
// a non-negative double (NaN above infinity)
__global__ void speed_kernel(const double *__restrict__ U,
                             double *__restrict__ clock, const int nx,
                             const int ny) {
  if (!(clock[TIME] < clock[STOP]))
    return;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const int size = nx * ny;
  unsigned long long bits = 0;
  if (i < nx && j < ny) {
    double u[NC];
#pragma unroll
    for (int c = 0; c < NC; c++)
      u[c] = U[c * size + i * ny + j];
    bits = __double_as_longlong(speed(u));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    bits = max(bits, __shfl_xor_sync(0xffffffff, bits, o));
  if ((threadIdx.y * blockDim.x + threadIdx.x) % 32 == 0)
    atomicMax(reinterpret_cast<unsigned long long *>(clock + SPEED), bits);
}

// ------------------------------------------------------------------------------------
// one thread: dt = min(cfl h / speed, stop - t) and t + dt while t < stop,
// else dt = 0; the speed reset for the next step
__global__ void clock_kernel(double *__restrict__ clock, const double cfl_h) {
  const double t = clock[TIME];
  if (t < clock[STOP]) {
    const double a = cfl_h / clock[SPEED], rest = clock[STOP] - t;
    const double dt = rest < a ? rest : a;
    clock[DT] = dt;
    clock[TIME] = t + dt;
    clock[STEPS] += 1;
  } else
    clock[DT] = 0;
  clock[SPEED] = 0;
}
}
