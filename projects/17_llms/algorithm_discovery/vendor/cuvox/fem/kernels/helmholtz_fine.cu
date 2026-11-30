// Compile-time configuration (set via -D flags from multigrid.py):
//   as fine.cu, behind whose helpers it compiles; NF = 2 NFC, the planes (re, im)
//   of the NFC components, plane f = part * NFC + component
//   ROBIN: -i omega r_c u_c, r of every component behind the free bits (robin_of)
//   PML: the stiffness sum_d c L_d K_d of a scalar field, L behind the masses
// Prepended by multigrid.py:
//   KE, KH, KDIAG: K for two uncoupled parts
//   MW: the diagonal voxel mass in the Walsh basis of the corners
//   ME, MDIAG: the voxel mass and its diagonal entry
//   KHD, KDD, KED with PML: K_d in the Walsh basis (diagonal), its diagonal, K_d

#define NFC (NF / 2) // components of the field

// the complex mass of voxel layer t at the thread's voxel, zero beyond the grid
__device__ __forceinline__ float2 voxel_mass(const March<1> &M,
                                             const float2 *mass, const int t) {
  return M.vin && t >= 0 && t < M.L.n[0] - 1 ? mass[t * M.vplane + M.vcolumn]
                                             : make_float2(0.f, 0.f);
}

#ifdef PML
// L_d of voxel layer t at the thread's voxel, zero beyond the grid
__device__ __forceinline__ void voxel_stretch(const March<1> &M,
                                              const float2 *mass, const int t,
                                              float2 (&lam)[NDIM]) {
  const long V = (long)(M.L.n[0] - 1) * M.vplane, e = t * M.vplane + M.vcolumn;
  const bool in = M.vin && t >= 0 && t < M.L.n[0] - 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    lam[d] = in ? pml_of(mass, V)[d * V + e] : make_float2(0.f, 0.f);
}

// `complex_layer` of stretched voxels: per Walsh mode i the complex factor
// c sum_d L_d KHD_d,i of the scalar field's planes (re, im)
__device__ __forceinline__ void pml_layer(Stage &st,
                                          const float (&q)[NHALF][NF],
                                          const float c,
                                          const float2 (&lam)[NDIM],
                                          const float sr, const float si,
                                          float (&s)[NF], float (*se)[32][NF]) {
  float up[NHALF][NF], u[NCORNER][NF], o[NHALF][NF];
  layer_corners(st, q, up, u);
#pragma unroll
  for (int a = 0; a < NHALF; a++) {
    float t[2][NF], m[2][NF];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int i = h * NHALF + a;
      float wr = 0.f, wi = 0.f;
#pragma unroll
      for (int d = 0; d < NDIM; d++) {
        wr += KHD[d * NCORNER + i] * lam[d].x;
        wi += KHD[d * NCORNER + i] * lam[d].y;
      }
      t[h][0] = c * (wr * u[i][0] - wi * u[i][1]);
      t[h][1] = c * (wr * u[i][1] + wi * u[i][0]);
      const float re = u[i][0] + (i == 0 ? NCORNER * st.ref[0] : 0.f);
      const float im = u[i][1] + (i == 0 ? NCORNER * st.ref[1] : 0.f);
      m[h][0] = MW[i] * (sr * re - si * im);
      m[h][1] = MW[i] * (sr * im + si * re);
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      o[a][f] = st.pending[a][f] + t[0][f] + t[1][f] + m[0][f] + m[1][f];
      st.pending[a][f] = t[0][f] - t[1][f] + m[0][f] - m[1][f];
    }
  }
  layer_end(st, q, up, o, s, se);
}
#endif

// `layer` with the mass term sigma = (sr, si), on u plus the u_0 taken out
__device__ __forceinline__ void complex_layer(Stage &st,
                                              const float (&q)[NHALF][NF],
                                              const float c, const float sr,
                                              const float si, float (&s)[NF],
                                              float (*se)[32][NF]) {
  float up[NHALF][NF], u[NCORNER][NF], o[NHALF][NF];
  layer_corners(st, q, up, u);
#pragma unroll
  for (int a = 0; a < NHALF; a++) {
    float t[2][NF] = {}, m[2][NF];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int i = h * NHALF + a;
#pragma unroll
      for (int f = 0; f < NF; f++)
#pragma unroll
        for (int k = 0; k < NCORNER; k++)
#pragma unroll
          for (int r = 0; r < NF; r++) {
            const float w = KH[(NF * i + f) * NEDOF + NF * k + r];
            if (w != 0.f)
              t[h][f] += w * u[k][r];
          }
#pragma unroll
      for (int c = 0; c < NFC; c++) {
        const float re = u[i][c] + (i == 0 ? NCORNER * st.ref[c] : 0.f);
        const float im =
            u[i][NFC + c] + (i == 0 ? NCORNER * st.ref[NFC + c] : 0.f);
        m[h][c] = MW[i] * (sr * re - si * im);
        m[h][NFC + c] = MW[i] * (sr * im + si * re);
      }
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      o[a][f] = st.pending[a][f] + c * (t[0][f] + t[1][f]) + m[0][f] + m[1][f];
      st.pending[a][f] = c * (t[0][f] - t[1][f]) + m[0][f] - m[1][f];
    }
  }
  layer_end(st, q, up, o, s, se);
}

// MODE 0: Y = A X; 1: Y = B - A X; Y must not be X
// MODE 2: Y = X + w D^-1 (B - A X), D^-1 the complex planes DI
template <int MODE>
__device__ __forceinline__ void
march_complex(const float *X, const float *B, float *Y, const float *DI,
              const float w, const coeff_t *coeff, const float2 *mass,
              const u8 *free, LATTICE_ARGS, const float omega2,
              const float beta, const int zc) {
  MARCH_SHARED
  const March<1> M(lattice(n0, n1, n2));
  const int z0 = M.bz * zc, z1 = min(z0 + zc, M.L.n[0]);
  const Vec<float> XV(X);
  Stage st;
  float v[NF], next[NF], q[NHALF][NF]; // loads run a plane ahead
  M.load(XV, z0 - 1, v);
  plane_corners(v, q, sx);
  stage_start(st, q);
  M.load(XV, z0, next);
  float cnext = coefficient_of(coeff, M.stored(z0 - 1, coeff));
  stored_t ahead = M.stored(z0, coeff); // `coefficient_ahead`
  float2 mnext = voxel_mass(M, mass, z0 - 1);
  for (int t = z0 - 1; t < z1; t++) {
    const float c = cnext;
    const float sr = -omega2 * mnext.x,
                si = -omega2 * (mnext.y + beta * mnext.x);
#ifdef PML // the shift times the whole mass: Re m < 0 in stretched corners
    const float srs = sr + omega2 * beta * mnext.y;
#endif
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = next[f];
    M.load(XV, t + 2, next);
    coefficient_ahead(M, coeff, t, cnext, ahead);
    mnext = voxel_mass(M, mass, t + 1);
    float x[NF], s[NF] = {};
    plane_corners(v, q, sx);
#pragma unroll
    for (int f = 0; f < NF; f++)
      x[f] = st.ref[f];
#ifdef PML
    float2 lam[NDIM];
    voxel_stretch(M, mass, t, lam);
    pml_layer(st, q, c, lam, srs, si, s, se);
#else
    complex_layer(st, q, c, sr, si, s, se);
#endif
    if (t < z0 || !M.level(1))
      continue;
    const long n = t * M.plane + M.column;
    const unsigned fr = free[n];
#ifdef ROBIN
#pragma unroll
    for (int c = 0; c < NFC; c++) { // -i omega r x
      const float a = sqrtf(omega2) * robin_of(free, M.L.N)[c * M.L.N + n];
      s[c] += a * x[NFC + c];
      s[NFC + c] -= a * x[c];
    }
#endif
    float y[NF];
#pragma unroll
    for (int f = 0; f < NF; f++)
      y[f] = MODE == 0 ? s[f] : B[f * M.L.N + n] - s[f];
    if (MODE == 2) {
#pragma unroll
      for (int c = 0; c < NFC; c++) {
        const float dr = DI[c * M.L.N + n], di = DI[(NFC + c) * M.L.N + n],
                    r0 = y[c], r1 = y[NFC + c];
        y[c] = x[c] + w * (dr * r0 - di * r1);
        y[NFC + c] = x[NFC + c] + w * (dr * r1 + di * r0);
      }
    }
#pragma unroll
    for (int f = 0; f < NF; f++)
      Y[f * M.L.N + n] = (fr >> (f % NFC)) & 1u ? y[f] : 0.f;
  }
}

extern "C" {
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(32 * MARCH_Y)
    helmholtz_fine_apply_kernel(const float *X, float *Y, const coeff_t *coeff,
                                const float2 *mass, const u8 *free,
                                LATTICE_ARGS, const float omega2,
                                const float beta, const int zc) {
  march_complex<0>(X, nullptr, Y, nullptr, 0.f, coeff, mass, free, n0, n1, n2,
                   omega2, beta, zc);
}
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(32 * MARCH_Y)
    helmholtz_fine_residual_kernel(const float *X, const float *B, float *Y,
                                   const coeff_t *coeff, const float2 *mass,
                                   const u8 *free, LATTICE_ARGS,
                                   const float omega2, const float beta,
                                   const int zc) {
  march_complex<1>(X, B, Y, nullptr, 0.f, coeff, mass, free, n0, n1, n2, omega2,
                   beta, zc);
}
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(32 * MARCH_Y) helmholtz_fine_jacobi_kernel(
    const float *X, const float *B, float *Y, const float *DI, const float w,
    const coeff_t *coeff, const float2 *mass, const u8 *free, LATTICE_ARGS,
    const float omega2, const float beta, const int zc) {
  march_complex<2>(X, B, Y, DI, w, coeff, mass, free, n0, n1, n2, omega2, beta,
                   zc);
}
// ------------------------------------------------------------------------------------
// DI = the complex inverse of the diagonal of A at the free nodes, else 0
__global__ void helmholtz_fine_diagonal_kernel(const coeff_t *coeff,
                                               const float2 *mass,
                                               const u8 *free, float *DI,
                                               LATTICE_ARGS, const float omega2,
                                               const float beta) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  float c[NCORNER], dr = 0.f, di = 0.f;
  corner_coefficients(L, g, coeff, c);
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    long e;
    const bool in = corner_voxel(L, g, a, e);
    const float2 m = in ? mass[e] : make_float2(0.f, 0.f);
    dr += KDIAG * c[a] - MDIAG * omega2 * m.x;
    di -= MDIAG * omega2 * (m.y + beta * m.x);
#ifdef PML
    dr += MDIAG * omega2 * beta * m.y; // the shift times the whole mass
    long V = 1;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      V *= L.n[d] - 1;
#pragma unroll
    for (int d = 0; d < NDIM; d++) { // c sum_d KDD_d (L_d - 1)
      const float2 l = in ? pml_of(mass, V)[d * V + e] : make_float2(1.f, 0.f);
      dr += KDD[d] * c[a] * (l.x - 1.f);
      di += KDD[d] * c[a] * l.y;
    }
#endif
  }
#ifdef ROBIN
#pragma unroll
  for (int c = 0; c < NFC; c++) { // -i omega r of component c
    const float dc = di - sqrtf(omega2) * robin_of(free, L.N)[c * L.N + n];
    const float d2 = dr * dr + dc * dc;
    const bool fr = ((free[n] >> c) & 1u) && d2 > 0.f;
    DI[c * L.N + n] = fr ? dr / d2 : 0.f;
    DI[(NFC + c) * L.N + n] = fr ? -dc / d2 : 0.f;
  }
  return;
#endif
  const float d2 = dr * dr + di * di;
#pragma unroll
  for (int c = 0; c < NFC; c++) {
    const bool fr = ((free[n] >> c) & 1u) && d2 > 0.f;
    DI[c * L.N + n] = fr ? dr / d2 : 0.f;
    DI[(NFC + c) * L.N + n] = fr ? -di / d2 : 0.f;
  }
}
// ------------------------------------------------------------------------------------
// out = (Re L_e^T K_e U_e, Re and Im L_e^T M_e U_e) of the V voxels, planes
__global__ void helmholtz_fine_sensitivity_kernel(const float *U,
                                                  const float *L, float *out,
                                                  LATTICE_ARGS) {
  const Lattice G = lattice(n0, n1, n2);
  long nv = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    nv *= G.n[d] - 1;
  GRID_LOOP(e, nv) {
    long m[NCORNER];
    voxel_nodes(G, e, m);
    float u[NCORNER][NF], l[NCORNER][NF];
#pragma unroll
    for (int a = 0; a < NCORNER; a++)
#pragma unroll
      for (int p = 0; p < NF; p++) {
        u[a][p] = U[p * G.N + m[a]];
        l[a][p] = L[p * G.N + m[a]];
      }
    float k = 0.f, mr = 0.f, mi = 0.f;
#pragma unroll
    for (int a = 0; a < NCORNER; a++)
#pragma unroll
      for (int b = 0; b < NCORNER; b++) {
        const float mab = ME[a * NCORNER + b];
#pragma unroll
        for (int f = 0; f < NFC; f++) {
#pragma unroll
          for (int q = 0; q < NFC; q++) {
            const float kab = KE[(NF * a + f) * NEDOF + NF * b + q];
            const float lr = l[a][f] - l[0][f],
                        li = l[a][NFC + f] - l[0][NFC + f];
            const float ur = u[b][q] - u[0][q],
                        ui = u[b][NFC + q] - u[0][NFC + q];
            k += kab * (lr * ur - li * ui);
          }
          mr += mab * (l[a][f] * u[b][f] - l[a][NFC + f] * u[b][NFC + f]);
          mi += mab * (l[a][f] * u[b][NFC + f] + l[a][NFC + f] * u[b][f]);
        }
      }
    out[e] = k;
    out[nv + e] = mr;
    out[2 * nv + e] = mi;
  }
}
// ------------------------------------------------------------------------------------
#ifdef PML
// out = (Re, Im) L_e^T K_d U_e of the V voxels per axis d, planes 2 d and 2 d + 1
__global__ void helmholtz_fine_axes_kernel(const float *U, const float *L,
                                           float *out, LATTICE_ARGS) {
  const Lattice G = lattice(n0, n1, n2);
  long nv = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    nv *= G.n[d] - 1;
  GRID_LOOP(e, nv) {
    long m[NCORNER];
    voxel_nodes(G, e, m);
    float u[NCORNER][2], l[NCORNER][2];
#pragma unroll
    for (int a = 0; a < NCORNER; a++)
#pragma unroll
      for (int p = 0; p < 2; p++) {
        u[a][p] = U[p * G.N + m[a]];
        l[a][p] = L[p * G.N + m[a]];
      }
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      float zr = 0.f, zi = 0.f;
#pragma unroll
      for (int a = 0; a < NCORNER; a++)
#pragma unroll
        for (int b = 0; b < NCORNER; b++) {
          const float k = KED[(d * NCORNER + a) * NCORNER + b];
          const float lr = l[a][0] - l[0][0], li = l[a][1] - l[0][1];
          const float ur = u[b][0] - u[0][0], ui = u[b][1] - u[0][1];
          zr += k * (lr * ur - li * ui);
          zi += k * (lr * ui + li * ur);
        }
      out[2 * d * nv + e] = zr;
      out[(2 * d + 1) * nv + e] = zi;
    }
  }
}
#endif
}
