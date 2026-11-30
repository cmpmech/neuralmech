// Compile-time configuration (set via -D flags from multigrid.py):
//   NDIM = 2 | 3
//   NF: components per node, a complex vector its NF real planes, then the
//     NF imaginary ones
//   PDEG: element degree, NP = PDEG + 1 Gauss-Lobatto-Legendre nodes per axis
//   LABELS: a byte per voxel, the label of its stiffness
//   PML: the stiffness sum_d c L_d K_d of a scalar field, L behind the masses
// Prepended by multigrid.py:
//   KP: the stiffness of a unit element (NE_DOF x NE_DOF, dof NF node + f)
//   KPD with PML instead: the stiffness per axis d of a scalar field, K_d
//   MP: the mass of a unit element per component (NE x NE, axis 0 slowest)
//   IL: the degree-1 basis at the NP nodes of an axis (NP x 2)
// Behind the helpers of generic.cu (NP, NE, NE_DOF, ColouredVoxel, ...)

#ifdef PML
// L_d of voxel e of the voxel lattice L, behind the voxel masses
__device__ __forceinline__ void element_stretch(const Lattice &L,
                                                const float2 *mass,
                                                const long e,
                                                float2 (&lam)[NDIM]) {
  long V = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    V *= L.n[d] - 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    lam[d] = pml_of(mass, V)[d * V + e];
}

// the entry (r, b) of sum_d L_d K_d
__device__ __forceinline__ float2 stretched(const float2 (&lam)[NDIM],
                                            const int r, const int b) {
  float2 k = make_float2(0.f, 0.f);
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const float kd = KPD[(d * NE_DOF + r) * NE_DOF + b];
    k.x += lam[d].x * kd;
    k.y += lam[d].y * kd;
  }
  return k;
}
#endif

extern "C" {
// ------------------------------------------------------------------------------------
// Y += A X on the voxels of one colour (Y zeroed before), N degree-p nodes
__global__ void
helmholtz_high_apply_kernel(const float *X, float *Y, const coeff_t *coeff,
                            const float2 *mass, const u8 *free, LATTICE_ARGS,
                            const long N, const float omega2, const float beta,
                            const int colour) {
  const Lattice L = lattice(n0, n1, n2);
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x, colour);
  if (!V.in)
    return;
  const float c = voxel_coefficient(coeff, V.e);
  const float2 m = mass[V.e];
#ifdef PML // the shift times the whole mass, and the stretch
  const float sr = -omega2 * (m.x - beta * m.y),
              si = -omega2 * (m.y + beta * m.x);
  float2 lam[NDIM];
  element_stretch(L, mass, V.e, lam);
#else
  const float sr = -omega2 * m.x, si = -omega2 * (m.y + beta * m.x);
#endif
  float u[NE_DOF][2];
#pragma unroll
  for (int a = 0; a < NE; a++) {
    const long n = V.first + element_node(L, a);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      u[NF * a + f][0] = X[f * N + n];
      u[NF * a + f][1] = X[(NF + f) * N + n];
    }
  }
#pragma unroll 1
  for (int a = 0; a < NE; a++) {
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const int r = NF * a + f; // the row
      float k[2] = {0.f, 0.f}, s[2] = {0.f, 0.f};
#pragma unroll
      for (int b = 0; b < NE_DOF; b++) {
#ifdef PML // a scalar field
        const float2 kab = stretched(lam, r, b);
        const float dr = u[b][0] - u[0][0], di = u[b][1] - u[0][1];
        k[0] += kab.x * dr - kab.y * di;
        k[1] += kab.x * di + kab.y * dr;
        s[0] += MP[a * NE + b] * u[b][0];
        s[1] += MP[a * NE + b] * u[b][1];
#else
        const float kab = KP[r * NE_DOF + b], mab = MP[a * NE + b / NF];
#pragma unroll
        for (int p = 0; p < 2; p++) {
          // difference form: K 1 = 0 per component
          k[p] += kab * (u[b][p] - u[b % NF][p]);
          if (b % NF == f) // the mass couples a component with itself
            s[p] += mab * u[b][p];
        }
#endif
      }
      const long n = V.first + element_node(L, a);
      if ((free[n] >> f) & 1u) {
        Y[f * N + n] += c * k[0] + sr * s[0] - si * s[1];
        Y[(NF + f) * N + n] += c * k[1] + sr * s[1] + si * s[0];
      }
    }
  }
}
// ------------------------------------------------------------------------------------
// D += the diagonal of A on the voxels of one colour (D zeroed before)
__global__ void
helmholtz_high_diagonal_kernel(const coeff_t *coeff, const float2 *mass,
                               const u8 *free, float *D, LATTICE_ARGS,
                               const long N, const float omega2,
                               const float beta, const int colour) {
  const Lattice L = lattice(n0, n1, n2);
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x, colour);
  if (!V.in)
    return;
  const float c = voxel_coefficient(coeff, V.e);
  const float2 m = mass[V.e];
#ifdef PML // the shift times the whole mass, and the stretch
  const float sr = -omega2 * (m.x - beta * m.y),
              si = -omega2 * (m.y + beta * m.x);
  float2 lam[NDIM];
  element_stretch(L, mass, V.e, lam);
#else
  const float sr = -omega2 * m.x, si = -omega2 * (m.y + beta * m.x);
#endif
#pragma unroll 1
  for (int a = 0; a < NE; a++) {
    const long n = V.first + element_node(L, a);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const int r = NF * a + f;
      if ((free[n] >> f) & 1u) {
#ifdef PML
        const float2 k = stretched(lam, r, r);
        D[f * N + n] += c * k.x + sr * MP[a * NE + a];
        D[(NF + f) * N + n] += c * k.y + si * MP[a * NE + a];
#else
        D[f * N + n] += c * KP[r * NE_DOF + r] + sr * MP[a * NE + a];
        D[(NF + f) * N + n] += si * MP[a * NE + a];
#endif
      }
    }
  }
}
// ------------------------------------------------------------------------------------
// free bit f of an unfixed component f at the nodes of a solid voxel
__global__ void helmholtz_high_free_kernel(const coeff_t *coeff, u8 *free,
                                           LATTICE_ARGS, const int colour) {
  const Lattice L = lattice(n0, n1, n2);
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x, colour);
  if (!V.in || !(voxel_coefficient(coeff, V.e) > 0.f))
    return;
#pragma unroll 1
  for (int a = 0; a < NE; a++) {
    const long n = V.first + element_node(L, a);
#pragma unroll
    for (int f = 0; f < NF; f++)
      if (!((free[n] >> (4 + f)) & 1u))
        free[n] |= 1u << f;
  }
}
// ------------------------------------------------------------------------------------
// X += I Xc from the voxel corners (L) to the degree-p nodes, a thread each
__global__ void helmholtz_high_prolong_kernel(const float *Xc, float *X,
                                              const u8 *free, LATTICE_ARGS,
                                              const long N) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || !(free[n] & ((1u << NF) - 1u)))
    return;
  int g[NDIM], e[NDIM], t[NDIM];
  long r = n;
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    const int m = PDEG * (L.n[d] - 1) + 1;
    g[d] = r % m;
    r /= m;
    e[d] = min(g[d] / PDEG, L.n[d] - 2);
    t[d] = g[d] - PDEG * e[d];
  }
  float s[NF][2] = {};
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    float w = 1.f;
    long m = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      w *= IL[2 * t[d] + cbit(a, d)];
      m = m * L.n[d] + e[d] + cbit(a, d);
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      s[f][0] += w * Xc[f * L.N + m];
      s[f][1] += w * Xc[(NF + f) * L.N + m];
    }
  }
#pragma unroll
  for (int f = 0; f < NF; f++)
    if ((free[n] >> f) & 1u) {
      X[f * N + n] += s[f][0];
      X[(NF + f) * N + n] += s[f][1];
    }
}
// ------------------------------------------------------------------------------------
// Bc = I^T R from the degree-p nodes to the voxel corners (free bits cfree)
__global__ void helmholtz_high_restrict_kernel(const float *R, float *Bc,
                                               const u8 *cfree, LATTICE_ARGS,
                                               const long N) {
  const Lattice L = lattice(n0, n1, n2);
  const long nc = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= L.N)
    return;
  int G[NDIM];
  L.coords(nc, G);
  float s[NF][2] = {};
  const unsigned fr = cfree[nc];
  if (fr & ((1u << NF) - 1u)) {
    // the fine nodes PDEG G + t, |t| < PDEG per axis, weight prod IL
    int t[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      t[d] = -PDEG + 1;
    while (true) {
      float w = 1.f;
      long m = 0;
      bool in = true;
#pragma unroll
      for (int d = 0; d < NDIM; d++) {
        const int g = PDEG * G[d] + t[d];
        const int cells = PDEG * (L.n[d] - 1);
        in = in && g >= 0 && g <= cells;
        // t >= 0: corner 0 of voxel G, local node t; t < 0: corner 1 of G - 1
        w *= t[d] >= 0 ? IL[2 * t[d]] : IL[2 * (t[d] + PDEG) + 1];
        m = m * (cells + 1) + g;
      }
      if (in)
#pragma unroll
        for (int f = 0; f < NF; f++) {
          s[f][0] += w * R[f * N + m];
          s[f][1] += w * R[(NF + f) * N + m];
        }
      int d = NDIM - 1; // the next t, last axis fastest
      while (d >= 0 && t[d] == PDEG - 1) {
        t[d] = -PDEG + 1;
        d--;
      }
      if (d < 0)
        break;
      t[d]++;
    }
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const bool on = (fr >> f) & 1u;
    Bc[f * L.N + nc] = on ? s[f][0] : 0.f;
    Bc[(NF + f) * L.N + nc] = on ? s[f][1] : 0.f;
  }
}
// ------------------------------------------------------------------------------------
// helmholtz_fine_sensitivity for degree-p elements, a thread per voxel
__global__ void helmholtz_high_sensitivity_kernel(const float *U,
                                                  const float *L, float *out,
                                                  LATTICE_ARGS, const long N) {
  const Lattice C = lattice(n0, n1, n2);
  long nv = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    nv *= C.n[d] - 1;
  GRID_LOOP(e, nv) {
    long r = e, first = 0, stride = 1;
#pragma unroll
    for (int d = NDIM - 1; d >= 0; d--) {
      first += PDEG * (r % (C.n[d] - 1)) * stride;
      r /= C.n[d] - 1;
      stride *= PDEG * (C.n[d] - 1) + 1;
    }
    float u[NE_DOF][2], l[NE_DOF][2];
#pragma unroll
    for (int a = 0; a < NE; a++) {
      const long n = first + element_node(C, a);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        u[NF * a + f][0] = U[f * N + n];
        u[NF * a + f][1] = U[(NF + f) * N + n];
        l[NF * a + f][0] = L[f * N + n];
        l[NF * a + f][1] = L[(NF + f) * N + n];
      }
    }
    float k = 0.f, mr = 0.f, mi = 0.f;
#pragma unroll 1
    for (int na = 0; na < NE; na++)
#pragma unroll
      for (int fa = 0; fa < NF; fa++)
#pragma unroll
        for (int b = 0; b < NE_DOF; b++) {
          const int a = NF * na + fa;
#ifdef PML // the unstretched stiffness, sum_d K_d
          float kab = 0.f;
#pragma unroll
          for (int d = 0; d < NDIM; d++)
            kab += KPD[(d * NE_DOF + a) * NE_DOF + b];
          const float mab = MP[na * NE + b / NF];
#else
          const float kab = KP[a * NE_DOF + b], mab = MP[na * NE + b / NF];
#endif
          const float lr = l[a][0] - l[fa][0], li = l[a][1] - l[fa][1];
          const float ur = u[b][0] - u[b % NF][0], ui = u[b][1] - u[b % NF][1];
          k += kab * (lr * ur - li * ui);
          if (b % NF == fa) { // the mass couples a component with itself
            mr += mab * (l[a][0] * u[b][0] - l[a][1] * u[b][1]);
            mi += mab * (l[a][0] * u[b][1] + l[a][1] * u[b][0]);
          }
        }
    out[e] = k;
    out[nv + e] = mr;
    out[2 * nv + e] = mi;
  }
}
// ------------------------------------------------------------------------------------
#ifdef PML
// helmholtz_fine_axes for degree-p elements of a scalar field
__global__ void helmholtz_high_axes_kernel(const float *U, const float *L,
                                           float *out, LATTICE_ARGS,
                                           const long N) {
  const Lattice C = lattice(n0, n1, n2);
  long nv = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    nv *= C.n[d] - 1;
  GRID_LOOP(e, nv) {
    const long first = element_first(C, e);
    float u[NE][2], l[NE][2];
#pragma unroll
    for (int a = 0; a < NE; a++) {
      const long n = first + element_node(C, a);
      u[a][0] = U[n];
      u[a][1] = U[N + n];
      l[a][0] = L[n];
      l[a][1] = L[N + n];
    }
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      float zr = 0.f, zi = 0.f;
#pragma unroll 1
      for (int a = 0; a < NE; a++)
#pragma unroll
        for (int b = 0; b < NE; b++) {
          const float k = KPD[(d * NE + a) * NE + b];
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
