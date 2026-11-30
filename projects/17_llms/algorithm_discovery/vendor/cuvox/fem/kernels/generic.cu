// Compile-time configuration (set via -D flags from multigrid.py):
//   NDIM = 2 | 3
//   NF: components per node
//   PDEG: element degree, NP = PDEG + 1 Gauss-Lobatto-Legendre nodes per axis
//   LABELS: a byte per voxel, the label of its coefficient
//   MATERIALS: with LABELS, the number of materials (`material_of`)
// The element matrix K (with MATERIALS one per material in turn) and the
// gradient table DN are kernel arguments.

#define NP (PDEG + 1)
#if NDIM == 2
#define NE (NP * NP)
#else
#define NE (NP * NP * NP)
#endif
#define NE_DOF (NF * NE) // dofs of an element, NF * node + component

// voxel v of a parity colour: its index e, first node, and whether in the grid
struct ColouredVoxel {
  long e, first;
  bool in;
  __device__ __forceinline__ ColouredVoxel(const Lattice &L, const long v,
                                           const int colour) {
    int g[NDIM];
    long r = v, e_ = 0, f = 0;
    in = true;
#pragma unroll
    for (int d = NDIM - 1; d >= 0; d--) {
      const int cells = L.n[d] - 1, nc = (cells - cbit(colour, d) + 1) / 2;
      const int c = r % (nc > 0 ? nc : 1);
      r /= nc > 0 ? nc : 1;
      g[d] = 2 * c + cbit(colour, d);
      in = in && nc > 0 && g[d] < cells;
    }
    in = in && r == 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      e_ = e_ * (L.n[d] - 1) + g[d];
      f = f * (PDEG * (L.n[d] - 1) + 1) + PDEG * g[d];
    }
    e = e_;
    first = f;
  }
};

// node a of an element (axis 0 slowest) from its first node, voxel lattice L
__device__ __forceinline__ long element_node(const Lattice &L, const int a) {
  long o = 0;
  int rest = a;
  long stride = 1;
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    o += (rest % NP) * stride;
    rest /= NP;
    stride *= PDEG * (L.n[d] - 1) + 1;
  }
  return o;
}

// the first degree-p node of voxel e
__device__ __forceinline__ long element_first(const Lattice &L, long e) {
  int g[NDIM];
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    g[d] = e % (L.n[d] - 1);
    e /= L.n[d] - 1;
  }
  long f = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    f = f * (PDEG * (L.n[d] - 1) + 1) + PDEG * g[d];
  return f;
}

// the element dofs of X relative to its first node (K 1 = 0 per component)
template <typename T>
__device__ __forceinline__ void element_differences(const Lattice &L,
                                                    const T *X,
                                                    const long first,
                                                    const long N,
                                                    T (&u)[NE_DOF]) {
#pragma unroll
  for (int a = 0; a < NE; a++) {
    const long n = first + element_node(L, a);
#pragma unroll
    for (int f = 0; f < NF; f++)
      u[NF * a + f] = X[f * N + n] - X[f * N + first];
  }
}

#if PDEG == 1
// v = H v over the corners, per component (the Walsh basis of KW)
__device__ __forceinline__ void walsh64(double (&v)[NE_DOF]) {
#pragma unroll
  for (int b = 1; b < NE; b *= 2)
#pragma unroll
    for (int s = 0; s < NE; s++)
      if (!(s & b))
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const double p = v[NF * s + f], q = v[NF * (s | b) + f];
          v[NF * s + f] = p + q;
          v[NF * (s | b) + f] = p - q;
        }
}
#endif

// Y += m_e M X_e per component on the voxels of one colour, M a unit mass
template <typename T>
__device__ __forceinline__ void mass_coloured(const T *X, T *Y,
                                              const T *__restrict__ M,
                                              const float *__restrict__ mass,
                                              const Lattice &L, const long N,
                                              const int colour) {
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x, colour);
  if (!V.in)
    return;
  const T m = mass[V.e];
  if (m == T(0))
    return;
#pragma unroll 1
  for (int f = 0; f < NF; f++) {
    T u[NE];
#pragma unroll
    for (int a = 0; a < NE; a++)
      u[a] = X[f * N + V.first + element_node(L, a)];
#pragma unroll 1
    for (int a = 0; a < NE; a++) {
      T s = T(0);
#pragma unroll
      for (int b = 0; b < NE; b++)
        s += M[a * NE + b] * u[b];
      Y[f * N + V.first + element_node(L, a)] += m * s;
    }
  }
}

// Y += c_e K X_e on the voxels of one colour, in the precision T
#define APPLY_COLOURED(T)                                                      \
  const Lattice L = lattice(n0, n1, n2);                                       \
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x,        \
                        colour);                                               \
  if (!V.in)                                                                   \
    return;                                                                    \
  const T c = voxel_coefficient(coeff, V.e);                                   \
  if (c == T(0))                                                               \
    return;                                                                    \
  T u[NE_DOF];                                                                 \
  element_differences(L, X, V.first, N, u);                                    \
  const long m = (long)voxel_material(coeff, V.e) * NE_DOF * NE_DOF;           \
  _Pragma("unroll 1") for (int i = 0; i < NE_DOF; i++) {                       \
    T k = T(0);                                                                \
    _Pragma("unroll") for (int j = NF; j < NE_DOF; j++) k +=                   \
        K[m + i * NE_DOF + j] * u[j];                                          \
    const long n = V.first + element_node(L, i / NF);                          \
    Y[(i % NF) * N + n] += c * k;                                              \
  }

extern "C" {
// ------------------------------------------------------------------------------------
// Y += c_e K X_e on the voxels of one colour (Y zeroed before), N nodes
__global__ void generic_apply_kernel(const float *X, float *Y,
                                     const float *__restrict__ K,
                                     const coeff_t *coeff, LATTICE_ARGS,
                                     const long N, const int colour) {
  APPLY_COLOURED(float)
}
// ------------------------------------------------------------------------------------
// the same in fp64: a residual below fp32's rounding of X
__global__ void generic_apply64_kernel(const double *X, double *Y,
                                       const double *__restrict__ K,
                                       const coeff_t *coeff, LATTICE_ARGS,
                                       const long N, const int colour) {
  APPLY_COLOURED(double)
}
#if PDEG == 1 && !defined(MATERIALS)
// ------------------------------------------------------------------------------------
// the same at p = 1 by K in the Walsh basis of the corners (KW, its zeros drop out)
__global__ void voxel_apply64_kernel(const double *X, double *Y,
                                     const coeff_t *coeff, LATTICE_ARGS,
                                     const long N, const int colour) {
  const Lattice L = lattice(n0, n1, n2);
  const ColouredVoxel V(L, (long)blockIdx.x * blockDim.x + threadIdx.x, colour);
  if (!V.in)
    return;
  const double c = voxel_coefficient(coeff, V.e);
  if (c == 0.0)
    return;
  double u[NE_DOF], o[NE_DOF];
  element_differences(L, X, V.first, N, u);
  walsh64(u);
#pragma unroll
  for (int i = 0; i < NE_DOF; i++) {
    double t = 0.0;
#pragma unroll
    for (int j = 0; j < NE_DOF; j++)
      if (KW[i * NE_DOF + j] != 0.0)
        t += KW[i * NE_DOF + j] * u[j];
    o[i] = t;
  }
  walsh64(o);
#pragma unroll
  for (int a = 0; a < NE; a++) {
    const long n = V.first + element_node(L, a);
#pragma unroll
    for (int f = 0; f < NF; f++)
      Y[f * N + n] += c * o[NF * a + f];
  }
}
#endif
// ------------------------------------------------------------------------------------
// Y += m_e M X_e on the voxels of one colour (Y zeroed before)
__global__ void generic_mass_kernel(const float *X, float *Y,
                                    const float *__restrict__ M,
                                    const float *__restrict__ mass,
                                    LATTICE_ARGS, const long N,
                                    const int colour) {
  mass_coloured(X, Y, M, mass, lattice(n0, n1, n2), N, colour);
}
// ------------------------------------------------------------------------------------
// the same in fp64
__global__ void generic_mass64_kernel(const double *X, double *Y,
                                      const double *__restrict__ M,
                                      const float *__restrict__ mass,
                                      LATTICE_ARGS, const long N,
                                      const int colour) {
  mass_coloured(X, Y, M, mass, lattice(n0, n1, n2), N, colour);
}
// ------------------------------------------------------------------------------------
// out[e] = -Lam_e^T K U_e of every voxel e, a unit coefficient
__global__ void generic_vjp_kernel(const float *U, const float *Lam, float *out,
                                   const float *__restrict__ K, LATTICE_ARGS,
                                   const long N) {
  const Lattice L = lattice(n0, n1, n2);
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= L.n[d] - 1;
  GRID_LOOP(e, ne) {
    const long first = element_first(L, e);
    float u[NE_DOF];
    element_differences(L, U, first, N, u);
    float s = 0.f;
#pragma unroll 1
    for (int i = NF; i < NE_DOF; i++) {
      float k = 0.f;
#pragma unroll
      for (int j = NF; j < NE_DOF; j++)
        k += K[i * NE_DOF + j] * u[j];
      const long n = first + element_node(L, i / NF), f = (i % NF) * N;
      s += (Lam[f + n] - Lam[f + first]) * k;
    }
    out[e] = -s;
  }
}
// ------------------------------------------------------------------------------------
// G[(f NDIM + d) V + e] = sum_a U_a,f DN[a NDIM + d] at the centre of voxel e
__global__ void generic_gradient_kernel(const float *U, float *G,
                                        const float *__restrict__ DN,
                                        LATTICE_ARGS, const long N) {
  const Lattice L = lattice(n0, n1, n2);
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= L.n[d] - 1;
  GRID_LOOP(e, ne) {
    const long first = element_first(L, e);
    float g[NF * NDIM] = {};
#pragma unroll 1
    for (int a = 1; a < NE; a++) {
      const long n = first + element_node(L, a);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        const float u = U[f * N + n] - U[f * N + first];
#pragma unroll
        for (int d = 0; d < NDIM; d++)
          g[f * NDIM + d] += u * DN[a * NDIM + d];
      }
    }
#pragma unroll
    for (int i = 0; i < NF * NDIM; i++)
      G[i * ne + e] = g[i];
  }
}
}
