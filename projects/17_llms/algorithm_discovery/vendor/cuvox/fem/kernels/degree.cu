// Compile-time configuration (set via -D flags from multigrid.py):
//   PDEG, QDEG, the fine and the coarse degree
// Prepended by multigrid.py:
//   IQ[NA * NB], the coarse basis at the fine nodes, node a basis b at a NB + b

#define NA (PDEG + 1)
#define NB (QDEG + 1)

// ----------------------------------- degree helpers
// the table in shared memory
__device__ __forceinline__ void load_table(float *T) {
  for (int k = threadIdx.x; k < NA * NB; k += blockDim.x)
    T[k] = IQ[k];
  __syncthreads();
}

// the coarse lattice of the voxels of L
__device__ __forceinline__ Lattice coarse_lattice(const Lattice &L) {
  Lattice C;
  C.N = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    C.n[d] = (L.n[d] - 1) / PDEG * QDEG + 1;
    C.N *= C.n[d];
  }
  return C;
}

// (I xc) at fine node g from the coarse nodes of its voxel, weights W
__device__ __forceinline__ void prolong_node(const float *W, const float *XC,
                                             const Lattice &L, const Lattice &C,
                                             const int *g, float (&v)[NF]) {
  int a[NDIM];
  long base = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int e = min(g[d] / PDEG, (L.n[d] - 1) / PDEG - 1);
    a[d] = g[d] - PDEG * e;
    base = base * C.n[d] + QDEG * e;
  }
#pragma unroll
  for (int f = 0; f < NF; f++)
    v[f] = 0.f;
  constexpr int NT = NDIM == 3 ? NB * NB * NB : NB * NB;
#pragma unroll
  for (int k = 0; k < NT; k++) {
    float w = 1.f;
    long m = base;
#pragma unroll
    for (int d = NDIM - 1, r = k; d >= 0; d--, r /= NB) {
      w *= W[a[d] * NB + r % NB];
      m += r % NB * C.stride(d);
    }
    if (w != 0.f) // a vertex of a voxel takes one coarse node
#pragma unroll
      for (int f = 0; f < NF; f++)
        v[f] += w * XC[f * C.N + m];
  }
}

// coarse node gc on an axis: its voxel e, node b, fine support [first, + count)
struct Span {
  int e, b, first, count;
  __device__ __forceinline__ Span(const int gc, const int n) {
    e = gc / QDEG;
    b = gc - QDEG * e;
    const bool below = b == 0 && e > 0, above = b != 0 || PDEG * e < n - 1;
    first = PDEG * e + (below ? 1 - PDEG : b != 0);
    count = PDEG * e + (above ? PDEG - 1 : 0) - first + 1;
  }
  // the weight at fine node g
  __device__ __forceinline__ float weight(const float *W, const int g) const {
    return g < PDEG * e ? W[(g - PDEG * (e - 1)) * NB + QDEG]
                        : W[(g - PDEG * e) * NB + b];
  }
};

// (I^T r) at coarse node m on the free dofs (free bits QF)
template <typename T>
__device__ __forceinline__ void
restrict_node(const float *W, const T *R, float *BQ, const u8 *QF,
              const Lattice &L, const Lattice &C, const long m) {
  int gc[NDIM];
  C.coords(m, gc);
  const Span s0(gc[0], L.n[0]), s1(gc[1], L.n[1]);
#if NDIM == 3
  const Span s2(gc[2], L.n[2]);
#endif
  float acc[NF] = {};
  for (int g0 = s0.first; g0 < s0.first + s0.count; g0++) {
    const float w0 = s0.weight(W, g0);
    for (int g1 = s1.first; g1 < s1.first + s1.count; g1++) {
      const float w1 = w0 * s1.weight(W, g1);
#if NDIM == 3
      for (int g2 = s2.first; g2 < s2.first + s2.count; g2++) {
        const float w = w1 * s2.weight(W, g2);
        const long n = ((long)g0 * L.n[1] + g1) * L.n[2] + g2;
#else
      {
        const float w = w1;
        const long n = (long)g0 * L.n[1] + g1;
#endif
#pragma unroll
        for (int f = 0; f < NF; f++)
          acc[f] += w * load(R + f * L.N + n);
      }
    }
  }
  const unsigned fr = QF[m];
#pragma unroll
  for (int f = 0; f < NF; f++)
    BQ[f * C.N + m] = (fr >> f) & 1u ? acc[f] : 0.f;
}

// Y = X + I XC on the free dofs of fine node n (free bits F)
template <typename T>
__device__ __forceinline__ void prolong_add(const Vec<T> &X, const float *XC,
                                            const Vec<T> &Y, const u8 *F,
                                            LATTICE_ARGS) {
  __shared__ float W[NA * NB];
  load_table(W);
  const Lattice L = lattice(n0, n1, n2), C = coarse_lattice(L);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  float x[NF], v[NF];
#pragma unroll
  for (int f = 0; f < NF; f++) // before the stores: Y may be X
    x[f] = X[f * L.N + n];
  prolong_node(W, XC, L, C, g, v);
  const unsigned fr = F[n];
#pragma unroll
  for (int f = 0; f < NF; f++)
    Y.put(f * L.N + n, x[f] + ((fr >> f) & 1u ? v[f] : 0.f));
}

template <typename T>
__device__ __forceinline__ void restrict_all(const T *R, float *BQ,
                                             const u8 *QF, LATTICE_ARGS) {
  __shared__ float W[NA * NB];
  load_table(W);
  const Lattice L = lattice(n0, n1, n2), C = coarse_lattice(L);
  const long m = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (m < C.N)
    restrict_node(W, R, BQ, QF, L, C, m);
}

extern "C" {
// ------------------------------------------------------------------------------------
// BQ = I^T R on the free coarse dofs (QF), a coarse node per thread, _bf16
__global__ void degree_restrict_kernel(const float *R, float *BQ, const u8 *QF,
                                       LATTICE_ARGS) {
  restrict_all(R, BQ, QF, n0, n1, n2);
}
#if NDIM == 3
__global__ void degree_restrict_bf16_kernel(const bf16 *R, float *BQ,
                                            const u8 *QF, LATTICE_ARGS) {
  restrict_all(R, BQ, QF, n0, n1, n2);
}
#endif
// ------------------------------------------------------------------------------------
// Y = X + I XC on the free dofs (F), Y may be X (16: X and Y fp16)
__global__ void degree_prolong_kernel(const float *X, const float *XC, float *Y,
                                      const u8 *F, LATTICE_ARGS) {
  prolong_add(Vec<float>(X), XC, Vec<float>(Y), F, n0, n1, n2);
}
#if NDIM == 3
__global__ void degree_prolong16_kernel(const __half *X, const double *sX,
                                        const float *XC, __half *Y,
                                        const double *sY, const u8 *F,
                                        LATTICE_ARGS) {
  prolong_add(Vec<__half>(X, sX), XC, Vec<__half>(Y, sY), F, n0, n1, n2);
}
#endif
// ------------------------------------------------------------------------------------
// the coarse fixed bits QF: the vertex's, else the nearest fine node's (F)
__global__ void degree_fixed_kernel(const u8 *F, u8 *QF, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2), C = coarse_lattice(L);
  const long m = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= C.N)
    return;
  int g[NDIM];
  C.coords(m, g);
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int e = g[d] / QDEG, b = g[d] - QDEG * e;
    const int a = b == 0 ? 0 : (b * PDEG + QDEG / 2) / QDEG;
    g[d] = PDEG * e + min(max(a, b != 0), PDEG - 1 + (b == 0));
  }
  QF[m] = F[L.index(g)] & 0xF0u;
}
}
