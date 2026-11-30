// Compile-time configuration (set via -D flags from multigrid.py):
//   NDIM = 2 | 3
//   NF: components per node (NDIM for elasticity, 1 for a scalar field)
//   STENCIL_T = __half | float, the coarse stencils of the cycle
//   LABELS: a byte per voxel, the label of its coefficient
//   MATERIALS: with LABELS, the unit stiffnesses of a model, one per material
//   ROBIN: Robin coefficients (NF, nodes) behind level 0's free bits
//   MASS: fp32 voxel masses behind the voxel coefficients
//   PML: the complex stretch of a PML behind the complex voxel masses
//   DOUBLE: real is double (nonlinear.cu), else float
//   PERIODIC: bit d for an axis d whose nodes wrap around (the stencil levels)
// Every program: this header, the tables of its file, the file's helpers
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef unsigned char u8;
typedef __nv_bfloat16 bf16;
#ifdef DOUBLE // the arithmetic of the nonlinear voxel passes
typedef double real;
#else
typedef float real;
#endif

// a voxel's coefficient: fp32, or a label into the 256 fp32 before the labels
// stored_t: what a voxel stores (OUTSIDE beyond the grid)
#ifdef LABELS
typedef u8 coeff_t;
typedef int stored_t;
#define OUTSIDE -1
__device__ __forceinline__ float coefficient_of(const u8 *coeff, const int s) {
  return s >= 0 ? reinterpret_cast<const float *>(coeff)[s - 256] : 0.f;
}
#else
typedef float coeff_t;
typedef float stored_t;
#define OUTSIDE 0.f
__device__ __forceinline__ float coefficient_of(const float *, const float s) {
  return s;
}
#endif
__device__ __forceinline__ float voxel_coefficient(const coeff_t *coeff,
                                                   const long e) {
  return coefficient_of(coeff, coeff[e]);
}

// a voxel's material: a byte per label, the 256 before its coefficients' table
#ifdef MATERIALS
#define NMAT MATERIALS
__device__ __forceinline__ int material_of(const u8 *coeff, const int s) {
  return s >= 0 ? (coeff - 1280)[s] : 0;
}
#else
#define NMAT 1
template <typename S>
__device__ __forceinline__ int material_of(const coeff_t *, const S) {
  return 0;
}
#endif
__device__ __forceinline__ int voxel_material(const coeff_t *coeff,
                                              const long e) {
  return material_of(coeff, coeff[e]);
}

#ifdef ROBIN
// the Robin coefficients of level 0, 16-byte aligned behind its N free bytes
__device__ __forceinline__ const float *robin_of(const u8 *free, const long N) {
  return reinterpret_cast<const float *>(free + ((N + 15) & ~15L));
}
#endif

#ifdef MASS
// the fp32 voxel masses, 16-byte aligned behind the V voxel coefficients
__device__ __forceinline__ const float *mass_of(const coeff_t *coeff,
                                                const long V) {
  const long behind = (V * (long)sizeof(coeff_t) + 15) & ~15L;
  return reinterpret_cast<const float *>(
      reinterpret_cast<const u8 *>(coeff) + behind);
}
#define MASS_ARG(...) , __VA_ARGS__ // an argument of the mass term only
#else
#define MASS_ARG(...)
#endif

#ifdef PML
// the complex stretch L_d of the V voxels, (NDIM, V) behind their V masses
__device__ __forceinline__ const float2 *pml_of(const float2 *mass,
                                                const long V) {
  return mass + V;
}
#endif

// vectors of fp32 or bf16 entries
__device__ __forceinline__ float load(const float *p) { return *p; }
__device__ __forceinline__ float load(const bf16 *p) {
  return __bfloat162float(*p);
}
__device__ __forceinline__ void store(float *p, const float v) { *p = v; }
__device__ __forceinline__ void store(bf16 *p, const float v) {
  *p = __float2bfloat16(v);
}

// the smoother residual of the cycle, read by the restriction only
#if NDIM == 3
typedef bf16 residual_t;
#else
typedef float residual_t; // bf16 costs the 2D CT slice its accuracy
#endif

// a vector: fp32, bf16, or fp16 v / s, its scale s read from device memory
template <typename T> struct Vec {
  T *p = nullptr;
  __device__ __forceinline__ Vec() {}
  __device__ __forceinline__ Vec(const T *p_, const double * = nullptr)
      : p(const_cast<T *>(p_)) {}
  __device__ __forceinline__ float operator[](const long i) const {
    return load(p + i);
  }
  __device__ __forceinline__ void put(const long i, const float v) const {
    store(p + i, v);
  }
  // the value put stores
  __device__ __forceinline__ float round(const float v) const { return v; }
};
template <> struct Vec<__half> {
  __half *p = nullptr;
  float s = 1.f, inv = 1.f;
  __device__ __forceinline__ Vec() {}
  __device__ __forceinline__ Vec(const __half *p_, const double *scale)
      : p(const_cast<__half *>(p_)), s((float)*scale), inv(1.f / s) {}
  __device__ __forceinline__ float operator[](const long i) const {
    return __half2float(p[i]) * s;
  }
  __device__ __forceinline__ void put(const long i, const float v) const {
    p[i] = __float2half_rn(v * inv);
  }
  __device__ __forceinline__ float round(const float v) const {
    return __half2float(__float2half_rn(v * inv)) * s;
  }
};

#define NCORNER (1 << NDIM) // nodes of an element
#define NEDOF (NF * NCORNER)
#if NDIM == 2
#define NSTENCIL 9
#else
#define NSTENCIL 27
#endif
#define CENTER (NSTENCIL / 2)
#define NFORWARD (CENTER + 1) // stored blocks of a stencil row
#define NBLOCK (NF * NF)
#define NENTRY (NFORWARD * NBLOCK) // stored values of a stencil row
// entry e of node n of a stencil (S, H): the entries of 32 nodes together
__device__ __forceinline__ long grouped(const long e, const long n) {
  return ((n >> 5) * NENTRY + e) * 32 + (n & 31);
}
#define THREADS 256

// entry j, block (i, k) of node n of a full stencil of NF x NF blocks
// (tangent.cu)
__device__ __forceinline__ long block_entry(const int j, const int i,
                                            const int k, const long n,
                                            const long N) {
  return (((long)j * NF + i) * NF + k) * N + n;
}

#define LATTICE_ARGS const int n0, const int n1, const int n2

// ------------------------------------ node lattice
#ifdef PERIODIC
// axis d wraps around: its last node neighbours its first
__host__ __device__ constexpr bool periodic(const int d) {
  return (PERIODIC >> d) & 1;
}
#endif
struct Lattice {
  int n[NDIM]; // nodes per axis, the last one fastest
  long N;
  __device__ __forceinline__ long stride(const int d) const {
    long s = 1;
    for (int e = NDIM - 1; e > d; e--)
      s *= n[e];
    return s;
  }
  __device__ __forceinline__ void coords(long idx, int *g) const {
#pragma unroll
    for (int d = NDIM - 1; d >= 0; d--) {
      g[d] = idx % n[d];
      idx /= n[d];
    }
  }
#ifdef PERIODIC
  // coordinate x along axis d, one period off at most, onto the lattice
  __device__ __forceinline__ int fold(const int x, const int d) const {
    return periodic(d) ? (x < 0 ? x + n[d] : x >= n[d] ? x - n[d] : x) : x;
  }
  __device__ __forceinline__ long index(const int *g) const {
    long idx = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      idx = idx * n[d] + fold(g[d], d);
    return idx;
  }
  __device__ __forceinline__ bool inside(const int *g) const {
    bool in = true;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      in = in && (periodic(d) || (g[d] >= 0 && g[d] < n[d]));
    return in;
  }
#else
  __device__ __forceinline__ long index(const int *g) const {
    long idx = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      idx = idx * n[d] + g[d];
    return idx;
  }
  __device__ __forceinline__ bool inside(const int *g) const {
    bool in = true;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      in = in && g[d] >= 0 && g[d] < n[d];
    return in;
  }
#endif
};

__device__ __forceinline__ Lattice lattice(LATTICE_ARGS) {
  Lattice L;
  L.n[0] = n0;
  L.n[1] = n1;
#if NDIM == 3
  L.n[2] = n2;
#endif
  L.N = 1;
  for (int d = 0; d < NDIM; d++)
    L.N *= L.n[d];
  return L;
}

// offset in {-1, 0, 1} along axis d of stencil entry j, axis 0 the slowest
__host__ __device__ constexpr int offset(const int j, const int d) {
  int p = 1;
  for (int e = NDIM - 1; e > d; e--)
    p *= 3;
  return (j / p) % 3 - 1;
}

// the neighbour m of node n (coordinates g) at stencil entry j, false outside
__device__ __forceinline__ bool neighbour(const Lattice &L, const long n,
                                          const int *g, const int j, long &m) {
#ifdef PERIODIC
  int h[NDIM];
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    h[d] = g[d] + offset(j, d);
  m = L.index(h);
  return L.inside(h);
#else
  bool in = true;
  m = n;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    in = in && g[d] + offset(j, d) >= 0 && g[d] + offset(j, d) < L.n[d];
    m += offset(j, d) * L.stride(d);
  }
  return in;
#endif
}

// the stored entry (f, q) of node n and its neighbour m at stencil entry j:
// a backward block is the transpose of the neighbour's forward one
__device__ __forceinline__ long stencil_entry(const int j, const long n,
                                              const long m, const int f,
                                              const int q) {
  const bool forward = j >= CENTER;
  return grouped((forward ? j - CENTER : CENTER - j) * NBLOCK +
                     (forward ? f * NF + q : q * NF + f),
                 forward ? n : m);
}

// bit of corner a along axis d, axis 0 the most significant
__host__ __device__ constexpr int cbit(const int a, const int d) {
  return (a >> (NDIM - 1 - d)) & 1;
}

// the voxel e with node g at its corner a, false outside the grid
__device__ __forceinline__ bool corner_voxel(const Lattice &L, const int *g,
                                             const int a, long &e) {
  bool in = true;
  e = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int E = g[d] - cbit(a, d);
    in = in && E >= 0 && E < L.n[d] - 1;
    e = e * (L.n[d] - 1) + E;
  }
  return in;
}

// coefficients of the elements around node g, local corner a in element g - a
__device__ __forceinline__ void corner_coefficients(const Lattice &L,
                                                    const int *g,
                                                    const coeff_t *coeff,
                                                    float *c) {
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    long e;
    c[a] = corner_voxel(L, g, a, e) ? voxel_coefficient(coeff, e) : 0.f;
  }
}

#ifdef MATERIALS
// materials of the elements around node g, as `corner_coefficients`
__device__ __forceinline__ void corner_materials(const Lattice &L, const int *g,
                                                 const coeff_t *coeff,
                                                 int *k) {
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    long e;
    k[a] = corner_voxel(L, g, a, e) ? voxel_material(coeff, e) : 0;
  }
}
#endif

// the nodes m[a] at the corners a of voxel e
__device__ __forceinline__ void voxel_nodes(const Lattice &L, const long e,
                                            long (&m)[NCORNER]) {
  int g[NDIM];
  long r = e;
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    g[d] = r % (L.n[d] - 1);
    r /= L.n[d] - 1;
  }
  const long n = L.index(g);
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    m[a] = n;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      m[a] += cbit(a, d) * L.stride(d);
  }
}

// grid-stride loop of k over [0, n)
#define GRID_LOOP(k, n)                                                        \
  for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;            \
       k += (long)gridDim.x * blockDim.x)

// ------------------------------------- reductions
// a reduction buffer: the results, then the block counter and the block sums
#define RED_COUNTER 15 // unsigned, zero between reductions
#define RED_PARTIAL 16

__device__ __forceinline__ double warp_sum(double v) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// red[slot + i] = the grid sum of v[i] in block order; true in the last block
template <int NV>
__device__ bool grid_sum(const double *v, double *red, const int slot) {
  __shared__ double s[NV][32];
  __shared__ bool last;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y, warps = threads / 32;
  const int lane = tid % 32, warp = tid / 32;
  const unsigned blocks = gridDim.x;
  double *partial = red + RED_PARTIAL;
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const double t = warp_sum(v[i]);
    if (lane == 0)
      s[i][warp] = t;
  }
  __syncthreads();
  if (tid < NV) {
    double t = 0.0;
    for (int w = 0; w < warps; w++)
      t += s[tid][w];
    partial[(long)NV * blockIdx.x + tid] = t;
    __threadfence();
  }
  __syncthreads();
  if (tid == 0)
    last = atomicInc((unsigned *)(red + RED_COUNTER), blocks - 1) == blocks - 1;
  __syncthreads();
  if (!last)
    return false;
  double a[NV];
#pragma unroll
  for (int i = 0; i < NV; i++)
    a[i] = 0.0;
  for (unsigned b = tid; b < blocks; b += threads)
#pragma unroll
    for (int i = 0; i < NV; i++)
      a[i] += __ldcg(partial + (long)NV * b + i);
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const double t = warp_sum(a[i]);
    if (lane == 0)
      s[i][warp] = t;
  }
  __syncthreads();
  if (tid < NV) {
    double total = 0.0;
    for (int w = 0; w < warps; w++)
      total += s[tid][w];
    red[slot + tid] = total;
  }
  return true;
}
