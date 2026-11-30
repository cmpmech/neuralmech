// Prepended by rates.py and phasefield/fracture/fracture.py, before the preamble.
// Compile-time configuration (set via -D flags from rates.py and fracture.py):
//   USE_FLOAT
//   NDIM = 2 | 3
//   PERIODIC0, PERIODIC1, PERIODIC2   periodic axis, else zero flux

#ifdef USE_FLOAT
typedef float real_t;
#else
typedef double real_t;
#endif

// ----------------------------------- grid indexing
#if NDIM == 2
#define NODE_OR_RETURN                                                         \
  const int a1 = blockIdx.x * blockDim.x + threadIdx.x;                        \
  const int a0 = blockIdx.y * blockDim.y + threadIdx.y;                        \
  if (a0 >= N0 || a1 >= N1)                                                    \
    return;                                                                    \
  const int idx = a0 * s0 + a1;
#define AXIS_ARGS const int N0, const int N1, const int s0
#else
#define NODE_OR_RETURN                                                         \
  const int a2 = blockIdx.x * blockDim.x + threadIdx.x;                        \
  const int a1 = blockIdx.y * blockDim.y + threadIdx.y;                        \
  const int a0 = blockIdx.z * blockDim.z + threadIdx.z;                        \
  if (a0 >= N0 || a1 >= N1 || a2 >= N2)                                        \
    return;                                                                    \
  const int idx = a0 * s0 + a1 * s1 + a2;
#define AXIS_ARGS                                                              \
  const int N0, const int N1, const int s0, const int N2, const int s1
#endif

#ifdef PERIODIC0
#define P0 true
#else
#define P0 false
#endif
#ifdef PERIODIC1
#define P1 true
#else
#define P1 false
#endif
#ifdef PERIODIC2
#define P2 true
#else
#define P2 false
#endif

// ------------------------------------- neighbours
// neighbours along an axis of extent n, stride s: wrapped or reflected onto idx
__device__ __forceinline__ int below(int idx, int a, int n, int s,
                                     bool periodic) {
  return a > 0 ? idx - s : (periodic ? idx + (n - 1) * s : idx);
}

__device__ __forceinline__ int above(int idx, int a, int n, int s,
                                     bool periodic) {
  return a < n - 1 ? idx + s : (periodic ? idx - (n - 1) * s : idx);
}

// a coordinate off the grid: wrapped across a periodic axis, clamped onto the
// face of a closed one
__device__ __forceinline__ int wrap(int x, int n, bool periodic) {
  return periodic ? (x % n + n) % n : min(max(x, 0), n - 1);
}
