// Prepended by cpu.py in place of the CUDA toolkit (docs/core/cpu.md).
// Compile-time configuration:
//   CUVOX_SCAN, the pass that names the kernels, tables and collectives

#ifdef CUVOX_SCAN
#define __global__ CUVOX_KERNEL
#define __constant__ CUVOX_GLOBAL
#define __device__
#define __host__
#define __forceinline__
#define __noinline__
#define __restrict__
#define __launch_bounds__(...)
#define __align__(n)
#else

#undef _FORTIFY_SOURCE // its longjmp check refuses another fiber's stack
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <math.h>
#include <numbers>
#include <pthread.h>
#include <setjmp.h>
#include <sys/mman.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>
#include <utility>
#include <vector>

struct dim3 {
  unsigned x = 1, y = 1, z = 1;
};
static thread_local dim3 threadIdx, blockIdx;
static dim3 blockDim, gridDim;

#define __global__
#define __constant__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
// a block's memory: one OS thread runs one block at a time
#define __shared__ static thread_local
static thread_local void *cuvox_dynamic_shared; // extern __shared__, rewritten

// --------------------------------------- types
typedef _Float16 __half;
typedef __bf16 __nv_bfloat16;
using std::complex;

struct alignas(8) float2 {
  float x, y;
};
struct alignas(16) float4 {
  float x, y, z, w;
};
struct alignas(16) double2 {
  double x, y;
};
struct alignas(8) int2 {
  int x, y;
};
inline float2 make_float2(const float x, const float y) { return {x, y}; }
inline float4 make_float4(const float x, const float y, const float z,
                          const float w) {
  return {x, y, z, w};
}
inline double2 make_double2(const double x, const double y) { return {x, y}; }

// ------------------------------------- arithmetic
// floating: the operand that is not NaN, as CUDA's fminf; integral: std::min
template <class A, class B> inline std::common_type_t<A, B> min(A a, B b) {
  using T = std::common_type_t<A, B>;
  return T(b) < T(a) || T(a) != T(a) ? T(b) : T(a);
}
template <class A, class B> inline std::common_type_t<A, B> max(A a, B b) {
  using T = std::common_type_t<A, B>;
  return T(b) > T(a) || T(a) != T(a) ? T(b) : T(a);
}

// the _rn forms stop the fusing NVRTC does, which -ffp-contract=off never does
#define __fadd_rn(a, b) ((float)(a) + (float)(b))
#define __fsub_rn(a, b) ((float)(a) - (float)(b))
#define __fmul_rn(a, b) ((float)(a) * (float)(b))
#define __fdiv_rn(a, b) ((float)(a) / (float)(b))
#define __dadd_rn(a, b) ((double)(a) + (double)(b))
#define __dmul_rn(a, b) ((double)(a) * (double)(b))
#define __fmaf_rn(a, b, c) std::fma((float)(a), (float)(b), (float)(c))
#define __fma_rn(a, b, c) std::fma((double)(a), (double)(b), (double)(c))
// the fast forms at full precision
#define __fdividef(a, b) ((float)(a) / (float)(b))
#define __expf(x) std::exp((float)(x))
inline float rsqrtf(const float x) { return 1.f / std::sqrt(x); }

// sin and cos of pi x, x reduced exactly to |r| <= 1/2: exact at the halves
template <class T> inline T sinpi(const T x) {
  T r = std::remainder(x, T(2));
  r = r > T(0.5) ? T(1) - r : r < T(-0.5) ? T(-1) - r : r;
  return std::sin(std::numbers::pi_v<T> * r);
}
template <class T> inline T cospi(const T x) {
  return sinpi(T(0.5) - std::abs(std::remainder(x, T(2))));
}

inline int __popc(const unsigned x) { return std::popcount(x); }
inline float __int_as_float(const int x) { return std::bit_cast<float>(x); }
inline int __float_as_int(const float x) { return std::bit_cast<int>(x); }
inline float __uint_as_float(const unsigned x) {
  return std::bit_cast<float>(x);
}
inline long long __double_as_longlong(const double x) {
  return std::bit_cast<long long>(x);
}
inline double __longlong_as_double(const long long x) {
  return std::bit_cast<double>(x);
}

// ----------------------------------- half precision
inline float __half2float(const __half h) { return (float)h; }
inline __half __float2half(const float f) { return (__half)f; }
inline __half __float2half_rn(const float f) { return (__half)f; }
inline __half __ushort_as_half(const unsigned short u) {
  return std::bit_cast<__half>(u);
}
inline float __bfloat162float(const __nv_bfloat16 b) { return (float)b; }
inline __nv_bfloat16 __float2bfloat16(const float f) {
  return (__nv_bfloat16)f;
}
inline __nv_bfloat16 __ushort_as_bfloat16(const unsigned short u) {
  return std::bit_cast<__nv_bfloat16>(u);
}
// toward +inf: a positive value with dropped bits up, a negative truncated
inline __nv_bfloat16 __float2bfloat16_ru(const float f) {
  const unsigned u = std::bit_cast<unsigned>(f);
  if (f != f)
    return (__nv_bfloat16)f;
  const bool up = (u & 0xffffu) && !(u >> 31);
  return __ushort_as_bfloat16((unsigned short)((u >> 16) + up));
}

// --------------------------------------- memory
template <class T> inline T __ldg(const T *p) { return *p; }
template <class T> inline T __ldcg(const T *p) { return *p; }
inline void __threadfence() {
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

template <class T> inline T atomicAdd(T *p, const std::type_identity_t<T> v) {
  return std::atomic_ref<T>(*p).fetch_add(v);
}
template <class T> inline T atomicOr(T *p, const std::type_identity_t<T> v) {
  return std::atomic_ref<T>(*p).fetch_or(v);
}
template <class T> inline T atomicMin(T *p, const std::type_identity_t<T> v) {
  std::atomic_ref<T> a(*p);
  T old = a.load();
  while (v < old && !a.compare_exchange_weak(old, v)) {
  }
  return old;
}
template <class T> inline T atomicMax(T *p, const std::type_identity_t<T> v) {
  std::atomic_ref<T> a(*p);
  T old = a.load();
  while (v > old && !a.compare_exchange_weak(old, v)) {
  }
  return old;
}
// the old value; the new one is 0 at or above `limit`, else old + 1
inline unsigned atomicInc(unsigned *p, const unsigned limit) {
  std::atomic_ref<unsigned> a(*p);
  unsigned old = a.load();
  while (!a.compare_exchange_weak(old, old >= limit ? 0 : old + 1)) {
  }
  return old;
}

// --------------------------------------- teams
// a block's threads as fibers on one OS thread, switched at every collective
enum : unsigned char { CUVOX_READY, CUVOX_BLOCK, CUVOX_WARP, CUVOX_DONE };
constexpr unsigned CUVOX_FIBERS = 1024; // CUDA's most threads a block
constexpr size_t CUVOX_STACK = 1 << 18;  // a fiber's, committed as touched

// at the bottom of every stack, checked after each block
constexpr unsigned long long CUVOX_CANARY = 0x6375766f78637075ull;

// started by ucontext once, then switched by _setjmp: no signal mask call
struct cuvox_fiber {
  ucontext_t start;
  jmp_buf parked;
  bool started;
  dim3 index; // its threadIdx
};

// an OS thread's team: one stack region and fiber set for every module
struct cuvox_team {
  jmp_buf scheduler;
  cuvox_fiber *fibers;      // CUVOX_FIBERS
  char *stacks;             // CUVOX_FIBERS stacks above one guard page
  void (*entry)();          // the fiber entry of the module they were made for
  unsigned made;            // fibers made for it
  std::vector<unsigned char> state, parity;        // per thread
  std::vector<unsigned> live_lanes, arrived_lanes; // per warp
  std::vector<unsigned> exchanged;                 // lanes of the last swap
  std::vector<unsigned long long> slots;           // [2][warp][32]
  unsigned threads = 0, live = 0, arrived = 0, current = 0;
  int any = 0, any_result = 0;
  void (*invoke)(void *, void **) = nullptr;
  void *kernel = nullptr;
  void **args = nullptr;
};
static thread_local cuvox_team *cuvox_here; // while a block runs as a team

// the process ends: a kernel cannot go on, and an exception cannot leave it
[[noreturn]] inline void cuvox_abort(const char *what, const char *name = "") {
  std::fprintf(stderr, "cuvox cpu: %s%s\n", name, what);
  std::fflush(stderr);
  std::_Exit(EXIT_FAILURE); // no core dump, no crash report
}

inline cuvox_team &cuvox_team_or_abort(const char *name) {
  if (!cuvox_here)
    cuvox_abort(" in a kernel launched serially", name);
  return *cuvox_here;
}

// the next ready fiber after the current one, or the scheduler once all exited
[[noreturn]] inline void cuvox_next(cuvox_team &t) {
  if (!t.live)
    _longjmp(t.scheduler, 1);
  unsigned f = t.current;
  for (unsigned k = 0; k < t.threads; ++k) {
    f = f + 1 == t.threads ? 0 : f + 1;
    if (t.state[f] != CUVOX_READY)
      continue;
    cuvox_fiber &fiber = t.fibers[f];
    t.current = f;
    threadIdx = fiber.index;
    if (fiber.started)
      _longjmp(fiber.parked, 1);
    fiber.started = true;
    setcontext(&fiber.start);
  }
  cuvox_abort("a block deadlocks: its threads wait at different collectives");
}

// park the current fiber, run on to the next
__attribute__((noinline)) inline void cuvox_switch(cuvox_team &t) {
  if (!_setjmp(t.fibers[t.current].parked))
    cuvox_next(t);
}

inline void cuvox_release_block(cuvox_team &t) {
  for (unsigned f = 0; f < t.threads; ++f)
    if (t.state[f] == CUVOX_BLOCK)
      t.state[f] = CUVOX_READY;
  t.arrived = 0;
  t.any_result = t.any;
  t.any = 0;
}

inline void cuvox_release_warp(cuvox_team &t, const unsigned w) {
  for (unsigned f = 32 * w; f < std::min(t.threads, 32 * w + 32); ++f)
    if (t.state[f] == CUVOX_WARP)
      t.state[f] = CUVOX_READY;
  t.arrived_lanes[w] = 0;
  t.exchanged[w] = t.live_lanes[w];
}

inline void cuvox_block_wait(cuvox_team &t) {
  t.state[t.current] = CUVOX_BLOCK;
  if (++t.arrived == t.live)
    cuvox_release_block(t);
  cuvox_switch(t);
}

inline void cuvox_warp_wait(cuvox_team &t) {
  const unsigned w = t.current / 32;
  t.state[t.current] = CUVOX_WARP;
  if (++t.arrived_lanes[w] == (unsigned)std::popcount(t.live_lanes[w]))
    cuvox_release_warp(t, w);
  cuvox_switch(t);
}

// an exited thread no longer holds back a barrier, as on Volta and later
inline void cuvox_exit(cuvox_team &t) {
  const unsigned f = t.current, w = f / 32;
  t.state[f] = CUVOX_DONE;
  --t.live;
  t.live_lanes[w] &= ~(1u << f % 32);
  if (t.arrived && t.arrived == t.live)
    cuvox_release_block(t);
  if (t.arrived_lanes[w] &&
      t.arrived_lanes[w] == (unsigned)std::popcount(t.live_lanes[w]))
    cuvox_release_warp(t, w);
  cuvox_switch(t);
}

// a fiber runs the kernel once per block, parked in between
inline void cuvox_run_fiber() {
  for (;;) {
    cuvox_team &t = *cuvox_here;
    t.invoke(t.kernel, t.args);
    cuvox_exit(t);
  }
}

// the OS thread's team under the key cpu.py makes, made on its first launch
inline cuvox_team &cuvox_team_of(const unsigned key) {
  if (void *team = pthread_getspecific(key))
    return *static_cast<cuvox_team *>(team);
  cuvox_team *t = new cuvox_team;
  const size_t page = sysconf(_SC_PAGESIZE);
  void *stacks = mmap(nullptr, page + CUVOX_FIBERS * CUVOX_STACK,
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (stacks == MAP_FAILED)
    cuvox_abort("no memory for the fiber stacks of a block");
  mprotect(stacks, page, PROT_NONE); // the lowest stack faults on overflow
  t->stacks = (char *)stacks + page;
  t->fibers = new cuvox_fiber[CUVOX_FIBERS];
  for (unsigned f = 0; f < CUVOX_FIBERS; ++f)
    getcontext(&t->fibers[f].start);
  t->entry = nullptr;
  t->made = 0;
  pthread_setspecific(key, t);
  return *t;
}

// the first `threads` fibers made for this module, each from its stack's top
inline void cuvox_make(cuvox_team &t, const unsigned threads) {
  if (threads > CUVOX_FIBERS)
    cuvox_abort("a block of more than 1024 threads");
  if (t.entry != cuvox_run_fiber)
    t.entry = cuvox_run_fiber, t.made = 0;
  for (unsigned f = t.made; f < threads; ++f) {
    char *bottom = t.stacks + f * CUVOX_STACK;
    std::memcpy(bottom, &CUVOX_CANARY, sizeof CUVOX_CANARY);
    ucontext_t &start = t.fibers[f].start;
    start.uc_stack.ss_sp = bottom;
    start.uc_stack.ss_size = CUVOX_STACK - f % 64 * 64; // tops in all sets
    start.uc_link = nullptr;
    makecontext(&start, cuvox_run_fiber, 0);
    t.fibers[f].started = false;
  }
  t.made = std::max(t.made, threads);
}

// the block's fibers from the first, each until it waits or exits
__attribute__((noinline)) inline void cuvox_run_block(cuvox_team &t) {
  const unsigned n = t.threads;
  std::fill(t.state.begin(), t.state.begin() + n, CUVOX_READY);
  std::fill(t.parity.begin(), t.parity.begin() + n, 0);
  for (unsigned w = 0; w < (n + 31) / 32; ++w) {
    const unsigned lanes = std::min(32u, n - 32 * w);
    t.live_lanes[w] = lanes == 32 ? ~0u : (1u << lanes) - 1;
    t.arrived_lanes[w] = 0;
  }
  t.live = n;
  t.arrived = t.any = 0;
  t.current = n - 1;
  if (!_setjmp(t.scheduler))
    cuvox_next(t);
  for (unsigned f = 0; f < n; ++f)
    if (std::memcmp(t.stacks + f * CUVOX_STACK, &CUVOX_CANARY, 8))
      cuvox_abort("a thread of a block overflowed its fiber's 256 KiB stack");
}

inline void __syncthreads() {
  cuvox_block_wait(cuvox_team_or_abort("__syncthreads"));
}

inline int __syncthreads_or(const int p) {
  cuvox_team &t = cuvox_team_or_abort("__syncthreads_or");
  t.any |= p != 0;
  cuvox_block_wait(t);
  return t.any_result;
}

// every live lane of the warp writes its value, then reads lane source(lane)'s
template <class T, class F>
inline T cuvox_swap(const char *name, const T v, F source) {
  static_assert(sizeof(T) <= 8, "a warp swaps values of up to 8 bytes");
  cuvox_team &t = cuvox_team_or_abort(name);
  const unsigned f = t.current, w = f / 32, lane = f % 32;
  unsigned long long *slots = &t.slots[(2 * w + t.parity[f]) * 32];
  t.parity[f] ^= 1; // two buffers: a lane ahead writes the other
  std::memcpy(&slots[lane], &v, sizeof(T));
  cuvox_warp_wait(t);
  const int src = source((int)lane);
  if (src < 0 || src > 31 || !(t.exchanged[w] >> src & 1))
    return v;
  T out;
  std::memcpy(&out, &slots[src], sizeof(T));
  return out;
}

template <class T>
inline T __shfl_sync(unsigned, const T v, const int src, const int width = 32) {
  return cuvox_swap("__shfl_sync", v, [=](const int lane) {
    return (lane & -width) + (src & (width - 1));
  });
}
template <class T>
inline T __shfl_up_sync(unsigned, const T v, const unsigned delta,
                        const int width = 32) {
  return cuvox_swap("__shfl_up_sync", v, [=](const int lane) {
    return lane % width >= (int)delta ? lane - (int)delta : -1;
  });
}
template <class T>
inline T __shfl_down_sync(unsigned, const T v, const unsigned delta,
                          const int width = 32) {
  return cuvox_swap("__shfl_down_sync", v, [=](const int lane) {
    return lane % width + (int)delta < width ? lane + (int)delta : -1;
  });
}
template <class T>
inline T __shfl_xor_sync(unsigned, const T v, const int mask,
                         const int width = 32) {
  return cuvox_swap("__shfl_xor_sync", v, [=](const int lane) {
    const int src = lane ^ mask;
    return src < (lane & -width) + width ? src : -1;
  });
}

inline unsigned __ballot_sync(unsigned, const int p) {
  cuvox_swap("__ballot_sync", (unsigned long long)(p != 0),
             [](const int) { return -1; });
  cuvox_team &t = *cuvox_here;
  const unsigned f = t.current, w = f / 32;
  const unsigned long long *slots = &t.slots[(2 * w + (t.parity[f] ^ 1)) * 32];
  unsigned bits = 0;
  for (unsigned lane = 0; lane < 32; ++lane)
    if (t.exchanged[w] >> lane & 1 && slots[lane])
      bits |= 1u << lane;
  return bits;
}

inline unsigned __activemask() {
  cuvox_team &t = cuvox_team_or_abort("__activemask");
  return t.live_lanes[t.current / 32];
}

// -------------------------------------- launches
template <class... A, std::size_t... I>
inline void cuvox_call(void (*kernel)(A...), void **args,
                       std::index_sequence<I...>) {
  kernel(*static_cast<std::remove_cv_t<A> *>(args[I])...);
}

template <class... A> inline void cuvox_invoke(void *kernel, void **args) {
  cuvox_call(reinterpret_cast<void (*)(A...)>(kernel), args,
             std::index_sequence_for<A...>{});
}

inline dim3 cuvox_block_index(const long b, const dim3 grid) {
  return dim3{unsigned(b % grid.x), unsigned(b / grid.x % grid.y),
              unsigned(b / ((long)grid.x * grid.y))};
}

// the launch's dynamic shared memory, one buffer per OS thread
inline void cuvox_share(const unsigned long bytes) {
  static thread_local std::vector<std::max_align_t> buffer;
  buffer.resize((bytes + sizeof(std::max_align_t) - 1) /
                sizeof(std::max_align_t));
  cuvox_dynamic_shared = buffer.data();
}

// the blocks across the OpenMP threads, each block's threads in turn
template <class... A>
inline void cuvox_launch(void (*kernel)(A...), const dim3 grid,
                         const dim3 block, void **args,
                         const unsigned long shared, unsigned) {
  gridDim = grid;
  blockDim = block;
  const long blocks = (long)grid.x * grid.y * grid.z;
#pragma omp parallel
  {
    cuvox_share(shared);
#pragma omp for schedule(static)
    for (long b = 0; b < blocks; ++b) {
      blockIdx = cuvox_block_index(b, grid);
      for (unsigned z = 0; z < block.z; ++z)
        for (unsigned y = 0; y < block.y; ++y)
          for (unsigned x = 0; x < block.x; ++x) {
            threadIdx = dim3{x, y, z};
            cuvox_call(kernel, args, std::index_sequence_for<A...>{});
          }
    }
  }
}

// the blocks across the OpenMP threads, each block's threads as a team
template <class... A>
inline void cuvox_launch_team(void (*kernel)(A...), const dim3 grid,
                              const dim3 block, void **args,
                              const unsigned long shared, const unsigned key) {
  gridDim = grid;
  blockDim = block;
  const long blocks = (long)grid.x * grid.y * grid.z;
  const unsigned threads = block.x * block.y * block.z;
#pragma omp parallel
  {
    cuvox_share(shared);
    cuvox_team &t = cuvox_team_of(key);
    const unsigned warps = (threads + 31) / 32;
    cuvox_make(t, threads);
    for (unsigned f = 0; f < threads; ++f)
      t.fibers[f].index = dim3{f % block.x, f / block.x % block.y,
                               f / (block.x * block.y)};
    t.threads = threads;
    t.state.resize(threads);
    t.parity.resize(threads);
    t.live_lanes.resize(warps);
    t.arrived_lanes.resize(warps);
    t.exchanged.resize(warps);
    t.slots.resize(64 * warps);
    t.invoke = cuvox_invoke<A...>;
    t.kernel = reinterpret_cast<void *>(kernel);
    t.args = args;
    cuvox_here = &t;
#pragma omp for schedule(static)
    for (long b = 0; b < blocks; ++b) {
      blockIdx = cuvox_block_index(b, grid);
      cuvox_run_block(t);
    }
    cuvox_here = nullptr;
  }
}

#define CUVOX_LAUNCHER(name, launcher)                                         \
  extern "C" void launch_##name(unsigned gx, unsigned gy, unsigned gz,         \
                                unsigned bx, unsigned by, unsigned bz,         \
                                void **args, unsigned long shared,             \
                                unsigned key) {                                \
    launcher(name, dim3{gx, gy, gz}, dim3{bx, by, bz}, args, shared, key);     \
  }
#define CUVOX_LAUNCH(name) CUVOX_LAUNCHER(name, cuvox_launch)
#define CUVOX_LAUNCH_TEAM(name) CUVOX_LAUNCHER(name, cuvox_launch_team)

#define CUVOX_SIZEOF(name)                                                     \
  extern "C" const unsigned long sizeof_##name = sizeof(name);

// ----------------------------------- inline kernels
constexpr long long CUVOX_CHUNK = 1024; // elements a thread reduces in turn

// the CuPy kernels' raw array: a pointer and its size
template <class T> struct cuvox_raw {
  T *data;
  long long n;
  T &operator[](const ptrdiff_t i) const { return data[i]; }
  long long size() const { return n; }
};

struct cuvox_index {
  long long n;
  long long size() const { return n; }
};

// a loop's extents and its arrays' byte strides, [array][axis]
struct cuvox_loop {
  const long long *shape, *strides;
  int ndim, arrays;

  // the byte offset of each array at flat index i
  void offsets(long long i, long long *offset) const {
    for (int k = 0; k < arrays; ++k)
      offset[k] = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      const long long c = i % shape[d];
      i /= shape[d];
      for (int k = 0; k < arrays; ++k)
        offset[k] += c * strides[k * ndim + d];
    }
  }
};

#define CUVOX_INLINE                                                           \
  extern "C" void cuvox_inline(void **_cuvox_args,                             \
                               const long long *_cuvox_sizes,                  \
                               const long long *_cuvox_n,                      \
                               const cuvox_loop _cuvox_in,                     \
                               const cuvox_loop _cuvox_out)

template <class Body>
inline void cuvox_elementwise(const long long n, Body body) {
#pragma omp parallel for schedule(static)
  for (ptrdiff_t i = 0; i < n; ++i)
    body(i);
}

// each output's elements mapped and combined: chunks in parallel, then in order
template <class R, class Map, class Reduce, class Write>
inline void cuvox_reduce(const long long outputs, const long long each,
                         const R identity, Map map, Reduce reduce,
                         Write write) {
  const long long chunks = std::max(each + CUVOX_CHUNK - 1, CUVOX_CHUNK) /
                           CUVOX_CHUNK;
  R *partial = new R[outputs * chunks];
#pragma omp parallel for schedule(static)
  for (long long q = 0; q < outputs * chunks; ++q) {
    const long long r = q / chunks, c = q % chunks;
    R a = identity;
    const long long end = std::min(each, (c + 1) * CUVOX_CHUNK);
    for (long long j = c * CUVOX_CHUNK; j < end; ++j)
      a = reduce(a, map(r * each + j));
    partial[q] = a;
  }
#pragma omp parallel for schedule(static)
  for (long long r = 0; r < outputs; ++r) {
    R a = partial[r * chunks];
    for (long long c = 1; c < chunks; ++c)
      a = reduce(a, partial[r * chunks + c]);
    write(r, a);
  }
  delete[] partial;
}

#endif
