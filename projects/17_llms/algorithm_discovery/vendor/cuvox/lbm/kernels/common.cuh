// Prelude prepended to every .cu by compile_kernels, before the scheme tables.
// Compile-time configuration (set via -D flags from grid.py):
//   USE_FLOAT
//   NDIM = 2 | 3
//   USE_TILES

#ifdef USE_FLOAT
typedef float real_t;
#else
typedef double real_t;
#endif

// --------------------------------------- tiles
#ifdef USE_TILES
#define BLOCK_X (tile & 1023) // one block per listed tile, 10 bits an axis
#define BLOCK_Y ((tile >> 10) & 1023)
#define BLOCK_Z ((tile >> 20) & 1023)
#define TILE_OR_GRID const int tile = tiles[blockIdx.x];
#else
#define BLOCK_X blockIdx.x
#define BLOCK_Y blockIdx.y
#define BLOCK_Z blockIdx.z
#define TILE_OR_GRID
#endif

// ----------------------------------- grid indexing
#if NDIM == 2
#define GRID_NODE                                                              \
  TILE_OR_GRID                                                                 \
  const int a1 = BLOCK_X * blockDim.x + threadIdx.x;                           \
  const int a0 = BLOCK_Y * blockDim.y + threadIdx.y;                           \
  const int idx = a0 * s0 + a1;
#define INTERIOR (a0 >= 1 && a0 <= N0 - 2 && a1 >= 1 && a1 <= N1 - 2)
#define IN_ARRAY (a0 < N0 && a1 < s0) // inside the padded array
#else
#define GRID_NODE                                                              \
  TILE_OR_GRID                                                                 \
  const int a2 = BLOCK_X * blockDim.x + threadIdx.x;                           \
  const int a1 = BLOCK_Y * blockDim.y + threadIdx.y;                           \
  const int a0 = BLOCK_Z * blockDim.z + threadIdx.z;                           \
  const int idx = a0 * s0 + a1 * s1 + a2;
#define INTERIOR                                                               \
  (a0 >= 1 && a0 <= N0 - 2 && a1 >= 1 && a1 <= N1 - 2 && a2 >= 1 &&            \
   a2 <= N2 - 2)
#define IN_ARRAY (a0 < N0 && a1 < N1 && a2 < s1)
#endif
#define INTERIOR_OR_RETURN                                                     \
  GRID_NODE                                                                    \
  if (!INTERIOR)                                                               \
    return;
