// Compile-time configuration (set via -D flags from grid.py and fracture.py):
//   USE_FLOAT
//   NDIM = 2 | 3
//   PERIODIC0, PERIODIC1, PERIODIC2   periodic axis, else a free face behind
//                                     one layer of void nodes
//   SPLIT   Amor's split: volumetric compression keeps its stiffness
// The preamble defines the material and step constants, the per-axis spacing
// tables and the face tractions.

#define NF (NDIM + 2) // displacement components, damage, history
#define DAMAGE NDIM
#define HISTORY (NDIM + 1)
#define NPAIR (NDIM == 2 ? 1 : 3)
// rows of a stress point: normal stresses, shear stresses, the node part of
// psi+, and the squared shear strains
#define SHEAR_ROW NDIM
#define PSI_ROW (NDIM + NPAIR)
#define GAMMA_ROW (NDIM + NPAIR + 1)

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

// the shear row of the axis pair (k, l), k < l: (0, 1), (0, 2), (1, 2)
#define PAIR(k, l) ((k) + (l) - 1)

// ------------------------------------- geometry
// a free axis keeps its outermost nodes as void, so its faces carry no stress
__device__ __forceinline__ bool solid(int a, int n, bool periodic) {
  return periodic || (a > 0 && a < n - 1);
}

// whether the point half a node up from a lies between two solid nodes
__device__ __forceinline__ bool solid_pair(int a, int n, bool periodic) {
  return periodic || (a > 0 && a < n - 2);
}

__device__ __forceinline__ bool solid_node(const int *A, const int *NN,
                                           const bool *P) {
  bool inside = true;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    inside = inside && solid(A[d], NN[d], P[d]);
  return inside;
}

// the shear point of (k, l) offset by (ok, ol) nodes: solid in its own plane
// and on a solid node along the remaining axis
__device__ __forceinline__ bool solid_shear(const int *A, const int *NN,
                                            const bool *P, int k, int l, int ok,
                                            int ol) {
  bool inside =
      solid_pair(A[k] + ok, NN[k], P[k]) && solid_pair(A[l] + ol, NN[l], P[l]);
#pragma unroll
  for (int m = 0; m < NDIM; m++)
    if (m != k && m != l)
      inside = inside && solid(A[m], NN[m], P[m]);
  return inside;
}

// the neighbour inside the body, the node itself across a free face, so the
// damage sees a zero-flux face
__device__ __forceinline__ int body_below(int idx, int a, int n, int s,
                                          bool periodic) {
  return periodic ? below(idx, a, n, s, true) : (a > 1 ? idx - s : idx);
}

__device__ __forceinline__ int body_above(int idx, int a, int n, int s,
                                          bool periodic) {
  return periodic ? above(idx, a, n, s, true) : (a < n - 2 ? idx + s : idx);
}

// one Jacobi sweep of the damage from its neighbours lo and hi along each axis,
// d itself in the viscous term: the local terms and the Laplacian's diagonal
// implicit, so no step size destabilizes it
__device__ __forceinline__ real_t relax(const real_t *lo, const real_t *hi,
                                        real_t d, real_t history) {
  real_t around = 0, diagonal = 0;
#pragma unroll
  for (int a = 0; a < NDIM; a++) {
    around += (lo[a] + hi[a]) * inv_h2(a);
    diagonal += 2 * inv_h2(a);
  }
  const real_t drive = 2 * history;
  const real_t next =
      (ETA_DT * d + drive - CRACK_THRESHOLD + CRACK_GRADIENT * around) /
      (ETA_DT + drive + CRACK_LINEAR + CRACK_GRADIENT * diagonal);
  return next > 1 ? real_t(1) : (next > d ? next : d); // irreversible
}

__device__ __forceinline__ real_t degradation(real_t d) {
  return (1 - RESIDUAL) * (1 - d) * (1 - d) + RESIDUAL;
}

// ------------------------------------- stress points
// the stresses of the node idx at A into point[row * cs]: the normal ones on
// the node, the shear ones half a node up both axes of each pair, the node
// part of psi+ and the squared shear strains
__device__ __forceinline__ void stresses(real_t *point, int cs,
                                         const real_t *__restrict__ src,
                                         int idx, const int *A, const int *NN,
                                         const int *S, const bool *P) {
  const real_t *own = src + (size_t)idx * NF;

  // normal strains on the node, each from its component one node down
  real_t eps[NDIM], tr = 0;
#pragma unroll
  for (int c = 0; c < NDIM; c++) {
    const int lo = below(idx, A[c], NN[c], S[c], P[c]);
    eps[c] = (own[c] - src[(size_t)lo * NF + c]) * inv_h(c);
    tr += eps[c];
  }
  const bool inside = solid_node(A, NN, P);
#ifdef SPLIT
  const real_t pos = tr > 0 ? tr : real_t(0), neg = tr - pos;
#else
  const real_t pos = tr, neg = 0;
#endif
  const real_t g = degradation(own[DAMAGE]);
  // psi+: the volumetric tension and the deviator, its shear part added later
  real_t psi = real_t(0.5) * BULK * pos * pos;
#if NDIM == 2
  psi += SHEAR * (tr / 3) * (tr / 3); // the plane strain deviator out of plane
#endif
#pragma unroll
  for (int c = 0; c < NDIM; c++) {
    const real_t dev = eps[c] - tr / 3;
    psi += SHEAR * dev * dev;
    const real_t sigma = g * (BULK * pos + 2 * SHEAR * dev) + BULK * neg;
    point[c * cs] = inside ? sigma : real_t(0);
  }
  point[PSI_ROW * cs] = inside ? psi : real_t(0);

  // shear strains half a node up both axes of each pair, degraded by the mean
  // damage of the four nodes around them
#pragma unroll
  for (int k = 0; k < NDIM - 1; k++)
#pragma unroll
    for (int l = k + 1; l < NDIM; l++) {
      const int up_k = above(idx, A[k], NN[k], S[k], P[k]);
      const int up_l = above(idx, A[l], NN[l], S[l], P[l]);
      const int up_kl = above(up_k, A[l], NN[l], S[l], P[l]);
      const real_t gamma = (src[(size_t)up_l * NF + k] - own[k]) * inv_h(l) +
                           (src[(size_t)up_k * NF + l] - own[l]) * inv_h(k);
      const real_t d =
          (own[DAMAGE] + src[(size_t)up_k * NF + DAMAGE] +
           src[(size_t)up_l * NF + DAMAGE] + src[(size_t)up_kl * NF + DAMAGE]) /
          4;
      const bool shear_inside = solid_shear(A, NN, P, k, l, 0, 0);
      const int v = PAIR(k, l);
      point[(SHEAR_ROW + v) * cs] =
          shear_inside ? degradation(d) * SHEAR * gamma : real_t(0);
      point[(GAMMA_ROW + v) * cs] = shear_inside ? gamma * gamma : real_t(0);
    }
}

// ------------------------------------------------------------------------------------
extern "C" {
__global__ void step_kernel(const real_t *__restrict__ src,
                            real_t *__restrict__ dst,
                            const int *__restrict__ clock,
                            real_t *__restrict__ relaxed, const int rs,
                            AXIS_ARGS) {
  extern __shared__ real_t ring[]; // stress points of three planes along 0
#if NDIM == 2
  const int NN[2] = {N0, N1}, S[2] = {s0, 1};
  const bool P[2] = {P0, P1};
  // a thread keeps one column across the planes, a halo of one each side
  const int plane = blockDim.x, p = threadIdx.x;
  const int col[2] = {0, int(blockIdx.x * (blockDim.x - 2) + threadIdx.x) - 1};
  const int step[2] = {0, 1};
  const bool halo = threadIdx.x == 0 || threadIdx.x == blockDim.x - 1;
  const int z0 = blockIdx.y * MARCH;
#else
  const int NN[3] = {N0, N1, N2}, S[3] = {s0, s1, 1};
  const bool P[3] = {P0, P1, P2};
  const int plane = blockDim.x * blockDim.y,
            p = threadIdx.y * blockDim.x + threadIdx.x;
  const int col[3] = {0, int(blockIdx.y * (blockDim.y - 2) + threadIdx.y) - 1,
                      int(blockIdx.x * (blockDim.x - 2) + threadIdx.x) - 1};
  const int step[3] = {0, int(blockDim.x), 1};
  const bool halo = threadIdx.x == 0 || threadIdx.x == blockDim.x - 1 ||
                    threadIdx.y == 0 || threadIdx.y == blockDim.y - 1;
  const int z0 = blockIdx.z * MARCH;
#endif
  constexpr int ROWS = NDIM + 2 * NPAIR + 1;
  const int slot = ROWS * plane, span = 3 * slot;
  const int z1 = min(z0 + MARCH, N0);
  int A[NDIM], across = 0;
  bool on_grid = !halo;
#pragma unroll
  for (int a = 1; a < NDIM; a++) {
    A[a] = wrap(col[a], NN[a], P[a]);
    on_grid = on_grid && col[a] < NN[a];
    across += A[a] * S[a];
  }

  // the stress points of plane z into its slot of the ring
  auto fill = [&](int z) {
    A[0] = wrap(z, N0, P0);
    stresses(ring + (z - z0 + 1) % 3 * slot + p, plane, src, A[0] * s0 + across,
             A, NN, S, P);
  };
  // the point above or below h along axis a, h itself across a free face
  auto up = [&](int h, int a) {
    return !P[a] && A[a] == NN[a] - 1 ? h
           : a == 0                   ? (h + slot) % span
                                      : h + step[a];
  };
  auto down = [&](int h, int a) {
    return !P[a] && A[a] == 0 ? h
           : a == 0           ? (h + 2 * slot) % span
                              : h - step[a];
  };
  // the face tractions ramp up over RISE_STEPS steps, then hold
  const real_t load =
      RISE_STEPS > 0 ? fmin(real_t(1), clock[0] / RISE_STEPS) : real_t(1);

  fill(z0 - 1);
  fill(z0);
  for (int z = z0; z < z1; z++) {
    fill(z + 1);
    __syncthreads();
    A[0] = z;
    if (on_grid) {
      const int idx = z * s0 + across;
      const int h = (z - z0 + 1) % 3 * slot + p;
      const real_t *own = src + (size_t)idx * NF;
      real_t *out = dst + (size_t)idx * NF; // step t - 1, overwritten by t + 1

      // leapfrog of each component, the divergence of the stress half a node
      // up c
#pragma unroll
      for (int c = 0; c < NDIM; c++) {
        real_t force =
            (ring[up(h, c) + c * plane] - ring[h + c * plane]) * inv_h(c);
#pragma unroll
        for (int l = 0; l < NDIM; l++) {
          if (l == c)
            continue;
          const int tau = (SHEAR_ROW + PAIR(min(c, l), max(c, l))) * plane;
          force += (ring[h + tau] - ring[down(h, l) + tau]) * inv_h(l);
        }
        // a face traction pulls on the components that cross the face's nodes
        bool pulled = !P[c];
#pragma unroll
        for (int m = 0; m < NDIM; m++)
          if (m != c)
            pulled = pulled && solid(A[m], NN[m], P[m]);
        if (pulled && A[c] == 0)
          force -= load * traction_low(c) * inv_h(c);
        if (pulled && A[c] == NN[c] - 2)
          force += load * traction_high(c) * inv_h(c);
        out[c] = 2 * own[c] - out[c] + DT2_RHO * force;
      }

      real_t d = own[DAMAGE], history = own[HISTORY];
      if (solid_node(A, NN, P)) {
        // psi+ at the node: its own part plus the mean squared shear strain of
        // the solid shear points around it
        real_t psi = ring[h + PSI_ROW * plane];
#pragma unroll
        for (int k = 0; k < NDIM - 1; k++)
#pragma unroll
          for (int l = k + 1; l < NDIM; l++) {
            const int g2 = (GAMMA_ROW + PAIR(k, l)) * plane;
            const int lo_k = down(h, k), lo_l = down(h, l);
            const int count = solid_shear(A, NN, P, k, l, 0, 0) +
                              solid_shear(A, NN, P, k, l, -1, 0) +
                              solid_shear(A, NN, P, k, l, 0, -1) +
                              solid_shear(A, NN, P, k, l, -1, -1);
            const real_t sum = ring[h + g2] + ring[lo_k + g2] +
                               ring[lo_l + g2] + ring[down(lo_k, l) + g2];
            psi += count > 0 ? real_t(0.5) * SHEAR * sum / count : real_t(0);
          }
        history = history > psi ? history : psi;

        real_t lo[NDIM], hi[NDIM];
#pragma unroll
        for (int a = 0; a < NDIM; a++) {
          lo[a] = src[(size_t)body_below(idx, A[a], NN[a], S[a], P[a]) * NF +
                      DAMAGE];
          hi[a] = src[(size_t)body_above(idx, A[a], NN[a], S[a], P[a]) * NF +
                      DAMAGE];
        }
        d = relax(lo, hi, d, history);
      }
      relaxed[(size_t)idx * rs] = d;
      out[HISTORY] = history;
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------
__global__ void sweep_kernel(const real_t *__restrict__ damage, const int ds,
                             const real_t *__restrict__ history,
                             real_t *__restrict__ dst, const int dst_s,
                             AXIS_ARGS) {
  // sweep k of plane w in slot w % 4 of level k, from the planes w - 1 .. w + 1
  // of level k - 1 written in the iterations before
  extern __shared__ real_t levels[];
#if NDIM == 2
  const int NN[2] = {N0, N1}, S[2] = {s0, 1};
  const bool P[2] = {P0, P1};
  const int plane = blockDim.x, p = threadIdx.x;
  const int t[2] = {0, int(threadIdx.x)}, width[2] = {0, int(blockDim.x)};
  const int col[2] = {0, int(blockIdx.x * (blockDim.x - 2 * DEPTH)) + t[1] -
                             DEPTH};
  const int step[2] = {0, 1};
  const int z0 = blockIdx.y * MARCH;
#else
  const int NN[3] = {N0, N1, N2}, S[3] = {s0, s1, 1};
  const bool P[3] = {P0, P1, P2};
  const int plane = blockDim.x * blockDim.y,
            p = threadIdx.y * blockDim.x + threadIdx.x;
  const int t[3] = {0, int(threadIdx.y), int(threadIdx.x)};
  const int width[3] = {0, int(blockDim.y), int(blockDim.x)};
  const int col[3] = {
      0, int(blockIdx.y * (blockDim.y - 2 * DEPTH)) + t[1] - DEPTH,
      int(blockIdx.x * (blockDim.x - 2 * DEPTH)) + t[2] - DEPTH};
  const int step[3] = {0, int(blockDim.x), 1};
  const int z0 = blockIdx.z * MARCH;
#endif
  const int z1 = min(z0 + MARCH, N0);

  // the thread's column across the planes, wrapped or clamped
  int A[NDIM], across = 0, depth = DEPTH;
  bool columns = true, on_grid = true;
#pragma unroll
  for (int a = 1; a < NDIM; a++) {
    A[a] = wrap(col[a], NN[a], P[a]);
    columns = columns && solid(A[a], NN[a], P[a]);
    depth = min(depth, min(t[a], width[a] - 1 - t[a]));
    on_grid = on_grid && col[a] < NN[a];
    across += A[a] * S[a];
  }
  on_grid = on_grid && depth == DEPTH;

  // each plane is loaded one iteration ahead, so the load overlaps a sweep
  real_t ahead = damage[(size_t)(wrap(z0 - DEPTH, N0, P0) * s0 + across) * ds];
#pragma unroll 1
  for (int q = z0 - DEPTH; q < z1 + 2 * DEPTH; q++) {
    levels[(q & 3) * plane + p] = ahead;
    ahead = damage[(size_t)(wrap(q + 1, N0, P0) * s0 + across) * ds];
#pragma unroll
    for (int k = 1; k <= DEPTH; k++) {
      // level k of plane w, valid k nodes inside the halo
      const int w = q - 2 * k;
      if (k > depth)
        continue;
      A[0] = wrap(w, N0, P0);
      const real_t *cur = levels + (k - 1) * 4 * plane;
      const int h = (w & 3) * plane + p;
      real_t d = cur[h];
      if (columns && solid(A[0], NN[0], P[0])) {
        real_t lo[NDIM], hi[NDIM];
        lo[0] = cur[!P[0] && A[0] <= 1 ? h : ((w - 1) & 3) * plane + p];
        hi[0] = cur[!P[0] && A[0] >= NN[0] - 2 ? h : ((w + 1) & 3) * plane + p];
#pragma unroll
        for (int a = 1; a < NDIM; a++) {
          lo[a] = cur[!P[a] && A[a] <= 1 ? h : h - step[a]];
          hi[a] = cur[!P[a] && A[a] >= NN[a] - 2 ? h : h + step[a]];
        }
        d = relax(lo, hi, d, history[(size_t)(A[0] * s0 + across) * NF]);
      }
      levels[k * 4 * plane + h] = d;
      if (k == DEPTH && on_grid && w >= z0 && w < z1)
        dst[(size_t)(w * s0 + across) * dst_s] = d;
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------
__global__ void tick_kernel(int *__restrict__ clock) { clock[0] += 1; }
}
