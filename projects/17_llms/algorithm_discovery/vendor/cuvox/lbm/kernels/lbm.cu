// Prepended by grid.compile_kernels: common.cuh, then velocities.preamble.
// Compile-time configuration this file responds to:
//   NDIM = 2 | 3
//   USE_FORCE
//   USE_BRINKMAN
//   USE_TILES
//   PERIODIC = bit d set for a periodic axis d
//   OUTFLOW = bit 2 d + side set for an outflow face
//   MOVING = bit 2 d + side set for a moving wall face
//   SLIP = bit 2 d + side set for a slip face (plain step only)
//   SCALAR (2D, plain step only): a scalar on the axis velocities, its
//     buoyancy the force
//   HELD = bit 2 d + side set for a face holding the scalar (with SCALAR)
//   NODAL_WALLS (plain step only): every solid node moves at its wall velocity
//   STORE_HALF
//   USE_MASK (3D half storage): a neighbour's flag read only where it bounces
//   WHOLE_SECTORS
//   STEPS, TILE0, TILE1, ROWS (2D): the blocked step, no other kernel
//   TILE_LIST, OPEN (2D, blocked): tiles from a list; tiles of fluid alone
//   DOUBLE_TILE (2D, blocked): a step reads one tile state and writes another
//   RECORD (2D, blocked): every state passed written, the walls per step
//   REFILLED_ONCE: refilled faces on one axis, transposed in the adjoint kernel
//   ADJOINT_BLOCK (2D, with STEPS, TILE0, TILE1): the blocked steady adjoint,
//     no other kernel
//   TRANSIENT (with ADJOINT_BLOCK): about the states of a transient instead
//   CUMULANT (D2Q9, D3Q27): the cumulant collision, omega_minus its bulk rate
//   THIRD_MAGIC (with CUMULANT): the third-order cumulants at the rate whose
//     product with the shear rate's is THIRD_MAGIC, with the force's share
//   PARAMETRIZED (with CUMULANT, D3Q27): the third-order rates and fourth-order
//     cumulants of Geier et al. 2017, limited by LIMITER

#ifndef PERIODIC
#define PERIODIC 0
#endif
#ifndef OUTFLOW
#define OUTFLOW 0
#endif
#ifndef MOVING
#define MOVING 0
#endif
#ifndef SLIP
#define SLIP 0
#endif
#ifndef HELD
#define HELD 0
#endif

// ---------------------------------------- storage
// populations stored as half the deviation times 2^14: full precision from 4e-9
#ifdef STORE_HALF
#include <cuda_fp16.h>
typedef __half store_t;
__device__ __forceinline__ real_t load(const __half v) {
  return __half2float(v) * (real_t)(1.0 / 16384);
}
__device__ __forceinline__ void save(__half &d, const real_t v) {
  d = __float2half_rn(v * 16384);
}
#else
typedef real_t store_t;
#endif
__device__ __forceinline__ real_t load(const real_t v) { return v; }
__device__ __forceinline__ void save(real_t &d, const real_t v) { d = v; }

// v as a store and a load give it back, so a path that keeps populations in
// registers rounds exactly where the plain step does
__device__ __forceinline__ real_t rounded(const real_t v) {
  store_t s;
  save(s, v);
  return load(s);
}
#define FLUID 0
#define SOLID 1
#define WALL 2 // flags from WALL on name a moving face, WALL + face

#if defined(USE_FORCE) || defined(SCALAR)
#define BODY_FORCE // a force on every node: the given one or the buoyancy
#endif
#if defined(BODY_FORCE) || defined(USE_BRINKMAN)
#define FORCED // some force acts, so the Guo source is compiled in
#endif
#ifdef SCALAR
#define QS (1 + 2 * NDIM) // the scalar's populations, after the flow's Q
#define STORED (Q + QS)
#else
#define STORED Q
#endif

// ---------------------------------- lattice helpers
// flat offset of velocity i on the padded grid
#if NDIM == 2
#define OFFSET(i) (c0(i) * s0 + c1(i))
#define NODE a0, a1, 0, N0, N1, 0, s0, 0
#else
#define OFFSET(i) (c0(i) * s0 + c1(i) * s1 + c2(i))
#define NODE a0, a1, a2, N0, N1, N2, s0, s1
#endif

// whether a velocity component's term is summed: 2D drops the zeros, whose
// 0 * v never folds away; 3D keeps them, its pair step scheduling faster
__device__ __forceinline__ bool summed(const int c) { return c || NDIM == 3; }

// every component, zeros included: the adjoint kernels round as they always did
__device__ __forceinline__ real_t cdot_full(const int i, const real_t v0,
                                            const real_t v1, const real_t v2) {
#if NDIM == 2
  return c0(i) * v0 + c1(i) * v1;
#else
  return c0(i) * v0 + c1(i) * v1 + c2(i) * v2;
#endif
}

// -0 + v folds to v, so cdot is exactly the sum of its summed terms
__device__ __forceinline__ real_t cdot(const int i, const real_t v0,
                                       const real_t v1, const real_t v2) {
  real_t s = -(real_t)0;
  if (summed(c0(i)))
    s += c0(i) * v0;
  if (summed(c1(i)))
    s += c1(i) * v1;
#if NDIM == 3
  if (summed(c2(i)))
    s += c2(i) * v2;
#endif
  return s;
}

// a pull across a periodic face lands on the image, never on the ghost
__device__ __forceinline__ int wrap(const int a, const int N,
                                    const int stride) {
  return a == 0 ? (N - 2) * stride : (a == N - 1 ? -(N - 2) * stride : 0);
}

// flat index of the node x - c_i that velocity i is pulled from
__device__ __forceinline__ int neighbour(const int i, const int idx,
                                         const int a0, const int a1,
                                         const int a2, const int N0,
                                         const int N1, const int N2,
                                         const int s0, const int s1) {
  int nb = idx - OFFSET(i);
#if PERIODIC & 1
  nb += wrap(a0 - c0(i), N0, s0);
#endif
#if NDIM == 2 && (PERIODIC & 2)
  nb += wrap(a1 - c1(i), N1, 1);
#elif NDIM == 3 && (PERIODIC & 2)
  nb += wrap(a1 - c1(i), N1, s1);
#endif
#if NDIM == 3 && (PERIODIC & 4)
  nb += wrap(a2 - c2(i), N2, 1);
#endif
  return nb;
}

// whether a lane of this thread's 32-byte sector steps, called by the whole
// warp: a partly written sector costs a read, so its other lanes write too
#ifdef WHOLE_SECTORS
__device__ __forceinline__ bool sector_stepped(const bool stepped) {
  const unsigned stepping = __ballot_sync(__activemask(), stepped);
  const int lane =
      (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) &
      31;
  const int span = 32 / sizeof(store_t);
  return (stepping >> (lane / span * span)) & ((1u << span) - 1);
}
#else
__device__ __forceinline__ bool sector_stepped(const bool) { return false; }
#endif

// whether a node beside face (d, side) borders a wall there: a face neither
// periodic nor an outflow
#define WALL_LAYER(d, side, beside)                                            \
  (!((PERIODIC >> (d)) & 1) && !((OUTFLOW >> (2 * (d) + (side))) & 1) &&       \
   (beside))

// whether the node borders a moving wall face, the only place flags >= WALL sit
__device__ __forceinline__ bool beside_moving(const int a0, const int a1,
                                              const int a2, const int N0,
                                              const int N1, const int N2,
                                              const int, const int) {
  const bool beside[6] = {a0 == 1,      a0 == N0 - 2, a1 == 1,
                          a1 == N1 - 2, a2 == 1,      a2 == N2 - 2};
  bool walled = false;
#pragma unroll
  for (int face = 0; face < 6; ++face)
    walled |= ((MOVING >> face) & 1) && beside[face];
  return walled;
}

// whether x - c_i is fluid, from the node's mask where there is one
#ifdef USE_MASK
#define FLUID_NEIGHBOUR(i) (!((closed >> (i)) & 1))
#else
#define FLUID_NEIGHBOUR(i) (flags[nb] == FLUID)
#endif

// the node's mask: bit i set where x - c_i is not fluid
__device__ __forceinline__ unsigned
closed_mask(const unsigned char *__restrict__ flags, const int idx,
            const int a0, const int a1, const int a2, const int N0,
            const int N1, const int N2, const int s0, const int s1) {
  unsigned closed = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1);
    closed |= (unsigned)(flags[nb] != FLUID) << i;
  }
  return closed;
}

// pull: f_i(x) = f*_i(x - c_i), bounced back where x - c_i is solid
template <typename T>
__device__ __forceinline__ void
pull(real_t *g, const T *__restrict__ src,
     const unsigned char *__restrict__ flags, const real_t *__restrict__ wall_u,
     const int idx, const long long n, const int a0, const int a1, const int a2,
     const int N0, const int N1, const int N2, const int s0, const int s1,
     const unsigned closed) {
#ifdef USE_MASK
  // bit i of `closed`: x - c_i is not fluid; a node in the fluid just loads
  if (!closed) {
#pragma unroll
    for (int i = 0; i < Q; ++i)
      g[i] =
          load(src[i * n + neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1)]);
    return;
  }
#endif
  const bool walled = beside_moving(a0, a1, a2, N0, N1, N2, s0, s1);
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1);
    if (FLUID_NEIGHBOUR(i))
      g[i] = load(src[i * n + nb]);
    else {
      g[i] = load(src[opp(i) * n + idx]); // halfway bounce-back
      if (walled && flags[nb] >= WALL) {
        const real_t *uw = wall_u + (flags[nb] - WALL) * NDIM;
        g[i] += 6 * w(i) * cdot(i, uw[0], uw[1], NDIM == 3 ? uw[2] : 0);
      }
    }
  }
}

#ifdef NODAL_WALLS
// the bounce-back off a solid node x - c_i moving at its wall velocity v: f_i
// gains 6 w_i c_i . v
__device__ __forceinline__ void
move_solids(real_t *g, const unsigned char *__restrict__ flags,
            const real_t *__restrict__ wall_v, const int idx,
            const long long n, const int a0, const int a1, const int a2,
            const int N0, const int N1, const int N2, const int s0,
            const int s1) {
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1);
    if (flags[nb] != FLUID)
      g[i] += 6 * w(i) *
              cdot(i, wall_v[nb], wall_v[n + nb],
                   NDIM == 3 ? wall_v[2 * n + nb] : 0);
  }
}
#endif

#if SLIP
// the velocity c_i mirrored across axis d
__device__ __forceinline__ int mirror(const int i, const int d) {
  int m = i;
#pragma unroll
  for (int j = 0; j < Q; ++j) {
    bool same = c0(j) == (d == 0 ? -c0(i) : c0(i)) &&
                c1(j) == (d == 1 ? -c1(i) : c1(i));
#if NDIM == 3
    same = same && c2(j) == (d == 2 ? -c2(i) : c2(i));
#endif
    if (same)
      m = j;
  }
  return m;
}

// specular reflection off a slip face: a population pulled from beyond it
// comes mirrored from the tangential neighbour, bounced back where that is
// solid; one along the normal stays bounced back
template <typename T>
__device__ __forceinline__ void
reflect(real_t *g, const T *__restrict__ src,
        const unsigned char *__restrict__ flags, const int idx,
        const long long n, const int a0, const int a1, const int a2,
        const int N0, const int N1, const int N2, const int s0, const int s1) {
  const int a[3] = {a0, a1, a2}, N[3] = {N0, N1, N2};
  const int s[3] = {s0, NDIM == 3 ? s1 : 1, 1};
#pragma unroll
  for (int face = 0; face < 2 * NDIM; ++face) {
    const int d = face / 2, inward = face % 2 ? -1 : 1;
    if (!((SLIP >> face) & 1) || a[d] != (face % 2 ? N[d] - 2 : 1))
      continue;
#pragma unroll
    for (int i = 0; i < Q; ++i) {
#if NDIM == 3
      const int c = d == 0 ? c0(i) : (d == 1 ? c1(i) : c2(i));
#else
      const int c = d == 0 ? c0(i) : c1(i);
#endif
      if (c != inward || mirror(i, d) == opp(i))
        continue;
      const int y =
          neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1) + c * s[d];
      if (flags[y] == FLUID)
        g[i] = load(src[mirror(i, d) * n + y]);
    }
  }
}
#endif

// --------------------------------------- collision
// the moments of the pulled deviations g = f - w: rho - 1, rho and the
// velocity, which carries half the force F and half the Brinkman drag -a u
__device__ __forceinline__ void velocity(const real_t *g, const real_t F0,
                                         const real_t F1, const real_t F2,
                                         const real_t a, real_t &drho,
                                         real_t &rho, real_t &u0, real_t &u1,
                                         real_t &u2) {
  real_t j0 = 0, j1 = 0, j2 = 0;
  drho = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    drho += g[i];
    if (summed(c0(i)))
      j0 += c0(i) * g[i];
    if (summed(c1(i)))
      j1 += c1(i) * g[i];
#if NDIM == 3
    if (summed(c2(i)))
      j2 += c2(i) * g[i];
#endif
  }
#ifdef BODY_FORCE
  j0 += F0 / 2; // Guo: half the force enters the velocity
  j1 += F1 / 2;
  j2 += F2 / 2;
#endif
  rho = 1 + drho;
#ifdef USE_BRINKMAN
  const real_t D = rho + a / 2; // the half of -a u solved into the velocity
#else
  const real_t D = rho;
#endif
  u0 = j0 / D, u1 = j1 / D, u2 = j2 / D;
}

#ifdef CUMULANT
// --------------------------------- cumulant collision
// the slot of velocity (x, y, z), a constant once the callers' loops unroll
__device__ __forceinline__ int slot(const int x, const int y, const int z) {
  int s = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i)
#if NDIM == 3
    if (c0(i) == x && c1(i) == y && c2(i) == z)
#else
    if (c0(i) == x && c1(i) == y)
#endif
      s = i;
  return s;
}

// one axis's rest weight of velocity k - 1, the rest's moment of order k
__device__ __forceinline__ real_t line_weight(const int k) {
  return k == 1 ? (real_t)2 / 3 : (real_t)1 / 6;
}
__device__ __forceinline__ real_t rest_moment(const int k) {
  return k == 0 ? (real_t)1 : k == 1 ? (real_t)0 : (real_t)1 / 3;
}

// a line of deviations at velocities -1, 0, 1, whose rest sums to W, into its
// central moments of orders 0, 1, 2 about u, as deviations from the rest's
__device__ __forceinline__ void to_central(real_t &m, real_t &z, real_t &p,
                                           const real_t u, const real_t W) {
  const real_t s = p + m, d = p - m;
  const real_t d0 = s + z, m0 = d0 + W;
  m = d0;
  z = d - u * m0;
  p = s - 2 * u * d + u * u * m0;
}

// to_central inverted
__device__ __forceinline__ void from_central(real_t &m, real_t &z, real_t &p,
                                             const real_t u, const real_t W) {
  const real_t d0 = m, d1 = z, d2 = p, m0 = d0 + W;
  z = d0 - u * u * m0 - 2 * u * d1 - d2;
  p = ((u * u + u) * m0 + (2 * u + 1) * d1 + d2) / 2;
  m = ((u * u - u) * m0 + (2 * u - 1) * d1 + d2) / 2;
}

#if defined(THIRD_MAGIC) || defined(PARAMETRIZED)
// ----------------------------------- cumulant variants
#if defined(PARAMETRIZED) && NDIM == 2
#error "PARAMETRIZED is the D3Q27 collision"
#endif
// the force on the third-order moments: the body force less the drag
__device__ __forceinline__ real_t total_force(const real_t F, const real_t a,
                                              const real_t u) {
#ifdef USE_BRINKMAN
  return F - a * u;
#else
  return F;
#endif
}

#ifdef THIRD_MAGIC
// the third-order rate whose product with omega's is THIRD_MAGIC
__device__ __forceinline__ real_t third_rate(const real_t omega) {
  return 1 / ((real_t)THIRD_MAGIC / (1 / omega - (real_t)0.5) + (real_t)0.5);
}
#endif

#if NDIM == 3
#ifdef PARAMETRIZED
// a rate drawn toward 1 where the cumulant c it relaxes is large
__device__ __forceinline__ real_t limited(const real_t w, const real_t c,
                                          const real_t rho) {
  return w + (1 - w) * fabs(c) / (rho * (real_t)LIMITER + fabs(c));
}
#endif

// the relaxed third-order cumulants c3 (120, 102, 210, 012, 201, 021, 111) and
// fourth-order c4 (220, 202, 022, 211, 121, 112) from the pre-collision k
__device__ __forceinline__ void
relax_higher(const real_t (&k)[3][3][3], real_t *c3, real_t *c4,
             const real_t rho, const real_t w, const real_t wb,
             const real_t dxux, const real_t dyuy, const real_t dzuz,
             const real_t G0, const real_t G1, const real_t G2) {
  const real_t pre[7] = {k[1][2][0], k[1][0][2], k[2][1][0], k[0][1][2],
                         k[2][0][1], k[0][2][1], k[1][1][1]};
#ifdef THIRD_MAGIC
  const real_t w3 = third_rate(w), s = (1 - w3 / 2) / 3;
  const real_t G[3] = {G0, G1, G2};
#pragma unroll
  for (int p = 0; p < 6; ++p)
    c3[p] = (1 - w3) * pre[p] + s * G[p / 2];
  c3[6] = (1 - w3) * pre[6];
#pragma unroll
  for (int p = 0; p < 6; ++p)
    c4[p] = 0;
#else
  // the rates as functions of w and wb, and A, B times 1 / w - 1 / 2
  const real_t ww = w * w, wwb = w * wb, bb = wb * wb;
  const real_t w3 = 8 * (w - 2) * (wb * (3 * w - 1) - 5 * w) /
                    (8 * (5 - 2 * w) * w + wb * (8 + w * (9 * w - 26)));
  const real_t w4 = 8 * (w - 2) * (w + wb * (3 * w - 7)) /
                    (wb * (56 - 42 * w + 9 * ww) - 8 * w);
  const real_t w5 =
      24 * (w - 2) *
      (4 * ww + wwb * (18 - 13 * w) + bb * (2 + w * (6 * w - 11))) /
      (16 * ww * (w - 6) - 2 * wwb * (216 + 5 * w * (9 * w - 46)) +
       bb * (w * (3 * w - 10) * (15 * w - 28) - 48));
  const real_t g =
      (1 / w - (real_t)0.5) / ((w - wb) * (wb * (2 + 3 * w) - 8 * w));
  const real_t A =
      g * (4 * ww + 2 * wwb * (w - 6) + bb * (w * (10 - 3 * w) - 4));
  const real_t B =
      g / 3 *
      (4 * wwb * (9 * w - 16) - 4 * ww - 2 * bb * (2 + 9 * w * (w - 2)));

  // sums and differences of each pair at w3 and w4, each limited
#pragma unroll
  for (int p = 0; p < 6; p += 2) {
    const real_t plus = pre[p] + pre[p + 1], minus = pre[p] - pre[p + 1];
    const real_t P = (1 - limited(w3, plus, rho)) * plus;
    const real_t M = (1 - limited(w4, minus, rho)) * minus;
    c3[p] = (P + M) / 2, c3[p + 1] = (P - M) / 2;
  }
  c3[6] = (1 - limited(w5, pre[6], rho)) * pre[6];

  // the fourth order from the strain rate the second order gives
  const real_t diagonal = -2 * A * rho / 3;
  c4[0] = diagonal * (dxux + dyuy), c4[1] = diagonal * (dxux + dzuz);
  c4[2] = diagonal * (dyuy + dzuz);
  c4[3] = B * w * k[0][1][1], c4[4] = B * w * k[1][0][1];
  c4[5] = B * w * k[1][1][0];
#endif
}

// the central moments of orders three to six from the relaxed cumulants c3 and
// c4 of relax_higher, on top of the Gaussian ones of the relaxed second
// moments xx, yy, zz (deviations), xy (D), xz (E), yz (G)
__device__ __forceinline__ void
add_cumulants(real_t (&k)[3][3][3], const real_t *c3, const real_t *c4,
              const real_t rho, const real_t A, const real_t B, const real_t C,
              const real_t D, const real_t E, const real_t G) {
  const real_t third = (real_t)1 / 3;
  const real_t xx = third + A, yy = third + B, zz = third + C;
  k[1][2][0] = c3[0], k[1][0][2] = c3[1], k[2][1][0] = c3[2];
  k[0][1][2] = c3[3], k[2][0][1] = c3[4], k[0][2][1] = c3[5];
  k[1][1][1] = c3[6];
  k[2][2][0] += c4[0], k[2][0][2] += c4[1], k[0][2][2] += c4[2];
  k[2][1][1] += c4[3], k[1][2][1] += c4[4], k[1][1][2] += c4[5];
  k[2][2][1] = (xx * c3[5] + yy * c3[4] + 4 * D * c3[6] + 2 * E * c3[0] +
                2 * G * c3[2]) /
               rho;
  k[2][1][2] = (xx * c3[3] + zz * c3[2] + 4 * E * c3[6] + 2 * D * c3[1] +
                2 * G * c3[4]) /
               rho;
  k[1][2][2] = (yy * c3[1] + zz * c3[0] + 4 * G * c3[6] + 2 * D * c3[3] +
                2 * E * c3[5]) /
               rho;
  k[2][2][2] += (xx * c4[2] + yy * c4[1] + zz * c4[0] +
                 4 * (D * c4[5] + E * c4[4] + G * c4[3]) +
                 2 * (c3[0] * c3[1] + c3[2] * c3[3] + c3[4] * c3[5]) +
                 4 * c3[6] * c3[6]) /
                rho;
}
#endif
#endif

// cumulant collision of the pulled deviations g into out: the shear at
// omega_plus, the trace at omega_bulk with the Galilean correction, every
// higher cumulant to zero; the force F and the drag -a u shift the velocity by
// half and the first central moments by all; out may be g
__device__ __forceinline__ void
collide(const real_t *g, real_t *out, const real_t omega_plus,
        const real_t omega_bulk, const real_t F0, const real_t F1,
        const real_t F2, const real_t a) {
  real_t drho, rho, u0, u1, u2;
  velocity(g, F0, F1, F2, a, drho, rho, u0, u1, u2);
  const real_t w = omega_plus, wb = omega_bulk;
#if NDIM == 2
  // central moments k[i][j] of orders i, j, as deviations from the rest's
  real_t k[3][3];
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      k[x][y] = g[slot(x - 1, y - 1, 0)];
#pragma unroll
  for (int x = 0; x < 3; ++x)
    to_central(k[x][0], k[x][1], k[x][2], u1, line_weight(x));
#pragma unroll
  for (int j = 0; j < 3; ++j)
    to_central(k[0][j], k[1][j], k[2][j], u0, rest_moment(j));

  // the momentum gains the force, the diagonal toward rho / 3 each
  k[1][0] = -k[1][0], k[0][1] = -k[0][1];
  const real_t xy = k[2][0] - k[0][2], trace = k[2][0] + k[0][2] - 2 * drho / 3;
  const real_t dxux = -(real_t)0.75 / rho * (w * xy + wb * trace);
  const real_t dyuy = dxux + (real_t)1.5 / rho * w * xy;
  const real_t xx = u0 * u0 * dxux, yy = u1 * u1 * dyuy;
  const real_t xy1 = (1 - w) * xy - 3 * rho * (1 - w / 2) * (xx - yy);
  const real_t trace1 =
      (1 - wb) * trace + 2 * drho / 3 - 3 * rho * (1 - wb / 2) * (xx + yy);
  const real_t A = (trace1 + xy1) / 2, B = A - xy1, C = (1 - w) * k[1][1];
  k[2][0] = A, k[0][2] = B, k[1][1] = C;
#ifdef THIRD_MAGIC
  const real_t w3 = third_rate(w), s = (1 - w3 / 2) / 3;
  k[2][1] = (1 - w3) * k[2][1] + s * total_force(F1, a, u1);
  k[1][2] = (1 - w3) * k[1][2] + s * total_force(F0, a, u0);
#else
  k[2][1] = 0, k[1][2] = 0;
#endif
  k[2][2] = ((A + B) / 3 + A * B + 2 * C * C - drho / 9) / rho;

#pragma unroll
  for (int j = 0; j < 3; ++j)
    from_central(k[0][j], k[1][j], k[2][j], u0, rest_moment(j));
#pragma unroll
  for (int x = 0; x < 3; ++x)
    from_central(k[x][0], k[x][1], k[x][2], u1, line_weight(x));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      out[slot(x - 1, y - 1, 0)] = k[x][y];
#else
  // central moments k[i][j][l] of orders i, j, l, as deviations from the rest's
  real_t k[3][3][3];
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
#pragma unroll
      for (int z = 0; z < 3; ++z)
        k[x][y][z] = g[slot(x - 1, y - 1, z - 1)];
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      to_central(k[x][y][0], k[x][y][1], k[x][y][2], u2,
                 line_weight(x) * line_weight(y));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      to_central(k[x][0][l], k[x][1][l], k[x][2][l], u1,
                 line_weight(x) * rest_moment(l));
#pragma unroll
  for (int j = 0; j < 3; ++j)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      to_central(k[0][j][l], k[1][j][l], k[2][j][l], u0,
                 rest_moment(j) * rest_moment(l));

  // the momentum gains the force, the diagonal toward rho / 3 each
  k[1][0][0] = -k[1][0][0], k[0][1][0] = -k[0][1][0];
  k[0][0][1] = -k[0][0][1];
  const real_t xy = k[2][0][0] - k[0][2][0], xz = k[2][0][0] - k[0][0][2];
  const real_t trace = k[2][0][0] + k[0][2][0] + k[0][0][2] - drho;
  const real_t dxux = -(real_t)0.5 / rho * (w * (xy + xz) + wb * trace);
  const real_t dyuy = dxux + (real_t)1.5 / rho * w * xy;
  const real_t dzuz = dxux + (real_t)1.5 / rho * w * xz;
  const real_t xx = u0 * u0 * dxux, yy = u1 * u1 * dyuy, zz = u2 * u2 * dzuz;
  const real_t xy1 = (1 - w) * xy - 3 * rho * (1 - w / 2) * (xx - yy);
  const real_t xz1 = (1 - w) * xz - 3 * rho * (1 - w / 2) * (xx - zz);
  const real_t trace1 =
      (1 - wb) * trace + drho - 3 * rho * (1 - wb / 2) * (xx + yy + zz);
  const real_t A = (trace1 + xy1 + xz1) / 3, B = A - xy1, C = A - xz1;
  const real_t D = (1 - w) * k[1][1][0], E = (1 - w) * k[1][0][1];
  const real_t G = (1 - w) * k[0][1][1];
#if defined(THIRD_MAGIC) || defined(PARAMETRIZED)
  real_t c3[7], c4[6];
  relax_higher(k, c3, c4, rho, w, wb, dxux, dyuy, dzuz, total_force(F0, a, u0),
               total_force(F1, a, u1), total_force(F2, a, u2));
#endif
  k[2][0][0] = A, k[0][2][0] = B, k[0][0][2] = C;
  k[1][1][0] = D, k[1][0][1] = E, k[0][1][1] = G;

  // the third and fifth orders to zero, the fourth and sixth to the products
  // of the second the zero cumulants leave
  k[2][1][0] = 0, k[2][0][1] = 0, k[1][2][0] = 0, k[0][2][1] = 0;
  k[1][0][2] = 0, k[0][1][2] = 0, k[1][1][1] = 0;
  k[2][2][1] = 0, k[2][1][2] = 0, k[1][2][2] = 0;
  const real_t third = (real_t)1 / 3;
  k[2][2][0] = ((A + B) / 3 + A * B + 2 * D * D - drho / 9) / rho;
  k[2][0][2] = ((A + C) / 3 + A * C + 2 * E * E - drho / 9) / rho;
  k[0][2][2] = ((B + C) / 3 + B * C + 2 * G * G - drho / 9) / rho;
  k[2][1][1] = ((third + A) * G + 2 * D * E) / rho;
  k[1][2][1] = ((third + B) * E + 2 * D * G) / rho;
  k[1][1][2] = ((third + C) * D + 2 * E * G) / rho;
  k[2][2][2] = ((A + B + C) / 9 + (A * B + A * C + B * C) / 3 + A * B * C -
                (2 * drho + drho * drho) / 27 + 2 * (third + A) * G * G +
                2 * (third + B) * E * E + 2 * (third + C) * D * D +
                8 * D * E * G) /
               (rho * rho);
#if defined(THIRD_MAGIC) || defined(PARAMETRIZED)
  add_cumulants(k, c3, c4, rho, A, B, C, D, E, G);
#endif

#pragma unroll
  for (int j = 0; j < 3; ++j)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      from_central(k[0][j][l], k[1][j][l], k[2][j][l], u0,
                   rest_moment(j) * rest_moment(l));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      from_central(k[x][0][l], k[x][1][l], k[x][2][l], u1,
                   line_weight(x) * rest_moment(l));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      from_central(k[x][y][0], k[x][y][1], k[x][y][2], u2,
                   line_weight(x) * line_weight(y));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
#pragma unroll
      for (int z = 0; z < 3; ++z)
        out[slot(x - 1, y - 1, z - 1)] = k[x][y][z];
#endif
}
#else
// two-relaxation-time collision of the pulled deviations g into out, with the
// Guo source of the force F and the Brinkman drag -a u; out may be g, since
// each pair is read before it is written
__device__ __forceinline__ void
collide(const real_t *g, real_t *out, const real_t omega_plus,
        const real_t omega_minus, const real_t F0, const real_t F1,
        const real_t F2, const real_t a) {
  real_t drho, rho, u0, u1, u2;
  velocity(g, F0, F1, F2, a, drho, rho, u0, u1, u2);
#if NDIM == 3
  const real_t uu = (real_t)1.5 * (u0 * u0 + u1 * u1 + u2 * u2);
#else
  const real_t uu = (real_t)1.5 * (u0 * u0 + u1 * u1);
#endif
#ifdef FORCED
#ifdef USE_BRINKMAN
  const real_t G0 = F0 - a * u0, G1 = F1 - a * u1, G2 = F2 - a * u2;
#else
  const real_t G0 = F0, G1 = F1, G2 = F2;
#endif
  const real_t uG = 3 * (u0 * G0 + u1 * G1 + u2 * G2);
#endif

  // two-relaxation-time collision, once per (i, opp(i)) pair
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    if (opp(i) < i)
      continue;
    const real_t gi = g[i], go = g[opp(i)];
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    const real_t eq_plus = w(i) * (drho + rho * ((real_t)0.5 * cu * cu - uu));
    const real_t eq_minus = w(i) * rho * cu;
    const real_t sym = omega_plus * ((gi + go) / 2 - eq_plus);
    const real_t asym = omega_minus * ((gi - go) / 2 - eq_minus);
    real_t plus = gi - sym, minus = go - sym; // the pair, before the source
#ifdef FORCED
    const real_t cG = 3 * cdot(i, G0, G1, G2);
    const real_t source_plus = w(i) * (1 - omega_plus / 2) * (cu * cG - uG);
    const real_t source_minus = w(i) * (1 - omega_minus / 2) * cG;
    plus += source_plus + source_minus;
    minus += source_plus - source_minus;
#endif
    out[i] = plus - asym;
    out[opp(i)] = minus + asym;
  }
}
#endif

#ifdef SCALAR
// ----------------------------------------- scalar
// weights of the scalar's velocities, D2Q5: rest 1/3, the axes 1/6
__device__ __forceinline__ real_t ws(const int i) {
  return i == 0 ? (real_t)1 / 3 : (real_t)1 / 6;
}

// the HELD face that axis velocity i enters node (a0, a1) through, -1 for none;
// axis d, low for c_d = 1
__device__ __forceinline__ int
held_face(const int i, const int a0, const int a1, const int N0, const int N1) {
  const int d = c0(i) ? 0 : 1, c = c0(i) ? c0(i) : c1(i);
  const int face = 2 * d + (c < 0), a = d ? a1 : a0, N = d ? N1 : N0;
  return i && ((HELD >> face) & 1) && a == (c > 0 ? 1 : N - 2) ? face : -1;
}

// pull of the scalar's populations h, bounced back where x - c_i is solid and
// anti-bounced back to the value of a HELD face that c_i crosses
template <typename T>
__device__ __forceinline__ void
pull_scalar(real_t *h, const T *__restrict__ src,
            const unsigned char *__restrict__ flags,
            const real_t *__restrict__ held, const int idx, const long long n,
            const int a0, const int a1, const int a2, const int N0,
            const int N1, const int N2, const int s0, const int s1) {
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    const int nb = neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1);
    if (flags[nb] == FLUID)
      h[i] = load(src[i * n + nb]);
    else {
      h[i] = load(src[opp(i) * n + idx]);
      const int face = held_face(i, a0, a1, N0, N1);
      if (face >= 0)
        h[i] = 2 * ws(i) * held[face] - h[i];
    }
  }
}

// two-relaxation-time collision of the scalar's populations h toward
// ws_i T (1 + 3 c_i . u), the antisymmetric rate setting the diffusivity
__device__ __forceinline__ void collide_scalar(const real_t *h, real_t *out,
                                               const real_t T, const real_t u0,
                                               const real_t u1, const real_t u2,
                                               const real_t omega_plus,
                                               const real_t omega_minus) {
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    if (opp(i) < i)
      continue;
    const real_t hi = h[i], ho = h[opp(i)];
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    const real_t sym = omega_plus * ((hi + ho) / 2 - ws(i) * T);
    const real_t asym = omega_minus * ((hi - ho) / 2 - ws(i) * T * cu);
    out[i] = hi - sym - asym;
    out[opp(i)] = ho - sym + asym;
  }
}

// the flow's deviations g collided into out under the buoyancy b (T - T0) of
// the scalar's populations h, and h into hs with the flow's velocity
__device__ __forceinline__ void
collide_buoyant(const real_t *g, real_t *out, const real_t *h, real_t *hs,
                const real_t omega_plus, const real_t omega_minus,
                const real_t omega_s_plus, const real_t omega_s_minus,
                const real_t b0, const real_t b1, const real_t reference,
                const real_t a) {
  real_t T = 0;
#pragma unroll
  for (int i = 0; i < QS; ++i)
    T += h[i];
  const real_t B0 = b0 * (T - reference), B1 = b1 * (T - reference);
  real_t drho, rho, u0, u1, u2;
  collide(g, out, omega_plus, omega_minus, B0, B1, 0, a);
  velocity(g, B0, B1, 0, a, drho, rho, u0, u1, u2);
  collide_scalar(h, hs, T, u0, u1, u2, omega_s_plus, omega_s_minus);
}
#endif

// the outflow ghost from its image g: density reset to 1, the rest extrapolated
__device__ __forceinline__ void outflow(const real_t *g, real_t *out) {
  real_t drho = 0, j0 = 0, j1 = 0, j2 = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    drho += g[i];
    if (summed(c0(i)))
      j0 += c0(i) * g[i];
    if (summed(c1(i)))
      j1 += c1(i) * g[i];
#if NDIM == 3
    if (summed(c2(i)))
      j2 += c2(i) * g[i];
#endif
  }
  const real_t rho = 1 + drho;
  const real_t u0 = j0 / rho, u1 = j1 / rho, u2 = j2 / rho;
  const real_t uu = (real_t)1.5 * (u0 * u0 + u1 * u1 + u2 * u2);

  // feq(1, u) - feq(rho, u) onto the image
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    out[i] = g[i] - w(i) * drho * (1 + cu + (real_t)0.5 * cu * cu - uu);
  }
}

// the adjoint's roundings written out in 2D float32, so that every kernel
// transposing the step rounds alike whatever nvcc would contract
#if NDIM == 2 && defined(USE_FLOAT)
#define PINNED
#define MUL_RN __fmul_rn
#define ADD_RN __fadd_rn
#define SUB_RN __fsub_rn
#define FMA_RN __fmaf_rn
#define DIV_RN(a, b) __fmul_rn(a, __fdividef(1.f, b)) // as div.approx rounds
#endif

// the outflow refill transposed: the ghost's adjoint l, against the image
// populations g it was refilled from, adds l_i + drho_bar + c_i . jb there
__device__ __forceinline__ void
outflow_adjoint(const real_t *__restrict__ g, const long long ng,
                const real_t *__restrict__ l, const long long nl,
                real_t &drho_bar, real_t &jb0, real_t &jb1, real_t &jb2) {
  real_t drho = 0, j0 = 0, j1 = 0, j2 = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t gi = g[i * ng];
    drho += gi;
    j0 += c0(i) * gi;
    j1 += c1(i) * gi;
#if NDIM == 3
    j2 += c2(i) * gi;
#endif
  }
  const real_t rho = 1 + drho;
#ifdef PINNED
  const real_t u0 = DIV_RN(j0, rho), u1 = DIV_RN(j1, rho);
  const real_t uu = MUL_RN(FMA_RN(u0, u0, MUL_RN(u1, u1)), 1.5f);

  // reverse of ghost = image - w drho E(u), E = 1 + cu + cu^2 / 2 - uu
  real_t L = 0, A0 = 0, A1 = 0;
  drho_bar = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t wl = MUL_RN(l[i * nl], w(i));
    const real_t cu = MUL_RN(cdot(i, u0, u1, 0), 3.f), cu1 = ADD_RN(cu, 1.f);
    const real_t E = SUB_RN(FMA_RN(cu, MUL_RN(cu, 0.5f), cu1), uu);
    drho_bar = SUB_RN(drho_bar, MUL_RN(wl, E));
    L = ADD_RN(L, wl);
    const real_t wa = MUL_RN(wl, cu1);
    if (c0(i))
      A0 = c0(i) > 0 ? ADD_RN(A0, wa) : SUB_RN(A0, wa);
    if (c1(i))
      A1 = c1(i) > 0 ? ADD_RN(A1, wa) : SUB_RN(A1, wa);
  }
  const real_t ub0 = MUL_RN(MUL_RN(drho, -3.f), SUB_RN(A0, MUL_RN(L, u0)));
  const real_t ub1 = MUL_RN(MUL_RN(drho, -3.f), SUB_RN(A1, MUL_RN(L, u1)));
  drho_bar = SUB_RN(drho_bar, DIV_RN(FMA_RN(u0, ub0, MUL_RN(u1, ub1)), rho));
  jb0 = DIV_RN(ub0, rho);
  jb1 = DIV_RN(ub1, rho);
  jb2 = 0;
#else
  const real_t u0 = j0 / rho, u1 = j1 / rho, u2 = j2 / rho;
  const real_t uu = (real_t)1.5 * (u0 * u0 + u1 * u1 + u2 * u2);

  // reverse of ghost = image - w drho E(u), E = 1 + cu + cu^2 / 2 - uu
  real_t L = 0, A0 = 0, A1 = 0, A2 = 0;
  drho_bar = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t wl = w(i) * l[i * nl];
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    drho_bar -= wl * (1 + cu + (real_t)0.5 * cu * cu - uu);
    L += wl;
    A0 += wl * (1 + cu) * c0(i);
    A1 += wl * (1 + cu) * c1(i);
#if NDIM == 3
    A2 += wl * (1 + cu) * c2(i);
#endif
  }
  const real_t ub0 = -3 * drho * (A0 - L * u0);
  const real_t ub1 = -3 * drho * (A1 - L * u1);
  const real_t ub2 = -3 * drho * (A2 - L * u2);
  drho_bar -= (ub0 * u0 + ub1 * u1 + ub2 * u2) / rho; // u = j / rho
  jb0 = ub0 / rho;
  jb1 = ub1 / rho;
  jb2 = ub2 / rho;
#endif
}

// ------------------------------------ temporal blocking
#ifdef STEPS
#define C0 (TILE0 - 2 * STEPS) // core of a tile, the nodes it writes back
#define C1 (TILE1 - 2 * STEPS)
#define NODES (TILE0 / ROWS) // a thread's nodes along axis 0, ROWS apart
#define SH(i, x, y) sh[((i) * TILE0 + (x)) * TILE1 + (y)]
#define NEXT(i, x, y) next[((i) * TILE0 + (x)) * TILE1 + (y)]

// the node at virtual coordinate v: its image across a periodic face, -1
// beyond a non-periodic ghost
__device__ __forceinline__ int real_node(const int v, const int N,
                                         const bool periodic) {
  if (periodic)
    return 1 + ((v - 1) % (N - 2) + (N - 2)) % (N - 2);
  return v >= 0 && v <= N - 1 ? v : -1;
}

// copy the populations the node (x, y) bounces back, from its own slots into
// the slots its solid neighbours hold for it, so every pull reads a neighbour's
// slot; slot i of the solid x - c_i has this one writer
__device__ __forceinline__ void bounce_back(real_t *sh, const unsigned links,
                                            const unsigned faces,
                                            const real_t (&uw)[4][2],
                                            const int x, const int y) {
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    // a solid off the tile would alias a slot of its edge
    const int sx = x - c0(i), sy = y - c1(i);
    if (!((links >> i) & 1) || sx < 0 || sx >= TILE0 || sy < 0 || sy >= TILE1)
      continue;
    real_t v = SH(opp(i), x, y); // halfway bounce-back
    if ((links >> (Q + i)) & 1) {
      // selected, not indexed, so the table stays in registers
      const int f = (faces >> (2 * i)) & 3;
      const real_t u0 = f == 0   ? uw[0][0]
                        : f == 1 ? uw[1][0]
                        : f == 2 ? uw[2][0]
                                 : uw[3][0];
      const real_t u1 = f == 0   ? uw[0][1]
                        : f == 1 ? uw[1][1]
                        : f == 2 ? uw[2][1]
                                 : uw[3][1];
      v += 6 * w(i) * cdot(i, u0, u1, 0);
    }
    SH(i, sx, sy) = v;
  }
}

// whether the node at real coordinates (r0, r1) is the ghost of face f
__device__ __forceinline__ bool on_face(const int f, const int r0,
                                        const int r1, const int N0,
                                        const int N1) {
  const int r = f < 2 ? r0 : r1, N = f < 2 ? N0 : N1;
  return r == (f % 2 ? N - 1 : 0);
}
#endif

#if OUTFLOW
// the coordinate a + c across a periodic face lands on the image
__device__ __forceinline__ int wrapped(const int a, const int N,
                                       const bool periodic) {
  return !periodic ? a : (a == 0 ? N - 2 : (a == N - 1 ? 1 : a));
}

// in place, the interior node (a0, a1, a2) with post-collision populations p
// refills the outflow ghosts that clamp to it: the ghost k faces away takes the
// outflow rule k times, as the refills axis by axis give it. After an even step
// they go to the ghost's swapped slots, after an odd one to the slots that the
// nodes pulling from the ghost read next
template <bool EVEN>
__device__ __forceinline__ void
refill_owned(store_t *__restrict__ f, const unsigned char *__restrict__ flags,
             const real_t *p, const long long n, const int a0, const int a1,
             const int a2, const int N0, const int N1, const int N2,
             const int s0, const int s1) {
  // per axis, bit 0 an outflow ghost below, bit 1 one above
  const int e0 =
      ((OUTFLOW & 1) && a0 == 1) | ((OUTFLOW & 2) && a0 == N0 - 2) << 1;
  const int e1 =
      ((OUTFLOW & 4) && a1 == 1) | ((OUTFLOW & 8) && a1 == N1 - 2) << 1;
  const int e2 = NDIM == 3 ? ((OUTFLOW & 16) && a2 == 1) |
                                 ((OUTFLOW & 32) && a2 == N2 - 2) << 1
                           : 0;
  if (!(e0 | e1 | e2))
    return;
  real_t v[Q], u[Q];
#pragma unroll
  for (int i = 0; i < Q; ++i)
    v[i] = rounded(p[i]);
  for (int k = 1; k <= NDIM; ++k) {
    outflow(v, u);
#pragma unroll
    for (int i = 0; i < Q; ++i)
      v[i] = rounded(u[i]);
    // the ghost offsets d in {-1, 0, 1} per axis, k of them nonzero
    for (int m = 0; m < (NDIM == 2 ? 9 : 27); ++m) {
      const int d0 = m % 3 - 1, d1 = m / 3 % 3 - 1;
      const int d2 = NDIM == 3 ? m / 9 % 3 - 1 : 0;
      const int e[3] = {e0, e1, e2}, d[3] = {d0, d1, d2};
      bool owned = (d0 != 0) + (d1 != 0) + (d2 != 0) == k;
      for (int a = 0; a < 3; ++a)
        owned &= d[a] == 0 || (e[a] >> (d[a] > 0)) & 1;
      if (!owned)
        continue;
      const int g0 = a0 + d0, g1 = a1 + d1, g2 = a2 + d2;
#if NDIM == 2
      const int G = g0 * s0 + g1;
#else
      const int G = g0 * s0 + g1 * s1 + g2;
#endif
#pragma unroll
      for (int i = 0; i < Q; ++i) {
        if (EVEN) {
          save(f[opp(i) * n + G], v[i]);
          continue;
        }
        // the node G + c_i pulls population i from the ghost
        const int z0 = wrapped(g0 + c0(i), N0, PERIODIC & 1);
        const int z1 = wrapped(g1 + c1(i), N1, PERIODIC & 2);
#if NDIM == 2
        const bool inner = z0 >= 1 && z0 <= N0 - 2 && z1 >= 1 && z1 <= N1 - 2;
        const int z = z0 * s0 + z1;
#else
        const int z2 = wrapped(g2 + c2(i), N2, PERIODIC & 4);
        const bool inner = z0 >= 1 && z0 <= N0 - 2 && z1 >= 1 &&
                           z1 <= N1 - 2 && z2 >= 1 && z2 <= N2 - 2;
        const int z = z0 * s0 + z1 * s1 + z2;
#endif
        if (inner && flags[z] == FLUID)
          save(f[i * n + z], v[i]);
      }
    }
  }
}
#endif

// ------------------------------------- adjoint helpers
// the collision transposed: the adjoints of the moments, from which each pulled
// population's follows, and of the resistance
struct Transposed {
  real_t drho_bar, jb0, jb1, jb2, a_bar;
};

#ifndef CUMULANT
// the forward collision at a node, the state its transpose is linearised about
struct Linearised {
  real_t rho, D, u0, u1, u2, uu, a;
#ifdef FORCED
  real_t G0, G1, G2, kp, km;
#endif
};

// the moments of the pulled populations g, as the adjoint recomputes them
__device__ __forceinline__ Linearised
linearise(const real_t *g, const real_t omega_plus, const real_t omega_minus,
          const real_t F0, const real_t F1, const real_t F2, const real_t a) {
  Linearised s;
  real_t drho = 0, j0 = 0, j1 = 0, j2 = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    drho += g[i];
    j0 += c0(i) * g[i];
    j1 += c1(i) * g[i];
#if NDIM == 3
    j2 += c2(i) * g[i];
#endif
  }
#ifdef USE_FORCE
  j0 += F0 / 2;
  j1 += F1 / 2;
  j2 += F2 / 2;
#endif
  s.rho = 1 + drho;
  s.a = a;
#ifdef USE_BRINKMAN
  s.D = s.rho + a / 2;
#else
  s.D = s.rho;
#endif
#ifdef PINNED
  s.u0 = DIV_RN(j0, s.D), s.u1 = DIV_RN(j1, s.D), s.u2 = 0;
  s.uu = MUL_RN(FMA_RN(s.u0, s.u0, MUL_RN(s.u1, s.u1)), 1.5f);
#else
  s.u0 = j0 / s.D, s.u1 = j1 / s.D, s.u2 = j2 / s.D;
  s.uu = (real_t)1.5 * (s.u0 * s.u0 + s.u1 * s.u1 + s.u2 * s.u2);
#endif
#ifdef FORCED
#if defined(USE_BRINKMAN) && defined(PINNED)
  s.G0 = SUB_RN(F0, MUL_RN(a, s.u0)), s.G1 = SUB_RN(F1, MUL_RN(a, s.u1));
  s.G2 = F2;
#elif defined(USE_BRINKMAN)
  s.G0 = F0 - a * s.u0, s.G1 = F1 - a * s.u1, s.G2 = F2 - a * s.u2;
#else
  s.G0 = F0, s.G1 = F1, s.G2 = F2;
#endif
  s.kp = 1 - omega_plus / 2, s.km = 1 - omega_minus / 2;
#endif
  return s;
}

// the collision transposed about s, from the outputs' adjoint lam(i), which it
// keeps in lm
template <typename Lam>
__device__ __forceinline__ Transposed
collide_adjoint(const Lam lam, const Linearised &s, const real_t omega_plus,
                const real_t omega_minus, real_t *lm) {
  const real_t rho = s.rho, u0 = s.u0, u1 = s.u1, u2 = s.u2, uu = s.uu;
#ifdef FORCED
  const real_t G0 = s.G0, G1 = s.G1, G2 = s.G2, kp = s.kp, km = s.km;
#endif
#ifdef PINNED
  // the 2D sweep and its sums, each rounding as written
  real_t drho_bar = 0, L = 0, A0 = 0, A1 = 0;
  const real_t rho3 = MUL_RN(rho, 3.f);
#ifdef FORCED
  real_t B0 = 0, B1 = 0;
  const real_t kp3 = MUL_RN(kp, 3.f), kp9 = MUL_RN(kp3, 3.f);
#endif
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    lm[i] = lam(i);
    const real_t l = MUL_RN(lm[i], w(i));
    const real_t cu = MUL_RN(cdot(i, u0, u1, 0), 3.f);
    const real_t e = SUB_RN(FMA_RN(cu, MUL_RN(cu, 0.5f), 1.f), uu);
    drho_bar =
        FMA_RN(l, FMA_RN(omega_minus, cu, MUL_RN(omega_plus, e)), drho_bar);
    real_t a_i = MUL_RN(rho3, FMA_RN(omega_plus, cu, omega_minus));
#ifdef FORCED
    a_i = ADD_RN(a_i, MUL_RN(kp9, cdot(i, G0, G1, 0)));
    const real_t lb = MUL_RN(l, MUL_RN(FMA_RN(kp, cu, km), 3.f));
    if (c0(i))
      B0 = c0(i) > 0 ? ADD_RN(B0, lb) : SUB_RN(B0, lb);
    if (c1(i))
      B1 = c1(i) > 0 ? ADD_RN(B1, lb) : SUB_RN(B1, lb);
#endif
    L = ADD_RN(L, l);
    const real_t la = MUL_RN(l, a_i);
    if (c0(i))
      A0 = c0(i) > 0 ? ADD_RN(A0, la) : SUB_RN(A0, la);
    if (c1(i))
      A1 = c1(i) > 0 ? ADD_RN(A1, la) : SUB_RN(A1, la);
  }
  const real_t t = MUL_RN(MUL_RN(MUL_RN(omega_plus, 3.f), rho), L);
  real_t ub0 = SUB_RN(A0, MUL_RN(u0, t)), ub1 = SUB_RN(A1, MUL_RN(u1, t));
#ifdef FORCED
  const real_t tk = MUL_RN(kp3, L);
  ub0 = FMA_RN(-tk, G0, ub0), ub1 = FMA_RN(-tk, G1, ub1);
  const real_t Gb0 = SUB_RN(B0, MUL_RN(u0, tk)),
               Gb1 = SUB_RN(B1, MUL_RN(u1, tk));
#endif
  real_t uGb = 0;
#ifdef USE_BRINKMAN
  ub0 = SUB_RN(ub0, MUL_RN(s.a, Gb0)), ub1 = SUB_RN(ub1, MUL_RN(s.a, Gb1));
  uGb = FMA_RN(u0, Gb0, MUL_RN(u1, Gb1));
#endif
  const real_t D_bar = DIV_RN(-FMA_RN(u0, ub0, MUL_RN(u1, ub1)), s.D);
  drho_bar = ADD_RN(drho_bar, D_bar);
  real_t a_bar = 0;
#ifdef USE_BRINKMAN
  a_bar = SUB_RN(MUL_RN(D_bar, 0.5f), uGb);
#endif
  return {drho_bar, DIV_RN(ub0, s.D), DIV_RN(ub1, s.D), 0, a_bar};
#else
  // reverse sweep: l_i = w_i lam_i against the collision's derivatives
  real_t drho_bar = 0, L = 0, A0 = 0, A1 = 0, A2 = 0;
#ifdef FORCED
  real_t B0 = 0, B1 = 0, B2 = 0;
#endif
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    lm[i] = lam(i);
    const real_t l = w(i) * lm[i];
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    drho_bar += l * (omega_plus * (1 + (real_t)0.5 * cu * cu - uu) +
                     omega_minus * cu);
    real_t a_i = 3 * rho * (omega_plus * cu + omega_minus); // along c_i in u_bar
#ifdef FORCED
    a_i += 3 * kp * 3 * cdot(i, G0, G1, G2);
    const real_t b_i = 3 * (kp * cu + km); // along c_i in G_bar
    B0 += l * b_i * c0(i);
    B1 += l * b_i * c1(i);
#if NDIM == 3
    B2 += l * b_i * c2(i);
#endif
#endif
    L += l;
    A0 += l * a_i * c0(i);
    A1 += l * a_i * c1(i);
#if NDIM == 3
    A2 += l * a_i * c2(i);
#endif
  }
  real_t ub0 = A0 - 3 * omega_plus * rho * L * u0;
  real_t ub1 = A1 - 3 * omega_plus * rho * L * u1;
  real_t ub2 = A2 - 3 * omega_plus * rho * L * u2;
#ifdef FORCED
  ub0 -= 3 * kp * L * G0;
  ub1 -= 3 * kp * L * G1;
  ub2 -= 3 * kp * L * G2;
  const real_t Gb0 = B0 - 3 * kp * L * u0, Gb1 = B1 - 3 * kp * L * u1,
               Gb2 = B2 - 3 * kp * L * u2;
#endif
  real_t a_bar = 0;
#ifdef USE_BRINKMAN
  // G = F - a u
  ub0 -= s.a * Gb0;
  ub1 -= s.a * Gb1;
  ub2 -= s.a * Gb2;
  a_bar = -(u0 * Gb0 + u1 * Gb1 + u2 * Gb2);
#endif
  // u = (j + F / 2) / D with D = rho + a / 2
  const real_t D_bar = -(ub0 * u0 + ub1 * u1 + ub2 * u2) / s.D;
  drho_bar += D_bar;
#ifdef USE_BRINKMAN
  a_bar += D_bar / 2;
#endif
  return {drho_bar, ub0 / s.D, ub1 / s.D, ub2 / s.D, a_bar};
#endif
}

// the adjoint of pulled population i: mu_i
__device__ __forceinline__ real_t pulled_adjoint(const int i, const real_t *lm,
                                                 const Transposed &t,
                                                 const real_t omega_plus,
                                                 const real_t omega_minus) {
  const real_t diag = 1 - (omega_plus + omega_minus) / 2;
  const real_t cross = (omega_minus - omega_plus) / 2;
#ifdef PINNED
  const real_t pair = FMA_RN(diag, lm[i], MUL_RN(cross, lm[opp(i)]));
  return ADD_RN(ADD_RN(pair, t.drho_bar), cdot_full(i, t.jb0, t.jb1, 0));
#else
  return diag * lm[i] + cross * lm[opp(i)] + t.drho_bar +
         cdot_full(i, t.jb0, t.jb1, t.jb2);
#endif
}

// whether the transposed pull of a population lands on the node nb it was
// pulled from, a fluid one, or bounces back
__device__ __forceinline__ bool pulled_from(const unsigned char *flags,
                                            const int nb) {
  return flags[nb] == FLUID;
}
#else
// --------------------------- cumulant collision transposed
// whether the central moment of orders a, b, c vanishes after the collision:
// the odd ones above the first
__device__ __forceinline__ bool vanishes(const int a, const int b,
                                         const int c) {
  return (a + b + c) % 2 && a + b + c > 1;
}

// to_central transposed: the adjoints of a line's central moments of orders 0
// to top, those above it zero, into those of its deviations at -1, 0, 1
__device__ __forceinline__ void to_central_adjoint(real_t &m, real_t &z,
                                                   real_t &p, const real_t u,
                                                   const int top) {
  // at velocity c, the sum over the orders k of the adjoints times (c - u)^k
  const real_t M = m, Z = z, P = p;
  if (top == 0) {
    m = M, z = M, p = M;
  } else if (top == 1) {
    z = M - u * Z, m = z - Z, p = z + Z;
  } else {
    z = M - u * (Z - u * P);
    m = z - Z + (1 + 2 * u) * P;
    p = z + Z + (1 - 2 * u) * P;
  }
}

// from_central transposed: the adjoints of a line's deviations at -1, 0, 1
// into those of its central moments of orders 0, 1, 2 about u
__device__ __forceinline__ void
from_central_adjoint(real_t &m, real_t &z, real_t &p, const real_t u) {
  const real_t s = (p + m) / 2, d = (p - m) / 2, z0 = z, P = s - z0;
  m = z0 + u * (d + u * P);
  z = d + 2 * u * P;
  p = P;
}

// the forward collision at a node, the state its transpose is linearised about:
// the velocity and the central moments of the first and second order
struct Linearised {
  real_t drho, rho, D, u0, u1, u2;
  real_t k100, k010, k001, k110, k101, k011; // by orders, as in collide
  real_t xy, xz, trace; // the diagonal's differences and trace, as in collide
};

// the moments of the pulled populations g about the velocity collide takes, the
// central ones from the raw sums
__device__ __forceinline__ Linearised
linearise(const real_t *g, const real_t, const real_t, const real_t F0,
          const real_t F1, const real_t F2, const real_t a) {
  Linearised s = {};
  velocity(g, F0, F1, F2, a, s.drho, s.rho, s.u0, s.u1, s.u2);
#ifdef USE_BRINKMAN
  s.D = s.rho + a / 2;
#else
  s.D = s.rho;
#endif

  // the raw momentum j and second moments p of the deviations
  real_t j[3] = {}, p[3][3] = {};
#pragma unroll
  for (int i = 0; i < Q; ++i) {
#if NDIM == 3
    const int c[3] = {c0(i), c1(i), c2(i)};
#else
    const int c[3] = {c0(i), c1(i), 0};
#endif
#pragma unroll
    for (int d = 0; d < NDIM; ++d) {
      if (!c[d])
        continue;
      j[d] += c[d] * g[i];
#pragma unroll
      for (int e = d; e < NDIM; ++e)
        if (c[e])
          p[d][e] += c[d] * c[e] * g[i];
    }
  }

  // about u: p_de - u_d j_e - u_e j_d + u_d u_e rho, and j_d - u_d rho
  const real_t u[3] = {s.u0, s.u1, s.u2}, rho = s.rho;
  real_t k[3][3] = {};
#pragma unroll
  for (int d = 0; d < NDIM; ++d)
#pragma unroll
    for (int e = d; e < NDIM; ++e)
      k[d][e] = p[d][e] - u[d] * j[e] - u[e] * j[d] + u[d] * u[e] * rho;
  s.k100 = j[0] - u[0] * rho, s.k010 = j[1] - u[1] * rho;
  s.k001 = j[2] - u[2] * rho, s.k110 = k[0][1];
  s.k101 = k[0][2], s.k011 = k[1][2];
  s.xy = k[0][0] - k[1][1], s.xz = k[0][0] - k[2][2];
#if NDIM == 2
  s.trace = k[0][0] + k[1][1] - 2 * s.drho / 3;
#else
  s.trace = k[0][0] + k[1][1] + k[2][2] - s.drho;
#endif
  return s;
}

// the collision transposed about s, from the outputs' adjoint lam(i): into lm
// what the pulled populations gain through their central moments
template <typename Lam>
__device__ __forceinline__ Transposed
collide_adjoint(const Lam lam, const Linearised &s, const real_t omega_plus,
                const real_t omega_bulk, real_t *lm) {
  const real_t w = omega_plus, wb = omega_bulk, rho = s.rho;
  const real_t u0 = s.u0, u1 = s.u1, u2 = s.u2, third = (real_t)1 / 3;
  const real_t hp = 3 * (1 - w / 2), hb = 3 * (1 - wb / 2);
  real_t ub0 = 0, ub1 = 0, ub2 = 0, drho_bar;
#if NDIM == 2
  // the relaxation again, rho cancelled from the Galilean correction
  const real_t ex = -(real_t)0.75 * (w * s.xy + wb * s.trace);
  const real_t ey = ex + (real_t)1.5 * w * s.xy;
  const real_t cor0 = u0 * u0 * ex, cor1 = u1 * u1 * ey;
  const real_t xy1 = (1 - w) * s.xy - hp * (cor0 - cor1);
  const real_t trace1 =
      (1 - wb) * s.trace + 2 * s.drho / 3 - hb * (cor0 + cor1);

  // the whole central moments after it, the fourth the Gaussian's
  const real_t sxx = third + (trace1 + xy1) / 2, syy = sxx - xy1;
  const real_t sxy = (1 - w) * s.k110;
  real_t m[3][3] = {};
  m[0][0] = rho, m[1][0] = -s.k100, m[0][1] = -s.k010;
  m[2][0] = sxx, m[0][2] = syy, m[1][1] = sxy;
  m[2][2] = (sxx * syy + 2 * sxy * sxy) / rho;

  // their adjoints, and the velocity's by d kappa_abc / du_x = -a kappa_(a-1)bc
  real_t k[3][3];
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      k[x][y] = lam(slot(x - 1, y - 1, 0));
#pragma unroll
  for (int x = 0; x < 3; ++x)
    from_central_adjoint(k[x][0], k[x][1], k[x][2], u1);
#pragma unroll
  for (int j = 0; j < 3; ++j)
    from_central_adjoint(k[0][j], k[1][j], k[2][j], u0);
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      if (a && !vanishes(a - 1, b, 0))
        ub0 += a * m[a - 1][b] * k[a][b];
      if (b && !vanishes(a, b - 1, 0))
        ub1 += b * m[a][b - 1] * k[a][b];
    }

  // the fourth moment transposed onto the second and rho
  const real_t b22 = k[2][2] / rho;
  const real_t sxx_bar = k[2][0] + b22 * syy, syy_bar = k[0][2] + b22 * sxx;
  const real_t sxy_bar = k[1][1] + 4 * sxy * b22;
  drho_bar = -m[2][2] * b22;

  // the relaxation transposed, the diagonal from its difference and trace
  const real_t trace1_bar = (sxx_bar + syy_bar) / 2;
  const real_t xy1_bar = trace1_bar - syy_bar;
  const real_t cor0_bar = -hp * xy1_bar - hb * trace1_bar;
  const real_t cor1_bar = hp * xy1_bar - hb * trace1_bar;
  ub0 += 2 * u0 * ex * cor0_bar, ub1 += 2 * u1 * ey * cor1_bar;
  const real_t ey_bar = u1 * u1 * cor1_bar,
               ex_bar = u0 * u0 * cor0_bar + ey_bar;
  const real_t xy_bar =
      (1 - w) * xy1_bar + (real_t)1.5 * w * ey_bar - (real_t)0.75 * w * ex_bar;
  const real_t trace_bar = (1 - wb) * trace1_bar - (real_t)0.75 * wb * ex_bar;
  drho_bar += 2 * (trace1_bar - trace_bar) / 3;

  // the adjoints of the moments before it, and the velocity's through them
  k[1][0] = -k[1][0], k[0][1] = -k[0][1];
  k[2][0] = xy_bar + trace_bar, k[0][2] = trace_bar - xy_bar;
  k[1][1] = (1 - w) * sxy_bar;
  ub0 -= rho * k[1][0] + s.k010 * k[1][1] + 2 * s.k100 * k[2][0];
  ub1 -= rho * k[0][1] + s.k100 * k[1][1] + 2 * s.k010 * k[0][2];

  // to_central transposed, the axes in reverse, a line to its highest order
#pragma unroll
  for (int j = 0; j < 3; ++j)
    to_central_adjoint(k[0][j], k[1][j], k[2][j], u0, 2 - j);
#pragma unroll
  for (int x = 0; x < 3; ++x)
    to_central_adjoint(k[x][0], k[x][1], k[x][2], u1, 2);
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      lm[slot(x - 1, y - 1, 0)] = k[x][y];
#else
  // the relaxation again, rho cancelled from the Galilean correction
  const real_t ex = -(w * (s.xy + s.xz) + wb * s.trace) / 2;
  const real_t ey = ex + (real_t)1.5 * w * s.xy;
  const real_t ez = ex + (real_t)1.5 * w * s.xz;
  const real_t cor0 = u0 * u0 * ex, cor1 = u1 * u1 * ey, cor2 = u2 * u2 * ez;
  const real_t xy1 = (1 - w) * s.xy - hp * (cor0 - cor1);
  const real_t xz1 = (1 - w) * s.xz - hp * (cor0 - cor2);
  const real_t trace1 = (1 - wb) * s.trace + s.drho - hb * (cor0 + cor1 + cor2);

  // the whole central moments after it, above the second the Gaussian's
  const real_t sxx = third + (trace1 + xy1 + xz1) / 3;
  const real_t syy = sxx - xy1, szz = sxx - xz1;
  const real_t sxy = (1 - w) * s.k110, sxz = (1 - w) * s.k101;
  const real_t syz = (1 - w) * s.k011;
  real_t m[3][3][3] = {};
  m[0][0][0] = rho;
  m[1][0][0] = -s.k100, m[0][1][0] = -s.k010, m[0][0][1] = -s.k001;
  m[2][0][0] = sxx, m[0][2][0] = syy, m[0][0][2] = szz;
  m[1][1][0] = sxy, m[1][0][1] = sxz, m[0][1][1] = syz;
  m[2][2][0] = (sxx * syy + 2 * sxy * sxy) / rho;
  m[2][0][2] = (sxx * szz + 2 * sxz * sxz) / rho;
  m[0][2][2] = (syy * szz + 2 * syz * syz) / rho;
  m[2][1][1] = (sxx * syz + 2 * sxy * sxz) / rho;
  m[1][2][1] = (syy * sxz + 2 * sxy * syz) / rho;
  m[1][1][2] = (szz * sxy + 2 * sxz * syz) / rho;
  m[2][2][2] = (sxx * syy * szz + 8 * sxy * sxz * syz +
                2 * (sxx * syz * syz + syy * sxz * sxz + szz * sxy * sxy)) /
               (rho * rho);

  // their adjoints, and the velocity's by d kappa_abc / du_x = -a kappa_(a-1)bc
  real_t k[3][3][3];
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
#pragma unroll
      for (int z = 0; z < 3; ++z)
        k[x][y][z] = lam(slot(x - 1, y - 1, z - 1));
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      from_central_adjoint(k[x][y][0], k[x][y][1], k[x][y][2], u2);
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      from_central_adjoint(k[x][0][l], k[x][1][l], k[x][2][l], u1);
#pragma unroll
  for (int j = 0; j < 3; ++j)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      from_central_adjoint(k[0][j][l], k[1][j][l], k[2][j][l], u0);
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b)
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        if (a && !vanishes(a - 1, b, c))
          ub0 += a * m[a - 1][b][c] * k[a][b][c];
        if (b && !vanishes(a, b - 1, c))
          ub1 += b * m[a][b - 1][c] * k[a][b][c];
        if (c && !vanishes(a, b, c - 1))
          ub2 += c * m[a][b][c - 1] * k[a][b][c];
      }

  // the Gaussian moments transposed onto the second order and rho
  const real_t b220 = k[2][2][0] / rho, b202 = k[2][0][2] / rho;
  const real_t b022 = k[0][2][2] / rho, b211 = k[2][1][1] / rho;
  const real_t b121 = k[1][2][1] / rho, b112 = k[1][1][2] / rho;
  const real_t b222 = k[2][2][2] / rho;
  const real_t sxx_bar =
      k[2][0][0] + b220 * syy + b202 * szz + b211 * syz + b222 * m[0][2][2];
  const real_t syy_bar =
      k[0][2][0] + b220 * sxx + b022 * szz + b121 * sxz + b222 * m[2][0][2];
  const real_t szz_bar =
      k[0][0][2] + b202 * sxx + b022 * syy + b112 * sxy + b222 * m[2][2][0];
  const real_t sxy_bar = k[1][1][0] + 4 * (sxy * b220 + b222 * m[1][1][2]) +
                         2 * (sxz * b211 + syz * b121) + szz * b112;
  const real_t sxz_bar = k[1][0][1] + 4 * (sxz * b202 + b222 * m[1][2][1]) +
                         2 * (sxy * b211 + syz * b112) + syy * b121;
  const real_t syz_bar = k[0][1][1] + 4 * (syz * b022 + b222 * m[2][1][1]) +
                         2 * (sxy * b121 + sxz * b112) + sxx * b211;
  drho_bar = -(m[2][2][0] * b220 + m[2][0][2] * b202 + m[0][2][2] * b022 +
               m[2][1][1] * b211 + m[1][2][1] * b121 + m[1][1][2] * b112 +
               2 * m[2][2][2] * b222);

  // the relaxation transposed, the diagonal from its differences and trace
  const real_t trace1_bar = (sxx_bar + syy_bar + szz_bar) / 3;
  const real_t xy1_bar = trace1_bar - syy_bar, xz1_bar = trace1_bar - szz_bar;
  const real_t cor0_bar = -hp * (xy1_bar + xz1_bar) - hb * trace1_bar;
  const real_t cor1_bar = hp * xy1_bar - hb * trace1_bar;
  const real_t cor2_bar = hp * xz1_bar - hb * trace1_bar;
  ub0 += 2 * u0 * ex * cor0_bar, ub1 += 2 * u1 * ey * cor1_bar;
  ub2 += 2 * u2 * ez * cor2_bar;
  const real_t ey_bar = u1 * u1 * cor1_bar, ez_bar = u2 * u2 * cor2_bar;
  const real_t ex_bar = u0 * u0 * cor0_bar + ey_bar + ez_bar;
  const real_t xy_bar =
      (1 - w) * xy1_bar + (real_t)1.5 * w * ey_bar - w * ex_bar / 2;
  const real_t xz_bar =
      (1 - w) * xz1_bar + (real_t)1.5 * w * ez_bar - w * ex_bar / 2;
  const real_t trace_bar = (1 - wb) * trace1_bar - wb * ex_bar / 2;
  drho_bar += trace1_bar - trace_bar;

  // the adjoints of the moments before it, and the velocity's through them
  k[1][0][0] = -k[1][0][0], k[0][1][0] = -k[0][1][0], k[0][0][1] = -k[0][0][1];
  k[2][0][0] = xy_bar + xz_bar + trace_bar;
  k[0][2][0] = trace_bar - xy_bar, k[0][0][2] = trace_bar - xz_bar;
  k[1][1][0] = (1 - w) * sxy_bar, k[1][0][1] = (1 - w) * sxz_bar;
  k[0][1][1] = (1 - w) * syz_bar;
  ub0 -= rho * k[1][0][0] + s.k010 * k[1][1][0] + s.k001 * k[1][0][1] +
         2 * s.k100 * k[2][0][0];
  ub1 -= rho * k[0][1][0] + s.k100 * k[1][1][0] + s.k001 * k[0][1][1] +
         2 * s.k010 * k[0][2][0];
  ub2 -= rho * k[0][0][1] + s.k100 * k[1][0][1] + s.k010 * k[0][1][1] +
         2 * s.k001 * k[0][0][2];

  // to_central transposed, the axes in reverse, a line to its highest order
#pragma unroll
  for (int j = 0; j < 3; ++j)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      if (j + l <= 2)
        to_central_adjoint(k[0][j][l], k[1][j][l], k[2][j][l], u0, 2 - j - l);
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int l = 0; l < 3; ++l)
      to_central_adjoint(k[x][0][l], k[x][1][l], k[x][2][l], u1, 2 - l);
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
      to_central_adjoint(k[x][y][0], k[x][y][1], k[x][y][2], u2, 2);
#pragma unroll
  for (int x = 0; x < 3; ++x)
#pragma unroll
    for (int y = 0; y < 3; ++y)
#pragma unroll
      for (int z = 0; z < 3; ++z)
        lm[slot(x - 1, y - 1, z - 1)] = k[x][y][z];
#endif

  // u = (j + F / 2) / D with D = rho + a / 2
  const real_t D_bar = -(ub0 * u0 + ub1 * u1 + ub2 * u2) / s.D;
  real_t a_bar = 0;
#ifdef USE_BRINKMAN
  a_bar = D_bar / 2;
#endif
  return {drho_bar + D_bar, ub0 / s.D, ub1 / s.D, ub2 / s.D, a_bar};
}

// the adjoint of pulled population i: mu_i
__device__ __forceinline__ real_t pulled_adjoint(const int i, const real_t *lm,
                                                 const Transposed &t,
                                                 const real_t, const real_t) {
  return lm[i] + t.drho_bar + cdot_full(i, t.jb0, t.jb1, t.jb2);
}

// pulled_from, the flag read again: held from the pull across the transpose,
// the flags spill the 3D float64 kernel
__device__ __forceinline__ bool pulled_from(const unsigned char *flags,
                                            const int nb) {
  return ((const volatile unsigned char *)flags)[nb] == FLUID;
}
#endif

#ifdef REFILLED_ONCE
// the refills transposed in place at their image, in reverse order: each
// ghost refilled from the node moves its adjoint onto it, through the outflow
// rule about f_next, and is zeroed; its slots that no node writes, and the
// node's own where an outflow ghost steps nowhere, take dJdf in lam_dst
__device__ __forceinline__ void
refills_adjoint(real_t *__restrict__ lam, real_t *__restrict__ lam_dst,
                const real_t *__restrict__ f_next,
                const real_t *__restrict__ dJdf,
                const unsigned char *__restrict__ flags, const int idx,
                const long long n, const int a0, const int a1, const int a2,
                const int N0, const int N1, const int N2, const int s0,
                const int s1) {
  const int a[3] = {a0, a1, a2}, N[3] = {N0, N1, N2};
  const int stride[3] = {s0, NDIM == 2 ? 1 : s1, 1};
#pragma unroll
  for (int face = 2 * NDIM - 1; face >= 0; --face) {
    const int d = face / 2, side = face % 2;
    // the ghost beside the node, or the one across the axis, in nodes along d
    int shift;
    if (((OUTFLOW >> face) & 1) && a[d] == (side ? N[d] - 2 : 1))
      shift = side ? 1 : -1;
    else if (((PERIODIC >> d) & 1) && a[d] == (side ? 1 : N[d] - 2))
      shift = side ? N[d] - 2 : 2 - N[d];
    else
      continue;
    const int gi = idx + shift * stride[d];
    if ((PERIODIC >> d) & 1) {
#pragma unroll
      for (int i = 0; i < Q; ++i) {
        lam[i * n + idx] += lam[i * n + gi];
        lam[i * n + gi] = 0;
        lam_dst[i * n + gi] = dJdf[i * n + gi];
      }
      continue;
    }
    real_t drho_bar, jb0, jb1, jb2;
    outflow_adjoint(f_next + idx, n, lam + gi, n, drho_bar, jb0, jb1, jb2);
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      lam[i * n + idx] +=
          lam[i * n + gi] + drho_bar + cdot_full(i, jb0, jb1, jb2);
      lam[i * n + gi] = 0;
#if NDIM == 3
      const int c[3] = {c0(i), c1(i), c2(i)};
#else
      const int c[3] = {c0(i), c1(i), 0};
#endif
      // the node ghost + c_i writes the ghost's slot i where it is stepped
      int z[3] = {a0 + c[0], a1 + c[1], a2 + c[2]};
      z[d] += shift;
      bool inner = z[0] >= 1 && z[0] <= N0 - 2 && z[1] >= 1 && z[1] <= N1 - 2;
#if NDIM == 3
      inner &= z[2] >= 1 && z[2] <= N2 - 2;
#endif
      if (!inner || flags[gi + OFFSET(i)] != FLUID)
        lam_dst[i * n + gi] = dJdf[i * n + gi];
      // and the node's slot opp(i) where x - c_i is a fluid ghost
      if (c[d] == -shift && flags[idx - OFFSET(i)] == FLUID)
        lam_dst[opp(i) * n + idx] = dJdf[opp(i) * n + idx];
    }
  }
}
#endif

// ---------------------------------- moving solids
// the interior node (a0, a1, a2) of thread t and its index, false past the last
__device__ __forceinline__ bool interior_node(const long long t, const int N0,
                                              const int N1, const int N2,
                                              const int s0, const int s1,
                                              int &a0, int &a1, int &a2,
                                              int &idx) {
#if NDIM == 2
  if (t >= (long long)(N0 - 2) * (N1 - 2))
    return false;
  a0 = t / (N1 - 2) + 1, a1 = t % (N1 - 2) + 1, a2 = 0;
  idx = a0 * s0 + a1;
#else
  if (t >= (long long)(N0 - 2) * (N1 - 2) * (N2 - 2))
    return false;
  a0 = t / ((N2 - 2) * (N1 - 2)) + 1;
  a1 = t / (N2 - 2) % (N1 - 2) + 1, a2 = t % (N2 - 2) + 1;
  idx = a0 * s0 + a1 * s1 + a2;
#endif
  return true;
}

extern "C" {

#ifndef STEPS
// ------------------------------------------------------------------------------------
__global__ void stream_collide_kernel(
    const store_t *__restrict__ src, store_t *__restrict__ dst,
    const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
#ifdef NODAL_WALLS
    const real_t *__restrict__ wall_v,
#endif
#ifdef SCALAR
    const real_t omega_s_plus, const real_t omega_s_minus, const real_t b0,
    const real_t b1, const real_t reference, const real_t *__restrict__ held,
#endif
#ifdef USE_TILES
    const int *__restrict__ tiles,
#endif
    const long long n, const int N0
#if NDIM >= 2
    ,
    const int N1, const int s0
#endif
#if NDIM >= 3
    ,
    const int N2, const int s1
#endif
#ifdef USE_MASK
    ,
    const unsigned *__restrict__ masks
#endif
) {
  GRID_NODE
  const bool stepped = INTERIOR && flags[idx] == FLUID;
  const bool sector = sector_stepped(stepped);
  if (!stepped) {
    if (sector && IN_ARRAY)
#pragma unroll
      for (int i = 0; i < STORED; ++i)
        save(dst[i * n + idx], 0);
    return;
  }

  real_t g[Q];
#ifdef USE_MASK
  pull(g, src, flags, wall_u, idx, n, NODE, masks[idx]);
#else
  pull(g, src, flags, wall_u, idx, n, NODE, 0);
#endif
#ifdef NODAL_WALLS
  move_solids(g, flags, wall_v, idx, n, NODE);
#endif
#if SLIP
  reflect(g, src, flags, idx, n, NODE);
#endif

#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif
#ifdef USE_BRINKMAN
  const real_t a = alpha[idx];
#else
  const real_t a = 0;
#endif
#ifdef SCALAR
  // the scalar, whose deviation from the reference is the force
  real_t h[QS], hs[QS], out[Q];
  pull_scalar(h, src + Q * n, flags, held, idx, n, NODE);
  collide_buoyant(g, out, h, hs, omega_plus, omega_minus, omega_s_plus,
                  omega_s_minus, b0, b1, reference, a);
#pragma unroll
  for (int i = 0; i < QS; ++i)
    save(dst[(Q + i) * n + idx], hs[i]);
#else
  real_t out[Q];
  collide(g, out, omega_plus, omega_minus, F0, F1, F2, a);
#endif
#pragma unroll
  for (int i = 0; i < Q; ++i)
    save(dst[i * n + idx], out[i]);
}

#if !SLIP && !defined(NODAL_WALLS) // the in-place march refuses both
// ------------------------------------------------------------------------------------
__global__ void aa_even_kernel(
    store_t *__restrict__ f, const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
#ifdef SCALAR
    const real_t omega_s_plus, const real_t omega_s_minus, const real_t b0,
    const real_t b1, const real_t reference, const real_t *__restrict__ held,
#endif
#ifdef USE_TILES
    const int *__restrict__ tiles,
#endif
    const long long n, const int N0
#if NDIM >= 2
    ,
    const int N1, const int s0
#endif
#if NDIM >= 3
    ,
    const int N2, const int s1
#endif
#ifdef USE_MASK
    ,
    const unsigned *__restrict__ masks
#endif
) {
  GRID_NODE
  // no step reads the slots of a node it skips: zeroing them would cost more
  if (!(INTERIOR && flags[idx] == FLUID))
    return;

  // the populations pulled in by the odd step, collided into the swapped slots
  real_t g[Q];
#pragma unroll
  for (int i = 0; i < Q; ++i)
    g[i] = load(f[i * n + idx]);
#ifdef STORE_HALF
  // a population bounced off a wall face takes the wall's term after the load,
  // where the plain pull adds it; only a wall's first layer borders one
#if NDIM == 2
  if (WALL_LAYER(0, 0, a0 == 1) || WALL_LAYER(0, 1, a0 == N0 - 2) ||
      WALL_LAYER(1, 0, a1 == 1) || WALL_LAYER(1, 1, a1 == N1 - 2))
#else
  if (WALL_LAYER(0, 0, a0 == 1) || WALL_LAYER(0, 1, a0 == N0 - 2) ||
      WALL_LAYER(1, 0, a1 == 1) || WALL_LAYER(1, 1, a1 == N1 - 2) ||
      WALL_LAYER(2, 0, a2 == 1) || WALL_LAYER(2, 1, a2 == N2 - 2))
#endif
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      const unsigned char fl = flags[neighbour(i, idx, NODE)];
      if (fl >= WALL) {
        const real_t *uw = wall_u + (fl - WALL) * NDIM;
        g[i] += 6 * w(i) * cdot(i, uw[0], uw[1], NDIM == 3 ? uw[2] : 0);
      }
    }
#endif
#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif
#ifdef USE_BRINKMAN
  const real_t a = alpha[idx];
#else
  const real_t a = 0;
#endif
  real_t out[Q];
#ifdef SCALAR
  real_t h[QS], hs[QS];
#pragma unroll
  for (int i = 0; i < QS; ++i)
    h[i] = load(f[(Q + i) * n + idx]);
  collide_buoyant(g, out, h, hs, omega_plus, omega_minus, omega_s_plus,
                  omega_s_minus, b0, b1, reference, a);
#pragma unroll
  for (int i = 0; i < QS; ++i)
    save(f[(Q + opp(i)) * n + idx], hs[i]);
#else
  collide(g, out, omega_plus, omega_minus, F0, F1, F2, a);
#endif
#pragma unroll
  for (int i = 0; i < Q; ++i)
    save(f[opp(i) * n + idx], out[i]);
#if OUTFLOW
  refill_owned<true>(f, flags, out, n, NODE);
#endif
}

// ------------------------------------------------------------------------------------
__global__ void aa_odd_kernel(
    store_t *__restrict__ f, const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
#ifdef SCALAR
    const real_t omega_s_plus, const real_t omega_s_minus, const real_t b0,
    const real_t b1, const real_t reference, const real_t *__restrict__ held,
#endif
#ifdef USE_TILES
    const int *__restrict__ tiles,
#endif
    const long long n, const int N0
#if NDIM >= 2
    ,
    const int N1, const int s0
#endif
#if NDIM >= 3
    ,
    const int N2, const int s1
#endif
#ifdef USE_MASK
    ,
    const unsigned *__restrict__ masks
#endif
) {
  GRID_NODE
  if (!(INTERIOR && flags[idx] == FLUID))
    return;

  // pull from the swapped slot of x - c_i, bounce back from the own slot i
  real_t g[Q];
  unsigned bounce = 0; // bit i set where x - c_i is not fluid
  unsigned moving = 0; // bit i set where x - c_i is a wall face
  const bool walled = beside_moving(NODE);
#ifdef USE_MASK
  const unsigned closed = masks[idx];
  if (!closed) {
#pragma unroll
    for (int i = 0; i < Q; ++i)
      g[i] = load(f[opp(i) * n + neighbour(i, idx, NODE)]);
  } else
#endif
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      const int nb = neighbour(i, idx, NODE);
      if (FLUID_NEIGHBOUR(i))
        g[i] = load(f[opp(i) * n + nb]);
      else {
        bounce |= 1u << i;
        g[i] = load(f[i * n + idx]); // halfway bounce-back
        if (walled && flags[nb] >= WALL) {
          moving |= 1u << i;
          const real_t *uw = wall_u + (flags[nb] - WALL) * NDIM;
          g[i] += 6 * w(i) * cdot(i, uw[0], uw[1], NDIM == 3 ? uw[2] : 0);
        }
      }
    }
#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif
#ifdef USE_BRINKMAN
  const real_t a = alpha[idx];
#else
  const real_t a = 0;
#endif
  real_t out[Q];
#ifdef SCALAR
  // the scalar pulled as the flow, anti-bounced back to a held face's value
  real_t h[QS], hs[QS];
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    if (!((bounce >> i) & 1))
      h[i] = load(f[(Q + opp(i)) * n + neighbour(i, idx, NODE)]);
    else {
      h[i] = load(f[(Q + i) * n + idx]);
      const int face = held_face(i, a0, a1, N0, N1);
      if (face >= 0)
        h[i] = 2 * ws(i) * held[face] - h[i];
    }
  }
  collide_buoyant(g, out, h, hs, omega_plus, omega_minus, omega_s_plus,
                  omega_s_minus, b0, b1, reference, a);

  // and pushed as the flow, the bounced ones anti-bounced back
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    if (!((bounce >> opp(i)) & 1))
      save(f[(Q + i) * n + neighbour(opp(i), idx, NODE)], hs[i]);
    else {
      real_t v = hs[i];
      const int face = held_face(opp(i), a0, a1, N0, N1);
      if (face >= 0)
        v = 2 * ws(i) * held[face] - v;
      save(f[(Q + opp(i)) * n + idx], v);
    }
  }
#else
  collide(g, out, omega_plus, omega_minus, F0, F1, F2, a);
#endif

  // push to slot i of x + c_i, or bounce back into the own slot opp(i)
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(opp(i), idx, NODE);
    if (!((bounce >> opp(i)) & 1))
      save(f[i * n + nb], out[i]);
    else {
      real_t v = out[i];
#ifndef STORE_HALF // stored half, the even step adds the term after the load
      if ((moving >> opp(i)) & 1) {
        const unsigned char fl = flags[nb];
        const real_t *uw = wall_u + (fl - WALL) * NDIM;
        v += 6 * w(opp(i)) *
             cdot(opp(i), uw[0], uw[1], NDIM == 3 ? uw[2] : 0);
      }
#endif
      save(f[opp(i) * n + idx], v);
    }
  }
#if OUTFLOW
  refill_owned<false>(f, flags, out, n, NODE);
#endif
}
#endif

// the adjoint takes no slip face, moving solid, scalar or cumulant variant
#if !SLIP && !defined(NODAL_WALLS) && !defined(SCALAR) &&                     \
    !defined(THIRD_MAGIC) && !defined(PARAMETRIZED)
// ------------------------------------------------------------------------------------
__global__ void stream_collide_adjoint_kernel(
    const real_t *__restrict__ f, const real_t *__restrict__ f_next,
    real_t *__restrict__ lam_src, real_t *__restrict__ lam_dst,
    const real_t *__restrict__ dJdf,
#ifdef USE_BRINKMAN
    const real_t *dalpha_start, real_t *dalpha, // may coincide: no restrict
#endif
    const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
#ifdef USE_TILES
    const int *__restrict__ tiles,
#endif
    const long long n, const int N0
#if NDIM >= 2
    ,
    const int N1, const int s0
#endif
#if NDIM >= 3
    ,
    const int N2, const int s1
#endif
) {
  INTERIOR_OR_RETURN
  if (flags[idx] != FLUID)
    return;
#ifdef REFILLED_ONCE
  refills_adjoint(lam_src, lam_dst, f_next, dJdf, flags, idx, n, NODE);
#endif

  // the forward step at this node, recomputed about the state f
  real_t g[Q];
#ifdef USE_MASK
  pull(g, f, flags, wall_u, idx, n, NODE, closed_mask(flags, idx, NODE));
#else
  pull(g, f, flags, wall_u, idx, n, NODE, 0);
#endif
#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif
#ifdef USE_BRINKMAN
  const real_t a = alpha[idx];
#else
  const real_t a = 0;
#endif
  const Linearised s = linearise(g, omega_plus, omega_minus, F0, F1, F2, a);
  real_t lam[Q];
  const Transposed t =
      collide_adjoint([&](const int i) { return lam_src[i * n + idx]; }, s,
                      omega_plus, omega_minus, lam);
#ifdef USE_BRINKMAN
  dalpha[idx] = dalpha_start[idx] + t.a_bar;
#endif

  // transposed pull: the scatter hits each (i, node) once, so no atomics
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t mu = pulled_adjoint(i, lam, t, omega_plus, omega_minus);
    const int nb = neighbour(i, idx, NODE);
    if (pulled_from(flags, nb))
      lam_dst[i * n + nb] = dJdf[i * n + nb] + mu;
    else
      lam_dst[opp(i) * n + idx] = dJdf[opp(i) * n + idx] + mu;
  }
}
#endif

#ifdef USE_MASK
// ------------------------------------------------------------------------------------
// per interior node, bit i set where x - c_i is not fluid, the pull's bounce
__global__ void mask_kernel(const unsigned char *__restrict__ flags,
                            unsigned *__restrict__ masks,
#ifdef USE_TILES
                            const int *__restrict__ tiles,
#endif
                            const long long n, const int N0, const int N1,
                            const int s0, const int N2, const int s1) {
  INTERIOR_OR_RETURN
  masks[idx] = closed_mask(flags, idx, NODE);
}
#endif

// ------------------------------------------------------------------------------------
// the force of the fluid on each interior solid node into out (ndim, nodes):
// its links' momentum exchange with x + c_i, its wall velocity included
__global__ void wall_force_kernel(const store_t *__restrict__ f,
                                  const unsigned char *__restrict__ flags,
#ifdef NODAL_WALLS
                                  const real_t *__restrict__ wall_v,
#endif
                                  real_t *__restrict__ out, const long long n,
                                  const int N0
#if NDIM >= 2
                                  ,
                                  const int N1, const int s0
#endif
#if NDIM >= 3
                                  ,
                                  const int N2, const int s1
#endif
) {
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
#if NDIM == 2
  const long long nodes = (long long)(N0 - 2) * (N1 - 2);
  if (t >= nodes)
    return;
  const int a0 = t / (N1 - 2) + 1, a1 = t % (N1 - 2) + 1, idx = a0 * s0 + a1;
#else
  const long long nodes = (long long)(N0 - 2) * (N1 - 2) * (N2 - 2);
  if (t >= nodes)
    return;
  const int a0 = t / ((N2 - 2) * (N1 - 2)) + 1;
  const int a1 = t / (N2 - 2) % (N1 - 2) + 1, a2 = t % (N2 - 2) + 1;
  const int idx = a0 * s0 + a1 * s1 + a2;
#endif
  real_t F[3] = {0, 0, 0};
  if (flags[idx] != FLUID) {
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      const int nb = neighbour(opp(i), idx, NODE); // x + c_i
      if (flags[nb] != FLUID)
        continue;
      real_t g = 2 * load(f[opp(i) * n + nb]);
#ifdef NODAL_WALLS
      g += 6 * w(i) *
           cdot(i, wall_v[idx], wall_v[n + idx],
                NDIM == 3 ? wall_v[2 * n + idx] : 0);
#endif
      F[0] -= c0(i) * g;
      F[1] -= c1(i) * g;
#if NDIM == 3
      F[2] -= c2(i) * g;
#endif
    }
  }
#pragma unroll
  for (int d = 0; d < NDIM; ++d)
    out[d * nodes + t] = F[d];
}

// ------------------------------------------------------------------------------------
// wall_force_kernel transposed: each population a solid node's force reads off
// its fluid neighbour x + c_i gains -2 c_i . the force's adjoint, one writer
__global__ void wall_force_adjoint_kernel(
    const real_t *__restrict__ force_bar,
    const unsigned char *__restrict__ flags, real_t *__restrict__ lam,
    const long long n, const int N0
#if NDIM >= 2
    ,
    const int N1, const int s0
#endif
#if NDIM >= 3
    ,
    const int N2, const int s1
#endif
) {
#if NDIM == 2
  const int N2 = 0, s1 = 0;
  const long long nodes = (long long)(N0 - 2) * (N1 - 2);
#else
  const long long nodes = (long long)(N0 - 2) * (N1 - 2) * (N2 - 2);
#endif
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  int a0, a1, a2, idx;
  if (!interior_node(t, N0, N1, N2, s0, s1, a0, a1, a2, idx) ||
      flags[idx] == FLUID)
    return;
#if NDIM == 3
  const real_t b2 = force_bar[2 * nodes + t];
#else
  const real_t b2 = 0;
#endif
  const real_t b0 = force_bar[t], b1 = force_bar[nodes + t];
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(opp(i), idx, NODE); // x + c_i
    if (flags[nb] == FLUID)
      lam[opp(i) * n + nb] -= 2 * cdot_full(i, b0, b1, b2);
  }
}

// what define_cover refuses: a force, a resistance, a scalar, 3D half storage
#if !defined(USE_FORCE) && !defined(USE_BRINKMAN) && !defined(SCALAR) &&      \
    !defined(USE_MASK)
// ------------------------------------------------------------------------------------
// each interior node a moving solid uncovers (solid, neither fixed nor covered)
// refilled with the equilibrium of its fluid neighbours' mean density and
// velocity, rest where none is fluid; covered per interior node
__global__ void refill_kernel(store_t *__restrict__ f,
                              const unsigned char *__restrict__ flags,
                              const unsigned char *__restrict__ fixed,
                              const real_t *__restrict__ covered,
                              const long long n, const int N0
#if NDIM >= 2
                              ,
                              const int N1, const int s0
#endif
#if NDIM >= 3
                              ,
                              const int N2, const int s1
#endif
) {
#if NDIM == 2
  const int N2 = 0, s1 = 0;
#endif
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  int a0, a1, a2, idx;
  if (!interior_node(t, N0, N1, N2, s0, s1, a0, a1, a2, idx) ||
      flags[idx] == FLUID || fixed[idx] || covered[t] != 0)
    return;
  real_t rho = 0, u0 = 0, u1 = 0, u2 = 0;
  int fluid = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(i, idx, a0, a1, a2, N0, N1, N2, s0, s1);
    if (flags[nb] != FLUID)
      continue;
    real_t drho = 0, j0 = 0, j1 = 0, j2 = 0;
#pragma unroll
    for (int k = 0; k < Q; ++k) {
      const real_t g = load(f[k * n + nb]);
      drho += g;
      j0 += c0(k) * g;
      j1 += c1(k) * g;
#if NDIM == 3
      j2 += c2(k) * g;
#endif
    }
    rho += 1 + drho;
    u0 += j0 / (1 + drho), u1 += j1 / (1 + drho), u2 += j2 / (1 + drho);
    ++fluid;
  }
  if (fluid)
    rho /= fluid, u0 /= fluid, u1 /= fluid, u2 /= fluid;
  else
    rho = 1;
  const real_t uu = (real_t)1.5 * (u0 * u0 + u1 * u1 + u2 * u2);
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t cu = 3 * cdot(i, u0, u1, u2);
    save(f[i * n + idx],
         w(i) * (rho * (1 + cu + (real_t)0.5 * cu * cu - uu) - 1));
  }
}

// ------------------------------------------------------------------------------------
// the flags of the interior: solid where fixed or covered, else fluid
__global__ void cover_kernel(unsigned char *__restrict__ flags,
                             const unsigned char *__restrict__ fixed,
                             const real_t *__restrict__ covered,
                             const long long, const int N0
#if NDIM >= 2
                             ,
                             const int N1, const int s0
#endif
#if NDIM >= 3
                             ,
                             const int N2, const int s1
#endif
) {
#if NDIM == 2
  const int N2 = 0, s1 = 0;
#endif
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  int a0, a1, a2, idx;
  if (interior_node(t, N0, N1, N2, s0, s1, a0, a1, a2, idx))
    flags[idx] = fixed[idx] || covered[t] != 0 ? SOLID : FLUID;
}
#endif

#if OUTFLOW
// ------------------------------------------------------------------------------------
__global__ void outflow_kernel(store_t *__restrict__ f, const long long n,
                               const int ghost, const int image, const int Ma,
                               const int sa, const int Mb, const int sb) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= Ma * Mb)
    return;
  const int base = (t / Mb) * sa + (t % Mb) * sb;
  const int gi = base + ghost, ai = base + image;

  real_t g[Q], out[Q];
#pragma unroll
  for (int i = 0; i < Q; ++i)
    g[i] = load(f[i * n + ai]);
  outflow(g, out);
#pragma unroll
  for (int i = 0; i < Q; ++i)
    save(f[i * n + gi], out[i]);
}

// ------------------------------------------------------------------------------------
__global__ void outflow_adjoint_kernel(real_t *__restrict__ lam,
                                       const real_t *__restrict__ f,
                                       const long long n, const int ghost,
                                       const int image, const int Ma,
                                       const int sa, const int Mb,
                                       const int sb) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= Ma * Mb)
    return;
  const int base = (t / Mb) * sa + (t % Mb) * sb;
  const int gi = base + ghost, ai = base + image;

  real_t drho_bar, jb0, jb1, jb2;
  outflow_adjoint(f + ai, n, lam + gi, n, drho_bar, jb0, jb1, jb2);
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    lam[i * n + ai] += lam[i * n + gi] + drho_bar + cdot_full(i, jb0, jb1, jb2);
    lam[i * n + gi] = 0;
  }
}
#endif

// the buoyant adjoint refuses a slip face and a moving solid
#if defined(SCALAR) && !defined(CUMULANT) && NDIM == 2 && !SLIP &&            \
    !defined(NODAL_WALLS)
// ------------------------------------- buoyant adjoint
// collide_buoyant transposed about the pulled g and h: the adjoints mu and mus
// of the pulled populations and a_bar of the resistance from the outputs' lam
// and sig
__device__ __forceinline__ void collide_buoyant_adjoint(
    const real_t *g, const real_t *h, const real_t *lam, const real_t *sig,
    real_t *mu, real_t *mus, real_t &a_bar, const real_t omega_plus,
    const real_t omega_minus, const real_t omega_s_plus,
    const real_t omega_s_minus, const real_t b0, const real_t b1,
    const real_t reference, const real_t a) {
  // the forward's scalar, buoyancy and moments
  real_t T = 0;
#pragma unroll
  for (int i = 0; i < QS; ++i)
    T += h[i];
  const real_t F0 = b0 * (T - reference), F1 = b1 * (T - reference);
  real_t drho, rho, u0, u1, u2;
  velocity(g, F0, F1, 0, a, drho, rho, u0, u1, u2);
  const real_t D = rho + a / 2, uu = (real_t)1.5 * (u0 * u0 + u1 * u1);
  const real_t G0 = F0 - a * u0, G1 = F1 - a * u1;
  const real_t kp = 1 - omega_plus / 2, km = 1 - omega_minus / 2;

  // the scalar's collision: the adjoints of T and of u through ws T (1 + cu)
  real_t T_bar = 0, S0 = 0, S1 = 0;
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    const real_t l = ws(i) * sig[i];
    T_bar += l * (omega_s_plus + omega_s_minus * 3 * cdot_full(i, u0, u1, 0));
    S0 += l * c0(i);
    S1 += l * c1(i);
  }
  real_t ub0 = 3 * omega_s_minus * T * S0, ub1 = 3 * omega_s_minus * T * S1;

  // the flow's collision: the adjoints of drho, u and G
  real_t drho_bar = 0, L = 0, A0 = 0, A1 = 0, B0 = 0, B1 = 0;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const real_t l = w(i) * lam[i];
    const real_t cu = 3 * cdot_full(i, u0, u1, 0);
    const real_t cG = 3 * cdot_full(i, G0, G1, 0);
    drho_bar += l * (omega_plus * (1 + (real_t)0.5 * cu * cu - uu) +
                     omega_minus * cu);
    const real_t a_i = 3 * (rho * (omega_plus * cu + omega_minus) + kp * cG);
    const real_t b_i = 3 * (kp * cu + km);
    L += l;
    A0 += l * a_i * c0(i);
    A1 += l * a_i * c1(i);
    B0 += l * b_i * c0(i);
    B1 += l * b_i * c1(i);
  }
  ub0 += A0 - 3 * L * (omega_plus * rho * u0 + kp * G0);
  ub1 += A1 - 3 * L * (omega_plus * rho * u1 + kp * G1);
  const real_t Gb0 = B0 - 3 * kp * L * u0, Gb1 = B1 - 3 * kp * L * u1;

  // G = F - a u, u = (j + F / 2) / D, D = rho + a / 2, F = b (T - reference)
  ub0 -= a * Gb0;
  ub1 -= a * Gb1;
  const real_t D_bar = -(u0 * ub0 + u1 * ub1) / D;
  const real_t jb0 = ub0 / D, jb1 = ub1 / D;
  drho_bar += D_bar;
  T_bar += b0 * (Gb0 + jb0 / 2) + b1 * (Gb1 + jb1 / 2);

  // each pulled population's: its pair's, then the moments'
  const real_t diag = 1 - (omega_plus + omega_minus) / 2;
  const real_t cross = (omega_minus - omega_plus) / 2;
#pragma unroll
  for (int i = 0; i < Q; ++i)
    mu[i] = diag * lam[i] + cross * lam[opp(i)] + drho_bar +
            cdot_full(i, jb0, jb1, 0);
  const real_t diag_s = 1 - (omega_s_plus + omega_s_minus) / 2;
  const real_t cross_s = (omega_s_minus - omega_s_plus) / 2;
#pragma unroll
  for (int i = 0; i < QS; ++i)
    mus[i] = diag_s * sig[i] + cross_s * sig[opp(i)] + T_bar;
  a_bar = D_bar / 2 - (u0 * Gb0 + u1 * Gb1);
}

// ------------------------------------------------------------------------------------
__global__ void buoyant_adjoint_kernel(
    const real_t *__restrict__ f, const real_t *__restrict__ lam_src,
    real_t *__restrict__ lam_dst,
#ifdef USE_BRINKMAN
    real_t *__restrict__ dalpha,
#endif
    const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
    const real_t omega_s_plus, const real_t omega_s_minus, const real_t b0,
    const real_t b1, const real_t reference, const real_t *__restrict__ held,
#ifdef USE_TILES
    const int *__restrict__ tiles,
#endif
    const long long n, const int N0, const int N1, const int s0) {
  INTERIOR_OR_RETURN
  if (flags[idx] != FLUID)
    return;

  // the step at this node, recomputed about the state f, transposed
  real_t g[Q], h[QS], lam[Q], sig[QS], mu[Q], mus[QS];
  pull(g, f, flags, wall_u, idx, n, NODE, 0);
  pull_scalar(h, f + Q * n, flags, held, idx, n, NODE);
#pragma unroll
  for (int i = 0; i < Q; ++i)
    lam[i] = lam_src[i * n + idx];
#pragma unroll
  for (int i = 0; i < QS; ++i)
    sig[i] = lam_src[(Q + i) * n + idx];
#ifdef USE_BRINKMAN
  const real_t a = alpha[idx];
#else
  const real_t a = 0;
#endif
  real_t a_bar;
  collide_buoyant_adjoint(g, h, lam, sig, mu, mus, a_bar, omega_plus,
                          omega_minus, omega_s_plus, omega_s_minus, b0, b1,
                          reference, a);
#ifdef USE_BRINKMAN
  dalpha[idx] = a_bar;
#endif

  // the pulls transposed, an anti-bounce-back negated: each slot one writer
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int nb = neighbour(i, idx, NODE);
    if (flags[nb] == FLUID)
      lam_dst[i * n + nb] = mu[i];
    else
      lam_dst[opp(i) * n + idx] = mu[i];
  }
#pragma unroll
  for (int i = 0; i < QS; ++i) {
    const int nb = neighbour(i, idx, NODE);
    if (flags[nb] == FLUID)
      lam_dst[(Q + i) * n + nb] = mus[i];
    else
      lam_dst[(Q + opp(i)) * n + idx] =
          held_face(i, a0, a1, N0, N1) < 0 ? mus[i] : -mus[i];
  }
}
#endif
#endif

#if defined(STEPS) && !defined(ADJOINT_BLOCK)
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(TILE1 *ROWS) blocked_kernel(
    const store_t *__restrict__ src, store_t *__restrict__ dst,
    const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
#ifdef USE_BRINKMAN
    const real_t *__restrict__ alpha,
#endif
#ifdef TILE_LIST
    const int *__restrict__ tiles,
#endif
#ifdef RECORD
    const long long record, // between the states dst holds, step by step
#endif
    const long long n, const int N0, const int N1, const int s0) {
  extern __shared__ real_t shared[];
  real_t *sh = shared + TILE1 + 1; // [Q][TILE0][TILE1] between guard rows
#ifdef DOUBLE_TILE
  real_t *next = sh + Q * TILE0 * TILE1 + TILE1 + 1; // the state a step writes
  const int states = 2;
#else
  real_t *next = sh;
  const int states = 1;
#endif
  // the tile's flags in a fluid ring, after the populations
  unsigned char *sf = (unsigned char *)(shared + states * Q * TILE0 * TILE1 +
                                        (states + 1) * (TILE1 + 1));
  const int ty = threadIdx.x, row = threadIdx.y;
#ifdef TILE_LIST
  const int tile = tiles[blockIdx.x]; // row and column of the tile, 16 bits each
  const int lo0 = 1 + (tile >> 16) * C0, lo1 = 1 + (tile & 0xffff) * C1;
#else
  const int lo0 = 1 + blockIdx.y * C0, lo1 = 1 + blockIdx.x * C1;
#endif
  const int v1 = lo1 - STEPS + ty;
  const int r1 = real_node(v1, N1, PERIODIC & 2);
#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif
#ifndef OPEN
  real_t uw[4][2]; // the wall velocity per face code
#pragma unroll
  for (int f = 0; f < 4; ++f)
#pragma unroll
    for (int d = 0; d < 2; ++d)
      uw[f][d] = wall_u[f * NDIM + d];
#endif
#ifdef RECORD
  // the walls of step t of the launch, a row of wall_u each
  auto walls = [&](const int t) {
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
      for (int d = 0; d < 2; ++d)
        uw[f][d] = wall_u[(t * 4 + f) * NDIM + d];
  };
#endif

  // the thread's nodes, their flags and neighbours, loaded once: bit i of links
  // set where population i bounces back, bit Q + i where off a moving wall,
  // whose face code takes bits 2 i and 2 i + 1 of faces
  real_t g[NODES][Q], a[NODES];
  int r0[NODES];
  unsigned links[NODES], faces[NODES], stepped = 0;
#ifndef OPEN
  for (int m = row * TILE1 + ty; m < (TILE0 + 2) * (TILE1 + 2);
       m += ROWS * TILE1)
    sf[m] = FLUID;
  __syncthreads();
#endif
#pragma unroll
  for (int k = 0; k < NODES; ++k) {
    const int x = row + k * ROWS;
    r0[k] = real_node(lo0 - STEPS + x, N0, PERIODIC & 1);
    const bool inside = r0[k] >= 0 && r1 >= 0;
    const int idx = r0[k] * s0 + r1;
    const unsigned char fl = inside ? flags[idx] : SOLID;
#ifndef OPEN
    sf[(x + 1) * (TILE1 + 2) + ty + 1] = fl;
#endif
    if (fl == FLUID && r0[k] >= 1 && r0[k] <= N0 - 2 && r1 >= 1 &&
        r1 <= N1 - 2)
      stepped |= 1u << k;
#ifdef USE_BRINKMAN
    a[k] = inside ? alpha[idx] : 0;
#else
    a[k] = 0;
#endif
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      g[k][i] = inside ? load(src[i * n + idx]) : 0;
      SH(i, x, ty) = g[k][i];
#ifdef DOUBLE_TILE
      NEXT(i, x, ty) = g[k][i]; // for the slots no step writes
#endif
    }
  }
#ifdef OPEN
  stepped = ~0u; // interior fluid alone, so the step loop carries no branch
#endif
  __syncthreads();
#ifndef OPEN
  // the ring is fluid: the tile edge pulls garbage instead of bouncing back
#pragma unroll
  for (int k = 0; k < NODES; ++k) {
    const int x = row + k * ROWS;
    links[k] = faces[k] = 0;
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      const unsigned char nf =
          sf[(x + 1 - c0(i)) * (TILE1 + 2) + ty + 1 - c1(i)];
      links[k] |= (nf != FLUID) << i | (nf >= WALL) << (Q + i);
      faces[k] |= (nf >= WALL ? nf - WALL : 0) << (2 * i);
    }
  }
#if NODES > 1
#pragma unroll
  for (int k = 0; k < NODES; ++k)
    if ((stepped >> k) & 1)
      bounce_back(sh, links[k], faces[k], uw, row + k * ROWS, ty);
  __syncthreads();
#endif
#endif

  // write back the core, each ghost with the interior node it clamps to
  const int k1 = PERIODIC & 2 ? v1 : min(max(v1, 1), N1 - 2);
  const bool column = r1 >= 0 && k1 >= lo1 && k1 < lo1 + C1 && k1 <= N1 - 2;
  auto write_core = [&](store_t *__restrict__ out) {
    if (!column)
      return;
#pragma unroll
    for (int k = 0; k < NODES; ++k) {
#ifndef OPEN
      // a solid's slots hold what the tile edge bounced into them
      if (sf[(row + k * ROWS + 1) * (TILE1 + 2) + ty + 1] != FLUID)
        continue;
#endif
      const int v0 = lo0 - STEPS + row + k * ROWS;
      const int k0 = PERIODIC & 1 ? v0 : min(max(v0, 1), N0 - 2);
      if (r0[k] >= 0 && k0 >= lo0 && k0 < lo0 + C0 && k0 <= N0 - 2)
#pragma unroll
        for (int i = 0; i < Q; ++i)
          save(out[i * n + r0[k] * s0 + r1],
               i == 0 ? g[k][0] : SH(i, row + k * ROWS, ty));
    }
  };

  for (int t = 0; t < STEPS; ++t) {
#if defined(RECORD) && NODES == 1
    if (t)
      walls(t); // a thread of one node adds the wall term as it pulls
#endif
    // the tile edge pulls garbage, which never reaches the core
#pragma unroll
    for (int k = 0; k < NODES; ++k) {
      if (!((stepped >> k) & 1))
        continue;
      // shared memory holds the tile's state, bounced back populations in the
      // solid neighbours' slots, so g[k] is free to pull into; the resting
      // population stays in its register
      const int x = row + k * ROWS;
#if NODES > 1 || defined(OPEN)
#pragma unroll
      for (int i = 1; i < Q; ++i)
        g[k][i] = SH(i, x - c0(i), ty - c1(i));
#else
      // a thread of one node has the registers to bounce back as it pulls
#pragma unroll
      for (int i = 1; i < Q; ++i) {
        // one load: the neighbour's slot, or the own opposite to bounce back
        const bool back = (links[k] >> i) & 1;
        const int j = back ? (opp(i) * TILE0 + x) * TILE1 + ty
                           : (i * TILE0 + x - c0(i)) * TILE1 + ty - c1(i);
        g[k][i] = sh[j];
        if ((links[k] >> (Q + i)) & 1) {
          const int f = (faces[k] >> (2 * i)) & 3;
          g[k][i] += 6 * w(i) * cdot(i, uw[f][0], uw[f][1], 0);
        }
      }
#endif
      collide(g[k], g[k], omega_plus, omega_minus, F0, F1, F2, a[k]);
#ifdef STORE_HALF
#pragma unroll
      for (int i = 0; i < Q; ++i)
        g[k][i] = rounded(g[k][i]); // as the plain step stores and reloads it
#endif
    }
#ifndef DOUBLE_TILE
    __syncthreads(); // the pulls read the state the stores overwrite
#endif
#pragma unroll
    for (int k = 0; k < NODES; ++k)
      if ((stepped >> k) & 1)
        // the resting population only for the outflow images
#pragma unroll
        for (int i = OUTFLOW ? 0 : 1; i < Q; ++i)
          NEXT(i, row + k * ROWS, ty) = g[k][i];
#if NODES > 1 && !defined(OPEN)
#ifdef RECORD
    if (t + 1 < STEPS)
      walls(t + 1); // what this bounces back the next step pulls
#endif
    // from shared memory, where the thread's own writes are visible to it
#pragma unroll
    for (int k = 0; k < NODES; ++k)
      if ((stepped >> k) & 1 && links[k] & ((1u << Q) - 1))
        bounce_back(next, links[k], faces[k], uw, row + k * ROWS, ty);
#endif
    __syncthreads();
    real_t *const read = sh;
    sh = next;
    next = read;

#ifndef OPEN
    // the outflow refills, face by face in the order of define_fill
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      if (!((OUTFLOW >> f) & 1))
        continue;
      unsigned ghost = 0;
#pragma unroll
      for (int k = 0; k < NODES; ++k) {
        // a solid ghost is never read, and holds bounced back populations
        const int x0 = row + k * ROWS;
        if (r0[k] < 0 || r1 < 0 || !on_face(f, r0[k], r1, N0, N1) ||
            sf[(x0 + 1) * (TILE1 + 2) + ty + 1] != FLUID)
          continue;
        ghost |= 1u << k;
        const int x = row + k * ROWS + (f == 0) - (f == 1);
        const int y = ty + (f == 2) - (f == 3);
        real_t im[Q];
#pragma unroll
        for (int i = 0; i < Q; ++i)
          im[i] = SH(i, x, y);
        outflow(im, g[k]);
#ifdef STORE_HALF
#pragma unroll
        for (int i = 0; i < Q; ++i)
          g[k][i] = rounded(g[k][i]);
#endif
      }
      // no barrier: an image never lies on its own face, so no ghost is read
#pragma unroll
      for (int k = 0; k < NODES; ++k)
        if ((ghost >> k) & 1)
#pragma unroll
          for (int i = 0; i < Q; ++i)
            SH(i, row + k * ROWS, ty) = g[k][i];
      __syncthreads();
    }
#endif
#ifdef RECORD
    write_core(dst + t * record);
#endif
  }
#ifndef RECORD
  write_core(dst);
#endif
}
#endif

#ifdef ADJOINT_BLOCK
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(TILE0 *TILE1) blocked_adjoint_kernel(
    const real_t *__restrict__ f, const real_t *__restrict__ lam_src,
    real_t *__restrict__ lam_dst, const real_t *__restrict__ dJdf,
    const real_t *dalpha_start, real_t *dalpha,
    const unsigned char *__restrict__ flags,
    const real_t *__restrict__ wall_u, const real_t omega_plus,
    const real_t omega_minus,
#ifdef USE_FORCE
    const real_t F0, const real_t F1, const real_t F2,
#endif
    const real_t *__restrict__ alpha,
#ifdef TRANSIENT
    const long long record, // between the states f holds, step by step
#endif
    const long long n, const int N0, const int N1, const int s0) {
  extern __shared__ real_t shared[];
  real_t *mu_sh = shared;                        // [Q][TILE0][TILE1]
  real_t *ghost_sh = shared + Q * TILE0 * TILE1; // the outflow ghosts' lam
  // per node in a ring: 0 not fluid, 1 fluid that does not step, 2 stepped
  unsigned char *kind = (unsigned char *)(shared + 2 * Q * TILE0 * TILE1);
#define MU(i, x, y) mu_sh[((i) * TILE0 + (x)) * TILE1 + (y)]
#define GHOST(i, x, y) ghost_sh[((i) * TILE0 + (x)) * TILE1 + (y)]
#define KIND(x, y) kind[((x) + 1) * (TILE1 + 2) + (y) + 1]
  const int ty = threadIdx.x, x = threadIdx.y;
  const int lo0 = 1 + blockIdx.y * C0, lo1 = 1 + blockIdx.x * C1;
  const int v0 = lo0 - STEPS + x, v1 = lo1 - STEPS + ty;
  const int idx = v0 * s0 + v1;
#ifndef USE_FORCE
  const real_t F0 = 0, F1 = 0, F2 = 0;
#endif

  // the ring steps nowhere, so a slot pulled across it takes dJdf
  for (int m = x * TILE1 + ty; m < (TILE0 + 2) * (TILE1 + 2);
       m += TILE0 * TILE1)
    kind[m] = 1;
  __syncthreads();
  const bool inside = v0 >= 0 && v0 <= N0 - 1 && v1 >= 0 && v1 <= N1 - 1;
  const bool fluid = inside && flags[idx] == FLUID;
  const bool stepped =
      fluid && v0 >= 1 && v0 <= N0 - 2 && v1 >= 1 && v1 <= N1 - 2;
  KIND(x, ty) = stepped ? 2 : fluid;

  // the node's adjoint and dJdf, and its collision linearised once about f
  real_t lam[Q] = {}, dj[Q] = {};
  if (fluid)
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      lam[i] = lam_src[i * n + idx];
      dj[i] = dJdf[i * n + idx];
      if (!stepped)
        GHOST(i, x, ty) = lam[i];
    }
  // the collision linearised about the state of step t: once a launch for a
  // steady f, else about state k - t of f, its walls row k - t of wall_u
  Linearised s = {};
  auto linearise_step = [&](const int t) {
#ifdef TRANSIENT
    const real_t *ft = f - t * record, *uw = wall_u - t * 4 * NDIM;
#else
    const real_t *ft = f, *uw = wall_u;
#endif
    real_t g[Q];
    pull(g, ft, flags, uw, idx, n, v0, v1, 0, N0, N1, 0, s0, 0, 0);
    s = linearise(g, omega_plus, omega_minus, F0, F1, F2, alpha[idx]);
  };
  int images = 0; // bit face set where the node is the image of its ghost
  if (stepped) {
#ifndef TRANSIENT
    linearise_step(0);
#endif
    const bool beside[4] = {v0 == 1, v0 == N0 - 2, v1 == 1, v1 == N1 - 2};
#pragma unroll
    for (int face = 0; face < 4; ++face)
      images |= (((OUTFLOW >> face) & 1) && beside[face]) << face;
  }
  __syncthreads();

#ifdef TRANSIENT
  real_t a_bar = stepped ? dalpha_start[idx] : 0; // the gradient summed on
#else
  real_t a_bar = 0;
#endif
  for (int t = 0; t < STEPS; ++t) {
    if (stepped) {
#ifdef TRANSIENT
      linearise_step(t);
      const real_t *f_next = f - (t - 1) * record; // the refills read
#else
      const real_t *f_next = f;
#endif
      // the outflow refills transposed at their image, in reverse
#pragma unroll
      for (int face = 3; face >= 0; --face) {
        const int gx = x + (face == 1) - (face == 0);
        const int gy = ty + (face == 3) - (face == 2);
        if (!((images >> face) & 1) || gx < 0 || gx >= TILE0 || gy < 0 ||
            gy >= TILE1)
          continue; // a ghost past the tile leaves halo garbage alone
        real_t drho_bar, jb0, jb1, jb2;
        outflow_adjoint(f_next + idx, n, &GHOST(0, gx, gy), TILE0 * TILE1,
                        drho_bar, jb0, jb1, jb2);
#pragma unroll
        for (int i = 0; i < Q; ++i)
          lam[i] += GHOST(i, gx, gy) + drho_bar + cdot_full(i, jb0, jb1, jb2);
      }
      real_t lm[Q];
      const Transposed tr = collide_adjoint([&](const int i) { return lam[i]; },
                                            s, omega_plus, omega_minus, lm);
#ifdef TRANSIENT
      a_bar = a_bar + tr.a_bar;
#else
      a_bar = tr.a_bar;
#endif
#pragma unroll
      for (int i = 0; i < Q; ++i)
        MU(i, x, ty) = pulled_adjoint(i, lm, tr, omega_plus, omega_minus);
    }
    __syncthreads();
    // the transposed pull as a gather: slot j from the node x + c_j it pulled
    // from, or from the own node where it bounced back
    if (fluid) {
#pragma unroll
      for (int j = 0; j < Q; ++j) {
        const int k = KIND(x + c0(j), ty + c1(j));
        if (k == 2)
          lam[j] = dj[j] + MU(j, x + c0(j), ty + c1(j));
        else if (k == 0 && stepped)
          lam[j] = dj[j] + MU(opp(j), x, ty);
        else
          lam[j] = dj[j];
        if (!stepped)
          GHOST(j, x, ty) = lam[j];
      }
    }
    __syncthreads();
  }

  // write back the core, each ghost with the interior node it clamps to
  const int k0 = min(max(v0, 1), N0 - 2), k1 = min(max(v1, 1), N1 - 2);
  if (!fluid || k0 < lo0 || k0 >= lo0 + C0 || k1 < lo1 || k1 >= lo1 + C1)
    return;
#pragma unroll
  for (int i = 0; i < Q; ++i)
    lam_dst[i * n + idx] = lam[i];
  if (stepped)
#ifdef TRANSIENT
    dalpha[idx] = a_bar;
#else
    dalpha[idx] = dalpha_start[idx] + a_bar;
#endif
}
#endif

} // extern "C"
