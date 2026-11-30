// Compile-time configuration (set via -D flags from rates.py):
//   USE_FLOAT
//   NDIM = 2 | 3
//   PERIODIC0, PERIODIC1, PERIODIC2   periodic axis, else closed faces
//   WRITES   bit k: the pass writes field k, else copies it
//   TICK   the last pass of a step: it advances the clock
//   DIAGONALS   the diagonal neighbours, for nb2, open2 and grad
//   BOUND   dt the least of the clock's dt, the links' bound and the time left
//   FLUXES   the kernel evaluating the link fluxes on a state
//   STAGES   the stage kernel of a step in stages (the explicit midpoint)
//   BOX   the stepped nodes those inside the ghost ring, none held: the codes
//         from the node's position, not loaded
//   READS   the values euler_kernel gathers at the node from other states,
//           rd_[k] in the body
// The preamble's STEPS above 1 (2D): march_kernel, STEPS steps in one pass
// The preamble's LINKS: the slopes at every node, for a links body
// The preamble's ISOLAP_TRANSPOSED: isolap_transposed_ for a body
// Prepended: prelude.cuh and the model preamble (NF, the constants, INV_H_<d>,
// their list INV_H, INV_H2_<d>, rates(...), link_bound(...), gather(...))

// ------------------------------------- node state
// one node's NF components, in the widest aligned vector loads they fill
__device__ __forceinline__ void load(real_t *v, const real_t *__restrict__ src,
                                     int idx) {
  const real_t *p = src + (size_t)idx * NF;
#if defined(USE_FLOAT) && NF % 4 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 4) {
    const float4 q = __ldg(reinterpret_cast<const float4 *>(p + k));
    v[k] = q.x, v[k + 1] = q.y, v[k + 2] = q.z, v[k + 3] = q.w;
  }
#elif defined(USE_FLOAT) && NF % 2 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 2) {
    const float2 q = __ldg(reinterpret_cast<const float2 *>(p + k));
    v[k] = q.x, v[k + 1] = q.y;
  }
#elif NF % 2 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 2) {
    const double2 q = __ldg(reinterpret_cast<const double2 *>(p + k));
    v[k] = q.x, v[k + 1] = q.y;
  }
#else
#pragma unroll
  for (int k = 0; k < NF; k++)
    v[k] = __ldg(p + k);
#endif
}

__device__ __forceinline__ void store(real_t *__restrict__ dst, int idx,
                                      const real_t *v) {
  real_t *p = dst + (size_t)idx * NF;
#if defined(USE_FLOAT) && NF % 4 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 4)
    *reinterpret_cast<float4 *>(p + k) =
        make_float4(v[k], v[k + 1], v[k + 2], v[k + 3]);
#elif defined(USE_FLOAT) && NF % 2 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 2)
    *reinterpret_cast<float2 *>(p + k) = make_float2(v[k], v[k + 1]);
#elif NF % 2 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 2)
    *reinterpret_cast<double2 *>(p + k) = make_double2(v[k], v[k + 1]);
#else
#pragma unroll
  for (int k = 0; k < NF; k++)
    p[k] = v[k];
#endif
}

// one node's NF components between registers and shared memory, in the
// widest aligned vectors they fill
__device__ __forceinline__ void copy(real_t *dst, const real_t *src) {
#if defined(USE_FLOAT) && NF % 4 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 4)
    *reinterpret_cast<float4 *>(dst + k) =
        *reinterpret_cast<const float4 *>(src + k);
#elif defined(USE_FLOAT) && NF % 2 == 0 || !defined(USE_FLOAT) && NF % 2 == 0
#pragma unroll
  for (int k = 0; k < NF; k += 2)
#ifdef USE_FLOAT
    *reinterpret_cast<float2 *>(dst + k) =
        *reinterpret_cast<const float2 *>(src + k);
#else
    *reinterpret_cast<double2 *>(dst + k) =
        *reinterpret_cast<const double2 *>(src + k);
#endif
#else
#pragma unroll
  for (int k = 0; k < NF; k++)
    dst[k] = src[k];
#endif
}

#define STEPPED 0x80 // a node the step updates; bit 2 d + side: link open
#define HELD 0x40    // a node read across a link, not stepped

// whether position x of an axis of n nodes lies inside the ghost ring
__device__ __forceinline__ bool in_ring(int x, int n, bool periodic) {
  return periodic || (x >= 1 && x <= n - 2);
}

// the link code of node idx at a, from the codes or, in a BOX, from its
// position: stepped inside the ring, a link open into a node inside it
__device__ __forceinline__ unsigned char
node_code(const unsigned char *__restrict__ links, int idx, const int *a,
          const int *n) {
#ifdef BOX
  const bool per[] = {P0, P1, P2};
  bool stepped = true;
  int code = STEPPED;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    stepped &= in_ring(a[d], n[d], per[d]);
    code |= int(in_ring(a[d] - 1, n[d], per[d])) << 2 * d |
            int(in_ring(a[d] + 1, n[d], per[d])) << (2 * d + 1);
  }
  return stepped ? code : 0;
#else
  return links[idx];
#endif
}

// the thread's node, its position a, the extents n, strides st and its code,
// returning unless it is stepped
#if NDIM == 2
#define AXES_ const int a[] = {a0, a1}, n[] = {N0, N1}, st[] = {s0, 1};
#else
#define AXES_                                                                  \
  const int a[] = {a0, a1, a2}, n[] = {N0, N1, N2}, st[] = {s0, s1, 1};
#endif
#define STEPPED_NODE_OR_RETURN                                                 \
  NODE_OR_RETURN                                                               \
  AXES_                                                                        \
  const unsigned char code = node_code(links, idx, a, n);                      \
  if (!(code & STEPPED))                                                       \
    return;

// --------------------------------------- links
// the neighbour across the link of axis d, side 0 below or 1 above, the node
// itself where the link is closed, wrapped across the ends of a periodic axis
__device__ __forceinline__ int across(int idx, unsigned char code, int d,
                                      int side, int a, int n, int s,
                                      bool periodic) {
  if (!(code >> (2 * d + side) & 1))
    return idx;
  if (periodic && side == 0 && a == 0)
    return idx + (n - 1) * s;
  if (periodic && side == 1 && a == n - 1)
    return idx - (n - 1) * s;
  return side ? idx + s : idx - s;
}

// the neighbours nb[(2 d + side) * NF + k] of every component across the
// node's links, the node itself where a link is closed
__device__ __forceinline__ void neighbours(real_t *nb,
                                           const real_t *__restrict__ src,
                                           int idx, unsigned char code,
                                           const int *a, const int *n,
                                           const int *st) {
  const bool per[] = {P0, P1, P2};
#pragma unroll
  for (int d = 0; d < NDIM; d++)
#pragma unroll
    for (int side = 0; side < 2; side++)
      load(nb + (2 * d + side) * NF, src,
           across(idx, code, d, side, a[d], n[d], st[d], per[d]));
}

#ifdef DIAGONALS
// the neighbours nd[(4 pair + 2 s0 + s1) * NF + k] across the diagonals of the
// axis pairs d0 < d1, side s0 along d0 and s1 along d1, and their open bits:
// open where the neighbour is stepped or held, a periodic axis wrapped
__device__ __forceinline__ unsigned diagonals(real_t *nd, const real_t *s,
                                              const real_t *__restrict__ src,
                                              const unsigned char *links,
                                              int idx, const int *a,
                                              const int *n, const int *st) {
  const bool per[] = {P0, P1, P2};
  unsigned open = 0;
  int pair = 0;
#pragma unroll
  for (int d0 = 0; d0 < NDIM; d0++)
#pragma unroll
    for (int d1 = d0 + 1; d1 < NDIM; d1++, pair++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int s0 = q >> 1, s1 = q & 1, slot = 4 * pair + q;
        int j = idx;
        const int dd[] = {d0, d1}, ss[] = {s0, s1};
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int d = dd[e];
          if (per[d] && ss[e] == 0 && a[d] == 0)
            j += (n[d] - 1) * st[d];
          else if (per[d] && ss[e] == 1 && a[d] == n[d] - 1)
            j -= (n[d] - 1) * st[d];
          else
            j += ss[e] ? st[d] : -st[d];
        }
#ifdef BOX // the diagonal off the stepped node's axes d0, d1
        const bool readable = in_ring(a[d0] + (s0 ? 1 : -1), n[d0], per[d0]) &&
                              in_ring(a[d1] + (s1 ? 1 : -1), n[d1], per[d1]);
#else
        const bool readable = links[j] & (STEPPED | HELD);
#endif
        open |= unsigned(readable) << slot;
        if (readable)
          load(nd + slot * NF, src, j);
        else
#pragma unroll
          for (int k = 0; k < NF; k++)
            nd[slot * NF + k] = s[k];
      }
  return open;
}

// the slopes g[e * NF + k] of every component along every axis at the node, and
// gn[((2 d + side) * NDIM + e) * NF + k] along e != d at its neighbour across
// the link (d, side), each from the open links of its node: central between
// two, one-sided next to a closed one, 0 between two closed ones
__device__ __forceinline__ void slopes(rate_t *g, rate_t *gn, const real_t *nb,
                                       const real_t *nd, unsigned char code,
                                       unsigned dcode, const rate_t *inv_h) {
#pragma unroll
  for (int e = 0; e < NDIM; e++) {
    const int count = (code >> 2 * e & 1) + (code >> (2 * e + 1) & 1);
    const rate_t w = inv_h[e] * (count == 2 ? rate_t(0.5) : rate_t(1));
#pragma unroll
    for (int k = 0; k < NF; k++) // a closed link reads the node: no difference
      g[e * NF + k] = rate_t(nb[(2 * e + 1) * NF + k] - nb[2 * e * NF + k]) * w;
  }
#pragma unroll
  for (int d = 0; d < NDIM; d++)
#pragma unroll
    for (int side = 0; side < 2; side++)
#pragma unroll
      for (int e = 0; e < NDIM; e++) {
        rate_t *out = gn + ((2 * d + side) * NDIM + e) * NF;
        if (e == d) {
#pragma unroll
          for (int k = 0; k < NF; k++)
            out[k] = 0;
          continue;
        }
        const real_t *b = nb + (2 * d + side) * NF;
        const int d0 = min(d, e), d1 = max(d, e);
        const int pair = d0 * (2 * NDIM - d0 - 3) / 2 + d1 - 1;
        // the diagonals of the neighbour along -e and +e
        const int lo = 4 * pair + (d0 == d ? 2 * side : side),
                  hi = lo + (d0 == d ? 1 : 2);
        const bool olo = dcode >> lo & 1, ohi = dcode >> hi & 1;
        const rate_t w = inv_h[e] * (olo && ohi ? rate_t(0.5) : rate_t(1));
#pragma unroll
        for (int k = 0; k < NF; k++)
          out[k] = rate_t((ohi ? nd[hi * NF + k] : b[k]) -
                          (olo ? nd[lo * NF + k] : b[k])) *
                   w;
      }
}

// the diagonals ni[slot * NF + k] of the isotropic Laplacian from the
// neighbours nb and the diagonals nd: a diagonal is reached along its first
// axis, then its second, staying put across a closed link
__device__ __forceinline__ void iso_diagonals(real_t *ni, const real_t *nb,
                                              const real_t *nd,
                                              unsigned char code,
                                              unsigned dcode) {
  int pair = 0;
#pragma unroll
  for (int d0 = 0; d0 < NDIM; d0++)
#pragma unroll
    for (int d1 = d0 + 1; d1 < NDIM; d1++, pair++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int s0 = q >> 1, s1 = q & 1, slot = 4 * pair + q;
#pragma unroll
        for (int k = 0; k < NF; k++)
          ni[slot * NF + k] =
              code >> (2 * d0 + s0) & 1
                  ? (dcode >> slot & 1 ? nd[slot * NF + k]
                                       : nb[(2 * d0 + s0) * NF + k])
                  : nb[(2 * d1 + s1) * NF + k];
      }
}

// the isotropic Laplacian of component k: 9 points in 2D, 19 in 3D, the axis
// links weighed 2/3 (1/3 in 3D) and the diagonals ni 1/6 of a uniform spacing,
// so a planar wall mirrors the stencil
__device__ __forceinline__ rate_t isolap_(const real_t *s, const real_t *nb,
                                          const real_t *ni, int k) {
  const rate_t inv_h2[] = {INV_H2_0, INV_H2_1
#if NDIM == 3
                           ,
                           INV_H2_2
#endif
  };
  const rate_t face = NDIM == 2 ? rate_t(2.0 / 3.0) : rate_t(1.0 / 3.0);
  const rate_t diagonal = rate_t(1.0 / 6.0);
  const rate_t c = s[k];
  rate_t lap = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    lap += ((rate_t(nb[2 * d * NF + k]) - c) +
            (rate_t(nb[(2 * d + 1) * NF + k]) - c)) *
           (face * inv_h2[d]);
  int pair = 0;
#pragma unroll
  for (int d0 = 0; d0 < NDIM; d0++)
#pragma unroll
    for (int d1 = d0 + 1; d1 < NDIM; d1++, pair++) {
      rate_t v[4]; // sides (s0, s1) at 2 s0 + s1
#pragma unroll
      for (int q = 0; q < 4; q++) {
        v[q] = rate_t(ni[(4 * pair + q) * NF + k]);
      }
      lap += ((v[0] - c) + (v[3] - c)) * (diagonal * inv_h2[0]);
      lap += ((v[1] - c) + (v[2] - c)) * (diagonal * inv_h2[0]);
    }
  return lap;
}

#ifdef ISOLAP_TRANSPOSED
// the transpose of isolap on component k, 0 off the stepped nodes: what the
// isolap of the neighbours and diagonals reads of the node, from its codes
__device__ __forceinline__ rate_t
isolap_transposed_(const real_t *s, const real_t *nb, const real_t *nd,
                   unsigned char code, unsigned dcode, int k) {
  const rate_t inv_h2[] = {INV_H2_0, INV_H2_1
#if NDIM == 3
                           ,
                           INV_H2_2
#endif
  };
  const rate_t face = NDIM == 2 ? rate_t(2.0 / 3.0) : rate_t(1.0 / 3.0);
  const rate_t diagonal = rate_t(1.0 / 6.0) * inv_h2[0];
  const rate_t c = s[k];
  rate_t lap = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    lap += ((rate_t(nb[2 * d * NF + k]) - c) +
            (rate_t(nb[(2 * d + 1) * NF + k]) - c)) *
           (face * inv_h2[d]);
  int pair = 0;
#pragma unroll
  for (int d0 = 0; d0 < NDIM; d0++)
#pragma unroll
    for (int d1 = d0 + 1; d1 < NDIM; d1++, pair++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int s0 = q >> 1, s1 = q & 1;
        const bool o0 = code >> (2 * d0 + s0) & 1,
                   o1 = code >> (2 * d1 + s1) & 1;
        const bool back0 = code >> (2 * d0 + 1 - s0) & 1,
                   back1 = code >> (2 * d1 + 1 - s1) & 1;
        const int opposite = 4 * pair + 3 - q,
                  beside = 4 * pair + 2 * s0 + 1 - s1;
        if (o0 || o1) // the node's own diagonal leaves it
          lap -= diagonal * c;
        if (dcode >> opposite & 1 && back1)
          lap += diagonal * rate_t(nd[opposite * NF + k]);
        if (back0 && !o1)
          lap += diagonal * rate_t(nb[(2 * d0 + 1 - s0) * NF + k]);
        if (back1 && !(dcode >> beside & 1))
          lap += diagonal * rate_t(nb[(2 * d1 + 1 - s1) * NF + k]);
      }
  return lap;
}
#endif
#endif

// with READS, euler_kernel's pointers to other states and the values rd_ it
// gathers from them at the node, passed on to rates()
#ifdef READS
#define READS_ARGS_ , const real_t *const *__restrict__ reads
#define READ_PARAM_ , const real_t *rd_
#define READ_ARG_ , rd_
#else
#define READS_ARGS_
#define READ_PARAM_
#define READ_ARG_
#endif

// ---------------------------------------- clock
// the step's dt: the clock's, or with a BOUND the least of it, the step's bound
// and the time left to the stop, 0 from the stop on
__device__ __forceinline__ real_t step_dt(const real_t *clock, real_t t,
                                          int parity) {
#ifdef BOUND
  return t < clock[3] ? fmin(fmin(clock[2], clock[4 + parity]), clock[3] - t)
                      : real_t(0);
#else
  return clock[2];
#endif
}

__device__ __forceinline__ real_t infinity() {
#ifdef USE_FLOAT
  return __int_as_float(0x7f800000);
#else
  return __longlong_as_double(0x7ff0000000000000LL);
#endif
}

// visit(lo, hi, d, glo, ghi, low) for the links the stepped node idx owns: up
// along each axis d where open, and down where open into a node not stepped,
// so every link with a stepped end once; lo, hi the fields at its ends below
// and above, glo, ghi their slopes, low the index of the end below
template <class Visit>
__device__ __forceinline__ void
owned_links(const real_t *__restrict__ src,
            const unsigned char *__restrict__ links, int idx,
            unsigned char code, const int *a, const int *n, const int *st,
            Visit visit) {
  const bool per[] = {P0, P1, P2};
  real_t s[NF], nb[2 * NDIM * NF];
  rate_t g[NDIM * NF], gn[2 * NDIM * NDIM * NF];
  load(s, src, idx);
  neighbours(nb, src, idx, code, a, n, st);
#ifdef DIAGONALS
  real_t nd[2 * NDIM * (NDIM - 1) * NF];
  const unsigned dcode = diagonals(nd, s, src, links, idx, a, n, st);
  const rate_t inv_h[] = INV_H;
  slopes(g, gn, nb, nd, code, dcode, inv_h);
#endif
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    if (code >> (2 * d + 1) & 1)
      visit(s, nb + (2 * d + 1) * NF, d, g, gn + (2 * d + 1) * NDIM * NF, idx);
#ifndef BOX // else an open link leads to a stepped node
    const int lo = across(idx, code, d, 0, a[d], n[d], st[d], per[d]);
    if (lo != idx && !(links[lo] & STEPPED))
      visit(nb + 2 * d * NF, s, d, gn + 2 * d * NDIM * NF, g, lo);
#endif
  }
}

// a value's bits, compared exactly in integers
__device__ __forceinline__ long long bits(real_t v) {
#ifdef USE_FLOAT
  return __float_as_int(v);
#else
  return __double_as_longlong(v);
#endif
}

// whether the components of FLUX_FIELDS hold the node's bits at its neighbours
// and every axis has its two links open or closed alike: then its links' fluxes
// get the same arguments up and down and cancel exactly
__device__ __forceinline__ bool still(const real_t *s, const real_t *nb,
                                      const real_t *nd, unsigned char code) {
  bool same = true;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    same &= (code >> 2 * d & 1) == (code >> (2 * d + 1) & 1);
#pragma unroll
  for (int k = 0; k < NF; k++) {
    if (!(FLUX_FIELDS >> k & 1))
      continue;
#pragma unroll
    for (int j = 0; j < 2 * NDIM; j++)
      same &= bits(nb[j * NF + k]) == bits(s[k]);
#ifdef DIAGONALS
#pragma unroll
    for (int j = 0; j < 2 * NDIM * (NDIM - 1); j++)
      same &= bits(nd[j * NF + k]) == bits(s[k]);
#endif
  }
  return same;
}

// the second differences d2[d * NF + k] of the node with state s along each
// axis, from its neighbours nb, in the precision of the rates: float32
// differences of float64 fields
__device__ __forceinline__ void second_differences(rate_t *d2, const real_t *s,
                                                   const real_t *nb) {
  const rate_t inv_h2[] = {INV_H2_0, INV_H2_1
#if NDIM == 3
                           ,
                           INV_H2_2
#endif
  };
#pragma unroll
  for (int d = 0; d < NDIM; d++)
#pragma unroll
    for (int k = 0; k < NF; k++)
      d2[d * NF + k] = ((rate_t(nb[2 * d * NF + k]) - rate_t(s[k])) +
                        (rate_t(nb[(2 * d + 1) * NF + k]) - rate_t(s[k]))) *
                       inv_h2[d];
}

// the rates r of the stepped node at a with state s, neighbours nb, their
// second differences d2, diagonals nd (dcode their readable bits) and the
// isotropic Laplacian's ni, at time t, for a pass advancing by dt
__device__ __forceinline__ void
node_rates_at(real_t *r, const real_t *s, const real_t *nb, const rate_t *d2,
              const real_t *nd, const real_t *ni, unsigned dcode,
              unsigned char code, const int *a, real_t t,
              real_t dt READ_PARAM_) {
  rate_t g[NDIM * NF], gn[2 * NDIM * NDIM * NF];
  const bool quiet = still(s, nb, nd, code);
#ifdef DIAGONALS
  const rate_t inv_h[] = INV_H;
#ifdef LINKS // a links body reads the slopes whatever the neighbours hold
  slopes(g, gn, nb, nd, code, dcode, inv_h);
#else
  if (!quiet)
    slopes(g, gn, nb, nd, code, dcode, inv_h);
#endif
#endif
  rates(r, s, nb, d2, code, t, dt, a, nd, dcode, g, gn, quiet, ni READ_ARG_);
}

// the state s of the stepped node idx and its rates r at time t for a pass
// advancing by dt, from src
__device__ __forceinline__ void
node_rates(real_t *s, real_t *r, const real_t *__restrict__ src,
           const unsigned char *__restrict__ links, int idx,
           unsigned char code, const int *a, const int *n, const int *st,
           real_t t, real_t dt READ_PARAM_) {
  real_t nb[2 * NDIM * NF];
  rate_t d2[NDIM * NF];
  load(s, src, idx);
  neighbours(nb, src, idx, code, a, n, st);
  second_differences(d2, s, nb);
#ifdef DIAGONALS
  real_t nd[2 * NDIM * (NDIM - 1) * NF];
  const unsigned dcode = diagonals(nd, s, src, links, idx, a, n, st);
  real_t ni[2 * NDIM * (NDIM - 1) * NF];
  iso_diagonals(ni, nb, nd, code, dcode);
  node_rates_at(r, s, nb, d2, nd, ni, dcode, code, a, t, dt READ_ARG_);
#else
  node_rates_at(r, s, nb, d2, nullptr, nullptr, 0, code, a, t, dt READ_ARG_);
#endif
}

// the TICK pass's first thread writes t + dt into the clock's other slot and
// resets the next step's bound, which no thread of the step reads
__device__ __forceinline__ void tick(real_t *clock, int parity, real_t t,
                                     real_t dt) {
#ifdef TICK
  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    clock[1 - parity] = t + dt;
#ifdef BOUND
    clock[5 - parity] = infinity();
#endif
  }
#endif
}

// ------------------------------------------------------------------------------------
extern "C" {
// dst = src + dt rates(src, t) for the fields of WRITES (advance), the others
// copied, at the stepped nodes, the other nodes left as they are; the clock
// holds t in slot `parity` (the step's parity); with READS, `reads` points to
// the other states the rates read at the node
__global__ void euler_kernel(const real_t *__restrict__ src,
                             real_t *__restrict__ dst,
                             const unsigned char *__restrict__ links,
                             real_t *__restrict__ clock, const int parity,
                             AXIS_ARGS READS_ARGS_) {
  const real_t t = clock[parity], dt = step_dt(clock, t, parity);
  tick(clock, parity, t, dt);
  STEPPED_NODE_OR_RETURN
  real_t s[NF], r[NF];
#ifdef READS
  real_t rd_[READS];
  gather(rd_, reads, idx);
#endif
  node_rates(s, r, src, links, idx, code, a, n, st, t, dt READ_ARG_);
  advance(s, r, dt);
  store(dst, idx, s);
}

#ifdef STAGES
// ------------------------------------------------------------------------------------
// dst = base + factor dt rates(src, t + offset dt) at the stepped nodes, a
// stage of a step from base; base is read at the node only, so dst may be base
__global__ void stage_kernel(const real_t *__restrict__ src, const real_t *base,
                             real_t *dst,
                             const unsigned char *__restrict__ links,
                             real_t *__restrict__ clock, const int parity,
                             const real_t offset, const real_t factor,
                             AXIS_ARGS) {
  const real_t t = clock[parity], dt = step_dt(clock, t, parity);
  tick(clock, parity, t, dt);
  STEPPED_NODE_OR_RETURN
  real_t s[NF], r[NF], b[NF];
  node_rates(s, r, src, links, idx, code, a, n, st, t + offset * dt,
             factor * dt);
#pragma unroll
  for (int k = 0; k < NF; k++) // a plain load: the stage may overwrite base
    b[k] = base[(size_t)idx * NF + k];
  advance(b, r, factor * dt);
  store(dst, idx, b);
}
#endif

#if NDIM == 2 && STEPS > 1
// ------------------------------------------------------------------------------------
// STEPS steps in one pass, a model without link fluxes: a block marches its
// rows along axis 0, one thread per node of a row and a halo of STEPS nodes at
// either end; step k of row w lands in slot w % 3 of level k, from the rows
// w - 1 .. w + 1 of level k - 1, so the halo shrinks by one node a step; every
// level takes the rates of node_rates_at, as single steps do
__global__ void march_kernel(const real_t *__restrict__ src,
                             real_t *__restrict__ dst,
                             const unsigned char *__restrict__ links,
                             real_t *__restrict__ clock, const int parity,
                             AXIS_ARGS) {
  extern __shared__ real_t ring[]; // levels 0 .. STEPS - 1, three rows each
  const int width = blockDim.x, i = threadIdx.x;
#ifndef BOX // the link codes of rows q - STEPS - 1 .. q, behind the levels
  unsigned char *codes =
      reinterpret_cast<unsigned char *>(ring + STEPS * 3 * width * NF);
#endif
  const int rows = (N0 + gridDim.y - 1) / gridDim.y;
  const int z0 = blockIdx.y * rows, z1 = min(z0 + rows, N0);
  const int col = int(blockIdx.x * (width - 2 * STEPS) + i) - STEPS;
  const int a1 = wrap(col, N1, P1);
#ifdef BOX // the column's ring flags and neighbour columns, per thread
  const bool c_in = in_ring(a1, N1, P1), c_lo = in_ring(a1 - 1, N1, P1),
             c_hi = in_ring(a1 + 1, N1, P1);
  const int jl = c_lo ? i - 1 : i, jh = c_hi ? i + 1 : i;
#endif
  // the steps the node lies inside the halo
  const int depth = min(STEPS, min(i, width - 1 - i));
  const bool on_grid = depth == STEPS && col < N1;
  auto get = [&](real_t *v, int level, int w, int j) {
    copy(v, ring + ((level * 3 + (w % 3 + 3) % 3) * width + j) * NF);
  };
  auto put = [&](int level, int w, const real_t *v) {
    copy(ring + ((level * 3 + (w % 3 + 3) % 3) * width + i) * NF, v);
  };
#ifndef BOX // the code of row w at thread j
  auto code_at = [&](int w, int j) -> unsigned char {
    return codes[(w % (STEPS + 2) + STEPS + 2) % (STEPS + 2) * width + j];
  };
#endif

  // the times of the levels, added one step at a time as single steps do
  const real_t dt = clock[2];
  real_t times[STEPS + 1];
  times[0] = clock[parity];
#pragma unroll
  for (int k = 1; k <= STEPS; k++)
    times[k] = times[k - 1] + dt;
#pragma unroll 1
  for (int q = z0 - STEPS; q < z1 + STEPS; q++) {
    real_t v[NF];
    load(v, src, wrap(q, N0, P0) * s0 + a1);
    put(0, q, v);
#ifndef BOX
    codes[(q % (STEPS + 2) + STEPS + 2) % (STEPS + 2) * width + i] =
        links[wrap(q, N0, P0) * s0 + a1];
#endif
    __syncthreads();
#pragma unroll
    for (int k = 1; k <= STEPS; k++) {
      const int w = q - k, a0 = wrap(w, N0, P0);
      const int a[] = {a0, a1};
#ifdef BOX // the row's ring flags, the same for the block
      const bool r_lo = in_ring(a0 - 1, N0, P0), r_hi = in_ring(a0 + 1, N0, P0);
      const unsigned char code =
          in_ring(a0, N0, P0) && c_in
              ? STEPPED | r_lo | r_hi << 1 | c_lo << 2 | c_hi << 3
              : 0;
      const int wl = r_lo ? w - 1 : w, wh = r_hi ? w + 1 : w;
      // the neighbours' rows and columns, the node's own across a closed link
      const int rw[] = {wl, wh, w, w}, cj[] = {i, i, jl, jh};
#else
      const unsigned char code = code_at(w, i);
      int rw[] = {w - 1, w + 1, w, w}, cj[] = {i, i, i - 1, i + 1};
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (!(code >> j & 1))
          rw[j] = w, cj[j] = i;
#endif
      if (k <= depth) {
        real_t s[NF];
        get(s, k - 1, w, i);
        if (code & STEPPED) {
          // the neighbours across the open links, the node itself across a
          // closed one, from the level below
          real_t nb[4 * NF], r[NF];
          rate_t d2[2 * NF];
#pragma unroll
          for (int j = 0; j < 4; j++)
            get(nb + j * NF, k - 1, rw[j], cj[j]);
          second_differences(d2, s, nb);
#ifdef DIAGONALS
          real_t nd[4 * NF], ni[4 * NF];
          unsigned dcode = 0;
#pragma unroll
          for (int q2 = 0; q2 < 4; q2++) {
            const int w2 = w + (q2 >> 1 ? 1 : -1), j2 = (q2 & 1 ? 1 : -1);
#ifdef BOX
            const bool readable =
                (q2 >> 1 ? r_hi : r_lo) && (q2 & 1 ? c_hi : c_lo);
#else
            const bool readable = code_at(w2, i + j2) & (STEPPED | HELD);
#endif
            dcode |= unsigned(readable) << q2;
            get(nd + q2 * NF, k - 1, readable ? w2 : w, readable ? i + j2 : i);
            // isolap's diagonal: along axis 0, then 1, staying put where closed
#ifdef BOX
            get(ni + q2 * NF, k - 1, rw[q2 >> 1], cj[2 + (q2 & 1)]);
#else
            const bool row = code >> (q2 >> 1) & 1;
            get(ni + q2 * NF, k - 1, row ? w2 : w,
                (row ? readable : code >> (2 + (q2 & 1)) & 1) ? i + j2 : i);
#endif
          }
          node_rates_at(r, s, nb, d2, nd, ni, dcode, code, a, times[k - 1],
                        dt);
#else
          node_rates_at(r, s, nb, d2, nullptr, nullptr, 0, code, a,
                        times[k - 1], dt);
#endif
          advance(s, r, dt);
        }
        if (k < STEPS)
          put(k, w, s);
        else if (on_grid && w >= z0 && w < z1 && code & STEPPED)
          store(dst, w * s0 + a1, s); // a stored row lies on the grid
      }
      __syncthreads();
    }
  }
  // after the rows: before them, the branch made the row counter per thread
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
    clock[1 - parity] = times[STEPS];
}
#endif

#ifdef BOUND
// ------------------------------------------------------------------------------------
// clock[4 + parity] = min(clock[4 + parity], the least bound of the links with
// a stepped end); one atomic a warp
__global__ void bound_kernel(const real_t *__restrict__ src,
                             const unsigned char *__restrict__ links,
                             real_t *__restrict__ clock, const int parity,
                             AXIS_ARGS) {
  rate_t least = infinity();
  [&] {
    STEPPED_NODE_OR_RETURN
    owned_links(src, links, idx, code, a, n, st,
                [&](const real_t *lo, const real_t *hi, int d,
                    const rate_t *glo, const rate_t *ghi, int) {
                  least = fmin(least, link_bound(lo, hi, d, glo, ghi));
                });
  }();
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    least = fmin(least, __shfl_xor_sync(0xffffffff, least, o));
  const int lane =
      ((threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x) %
      32;
  const real_t bound = least > 0 ? real_t(least) : real_t(0); // -0 and NaN: 0
  if (lane == 0)
#ifdef USE_FLOAT
    atomicMin(reinterpret_cast<int *>(clock + 4 + parity),
              __float_as_int(bound));
#else
    atomicMin(reinterpret_cast<unsigned long long *>(clock + 4 + parity),
              static_cast<unsigned long long>(__double_as_longlong(bound)));
#endif
}
#endif

#ifdef FLUXES
// ------------------------------------------------------------------------------------
// out[(d * size + low) * NF + k] = the flux of component k over the link from
// node low up along d, for the links with a stepped end
__global__ void fluxes_kernel(const real_t *__restrict__ src,
                              const unsigned char *__restrict__ links,
                              real_t *__restrict__ out, const int size,
                              AXIS_ARGS) {
  STEPPED_NODE_OR_RETURN
  owned_links(src, links, idx, code, a, n, st,
              [&](const real_t *lo, const real_t *hi, int d, const rate_t *glo,
                  const rate_t *ghi, int low) {
                rate_t F[NF] = {};
                link_flux(F, lo, hi, d, glo, ghi);
#pragma unroll
                for (int k = 0; k < NF; k++)
                  out[((size_t)d * size + low) * NF + k] = F[k];
              });
}
#endif
}
