// Compile-time configuration (set via -D flags from multigrid.py):
//   LABELS: a byte per voxel, the label of its coefficient
//   MATERIALS: with LABELS, the number of materials (`material_of`)
//   HELMHOLTZ: the voxel mass and the transfers of complex planes
//   ROBIN: the Robin term in the product to level 1 and its restrictions
//   MASS: the voxel mass term in the product to level 1 (mass_of)
//   PERIODIC: bit d for an axis d whose nodes wrap around, stencil levels only
// Prepended by multigrid.py (KEC and KECD declared, written by its Kernels):
//   KEC (__constant__), the voxel stiffness for runtime indices; with MATERIALS
//   that of every material in turn
//   MEC with HELMHOLTZ or MASS, the voxel mass of one field
//   KECD with PML, the voxel stiffness per axis d of a scalar field

// -------------------------------- fine rows for setup
// rows of the fine level for the box weights, without constrained couplings
struct FineRows {
  Lattice L;
  const coeff_t *coeff;
  const u8 *free;
  float c[NCORNER]; // the voxels around the node of prepare, 0 outside
#ifdef MATERIALS
  int k[NCORNER]; // their materials
#endif
  __device__ __forceinline__ unsigned bits(const int *g) const {
    return free[L.index(g)];
  }
  __device__ __forceinline__ void prepare(const int *g) {
    corner_coefficients(L, g, coeff, c);
#ifdef MATERIALS
    corner_materials(L, g, coeff, k);
#endif
  }
  // the diagonal entries (f, f) of block(g, o) only, g as in prepare
  __device__ __forceinline__ void diag(const int *g, const int *o,
                                       float *dg) const {
#pragma unroll
    for (int f = 0; f < NF; f++)
      dg[f] = 0.f;
    int h[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      h[d] = g[d] + o[d];
    if (!L.inside(h))
      return;
#pragma unroll
    for (int a = 0; a < NCORNER; a++) {
      bool shared = true;
      int b = 0;
#pragma unroll
      for (int d = 0; d < NDIM; d++) {
        const int l = cbit(a, d) + o[d];
        shared = shared && (l == 0 || l == 1);
        b = 2 * b + l;
      }
      if (!shared)
        continue;
#ifdef MATERIALS
      const int m = k[a] * NEDOF * NEDOF; // the material's KEC
#else
      const int m = 0;
#endif
#pragma unroll
      for (int f = 0; f < NF; f++)
        dg[f] += c[a] * KEC[m + (NF * a + f) * NEDOF + NF * b + f];
    }
    const unsigned fg = bits(g), fh = bits(h);
#pragma unroll
    for (int f = 0; f < NF; f++)
      if (!((fg >> f) & 1u) || !((fh >> f) & 1u))
        dg[f] = 0.f;
  }
};

// ------------------------------- stencil rows for setup
struct StencilRows {
  Lattice L;
  const float *S;
  const u8 *free;
  __device__ __forceinline__ unsigned bits(const int *g) const {
    return free[L.index(g)];
  }
  __device__ __forceinline__ void prepare(const int *) {}
  // the diagonal entries (f, f) of the block of g and g + o
  __device__ __forceinline__ void diag(const int *g, const int *o,
                                       float *dg) const {
    int h[NDIM], j = 0;
    for (int d = 0; d < NDIM; d++) {
      h[d] = g[d] + o[d];
      j = 3 * j + o[d] + 1;
    }
    for (int f = 0; f < NF; f++)
      dg[f] = 0.f;
    if (!L.inside(h))
      return;
    // a backward block is the transpose of its neighbour's forward one
    const long k = (j >= CENTER ? j - CENTER : CENTER - j) * NBLOCK;
    const long n = j >= CENTER ? L.index(g) : L.index(h);
    const unsigned fg = bits(g), fh = bits(h);
    for (int f = 0; f < NF; f++)
      if (((fg >> f) & 1u) && ((fh >> f) & 1u))
        dg[f] = S[grouped(k + f * NF + f, n)];
  }
};

// ---------------------------------- transfer helpers
// box weights: 8 bits k for k / 128 - 0.5 in 3D, fp16 in 2D (CT)
#if NDIM == 3
typedef u8 weight_t;
typedef float galerkin_t; // stencil Galerkin products, double in 2D (CT)
#else
typedef __half weight_t;
typedef double galerkin_t;
#endif

// fp16 0x58kk is 128 + k / 8
__device__ __forceinline__ float wdec(const u8 k) {
  const __half h = __ushort_as_half((unsigned short)(0x5800 | k));
  return fmaf(__half2float(h), 0.0625f, -8.5f);
}
__device__ __forceinline__ float wdec(const __half w) {
  return __half2float(w);
}

__device__ __forceinline__ u8 wenc(const float w, const u8 *) {
  return (u8)fminf(fmaxf(rintf(128.f * w) + 64.f, 0.f), 255.f);
}
__device__ __forceinline__ __half wenc(const float w, const __half *) {
  return __float2half(w);
}

__host__ __device__ constexpr int popcount(const int t) {
  int p = 0;
  for (int d = 0; d < NDIM; d++)
    p += (t >> d) & 1;
  return p;
}

__host__ __device__ constexpr int woff(const int t) {
  int o = 0;
  for (int s = 1; s < t; s++)
    o += NF << popcount(s);
  return o;
}

// type t and parent index q of fine node g for G; false if G is no parent
__device__ __forceinline__ bool parent_slot(const int *g, const int *G, int &t,
                                            int &q) {
  t = 0;
  q = 0;
  int b = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int h = g[d] >> 1;
    if (g[d] & 1) {
      const int s = G[d] - h;
      if (s < 0 || s > 1)
        return false;
      q |= s << b++;
      t |= 1 << d;
    } else if (G[d] != h)
      return false;
  }
  return true;
}

// coarse node of parent q of fine node g with type t
__device__ __forceinline__ void parent(const int *g, const int t, const int q,
                                       int *G) {
  int b = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    G[d] = g[d] >> 1;
    if ((t >> d) & 1)
      G[d] += (q >> b++) & 1;
  }
}

// weights of fine node g towards coarse node G, per component
__device__ __forceinline__ void weights(const weight_t *W, const Lattice &C,
                                        const Lattice &F, const u8 *free,
                                        const int *g, const int *G, float *w) {
  int t, q;
  if (!parent_slot(g, G, t, q)) {
#pragma unroll
    for (int f = 0; f < NF; f++)
      w[f] = 0.f;
    return;
  }
  if (t == 0) {
    const unsigned fr = free[F.index(g)];
#pragma unroll
    for (int f = 0; f < NF; f++)
      w[f] = (float)((fr >> f) & 1u);
    return;
  }
  int h[NDIM];
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    h[d] = g[d] >> 1;
  const long cell = C.index(h), o = woff(t) + NF * q;
#pragma unroll
  for (int f = 0; f < NF; f++)
    w[f] = wdec(W[(o + f) * C.N + cell]);
}

#ifdef ROBIN
// s = the row sums of P^T diag(r) P at coarse node N, per component
__device__ __forceinline__ void robin_rows(const float *r, const u8 *free,
                                           const weight_t *W, const Lattice &F,
                                           const Lattice &C, const long N,
                                           float (&s)[NF]) {
  int G[NDIM];
  C.coords(N, G);
#pragma unroll
  for (int f = 0; f < NF; f++)
    s[f] = 0.f;
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int g[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      g[d] = 2 * G[d] + offset(j, d);
    if (!F.inside(g))
      continue;
    float w[NF];
    weights(W, C, F, free, g, G, w);
    const long n = F.index(g);
#pragma unroll
    for (int f = 0; f < NF; f++)
      s[f] += w[f] * r[f * F.N + n];
  }
}
#endif

// box weights of the fine nodes of type T in cell G, after fewer odd axes
template <int T, class Rows>
__device__ __forceinline__ void box_node(const Rows &all, const Lattice &C,
                                         weight_t *W, const int *G,
                                         const float wmax) {
  int g[NDIM];
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    g[d] = 2 * G[d] + ((T >> d) & 1);
  const Lattice &F = all.L;
  const long cell = C.index(G);
  constexpr long base = woff(T);
  constexpr int np = 1 << popcount(T);
  if (!F.inside(g)) { // beyond an even fine lattice: zero, so every entry is set
#pragma unroll
    for (int e = 0; e < NF * np; e++)
      W[(base + e) * C.N + cell] = wenc(0.f, W);
    return;
  }
  Rows rows = all;
  rows.prepare(g);
  const unsigned fr = rows.bits(g);
  float Sc[NF][NSTENCIL] = {}, dg[NF], dmax = 0.f;
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int o[NDIM], jc = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      o[d] = offset(j, d);
      jc = 3 * jc + ((T >> d) & 1 ? o[d] : 0) + 1;
    }
    rows.diag(g, o, dg);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      Sc[f][jc] += dg[f];
      if (j == CENTER)
        dmax = fmaxf(dmax, dg[f]);
    }
  }
  float rhs[NF][np] = {};
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int o[NDIM], m[NDIM], tm = T, up = 0, b = 0;
    bool moves = false, along = true;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      o[d] = offset(j, d);
      m[d] = g[d] + o[d];
      along = along && (o[d] == 0 || ((T >> d) & 1));
      if (o[d] != 0) {
        moves = true;
        tm &= ~(1 << d);
      }
      if ((T >> d) & 1)
        up |= (o[d] > 0 ? 1 : 0) << b++;
    }
    if (!moves || !along || !F.inside(m))
      continue;
    if (tm == 0) { // m is the coarse node of parent up
#pragma unroll
      for (int f = 0; f < NF; f++)
        rhs[f][up] -= Sc[f][j];
      continue;
    }
#pragma unroll
    for (int qm = 0; qm < NCORNER; qm++) {
      if (qm >= (1 << popcount(tm)))
        break;
      int P[NDIM], tt, q;
      parent(m, tm, qm, P);
      parent_slot(g, P, tt, q);
      float w[NF];
      weights(W, C, F, rows.free, m, P, w);
#pragma unroll
      for (int f = 0; f < NF; f++)
        rhs[f][q] -= Sc[f][j] * w[f];
    }
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const float c = Sc[f][CENTER];
    bool ok = wmax > 0.f && dmax > 0.f && c > 1e-6f * dmax; // wmax <= 0: mean
#pragma unroll
    for (int q = 0; q < np; q++)
      ok = ok && fabsf(__fdiv_rn(rhs[f][q], c)) <= wmax;
#pragma unroll
    for (int q = 0; q < np; q++) {
      const float w = ok ? __fdiv_rn(rhs[f][q], c) : 1.f / np;
      W[(base + NF * q + f) * C.N + cell] = wenc((fr >> f) & 1u ? w : 0.f, W);
    }
  }
}

// the types T, T + 1, ... with ODD odd axes
template <int T, int ODD, class Rows> struct BoxLoop {
  static __device__ __forceinline__ void run(const Rows &rows, const Lattice &C,
                                             weight_t *W, const int *G,
                                             const float wmax) {
    if constexpr (popcount(T) == ODD)
      box_node<T>(rows, C, W, G, wmax);
    BoxLoop<T + 1, ODD, Rows>::run(rows, C, W, G, wmax);
  }
};
template <int ODD, class Rows> struct BoxLoop<NCORNER, ODD, Rows> {
  static __device__ __forceinline__ void
  run(const Rows &, const Lattice &, weight_t *, const int *, const float) {}
};

// one thread per coarse cell, the types with ODD odd axes
template <int ODD, class Rows>
__device__ void box_weights(const Rows &rows, const Lattice &C, weight_t *W,
                            const float wmax) {
  const long cell = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= C.N)
    return;
  int G[NDIM];
  C.coords(cell, G);
  BoxLoop<1, ODD, Rows>::run(rows, C, W, G, wmax);
}

// fine node l of a cell, 2 C + l: corner a of element delta
__host__ __device__ constexpr int cell_node(const int delta, const int a) {
  int l = 0;
  for (int d = 0; d < NDIM; d++)
    l = 3 * l + cbit(delta, d) + cbit(a, d);
  return l;
}

// is corner c of a coarse cell a parent of its fine node l
__host__ __device__ constexpr bool cell_parent(const int l, const int c) {
  bool valid = true;
  for (int d = 0; d < NDIM; d++) {
    const int ld = offset(l, d) + 1;
    valid = valid && (ld == 1 || cbit(c, d) == ld / 2);
  }
  return valid;
}

// the weight of fine node l of a cell to its parent corner c, component f
__device__ __forceinline__ float cell_weight(const weight_t *W, const u8 *free,
                                             const Lattice &F, const Lattice &C,
                                             const int *cell, const int l,
                                             const int c, const int f) {
  int t = 0, q = 0, b = 0, g[NDIM], h[NDIM];
  bool in = true; // past the last fine node of an odd voxel count: no voxel
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    g[d] = 2 * cell[d] + offset(l, d) + 1;
    h[d] = g[d] >> 1;
    in = in && g[d] < F.n[d];
    if (offset(l, d) == 0) {
      t |= 1 << d;
      q |= cbit(c, d) << b++;
    }
  }
  if (t == 0)
    return in ? (float)((free[F.index(g)] >> f) & 1u) : 0.f;
  return wdec(W[(woff(t) + NF * q + f) * C.N + C.index(h)]);
}

// the voxels of a Galerkin product: voxel e adds value(e) times entry(i)
// (material(e): the matrix of voxel e, entry(i, m) of matrix m)
struct StiffnessVoxels {
  const coeff_t *coeff;
  __device__ __forceinline__ float value(const long e) const {
    return voxel_coefficient(coeff, e);
  }
  __device__ __forceinline__ int material(const long e) const {
    return voxel_material(coeff, e);
  }
  __device__ __forceinline__ float entry(const int i, const int m) const {
    return KEC[m * NEDOF * NEDOF + i];
  }
};
#if defined(HELMHOLTZ) || defined(MASS)
struct MassVoxels {
  const float *m;
  __device__ __forceinline__ float value(const long e) const { return m[e]; }
  __device__ __forceinline__ int material(const long) const { return 0; }
  __device__ __forceinline__ float entry(const int i, const int) const {
    return MEC[i];
  }
};
#endif
#ifdef PML
struct AxisVoxels { // the term m_e K_d of a stretched stiffness
  const float *m;
  int d;
  __device__ __forceinline__ float value(const long e) const { return m[e]; }
  __device__ __forceinline__ int material(const long) const { return 0; }
  __device__ __forceinline__ float entry(const int i, const int) const {
    return KECD[d * NEDOF * NEDOF + i];
  }
};
#endif

// the part of Galerkin row (I, f) from the cell whose corner CI is I
template <int CI, typename V>
__device__ __forceinline__ void
cell_rows(const V &vox, const u8 *free, const weight_t *W, const Lattice &F,
          const Lattice &C, const int *I, const int f,
          float (&acc)[NFORWARD][NF]) {
  int cell[NDIM];
  bool in = true;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    cell[d] = I[d] - cbit(CI, d);
    in = in && cell[d] >= 0 && cell[d] < C.n[d] - 1;
  }
  if (!in)
    return;
  float ce[NCORNER];
  int me[NCORNER]; // their matrices
  bool solid = false;
#pragma unroll
  for (int delta = 0; delta < NCORNER; delta++) {
    bool ein = true;
    long e = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      const int E = 2 * cell[d] + cbit(delta, d);
      ein = ein && E < F.n[d] - 1;
      e = e * (F.n[d] - 1) + E;
    }
    ce[delta] = ein ? vox.value(e) : 0.f;
    me[delta] = ein ? vox.material(e) : 0;
    solid = solid || ce[delta] != 0.f;
  }
  if (!solid)
    return;
  float wI[NSTENCIL]; // the weights towards I
#pragma unroll
  for (int l = 0; l < NSTENCIL; l++)
    wI[l] =
        cell_parent(l, CI) ? cell_weight(W, free, F, C, cell, l, CI, f) : 0.f;
#pragma unroll
  for (int q = 0; q < NF; q++) {
    float force[NSTENCIL] = {};
#pragma unroll
    for (int delta = 0; delta < NCORNER; delta++) {
      if (ce[delta] == 0.f)
        continue;
#pragma unroll
      for (int a = 0; a < NCORNER; a++)
        if (cell_parent(cell_node(delta, a), CI)) {
          const float w = ce[delta] * wI[cell_node(delta, a)];
#pragma unroll
          for (int b = 0; b < NCORNER; b++)
            force[cell_node(delta, b)] +=
                w * vox.entry((NF * a + f) * NEDOF + NF * b + q, me[delta]);
        }
    }
#pragma unroll
    for (int cJ = 0; cJ < NCORNER; cJ++) {
      int j = 0;
#pragma unroll
      for (int d = 0; d < NDIM; d++)
        j = 3 * j + cbit(cJ, d) - cbit(CI, d) + 1;
      if (j < CENTER)
        continue;
      float s = 0.f;
#pragma unroll
      for (int l = 0; l < NSTENCIL; l++)
        if (cell_parent(l, cJ))
          s += force[l] * cell_weight(W, free, F, C, cell, l, cJ, q);
      acc[j - CENTER][q] += s;
    }
  }
}

// the cells around I, unrolled by template recursion
template <int CI, typename V> struct CellLoop {
  static __device__ __forceinline__ void
  run(const V &vox, const u8 *free, const weight_t *W, const Lattice &F,
      const Lattice &C, const int *I, const int f, float (&acc)[NFORWARD][NF]) {
    cell_rows<CI>(vox, free, W, F, C, I, f, acc);
    CellLoop<CI + 1, V>::run(vox, free, W, F, C, I, f, acc);
  }
};
template <typename V> struct CellLoop<NCORNER, V> {
  static __device__ __forceinline__ void
  run(const V &, const u8 *, const weight_t *, const Lattice &, const Lattice &,
      const int *, const int, float (&)[NFORWARD][NF]) {}
};

// Galerkin row (I, f = blockIdx.y) of the voxel level, cell by cell; ADD: S +=
template <typename V, bool ADD = false>
__device__ void galerkin_cells(const V &vox, const u8 *free, const weight_t *W,
                               float *S, const Lattice &F, const Lattice &C) {
  const long nI = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (nI >= C.N)
    return;
  const int f = blockIdx.y;
  int I[NDIM];
  C.coords(nI, I);
  float acc[NFORWARD][NF] = {};
  CellLoop<0, V>::run(vox, free, W, F, C, I, f, acc);
#pragma unroll
  for (int k = 0; k < NFORWARD; k++)
#pragma unroll
    for (int q = 0; q < NF; q++)
      if (ADD)
        S[grouped(k * NBLOCK + f * NF + q, nI)] += acc[k][q];
      else
        S[grouped(k * NBLOCK + f * NF + q, nI)] = acc[k][q];
}

// floor(d / 2)
__host__ __device__ constexpr int half_floor(const int d) {
  return d >= 0 ? d / 2 : -((1 - d) / 2);
}
// is coarse node I + D a parent of fine node 2 I + d
__host__ __device__ constexpr bool box_parent(const int *d, const int *D) {
  bool ok = true;
  for (int a = 0; a < NDIM; a++)
    ok = ok && (d[a] & 1 ? D[a] - half_floor(d[a]) == 0 ||
                               D[a] - half_floor(d[a]) == 1
                         : D[a] == d[a] / 2);
  return ok;
}
// the weight of fine node 2 I + d towards its parent I + D (nI, n2: I, 2 I)
__device__ __forceinline__ float pair_weight(const weight_t *W, const u8 *free,
                                             const Lattice &F, const Lattice &C,
                                             const long nI, const long n2,
                                             const int *d, const int *D,
                                             const int f) {
  int t = 0, q = 0, b = 0;
#ifdef PERIODIC
  int I[NDIM], h[NDIM], v[NDIM];
  C.coords(nI, I);
#pragma unroll
  for (int a = 0; a < NDIM; a++) {
    h[a] = I[a] + half_floor(d[a]);
    v[a] = 2 * I[a] + d[a];
    if (d[a] & 1) {
      t |= 1 << a;
      q |= (D[a] - half_floor(d[a])) << b++;
    }
  }
  const long cell = C.index(h), fine = F.index(v);
#else
  long cell = nI, fine = n2;
#pragma unroll
  for (int a = 0; a < NDIM; a++) {
    cell += half_floor(d[a]) * C.stride(a);
    fine += d[a] * F.stride(a);
    if (d[a] & 1) {
      t |= 1 << a;
      q |= (D[a] - half_floor(d[a])) << b++;
    }
  }
#endif
  if (t == 0)
    return (float)((free[fine] >> f) & 1u);
  return wdec(W[(woff(t) + NF * q + f) * C.N + cell]);
}

// y = the sum of wu A(u, v) over the fine nodes u = 2 I + o, v = 2 I + d at nv
template <typename Acc>
__device__ __forceinline__ void
gather(const float *S, const Lattice &F, const float (&wu)[NSTENCIL],
       const int *d, const long n2, const long nv, const int f, Acc (&y)[NF]) {
#ifdef PERIODIC
  int g[NDIM]; // 2 I
  F.coords(n2, g);
#endif
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int k = 0;
    bool near = true;
#pragma unroll
    for (int a = 0; a < NDIM; a++) {
      const int ov = d[a] - offset(j, a);
      near = near && ov >= -1 && ov <= 1;
      k = 3 * k + ov + 1;
    }
    if (!near || wu[j] == 0.f)
      continue;
#ifdef PERIODIC
    int u[NDIM];
#pragma unroll
    for (int a = 0; a < NDIM; a++)
      u[a] = g[a] + offset(j, a);
    const long nu = F.index(u);
#else
    long nu = n2;
#pragma unroll
    for (int a = 0; a < NDIM; a++)
      nu += offset(j, a) * F.stride(a);
#endif
#pragma unroll
    for (int q = 0; q < NF; q++)
      y[q] +=
          (Acc)wu[j] *
          (k >= CENTER ? S[grouped((k - CENTER) * NBLOCK + f * NF + q, nu)]
                       : S[grouped((CENTER - k) * NBLOCK + q * NF + f, nv)]);
  }
}

// Galerkin row (I, f = blockIdx.y) of a stencil level, a thread each
template <typename Acc>
__device__ void galerkin_rows(const float *S, const u8 *free, const weight_t *W,
                              float *Sc, const Lattice &F, const Lattice &C) {
  const long nI = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (nI >= C.N)
    return;
  const int f = blockIdx.y;
  int I[NDIM];
  C.coords(nI, I);
  long n2 = 0;
#pragma unroll
  for (int a = 0; a < NDIM; a++)
    n2 = n2 * F.n[a] + 2 * I[a];
  constexpr int zero[NDIM] = {};
  float wu[NSTENCIL];
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int o[NDIM];
    bool in = true;
#pragma unroll
    for (int a = 0; a < NDIM; a++) {
      o[a] = offset(j, a);
#ifdef PERIODIC
      in = in && (periodic(a) ||
                  (2 * I[a] + o[a] >= 0 && 2 * I[a] + o[a] < F.n[a]));
#else
      in = in && 2 * I[a] + o[a] >= 0 && 2 * I[a] + o[a] < F.n[a];
#endif
    }
    wu[j] = in ? pair_weight(W, free, F, C, nI, n2, o, zero, f) : 0.f;
  }
  Acc acc[NFORWARD][NF] = {};
  constexpr int NV = NDIM == 3 ? 125 : 25;
#pragma unroll
  for (int jv = 0; jv < NV; jv++) {
    int d[NDIM];
#ifdef PERIODIC
    int v[NDIM];
#pragma unroll
    for (int a = 0, r = jv; a < NDIM; a++) {
      int p = 1;
      for (int e = a + 1; e < NDIM; e++)
        p *= 5;
      d[a] = r / p - 2;
      r %= p;
      v[a] = 2 * I[a] + d[a];
    }
    const bool vin = F.inside(v);
    const long nv = F.index(v);
#else
    bool vin = true;
    long nv = n2;
#pragma unroll
    for (int a = 0, r = jv; a < NDIM; a++) {
      int p = 1;
      for (int e = a + 1; e < NDIM; e++)
        p *= 5;
      d[a] = r / p - 2;
      r %= p;
      vin = vin && 2 * I[a] + d[a] >= 0 && 2 * I[a] + d[a] < F.n[a];
      nv += d[a] * F.stride(a);
    }
#endif
    if (!vin)
      continue;
    Acc y[NF] = {};
    gather(S, F, wu, d, n2, nv, f, y);
#pragma unroll
    for (int jD = CENTER; jD < NSTENCIL; jD++) {
      int D[NDIM];
      bool in = true;
#pragma unroll
      for (int a = 0; a < NDIM; a++) {
        D[a] = offset(jD, a);
#ifdef PERIODIC
        in = in && (periodic(a) || (I[a] + D[a] >= 0 && I[a] + D[a] < C.n[a]));
#else
        in = in && I[a] + D[a] >= 0 && I[a] + D[a] < C.n[a];
#endif
      }
      if (!box_parent(d, D) || !in)
        continue;
#pragma unroll
      for (int q = 0; q < NF; q++)
        acc[jD - CENTER][q] +=
            y[q] * pair_weight(W, free, F, C, nI, n2, d, D, q);
    }
  }
#pragma unroll
  for (int k = 0; k < NFORWARD; k++)
#pragma unroll
    for (int q = 0; q < NF; q++)
      Sc[grouped(k * NBLOCK + f * NF + q, nI)] = (float)acc[k][q];
}

// Galerkin entry (I, f; J = I + D) of a stencil level, a thread each
template <typename Acc>
__device__ void galerkin_entries(const float *S, const u8 *free,
                                 const weight_t *W, float *Sc, const Lattice &F,
                                 const Lattice &C) {
  const long nI = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (nI >= C.N)
    return;
  const int f = blockIdx.y, jD = CENTER + blockIdx.z;
  int I[NDIM], D[NDIM];
  C.coords(nI, I);
  bool in = true;
  long n2 = 0;
#pragma unroll
  for (int a = 0; a < NDIM; a++) {
    D[a] = offset(jD, a);
#ifdef PERIODIC
    in = in && (periodic(a) || (I[a] + D[a] >= 0 && I[a] + D[a] < C.n[a]));
#else
    in = in && I[a] + D[a] >= 0 && I[a] + D[a] < C.n[a];
#endif
    n2 = n2 * F.n[a] + 2 * I[a];
  }
  Acc acc[NF] = {};
  if (in) {
    constexpr int zero[NDIM] = {};
    float wu[NSTENCIL];
#pragma unroll
    for (int j = 0; j < NSTENCIL; j++) {
      int o[NDIM];
      bool uin = true;
#pragma unroll
      for (int a = 0; a < NDIM; a++) {
        o[a] = offset(j, a);
#ifdef PERIODIC
        uin = uin && (periodic(a) ||
                      (2 * I[a] + o[a] >= 0 && 2 * I[a] + o[a] < F.n[a]));
#else
        uin = uin && 2 * I[a] + o[a] >= 0 && 2 * I[a] + o[a] < F.n[a];
#endif
      }
      wu[j] = uin ? pair_weight(W, free, F, C, nI, n2, o, zero, f) : 0.f;
    }
#pragma unroll
    for (int je = 0; je < NSTENCIL; je++) { // v = 2 J + e
      int d[NDIM];
#ifdef PERIODIC
      int v[NDIM];
      bool near = true;
#pragma unroll
      for (int a = 0; a < NDIM; a++) {
        d[a] = 2 * D[a] + offset(je, a);
        near = near && d[a] >= -2 && d[a] <= 2;
        v[a] = 2 * I[a] + d[a];
      }
      const bool vin = near && F.inside(v);
      const long nv = F.index(v);
#else
      bool vin = true;
      long nv = n2;
#pragma unroll
      for (int a = 0; a < NDIM; a++) {
        d[a] = 2 * D[a] + offset(je, a);
        vin = vin && d[a] >= -2 && d[a] <= 2 && 2 * I[a] + d[a] >= 0 &&
              2 * I[a] + d[a] < F.n[a];
        nv += d[a] * F.stride(a);
      }
#endif
      if (!vin || !box_parent(d, D))
        continue;
      Acc y[NF] = {};
      gather(S, F, wu, d, n2, nv, f, y);
#pragma unroll
      for (int q = 0; q < NF; q++)
        acc[q] += y[q] * pair_weight(W, free, F, C, nI, n2, d, D, q);
    }
  }
#pragma unroll
  for (int q = 0; q < NF; q++)
    Sc[grouped((jD - CENTER) * NBLOCK + f * NF + q, nI)] = (float)acc[q];
}

// Bc = P^T R on the free coarse dofs, a coarse node per thread (fscale: null)
template <typename T>
__device__ __forceinline__ void
restrict_rows(const T *R, float *Bc, const weight_t *W, const u8 *free,
              const float *fscale, const float *cscale, const Lattice &F,
              const Lattice &C) {
  const long N = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (N >= C.N)
    return;
  int G[NDIM];
  C.coords(N, G);
  float s[NF] = {};
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int g[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      g[d] = 2 * G[d] + offset(j, d);
    if (!F.inside(g))
      continue;
    float w[NF];
    weights(W, C, F, free, g, G, w);
    const long n = F.index(g);
#pragma unroll
    for (int f = 0; f < NF; f++)
      s[f] +=
          w[f] * load(R + f * F.N + n) * (fscale ? fscale[f * F.N + n] : 1.f);
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const float c = cscale[f * C.N + N];
    Bc[f * C.N + N] = c != 0.f ? s[f] / c : 0.f;
  }
}

// X += P Xc, a coarse cell per thread, X read as Xin (fp16: another scale)
template <typename T>
__device__ __forceinline__ void
prolong_cells(const float *Xc, const Vec<T> Xin, const Vec<T> X,
              const weight_t *W, const u8 *free, const float *fscale,
              const float *cscale, const Lattice &F, const Lattice &C) {
  const long h = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= C.N)
    return;
  int H[NDIM];
  C.coords(h, H);
  float xc[NCORNER][NF]; // unscaled values at the corners of the cell
#pragma unroll
  for (int c = 0; c < NCORNER; c++) {
#ifdef PERIODIC
    int K[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      K[d] = H[d] + ((c >> d) & 1);
    const bool in = C.inside(K);
    const long m = C.index(K);
#else
    bool in = true;
    long m = h;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      in = in && H[d] + ((c >> d) & 1) < C.n[d];
      m += ((c >> d) & 1) * C.stride(d);
    }
#endif
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const float s = in ? cscale[f * C.N + m] : 0.f;
      xc[c][f] = s != 0.f ? Xc[f * C.N + m] / s : 0.f;
    }
  }
#pragma unroll
  for (int t = 0; t < NCORNER;
       t++) { // fine node 2 h + t, bit d of t along axis d
    bool in = true;
    long n = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      const int g = 2 * H[d] + ((t >> d) & 1);
      in = in && g < F.n[d];
      n = n * F.n[d] + g;
    }
    if (!in)
      continue;
    float s[NF];
    if (t == 0) {
      const unsigned fr = free[n];
#pragma unroll
      for (int f = 0; f < NF; f++)
        s[f] = (fr >> f) & 1u ? xc[0][f] : 0.f;
    } else {
#pragma unroll
      for (int f = 0; f < NF; f++)
        s[f] = 0.f;
#pragma unroll
      for (int q = 0; q < (1 << popcount(t)); q++) {
        int c = 0, b = 0; // the corner of parent q
#pragma unroll
        for (int d = 0; d < NDIM; d++)
          if ((t >> d) & 1)
            c |= ((q >> b++) & 1) << d;
#pragma unroll
        for (int f = 0; f < NF; f++)
          s[f] += wdec(W[(woff(t) + NF * q + f) * C.N + h]) * xc[c][f];
      }
    }
#pragma unroll
    for (int f = 0; f < NF; f++)
      X.put(f * F.N + n,
            Xin[f * F.N + n] + (fscale ? fscale[f * F.N + n] * s[f] : s[f]));
  }
}

extern "C" {
// ------------------------------------------------------------------------------------
// box weights of the fine nodes with 1, 2 and 3 odd axes, a kernel each
__global__ void box_weights_fine1_kernel(const coeff_t *coeff, const u8 *free,
                                         weight_t *W, const float wmax,
                                         LATTICE_ARGS, const int c0,
                                         const int c1, const int c2) {
  box_weights<1>(FineRows{lattice(n0, n1, n2), coeff, free},
                 lattice(c0, c1, c2), W, wmax);
}
// ------------------------------------------------------------------------------------
__global__ void box_weights_fine2_kernel(const coeff_t *coeff, const u8 *free,
                                         weight_t *W, const float wmax,
                                         LATTICE_ARGS, const int c0,
                                         const int c1, const int c2) {
  box_weights<2>(FineRows{lattice(n0, n1, n2), coeff, free},
                 lattice(c0, c1, c2), W, wmax);
}
// ------------------------------------------------------------------------------------
#if NDIM == 3
__global__ void box_weights_fine3_kernel(const coeff_t *coeff, const u8 *free,
                                         weight_t *W, const float wmax,
                                         LATTICE_ARGS, const int c0,
                                         const int c1, const int c2) {
  box_weights<3>(FineRows{lattice(n0, n1, n2), coeff, free},
                 lattice(c0, c1, c2), W, wmax);
}
#endif
// ------------------------------------------------------------------------------------
__global__ void box_weights_stencil1_kernel(const float *S, const u8 *free,
                                            weight_t *W, const float wmax,
                                            LATTICE_ARGS, const int c0,
                                            const int c1, const int c2) {
  box_weights<1>(StencilRows{lattice(n0, n1, n2), S, free}, lattice(c0, c1, c2),
                 W, wmax);
}
// ------------------------------------------------------------------------------------
__global__ void box_weights_stencil2_kernel(const float *S, const u8 *free,
                                            weight_t *W, const float wmax,
                                            LATTICE_ARGS, const int c0,
                                            const int c1, const int c2) {
  box_weights<2>(StencilRows{lattice(n0, n1, n2), S, free}, lattice(c0, c1, c2),
                 W, wmax);
}
// ------------------------------------------------------------------------------------
#if NDIM == 3
__global__ void box_weights_stencil3_kernel(const float *S, const u8 *free,
                                            weight_t *W, const float wmax,
                                            LATTICE_ARGS, const int c0,
                                            const int c1, const int c2) {
  box_weights<3>(StencilRows{lattice(n0, n1, n2), S, free}, lattice(c0, c1, c2),
                 W, wmax);
}
#endif
// ------------------------------------------------------------------------------------
// two blocks per multiprocessor (EXPERIMENTS.md)
__global__ void __launch_bounds__(THREADS, 2)
    galerkin_cells_kernel(const coeff_t *coeff, const u8 *free,
                          const weight_t *W, float *S, LATTICE_ARGS,
                          const int c0, const int c1, const int c2) {
  galerkin_cells(StiffnessVoxels{coeff}, free, W, S, lattice(n0, n1, n2),
                 lattice(c0, c1, c2));
}
// ------------------------------------------------------------------------------------
#ifdef ROBIN
// S += the row sums of P^T diag(r) P on its centre, r the Robin term of lv
__global__ void galerkin_robin_kernel(const float *r, const u8 *free,
                                      const weight_t *W, float *S,
                                      LATTICE_ARGS, const int c0, const int c1,
                                      const int c2) {
  const Lattice C = lattice(c0, c1, c2);
  const long N = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (N >= C.N)
    return;
  float s[NF];
  robin_rows(r, free, W, lattice(n0, n1, n2), C, N, s);
#pragma unroll
  for (int f = 0; f < NF; f++)
    S[grouped(f * NF + f, N)] += s[f];
}
#endif
// ------------------------------------------------------------------------------------
#ifdef ROBIN
// rc = the row sums of P^T diag(r) P, the Robin term of the coarse level
__global__ void robin_restrict_kernel(const float *r, float *rc, const u8 *free,
                                      const weight_t *W, LATTICE_ARGS,
                                      const int c0, const int c1,
                                      const int c2) {
  const Lattice C = lattice(c0, c1, c2);
  const long N = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (N >= C.N)
    return;
  float s[NF];
  robin_rows(r, free, W, lattice(n0, n1, n2), C, N, s);
#pragma unroll
  for (int f = 0; f < NF; f++)
    rc[f * C.N + N] = s[f];
}
#endif
// ------------------------------------------------------------------------------------
#ifdef HELMHOLTZ
// the same for the voxel mass with fp32 coefficients m
__global__ void __launch_bounds__(THREADS, 2)
    galerkin_mass_kernel(const float *m, const u8 *free, const weight_t *W,
                         float *S, LATTICE_ARGS, const int c0, const int c1,
                         const int c2) {
  galerkin_cells(MassVoxels{m}, free, W, S, lattice(n0, n1, n2),
                 lattice(c0, c1, c2));
}
#endif
// ------------------------------------------------------------------------------------
#ifdef MASS
// S += the same for the voxel mass term, m the fp32 masses (mass_of)
__global__ void __launch_bounds__(THREADS, 2)
    galerkin_mass_add_kernel(const float *m, const u8 *free, const weight_t *W,
                             float *S, LATTICE_ARGS, const int c0, const int c1,
                             const int c2) {
  galerkin_cells<MassVoxels, true>(MassVoxels{m}, free, W, S,
                                   lattice(n0, n1, n2), lattice(c0, c1, c2));
}
#endif
// ------------------------------------------------------------------------------------
#ifdef PML
// the same for the term m K_d of axis d of a stretched stiffness
__global__ void __launch_bounds__(THREADS, 2)
    galerkin_axis_kernel(const float *m, const int d, const u8 *free,
                         const weight_t *W, float *S, LATTICE_ARGS,
                         const int c0, const int c1, const int c2) {
  galerkin_cells(AxisVoxels{m, d}, free, W, S, lattice(n0, n1, n2),
                 lattice(c0, c1, c2));
}
#endif
// ------------------------------------------------------------------------------------
// two blocks per multiprocessor (EXPERIMENTS.md)
__global__ void __launch_bounds__(THREADS, 2)
    galerkin_stencil_kernel(const float *S, const u8 *free, const weight_t *W,
                            float *Sc, LATTICE_ARGS, const int c0, const int c1,
                            const int c2) {
  galerkin_rows<galerkin_t>(S, free, W, Sc, lattice(n0, n1, n2),
                            lattice(c0, c1, c2));
}
// ------------------------------------------------------------------------------------
__global__ void galerkin_small_kernel(const float *S, const u8 *free,
                                      const weight_t *W, float *Sc,
                                      LATTICE_ARGS, const int c0, const int c1,
                                      const int c2) {
  galerkin_entries<galerkin_t>(S, free, W, Sc, lattice(n0, n1, n2),
                               lattice(c0, c1, c2));
}
// ------------------------------------------------------------------------------------
// Bc = P^T R (restrict_rows), _bf16: R the voxel level's smoother residual
__global__ void restrict_kernel(const float *R, float *Bc, const weight_t *W,
                                const u8 *free, const float *fscale,
                                const float *cscale, LATTICE_ARGS, const int c0,
                                const int c1, const int c2) {
  restrict_rows(R, Bc, W, free, fscale, cscale, lattice(n0, n1, n2),
                lattice(c0, c1, c2));
}
__global__ void restrict_bf16_kernel(const bf16 *R, float *Bc,
                                     const weight_t *W, const u8 *free,
                                     const float *fscale, const float *cscale,
                                     LATTICE_ARGS, const int c0, const int c1,
                                     const int c2) {
  restrict_rows(R, Bc, W, free, fscale, cscale, lattice(n0, n1, n2),
                lattice(c0, c1, c2));
}
// ------------------------------------------------------------------------------------
#ifdef HELMHOLTZ
// restrict_kernel on both parts of every component of a complex vector, one
// launch; plane p * NF + f holds part p of component f
__global__ void complex_restrict_kernel(const float *R, float *Bc,
                                        const weight_t *W, const u8 *free,
                                        const float *fscale,
                                        const float *cscale, LATTICE_ARGS,
                                        const int c0, const int c1,
                                        const int c2) {
  const Lattice F = lattice(n0, n1, n2), C = lattice(c0, c1, c2);
  const long N = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (N >= C.N)
    return;
  int G[NDIM];
  C.coords(N, G);
  float sr[NF] = {}, si[NF] = {}; // a weight read once for both parts
#pragma unroll
  for (int j = 0; j < NSTENCIL; j++) {
    int g[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      g[d] = 2 * G[d] + offset(j, d);
    if (!F.inside(g))
      continue;
    float w[NF];
    weights(W, C, F, free, g, G, w);
    const long n = F.index(g);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      w[f] *= fscale ? fscale[f * F.N + n] : 1.f;
      sr[f] += w[f] * R[f * F.N + n];
      si[f] += w[f] * R[(NF + f) * F.N + n];
    }
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const float c = cscale[f * C.N + N];
    Bc[f * C.N + N] = c != 0.f ? sr[f] / c : 0.f;
    Bc[(NF + f) * C.N + N] = c != 0.f ? si[f] / c : 0.f;
  }
}
// ------------------------------------------------------------------------------------
// X = P Xc (add 0) or X += P Xc (add 1) on both parts of every component of a
// complex vector, one launch (prolong_cells)
__global__ void complex_prolong_kernel(const float *Xc, float *X,
                                       const weight_t *W, const u8 *free,
                                       const float *fscale, const float *cscale,
                                       LATTICE_ARGS, const int c0, const int c1,
                                       const int c2, const int add) {
  const Lattice F = lattice(n0, n1, n2), C = lattice(c0, c1, c2);
  const long h = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= C.N)
    return;
  int H[NDIM];
  C.coords(h, H);
  float xc[NCORNER][2][NF]; // both parts at the corners of the cell, unscaled
#pragma unroll
  for (int c = 0; c < NCORNER; c++) {
    bool in = true;
    long m = h;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      in = in && H[d] + ((c >> d) & 1) < C.n[d];
      m += ((c >> d) & 1) * C.stride(d);
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const float s = in ? cscale[f * C.N + m] : 0.f;
      xc[c][0][f] = s != 0.f ? Xc[f * C.N + m] / s : 0.f;
      xc[c][1][f] = s != 0.f ? Xc[(NF + f) * C.N + m] / s : 0.f;
    }
  }
#pragma unroll
  for (int t = 0; t < NCORNER; t++) { // fine node 2 h + t, as prolong_cells
    bool in = true;
    long n = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      const int g = 2 * H[d] + ((t >> d) & 1);
      in = in && g < F.n[d];
      n = n * F.n[d] + g;
    }
    if (!in)
      continue;
    float s0[NF] = {}, s1[NF] = {};
    if (t == 0) {
#pragma unroll
      for (int f = 0; f < NF; f++) {
        const bool fr = (free[n] >> f) & 1u;
        s0[f] = fr ? xc[0][0][f] : 0.f;
        s1[f] = fr ? xc[0][1][f] : 0.f;
      }
    } else {
#pragma unroll
      for (int q = 0; q < (1 << popcount(t)); q++) {
        int c = 0, b = 0; // the corner of parent q
#pragma unroll
        for (int d = 0; d < NDIM; d++)
          if ((t >> d) & 1)
            c |= ((q >> b++) & 1) << d;
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const float w = wdec(W[(woff(t) + NF * q + f) * C.N + h]);
          s0[f] += w * xc[c][0][f];
          s1[f] += w * xc[c][1][f];
        }
      }
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const long re = f * F.N + n, im = (NF + f) * F.N + n;
      const float s = fscale ? fscale[re] : 1.f;
      X[re] = (add ? X[re] : 0.f) + s * s0[f];
      X[im] = (add ? X[im] : 0.f) + s * s1[f];
    }
  }
}
#endif
// ------------------------------------------------------------------------------------
// X += P Xc (prolong_cells)
__global__ void prolong_kernel(const float *Xc, float *X, const weight_t *W,
                               const u8 *free, const float *fscale,
                               const float *cscale, LATTICE_ARGS, const int c0,
                               const int c1, const int c2) {
  prolong_cells(Xc, Vec<float>(X), Vec<float>(X), W, free, fscale, cscale,
                lattice(n0, n1, n2), lattice(c0, c1, c2));
}
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// the same into the fp16 iterate of the voxel level, scales *sIn and *sOut
__global__ void prolong16_kernel(const float *Xc, __half *X, const double *sIn,
                                 const double *sOut, const weight_t *W,
                                 const u8 *free, const float *cscale,
                                 LATTICE_ARGS, const int c0, const int c1,
                                 const int c2) {
  prolong_cells(Xc, Vec<__half>(X, sIn), Vec<__half>(X, sOut), W, free, nullptr,
                cscale, lattice(n0, n1, n2), lattice(c0, c1, c2));
}
#endif
}
