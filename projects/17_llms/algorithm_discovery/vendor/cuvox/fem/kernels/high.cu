// Compile-time configuration (set via -D flags from multigrid.py):
//   PDEG, the element degree
//   TILE1, TILE2, the element columns along axes 1 and 2 that a block owns
// Prepended by multigrid.py:
//   PHI, DPHI[NQ * NQ], basis and derivative, point r and node a at r NQ + a
//   WQ[NQ], the Gauss weights; GLL, WN[NQ], the nodes and the basis integrals
//   RD[NRD], 1 / the diagonal of K_ref at its nodes below PDEG per axis
//   CG[(NF * NDIM)^2], the flux of a gradient, field f and axis d at f NDIM + d
//   ROBIN: the Robin term of every node behind the free bits (robin_of)
//   MASS: the element mass term m M (mass_of); MD[NRD / NF], the diagonal of
//     M_ref as RD; XN[NQ], the first moments of the basis
//   ELEMENTS: KT, CLS, CSTART, KOFF (`_parity_tables`), MT with MASS
//   QUADS: KT (`_quad_tables`), MQ with MASS

#define NQ (PDEG + 1) // nodes and Gauss points of an element per axis
#define NRD (NDIM == 3 ? PDEG * PDEG * PDEG * NF : PDEG * PDEG * NF) // RD
#define CT1 (TILE1 + 1) // element columns along axis 1, one below the tile
#if NDIM == 3
#define CT2 (TILE2 + 1)
#else
#define TILE2 1
#define CT2 1
#endif
#if NDIM == 3 && (PDEG == 2 || PDEG == 3 && NF == 1)
#define ELEMENTS
#define BLOCK (32 * CT1) // a warp per element row, CT2 = 32
#if NF == 1 && PDEG == 2 // blocks per multiprocessor
#define BLOCKS 3         // 85 registers
#else
#define BLOCKS 2 // 128 registers, a few spilled
#endif
#elif NDIM == 3 && PDEG == 3 && NF == 3
#define QUADS
#define BLOCK                                                                  \
  (32 * CT1) // a warp per element row, 4 threads an element, CT2 = 8
#define BLOCKS 2
#else
#if NDIM == 3
#define NCOL (NQ * NQ)          // node columns of an element, a thread each
#define FACE (2 * NQ * NQ * NF) // the two upper faces of an element
#define NEX 8                   // values of an exchange at most
#else
#define NCOL NQ
#define FACE (NQ * NF)
#define NEX 4
#endif
#ifdef MASS
#undef NEX
#define NEX 12 // the mass term's values too
#endif
#define SLOTS (CT1 * CT2)
#define BLOCKS 1
#if NDIM == 2 && NCOL <= 32 // in 3D, the 25 columns of p = 4 would idle 7 lanes
#define EPW (32 / NCOL) // elements of a warp, its columns exchanged by shuffles
#define BLOCK (32 * ((SLOTS + EPW - 1) / EPW))
#define SCRATCH FACE
#else
#define BLOCK (32 * ((SLOTS * NCOL + 31) / 32)) // exchanged in shared memory
#define SCRATCH (12 * NCOL) // exchange records of 3 float4 (conflict-free)
#endif
#endif

// ------------------------------------ high helpers
// the tables at indices that vary by thread, in shared memory
struct Tables {
  float ph[NQ * NQ], dp[NQ * NQ], wq[NQ], gll[NQ], rd[NRD];
#ifdef MASS
  float md[NRD / NF];
#endif
};

__device__ __forceinline__ void load_tables(Tables &T) {
  for (int k = threadIdx.x; k < NQ * NQ; k += blockDim.x) {
    T.ph[k] = PHI[k];
    T.dp[k] = DPHI[k];
  }
  for (int k = threadIdx.x; k < NQ; k += blockDim.x) {
    T.wq[k] = WQ[k];
    T.gll[k] = GLL[k];
  }
  for (int k = threadIdx.x; k < NRD; k += blockDim.x)
    T.rd[k] = RD[k];
#ifdef MASS
  for (int k = threadIdx.x; k < NRD / NF; k += blockDim.x)
    T.md[k] = MD[k];
#endif
}

// a block's tile and layers [z0, z1); local element el is element t0 - 1 + el
struct Block {
  Lattice L;
  int E[NDIM], t0[NDIM], z0, z1;
  long plane; // nodes of a lattice plane
  __device__ Block(const Lattice &L_, const int zc) : L(L_) {
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      E[d] = (L.n[d] - 1) / PDEG;
    long b = blockIdx.x;
    t0[0] = 0;
#pragma unroll
    for (int d = NDIM - 1; d > 0; d--) {
      const int tile = d == 1 ? TILE1 : TILE2;
      const int tiles = (E[d] + tile - 1) / tile;
      t0[d] = (int)(b % tiles) * tile;
      b /= tiles;
    }
    z0 = (int)b * zc;
    z1 = min(z0 + zc, E[0]);
    plane = L.N / L.n[0];
  }
  // node (g0, local lateral l): its index n and coordinates g; false outside
  __device__ __forceinline__ bool node(const int g0, const int *l, long &n,
                                       int *g) const {
    g[0] = g0;
    bool in = g0 >= 0 && g0 < L.n[0];
    long c = 0;
#pragma unroll
    for (int d = 1; d < NDIM; d++) {
      g[d] = PDEG * (t0[d] - 1) + l[d];
      in = in && g[d] >= 0 && g[d] < L.n[d];
      c = c * L.n[d] + g[d];
    }
    n = in ? (long)g0 * plane + c : 0;
    return in;
  }
};

// the coefficient of local element el (el[0] its layer), 0 outside the grid
__device__ __forceinline__ float
element_coefficient(const coeff_t *coeff, const Block &M, const int *el) {
  bool in = el[0] >= 0 && el[0] < M.E[0];
  long e = el[0];
#pragma unroll
  for (int d = 1; d < NDIM; d++) {
    const int g = M.t0[d] - 1 + el[d];
    in = in && g >= 0 && g < M.E[d];
    e = e * M.E[d] + g;
  }
  return in ? voxel_coefficient(coeff, e) : 0.f;
}

#ifdef MASS
// the mass of local element el, 0 outside the grid
__device__ __forceinline__ float element_mass(const coeff_t *coeff,
                                              const Block &M, const int *el) {
  bool in = el[0] >= 0 && el[0] < M.E[0];
  long e = el[0], V = M.E[0];
#pragma unroll
  for (int d = 1; d < NDIM; d++) {
    const int g = M.t0[d] - 1 + el[d];
    in = in && g >= 0 && g < M.E[d];
    e = e * M.E[d] + g;
    V *= M.E[d];
  }
  return in ? mass_of(coeff, V)[e] : 0.f;
}
#endif

// the voxel lattice below the lattice L of the elements
__device__ __forceinline__ Lattice voxel_lattice(const Lattice &L) {
  Lattice C;
  C.N = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    C.n[d] = (L.n[d] - 1) / PDEG + 1;
    C.N *= C.n[d];
  }
  return C;
}

// (I xc) at lattice node g, xc on the voxel lattice C
template <typename T>
__device__ __forceinline__ void interpolate(const float *gll, const Vec<T> &xc,
                                            const Lattice &C, const int *g,
                                            float (&v)[NF]) {
  int lo[NDIM];
  float w[NDIM];
  bool two[NDIM];
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int a = g[d] % PDEG;
    lo[d] = g[d] / PDEG;
    two[d] = a != 0;
    w[d] = gll[a];
  }
#pragma unroll
  for (int f = 0; f < NF; f++)
    v[f] = 0.f;
#pragma unroll
  for (int b = 0; b < NCORNER; b++) {
    bool in = true;
    float wb = 1.f;
    long m = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      in = in && (cbit(b, d) == 0 || two[d]);
      wb *= cbit(b, d) ? w[d] : 1.f - w[d];
      m = m * C.n[d] + lo[d] + cbit(b, d);
    }
    if (in)
#pragma unroll
      for (int f = 0; f < NF; f++)
        v[f] += wb * xc[f * C.N + m];
  }
}

// MODE 0: A x
// MODE 1: b - A x
// MODE 2: x + c1 (x - xp) + c2 D^-1 (b - A x), di = D^-1
// MODE 3: b - a A x
template <int MODE>
__device__ __forceinline__ float
update(const float x, const float xp, const float b, const float ax,
       const float di, const float c1, const float c2, const float a) {
  if (MODE == 0)
    return ax;
  if (MODE == 1)
    return b - ax;
  if (MODE == 3)
    return b - a * ax;
  return x + c1 * (x - xp) + c2 * di * (b - ax);
}

// the vectors and scalars of a march (`form`, `finish`)
template <typename T, typename TY = T> struct Args {
  Vec<T> X, XP, XO, XF;
  Vec<TY> Y;     // the output, null: none
  Vec<float> XC; // on the voxel lattice
  const float *B = nullptr;
  float *XA = nullptr;
  float a = 0.f, c0 = 0.f, cz = 0.f, c1 = 0.f, c2 = 0.f; // (c1, c2) of MODE 2
};

// the arguments every march takes
#define HIGH_ARGS                                                              \
  const coeff_t *coeff, const u8 *free, const bf16 *inv, LATTICE_ARGS

// what a march reads beside its vectors
struct Context {
  const Tables *T; // in shared memory; null in ELEMENTS, whose indices fold
  const Block &M;
  Lattice C; // the voxel lattice
  const u8 *free;
  const bf16 *inv; // 1 / the coefficient sum around a node (`high_free`)
};

// D^-1 at node n of local node a mod PDEG: inv[n] RD[a] (a vertex as node 0)
__device__ __forceinline__ void inverse_diagonal(const Context &K, const long n,
                                                 const int *a,
                                                 float (&di)[NF]) {
  int r = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    r = r * PDEG + a[d];
  const unsigned short *bits = reinterpret_cast<const unsigned short *>(K.inv);
  const float w = __bfloat162float(__ushort_as_bfloat16(__ldg(bits + n)));
#pragma unroll
  for (int f = 0; f < NF; f++)
#ifdef ELEMENTS
    di[f] = w * RD[r * NF + f];
#else
    di[f] = w * K.T->rd[r * NF + f];
#endif
#ifdef MASS
  // 1 / (1 / di + the mass sum around the node times M's diagonal)
  const float ms =
      __bfloat162float(__ushort_as_bfloat16(__ldg(bits + K.M.L.N + n)));
#ifdef ELEMENTS
  const float md = ms * MD[r];
#else
  const float md = ms * K.T->md[r];
#endif
#pragma unroll
  for (int f = 0; f < NF; f++)
    di[f] /= 1.f + md * di[f];
#endif
#ifdef ROBIN
  const float *rb = robin_of(K.free, K.M.L.N); // 1 / (1 / di + r)
#pragma unroll
  for (int f = 0; f < NF; f++)
    di[f] /= 1.f + rb[f * K.M.L.N + n] * di[f];
#endif
}

#ifdef ROBIN
// ax += the Robin term of the node (t, a0, l)
__device__ __forceinline__ void robin_node(const Context &K, const int t,
                                           const int a0, const int *l,
                                           const float (&x)[NF],
                                           float (&ax)[NF]) {
  long n;
  int g[NDIM];
  if (!K.M.node(PDEG * t + a0, l, n, g))
    return;
  const float *r = robin_of(K.free, K.M.L.N);
#pragma unroll
  for (int f = 0; f < NF; f++)
    ax[f] += r[f * K.M.L.N + n] * x[f];
}
#endif

// the local node mod PDEG per axis at plane a0 and local lateral nodes l
__device__ __forceinline__ void local_node(const int a0, const int *l,
                                           int (&a)[NDIM]) {
  a[0] = a0 % PDEG;
#pragma unroll
  for (int d = 1; d < NDIM; d++)
    a[d] = (unsigned)l[d] % PDEG;
}

// the input v at plane a0 of layer t, lateral nodes l; prolong(g, p): I XC
// START 0: X (null: zero)
// START 1: cz D^-1 B, the first Chebyshev step from zero
// START 2: X + c0 XP (XP null: X) as XO stores it; into XO, XA += a XP
// START 3: X + I XC
template <int START, class A, class I>
__device__ __forceinline__ void form(const A &P, const Context &K, const int t,
                                     const int a0, const int *l,
                                     const I &prolong, float (&v)[NF]) {
  long n;
  int g[NDIM];
#pragma unroll
  for (int f = 0; f < NF; f++)
    v[f] = 0.f;
  if (!K.M.node(PDEG * t + a0, l, n, g))
    return;
  const long N = K.M.L.N;
  if (START == 1) {
    int a[NDIM];
    float di[NF];
    local_node(a0, l, a);
    inverse_diagonal(K, n, a, di);
    const unsigned fr = K.free[n];
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = (fr >> f) & 1u ? P.cz * di[f] * P.B[f * N + n] : 0.f;
    return;
  }
  if (P.X.p)
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = P.X[f * N + n];
  if (START == 2 && P.XP.p && P.c0 != 0.f)
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] += P.c0 * P.XP[f * N + n];
  if (START == 2 && P.XO.p) // as XO stores it: A applies to the stored input
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = P.XO.round(v[f]);
  if (START == 3) {
    float p[NF];
    prolong(g, p);
    const unsigned fr = K.free[n];
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] += (fr >> f) & 1u ? p[f] : 0.f;
  }
}

// the update of the owned node (t, a0, l) from x and ax = A x, sums into e
// XPF 0: no previous iterate, 1: XF + I XC, 2: XF
// RED 0: red[slot] = X . Y if red
// RED 1: (X . A X over all dofs, B . X, Y . Y)
// RED 2: (X . Y, B . Y, Y . Y, Z . Y), Z the raw X
// RED 3: Y . Y
// RED 4: B . Y
template <int MODE, int START, int XPF, int RED, class A, class I>
__device__ __forceinline__ void
finish(const A &P, const Context &K, const int t, const int a0, const int *l,
       const I &prolong, const float (&x)[NF], const float (&ax)[NF],
       const bool sum, float (&e)[4]) {
  long n;
  int g[NDIM];
  K.M.node(PDEG * t + a0, l, n, g);
  const long N = K.M.L.N;
  const unsigned fr = __ldg(&K.free[n]); // read-only: B may be Y
  float di[NF], xp[NF] = {};
  if (MODE == 2) {
    int a[NDIM];
    local_node(a0, l, a);
    inverse_diagonal(K, n, a, di);
  }
  if (XPF == 1)
    prolong(g, xp);
#pragma unroll
  for (int f = 0; f < NF; f++) {
    if (XPF == 1)
      xp[f] = P.XF[f * N + n] + ((fr >> f) & 1u ? xp[f] : 0.f);
    else if (XPF == 2)
      xp[f] = P.XF[f * N + n];
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    const long m = f * N + n;
    const bool readb = MODE != 0 || RED == 1 || RED == 2 || RED == 4;
    const float b = readb && P.B ? __ldg(&P.B[m]) : 0.f;
    float out = update<MODE>(x[f], xp[f], b, ax[f], MODE == 2 ? di[f] : 1.f,
                             P.c1, P.c2, P.a);
    out = (fr >> f) & 1u ? out : 0.f;
    if (P.Y.p)
      P.Y.put(m, out);
    if (START == 2 && P.XO.p)
      P.XO.put(m, x[f]);
    if (START == 2 && P.XA && P.a != 0.f)
      P.XA[m] += P.a * P.XP[m];
    if (RED == 1) {
      e[0] += x[f] * ax[f];
      e[1] += b * x[f];
      e[2] += out * out;
    } else if (RED == 2) {
      e[0] += x[f] * out;
      e[1] += b * out;
      e[2] += out * out;
      e[3] += P.X[m] * out;
    } else if (RED == 3)
      e[0] += out * out;
    else if (RED == 4)
      e[0] += b * out;
    else if (sum)
      e[0] += x[f] * out;
  }
}

// the grid sums of a march (`march`)
template <int RED>
__device__ __forceinline__ void march_sums(const float (&e)[4], double *red,
                                           const int slot) {
  double sums[4] = {e[0], e[1], e[2], e[3]};
  if (RED == 1)
    grid_sum<3>(sums, red, slot);
  else if (RED == 2)
    grid_sum<4>(sums, red, slot);
  else if (red)
    grid_sum<1>(sums, red, slot);
}

// xc at the corners of element e (its voxel), 0 unless in
template <typename T>
__device__ __forceinline__ void corners(const Vec<T> &xc, const Lattice &C,
                                        const int *e, const bool in,
                                        float (&cv)[NCORNER][NF]) {
#pragma unroll
  for (int b = 0; b < NCORNER; b++) {
    long m = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      m = m * C.n[d] + e[d] + cbit(b, d);
#pragma unroll
    for (int f = 0; f < NF; f++)
      cv[b][f] = in ? xc[f * C.N + m] : 0.f;
  }
}

// (I xc) at the node of GLL positions g in an element, cv at its corners
__device__ __forceinline__ void
corner_interpolate(const float (&cv)[NCORNER][NF], const float (&g)[NDIM],
                   float (&v)[NF]) {
#pragma unroll
  for (int f = 0; f < NF; f++)
    v[f] = 0.f;
#pragma unroll
  for (int b = 0; b < NCORNER; b++) {
    float w = 1.f;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      w *= cbit(b, d) ? g[d] : 1.f - g[d];
    if (w != 0.f) // folds where the positions are constants
#pragma unroll
      for (int f = 0; f < NF; f++)
        v[f] += w * cv[b][f];
  }
}

// t[f * NDIM + d] = w (C g)_fd of the gradient g[f * NDIM + d] (CG: zeros fold)
__device__ __forceinline__ void flux(const float (&g)[NF * NDIM], const float w,
                                     float (&t)[NF * NDIM]) {
#pragma unroll
  for (int k = 0; k < NF * NDIM; k++) {
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < NF * NDIM; m++)
      if (CG[k * NF * NDIM + m] != 0.f)
        s += CG[k * NF * NDIM + m] * g[m];
    t[k] = w * s;
  }
}

#if NDIM == 3
// c times the flux of the linear part of gradient g[d][f] = d u_f / d x_d
__device__ __forceinline__ void linear_flux(const float (&g)[3][NF],
                                            const float c, float (&cs)[NF][3]) {
  float gt[NF * 3], t[NF * 3];
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int d = 0; d < 3; d++)
      gt[3 * f + d] = g[d][f];
  flux(gt, c, t);
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int d = 0; d < 3; d++)
      cs[f][d] = t[3 * f + d];
}

// u[f] += the force of the flux cs at a node of outward normal n, weights w
__device__ __forceinline__ void face_force(const float (&cs)[NF][3],
                                           const float (&n)[3],
                                           const float (&w)[3], float *u) {
  const float G[3] = {n[0] * w[1] * w[2], n[1] * w[0] * w[2],
                      n[2] * w[0] * w[1]};
#pragma unroll
  for (int f = 0; f < NF; f++)
    u[f] += cs[f][0] * G[0] + cs[f][1] * G[1] + cs[f][2] * G[2];
}

#ifdef MASS
// u += m M (x0 + g . X), the linear part's mass (w, xm: integrals, moments)
__device__ __forceinline__ void linear_mass(const float (&x0)[NF],
                                            const float (&g)[3][NF],
                                            const float m, const float (&w)[3],
                                            const float (&xm)[3], float *u) {
  const float W = m * w[0] * w[1] * w[2];
  const float G[3] = {m * xm[0] * w[1] * w[2], m * w[0] * xm[1] * w[2],
                      m * w[0] * w[1] * xm[2]};
#pragma unroll
  for (int f = 0; f < NF; f++)
    u[f] += x0[f] * W + g[0][f] * G[0] + g[1][f] * G[1] + g[2][f] * G[2];
}
#endif
#endif

#ifdef ELEMENTS
// ------------------------------------ element march

#define NEL (NQ * NQ * NQ * NF) // dofs of an element
#define NPLANE (NQ * NQ * NF)   // dofs of a node plane of an element

// nodes k and PDEG - k to their sum and difference per axis (symmetric)
__device__ __forceinline__ void parity(float (&u)[NEL]) {
#pragma unroll
  for (int d = 0; d < 3; d++) {
    const int s = d == 0 ? NQ * NQ * NF : d == 1 ? NQ * NF : NF; // axis stride
#pragma unroll
    for (int k = 0; k < NEL; k++) {
      const int a = (k / s) % NQ, o = (PDEG - 2 * a) * s; // partner k + o
      if (2 * a < PDEG) {
        const float p = u[k], q = u[k + o];
        u[k] = p + q;
        u[k + o] = p - q;
      }
    }
  }
}

// c K u (+ m M u) in the parity basis, block by block, in place
__device__ __forceinline__ void
element_blocks(float (&u)[NEL], const float c MASS_ARG(const float m)) {
#pragma unroll
  for (int b = 0; b < 8; b++) {
    const int s = CSTART[b], n = CSTART[b + 1] - CSTART[b];
    float in[12];
#pragma unroll
    for (int q = 0; q < 12; q++)
      if (q < n)
        in[q] = c * u[CLS[s + q]];
#ifdef MASS
    float um[12];
#pragma unroll
    for (int q = 0; q < 12; q++)
      if (q < n)
        um[q] = m * u[CLS[s + q]];
#endif
#pragma unroll
    for (int q = 0; q < 12; q++)
      if (q < n) {
        float acc = 0.f;
#pragma unroll
        for (int r = 0; r < 12; r++)
          if (r < n)
            acc += KT[KOFF[b] + q * n + r] * in[r];
#ifdef MASS
#pragma unroll
        for (int r = 0; r < 12; r++)
          if (r < n && MT[KOFF[b] + q * n + r] != 0.f)
            acc += MT[KOFF[b] + q * n + r] * um[r];
#endif
        u[CLS[s + q]] = acc;
      }
  }
}

__device__ __forceinline__ constexpr int at(const int a0, const int j,
                                            const int i, const int f) {
  return ((a0 * NQ + j) * NQ + i) * NF + f;
}

struct Shared {
  float up[CT1][32][NQ * NQ * NF]; // upper node columns along axis 1
};

// warp w: element row w along axis 1; lane l: element l along axis 2
template <int MODE, int START, int XPF, int RED, class A>
__device__ __forceinline__ void high_march(const A &P, HIGH_ARGS, double *red,
                                           const int slot, const int zc) {
  __shared__ Shared S;
  const Block M(lattice(n0, n1, n2), zc);
  const Context K{nullptr, M, voxel_lattice(M.L), free, inv};
  const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
  const int e1 = M.t0[1] - 1 + row, e2 = M.t0[2] - 1 + lane;
  const bool valid = e1 >= 0 && e1 < M.E[1] && e2 >= 0 && e2 < M.E[2];
  const bool own = valid && row > 0 && lane > 0;
  const bool last1 = e1 == M.E[1] - 1, last2 = e2 == M.E[2] - 1;
  float carry[NPLANE] = {}, e[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = max(M.z0 - 1, 0); t < M.z1; t++) {
    const int ge[NDIM] = {t, e1, e2}, el[NDIM] = {t, row, lane};
    float cv[NCORNER][NF]; // I XC from the element's corners
    if (START == 3)
      corners(P.XC, K.C, ge, valid, cv);
    // the element in difference form, its product
    float u[NEL];
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int i = 0; i < NQ; i++) {
          const int l[NDIM] = {0, PDEG * row + j, PDEG * lane + i};
          const float g[NDIM] = {GLL[a0], GLL[j], GLL[i]};
          const auto prolong = [&](const int *, float (&p)[NF]) {
            corner_interpolate(cv, g, p);
          };
          float v[NF];
          form<START>(P, K, t, a0, l, prolong, v);
#pragma unroll
          for (int f = 0; f < NF; f++)
            u[at(a0, j, i, f)] = v[f];
        }
    float x0[NF];
#pragma unroll
    for (int f = 0; f < NF; f++)
      x0[f] = u[f];
#pragma unroll
    for (int k = 0; k < NEL; k++)
      u[k] -= x0[k % NF];
    // and its linear part g[a][f] (else KT's rounding acts on shared strains)
    float g[3][NF];
#pragma unroll
    for (int f = 0; f < NF; f++) {
      g[0][f] = u[at(PDEG, 0, 0, f)];
      g[1][f] = u[at(0, PDEG, 0, f)];
      g[2][f] = u[at(0, 0, PDEG, f)];
    }
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int i = 0; i < NQ; i++)
#pragma unroll
          for (int f = 0; f < NF; f++)
            u[at(a0, j, i, f)] -=
                g[0][f] * GLL[a0] + g[1][f] * GLL[j] + g[2][f] * GLL[i];
    const float c = element_coefficient(coeff, M, el);
#ifdef MASS
    const float m = element_mass(coeff, M, el);
#endif
    parity(u);
    element_blocks(u, c MASS_ARG(m));
    parity(u);
    // the linear part's forces: c times its flux on the element's faces
    float cs[NF][3];
    linear_flux(g, c, cs);
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int i = 0; i < NQ; i++) {
          const float n[3] = {(float)((a0 == PDEG) - (a0 == 0)),
                              (float)((j == PDEG) - (j == 0)),
                              (float)((i == PDEG) - (i == 0))};
          face_force(cs, n, {WN[a0], WN[j], WN[i]}, &u[at(a0, j, i, 0)]);
        }
#ifdef MASS
    // and its mass
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int i = 0; i < NQ; i++)
          linear_mass(x0, g, m, {WN[a0], WN[j], WN[i]}, {XN[a0], XN[j], XN[i]},
                      &u[at(a0, j, i, 0)]);
#endif
    // the top plane joins the bottom one of the next layer
#pragma unroll
    for (int k = 0; k < NPLANE; k++) {
      u[k] += carry[k];
      carry[k] = u[PDEG * NPLANE + k];
    }
    if (t < M.z0) // the layer below the block's: its top plane only
      continue;
    // the columns shared with the elements above along axis 2, then axis 1
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const float v = __shfl_up_sync(0xffffffffu, u[at(a0, j, PDEG, f)], 1);
          if (lane > 0)
            u[at(a0, j, 0, f)] += v;
        }
#pragma unroll
    for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
      for (int k = 0; k < NQ * NF; k++)
        S.up[row][lane][a0 * NQ * NF + k] = u[at(a0, PDEG, 0, 0) + k];
    __syncthreads();
    if (row > 0)
#pragma unroll
      for (int a0 = 0; a0 < NQ; a0++)
#pragma unroll
        for (int k = 0; k < NQ * NF; k++)
          u[at(a0, 0, 0, 0) + k] += S.up[row - 1][lane][a0 * NQ * NF + k];
    // the updates of the owned nodes
    if (START == 3 || XPF == 1)
      corners(P.XC, K.C, ge, valid, cv);
    const int planes = t == M.E[0] - 1 ? NQ : PDEG;
#pragma unroll
    for (int j = 0; j < NQ; j++)
#pragma unroll
      for (int i = 0; i < NQ; i++)
#pragma unroll
        for (int a0 = 0; a0 < NQ; a0++) {
          if (!own || (j == PDEG && !last1) || (i == PDEG && !last2) ||
              a0 >= planes)
            continue;
          const int l[NDIM] = {0, PDEG * row + j, PDEG * lane + i};
          const float g[NDIM] = {GLL[a0], GLL[j], GLL[i]};
          const auto prolong = [&](const int *, float (&p)[NF]) {
            corner_interpolate(cv, g, p);
          };
          float x[NF], ax[NF];
          form<START>(P, K, t, a0, l, prolong, x);
#pragma unroll
          for (int f = 0; f < NF; f++)
            ax[f] = u[at(a0, j, i, f)];
#ifdef ROBIN
          robin_node(K, t, a0, l, x, ax);
#endif
          finish<MODE, START, XPF, RED>(P, K, t, a0, l, prolong, x, ax, red, e);
        }
    __syncthreads(); // the upper columns are read
  }
  march_sums<RED>(e, red, slot);
}
#elif defined(QUADS)
// --------------------------------------- quad march

#define NEL 48 // values of a thread

__device__ __forceinline__ constexpr int quad_at(const int a0, const int h1,
                                                 const int h2, const int f) {
  return ((a0 * 2 + h1) * 2 + h2) * 3 + f;
}

// class c, pair k0, component f: the difference along d iff bit 2 - d != f == d
__device__ __forceinline__ constexpr int quad_entry(const int c, const int k0,
                                                    const int f) {
  const int s0 = ((c >> 2) & 1) ^ (f == 0), s1 = ((c >> 1) & 1) ^ (f == 1);
  const int s2 = (c & 1) ^ (f == 2);
  return quad_at(s0 ? 3 - k0 : k0, s1, s2, f);
}

// nodes k and 3 - k to their sum and difference per axis (symmetric)
__device__ __forceinline__ void quad_parity(float (&v)[NEL]) {
#pragma unroll
  for (int k = 0; k < 2; k++)
#pragma unroll
    for (int r = 0; r < 12; r++) {
      const float p = v[k * 12 + r], m = v[(3 - k) * 12 + r];
      v[k * 12 + r] = p + m;
      v[(3 - k) * 12 + r] = p - m;
    }
#pragma unroll
  for (int s = 6; s >= 3; s -= 3) // the strides of h1 and h2
#pragma unroll
    for (int k = 0; k < NEL; k++)
      if ((k / s) % 2 == 0) {
        const float p = v[k], m = v[k + s];
        v[k] = p + m;
        v[k + s] = p - m;
      }
}

// c K v (+ em M v) in the parity basis, in place, the other threads by shuffles
__device__ __forceinline__ void
quad_blocks(float (&v)[NEL], const float *kt, const int q, const int base,
            const float c MASS_ARG(const float em)) {
#pragma unroll
  for (int cls = 0; cls < 8; cls++) {
    float in[4][6]; // from thread q ^ m
#pragma unroll
    for (int m = 0; m < 4; m++)
#pragma unroll
      for (int j = 0; j < 6; j++) {
        const float x = v[quad_entry(cls, j / 3, j % 3)];
        in[m][j] = m == 0 ? x : __shfl_sync(0xffffffffu, x, base | (q ^ m));
      }
#pragma unroll
    for (int j = 0; j < 6; j++) {
      const float *row = kt + (cls * 24 + ((j / 3) * 4 + q) * 3 + j % 3) * 24;
      float acc = 0.f;
      const float4 *w = reinterpret_cast<const float4 *>(row);
#pragma unroll
      for (int i = 0; i < 6; i++) {
        const float4 k = w[i];
        const int e = 4 * i;
        acc += k.x * in[e / 6][e % 6] + k.y * in[(e + 1) / 6][(e + 1) % 6] +
               k.z * in[(e + 2) / 6][(e + 2) % 6] +
               k.w * in[(e + 3) / 6][(e + 3) % 6];
      }
#ifdef MASS
      // em M: per axis pairs k, k' of parity s (MQ), thread q ^ mm the pairs k'
      const int f = j % 3, k0 = j / 3, k1 = q / 2, k2 = q % 2;
      const int s0 = ((cls >> 2) & 1) ^ (f == 0);
      const int s1 = ((cls >> 1) & 1) ^ (f == 1), s2 = (cls & 1) ^ (f == 2);
      float am = 0.f;
#pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const float w1 = mm & 2 ? MQ[4 * s1 + 1] : MQ[4 * s1 + 3 * k1];
        const float w2 = mm & 1 ? MQ[4 * s2 + 1] : MQ[4 * s2 + 3 * k2];
#pragma unroll
        for (int kp = 0; kp < 2; kp++)
          am += MQ[4 * s0 + 2 * k0 + kp] * w1 * w2 * in[mm][3 * kp + f];
      }
      v[quad_entry(cls, k0, f)] = c * acc + em * am;
#else
      v[quad_entry(cls, j / 3, j % 3)] = c * acc;
#endif
    }
  }
}

// cv onto the thread's lateral columns: cv[b0 * 4 + h1 * 2 + h2] at x1, x2
__device__ __forceinline__ void quad_lateral(float (&cv)[NCORNER][NDIM],
                                             const float (&x1)[2],
                                             const float (&x2)[2]) {
  float m[8][3]; // along axis 2 first: m[b0 * 4 + b1 * 2 + h2]
#pragma unroll
  for (int b = 0; b < 8; b++)
#pragma unroll
    for (int f = 0; f < 3; f++)
      m[b][f] = cv[b & 6][f] + x2[b & 1] * (cv[(b & 6) | 1][f] - cv[b & 6][f]);
#pragma unroll
  for (int b = 0; b < 8; b++)
#pragma unroll
    for (int f = 0; f < 3; f++) {
      const int lo = (b & 4) | (b & 1);
      cv[b][f] = m[lo][f] + x1[(b >> 1) & 1] * (m[lo | 2][f] - m[lo][f]);
    }
}

// (I xc) at the thread's node (a0, h1, h2) from the collapsed corners cv
__device__ __forceinline__ void quad_prolong(const float (&cv)[NCORNER][NDIM],
                                             const int a0, const int h1,
                                             const int h2, float (&v)[NDIM]) {
  const int b = h1 * 2 + h2;
#pragma unroll
  for (int f = 0; f < 3; f++)
    v[f] = cv[b][f] + GLL[a0] * (cv[4 + b][f] - cv[b][f]);
}

struct Shared {
  float kt[8 * 24 * 24]; // first: read as float4
  Tables T;
  float up[CT1][32][24]; // the upper node columns along axis 1, to the next row
};

// warp w: element row w along axis 1; lanes 4 s to 4 s + 3: element s
template <int MODE, int START, int XPF, int RED, class A>
__device__ __forceinline__ void high_march(const A &P, HIGH_ARGS, double *red,
                                           const int slot, const int zc) {
  __shared__ __align__(16) Shared S;
  const Block M(lattice(n0, n1, n2), zc);
  const Context K{&S.T, M, voxel_lattice(M.L), free, inv};
  const int lane = threadIdx.x % 32, row = threadIdx.x / 32, s = lane / 4;
  const int q = lane % 4, base = lane & ~3, k1 = q / 2, k2 = q % 2;
  const int e1 = M.t0[1] - 1 + row, e2 = M.t0[2] - 1 + s;
  const bool valid = e1 >= 0 && e1 < M.E[1] && e2 >= 0 && e2 < M.E[2];
  const bool own = valid && row > 0 && s > 0;
  const bool last1 = e1 == M.E[1] - 1, last2 = e2 == M.E[2] - 1;
  load_tables(S.T);
  for (int k = threadIdx.x; k < 8 * 24 * 24; k += blockDim.x)
    S.kt[k] = KT[k];
  __syncthreads();
  const float x1[2] = {S.T.gll[k1], S.T.gll[3 - k1]};
  const float x2[2] = {S.T.gll[k2], S.T.gll[3 - k2]};
  float carry[12] = {}, e[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = max(M.z0 - 1, 0); t < M.z1; t++) {
    const int ge[NDIM] = {t, e1, e2}, el[NDIM] = {t, row, s};
    float cv[NCORNER][NDIM]; // I XC from the element's corners
    if (START == 3) {
      corners(P.XC, K.C, ge, valid, cv);
      quad_lateral(cv, x1, x2);
    }
    // the element in difference form, its product
    float v[NEL];
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          const int a1 = h1 ? 3 - k1 : k1, a2 = h2 ? 3 - k2 : k2;
          const int l[NDIM] = {0, 3 * row + a1, 3 * s + a2};
          const auto prolong = [&](const int *, float (&p)[NDIM]) {
            quad_prolong(cv, a0, h1, h2, p);
          };
          float x[NDIM];
          form<START>(P, K, t, a0, l, prolong, x);
#pragma unroll
          for (int f = 0; f < 3; f++)
            v[quad_at(a0, h1, h2, f)] = x[f];
        }
    float x0[3];
#pragma unroll
    for (int f = 0; f < 3; f++)
      x0[f] = __shfl_sync(0xffffffffu, v[f], base);
#pragma unroll
    for (int k = 0; k < NEL; k++)
      v[k] -= x0[k % 3];
    // and its linear part g[a][f] (else KT's rounding acts on shared strains)
    float g[3][3];
#pragma unroll
    for (int f = 0; f < 3; f++) {
      g[0][f] = __shfl_sync(0xffffffffu, v[quad_at(3, 0, 0, f)], base);
      g[1][f] = __shfl_sync(0xffffffffu, v[quad_at(0, 1, 0, f)], base);
      g[2][f] = __shfl_sync(0xffffffffu, v[quad_at(0, 0, 1, f)], base);
    }
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          const int a1 = h1 ? 3 - k1 : k1, a2 = h2 ? 3 - k2 : k2;
          const float X[3] = {GLL[a0], S.T.gll[a1], S.T.gll[a2]};
#pragma unroll
          for (int f = 0; f < 3; f++)
            v[quad_at(a0, h1, h2, f)] -=
                g[0][f] * X[0] + g[1][f] * X[1] + g[2][f] * X[2];
        }
    const float c = element_coefficient(coeff, M, el);
#ifdef MASS
    const float m = element_mass(coeff, M, el);
#endif
    quad_parity(v);
    quad_blocks(v, S.kt, q, base, c MASS_ARG(m));
    quad_parity(v);
    // the linear part's forces: c times its stress on the element's faces
    float cs[3][3];
    linear_flux(g, c, cs);
    const float w1 = k1 ? WN[1] : WN[0], w2 = k2 ? WN[1] : WN[0];
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          const float n0 = a0 == 0 ? -1.f : a0 == 3 ? 1.f : 0.f;
          const float n1 = k1 ? 0.f : h1 ? 1.f : -1.f;
          const float n2 = k2 ? 0.f : h2 ? 1.f : -1.f;
          face_force(cs, {n0, n1, n2}, {WN[a0], w1, w2},
                     &v[quad_at(a0, h1, h2, 0)]);
        }
#ifdef MASS
    // and its mass; node 3 - k's first moment: node k's integral minus its own
    const float xn1 = k1 ? XN[1] : XN[0], xn2 = k2 ? XN[1] : XN[0];
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++)
          linear_mass(x0, g, m, {WN[a0], w1, w2},
                      {XN[a0], h1 ? w1 - xn1 : xn1, h2 ? w2 - xn2 : xn2},
                      &v[quad_at(a0, h1, h2, 0)]);
#endif
    // the top plane joins the bottom one of the next layer
#pragma unroll
    for (int k = 0; k < 12; k++) {
      v[k] += carry[k];
      carry[k] = v[36 + k];
    }
    if (t < M.z0) // the layer below the block's: its top plane only
      continue;
    // the columns shared with the elements above along axis 2, then axis 1
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
        for (int f = 0; f < 3; f++) {
          const float x =
              __shfl_up_sync(0xffffffffu, v[quad_at(a0, h1, 1, f)], 4);
          if (k2 == 0 && s > 0)
            v[quad_at(a0, h1, 0, f)] += x;
        }
#pragma unroll
    for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
      for (int k = 0; k < 6; k++)
        S.up[row][lane][a0 * 6 + k] = v[quad_at(a0, 1, 0, 0) + k];
    __syncthreads();
    if (row > 0 && k1 == 0)
#pragma unroll
      for (int a0 = 0; a0 < 4; a0++)
#pragma unroll
        for (int k = 0; k < 6; k++)
          v[quad_at(a0, 0, 0, 0) + k] += S.up[row - 1][lane][a0 * 6 + k];
    // the updates of the owned nodes
    if (START == 3 || XPF == 1) {
      corners(P.XC, K.C, ge, valid, cv);
      quad_lateral(cv, x1, x2);
    }
    const int planes = t == M.E[0] - 1 ? 4 : 3;
#pragma unroll
    for (int h1 = 0; h1 < 2; h1++)
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++)
#pragma unroll
        for (int a0 = 0; a0 < 4; a0++) {
          const int a1 = h1 ? 3 - k1 : k1, a2 = h2 ? 3 - k2 : k2;
          if (!own || (a1 == 3 && !last1) || (a2 == 3 && !last2) ||
              a0 >= planes)
            continue;
          const int l[NDIM] = {0, 3 * row + a1, 3 * s + a2};
          const auto prolong = [&](const int *, float (&p)[NDIM]) {
            quad_prolong(cv, a0, h1, h2, p);
          };
          float x[NDIM], ax[NDIM];
          form<START>(P, K, t, a0, l, prolong, x);
#pragma unroll
          for (int f = 0; f < 3; f++)
            ax[f] = v[quad_at(a0, h1, h2, f)];
#ifdef ROBIN
          robin_node(K, t, a0, l, x, ax);
#endif
          finish<MODE, START, XPF, RED>(P, K, t, a0, l, prolong, x, ax, red, e);
        }
    __syncthreads(); // the upper columns are read
  }
  march_sums<RED>(e, red, slot);
}
#else
// ------------------------------------- column march
// a thread's node column c of the element in its slot of the tile
struct Columns {
  int slot, el[NDIM], c[NDIM], l[NDIM]; // element, column, local nodes
  bool active, valid, owned;            // a slot, of the grid, its column
  unsigned base;                        // first lane of the element
  __device__ Columns(const Block &M) {
#ifdef EPW
    const int lane = threadIdx.x % 32;
    slot = threadIdx.x / 32 * EPW + lane / NCOL;
    const int k = lane % NCOL;
    base = lane / NCOL * NCOL;
    active = lane < EPW * NCOL && slot < SLOTS;
#else
    slot = threadIdx.x / NCOL;
    const int k = threadIdx.x % NCOL;
    base = 0;
    active = slot < SLOTS;
#endif
    if (!active)
      slot = 0;
    el[0] = c[0] = l[0] = 0;
#if NDIM == 3
    el[1] = slot / CT2;
    el[2] = slot % CT2;
    c[1] = k / NQ;
    c[2] = k % NQ;
#else
    el[1] = slot;
    c[1] = k;
#endif
    valid = owned = active;
#pragma unroll
    for (int d = 1; d < NDIM; d++) {
      const int e = M.t0[d] - 1 + el[d];
      l[d] = PDEG * el[d] + c[d];
      valid = valid && e >= 0 && e < M.E[d];
      owned = owned && el[d] >= 1 && (c[d] < PDEG || e == M.E[d] - 1);
    }
    owned = owned && valid;
  }
};

struct Shared {
  float scratch[SLOTS][SCRATCH]; // first: faces and, beyond a warp, exchanges
  Tables T;
};

// get(v, c)[k] = v[k] of column c (put publishes, done ends the reads)
#ifdef EPW
template <int K> struct Column {
  const float (&v)[K];
  unsigned src;
  __device__ __forceinline__ float operator[](const int k) const {
    return __shfl_sync(0xffffffffu, v[k], src);
  }
};
struct Exchange {
  unsigned base;
  __device__ Exchange(const Columns &W, Shared &) : base(W.base) {}
  template <int K> __device__ __forceinline__ void put(const float (&)[K]) {}
  template <int K>
  __device__ __forceinline__ Column<K> get(const float (&v)[K],
                                           const int c) const {
    return {v, base + c};
  }
  __device__ __forceinline__ void done() {}
};
#else
struct Column {
  float w[NEX];
  __device__ __forceinline__ float operator[](const int k) const {
    return w[k];
  }
};
struct Exchange {
  float4 *buf;
  int col;
  bool active;
  __device__ Exchange(const Columns &W, Shared &S)
      : buf(reinterpret_cast<float4 *>(S.scratch[W.slot])), active(W.active) {
    col = W.c[NDIM - 1];
#if NDIM == 3
    col += NQ * W.c[1];
#endif
  }
  template <int K> __device__ __forceinline__ void put(const float (&v)[K]) {
    float w[NEX] = {};
#pragma unroll
    for (int k = 0; k < K; k++)
      w[k] = v[k];
    if (active)
#pragma unroll
      for (int q = 0; q < (K + 3) / 4; q++)
        buf[col * 3 + q] =
            make_float4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]);
    __syncthreads();
  }
  template <int K>
  __device__ __forceinline__ Column get(const float (&)[K], const int c) const {
    Column o;
#pragma unroll
    for (int q = 0; q < (K + 3) / 4; q++) {
      const float4 r = buf[c * 3 + q];
      o.w[4 * q] = r.x;
      o.w[4 * q + 1] = r.y;
      o.w[4 * q + 2] = r.z;
      o.w[4 * q + 3] = r.w;
    }
    return o;
  }
  __device__ __forceinline__ void done() { __syncthreads(); }
};
#endif

#if NDIM == 3 && NF == 3
#define LAMBDA CG[4] // the moduli in CG
#define MU CG[10]
#endif

#ifdef MASS
#define BACK tm // the flux and the mass term, exchanged back
#else
#define BACK t
#endif

// y = column of c K_ref (x - x_0) + m M_ref x, x_0 at node 0, every thread
__device__ __forceinline__ void
element_column(Exchange &X, const Tables &S, const Columns &M,
               const float (&x)[NF][NQ], const float (&x0)[NF],
               const float c MASS_ARG(const float m), float (&y)[NF][NQ]) {
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int a = 0; a < NQ; a++)
      y[f][a] = 0.f;
#if NDIM == 3 && NF == 3 // the stress packed: 28 values exchanged, not 33
  const int j = M.c[1], i = M.c[2];
  const float wc = c * S.wq[j] * S.wq[i];
#ifdef MASS
  const float wm = m * S.wq[j] * S.wq[i];
#endif
#pragma unroll
  for (int r = 0; r < NQ; r++) {
    // axis 0 in registers: values and derivatives at point r
    float v[6];
#pragma unroll
    for (int f = 0; f < 3; f++) {
      float s = 0.f, d = 0.f;
#pragma unroll
      for (int a = 0; a < NQ; a++) {
        const float u = x[f][a] - x0[f];
        s += PHI[r * NQ + a] * u;
        d += DPHI[r * NQ + a] * u;
      }
      v[f] = s;
      v[3 + f] = d;
    }
    // axis 1, from columns (a, i): A value, B d/dx1, C d/dx0
    X.put(v);
    float A[3] = {}, B[3] = {}, C[3] = {};
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      const float ph = S.ph[j * NQ + a], dp = S.dp[j * NQ + a];
      const auto o = X.get(v, a * NQ + i);
#pragma unroll
      for (int f = 0; f < 3; f++) {
        A[f] += ph * o[f];
        B[f] += dp * o[f];
        C[f] += ph * o[3 + f];
      }
    }
    X.done();
    // axis 2, from columns (j, a): the gradient at point (r, j, i)
    const float w[8] = {C[0], B[1], B[0] + C[1], C[2], B[2], A[0], A[1], A[2]};
    X.put(w);
    float g00 = 0.f, g11 = 0.f, s01 = 0.f, g20 = 0.f, g21 = 0.f, g02 = 0.f,
          g12 = 0.f, g22 = 0.f;
#ifdef MASS
    float val[3] = {x0[0], x0[1], x0[2]}; // u at the point
#endif
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      const float ph = S.ph[i * NQ + a], dp = S.dp[i * NQ + a];
      const auto o = X.get(w, j * NQ + a);
      g00 += ph * o[0];
      g11 += ph * o[1];
      s01 += ph * o[2];
      g20 += ph * o[3];
      g21 += ph * o[4];
      g02 += dp * o[5];
      g12 += dp * o[6];
      g22 += dp * o[7];
#ifdef MASS
#pragma unroll
      for (int f = 0; f < 3; f++)
        val[f] += ph * o[5 + f];
#endif
    }
    X.done();
    // the stress at the point, weighted
    const float wr = wc * WQ[r], tr = LAMBDA * (g00 + g11 + g22);
    const float t[6] = {wr * (tr + 2.f * MU * g00), wr * MU * s01,
                        wr * (tr + 2.f * MU * g11), wr * MU * (g02 + g20),
                        wr * MU * (g12 + g21),      wr * (tr + 2.f * MU * g22)};
#ifdef MASS
    // and the mass term m w u, exchanged with the stress
    const float wu = wm * WQ[r];
    const float tm[9] = {t[0], t[1],        t[2],        t[3],       t[4],
                         t[5], wu * val[0], wu * val[1], wu * val[2]};
#endif
    // back along axis 2, from columns (j, q)
    X.put(BACK);
    float T00 = 0.f, T01 = 0.f, T11 = 0.f, T20 = 0.f, T21 = 0.f, T02 = 0.f,
          T12 = 0.f, T22 = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; q++) {
      const float ph = S.ph[q * NQ + i], dp = S.dp[q * NQ + i];
      const auto o = X.get(BACK, j * NQ + q);
      const float s02 = o[3], s12 = o[4];
      T00 += ph * o[0];
      T01 += ph * o[1];
      T11 += ph * o[2];
      T20 += ph * s02;
      T21 += ph * s12;
      T02 += dp * s02;
      T12 += dp * s12;
      T22 += dp * o[5];
#ifdef MASS
      T02 += ph * o[6]; // integrated as each component's axis-2 term
      T12 += ph * o[7];
      T22 += ph * o[8];
#endif
    }
    X.done();
    // back along axis 1, from columns (q, i), then axis 0 in registers
    const float tt[8] = {T00, T01, T02, T11, T12, T20, T21, T22};
    X.put(tt);
    float s0[3] = {}, s12[3] = {};
#pragma unroll
    for (int q = 0; q < NQ; q++) {
      const float ph = S.ph[q * NQ + j], dp = S.dp[q * NQ + j];
      const auto o = X.get(tt, q * NQ + i);
      const float t01 = o[1];
      s0[0] += ph * o[0];
      s0[1] += ph * t01;
      s0[2] += ph * o[5];
      s12[0] += dp * t01 + ph * o[2];
      s12[1] += dp * o[3] + ph * o[4];
      s12[2] += dp * o[6] + ph * o[7];
    }
    X.done();
#pragma unroll
    for (int f = 0; f < 3; f++)
#pragma unroll
      for (int a = 0; a < NQ; a++)
        y[f][a] += DPHI[r * NQ + a] * s0[f] + PHI[r * NQ + a] * s12[f];
  }
#else
  const int i = M.c[NDIM - 1], j = M.c[1]; // in 2D j = i
  const float wc = NDIM == 3 ? c * S.wq[j] * S.wq[i] : c * S.wq[i];
#ifdef MASS
  const float wm = NDIM == 3 ? m * S.wq[j] * S.wq[i] : m * S.wq[i];
#endif
#pragma unroll
  for (int r = 0; r < NQ; r++) {
    // axis 0 in registers: values v[f] and derivatives v[NF + f] at point r
    float v[2 * NF] = {};
#pragma unroll
    for (int f = 0; f < NF; f++)
#pragma unroll
      for (int a = 0; a < NQ; a++) {
        const float u = x[f][a] - x0[f];
        v[f] += PHI[r * NQ + a] * u;
        v[NF + f] += DPHI[r * NQ + a] * u;
      }
    float g[NF * NDIM] = {}; // the gradient at the point, f * NDIM + d
#ifdef MASS
    float val[NF]; // u at the point
#pragma unroll
    for (int f = 0; f < NF; f++)
      val[f] = x0[f];
#endif
#if NDIM == 3
    // axis 1, from columns (a, i): w = (value, d / dx1, d / dx0)
    X.put(v);
    float w[3 * NF] = {};
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      const float ph = S.ph[j * NQ + a], dp = S.dp[j * NQ + a];
      const auto o = X.get(v, a * NQ + i);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        w[f] += ph * o[f];
        w[NF + f] += dp * o[f];
        w[2 * NF + f] += ph * o[NF + f];
      }
    }
    X.done();
    // axis 2, from columns (j, a)
    X.put(w);
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      const float ph = S.ph[i * NQ + a], dp = S.dp[i * NQ + a];
      const auto o = X.get(w, j * NQ + a);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        g[3 * f] += ph * o[2 * NF + f];
        g[3 * f + 1] += ph * o[NF + f];
        g[3 * f + 2] += dp * o[f];
#ifdef MASS
        val[f] += ph * o[f];
#endif
      }
    }
    X.done();
#else
    // axis 1, from columns a
    X.put(v);
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      const float ph = S.ph[i * NQ + a], dp = S.dp[i * NQ + a];
      const auto o = X.get(v, a);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        g[2 * f] += ph * o[NF + f];
        g[2 * f + 1] += dp * o[f];
#ifdef MASS
        val[f] += ph * o[f];
#endif
      }
    }
    X.done();
#endif
    // the flux at the point, weighted
    float t[NF * NDIM];
    flux(g, wc * WQ[r], t);
#ifdef MASS
    // and the mass term m w u, exchanged with the flux
    float tm[NF * NDIM + NF];
#pragma unroll
    for (int k = 0; k < NF * NDIM; k++)
      tm[k] = t[k];
#pragma unroll
    for (int f = 0; f < NF; f++)
      tm[NF * NDIM + f] = wm * WQ[r] * val[f];
#endif
    float s0[NF] = {}, s1[NF] = {};
#if NDIM == 3
    // back along axis 2, from columns (j, q)
    X.put(BACK);
    float T[3 * NF] = {};
#pragma unroll
    for (int q = 0; q < NQ; q++) {
      const float ph = S.ph[q * NQ + i], dp = S.dp[q * NQ + i];
      const auto o = X.get(BACK, j * NQ + q);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        T[f] += ph * o[3 * f];
        T[NF + f] += ph * o[3 * f + 1];
        T[2 * NF + f] += dp * o[3 * f + 2];
#ifdef MASS
        T[2 * NF + f] += ph * o[3 * NF + f]; // integrated as the axis-2 term
#endif
      }
    }
    X.done();
    // back along axis 1, from columns (q, i)
    X.put(T);
#pragma unroll
    for (int q = 0; q < NQ; q++) {
      const float ph = S.ph[q * NQ + j], dp = S.dp[q * NQ + j];
      const auto o = X.get(T, q * NQ + i);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        s0[f] += ph * o[f];
        s1[f] += dp * o[NF + f] + ph * o[2 * NF + f];
      }
    }
    X.done();
#else
    // back along axis 1, from columns q
    X.put(BACK);
#pragma unroll
    for (int q = 0; q < NQ; q++) {
      const float ph = S.ph[q * NQ + i], dp = S.dp[q * NQ + i];
      const auto o = X.get(BACK, q);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        s0[f] += ph * o[2 * f];
        s1[f] += dp * o[2 * f + 1];
#ifdef MASS
        s1[f] += ph * o[2 * NF + f]; // integrated as the axis-1 term
#endif
      }
    }
    X.done();
#endif
    // then axis 0 in registers
#pragma unroll
    for (int f = 0; f < NF; f++)
#pragma unroll
      for (int a = 0; a < NQ; a++)
        y[f][a] += DPHI[r * NQ + a] * s0[f] + PHI[r * NQ + a] * s1[f];
  }
#endif
}

// the column march
template <int MODE, int START, int XPF, int RED, class A>
__device__ __forceinline__ void high_march(const A &P, HIGH_ARGS, double *red,
                                           const int slot, const int zc) {
  __shared__ __align__(16) Shared S;
  const Block M(lattice(n0, n1, n2), zc);
  const Columns W(M);
  const Context K{&S.T, M, voxel_lattice(M.L), free, inv};
  const auto prolong = [&](const int *g, float (&p)[NF]) {
    interpolate(S.T.gll, P.XC, K.C, g, p);
  };
  Exchange X(W, S);
  load_tables(S.T);
  __syncthreads();
  const int first = max(M.z0 - 1, 0);
  float x[NF][NQ], y[NF][NQ], carry[NF] = {};
  float e[4] = {0.f, 0.f, 0.f, 0.f}; // a thread's sums: fp64 is slow
  for (int t = first; t < M.z1; t++) {
    // the input of the layer's node planes, plane 0 from the last layer
#pragma unroll
    for (int a = 0; a < NQ; a++) {
      float v[NF];
      if (a > 0 || t == first)
        form<START>(P, K, t, a, W.l, prolong, v);
#pragma unroll
      for (int f = 0; f < NF; f++)
        x[f][a] = a > 0 || t == first ? v[f] : x[f][PDEG];
    }
    if (!W.active)
#pragma unroll
      for (int f = 0; f < NF; f++)
#pragma unroll
        for (int a = 0; a < NQ; a++)
          x[f][a] = 0.f;
    float h[NF], x0[NF];
#pragma unroll
    for (int f = 0; f < NF; f++)
      h[f] = x[f][0];
    X.put(h);
    const auto o = X.get(h, 0);
#pragma unroll
    for (int f = 0; f < NF; f++)
      x0[f] = o[f];
    X.done();
    int own[NDIM];
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      own[d] = d == 0 ? t : W.el[d];
    const float c = W.valid ? element_coefficient(coeff, M, own) : 0.f;
#ifdef MASS
    const float m = W.valid ? element_mass(coeff, M, own) : 0.f;
#endif
    element_column(X, S.T, W, x, x0, c MASS_ARG(m), y);
#pragma unroll
    for (int f = 0; f < NF; f++) {
      y[f][0] += carry[f];
      carry[f] = y[f][PDEG];
    }
    if (t < M.z0) // the layer below the block's: its top plane only
      continue;
    // the upper faces to the elements above, their sums at the owned nodes
    const int planes = t == M.E[0] - 1 ? NQ : PDEG;
    float *face = S.scratch[W.slot];
#if NDIM == 3
    const int sides[2] = {W.c[1], W.c[2]}, along[2] = {W.c[2], W.c[1]};
#pragma unroll
    for (int s = 0; s < 2; s++)
      if (W.active && sides[s] == PDEG)
#pragma unroll
        for (int a = 0; a < NQ; a++)
#pragma unroll
          for (int f = 0; f < NF; f++)
            if (a < planes)
              face[((s * NQ + along[s]) * NQ + a) * NF + f] = y[f][a];
#else
    if (W.active && W.c[1] == PDEG)
#pragma unroll
      for (int a = 0; a < NQ; a++)
#pragma unroll
        for (int f = 0; f < NF; f++)
          if (a < planes)
            face[a * NF + f] = y[f][a];
#endif
    __syncthreads();
    if (W.owned) {
#if NDIM == 3
      const bool low1 = W.c[1] == 0, low2 = W.c[2] == 0;
      const float *below = S.scratch[low1 ? W.slot - CT2 : W.slot];
      const float *left = S.scratch[low2 ? W.slot - 1 : W.slot];
      const float *corner = S.scratch[low1 && low2 ? W.slot - CT2 - 1 : W.slot];
#pragma unroll
      for (int a = 0; a < NQ; a++)
#pragma unroll
        for (int f = 0; f < NF; f++) {
          if (a >= planes)
            continue;
          if (low1)
            y[f][a] += below[(W.c[2] * NQ + a) * NF + f];
          if (low2)
            y[f][a] += left[((NQ + W.c[1]) * NQ + a) * NF + f];
          if (low1 && low2)
            y[f][a] += corner[(PDEG * NQ + a) * NF + f];
        }
#else
      const float *left = S.scratch[W.c[1] == 0 ? W.slot - 1 : W.slot];
#pragma unroll
      for (int a = 0; a < NQ; a++)
#pragma unroll
        for (int f = 0; f < NF; f++)
          if (a < planes && W.c[1] == 0)
            y[f][a] += left[a * NF + f];
#endif
      // the updates of the owned nodes
#pragma unroll
      for (int a = 0; a < NQ; a++) {
        if (a >= planes)
          continue;
        float xa[NF], ya[NF];
#pragma unroll
        for (int f = 0; f < NF; f++) {
          xa[f] = x[f][a];
          ya[f] = y[f][a];
        }
#ifdef ROBIN
        robin_node(K, t, a, W.l, xa, ya);
#endif
        finish<MODE, START, XPF, RED>(P, K, t, a, W.l, prolong, xa, ya, red, e);
      }
    }
    __syncthreads(); // the faces are read
  }
  march_sums<RED>(e, red, slot);
}
#endif

// ------------------------------------ march entries
// Chebyshev step k (cc[2k], cc[2k + 1]) from X into Y, the previous iterate XPF
template <int XPF, int RED, typename T>
__device__ __forceinline__ void
step(const Vec<T> &X, const Vec<T> &XF, const float *XC, const float *B,
     const Vec<T> &Y, const float *cc, const int k, HIGH_ARGS, double *red,
     const int slot, const int zc) {
  Args<T> P;
  P.X = X;
  P.XF = XF;
  P.XC = Vec<float>(XC);
  P.B = B;
  P.Y = Y;
  P.c1 = cc[2 * k];
  P.c2 = cc[2 * k + 1];
  high_march<2, 0, XPF, RED>(P, coeff, free, inv, n0, n1, n2, red, slot, zc);
}

// P1 = Z + red[5] P, *X += red[6] P, red[7..10] = (P1, R, Q, Z) . Q, Q = A P1
template <typename T>
__device__ __forceinline__ void
direction_apply(const Vec<T> &Z, const Vec<T> &P, const Vec<T> &P1,
                float *const *X, const float *R, HIGH_ARGS, double *red,
                const int zc) {
  Args<T> A;
  A.X = Z;
  A.XP = P;
  A.XO = P1;
  A.XA = *X;
  A.B = R;
  A.c0 = red[5];
  A.a = red[6];
  high_march<0, 2, 0, 2>(A, coeff, free, inv, n0, n1, n2, red, 7, zc);
}

// BV = I^T R on the free voxel dofs (VF): a voxel node per thread
template <typename T>
__device__ __forceinline__ void restrict_voxels(const T *R, float *BV,
                                                const u8 *VF, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2), C = voxel_lattice(L);
  const long m = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= C.N)
    return;
  int gm[NDIM];
  C.coords(m, gm);
  float s[NF] = {};
  constexpr int W = 2 * PDEG - 1, NW = NDIM == 3 ? W * W * W : W * W;
  for (int k = 0; k < NW; k++) {
    int g[NDIM], r = k;
    float w = 1.f;
    bool in = true;
#pragma unroll
    for (int d = NDIM - 1; d >= 0; d--) {
      const int o = r % W - (PDEG - 1);
      r /= W;
      g[d] = PDEG * gm[d] + o;
      in = in && g[d] >= 0 && g[d] < L.n[d];
      w *= 1.f - GLL[o < 0 ? -o : o];
    }
    if (!in)
      continue;
    const long n = L.index(g);
#pragma unroll
    for (int f = 0; f < NF; f++)
      s[f] += w * load(R + f * L.N + n);
  }
  const unsigned fr = VF[m];
#pragma unroll
  for (int f = 0; f < NF; f++)
    BV[f * C.N + m] = (fr >> f) & 1u ? s[f] : 0.f;
}

extern "C" {
// ------------------------------------------------------------------------------------
// Y = A X if Y, red[slot] = X . Y if red
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_apply_kernel(const float *X, float *Y, HIGH_ARGS, double *red,
                      const int slot, const int zc) {
  const Args<float> P{.X = X, .Y = Y};
  high_march<0, 0, 0, 0>(P, coeff, free, inv, n0, n1, n2, red, slot, zc);
}
// ------------------------------------------------------------------------------------
// Y = B - A X (16: X fp16, Y residual_t)
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_residual_kernel(const float *X, const float *B, float *Y, HIGH_ARGS,
                         const int zc) {
  const Args<float> P{.X = X, .Y = Y, .B = B};
  high_march<1, 0, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_residual16_kernel(const __half *X, const double *sX, const float *B,
                           residual_t *Y, HIGH_ARGS, const int zc) {
  const Args<__half, residual_t> P{.X = {X, sX}, .Y = Y, .B = B};
  high_march<1, 0, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#endif
// ------------------------------------------------------------------------------------
// presmoothing from zero: cc[1] D^-1 B on load, step (cc[2], cc[3]) into Y
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_smooth_kernel(const float *B, float *Y, const float *cc, HIGH_ARGS,
                       const int zc) {
  const Args<float> P{.Y = Y, .B = B, .cz = cc[1], .c1 = cc[2], .c2 = cc[3]};
  high_march<2, 1, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_smooth16_kernel(const float *B, __half *Y, const double *sY,
                         const float *cc, HIGH_ARGS, const int zc) {
  const Args<__half> P{
      .Y = {Y, sY}, .B = B, .cz = cc[1], .c1 = cc[2], .c2 = cc[3]};
  high_march<2, 1, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#endif
// ------------------------------------------------------------------------------------
// the first Chebyshev step (cc[0], cc[1]) from X + I XC into Y
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_post_kernel(const float *X, const float *XC, const float *B, float *Y,
                     const float *cc, HIGH_ARGS, const int zc) {
  const Args<float> P{
      .X = X, .Y = Y, .XC = XC, .B = B, .c1 = cc[0], .c2 = cc[1]};
  high_march<2, 3, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_post16_kernel(const __half *X, const double *sX, const float *XC,
                       const float *B, __half *Y, const double *sY,
                       const float *cc, HIGH_ARGS, const int zc) {
  const Args<__half> P{
      .X = {X, sX}, .Y = {Y, sY}, .XC = XC, .B = B, .c1 = cc[0], .c2 = cc[1]};
  high_march<2, 3, 0, 0>(P, coeff, free, inv, n0, n1, n2, nullptr, 0, zc);
}
#endif
// ------------------------------------------------------------------------------------
// Chebyshev step k from X, the last XF (+ I XC: post) into Y; _dot: B . Y
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step_kernel(const float *X, const float *XF, const float *XC,
                     const float *B, float *Y, const float *cc, const int k,
                     HIGH_ARGS, double *red, const int slot, const int zc) {
  step<2, 0, float>(X, XF, XC, B, Y, cc, k, coeff, free, inv, n0, n1, n2, red,
                    slot, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step16_kernel(const __half *X, const double *sX, const __half *XF,
                       const double *sXF, const float *XC, const float *B,
                       __half *Y, const double *sY, const float *cc,
                       const int k, HIGH_ARGS, double *red, const int slot,
                       const int zc) {
  step<2, 0, __half>({X, sX}, {XF, sXF}, XC, B, {Y, sY}, cc, k, coeff, free,
                     inv, n0, n1, n2, red, slot, zc);
}
#endif
// ------------------------------------------------------------------------------------
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step_post_dot_kernel(const float *X, const float *XF, const float *XC,
                              const float *B, float *Y, const float *cc,
                              const int k, HIGH_ARGS, double *red,
                              const int slot, const int zc) {
  step<1, 4, float>(X, XF, XC, B, Y, cc, k, coeff, free, inv, n0, n1, n2, red,
                    slot, zc);
}
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step_dot_kernel(const float *X, const float *XF, const float *XC,
                         const float *B, float *Y, const float *cc, const int k,
                         HIGH_ARGS, double *red, const int slot, const int zc) {
  step<2, 4, float>(X, XF, XC, B, Y, cc, k, coeff, free, inv, n0, n1, n2, red,
                    slot, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step_post_dot16_kernel(const __half *X, const double *sX,
                                const __half *XF, const double *sXF,
                                const float *XC, const float *B, __half *Y,
                                const double *sY, const float *cc, const int k,
                                HIGH_ARGS, double *red, const int slot,
                                const int zc) {
  step<1, 4, __half>({X, sX}, {XF, sXF}, XC, B, {Y, sY}, cc, k, coeff, free,
                     inv, n0, n1, n2, red, slot, zc);
}
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_step_dot16_kernel(const __half *X, const double *sX, const __half *XF,
                           const double *sXF, const float *XC, const float *B,
                           __half *Y, const double *sY, const float *cc,
                           const int k, HIGH_ARGS, double *red, const int slot,
                           const int zc) {
  step<2, 4, __half>({X, sX}, {XF, sXF}, XC, B, {Y, sY}, cc, k, coeff, free,
                     inv, n0, n1, n2, red, slot, zc);
}
#endif
// ------------------------------------------------------------------------------------
// the CG direction pass (`direction_apply`); P1 must not be P
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_direction_apply_kernel(const float *Z, const float *P, float *P1,
                                float *const *X, const float *R, HIGH_ARGS,
                                double *red, const int zc) {
  direction_apply<float>(Z, P, P1, X, R, coeff, free, inv, n0, n1, n2, red, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_direction_apply16_kernel(const __half *Z, const double *sZ,
                                  const __half *P, const double *sP, __half *P1,
                                  const double *sP1, float *const *X,
                                  const float *R, HIGH_ARGS, double *red,
                                  const int zc) {
  direction_apply<__half>({Z, sZ}, {P, sP}, {P1, sP1}, X, R, coeff, free, inv,
                          n0, n1, n2, red, zc);
}
#endif
// ------------------------------------------------------------------------------------
// R -= red[6] A P in place (P unread while 0), red[11] = R . R
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_residual_update_kernel(const float *P, float *R, HIGH_ARGS,
                                double *red, const int zc) {
  Args<float> A{.Y = R, .B = R, .a = (float)red[6]};
  if (A.a != 0.f)
    A.X = P;
  high_march<3, 0, 0, 3>(A, coeff, free, inv, n0, n1, n2, red, 11, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_residual_update16_kernel(const __half *P, const double *sP, float *R,
                                  HIGH_ARGS, double *red, const int zc) {
  const Vec<__half> p(P, sP);
  Args<__half, float> A{.Y = R, .B = R, .a = (float)red[6]};
  if (A.a != 0.f)
    A.X = p;
  high_march<3, 0, 0, 3>(A, coeff, free, inv, n0, n1, n2, red, 11, zc);
}
#endif
// ------------------------------------------------------------------------------------
// Y = B - A X if Y, red = (X . A X over all dofs, B . X, Y . Y)
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_start_kernel(const float *X, const float *B, float *Y, HIGH_ARGS,
                      double *red, const int zc) {
  const Args<float> P{.X = X, .Y = Y, .B = B};
  high_march<1, 0, 0, 1>(P, coeff, free, inv, n0, n1, n2, red, 0, zc);
}
// ------------------------------------------------------------------------------------
// U += C, R -= A C in place, red = (C . A C, R . C, R . R of the new R)
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_start_correction_kernel(const float *C, float *R, float *U, HIGH_ARGS,
                                 double *red, const int zc) {
  const Args<float> P{.X = C, .XP = C, .Y = R, .B = R, .XA = U, .a = 1.f};
  high_march<1, 2, 0, 1>(P, coeff, free, inv, n0, n1, n2, red, 0, zc);
}
#if NDIM == 3
__global__ void __launch_bounds__(BLOCK, BLOCKS)
    high_start_correction16_kernel(const __half *C, const double *sC, float *R,
                                   float *U, HIGH_ARGS, double *red,
                                   const int zc) {
  const Vec<__half> c(C, sC);
  const Args<__half, float> P{
      .X = c, .XP = c, .Y = R, .B = R, .XA = U, .a = 1.f};
  high_march<1, 2, 0, 1>(P, coeff, free, inv, n0, n1, n2, red, 0, zc);
}
#endif
// ------------------------------------------------------------------------------------
// BV = I^T R on the free voxel dofs (VF), _bf16: R in bf16
__global__ void high_restrict_kernel(const float *R, float *BV, const u8 *VF,
                                     LATTICE_ARGS) {
  restrict_voxels(R, BV, VF, n0, n1, n2);
}
#if NDIM == 3
__global__ void high_restrict_bf16_kernel(const bf16 *R, float *BV,
                                          const u8 *VF, LATTICE_ARGS) {
  restrict_voxels(R, BV, VF, n0, n1, n2);
}
#endif
// ------------------------------------------------------------------------------------
// X += I XC on the free dofs, XC on the voxel lattice
__global__ void high_prolong_kernel(const float *XC, float *X, const u8 *free,
                                    LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2), C = voxel_lattice(L);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  float v[NF];
  interpolate(GLL, Vec<float>(XC), C, g, v);
  const unsigned fr = free[n];
#pragma unroll
  for (int f = 0; f < NF; f++)
    if ((fr >> f) & 1u)
      X[f * L.N + n] += v[f];
}
// ------------------------------------------------------------------------------------
// free[n]: the unfixed components where a solid element touches node n
// inv[n]: 1 / the coefficient sum of the elements around node n (0: none)
// inv[N + n] with MASS: the mass sum of the elements around node n
__global__ void high_free_kernel(const coeff_t *coeff, u8 *free, bf16 *inv,
                                 LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  float sum = 0.f;
#ifdef MASS
  long V = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    V *= (L.n[d] - 1) / PDEG;
  const float *mass = mass_of(coeff, V);
  float msum = 0.f;
#endif
#pragma unroll
  for (int b = 0; b < NCORNER; b++) {
    bool in = true;
    long e = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      const int E = (L.n[d] - 1) / PDEG, vertex = g[d] % PDEG == 0;
      const int k = g[d] / PDEG - (vertex ? 1 - cbit(b, d) : 0);
      in = in && (vertex || cbit(b, d) == 0) && k >= 0 && k < E;
      e = e * E + k;
    }
    if (in)
      sum += voxel_coefficient(coeff, e);
#ifdef MASS
    if (in)
      msum += mass[e];
#endif
  }
  const unsigned fixed = free[n] >> 4;
  free[n] = (u8)(fixed << 4 | (sum > 0.f ? ~fixed & ((1u << NF) - 1u) : 0u));
  store(inv + n, sum > 0.f ? 1.f / sum : 0.f);
#ifdef MASS
  store(inv + L.N + n, msum);
#endif
}
}
