// Compile-time configuration (set via -D flags from nonlinear.py):
//   NDIM = 2 | 3
//   NF: components per node
//   LABELS: a byte per voxel, the label of its coefficient
//   DOUBLE: fp64 vectors and arithmetic of the voxel passes (real), else fp32
//   HESSIAN: the second-gradient term kr / 2 |grad grad u|^2 of every voxel,
//     whatever its coefficient, weighed by exp(-DAMPING J) (NF = NDIM)
//   STATE: history values per Gauss point of the law, which every pass reads
//     from the committed `state` (value k of point q of voxel e at
//     state[(k * NPOINT + q) * V + e]) and only the commit pass writes
//   PDEG: a degree-PDEG element per voxel, NP = PDEG + 1 Gauss-Lobatto-Legendre
//     nodes and Gauss points per axis, the law's centre term at the PDEG per
//     axis of the reduced rule; absent: the Q1 voxel, its centre
// Prepended by nonlinear.py: common.cuh, NG = NF * NDIM, KDIAG (the largest
// diagonal entry of the voxel stiffness at rest of a unit coefficient and
// edge), the law's constants and its file, which defines law_stress and
// law_increment of the gradient G = grad u (NF x NDIM, row-major) of a unit
// coefficient (with STATE also of the point's history s, and law_commit, which
// advances s to G), and where it defines LAW_CENTRE law_centre_stress and
// law_centre_increment, a term of the whole voxel at its centre (at the
// points of the reduced rule). With PDEG also the tables of the 1D basis
// (PHI, DPHI, D2PHI, WQ, WR, GLL). A thread per voxel; outputs are added by
// atomics and masked to the free dofs.

#ifdef PDEG
#define NP (PDEG + 1)
#if NDIM == 2
#define NNODE (NP * NP) // nodes of an element
#define NREDUCED (PDEG * PDEG)
#else
#define NNODE (NP * NP * NP)
#define NREDUCED (PDEG * PDEG * PDEG)
#endif
#define NPOINT NNODE                // Gauss points, NP per axis
#define POINT_UNROLL 1              // the Gauss points rolled
#define COLUMNS _Pragma("unroll 1") // over the element's unit columns
#if NDIM == 3
#define NODE_UNROLL 1 // the element's values in local memory
#else
#define NODE_UNROLL
#endif
#else
#define NNODE NCORNER
#define NPOINT NCORNER
#define NREDUCED 1 // the centre
#define POINT_UNROLL
#define COLUMNS
#define NODE_UNROLL
#endif
#define NODE_DOFS (NF * NNODE)

#ifdef PDEG
// the rules of the tables: NP Gauss points, PDEG reduced, the centre
#define GAUSS 0
#define REDUCED 1
#define CENTRE 2

// digit d of index i in base b, axis 0 the most significant
__host__ __device__ constexpr int digit(const int i, const int d, const int b) {
  int r = i;
  for (int e = NDIM - 1; e > d; e--)
    r /= b;
  return r % b;
}

// d N_a / d x_j at point q of rule R of the unit voxel
template <int R>
__device__ __forceinline__ real slope(const int q, const int a, const int j) {
  constexpr int n = R == GAUSS ? NP : R == REDUCED ? PDEG : 1;
  real v = (real)1.;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int k = R * NP * NP + digit(q, d, n) * NP + digit(a, d, NP);
    v *= d == j ? DPHI[k] : PHI[k];
  }
  return v;
}

// d N_a / d x_j at Gauss point q of the unit voxel
__device__ __forceinline__ real dshape(const int q, const int a, const int j) {
  return slope<GAUSS>(q, a, j);
}

// d^2 N_a / d x_j d x_k at Gauss point q of the unit voxel
__device__ __forceinline__ real hshape(const int q, const int a, const int j,
                                       const int k) {
  real v = (real)1.;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const int t = digit(q, d, NP) * NP + digit(a, d, NP);
    const int m = (d == j) + (d == k);
    v *= m == 2 ? D2PHI[t] : m == 1 ? DPHI[t] : PHI[t];
  }
  return v;
}

// the weight of Gauss point q, of reduced point r, times NCORNER
__device__ __forceinline__ real point_weight(const int q) { return WQ[q]; }
__device__ __forceinline__ real reduced_weight(const int r) { return WR[r]; }

__device__ __forceinline__ long voxels(const Lattice &L) {
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= (L.n[d] - 1) / PDEG;
  return ne;
}

// the first node of voxel e
__device__ __forceinline__ long first_node(const Lattice &L, long e) {
  int g[NDIM];
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    const int E = (L.n[d] - 1) / PDEG;
    g[d] = PDEG * (e % E);
    e /= E;
  }
  return L.index(g);
}

// node a of the element of first node n, axis 0 the slowest
__device__ __forceinline__ long node_of(const Lattice &L, const long n,
                                        const int a) {
  long m = n;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    m += digit(a, d, NP) * L.stride(d);
  return m;
}

// the lattice of the voxel corners
__device__ __forceinline__ Lattice corner_lattice(const Lattice &L) {
  Lattice C = L;
  C.N = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    C.n[d] = (L.n[d] - 1) / PDEG + 1;
    C.N *= C.n[d];
  }
  return C;
}

// the element node at corner b
__host__ __device__ constexpr int vertex(const int b) {
  int a = 0;
  for (int d = 0; d < NDIM; d++)
    a = a * NP + PDEG * cbit(b, d);
  return a;
}

// the offset of corner a in the corner lattice C
__device__ __forceinline__ long corner_offset(const Lattice &C, const int a) {
  long m = 0;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    m += cbit(a, d) * C.stride(d);
  return m;
}

// the multilinear function of corner b at node a of the element
__device__ __forceinline__ real corner_value(const int b, const int a) {
  real v = (real)1.;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const real x = GLL[digit(a, d, NP)];
    v *= cbit(b, d) ? x : (real)1. - x;
  }
  return v;
}
#else

// Gauss point b of the unit interval
__host__ __device__ constexpr real gauss(const int b) {
  return b ? (real)0.788675134594812882 : (real)0.211324865405187118;
}

// d N_a / d x_j at Gauss point q of the unit voxel (bits as the corners)
__host__ __device__ constexpr real dshape(const int q, const int a,
                                          const int j) {
  real v = (real)1.;
  for (int d = 0; d < NDIM; d++) {
    const real x = gauss(cbit(q, d));
    v *= d == j ? (cbit(a, d) ? (real)1. : -(real)1.)
                : (cbit(a, d) ? x : (real)1. - x);
  }
  return v;
}

// d^2 N_a / d x_j d x_k at Gauss point q of the unit voxel, zero for j = k
__host__ __device__ constexpr real hshape(const int q, const int a, const int j,
                                          const int k) {
  real v = j == k ? (real)0. : (real)1.;
  for (int d = 0; d < NDIM; d++) {
    const real x = gauss(cbit(q, d));
    v *= d == j || d == k ? (cbit(a, d) ? (real)1. : -(real)1.)
                          : (cbit(a, d) ? x : (real)1. - x);
  }
  return v;
}

__device__ __forceinline__ long voxels(const Lattice &L) {
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= L.n[d] - 1;
  return ne;
}

// the node of corner 0 of voxel e
__device__ __forceinline__ long first_node(const Lattice &L, long e) {
  int g[NDIM];
#pragma unroll
  for (int d = NDIM - 1; d >= 0; d--) {
    g[d] = e % (L.n[d] - 1);
    e /= L.n[d] - 1;
  }
  return L.index(g);
}

__device__ __forceinline__ long node_of(const Lattice &L, const long n,
                                        const int a) {
  long m = n;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    m += cbit(a, d) * L.stride(d);
  return m;
}
#endif

// the node values of a voxel minus those of its first node
__device__ __forceinline__ void gather(const real *U, const Lattice &L,
                                       const long n, real (&u)[NNODE][NF]) {
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++) {
    const long m = node_of(L, n, a);
#pragma unroll
    for (int f = 0; f < NF; f++)
      u[a][f] = U[f * L.N + m] - U[f * L.N + n];
  }
}

// G = grad u at Gauss point q, from the differences u
__device__ __forceinline__ void gradient(const real (&u)[NNODE][NF],
                                         const int q, const real inv_h,
                                         real (&G)[NG]) {
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.;
#pragma unroll NODE_UNROLL
      for (int a = 1; a < NNODE; a++)
        t += u[a][f] * dshape(q, a, j);
      G[f * NDIM + j] = t * inv_h;
    }
}

#ifdef PDEG
// G = grad u at point q of rule R, from the differences u
template <int R>
__device__ __forceinline__ void rule_gradient(const real (&u)[NNODE][NF],
                                              const int q, const real inv_h,
                                              real (&G)[NG]) {
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.;
#pragma unroll NODE_UNROLL
      for (int a = 1; a < NNODE; a++)
        t += u[a][f] * slope<R>(q, a, j);
      G[f * NDIM + j] = t * inv_h;
    }
}

// G = grad u at the centre of the voxel, at reduced point r
__device__ __forceinline__ void
centre_gradient(const real (&u)[NNODE][NF], const real inv_h, real (&G)[NG]) {
  rule_gradient<CENTRE>(u, 0, inv_h, G);
}
__device__ __forceinline__ void reduced_gradient(const real (&u)[NNODE][NF],
                                                 const int r, const real inv_h,
                                                 real (&G)[NG]) {
  rule_gradient<REDUCED>(u, r, inv_h, G);
}
#else
// G = grad u at the centre of the voxel, from the differences u
__device__ __forceinline__ void
centre_gradient(const real (&u)[NNODE][NF], const real inv_h, real (&G)[NG]) {
  const real half = NDIM == 2 ? (real)0.5 : (real)0.25; // the other axes' N_a
#pragma unroll
  for (int f = 0; f < NF; f++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.;
#pragma unroll NODE_UNROLL
      for (int a = 1; a < NNODE; a++)
        t += cbit(a, j) ? u[a][f] : -u[a][f];
      G[f * NDIM + j] = t * half * inv_h;
    }
}
// the reduced rule's one point: the centre, the whole voxel
__device__ __forceinline__ void reduced_gradient(const real (&u)[NNODE][NF],
                                                 const int, const real inv_h,
                                                 real (&G)[NG]) {
  centre_gradient(u, inv_h, G);
}
__host__ __device__ constexpr real point_weight(const int) { return (real)1.; }
__host__ __device__ constexpr int reduced_weight(const int) { return NCORNER; }
#endif

#ifdef STATE
// the committed history s of Gauss point q of the voxel at `history`
__device__ __forceinline__ void load_history(const real *history, const long V,
                                             const int q, real (&s)[STATE]) {
#pragma unroll
  for (int k = 0; k < STATE; k++)
    s[k] = history[(k * NPOINT + q) * V];
}
#define HISTORY_PARAMS , const real *history, const long V
#define HISTORY_OF(e) , state + (e), voxels(L)
#define STATE_PARAM , const real *state
#else
#define HISTORY_PARAMS
#define HISTORY_OF(e)
#define STATE_PARAM
#endif

// f_a += s P grad N_a at Gauss point q
__device__ __forceinline__ void add_forces(const real (&P)[NG], const int q,
                                           const real s, real (&f)[NNODE][NF]) {
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++)
#pragma unroll
    for (int i = 0; i < NF; i++) {
      real t = (real)0.;
#pragma unroll
      for (int j = 0; j < NDIM; j++)
        t += P[i * NDIM + j] * dshape(q, a, j);
      f[a][i] += s * t;
    }
}

#ifdef LAW_CENTRE
#ifdef PDEG
// f_a += s P grad N_a at reduced point r of the unit voxel
__device__ __forceinline__ void add_reduced_forces(const real (&P)[NG],
                                                   const int r, const real s,
                                                   real (&f)[NNODE][NF]) {
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++)
#pragma unroll
    for (int i = 0; i < NF; i++) {
      real t = (real)0.;
#pragma unroll
      for (int j = 0; j < NDIM; j++)
        t += P[i * NDIM + j] * slope<REDUCED>(r, a, j);
      f[a][i] += s * t;
    }
}
#else
// f_a += s P grad N_a at the centre of the unit voxel
__device__ __forceinline__ void
add_centre_forces(const real (&P)[NG], const real s, real (&f)[NNODE][NF]) {
  const real half = NDIM == 2 ? (real)0.5 : (real)0.25; // the other axes' N_a
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++)
#pragma unroll
    for (int i = 0; i < NF; i++) {
      real t = (real)0.;
#pragma unroll
      for (int j = 0; j < NDIM; j++)
        t += cbit(a, j) ? P[i * NDIM + j] : -P[i * NDIM + j];
      f[a][i] += s * half * t;
    }
}
__device__ __forceinline__ void add_reduced_forces(const real (&P)[NG],
                                                   const int, const real s,
                                                   real (&f)[NNODE][NF]) {
  add_centre_forces(P, s, f);
}
#endif
#endif

#ifdef HESSIAN
// grad grad u at Gauss point q of the unit voxel, [i][j * NDIM + k]
__device__ __forceinline__ void hessian(const real (&u)[NNODE][NF], const int q,
                                        real (&H)[NF][NDIM * NDIM]) {
#pragma unroll
  for (int i = 0; i < NF; i++)
#pragma unroll
    for (int jk = 0; jk < NDIM * NDIM; jk++) {
      real t = (real)0.;
#pragma unroll NODE_UNROLL
      for (int a = 1; a < NNODE; a++)
        t += u[a][i] * hshape(q, a, jk / NDIM, jk % NDIM);
      H[i][jk] = t;
    }
}

// f_a += s H : grad grad N_a at Gauss point q of the unit voxel
__device__ __forceinline__ void add_hessian(const real (&H)[NF][NDIM * NDIM],
                                            const int q, const real s,
                                            real (&f)[NNODE][NF]) {
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++)
#pragma unroll
    for (int i = 0; i < NF; i++) {
      real t = (real)0.;
#pragma unroll
      for (int jk = 0; jk < NDIM * NDIM; jk++)
        t += H[i][jk] * hshape(q, a, jk / NDIM, jk % NDIM);
      f[a][i] += s * t;
    }
}

// cof F = J F^-T of F = I + G
__device__ __forceinline__ void cofactor(const real (&G)[NG], real (&Cof)[NG]) {
  real F[NG];
#pragma unroll
  for (int j = 0; j < NG; j++)
    F[j] = G[j] + (j % (NDIM + 1) == 0 ? (real)1. : (real)0.);
#if NDIM == 2
  Cof[0] = F[3];
  Cof[1] = -F[2];
  Cof[2] = -F[1];
  Cof[3] = F[0];
#else
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
      const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      Cof[i * 3 + j] =
          F[i1 * 3 + j1] * F[i2 * 3 + j2] - F[i1 * 3 + j2] * F[i2 * 3 + j1];
    }
#endif
}

// J = det(I + G) and its derivative along dG, cof(F) : dG
__device__ __forceinline__ real jacobian(const real (&G)[NG],
                                         const real (&dG)[NG], real &dJ) {
  real Cof[NG], J = (real)0.;
  cofactor(G, Cof);
  dJ = (real)0.;
#pragma unroll
  for (int j = 0; j < NG; j++)
    dJ += Cof[j] * dG[j];
#pragma unroll
  for (int k = 0; k < NDIM; k++)
    J += (G[k] + (k == 0 ? (real)1. : (real)0.)) * Cof[k];
  return J;
}
#endif

// the forces of a voxel of coefficient c at the differences u into f, its
// energy returned; area = h^(NDIM - 1) / NCORNER (point_weight is relative to
// it), the second-gradient term of kr with HESSIAN
__device__ __forceinline__ real voxel_forces(
    const real (&u)[NNODE][NF], const real c, const real h, const real area,
    const real kr, real (&f)[NNODE][NF] HISTORY_PARAMS) {
  const real inv_h = (real)1. / h;
  real w = (real)0.,
       wh = (real)0.; // the law's per unit coefficient and volume, kr's
#pragma unroll POINT_UNROLL
  for (int q = 0; q < NPOINT; q++) {
    real G[NG], P[NG];
    gradient(u, q, inv_h, G);
#ifdef STATE
    real s[STATE];
    load_history(history, V, q, s);
    w += point_weight(q) * law_stress(G, s, P);
#else
    w += point_weight(q) * law_stress(G, P);
#endif
    add_forces(P, q, c * area * point_weight(q), f);
#ifdef HESSIAN
    real H[NF][NDIM * NDIM], dJ;
    hessian(u, q, H);
    const real damp = kr * area * point_weight(q) * inv_h * inv_h * inv_h *
                      exp(-DAMPING * jacobian(G, G, dJ));
    add_hessian(H, q, damp, f);
    real hh = (real)0.;
#pragma unroll
    for (int i = 0; i < NF; i++)
#pragma unroll
      for (int jk = 0; jk < NDIM * NDIM; jk++)
        hh += H[i][jk] * H[i][jk];
    wh += (real)0.5 * damp * hh;
#endif
  }
#ifdef LAW_CENTRE
  // the law's centre term at the reduced rule (p = 1: the whole voxel at once)
#pragma unroll POINT_UNROLL
  for (int r = 0; r < NREDUCED; r++) {
    real G[NG], P[NG];
    reduced_gradient(u, r, inv_h, G);
    w += reduced_weight(r) * law_centre_stress(G, P);
    add_reduced_forces(P, r, c * area * reduced_weight(r), f);
  }
#endif
  return c * area * h * w + wh;
}

// the forces of the tangent at u along x (differences) into f
__device__ __forceinline__ void
voxel_increment(const real (&u)[NNODE][NF], const real (&x)[NNODE][NF],
                const real c, const real h, const real area, const real kr,
                real (&f)[NNODE][NF] HISTORY_PARAMS) {
  const real inv_h = (real)1. / h;
#pragma unroll POINT_UNROLL
  for (int q = 0; q < NPOINT; q++) {
    real G[NG], dG[NG], dP[NG];
    gradient(u, q, inv_h, G);
    gradient(x, q, inv_h, dG);
#ifdef STATE
    real s[STATE];
    load_history(history, V, q, s);
    law_increment(G, s, dG, dP);
#else
    law_increment(G, dG, dP);
#endif
    add_forces(dP, q, c * area * point_weight(q), f);
#ifdef HESSIAN
    // d(damp H u) = damp H x - DAMPING damp dJ H u
    real H[NF][NDIM * NDIM], dJ;
    const real damp = kr * area * point_weight(q) * inv_h * inv_h * inv_h *
                      exp(-DAMPING * jacobian(G, dG, dJ));
    hessian(x, q, H);
    add_hessian(H, q, damp, f);
    hessian(u, q, H);
    add_hessian(H, q, -DAMPING * damp * dJ, f);
#endif
  }
#ifdef LAW_CENTRE
#pragma unroll POINT_UNROLL
  for (int r = 0; r < NREDUCED; r++) {
    real G[NG], dG[NG], dP[NG];
    reduced_gradient(u, r, inv_h, G);
    reduced_gradient(x, r, inv_h, dG);
    law_centre_increment(G, dG, dP);
    add_reduced_forces(dP, r, c * area * reduced_weight(r), f);
  }
#endif
}

// the forces of the transposed tangent at u along x (differences) into f: the
// law's part is symmetric, the weight's derivative transposed
__device__ __forceinline__ void
voxel_transpose(const real (&u)[NNODE][NF], const real (&x)[NNODE][NF],
                const real c, const real h, const real area, const real kr,
                real (&f)[NNODE][NF] HISTORY_PARAMS) {
  const real inv_h = (real)1. / h;
#pragma unroll POINT_UNROLL
  for (int q = 0; q < NPOINT; q++) {
    real G[NG], dG[NG], dP[NG];
    gradient(u, q, inv_h, G);
    gradient(x, q, inv_h, dG);
#ifdef STATE
    real s[STATE];
    load_history(history, V, q, s);
    law_increment(G, s, dG, dP);
#else
    law_increment(G, dG, dP);
#endif
    add_forces(dP, q, c * area * point_weight(q), f);
#ifdef HESSIAN
    // damp H x, and -DAMPING damp (H u : H x) cof F . grad N_b
    real Hx[NF][NDIM * NDIM], Hu[NF][NDIM * NDIM], Cof[NG], dJ, hh = (real)0.;
    const real damp = kr * area * point_weight(q) * inv_h * inv_h * inv_h *
                      exp(-DAMPING * jacobian(G, G, dJ));
    hessian(x, q, Hx);
    add_hessian(Hx, q, damp, f);
    hessian(u, q, Hu);
#pragma unroll
    for (int i = 0; i < NF; i++)
#pragma unroll
      for (int jk = 0; jk < NDIM * NDIM; jk++)
        hh += Hu[i][jk] * Hx[i][jk];
    cofactor(G, Cof);
    add_forces(Cof, q, -DAMPING * damp * hh * inv_h, f);
#endif
  }
#ifdef LAW_CENTRE
#pragma unroll POINT_UNROLL
  for (int r = 0; r < NREDUCED; r++) {
    real G[NG], dG[NG], dP[NG];
    reduced_gradient(u, r, inv_h, G);
    reduced_gradient(x, r, inv_h, dG);
    law_centre_increment(G, dG, dP);
    add_reduced_forces(dP, r, c * area * reduced_weight(r), f);
  }
#endif
}

// Y += f at the free dofs of the nodes; returns |f|^2 there
__device__ __forceinline__ real scatter(real *Y, const u8 *free,
                                        const Lattice &L, const long n,
                                        const real (&f)[NNODE][NF]) {
  real squares = (real)0.;
#pragma unroll NODE_UNROLL
  for (int a = 0; a < NNODE; a++) {
    const long m = node_of(L, n, a);
    const unsigned bits = free[m];
#pragma unroll
    for (int i = 0; i < NF; i++)
      if ((bits >> i) & 1) {
        atomicAdd(Y + i * L.N + m, f[a][i]);
        squares += f[a][i] * f[a][i];
      }
  }
  return squares;
}

// 3D fp32: 128 registers, two blocks per multiprocessor (232 registers
// unbounded)
#if NDIM == 3 && !defined(DOUBLE)
#define TANGENT_BOUNDS __launch_bounds__(THREADS, 2)
#else
#define TANGENT_BOUNDS
#endif

// the scalars of the tangent CG (`TangentCG`) in its reduction buffer
#define CG_RZ 0       // r . z, from the cycle
#define CG_PQ 1       // p . A p, from the tangent pass
#define CG_RR 2       // r . r
#define CG_QZ 3       // q . z
#define CG_ALPHA 4    //
#define CG_RZ_OLD 5   //
#define CG_NEGATIVE 6 // 1 where p . q <= 0: no step taken

extern "C" {
// ------------------------------------------------------------------------------------
// R += the internal forces of U at the free dofs, red[0] = the energy (inf
// where J <= 0), red[1] = the sum of squares of the voxels' forces at the free
// dofs and of their change by the rounding of U (the scale of the rounding of
// R), through the stiffness at rest or the secant one
__global__ void nonlinear_residual_kernel(const real *U, real *R,
                                          const coeff_t *coeff, const u8 *free,
                                          const real h, const real kr,
                                          LATTICE_ARGS,
                                          double *red STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  double sums[2] = {0.0, 0.0}; // the energy, the squares of the forces
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    real u[NNODE][NF], f[NNODE][NF] = {}, uu = (real)0., dd = (real)0.;
    gather(U, L, n, u);
#pragma unroll NODE_UNROLL
    for (int a = 0; a < NNODE; a++)
#pragma unroll
      for (int i = 0; i < NF; i++) {
        const real v = U[i * L.N + node_of(L, n, a)];
        uu += v * v;
        dd += u[a][i] * u[a][i];
      }
    sums[0] += voxel_forces(u, c, h, area, kr, f HISTORY_OF(e));
    // the stiffness the rounding of U meets: at rest, or the secant |f| / |du|
    const real k = c * KDIAG * area * NCORNER / h; // c h^(NDIM - 2) KDIAG
    const real ff = scatter(R, free, L, n, f);
    const real kk = dd > (real)0. ? fmax(k * k, ff / dd) : k * k;
    sums[1] += (double)ff + (double)(kk * uu);
  }
  grid_sum<2>(sums, red, 0);
}

// ------------------------------------------------------------------------------------
// Y += K_t(U) X at the free dofs, red[slot] = the sum of the voxels' X^T K_t X
// (X . Y for X zero off the free dofs) if red
__global__ void TANGENT_BOUNDS nonlinear_tangent_kernel(
    const real *U, const real *X, real *Y, const coeff_t *coeff, const u8 *free,
    const real h, const real kr, LATTICE_ARGS, double *red,
    const int slot STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  double xy = 0.0;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    real u[NNODE][NF], x[NNODE][NF], f[NNODE][NF] = {};
    gather(U, L, n, u);
    gather(X, L, n, x);
    voxel_increment(u, x, c, h, area, kr, f HISTORY_OF(e));
    real s = (real)0.;
#pragma unroll NODE_UNROLL
    for (int a = 1; a < NNODE; a++)
#pragma unroll
      for (int i = 0; i < NF; i++)
        s += x[a][i] * f[a][i];
    xy += s;
    scatter(Y, free, L, n, f);
  }
  if (red)
    grid_sum<1>(&xy, red, slot);
}

// ------------------------------------------------------------------------------------
// K[e] = the tangent of voxel e at U, (NODE_DOFS, NODE_DOFS), dof NF * node + f
__global__ void nonlinear_element_kernel(const real *U, real *K,
                                         const coeff_t *coeff, const real h,
                                         const real kr,
                                         LATTICE_ARGS STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    const long n = first_node(L, e);
    real u[NNODE][NF];
    gather(U, L, n, u);
    COLUMNS for (int col = 0; col < NODE_DOFS; col++) {
      // the unit column in differences: corner 0 moves all others back
      real x[NNODE][NF], f[NNODE][NF] = {};
      const int b = col / NF, k = col % NF;
#pragma unroll NODE_UNROLL
      for (int a = 0; a < NNODE; a++)
#pragma unroll
        for (int i = 0; i < NF; i++)
          x[a][i] = i != k || a == 0 ? (real)0.
                    : b == 0         ? -(real)1.
                    : a == b         ? (real)1.
                                     : (real)0.;
      if (c != (real)0.)
        voxel_increment(u, x, c, h, area, kr, f HISTORY_OF(e));
#pragma unroll NODE_UNROLL
      for (int a = 0; a < NNODE; a++)
#pragma unroll
        for (int i = 0; i < NF; i++)
          K[(e * NODE_DOFS + NF * a + i) * NODE_DOFS + col] = f[a][i];
    }
  }
}
// ------------------------------------------------------------------------------------
// Y += K_t(U)^T X at the free dofs
__global__ void TANGENT_BOUNDS nonlinear_transpose_kernel(
    const real *U, const real *X, real *Y, const coeff_t *coeff, const u8 *free,
    const real h, const real kr, LATTICE_ARGS STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    real u[NNODE][NF], x[NNODE][NF], f[NNODE][NF] = {};
    gather(U, L, n, u);
    gather(X, L, n, x);
    voxel_transpose(u, x, c, h, area, kr, f HISTORY_OF(e));
    scatter(Y, free, L, n, f);
  }
}

// ------------------------------------------------------------------------------------
#ifdef PDEG
// S += I^T K_t(U) I of every voxel between the free dofs of its corners (its
// transpose with transpose), fp32 into the full stencil of the voxel corners
// (tangent.cu), I the multilinear interpolation of the corners at the free
// dofs of the nodes (free at a corner: at its vertex node); row corner a,
// column corner b at the entry of b - a
__global__ void nonlinear_stencil_kernel(const real *U, float *S,
                                         const coeff_t *coeff, const u8 *free,
                                         const real h, const real kr,
                                         LATTICE_ARGS,
                                         const int transpose STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2), C = corner_lattice(L);
  const real area = pow(h, NDIM - 1) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    int g[NDIM];
    L.coords(n, g);
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      g[d] /= PDEG;
    const long nc = C.index(g); // its first corner
    real u[NNODE][NF];
    gather(U, L, n, u);
#pragma unroll 1
    for (int col = 0; col < NEDOF; col++) {
      // I of the unit column of corner b, in differences
      const int b = col / NF, k = col % NF;
      if (!((free[node_of(L, n, vertex(b))] >> k) & 1))
        continue;
      real x[NNODE][NF], f[NNODE][NF] = {};
      const real x0 = (free[n] >> k) & 1 ? corner_value(b, 0) : (real)0.;
#pragma unroll NODE_UNROLL
      for (int a = 0; a < NNODE; a++)
#pragma unroll
        for (int i = 0; i < NF; i++)
          x[a][i] = i != k ? (real)0.
                    : (free[node_of(L, n, a)] >> k) & 1
                        ? corner_value(b, a) - x0
                        : -x0;
      voxel_increment(u, x, c, h, area, kr, f HISTORY_OF(e));
#pragma unroll 1
      for (int a = 0; a < NCORNER; a++) {
        // I^T of the forces at the free dofs, into corner a's rows
        const unsigned bits = free[node_of(L, n, vertex(a))];
        int j = 0; // the entry of b - a, or of a - b transposed
#pragma unroll
        for (int d = 0; d < NDIM; d++)
          j = 3 * j + 1 + (transpose ? 1 : -1) * (cbit(a, d) - cbit(b, d));
#pragma unroll
        for (int i = 0; i < NF; i++) {
          if (!((bits >> i) & 1))
            continue;
          real t = (real)0.;
#pragma unroll NODE_UNROLL
          for (int m = 0; m < NNODE; m++)
            if ((free[node_of(L, n, m)] >> i) & 1)
              t += corner_value(a, m) * f[m][i];
          const long na = nc + corner_offset(C, a),
                     nb = nc + corner_offset(C, b);
          const long at = transpose ? block_entry(j, k, i, nb, C.N)
                                    : block_entry(j, i, k, na, C.N);
          atomicAdd(S + at, (float)t);
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------
// D += the NF x NF diagonal blocks of the tangent of every voxel at U between
// free dofs (transposed with transpose), block (i, k) of node n at
// D[(i * NF + k) * N + n]
__global__ void nonlinear_diagonal_kernel(const real *U, float *D,
                                          const coeff_t *coeff, const u8 *free,
                                          const real h, const real kr,
                                          LATTICE_ARGS,
                                          const int transpose STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    real u[NNODE][NF];
    gather(U, L, n, u);
#pragma unroll 1
    for (int col = 0; col < NODE_DOFS; col++) {
      // the unit column in differences: node 0 moves all others back
      const int b = col / NF, k = col % NF;
      const long nb = node_of(L, n, b);
      const unsigned bits = free[nb];
      if (!((bits >> k) & 1))
        continue;
      real x[NNODE][NF], f[NNODE][NF] = {};
#pragma unroll NODE_UNROLL
      for (int a = 0; a < NNODE; a++)
#pragma unroll
        for (int i = 0; i < NF; i++)
          x[a][i] = i != k || a == 0 ? (real)0.
                    : b == 0         ? -(real)1.
                    : a == b         ? (real)1.
                                     : (real)0.;
      voxel_increment(u, x, c, h, area, kr, f HISTORY_OF(e));
#pragma unroll
      for (int i = 0; i < NF; i++)
        if ((bits >> i) & 1)
          atomicAdd(D + (transpose ? k * NF + i : i * NF + k) * L.N + nb,
                    (float)f[b][i]);
    }
  }
}
#else
// S += the tangent of every voxel at U between free dofs (its transpose with
// transpose), fp32 into a full stencil (tangent.cu): row corner a, column
// corner b at the entry of b - a
__global__ void nonlinear_stencil_kernel(const real *U, float *S,
                                         const coeff_t *coeff, const u8 *free,
                                         const real h, const real kr,
                                         LATTICE_ARGS,
                                         const int transpose STATE_PARAM) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, NDIM - 1) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const real c = voxel_coefficient(coeff, e);
    if (c == (real)0.)
      continue;
    const long n = first_node(L, e);
    real u[NNODE][NF];
    gather(U, L, n, u);
    for (int col = 0; col < NODE_DOFS; col++) {
      // the unit column in differences: corner 0 moves all others back
      real x[NNODE][NF], f[NNODE][NF] = {};
      const int b = col / NF, k = col % NF;
#pragma unroll
      for (int a = 0; a < NNODE; a++)
#pragma unroll
        for (int i = 0; i < NF; i++)
          x[a][i] = i != k || a == 0 ? (real)0.
                    : b == 0         ? -(real)1.
                    : a == b         ? (real)1.
                                     : (real)0.;
      voxel_increment(u, x, c, h, area, kr, f HISTORY_OF(e));
      const long nb = node_of(L, n, b);
      if (!((free[nb] >> k) & 1))
        continue;
#pragma unroll
      for (int a = 0; a < NNODE; a++) {
        const long na = node_of(L, n, a);
        const unsigned bits = free[na];
        int j = 0; // the entry of b - a, or of a - b transposed
#pragma unroll
        for (int d = 0; d < NDIM; d++)
          j = 3 * j + 1 + (transpose ? 1 : -1) * (cbit(a, d) - cbit(b, d));
#pragma unroll
        for (int i = 0; i < NF; i++)
          if ((bits >> i) & 1) {
            const long at = transpose ? block_entry(j, k, i, nb, L.N)
                                      : block_entry(j, i, k, na, L.N);
            atomicAdd(S + at, (float)f[a][i]);
          }
      }
    }
  }
}
#endif

#ifndef STATE
// ------------------------------------------------------------------------------------
// out[e] = -L . dR/dc_e at U: the forces of the law of voxel e at a unit
// coefficient against L (the vector-Jacobian product of the adjoint L)
__global__ void nonlinear_vjp_kernel(const real *U, const real *Lam, real *out,
                                     const real h, LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const real area = pow(h, (real)(NDIM - 1)) / NCORNER;
  GRID_LOOP(e, voxels(L)) {
    const long n = first_node(L, e);
    real u[NNODE][NF], l[NNODE][NF], f[NNODE][NF] = {};
    gather(U, L, n, u);
    gather(Lam, L, n, l);
    voxel_forces(u, (real)1, h, area, (real)0, f);
    real s = 0;
#pragma unroll NODE_UNROLL
    for (int a = 1; a < NNODE; a++)
#pragma unroll
      for (int i = 0; i < NF; i++)
        s += l[a][i] * f[a][i];
    out[e] = -s;
  }
}
// ------------------------------------------------------------------------------------
// G[j V + e] = grad u at the centre of voxel e, j = f NDIM + axis
__global__ void nonlinear_gradient_kernel(const real *U, real *G, const real h,
                                          LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long ne = voxels(L);
  GRID_LOOP(e, ne) {
    real u[NNODE][NF], g[NG];
    gather(U, L, first_node(L, e), u);
    centre_gradient(u, (real)1. / h, g);
#pragma unroll
    for (int j = 0; j < NG; j++)
      G[j * ne + e] = g[j];
  }
}
// ------------------------------------------------------------------------------------
// P[j V + e] = c_e P(grad u) of the law at the centre of voxel e, NaN where
// the voxel inverts
__global__ void nonlinear_flux_kernel(const real *U, real *P,
                                      const coeff_t *coeff, const real h,
                                      LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long ne = voxels(L);
  GRID_LOOP(e, ne) {
    real u[NNODE][NF], g[NG], s[NG];
    gather(U, L, first_node(L, e), u);
    centre_gradient(u, (real)1. / h, g);
    const real w = law_stress(g, s);
    const real c = voxel_coefficient(coeff, e);
#pragma unroll
    for (int j = 0; j < NG; j++)
      P[j * ne + e] = isinf(w) ? (real)__int_as_float(0x7fc00000) : c * s[j];
  }
}
#else
// ------------------------------------------------------------------------------------
// the history of every Gauss point of the solid voxels advanced to U by the
// law (law_commit), in place
__global__ void nonlinear_commit_kernel(const real *U, real *state,
                                        const coeff_t *coeff, const real h,
                                        LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long V = voxels(L);
  GRID_LOOP(e, V) {
    if (voxel_coefficient(coeff, e) == (real)0.)
      continue;
    real u[NNODE][NF];
    gather(U, L, first_node(L, e), u);
#pragma unroll POINT_UNROLL
    for (int q = 0; q < NPOINT; q++) {
      real G[NG], s[STATE];
      gradient(u, q, (real)1. / h, G);
      load_history(state + e, V, q, s);
      law_commit(G, s);
#pragma unroll
      for (int k = 0; k < STATE; k++)
        state[(k * NPOINT + q) * V + e] = s[k];
    }
  }
}
#endif

// ------------------------------------------------------------------------------------
// p = z + beta p with beta = -alpha q . z / rz_old (flexible), q = 0
__global__ void cg_direction_kernel(const float *Z, float *P, float *Q,
                                    const long n, const double *red) {
  const float beta = -red[CG_ALPHA] * red[CG_QZ] / red[CG_RZ_OLD];
  GRID_LOOP(k, n) {
    P[k] = Z[k] + beta * P[k];
    Q[k] = 0.f;
  }
}

// ------------------------------------------------------------------------------------
// alpha = rz / p . q: x += alpha p, r -= alpha q, red[CG_RR] = r . r; no step
// where p . q <= 0 (red[CG_NEGATIVE] = 1)
__global__ void cg_step_kernel(const float *P, const float *Q, float *X,
                               float *R, const long n, double *red) {
  const double pq = red[CG_PQ];
  const float alpha = pq > 0.0 ? red[CG_RZ] / pq : 0.f;
  float sum = 0.f;
  GRID_LOOP(k, n) {
    const float r = R[k] - alpha * Q[k];
    X[k] += alpha * P[k];
    R[k] = r;
    sum += r * r;
  }
  const double v = sum;
  if (grid_sum<1>(&v, red, CG_RR) && threadIdx.x == 0) {
    red[CG_ALPHA] = alpha;
    red[CG_RZ_OLD] = red[CG_RZ];
    red[CG_NEGATIVE] = pq > 0.0 ? 0.0 : 1.0;
  }
}

// ------------------------------------------------------------------------------------
// red[slot] = a . b
__global__ void nonlinear_dot_kernel(const float *A, const float *B,
                                     const long n, double *red,
                                     const int slot) {
  float sum = 0.f;
  GRID_LOOP(k, n) { sum += A[k] * B[k]; }
  const double v = sum;
  grid_sum<1>(&v, red, slot);
}
}
