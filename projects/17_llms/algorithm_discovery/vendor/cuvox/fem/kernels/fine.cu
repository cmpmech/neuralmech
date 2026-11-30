// Compile-time configuration (set via -D flags from multigrid.py):
//   MARCH_Y, the warps of a march block
//   LABELS: a byte per voxel, the label of its coefficient
//   MATERIALS: with LABELS, the number of materials (`material_of`)
//   ROBIN: the Robin term of every node (robin_of)
//   MASS: the voxel mass term m M (mass_of)
// Prepended by multigrid.py:
//   KE, KH: the voxel stiffness, and the same in the Walsh basis of the corners
//   KDIAG, its largest diagonal entry
//   with MATERIALS: KE and KH of every material in turn, KDIAGS per material
//   MW, MDIAG with MASS: the voxel mass in the Walsh basis (diagonal), its
//   diagonal entry

// the node diagonal: bf16 rounded up in 3D (the bound holds), fp32 in 2D
#if NDIM == 3
typedef bf16 diag_t;
__device__ __forceinline__ diag_t to_diag(const float v) {
  return __float2bfloat16_ru(v);
}
#else
typedef float diag_t;
__device__ __forceinline__ diag_t to_diag(const float v) { return v; }
#endif

// ----------------------------------- voxel operator
#define NHALF (NCORNER / 2) // corners of a voxel on one node plane

// v = H v per component over the corners of a node plane
__device__ __forceinline__ void walsh_in(float (&v)[NHALF][NF]) {
#pragma unroll
  for (int b = 1; b < NHALF; b *= 2)
#pragma unroll
    for (int s = 0; s < NHALF; s++)
      if (!(s & b))
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const float p = v[s][f], q = v[s | b][f];
          v[s][f] = p + q;
          v[s | b][f] = p - q;
        }
}

// --------------------------------------- march
// a thread's node column and the voxel with corner 0 at its node, S steps
template <int S> struct March {
  Lattice L;
  int bz, gx, gy, nx, tx, ty;
  bool in, vin; // node in the lattice, voxel in the grid
  long column, plane, vcolumn, vplane;
  __device__ March(const Lattice &L_)
      : L(L_), tx(threadIdx.x), ty(threadIdx.y) {
    nx = L.n[NDIM - 1];
    const int bxs = (nx + 31 - 2 * S) / (32 - 2 * S);
#if NDIM == 3
    const int bys = (L.n[1] + MARCH_Y - 2 * S - 1) / (MARCH_Y - 2 * S);
    const int bx = blockIdx.x % bxs, by = blockIdx.x / bxs % bys;
    bz = blockIdx.x / bxs / bys;
    gx = bx * (32 - 2 * S) + tx - S;
    gy = by * (MARCH_Y - 2 * S) + ty - S;
    in = gx >= 0 && gx < nx && gy >= 0 && gy < L.n[1];
    vin = gx >= 0 && gx < nx - 1 && gy >= 0 && gy < L.n[1] - 1;
    plane = (long)L.n[1] * nx;
    vplane = (long)(L.n[1] - 1) * (nx - 1);
    column = in ? (long)gy * nx + gx : 0;
    vcolumn = vin ? (long)gy * (nx - 1) + gx : 0;
#else
    const int bxs_y = (bxs + MARCH_Y - 1) / MARCH_Y;
    bz = blockIdx.x / bxs_y;
    gx = ((blockIdx.x % bxs_y) * MARCH_Y + ty) * (32 - 2 * S) + tx - S;
    gy = 0;
    in = gx >= 0 && gx < nx;
    vin = gx >= 0 && gx < nx - 1;
    plane = nx;
    vplane = nx - 1;
    column = in ? gx : 0;
    vcolumn = vin ? gx : 0;
#endif
  }
  // the node is in the lattice and its level l is complete in the block
  __device__ __forceinline__ bool level(const int l) const {
#if NDIM == 3
    return in && tx >= l && tx <= 31 - l && ty >= l && ty <= MARCH_Y - 1 - l;
#else
    return in && tx >= l && tx <= 31 - l;
#endif
  }
  __device__ __forceinline__ bool inside(const int t) const {
    return in && t >= 0 && t < L.n[0];
  }
  // node values of plane t, zero outside the lattice
  template <typename T>
  __device__ __forceinline__ void load(const Vec<T> &X, const int t,
                                       float (&v)[NF]) const {
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = inside(t) ? X[f * L.N + t * plane + column] : 0.f;
  }
  // the first smoothing step from zero, c D^-1 B on the free dofs, at plane t
  __device__ __forceinline__ void load_zero(const float *B, const u8 *free,
                                            const diag_t *diag, const float c,
                                            const int t, float (&v)[NF]) const {
    const long n = t * plane + column;
    const unsigned fr = inside(t) ? free[n] : 0u;
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = (fr >> f) & 1u ? c * B[f * L.N + n] / ::load(diag + n) : 0.f;
  }
#ifdef MASS
  // the mass of voxel layer t at the thread's voxel, zero beyond the grid
  __device__ __forceinline__ float mass(const int t,
                                        const coeff_t *coeff) const {
    const long V = (long)(L.n[0] - 1) * vplane;
    return vin && t >= 0 && t < L.n[0] - 1
               ? mass_of(coeff, V)[t * vplane + vcolumn]
               : 0.f;
  }
#endif
  // what voxel layer t stores at the thread's voxel (`coefficient_of`)
  __device__ __forceinline__ stored_t stored(const int t,
                                             const coeff_t *coeff) const {
    return vin && t >= 0 && t < L.n[0] - 1 ? coeff[t * vplane + vcolumn]
                                           : OUTSIDE;
  }
};

// the coefficient of voxel layer t + 1 into c, a label s read a layer earlier
template <typename M_t>
__device__ __forceinline__ void
coefficient_ahead(const M_t &M, const coeff_t *coeff, const int t, float &c,
                  stored_t &s) {
#ifdef LABELS
  c = coefficient_of(coeff, s);
  s = M.stored(t + 2, coeff);
#else
  c = M.stored(t + 1, coeff);
#endif
}

// the same with the material k of that voxel
template <typename M_t>
__device__ __forceinline__ void
coefficient_ahead(const M_t &M, const coeff_t *coeff, const int t, float &c,
                  int &k, stored_t &s) {
#ifdef LABELS
  k = material_of(coeff, s);
#endif
  coefficient_ahead(M, coeff, t, c, s);
}

// the node values of a plane at the lower corners of the thread's voxel
__device__ __forceinline__ void plane_corners(const float (&v)[NF],
                                              float (&q)[NHALF][NF],
                                              float (*sx)[32][NF]) {
#if NDIM == 3
  const int tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
  for (int f = 0; f < NF; f++)
    sx[ty][tx][f] = v[f];
  __syncthreads();
#pragma unroll
  for (int f = 0; f < NF; f++) {
    q[0][f] = v[f];
    q[1][f] = __shfl_down_sync(0xffffffffu, v[f], 1);
    q[2][f] = ty + 1 < MARCH_Y ? sx[ty + 1][tx][f] : 0.f;
    q[3][f] = __shfl_down_sync(0xffffffffu, q[2][f], 1);
  }
#else
#pragma unroll
  for (int f = 0; f < NF; f++) {
    q[0][f] = v[f];
    q[1][f] = __shfl_down_sync(0xffffffffu, v[f], 1);
  }
#endif
}

// the sum at the thread's node of the corner values o of the voxels around it
__device__ __forceinline__ void node_sum(const float (&o)[NHALF][NF],
                                         float (&s)[NF], float (*se)[32][NF]) {
#pragma unroll
  for (int f = 0; f < NF; f++)
    s[f] = o[0][f] + __shfl_up_sync(0xffffffffu, o[1][f], 1);
#if NDIM == 3
  const int tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
  for (int f = 0; f < NF; f++)
    se[ty][tx][f] = o[2][f] + __shfl_up_sync(0xffffffffu, o[3][f], 1);
  __syncthreads();
  if (ty > 0)
#pragma unroll
    for (int f = 0; f < NF; f++)
      s[f] += se[ty - 1][tx][f];
#endif
}

// one level of a march, in differences from u_0
struct Stage {
  float ref[NF];            // u_0, at the node below the voxel layer
  float lower[NHALF][NF];   // the lower plane's corners - u_0, transformed
  float pending[NHALF][NF]; // the upper-plane part of the last layer
};

// a stage from the lower plane's corners q; its barrier ends the reads of sx
__device__ __forceinline__ void stage_start(Stage &st,
                                            const float (&q)[NHALF][NF]) {
#if NDIM == 3
  __syncthreads();
#endif
#pragma unroll
  for (int f = 0; f < NF; f++)
    st.ref[f] = q[0][f];
#pragma unroll
  for (int a = 0; a < NHALF; a++)
#pragma unroll
    for (int f = 0; f < NF; f++) {
      st.lower[a][f] = q[a][f] - st.ref[f];
      st.pending[a][f] = 0.f;
    }
  walsh_in(st.lower);
}

// the corners u (Walsh basis) of the layer up to the plane q, up its transform
__device__ __forceinline__ void layer_corners(const Stage &st,
                                              const float (&q)[NHALF][NF],
                                              float (&up)[NHALF][NF],
                                              float (&u)[NCORNER][NF]) {
#pragma unroll
  for (int a = 0; a < NHALF; a++)
#pragma unroll
    for (int f = 0; f < NF; f++)
      up[a][f] = q[a][f] - st.ref[f];
  walsh_in(up);
#pragma unroll
  for (int a = 0; a < NHALF; a++)
#pragma unroll
    for (int f = 0; f < NF; f++) {
      u[a][f] = st.lower[a][f] + up[a][f];
      u[NHALF + a][f] = st.lower[a][f] - up[a][f];
    }
}

// the layer's corner results o to the node sum s; the upper plane the lower one
__device__ __forceinline__ void
layer_end(Stage &st, const float (&q)[NHALF][NF], float (&up)[NHALF][NF],
          float (&o)[NHALF][NF], float (&s)[NF], float (*se)[32][NF]) {
  walsh_in(o);
  node_sum(o, s, se);
#pragma unroll
  for (int f = 0; f < NF; f++) {
    up[0][f] -= NHALF * (q[0][f] - st.ref[f]); // relative to the new u_0
    st.ref[f] = q[0][f];
  }
#pragma unroll
  for (int a = 0; a < NHALF; a++)
#pragma unroll
    for (int f = 0; f < NF; f++)
      st.lower[a][f] = up[a][f];
}

// the voxel layer up to the plane of corners q: A x at the lower node into s
__device__ __forceinline__ void layer(Stage &st, const float (&q)[NHALF][NF],
                                      const float c, const int mat MASS_ARG(const float m),
                                      float (&s)[NF], float (*se)[32][NF]) {
  float up[NHALF][NF], u[NCORNER][NF], o[NHALF][NF];
  layer_corners(st, q, up, u);
#ifdef MATERIALS
  // KH u of the voxel's material, a branch per material with its entries folded
  float ku[NCORNER][NF] = {};
#pragma unroll
  for (int l = 0; l < NMAT; l++)
    if (mat == l)
#pragma unroll
      for (int i = 0; i < NCORNER; i++)
#pragma unroll
        for (int f = 0; f < NF; f++)
#pragma unroll
          for (int k = 0; k < NCORNER; k++)
#pragma unroll
            for (int r = 0; r < NF; r++) {
              const float w =
                  KH[(l * NEDOF + NF * i + f) * NEDOF + NF * k + r];
              if (w != 0.f)
                ku[i][f] += w * u[k][r];
            }
#endif
#pragma unroll
  for (int a = 0; a < NHALF; a++)
#pragma unroll
    for (int f = 0; f < NF; f++) {
      float t[2] = {0.f, 0.f}; // coefficients a and NHALF + a of KH u
#ifdef MATERIALS
      t[0] = ku[a][f];
      t[1] = ku[NHALF + a][f];
#else
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int k = 0; k < NCORNER; k++)
#pragma unroll
          for (int r = 0; r < NF; r++) {
            const float w = KH[(NF * (h * NHALF + a) + f) * NEDOF + NF * k + r];
            if (w != 0.f)
              t[h] += w * u[k][r];
          }
#endif
#ifdef MASS
#pragma unroll
      for (int h = 0; h < 2; h++) { // m M u on u plus the u_0 taken out
        const int i = h * NHALF + a;
        t[h] = c * t[h] +
               m * MW[i] * (u[i][f] + (i == 0 ? NCORNER * st.ref[f] : 0.f));
      }
      o[a][f] = st.pending[a][f] + t[0] + t[1];
      st.pending[a][f] = t[0] - t[1];
#else
      o[a][f] = st.pending[a][f] + c * (t[0] + t[1]);
      st.pending[a][f] = c * (t[0] - t[1]);
#endif
    }
  layer_end(st, q, up, o, s, se);
}

#ifdef ROBIN
// s += the Robin term of node n
__device__ __forceinline__ void robin_add(const u8 *free, const long N,
                                          const long n, const float (&x)[NF],
                                          float (&s)[NF]) {
  const float *r = robin_of(free, N);
#pragma unroll
  for (int f = 0; f < NF; f++)
    s[f] += r[f * N + n] * x[f];
}
#endif

// MODE 0: A x
// MODE 1: b - A x
// MODE 2: x + c1 (x - xp) + c2 D^-1 (b - A x)
// MODE 3: b - c1 A x
template <int MODE>
__device__ __forceinline__ float
update(const float x, const float xp, const float b, const float ax,
       const float diag, const float c1, const float c2) {
  if (MODE == 0)
    return ax;
  if (MODE == 1)
    return b - ax;
  if (MODE == 3)
    return b - c1 * ax;
  return x + c1 * (x - xp) + c2 * (b - ax) / diag;
}

#if NDIM == 3
#define MARCH_SHARED                                                           \
  __shared__ float sx[MARCH_Y][32][NF];                                        \
  __shared__ float se[MARCH_Y][32][NF];
#else
#define MARCH_SHARED                                                           \
  float (*sx)[32][NF] = nullptr;                                               \
  float (*se)[32][NF] = nullptr;
#endif

// a sweep of MODE 0, 1 or 3 (with a) into Y if Y; Y may be B
// START 0: X (null: zero)
// START 2: X + c0 XP (XP null: X) as XO stores it; into XO, XA += a XP
// RED 0: red[slot] = X . Y if red
// RED 1: (X . A X over all dofs, B . X, Y . Y)
// RED 2: (X . Y, B . Y, Y . Y, Z . Y), Z the raw X
// RED 3: Y . Y
template <int MODE, int START = 0, int RED = 0, typename T = float>
__device__ __forceinline__ void
march_sweep(const Vec<T> X, const Vec<T> XP, const float *B, float *Y,
            const float c0, const coeff_t *coeff, const u8 *free, LATTICE_ARGS,
            double *red, const int slot, const int zc,
            const Vec<T> XO = Vec<T>(), float *XA = nullptr,
            const float a = 0.f) {
  MARCH_SHARED
  const March<1> M(lattice(n0, n1, n2));
  const int z0 = M.bz * zc, z1 = min(z0 + zc, M.L.n[0]);
  // the raw X and XP of the planes t, t + 1 and t + 2 (RED 2: Z . Y, XA)
  constexpr bool RAW = RED == 2;
  float raw[3][2][NF] = {};
  auto plane = [&](const int t, float (&v)[NF], float (&r)[2][NF]) {
    if (X.p)
      M.load(X, t, v);
    else
#pragma unroll
      for (int f = 0; f < NF; f++)
        v[f] = 0.f;
    if (RAW)
#pragma unroll
      for (int f = 0; f < NF; f++)
        r[0][f] = v[f];
    if (START == 2 && XP.p && (c0 != 0.f || (RAW && a != 0.f))) {
      float p[NF];
      M.load(XP, t, p); // not read with c0 = a = 0
#pragma unroll
      for (int f = 0; f < NF; f++) {
        v[f] += c0 * p[f];
        if (RAW)
          r[1][f] = p[f];
      }
    }
    if (START == 2 && XO.p) // as XO stores it: A applies to the stored input
#pragma unroll
      for (int f = 0; f < NF; f++)
        v[f] = XO.round(v[f]);
  };
  Stage st;
  float v[NF], next[NF], q[NHALF][NF]; // loads run a plane ahead
  plane(z0 - 1, v, raw[1]);
  plane_corners(v, q, sx);
  stage_start(st, q);
  plane(z0, next, raw[2]);
  float cnext = coefficient_of(coeff, M.stored(z0 - 1, coeff));
#ifdef MATERIALS
  int knext = material_of(coeff, M.stored(z0 - 1, coeff));
#endif
  stored_t ahead = M.stored(z0, coeff);         // `coefficient_ahead`
#ifdef MASS
  float mnext = M.mass(z0 - 1, coeff);
#endif
  float dot = 0.f, e[4] = {0.f, 0.f, 0.f, 0.f}; // a column's sums: fp64 is slow
  for (int t = z0 - 1; t < z1; t++) {
    const float c = cnext;
#ifdef MATERIALS
    const int k = knext;
#else
    constexpr int k = 0;
#endif
#ifdef MASS
    const float m = mnext;
#endif
#pragma unroll
    for (int f = 0; f < NF; f++) {
      v[f] = next[f];
      if (RAW)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          raw[0][h][f] = raw[1][h][f];
          raw[1][h][f] = raw[2][h][f];
        }
    }
    plane(t + 2, next, raw[2]);
#ifdef MATERIALS
    coefficient_ahead(M, coeff, t, cnext, knext, ahead);
#else
    coefficient_ahead(M, coeff, t, cnext, ahead);
#endif
#ifdef MASS
    mnext = M.mass(t + 1, coeff);
#endif
    const bool out = t >= z0 && M.level(1);
    const long n = t * M.plane + M.column;
    float b[NF] = {};
    unsigned fr = 0;
    if (out) {
      fr = free[n];
#pragma unroll
      for (int f = 0; f < NF; f++)
        b[f] = MODE == 0 && RED != 2 ? 0.f : B[f * M.L.N + n];
    }
    float x[NF], s[NF] = {};
    plane_corners(v, q, sx);
#pragma unroll
    for (int f = 0; f < NF; f++)
      x[f] = st.ref[f];
    layer(st, q, c, k MASS_ARG(m), s, se);
#ifdef ROBIN
    if (out)
      robin_add(free, M.L.N, n, x, s);
#endif
    if (out)
#pragma unroll
      for (int f = 0; f < NF; f++) {
        float y = update<MODE>(x[f], 0.f, b[f], s[f], 0.f, a, 0.f);
        y = (fr >> f) & 1u ? y : 0.f;
        if (Y)
          Y[f * M.L.N + n] = y;
        if (START == 2 && XO.p)
          XO.put(f * M.L.N + n, x[f]);
        if (START == 2 && XA && a != 0.f)
          XA[f * M.L.N + n] += a * (RAW ? raw[0][1][f] : XP[f * M.L.N + n]);
        if (RED == 1) {
          e[0] += x[f] * s[f];
          e[1] += b[f] * x[f];
          e[2] += y * y;
        } else if (RED == 2) {
          e[0] += x[f] * y;
          e[1] += b[f] * y;
          e[2] += y * y;
          e[3] += raw[0][0][f] * y;
        } else if (red)
          dot += RED == 3 ? y * y : x[f] * y;
      }
  }
  double sums[4] = {e[0], e[1], e[2], e[3]}, d = dot;
  if (RED == 1)
    grid_sum<3>(sums, red, slot);
  else if (RED == 2)
    grid_sum<4>(sums, red, slot);
  else if (red)
    grid_sum<1>(&d, red, slot);
}

// two steps a pass, level 2 a plane behind level 1; cc: (c1, c2) per step
// START 0: level 1 a Chebyshev step from X; 1: the first two from zero
// MODE2 2: level 2 the step after level 1; 1: the residual of level 1
// Y1 = level 1 if Y1, Y2 = level 2, red[slot] = B . Y2 if red
template <int START, int MODE2, typename T = float, typename T2 = float>
__device__ __forceinline__ void
march_pair(const Vec<T> X, const float *B, const Vec<T> Y1, const Vec<T2> Y2,
           const float *cc, const coeff_t *coeff, const u8 *free,
           const diag_t *diag, LATTICE_ARGS, double *red, const int slot,
           const int zc) {
  MARCH_SHARED
  const March<2> M(lattice(n0, n1, n2));
  const int z0 = M.bz * zc, z1 = min(z0 + zc, M.L.n[0]);
  const float *c1 = START == 1 ? cc + 2 : cc; // (c1, c2) of level 1
  auto plane = [&](const int t, float (&v)[NF]) {
    if (START == 1)
      M.load_zero(B, free, diag, cc[1], t, v);
    else
      M.load(X, t, v);
  };
  Stage st1, st2;
  float v[NF], next[NF], q[NHALF][NF]; // loads run a plane ahead
  plane(z0 - 2, v);
  plane_corners(v, q, sx);
  stage_start(st1, q);
  plane(z0 - 1, next);
  float cnext = coefficient_of(coeff, M.stored(z0 - 2, coeff));
#ifdef MATERIALS
  int knext = material_of(coeff, M.stored(z0 - 2, coeff)), kh = 0;
#else
  constexpr int kh = 0;
#endif
  stored_t ahead = M.stored(z0 - 1, coeff); // `coefficient_ahead`
#ifdef MASS
  float mnext = M.mass(z0 - 2, coeff), mh = 0.f;
#endif
  float xh[NF] = {}, bh[NF] = {}, ch = 0.f, dh = 0.f;
  unsigned frh = 0;
  float dot = 0.f; // a column's sum: fp64 is slow
  for (int t = z0 - 2; t <= z1; t++) {
    // level 1: voxel layer t completes node plane t
    const float c = cnext;
#ifdef MATERIALS
    const int k = knext;
#else
    constexpr int k = 0;
#endif
#ifdef MASS
    const float m = mnext;
    mnext = M.mass(t + 1, coeff);
#endif
#pragma unroll
    for (int f = 0; f < NF; f++)
      v[f] = next[f];
    plane(t + 2, next);
#ifdef MATERIALS
    coefficient_ahead(M, coeff, t, cnext, knext, ahead);
#else
    coefficient_ahead(M, coeff, t, cnext, ahead);
#endif
    float x[NF], b[NF] = {}, s[NF], dg = 0.f;
    unsigned fr = 0;
    const long n = t * M.plane + M.column;
    if (M.level(1) && M.inside(t)) {
      fr = free[n];
      dg = load(diag + n);
#pragma unroll
      for (int f = 0; f < NF; f++)
        b[f] = B[f * M.L.N + n];
    }
    plane_corners(v, q, sx);
#pragma unroll
    for (int f = 0; f < NF; f++)
      x[f] = st1.ref[f];
    layer(st1, q, c, k MASS_ARG(m), s, se);
#ifdef ROBIN
    if (M.level(1) && M.inside(t))
      robin_add(free, M.L.N, n, x, s);
#endif
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const float y = update<2>(x[f], 0.f, b[f], s[f], dg, c1[0], c1[1]);
      v[f] = (fr >> f) & 1u ? y : 0.f;
    }
    if (Y1.p && M.level(2) && M.inside(t) && t >= z0 && t < z1)
#pragma unroll
      for (int f = 0; f < NF; f++)
        Y1.put(f * M.L.N + n, v[f]);
    // level 2: voxel layer t - 1 completes node plane t - 1
    float x2[NF], s2[NF] = {};
    plane_corners(v, q, sx);
#pragma unroll
    for (int f = 0; f < NF; f++)
      x2[f] = st2.ref[f];
    if (t == z0 - 2) // level 2 starts on the first plane of level 1
      stage_start(st2, q);
    else
      layer(st2, q, ch, kh MASS_ARG(mh), s2, se);
    if (M.level(2) && t - 1 >= z0 && t - 1 < z1 && M.inside(t - 1)) {
      const long m = (t - 1) * M.plane + M.column;
#ifdef ROBIN
      robin_add(free, M.L.N, m, x2, s2);
#endif
#pragma unroll
      for (int f = 0; f < NF; f++) {
        float y = update<MODE2>(x2[f], START == 1 ? 0.f : xh[f], bh[f], s2[f],
                                dh, cc[2], cc[3]);
        y = (frh >> f) & 1u ? y : 0.f;
        Y2.put(f * M.L.N + m, y);
        if (red)
          dot += bh[f] * y;
      }
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      xh[f] = x[f];
      bh[f] = b[f];
    }
    frh = fr;
    ch = c;
#ifdef MATERIALS
    kh = k;
#endif
#ifdef MASS
    mh = m;
#endif
    dh = dg;
  }
  double d = dot;
  if (red)
    grid_sum<1>(&d, red, slot);
}

extern "C" {
// ------------------------------------------------------------------------------------
// Y = A X, red[slot] = X . Y if red
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_apply_kernel(const float *X, float *Y, const coeff_t *coeff,
                      const u8 *free, LATTICE_ARGS, double *red, const int slot,
                      const int zc) {
  march_sweep<0>(Vec<float>(X), Vec<float>(), nullptr, Y, 0.f, coeff, free, n0,
                 n1, n2, red, slot, zc);
}
// ------------------------------------------------------------------------------------
// Y = B - A X
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_residual_kernel(const float *X, const float *B, float *Y,
                         const coeff_t *coeff, const u8 *free, LATTICE_ARGS,
                         const int zc) {
  march_sweep<1>(Vec<float>(X), Vec<float>(), B, Y, 0.f, coeff, free, n0, n1,
                 n2, nullptr, 0, zc);
}
// ------------------------------------------------------------------------------------
// two smoothing steps from zero into X, their residual into R (16: X fp16)
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_smooth_residual_kernel(const float *B, float *X, residual_t *R,
                                const float *cc, const coeff_t *coeff,
                                const u8 *free, const diag_t *diag,
                                LATTICE_ARGS, const int zc) {
  march_pair<1, 1, float, residual_t>(Vec<float>(), B, Vec<float>(X),
                                      Vec<residual_t>(R), cc, coeff, free, diag,
                                      n0, n1, n2, nullptr, 0, zc);
}
// ------------------------------------------------------------------------------------
// P1 = Z + red[5] P, *X += red[6] P, red[7..10] = (P1, R, Q, Z) . Q, Q = A P1
// P1 must not be P; 16: Z, P and P1 fp16
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_direction_apply_kernel(const float *Z, const float *P, float *P1,
                                float *const *X, const float *R,
                                const coeff_t *coeff, const u8 *free,
                                LATTICE_ARGS, double *red, const int zc) {
  march_sweep<0, 2, 2>(Vec<float>(Z), Vec<float>(P), R, nullptr, (float)red[5],
                       coeff, free, n0, n1, n2, red, 7, zc, Vec<float>(P1), *X,
                       (float)red[6]);
}
// ------------------------------------------------------------------------------------
// R -= red[6] A P in place (P unread while 0), red[11] = R . R (16: P fp16)
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_residual_update_kernel(const float *P, float *R, const coeff_t *coeff,
                                const u8 *free, LATTICE_ARGS, double *red,
                                const int zc) {
  const float a = red[6];
  march_sweep<3, 0, 3>(a != 0.f ? Vec<float>(P) : Vec<float>(), Vec<float>(), R,
                       R, 0.f, coeff, free, n0, n1, n2, red, 11, zc,
                       Vec<float>(), nullptr, a);
}
// ------------------------------------------------------------------------------------
// U += C, R -= A C in place, red = (C . A C, R . C, new R . R) (16: C fp16)
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_start_correction_kernel(const float *C, float *R, float *U,
                                 const coeff_t *coeff, const u8 *free,
                                 LATTICE_ARGS, double *red, const int zc) {
  march_sweep<1, 2, 1>(Vec<float>(C), Vec<float>(C), R, R, 0.f, coeff, free, n0,
                       n1, n2, red, 0, zc, Vec<float>(), U, 1.f);
}
// ------------------------------------------------------------------------------------
// Y = B - A X1 of X1 = X + XP into XO, red = (X1 . A X1, B . X1, Y . Y)
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_start_kernel(const float *X, const float *XP, const float *B, float *Y,
                      float *XO, const coeff_t *coeff, const u8 *free,
                      LATTICE_ARGS, double *red, const int zc) {
  march_sweep<1, 2, 1>(Vec<float>(X), Vec<float>(XP), B, Y, 1.f, coeff, free,
                       n0, n1, n2, red, 0, zc, Vec<float>(XO));
}
// ------------------------------------------------------------------------------------
// two smoothing steps from X in one pass (16: X and Y2 fp16, no Y1)
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_pair_kernel(const float *X, const float *B, float *Y1, float *Y2,
                     const float *cc, const coeff_t *coeff, const u8 *free,
                     const diag_t *diag, LATTICE_ARGS, double *red,
                     const int slot, const int zc) {
  march_pair<0, 2>(Vec<float>(X), B, Vec<float>(Y1), Vec<float>(Y2), cc, coeff,
                   free, diag, n0, n1, n2, red, slot, zc);
}
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the 16 variants of the passes above, the CG in fp16
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_smooth_residual16_kernel(const float *B, __half *X, const double *sX,
                                  residual_t *R, const float *cc,
                                  const coeff_t *coeff, const u8 *free,
                                  const diag_t *diag, LATTICE_ARGS,
                                  const int zc) {
  march_pair<1, 1, __half, residual_t>(Vec<__half>(), B, Vec<__half>(X, sX),
                                       Vec<residual_t>(R), cc, coeff, free,
                                       diag, n0, n1, n2, nullptr, 0, zc);
}
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_pair16_kernel(const __half *X, const double *sX, const float *B,
                       __half *Y2, const double *sY, const float *cc,
                       const coeff_t *coeff, const u8 *free, const diag_t *diag,
                       LATTICE_ARGS, double *red, const int slot,
                       const int zc) {
  march_pair<0, 2, __half, __half>(Vec<__half>(X, sX), B, Vec<__half>(),
                                   Vec<__half>(Y2, sY), cc, coeff, free, diag,
                                   n0, n1, n2, red, slot, zc);
}
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_direction_apply16_kernel(const __half *Z, const double *sZ,
                                  const __half *P, const double *sP, __half *P1,
                                  const double *sP1, float *const *X,
                                  const float *R, const coeff_t *coeff,
                                  const u8 *free, LATTICE_ARGS, double *red,
                                  const int zc) {
  march_sweep<0, 2, 2, __half>(
      Vec<__half>(Z, sZ), Vec<__half>(P, sP), R, nullptr, (float)red[5], coeff,
      free, n0, n1, n2, red, 7, zc, Vec<__half>(P1, sP1), *X, (float)red[6]);
}
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_residual_update16_kernel(const __half *P, const double *sP, float *R,
                                  const coeff_t *coeff, const u8 *free,
                                  LATTICE_ARGS, double *red, const int zc) {
  const float a = red[6];
  march_sweep<3, 0, 3, __half>(a != 0.f ? Vec<__half>(P, sP) : Vec<__half>(),
                               Vec<__half>(), R, R, 0.f, coeff, free, n0, n1,
                               n2, red, 11, zc, Vec<__half>(), nullptr, a);
}
__global__ void __launch_bounds__(32 * MARCH_Y)
    fine_start_correction16_kernel(const __half *C, const double *sC, float *R,
                                   float *U, const coeff_t *coeff,
                                   const u8 *free, LATTICE_ARGS, double *red,
                                   const int zc) {
  march_sweep<1, 2, 1, __half>(Vec<__half>(C, sC), Vec<__half>(C, sC), R, R,
                               0.f, coeff, free, n0, n1, n2, red, 0, zc,
                               Vec<__half>(), U, 1.f);
}
#endif
// ------------------------------------------------------------------------------------
// free[n]: the unfixed components where a solid voxel touches node n
// diag[n]: its diagonal entry; either may be null
__global__ void fine_free_kernel(const coeff_t *coeff, u8 *free, diag_t *diag,
                                 LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  int g[NDIM];
  L.coords(n, g);
  float c[NCORNER];
  corner_coefficients(L, g, coeff, c);
#ifdef MATERIALS
  int k[NCORNER];
  corner_materials(L, g, coeff, k);
#endif
  bool solid = false;
  float sum = 0.f; // KDIAG times the coefficients, KDIAGS of the materials
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    solid = solid || c[a] > 0.f;
#ifdef MATERIALS
    sum += KDIAGS[k[a]] / KDIAG * c[a];
#else
    sum += c[a];
#endif
  }
  if (free) {
    const unsigned fixed = free[n] >> 4;
    free[n] = (u8)(fixed << 4 | (solid ? ~fixed & ((1u << NF) - 1u) : 0u));
  }
#ifdef MASS
  long V = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    V *= L.n[d] - 1;
  const float *mass = mass_of(coeff, V);
  float msum = 0.f;
#pragma unroll
  for (int a = 0; a < NCORNER; a++) {
    long e;
    msum += corner_voxel(L, g, a, e) ? mass[e] : 0.f;
  }
  if (diag)
    diag[n] = to_diag(KDIAG * sum + MDIAG * msum);
#else
  if (diag)
    diag[n] = to_diag(KDIAG * sum);
#endif
}
// ------------------------------------------------------------------------------------
#ifdef ROBIN
// diag[n] += the largest Robin coefficient of node n (rounded up: the bound holds)
__global__ void fine_robin_diagonal_kernel(const u8 *free, diag_t *diag,
                                           LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= L.N)
    return;
  const float *r = robin_of(free, L.N);
  float m = 0.f;
#pragma unroll
  for (int f = 0; f < NF; f++)
    m = fmaxf(m, r[f * L.N + n]);
  diag[n] = to_diag(load(diag + n) + m);
}
#endif
// ------------------------------------------------------------------------------------
// out[e] = u_e^T KE u_e, u_e relative to corner 0; with red, red[0] = c . out
__global__ void element_energy_kernel(const float *U, float *out,
                                      const coeff_t *coeff, LATTICE_ARGS,
                                      double *red) {
  const Lattice L = lattice(n0, n1, n2);
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= L.n[d] - 1;
  double sum = 0.0;
  GRID_LOOP(e, ne) {
    long m[NCORNER];
    voxel_nodes(L, e, m);
    float u[NEDOF];
#pragma unroll
    for (int a = 0; a < NCORNER; a++)
#pragma unroll
      for (int f = 0; f < NF; f++)
        u[NF * a + f] = U[f * L.N + m[a]] - U[f * L.N + m[0]];
    float s = 0.f;
#ifdef MATERIALS
    const float *Ke = KE + voxel_material(coeff, e) * NEDOF * NEDOF;
#else
    const float *Ke = KE;
#endif
#pragma unroll
    for (int i = NF; i < NEDOF; i++) {
      float t = 0.f;
#pragma unroll
      for (int k = NF; k < NEDOF; k++)
        t += Ke[i * NEDOF + k] * u[k];
      s += u[i] * t;
    }
    if (red)
      sum += voxel_coefficient(coeff, e) * s;
    else
      out[e] = s;
  }
  if (red)
    grid_sum<1>(&sum, red, 0);
}
// ------------------------------------------------------------------------------------
// out[e] = -lam_e^T KE u_e, both relative to corner 0 (generic.cu's generic_vjp)
__global__ void element_vjp_kernel(const float *U, const float *Lam, float *out,
                                   LATTICE_ARGS) {
  const Lattice L = lattice(n0, n1, n2);
  long ne = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++)
    ne *= L.n[d] - 1;
  GRID_LOOP(e, ne) {
    long m[NCORNER];
    voxel_nodes(L, e, m);
    float u[NEDOF];
#pragma unroll
    for (int a = 0; a < NCORNER; a++)
#pragma unroll
      for (int f = 0; f < NF; f++)
        u[NF * a + f] = U[f * L.N + m[a]] - U[f * L.N + m[0]];
    float s = 0.f;
#pragma unroll
    for (int i = NF; i < NEDOF; i++) {
      float t = 0.f;
#pragma unroll
      for (int k = NF; k < NEDOF; k++)
        t += KE[i * NEDOF + k] * u[k];
      const int f = i % NF;
      s += (Lam[f * L.N + m[i / NF]] - Lam[f * L.N + m[0]]) * t;
    }
    out[e] = -s;
  }
}
}
