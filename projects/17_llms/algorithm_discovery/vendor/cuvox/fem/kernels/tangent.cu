// Compile-time configuration (set via -D flags from tangent.py):
//   NDIM = 2 | 3
//   NF: components per node
// Prepended by tangent.py: common.cuh. The Galerkin multigrid of a
// nonsymmetric tangent (`TangentMultigrid`). A stencil couples the axes of a
// mask C (bit d: axis d) and holds full NF x NF blocks in fp32, block (i, k) of
// entry j at node n at ((j * NF + i) * NF + k) * N + n; its uncoupled axes are
// a batch (the planes of a plane smoother). free holds a byte per node, bit i
// for a free component i; rows and columns of fixed dofs are zero, the
// diagonal 1. Transfers are multilinear over the coupled axes.

template <int C> __host__ __device__ constexpr int coupled() {
  int c = 0;
  for (int d = 0; d < NDIM; d++)
    c += (C >> d) & 1;
  return c;
}

template <int C> __host__ __device__ constexpr int entries() {
  int p = 1;
  for (int d = 0; d < coupled<C>(); d++)
    p *= 3;
  return p;
}

// place value of axis d in an entry index of a C stencil
template <int C> __host__ __device__ constexpr int place(const int d) {
  int p = 1;
  for (int e = NDIM - 1; e > d; e--)
    if ((C >> e) & 1)
      p *= 3;
  return p;
}

// offset along axis d of entry j of a C stencil, 0 off the coupled axes
template <int C> __host__ __device__ constexpr int shift(const int j, const int d) {
  return (C >> d) & 1 ? (j / place<C>(d)) % 3 - 1 : 0;
}

__device__ __forceinline__ bool on(const unsigned bits, const int i) {
  return (bits >> i) & 1;
}

// the lattice of the coarse level: the coupled axes halved
template <int C> __device__ __forceinline__ Lattice coarse(const Lattice &L) {
  Lattice Lc = L;
  Lc.N = 1;
#pragma unroll
  for (int d = 0; d < NDIM; d++) {
    if ((C >> d) & 1)
      Lc.n[d] = (L.n[d] - 1) / 2 + 1;
    Lc.N *= Lc.n[d];
  }
  return Lc;
}

// B = A^-1 of an NF x NF block, by its adjugate
__device__ __forceinline__ void invert(const float (&A)[NF][NF],
                                       float (&B)[NF][NF]) {
#if NF == 1
  B[0][0] = 1.f / A[0][0];
#elif NF == 2
  const float s = 1.f / (A[0][0] * A[1][1] - A[0][1] * A[1][0]);
  B[0][0] = A[1][1] * s;
  B[0][1] = -A[0][1] * s;
  B[1][0] = -A[1][0] * s;
  B[1][1] = A[0][0] * s;
#else
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
      const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      B[j][i] = A[i1][j1] * A[i2][j2] - A[i1][j2] * A[i2][j1];
    }
  const float s = 1.f / (A[0][0] * B[0][0] + A[0][1] * B[1][0] +
                         A[0][2] * B[2][0]);
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++)
      B[i][j] *= s;
#endif
}

// R = B - S X at the free dofs, 0 elsewhere; with parity >= 0 only on the
// nodes whose coordinate along axis Q has that parity (the planes of a colour)
template <int C>
__device__ void residual(const float *S, const float *X, const float *B,
                         float *R, const u8 *free, const Lattice &L, const int Q,
                         const int parity) {
  GRID_LOOP(n, L.N) {
    int g[NDIM];
    L.coords(n, g);
    const unsigned bits = free[n];
    const bool here = parity < 0 || (g[Q] & 1) == parity;
    float r[NF];
#pragma unroll
    for (int i = 0; i < NF; i++)
      r[i] = B[i * L.N + n];
    if (here) {
#pragma unroll
      for (int j = 0; j < entries<C>(); j++) {
        long m = n;
        bool in = true;
#pragma unroll
        for (int d = 0; d < NDIM; d++) {
          const int o = shift<C>(j, d);
          in = in && g[d] + o >= 0 && g[d] + o < L.n[d];
          m += o * L.stride(d);
        }
        if (!in)
          continue;
#pragma unroll
        for (int k = 0; k < NF; k++) {
          const float x = X[k * L.N + m];
#pragma unroll
          for (int i = 0; i < NF; i++)
            r[i] -= S[block_entry(j, i, k, n, L.N)] * x;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NF; i++)
      R[i * L.N + n] = here && on(bits, i) ? r[i] : 0.f;
  }
}

// X += the exact solution against R of every line along axis A (of a stencil
// coupling A and Q) whose coordinate along Q has parity c: block Thomas, W
// the scratch of NF * NF + NF values per node
template <int C, int A>
__device__ void lines(const float *S, const float *R, float *X, float *W,
                      const Lattice &L, const int Q, const int c) {
  const long sa = L.stride(A), na = L.n[A];
  const int lo = entries<C>() / 2 - place<C>(A), mid = entries<C>() / 2,
            hi = entries<C>() / 2 + place<C>(A);
  GRID_LOOP(t, L.N / na) {
    const long first = t / sa * sa * na + t % sa;
    int g[NDIM];
    L.coords(first, g);
    if ((g[Q] & 1) != c)
      continue;

    // forward: D' = D - L C'_prev, C' = D'^-1 U, y = D'^-1 (r - L y_prev)
    float cp[NF][NF] = {}, y[NF] = {};
    for (long s = 0; s < na; s++) {
      const long n = first + s * sa;
      float D[NF][NF], rhs[NF], inv[NF][NF];
#pragma unroll
      for (int i = 0; i < NF; i++) {
        rhs[i] = R[i * L.N + n];
#pragma unroll
        for (int k = 0; k < NF; k++)
          D[i][k] = S[block_entry(mid, i, k, n, L.N)];
      }
      if (s > 0) {
        float Lb[NF][NF];
#pragma unroll
        for (int i = 0; i < NF; i++)
#pragma unroll
          for (int k = 0; k < NF; k++)
            Lb[i][k] = S[block_entry(lo, i, k, n, L.N)];
#pragma unroll
        for (int i = 0; i < NF; i++)
#pragma unroll
          for (int k = 0; k < NF; k++) {
            rhs[i] -= Lb[i][k] * y[k];
#pragma unroll
            for (int l = 0; l < NF; l++)
              D[i][l] -= Lb[i][k] * cp[k][l];
          }
      }
      invert(D, inv);
#pragma unroll
      for (int i = 0; i < NF; i++) {
        y[i] = 0.f;
#pragma unroll
        for (int k = 0; k < NF; k++)
          y[i] += inv[i][k] * rhs[k];
      }
#pragma unroll
      for (int i = 0; i < NF; i++)
#pragma unroll
        for (int l = 0; l < NF; l++) {
          float v = 0.f;
          if (s + 1 < na)
#pragma unroll
            for (int k = 0; k < NF; k++)
              v += inv[i][k] * S[block_entry(hi, k, l, n, L.N)];
          cp[i][l] = v;
          W[(i * NF + l) * L.N + n] = v;
        }
#pragma unroll
      for (int i = 0; i < NF; i++)
        W[(NF * NF + i) * L.N + n] = y[i];
    }

    // back: x = y - C' x_next
    float x[NF] = {};
    for (long s = na - 1; s >= 0; s--) {
      const long n = first + s * sa;
      float v[NF];
#pragma unroll
      for (int i = 0; i < NF; i++) {
        v[i] = W[(NF * NF + i) * L.N + n];
#pragma unroll
        for (int k = 0; k < NF; k++)
          v[i] -= W[(i * NF + k) * L.N + n] * x[k];
      }
#pragma unroll
      for (int i = 0; i < NF; i++) {
        x[i] = v[i];
        X[i * L.N + n] += v[i];
      }
    }
  }
}

// Bc = P^T R at the free coarse dofs
template <int C>
__device__ void restrict_(const float *R, float *Bc, const u8 *free,
                          const u8 *freec, const Lattice &L) {
  const Lattice Lc = coarse<C>(L);
  GRID_LOOP(I, Lc.N) {
    int G[NDIM];
    Lc.coords(I, G);
    float s[NF] = {};
#pragma unroll
    for (int j = 0; j < entries<C>(); j++) {
      int g[NDIM];
      bool in = true;
      float w = 1.f;
#pragma unroll
      for (int d = 0; d < NDIM; d++) {
        const int o = shift<C>(j, d);
        g[d] = (C >> d) & 1 ? 2 * G[d] + o : G[d];
        in = in && g[d] >= 0 && g[d] < L.n[d];
        w *= o ? 0.5f : 1.f;
      }
      if (!in)
        continue;
      const long n = L.index(g);
      const unsigned bits = free[n];
#pragma unroll
      for (int i = 0; i < NF; i++)
        s[i] += on(bits, i) ? w * R[i * L.N + n] : 0.f;
    }
    const unsigned bits = freec[I];
#pragma unroll
    for (int i = 0; i < NF; i++)
      Bc[i * Lc.N + I] = on(bits, i) ? s[i] : 0.f;
  }
}

// X += P Xc at the free dofs
template <int C>
__device__ void prolong(const float *Xc, float *X, const u8 *free,
                        const Lattice &L) {
  const Lattice Lc = coarse<C>(L);
  GRID_LOOP(n, L.N) {
    int g[NDIM];
    L.coords(n, g);
    float s[NF] = {};
#pragma unroll
    for (int p = 0; p < NCORNER; p++) {
      int G[NDIM];
      bool parent = true;
      float w = 1.f;
#pragma unroll
      for (int d = 0; d < NDIM; d++) {
        const bool odd = (C >> d) & 1 && g[d] & 1;
        parent = parent && (odd || !cbit(p, d));
        G[d] = (C >> d) & 1 ? (g[d] - odd) / 2 + cbit(p, d) : g[d];
        w *= odd ? 0.5f : 1.f;
      }
      if (!parent)
        continue;
      const long I = Lc.index(G);
#pragma unroll
      for (int i = 0; i < NF; i++)
        s[i] += w * Xc[i * Lc.N + I];
    }
    const unsigned bits = free[n];
#pragma unroll
    for (int i = 0; i < NF; i++)
      if (on(bits, i))
        X[i * L.N + n] += s[i];
  }
}

// freec = the free bits of the fine node at each coarse vertex
template <int C>
__device__ void coarse_free(const u8 *free, u8 *freec, const Lattice &L) {
  const Lattice Lc = coarse<C>(L);
  GRID_LOOP(I, Lc.N) {
    int G[NDIM];
    Lc.coords(I, G);
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      G[d] *= (C >> d) & 1 ? 2 : 1;
    freec[I] = free[L.index(G)];
  }
}

// Sc = P^T S P, a thread per coarse node and entry; 1 on the diagonal of the
// fixed coarse dofs
template <int C>
__device__ void galerkin(const float *S, float *Sc, const u8 *free,
                         const u8 *freec, const Lattice &L) {
  const Lattice Lc = coarse<C>(L);
  constexpr int NS = entries<C>();
  GRID_LOOP(t, Lc.N * NS) {
    const long I = t % Lc.N;
    const int J = t / Lc.N;
    int G[NDIM], H[NDIM];
    Lc.coords(I, G);
    bool inside = true;
#pragma unroll
    for (int d = 0; d < NDIM; d++) {
      H[d] = G[d] + shift<C>(J, d);
      inside = inside && H[d] >= 0 && H[d] < Lc.n[d];
    }
    float acc[NF][NF] = {};
    const unsigned row = freec[I], col = inside ? freec[Lc.index(H)] : 0u;
    if (inside) {
      // fine rows g around 2 G, fine columns h around 2 H
      for (int a = 0; a < NS; a++) {
        int g[NDIM];
        bool in = true;
        float wa = 1.f;
#pragma unroll
        for (int d = 0; d < NDIM; d++) {
          const int o = shift<C>(a, d);
          g[d] = (C >> d) & 1 ? 2 * G[d] + o : G[d];
          in = in && g[d] >= 0 && g[d] < L.n[d];
          wa *= o ? 0.5f : 1.f;
        }
        if (!in)
          continue;
        const long n = L.index(g);
        const unsigned fr = free[n];
#pragma unroll
        for (int j = 0; j < NS; j++) {
          bool near = true;
          float wb = wa;
          long m = n;
#pragma unroll
          for (int d = 0; d < NDIM; d++) {
            const int o = shift<C>(j, d), h = g[d] + o;
            const int gap = (C >> d) & 1 ? h - 2 * H[d] : 0;
            near = near && gap >= -1 && gap <= 1 && h >= 0 && h < L.n[d];
            wb *= gap ? 0.5f : 1.f;
            m += o * L.stride(d);
          }
          if (!near)
            continue;
          const unsigned fc = free[m];
#pragma unroll
          for (int i = 0; i < NF; i++)
#pragma unroll
            for (int k = 0; k < NF; k++)
              if (on(fr, i) && on(fc, k))
                acc[i][k] += wb * S[block_entry(j, i, k, n, L.N)];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NF; i++)
#pragma unroll
      for (int k = 0; k < NF; k++) {
        float v = on(row, i) && on(col, k) ? acc[i][k] : 0.f;
        if (J == NS / 2 && i == k && !on(row, i))
          v = 1.f;
        Sc[block_entry(J, i, k, I, Lc.N)] = v;
      }
  }
}

// T = the entries of S along the axes of CT (a plane stencil of a full one)
template <int CF, int CT>
__device__ void extract(const float *S, float *T, const Lattice &L) {
  GRID_LOOP(n, L.N) {
#pragma unroll
    for (int jt = 0; jt < entries<CT>(); jt++) {
      int jf = entries<CF>() / 2;
#pragma unroll
      for (int d = 0; d < NDIM; d++)
        jf += shift<CT>(jt, d) * place<CF>(d);
#pragma unroll
      for (int b = 0; b < NF * NF; b++)
        T[((long)jt * NF * NF + b) * L.N + n] =
            S[((long)jf * NF * NF + b) * L.N + n];
    }
  }
}

#define ARGS2 const Lattice L = lattice(n0, n1, n2)
#define TRANSFERS(C)                                                           \
  __global__ void tangent_residual_##C##_kernel(                              \
      const float *S, const float *X, const float *B, float *R,               \
      const u8 *free, LATTICE_ARGS, const int Q, const int parity) {           \
    ARGS2;                                                                     \
    residual<C>(S, X, B, R, free, L, Q, parity);                               \
  }                                                                            \
  __global__ void tangent_restrict_##C##_kernel(                              \
      const float *R, float *Bc, const u8 *free, const u8 *freec,              \
      LATTICE_ARGS) {                                                          \
    ARGS2;                                                                     \
    restrict_<C>(R, Bc, free, freec, L);                                       \
  }                                                                            \
  __global__ void tangent_prolong_##C##_kernel(                               \
      const float *Xc, float *X, const u8 *free, LATTICE_ARGS) {               \
    ARGS2;                                                                     \
    prolong<C>(Xc, X, free, L);                                                \
  }                                                                            \
  __global__ void tangent_coarse_free_##C##_kernel(                           \
      const u8 *free, u8 *freec, LATTICE_ARGS) {                               \
    ARGS2;                                                                     \
    coarse_free<C>(free, freec, L);                                            \
  }                                                                            \
  __global__ void tangent_galerkin_##C##_kernel(                              \
      const float *S, float *Sc, const u8 *free, const u8 *freec,              \
      LATTICE_ARGS) {                                                          \
    ARGS2;                                                                     \
    galerkin<C>(S, Sc, free, freec, L);                                        \
  }
#define LINES(C, A)                                                            \
  __global__ void tangent_lines_##C##_##A##_kernel(                           \
      const float *S, const float *R, float *X, float *W, LATTICE_ARGS,        \
      const int Q, const int c) {                                              \
    ARGS2;                                                                     \
    lines<C, A>(S, R, X, W, L, Q, c);                                          \
  }
#define EXTRACT(CF, CT)                                                        \
  __global__ void tangent_extract_##CT##_kernel(const float *S, float *T,     \
                                                 LATTICE_ARGS) {               \
    ARGS2;                                                                     \
    extract<CF, CT>(S, T, L);                                                  \
  }

extern "C" {
// ------------------------------------------------------------------------------------
// S at the fixed dofs of free: 1 on the diagonal (the rows and columns zero)
__global__ void tangent_fixed_kernel(float *S, const u8 *free, const long N) {
  GRID_LOOP(n, N) {
    const unsigned bits = free[n];
#pragma unroll
    for (int i = 0; i < NF; i++)
      if (!on(bits, i))
        S[block_entry(NSTENCIL / 2, i, i, n, N)] = 1.f;
  }
}

// ------------------------------------------------------------------------------------
// D = the inverse of the NF x NF block of every node, (i, k) at
// D[(i * NF + k) * N + n], its rows and columns of fixed dofs the identity's
__global__ void tangent_invert_kernel(float *D, const u8 *free, const long N) {
  GRID_LOOP(n, N) {
    const unsigned bits = free[n];
    float A[NF][NF], B[NF][NF];
#pragma unroll
    for (int i = 0; i < NF; i++)
#pragma unroll
      for (int k = 0; k < NF; k++)
        A[i][k] = on(bits, i) && on(bits, k) ? D[(i * NF + k) * N + n]
                                             : (i == k ? 1.f : 0.f);
    invert(A, B);
#pragma unroll
    for (int i = 0; i < NF; i++)
#pragma unroll
      for (int k = 0; k < NF; k++)
        D[(i * NF + k) * N + n] = B[i][k];
  }
}

// ------------------------------------------------------------------------------------
// X = omega D R at the free dofs, D the inverse blocks of tangent_invert, 0
// elsewhere
__global__ void tangent_jacobi_kernel(const float *D, const float *R, float *X,
                                      const u8 *free, const long N,
                                      const float omega) {
  GRID_LOOP(n, N) {
    const unsigned bits = free[n];
#pragma unroll
    for (int i = 0; i < NF; i++) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < NF; k++)
        s += D[(i * NF + k) * N + n] * R[k * N + n];
      X[i * N + n] = on(bits, i) ? omega * s : 0.f;
    }
  }
}

// ------------------------------------------------------------------------------------
// x = A b of the dense inverses of a coarsest level, one per plane normal to
// axis Q (the level's if Q < 0), each transposed: At[p][col][row], dofs
// (component, node of the plane)
__global__ void tangent_dense_kernel(const float *At, const float *b, float *x,
                                     LATTICE_ARGS, const int Q) {
  const Lattice L = lattice(n0, n1, n2);
  const long np = Q < 0 ? L.N : L.N / L.n[Q], n = NF * np;
  GRID_LOOP(t, NF * L.N) {
    const int i = t / L.N;
    int g[NDIM];
    L.coords(t % L.N, g);
    const int p = Q < 0 ? 0 : g[Q];
    long row = 0;
#pragma unroll
    for (int d = 0; d < NDIM; d++)
      if (d != Q)
        row = row * L.n[d] + g[d];
    row += i * np;
    const float *A = At + p * n * n;
    float s = 0.f;
    for (long col = 0; col < n; col++) {
      long m = col % np;
      int h[NDIM];
#pragma unroll
      for (int d = NDIM - 1; d >= 0; d--)
        if (d == Q)
          h[d] = p;
        else {
          h[d] = m % L.n[d];
          m /= L.n[d];
        }
      s += A[col * n + row] * b[col / np * L.N + L.index(h)];
    }
    x[t] = s;
  }
}

// ------------------------------------------------------------------------------------
// the residual, transfers and Galerkin product of a stencil of the axes C
#if NDIM == 2
TRANSFERS(3)
LINES(3, 0)
LINES(3, 1)
#else
TRANSFERS(7)
TRANSFERS(6)
TRANSFERS(5)
TRANSFERS(3)
LINES(6, 1)
LINES(6, 2)
LINES(5, 0)
LINES(5, 2)
LINES(3, 0)
LINES(3, 1)
EXTRACT(7, 6)
EXTRACT(7, 5)
EXTRACT(7, 3)
#endif
}
