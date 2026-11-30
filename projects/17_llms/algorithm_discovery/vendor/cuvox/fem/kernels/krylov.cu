// Compile-time configuration (set via -D flags from multigrid.py):
//   HELMHOLTZ: BiCGStab and the coarsest solve of complex planes
// The CG scalars at fixed slots of red: docs/fem/cuda.md, the reduction buffer

// *mean = the mean of X[0, n), red[0] its sum
template <typename T>
__device__ void mean_of(const T *X, const long n, double *red, float *mean) {
  float v = 0.f;
  GRID_LOOP(k, n) { v += load(X + k); }
  const double s = v;
  if (grid_sum<1>(&s, red, 0) && threadIdx.x == 0)
    *mean = red[0] / n;
}

#ifdef HELMHOLTZ
// the BiCGStab scalars, complex fp64 pairs in sc (`bicgstab_scalars`)
#define SC_RHO 0 // of the last step
#define SC_ALPHA 1
#define SC_OMEGA 2
#define SC_P 3 // the coefficients of p, v and s in the combines
#define SC_V 4
#define SC_S 5
#define SC_ZERO 6 // stays 0

// complex fp64 arithmetic of the scalars
__device__ __forceinline__ double2 cmul(const double2 a, const double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 cdiv(const double2 a, const double2 b) {
  const double d = b.x * b.x + b.y * b.y;
  return make_double2((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}
__device__ __forceinline__ double2 cneg(const double2 a) {
  return make_double2(-a.x, -a.y);
}
#endif

extern "C" {
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// the mean bf16 voxel diagonal and level-1 scale, for `precondition16`'s scales
__global__ void diagonal_mean_kernel(const bf16 *D, const long n, double *red,
                                     float *mean) {
  mean_of(D, n, red, mean);
}
__global__ void scale_mean_kernel(const float *S, const long n, double *red,
                                  float *mean) {
  mean_of(S, n, red, mean);
}
#endif
// ------------------------------------------------------------------------------------
// red[slot] = A . B
__global__ void dot_kernel(const float *A, const float *B, const long n,
                           double *red, const int slot) {
  float sum = 0.f; // fp32 per thread, fp64 across them
  GRID_LOOP(k, n) { sum += A[k] * B[k]; }
  const double v = sum;
  grid_sum<1>(&v, red, slot);
}
// ------------------------------------------------------------------------------------
// flexible beta = (red[0] - red[2]) / red[4], 0 for the first direction
__global__ void cg_beta_kernel(double *red) {
  red[5] = red[4] > 0.0 ? (red[0] - red[2]) / red[4] : 0.0;
  red[4] = red[0];
}
// ------------------------------------------------------------------------------------
// alpha = r.z / p.q, and r.r, r.z_old of r - alpha q, from the direction sums
__global__ void cg_alpha_kernel(double *red) {
  const double pq = red[7], alpha = pq > 0.0 ? red[4] / pq : 0.0;
  red[1] = pq;
  red[6] = alpha;
  red[3] = red[11] - 2.0 * alpha * red[8] + alpha * alpha * red[9];
  red[2] = red[4] - alpha * red[10];
}
// ------------------------------------------------------------------------------------
// the last step U += alpha P (alpha = red[6])
__global__ void cg_step_kernel(float *U, const float *P, const double *red,
                               const long n) {
  const float alpha = red[6];
  GRID_LOOP(k, n) { U[k] += alpha * P[k]; }
}
// ------------------------------------------------------------------------------------
// W -= alpha V + beta P, alpha = red[0] = V . W, beta = *previous, red[1] = W.W
__global__ void lanczos_step_kernel(float *W, const float *V, const float *P,
                                    const long n, const double *previous,
                                    double *alpha_out, double *red) {
  const float alpha = red[0], beta = *previous;
  float sum = 0.f;
  GRID_LOOP(k, n) {
    const float w = W[k] - alpha * V[k] - beta * P[k];
    W[k] = w;
    sum += w * w;
  }
  const double v = sum;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    *alpha_out = alpha;
  grid_sum<1>(&v, red, 1);
}
// ------------------------------------------------------------------------------------
// the next Lanczos vector V = W / beta with beta = sqrt(red[1]) into *beta_out
__global__ void lanczos_scale_kernel(const float *W, float *V, const long n,
                                     const double *red, double *beta_out) {
  const double beta = sqrt(red[1]);
  const float s = beta > 1e-30 ? 1.0 / beta : 0.0;
  GRID_LOOP(k, n) { V[k] = s * W[k]; }
  if (blockIdx.x == 0 && threadIdx.x == 0)
    *beta_out = beta;
}
// ------------------------------------------------------------------------------------
// cheb (c1, c2 per step) on [upper / ratio, upper], upper: factor x top Ritz
__global__ void lanczos_chebyshev_kernel(const double *ab, const int steps,
                                         float *cheb, const int degree,
                                         const double factor,
                                         const double ratio) {
  float a[32], b[32], amax = 0.f;
  const int n = min(steps, 32);
  for (int k = 0; k < n; k++) {
    a[k] = ab[2 * (k + 1)];
    b[k] = ab[2 * (k + 1) + 1];
    amax = fmaxf(amax, fabsf(a[k]));
  }
  int m = n;
  for (int k = 0; k + 1 < n; k++)
    if (b[k] < 1e-6f * amax) {
      m = k + 1;
      break;
    }
  float lo = a[0], hi = a[0];
  for (int k = 0; k < m; k++) { // Gershgorin
    const float r =
        (k ? fabsf(b[k - 1]) : 0.f) + (k + 1 < m ? fabsf(b[k]) : 0.f);
    lo = fminf(lo, a[k] - r);
    hi = fmaxf(hi, a[k] + r);
  }
  for (int it = 0; it < 32; it++) { // [lo, hi] holds the largest eigenvalue
    const float x = 0.5f * (lo + hi);
    int below = 0;
    float d = 1.f;
    for (int k = 0; k < m; k++) {
      d = a[k] - x - (k ? b[k - 1] * b[k - 1] / d : 0.f);
      if (d == 0.f)
        d = -1e-30f;
      below += d < 0.f;
    }
    if (below == m)
      hi = x;
    else
      lo = x;
  }
  const double upper = factor * (hi > 0.f ? hi : 1.f);
  const double theta = upper * (1 + 1 / ratio) / 2;
  const double delta = upper * (1 - 1 / ratio) / 2, sigma = theta / delta;
  double rho = 1 / sigma;
  cheb[0] = 0.f;
  cheb[1] = 1 / theta;
  for (int i = 1; i < degree; i++) {
    const double next = 1 / (2 * sigma - rho);
    cheb[2 * i] = next * rho;
    cheb[2 * i + 1] = 2 * next / delta;
    rho = next;
  }
}
// ------------------------------------------------------------------------------------
// y = Ainv b for the dense coarsest inverse, one warp per row
__global__ void coarse_matvec_kernel(const float *Ainv, const float *b,
                                     float *y, const int m) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (i >= m)
    return;
  float s = 0.f;
  for (int k = lane; k < m; k += 32)
    s += Ainv[(long)i * m + k] * b[k];
  for (int h = 16; h > 0; h /= 2)
    s += __shfl_down_sync(0xffffffff, s, h);
  if (lane == 0)
    y[i] = s;
}
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// the scale of the smoother iterate c D^-1 r from red[3] = r . r and *dmean
__global__ void scale_iterate_kernel(const double *red, double *s,
                                     const float *dmean, const long n) {
  *s = 16.0 * sqrt(fmax(red[3], 1e-300) / n) / fmax(*dmean, 1e-30f);
}
#endif
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// the scale of the iterate after the coarse correction, dot = xc . xc
__global__ void scale_correction_kernel(const double *dot, const double *s1,
                                        double *s2, const float *cmean,
                                        const long n) {
  *s2 = fmax(*s1, 16.0 * sqrt(fmax(*dot, 0.0) / n) / fmax(*cmean, 1e-30f));
}
#endif
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// cg_beta and the scale of the new direction p1 = z + beta p
__global__ void cg_beta16_kernel(double *red, const double *sz,
                                 const double *sp, double *sp1) {
  red[5] = red[4] > 0.0 ? (red[0] - red[2]) / red[4] : 0.0;
  red[4] = red[0];
  *sp1 = fmax(*sz, fabs(red[5]) * *sp);
}
#endif
// ------------------------------------------------------------------------------------
#if NDIM == 3 // the CG in fp16
// the last step U += alpha P with P in fp16 (scale *sP)
__global__ void cg_step16_kernel(float *U, const __half *P, const double *sP,
                                 const double *red, const long n) {
  const float alpha = red[6], s = *sP;
  GRID_LOOP(k, n) { U[k] += alpha * s * __half2float(P[k]); }
}
#endif
// ------------------------------------------------------------------------------------
#ifdef HELMHOLTZ // BiCGStab and the coarsest solve of complex planes
// X = A^-1 B of the coarsest level, A^-1 as planes (AR, AI), a warp per row
__global__ void complex_matvec_kernel(const float *AR, const float *AI,
                                      const float *B, float *X, const int n) {
  const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (row >= n)
    return;
  float xr = 0.f, xi = 0.f;
  for (int j = lane; j < n; j += 32) {
    const float ar = AR[row * n + j], ai = AI[row * n + j];
    const float br = B[j], bi = B[n + j];
    xr += ar * br - ai * bi;
    xi += ar * bi + ai * br;
  }
  for (int o = 16; o > 0; o /= 2) {
    xr += __shfl_down_sync(0xffffffffu, xr, o);
    xi += __shfl_down_sync(0xffffffffu, xi, o);
  }
  if (lane == 0) {
    X[row] = xr;
    X[n + row] = xi;
  }
}
// red[slot, slot + 1] = conj(A) . B of complex planes of n entries
__global__ void complex_dot_kernel(const float *A, const float *B, const long n,
                                   double *red, const int slot) {
  float re = 0.f, im = 0.f;
  GRID_LOOP(i, n) {
    const float ar = A[i], ai = A[n + i], br = B[i], bi = B[n + i];
    re += ar * br + ai * bi;
    im += ar * bi - ai * br;
  }
  const double v[2] = {re, im};
  grid_sum<2>(v, red, slot);
}
// t^H s and |t|^2 of complex planes of n entries into red[4 .. 7]
__global__ void complex_dot2_kernel(const float *T, const float *S,
                                    const long n, double *red) {
  float re = 0.f, im = 0.f, tt = 0.f;
  GRID_LOOP(i, n) {
    const float tr = T[i], ti = T[n + i], sr = S[i], si = S[n + i];
    re += tr * sr + ti * si;
    im += tr * si - ti * sr;
    tt += tr * tr + ti * ti;
  }
  const double v[4] = {re, im, tt, 0.0};
  grid_sum<4>(v, red, 4);
}
// sc of BiCGStab stage 0 (beta), 1 (alpha) or 2 (omega) from the dots in red
__global__ void bicgstab_scalars_kernel(const double *red, double *sc,
                                        const int stage) {
  double2 *z = reinterpret_cast<double2 *>(sc);
  const double2 *d = reinterpret_cast<const double2 *>(red);
  if (stage == 0) {
    const double2 beta =
        cmul(cdiv(d[5], z[SC_RHO]), cdiv(z[SC_ALPHA], z[SC_OMEGA]));
    z[SC_RHO] = d[5];
    z[SC_P] = beta;
    z[SC_V] = cneg(cmul(beta, z[SC_OMEGA]));
  } else if (stage == 1) {
    z[SC_ALPHA] = cdiv(z[SC_RHO], d[1]);
    z[SC_S] = cneg(z[SC_ALPHA]);
  } else {
    z[SC_OMEGA] = cdiv(d[2], d[3]);
  }
}
// Z = X + a Y + b W of complex planes, a and b fp64 pairs; Z may be X, Y or W
__global__ void complex_combine_kernel(const float *X, const float *Y,
                                       const float *W, float *Z,
                                       const double *a, const double *b,
                                       const long n) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float ar = a[0], ai = a[1], br = b[0], bi = b[1];
  const float yr = Y[i], yi = Y[n + i], wr = W[i], wi = W[n + i];
  const float zr = X[i] + ar * yr - ai * yi + br * wr - bi * wi;
  const float zi = X[n + i] + ar * yi + ai * yr + br * wi + bi * wr;
  Z[i] = zr;
  Z[n + i] = zi;
}
// X += alpha Phat + omega Shat, R -= omega T, red[8 .. 11] = (|R|^2, R0^H R)
__global__ void bicgstab_update_kernel(float *X, float *R, const float *Phat,
                                       const float *Shat, const float *T,
                                       const float *R0, const double *sc,
                                       const long n, double *red) {
  const float ar = sc[2 * SC_ALPHA], ai = sc[2 * SC_ALPHA + 1];
  const float wr = sc[2 * SC_OMEGA], wi = sc[2 * SC_OMEGA + 1];
  float rr = 0.f, cr = 0.f, ci = 0.f;
  GRID_LOOP(i, n) {
    const float pr = Phat[i], pi = Phat[n + i], sr = Shat[i], si = Shat[n + i];
    X[i] += ar * pr - ai * pi + wr * sr - wi * si;
    X[n + i] += ar * pi + ai * pr + wr * si + wi * sr;
    const float tr = T[i], ti = T[n + i];
    const float qr = R[i] - (wr * tr - wi * ti);
    const float qi = R[n + i] - (wr * ti + wi * tr);
    R[i] = qr;
    R[n + i] = qi;
    const float zr = R0[i], zi = R0[n + i];
    rr += qr * qr + qi * qi;
    cr += zr * qr + zi * qi;
    ci += zr * qi - zi * qr;
  }
  const double v[4] = {rr, 0.0, cr, ci};
  grid_sum<4>(v, red, 8);
}
#endif
}
