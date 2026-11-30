// Compile-time configuration (set via -D flags from optimizers.py):
//   M, the number of constraints
// P and Q are (M, n) row major; lam and dlam, the M multipliers, by value

struct Multipliers {
  double v[M];
};

__device__ unsigned int arrived; // blocks done, back to 0 after the last

// out[k] = column k of acc maxed (k < nmax) or summed over all threads
__device__ __forceinline__ void reduce(double *cache, const double *acc,
                                       const int width, const int nmax,
                                       double *partial, double *out) {
  for (int k = 0; k < width; ++k) {
    cache[threadIdx.x] = acc[k];
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) {
        const double a = cache[threadIdx.x], b = cache[threadIdx.x + stride];
        cache[threadIdx.x] = k < nmax ? fmax(a, b) : a + b;
      }
      __syncthreads();
    }
    if (threadIdx.x == 0)
      partial[blockIdx.x * width + k] = cache[0];
    __syncthreads();
  }
  __shared__ bool last;
  __threadfence();
  if (threadIdx.x == 0)
    last = atomicInc(&arrived, gridDim.x - 1) == gridDim.x - 1;
  __syncthreads();
  const int k = threadIdx.x;
  if (!last || k >= width)
    return;
  double total = __ldcg(&partial[k]);
  for (int b = 1; b < gridDim.x; ++b) {
    const double v = __ldcg(&partial[b * width + k]);
    total = k < nmax ? fmax(total, v) : total + v;
  }
  out[k] = total;
}

extern "C" {
// ------------------------------------------------------------------------------------
// the trial point x + steg dx, its delx and 1 / diagx (sums: docs/fem/cuda.md)
__global__ void mma_trial_kernel(
    const double *__restrict__ x, const double *__restrict__ xsi,
    const double *__restrict__ eta, const double *__restrict__ dx,
    const double *__restrict__ dxsi, const double *__restrict__ deta,
    const double steg, const double *__restrict__ alfa,
    const double *__restrict__ beta, const double *__restrict__ low,
    const double *__restrict__ upp, const double *__restrict__ p0,
    const double *__restrict__ q0, const double *__restrict__ P,
    const double *__restrict__ Q, const Multipliers lam, const double epsi,
    double *__restrict__ xn, double *__restrict__ xsin,
    double *__restrict__ etan, double *__restrict__ delx,
    double *__restrict__ rdiagx, double *__restrict__ partial,
    double *__restrict__ out, const long n) {
  __shared__ double cache[256];
  double acc[2 + 2 * M + M * M] = {};
  for (long i = blockIdx.x * 256 + threadIdx.x; i < n; i += 256L * gridDim.x) {
    const double xi = x[i] + steg * dx[i], xsii = xsi[i] + steg * dxsi[i],
                 etai = eta[i] + steg * deta[i];
    xn[i] = xi, xsin[i] = xsii, etan[i] = etai;
    const double ru = 1 / (upp[i] - xi), rl = 1 / (xi - low[i]);
    const double ru2 = ru * ru, rl2 = rl * rl;
    const double xa = xi - alfa[i], bx = beta[i] - xi;
    double plam = 0, qlam = 0, GG[M];
    for (int j = 0; j < M; ++j) {
      const double Pj = P[j * n + i], Qj = Q[j * n + i];
      plam += Pj * lam.v[j], qlam += Qj * lam.v[j];
      GG[j] = Pj * ru2 - Qj * rl2;
      acc[2 + j] += Pj * ru + Qj * rl;
    }
    plam = p0[i] + plam, qlam = q0[i] + qlam;
    const double rex = plam * ru2 - qlam * rl2 - xsii + etai;
    const double rexsi = xsii * xa - epsi, reeta = etai * bx - epsi;
    acc[0] = fmax(acc[0], fmax(fmax(fabs(rex), fabs(rexsi)), fabs(reeta)));
    acc[1] += rex * rex + rexsi * rexsi + reeta * reeta;
    const double ra = 1 / xa, rb = 1 / bx;
    const double d = plam * ru2 - qlam * rl2 - epsi * ra + epsi * rb;
    const double dg = 2 * (plam * (ru2 * ru) + qlam * (rl2 * rl));
    const double rd = 1 / (dg + xsii * ra + etai * rb);
    delx[i] = d, rdiagx[i] = rd;
    for (int j = 0; j < M; ++j) {
      acc[2 + M + j] += GG[j] * (d * rd);
      for (int k = 0; k < M; ++k)
        acc[2 + 2 * M + j * M + k] += GG[j] * rd * GG[k];
    }
  }
  reduce(cache, acc, 2 + 2 * M + M * M, 1, partial, out);
}

// ------------------------------------------------------------------------------------
// the search direction for the multiplier step dlam, the largest step bound
__global__ void mma_direction_kernel(
    const double *__restrict__ delx, const double *__restrict__ rdiagx,
    const double *__restrict__ x, const double *__restrict__ xsi,
    const double *__restrict__ eta, const double *__restrict__ alfa,
    const double *__restrict__ beta, const double *__restrict__ low,
    const double *__restrict__ upp, const double *__restrict__ P,
    const double *__restrict__ Q, const Multipliers dlam, const double epsi,
    double *__restrict__ dx, double *__restrict__ dxsi,
    double *__restrict__ deta, double *__restrict__ partial,
    double *__restrict__ out, const long n) {
  __shared__ double cache[256];
  double acc[1] = {}; // bounds below 1 never limit the step
  for (long i = blockIdx.x * 256 + threadIdx.x; i < n; i += 256L * gridDim.x) {
    const double xi = x[i], ru = 1 / (upp[i] - xi), rl = 1 / (xi - low[i]);
    const double ra = 1 / (xi - alfa[i]), rb = 1 / (beta[i] - xi);
    double ggdlam = 0;
    for (int j = 0; j < M; ++j)
      ggdlam +=
          (P[j * n + i] * (ru * ru) - Q[j * n + i] * (rl * rl)) * dlam.v[j];
    const double xsii = xsi[i], etai = eta[i];
    const double d = -(delx[i] + ggdlam) * rdiagx[i];
    const double dxs = -xsii + epsi * ra - xsii * d * ra;
    const double de = -etai + epsi * rb + etai * d * rb;
    dx[i] = d, dxsi[i] = dxs, deta[i] = de;
    const double bound = fmax(-1.01 * dxs / xsii, -1.01 * de / etai);
    acc[0] = fmax(acc[0], fmax(bound, fmax(-1.01 * d * ra, 1.01 * d * rb)));
  }
  reduce(cache, acc, 1, 1, partial, out);
}
}
