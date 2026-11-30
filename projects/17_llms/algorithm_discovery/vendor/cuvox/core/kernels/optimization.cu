// Design updates with one multiplier, bracketed on the device (docs/core/optimizers.md)

// the new design of an element for the multiplier scale = lambda^-damping
__device__ __forceinline__ float oc_step(const float x, const float base,
                                         const float scale, const float move) {
  return min(min(1.f, x + move), max(max(0.f, x - move), base * scale));
}

// the minimizer of p / (upp - x) + q / (x - low) over [alfa, beta]
__device__ __forceinline__ float mma_x(const float low, const float upp,
                                       const float alfa, const float beta,
                                       const float p, const float q) {
  const float root = p * rsqrtf(p * q); // sqrt(p / q)
  return min(max(low + __fdividef(upp - low, 1.f + root), alfa), beta);
}

// sums of the 32 trials over all elements, one partial sum per block
__device__ __forceinline__ void trial_sums(const float (&sum)[32],
                                           double *partial) {
  __shared__ double s[32][8];
#pragma unroll
  for (int c = 0; c < 32; c++) {
    float t = sum[c];
    for (int o = 16; o > 0; o /= 2)
      t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x % 32 == 0)
      s[c][threadIdx.x / 32] = t;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    double t = 0;
    for (int w = 0; w < 8; w++)
      t += s[threadIdx.x][w];
    partial[blockIdx.x * 32 + threadIdx.x] = t;
  }
}

extern "C" {
// ------------------------------------------------------------------------------------
// the volume at 32 multipliers over the bracket of log(lambda), a sum per block
__global__ void oc_volumes_kernel(const float *x_, const float *base_,
                                  const float *dv, const double *bracket,
                                  const float damping, const float move,
                                  const long n, double *partial) {
  __shared__ float scales[32];
  if (threadIdx.x < 32)
    scales[threadIdx.x] =
        exp(-damping *
            (bracket[0] + (bracket[1] - bracket[0]) * threadIdx.x / 31.0));
  __syncthreads();
  float sum[32];
#pragma unroll
  for (int c = 0; c < 32; c++)
    sum[c] = 0.f;
  for (long k = blockIdx.x * 256 + threadIdx.x; k < n; k += 256 * gridDim.x) {
    const float x = x_[k], base = base_[k];
#pragma unroll
    for (int c = 0; c < 32; c++)
      sum[c] += dv[k] * oc_step(x, base, scales[c], move);
  }
  trial_sums(sum, partial);
}

// ------------------------------------------------------------------------------------
// [log lo, log hi, target, sum lo, sum hi] narrowed to the two at the target
__global__ void bracket_kernel(const double *partial, const int blocks,
                               double *bracket) {
  __shared__ double s[32][33];
  const int c = threadIdx.x % 32, w = threadIdx.x / 32;
  double t = 0;
  for (int b = w; b < blocks; b += 32)
    t += partial[b * 32 + c];
  s[w][c] = t;
  __syncthreads();
  if (w)
    return;
  double sum = 0;
  for (int k = 0; k < 32; k++)
    sum += s[k][c];
  const int above =
      min(max(__popc(__ballot_sync(0xffffffff, sum > bracket[2])), 1), 31);
  const double lo = bracket[0], width = (bracket[1] - bracket[0]) / 31.0;
  const double sum_lo = __shfl_sync(0xffffffff, sum, above - 1);
  const double sum_hi = __shfl_sync(0xffffffff, sum, above);
  if (c == 0) {
    bracket[0] = lo + width * (above - 1);
    bracket[1] = lo + width * above;
    bracket[3] = sum_lo;
    bracket[4] = sum_hi;
  }
}

// ------------------------------------------------------------------------------------
// the new design at the upper multiplier of the bracket
__global__ void oc_update_kernel(const float *x, const float *base,
                                 const double *bracket, const float damping,
                                 const float move, const long n, float *x_new) {
  const float scale = exp(-damping * bracket[1]);
  for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
       k += (long)gridDim.x * blockDim.x)
    x_new[k] = oc_step(x[k], base[k], scale, move);
}

// ------------------------------------------------------------------------------------
// the constraint change at 32 multipliers over the bracket, a sum per block
__global__ void mma_dual_kernel(const float *x0, const float *low,
                                const float *upp, const float *alfa,
                                const float *beta, const float *p0,
                                const float *q0, const float *p1,
                                const float *q1, const double *bracket,
                                const long n, double *partial) {
  __shared__ float lambdas[32];
  if (threadIdx.x < 32)
    lambdas[threadIdx.x] =
        exp(bracket[0] + (bracket[1] - bracket[0]) * threadIdx.x / 31.0);
  __syncthreads();
  float sum[32];
#pragma unroll
  for (int c = 0; c < 32; c++)
    sum[c] = 0.f;
  for (long k = blockIdx.x * 256 + threadIdx.x; k < n; k += 256 * gridDim.x) {
    const float l = low[k], u = upp[k], al = alfa[k], be = beta[k];
    const float x = x0[k], p = p1[k], q = q1[k], pk = p0[k], qk = q0[k];
    const float a = p / (u - x), b = q / (x - l);
#pragma unroll
    for (int c = 0; c < 32; c++) {
      const float xc =
          mma_x(l, u, al, be, pk + lambdas[c] * p, qk + lambdas[c] * q);
      // p / (u - x) + q / (x - l) from x to xc
      sum[c] += __fdividef((xc - x) * (a * (xc - l) - b * (u - xc)),
                           (u - xc) * (xc - l));
    }
  }
  trial_sums(sum, partial);
}

// ------------------------------------------------------------------------------------
// the new design at the multiplier interpolated in the bracket
__global__ void mma_update_kernel(const float *low, const float *upp,
                                  const float *alfa, const float *beta,
                                  const float *p0, const float *q0,
                                  const float *p1, const float *q1,
                                  const double *bracket, const long n,
                                  float *x_new) {
  const double drop = bracket[3] - bracket[4];
  const double t =
      drop > 0 ? min(max((bracket[3] - bracket[2]) / drop, 0.), 1.) : 1.;
  const float lambda = exp(bracket[0] + t * (bracket[1] - bracket[0]));
  for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
       k += (long)gridDim.x * blockDim.x)
    x_new[k] = mma_x(low[k], upp[k], alfa[k], beta[k], p0[k] + lambda * p1[k],
                     q0[k] + lambda * q1[k]);
}
}
