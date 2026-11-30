// Compile-time configuration (set via -D flags from adjoint.py):
//   NDIM = 2 | 3
//   RATE                the forward's source was (x - x0) / dt
//   CORNERS_TO_CENTRES  the forward took the mean of a voxel's corners
//   CENTRES_TO_CORNERS  the forward took its transpose
//   COMPONENTS = k      k > 1 values per point, each a block of the buffers
//   MAPPED              the forward mapped its values, v the map's argument
// Prepended (adjoint.py): source_t, target_t; with MAPPED the map's constants
// and dmap_(x), its derivative

// ------------------------------------- target cotangents
// at target point j: the map's derivative at its argument times ybar
__device__ __forceinline__ source_t z_at(const target_t *__restrict__ ybar,
                                         const source_t *__restrict__ v,
                                         const long long j) {
#ifdef MAPPED
  return dmap_(v[j]) * (source_t)ybar[j];
#else
  return (source_t)ybar[j];
#endif
}

#ifdef COMPONENTS
// ------------------------------------- components
// the target's points per component, from the source's
__device__ __forceinline__ long long target_points(const long long points,
                                                   const int v1, const int v2) {
#if defined(CORNERS_TO_CENTRES) && NDIM == 2
  return (points / (v1 + 1) - 1) * v1;
#elif defined(CORNERS_TO_CENTRES)
  return (points / (v1 + 1) / (v2 + 1) - 1) * v1 * v2;
#elif defined(CENTRES_TO_CORNERS) && NDIM == 2
  return (points / v1 + 1) * (v1 + 1);
#elif defined(CENTRES_TO_CORNERS)
  return (points / v1 / v2 + 1) * (v1 + 1) * (v2 + 1);
#else
  return points;
#endif
}
#endif

// ------------------------------------- kernels
extern "C" {
// xbar += the transposed location change of z (with RATE over dt, and x0bar
// -= it), one thread per source point; v1, v2 the voxels along axes 1 and 2
// (1 in 2D)
__global__ void coupling_reverse_kernel(const target_t *__restrict__ ybar,
                                        const source_t *__restrict__ v,
                                        source_t *__restrict__ xbar,
                                        source_t *__restrict__ x0bar,
                                        const source_t dt, const long long n,
                                        const int v1, const int v2) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n)
    return;
#ifdef COMPONENTS
  // point p of component i / points, whose target block follows the others'
  const long long points = n / COMPONENTS, p = i % points;
  ybar += i / points * target_points(points, v1, v2);
  v += i / points * target_points(points, v1, v2);
#else
  const long long points = n, p = i;
#endif
#ifdef CORNERS_TO_CENTRES
  // the voxels of corner p, from the one whose far corner it is back to its own
#if NDIM == 2
  const int b = p % (v1 + 1), a = p / (v1 + 1), v0 = points / (v1 + 1) - 1;
  source_t sum = 0;
#pragma unroll
  for (int da = 1; da >= 0; --da)
#pragma unroll
    for (int db = 1; db >= 0; --db)
      if (a - da >= 0 && a - da < v0 && b - db >= 0 && b - db < v1)
        sum += z_at(ybar, v, (long long)(a - da) * v1 + b - db);
  source_t value = sum / source_t(4);
#else
  const int c = p % (v2 + 1), b = p / (v2 + 1) % (v1 + 1);
  const int a = p / (v2 + 1) / (v1 + 1);
  const int v0 = points / (v2 + 1) / (v1 + 1) - 1;
  source_t sum = 0;
#pragma unroll
  for (int da = 1; da >= 0; --da)
#pragma unroll
    for (int db = 1; db >= 0; --db)
#pragma unroll
      for (int dc = 1; dc >= 0; --dc)
        if (a - da >= 0 && a - da < v0 && b - db >= 0 && b - db < v1 &&
            c - dc >= 0 && c - dc < v2)
          sum += z_at(ybar, v, ((long long)(a - da) * v1 + b - db) * v2 + c - dc);
  source_t value = sum / source_t(8);
#endif
#elif defined(CENTRES_TO_CORNERS)
  // the corners of voxel p, from the far one (1, ..., 1) back to (0, ..., 0)
#if NDIM == 2
  const long long s0 = v1 + 1, c = p / v1 * s0 + p % v1;
  source_t sum = z_at(ybar, v, c + s0 + 1);
  sum += z_at(ybar, v, c + s0);
  sum += z_at(ybar, v, c + 1);
  sum += z_at(ybar, v, c);
  source_t value = sum / source_t(4);
#else
  const long long s1 = v2 + 1, s0 = (long long)(v1 + 1) * s1;
  const long long c = p / v2 / v1 * s0 + p / v2 % v1 * s1 + p % v2;
  source_t sum = z_at(ybar, v, c + s0 + s1 + 1);
  sum += z_at(ybar, v, c + s0 + s1);
  sum += z_at(ybar, v, c + s0 + 1);
  sum += z_at(ybar, v, c + s0);
  sum += z_at(ybar, v, c + s1 + 1);
  sum += z_at(ybar, v, c + s1);
  sum += z_at(ybar, v, c + 1);
  sum += z_at(ybar, v, c);
  source_t value = sum / source_t(8);
#endif
#else
  source_t value = z_at(ybar, v, p);
#endif
#ifdef RATE
  value /= dt;
  x0bar[i] -= value;
#endif
  xbar[i] += value;
}
}
