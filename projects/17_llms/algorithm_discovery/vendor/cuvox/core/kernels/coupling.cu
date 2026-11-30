// Compile-time configuration (set via -D flags from coupling.py):
//   NDIM = 2 | 3
//   RATE              the source is (x - x0) / dt, at every point it reads
//   CORNERS_TO_CENTRES  the mean of a voxel's corners (degree 1), else point to point
//   CENTRES_TO_CORNERS  its transpose: a corner's voxels over 2^NDIM
//   COMPONENTS = k    k > 1 values per point, each a block of the buffers
//   SAMPLED           a body's corners interpolated at the centres it covers
//   SPREAD            the centres summed onto the corners of the body's voxels
// Prepended (coupling.py): source_t, target_t, the map's constants and map_(x);
// with SAMPLED or SPREAD bilinear.cuh

// ------------------------------------- source values
__device__ __forceinline__ source_t source_at(const source_t *__restrict__ x,
                                              const source_t *__restrict__ x0,
                                              const source_t dt,
                                              const long long i) {
#ifdef RATE
  return (x[i] - x0[i]) / dt;
#else
  return x[i];
#endif
}

#ifdef COMPONENTS
// ------------------------------------- components
// the source's points per component, from the target's
__device__ __forceinline__ long long source_points(const long long points,
                                                   const int v1, const int v2) {
#if defined(CORNERS_TO_CENTRES) && NDIM == 2
  return (points / v1 + 1) * (v1 + 1);
#elif defined(CORNERS_TO_CENTRES)
  return (points / v1 / v2 + 1) * (v1 + 1) * (v2 + 1);
#elif defined(CENTRES_TO_CORNERS) && NDIM == 2
  return (points / (v1 + 1) - 1) * v1;
#elif defined(CENTRES_TO_CORNERS)
  return (points / (v1 + 1) / (v2 + 1) - 1) * v1 * v2;
#else
  return points;
#endif
}
#endif

#if !defined(SAMPLED) && !defined(SPREAD)
// ------------------------------------- kernels
extern "C" {
// y = map(the location change of x), one thread per target point; v1, v2 the
// voxels along axes 1 and 2 (1 in 2D)
__global__ void coupling_kernel(const source_t *__restrict__ x,
                                const source_t *__restrict__ x0,
                                target_t *__restrict__ y, const source_t dt,
                                const long long n, const int v1, const int v2) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n)
    return;
#ifdef COMPONENTS
  // point p of component i / points, whose source block follows the others'
  const long long points = n / COMPONENTS, p = i % points;
  x += i / points * source_points(points, v1, v2);
  x0 += i / points * source_points(points, v1, v2);
#else
  const long long points = n, p = i;
#endif
#ifdef CORNERS_TO_CENTRES
  // the corners from the far one (1, ..., 1) back to (0, ..., 0)
#if NDIM == 2
  const long long s0 = v1 + 1, c = p / v1 * s0 + p % v1;
  source_t sum = source_at(x, x0, dt, c + s0 + 1);
  sum += source_at(x, x0, dt, c + s0);
  sum += source_at(x, x0, dt, c + 1);
  sum += source_at(x, x0, dt, c);
  const source_t value = sum / source_t(4);
#else
  const long long s1 = v2 + 1, s0 = (long long)(v1 + 1) * s1;
  const long long c = p / v2 / v1 * s0 + p / v2 % v1 * s1 + p % v2;
  source_t sum = source_at(x, x0, dt, c + s0 + s1 + 1);
  sum += source_at(x, x0, dt, c + s0 + s1);
  sum += source_at(x, x0, dt, c + s0 + 1);
  sum += source_at(x, x0, dt, c + s0);
  sum += source_at(x, x0, dt, c + s1 + 1);
  sum += source_at(x, x0, dt, c + s1);
  sum += source_at(x, x0, dt, c + 1);
  sum += source_at(x, x0, dt, c);
  const source_t value = sum / source_t(8);
#endif
#elif defined(CENTRES_TO_CORNERS)
  // the voxels of corner p, from the one whose far corner it is back to its own
#if NDIM == 2
  const int b = p % (v1 + 1), a = p / (v1 + 1), v0 = points / (v1 + 1) - 1;
  source_t sum = 0;
#pragma unroll
  for (int da = 1; da >= 0; --da)
#pragma unroll
    for (int db = 1; db >= 0; --db)
      if (a - da >= 0 && a - da < v0 && b - db >= 0 && b - db < v1)
        sum += source_at(x, x0, dt, (long long)(a - da) * v1 + b - db);
  const source_t value = sum / source_t(4);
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
          sum += source_at(x, x0, dt,
                           ((long long)(a - da) * v1 + b - db) * v2 + c - dc);
  const source_t value = sum / source_t(8);
#endif
#else
  const source_t value = source_at(x, x0, dt, p);
#endif
  y[i] = (target_t)map_(value);
}
}
#endif

#ifdef SAMPLED
// ------------------------------------- transfers
extern "C" {
// y at each centre p of a placement's grid: the source at the corners of the
// body voxel covering p, interpolated at its local coordinates, else 0; voxel,
// local, boxes the placement's tables, V1 its grid's voxels along axis 1, B0,
// B1 its body's
__global__ void
coupling_kernel(const source_t *__restrict__ x, const source_t *__restrict__ x0,
                target_t *__restrict__ y, const source_t dt, const long long n,
                const int *__restrict__ voxel, const double *__restrict__ local,
                const int *__restrict__ boxes, const long long centres,
                const int V1, const int B0, const int B1) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const long long p = i % centres;
  const long long block = i / centres * ((long long)(B0 + 1) * (B1 + 1));
  const int e = voxel[p];
  source_t value = 0;
  if (e >= 0) {
    const long long k = (long long)(e / B1) * (B1 + 1) + e % B1; // corner 0
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const long long c = block + k + (a >> 1) * (B1 + 1) + (a & 1);
      const source_t N = (source_t)shape(a, local[p], local[centres + p]);
      value += N * source_at(x, x0, dt, c);
    }
  }
  y[i] = (target_t)map_(value);
}
}
#endif

#ifdef SPREAD
// ------------------------------------- transfers
extern "C" {
// y at each corner of a placement's body: the source at the centres its voxels
// won, each weighed by the corner's shape function there, the voxels from the
// one whose far corner it is back to its own; the transpose of SAMPLED
__global__ void
coupling_kernel(const source_t *__restrict__ x, const source_t *__restrict__ x0,
                target_t *__restrict__ y, const source_t dt, const long long n,
                const int *__restrict__ voxel, const double *__restrict__ local,
                const int *__restrict__ boxes, const long long centres,
                const int V1, const int B0, const int B1) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const long long corners = (long long)(B0 + 1) * (B1 + 1), q = i % corners;
  const long long block = i / corners * centres;
  const int k0 = q / (B1 + 1), k1 = q % (B1 + 1), nb = B0 * B1;
  source_t value = 0;
#pragma unroll
  for (int a = 3; a >= 0; --a) {
    const int e0 = k0 - (a >> 1), e1 = k1 - (a & 1), e = e0 * B1 + e1;
    if (e0 < 0 || e0 >= B0 || e1 < 0 || e1 >= B1)
      continue;
    for (int c0 = boxes[e]; c0 <= boxes[2 * nb + e]; ++c0)
      for (int c1 = boxes[nb + e]; c1 <= boxes[3 * nb + e]; ++c1) {
        const long long p = (long long)c0 * V1 + c1;
        if (voxel[p] != e)
          continue;
        const source_t N = (source_t)shape(a, local[p], local[centres + p]);
        value += N * source_at(x, x0, dt, block + p);
      }
  }
  y[i] = (target_t)map_(value);
}
}
#endif
