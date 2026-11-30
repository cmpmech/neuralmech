// The bilinear shape functions of a voxel's unit square, in double, prepended
// to placement.cu and to the transfers of coupling.cu: corner a of a voxel is
// (a >> 1, a & 1) along axes 0 and 1.

// N_a at the local coordinates (xi0, xi1)
__device__ __forceinline__ double shape(const int a, const double xi0,
                                        const double xi1) {
  return ((a >> 1) ? xi0 : 1 - xi0) * ((a & 1) ? xi1 : 1 - xi1);
}
