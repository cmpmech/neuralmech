// Compressible neo-Hooke, total Lagrangian, of a unit Young's modulus:
//   W = mu (tr C - 3) / 2 - mu ln J + lambda (ln J)^2 / 2
// in the terms of H = grad u, free of the cancellation of F = I + H at small
// strain; NDIM = 2 is plane strain. Prepended: LAMBDA, MU and real.

// J - 1 and F^-1 of F = I + H
__device__ __forceinline__ real inverse(const real (&H)[NG], real (&Fi)[NG]) {
#if NDIM == 2
  const real Jm1 = H[0] + H[3] + H[0] * H[3] - H[1] * H[2];
  const real s = (real)1. / ((real)1. + Jm1);
  Fi[0] = ((real)1. + H[3]) * s;
  Fi[1] = -H[1] * s;
  Fi[2] = -H[2] * s;
  Fi[3] = ((real)1. + H[0]) * s;
#else
  const real minors = H[0] * H[4] - H[1] * H[3] + H[0] * H[8] - H[2] * H[6] +
                      H[4] * H[8] - H[5] * H[7];
  const real det = H[0] * (H[4] * H[8] - H[5] * H[7]) -
                   H[1] * (H[3] * H[8] - H[5] * H[6]) +
                   H[2] * (H[3] * H[7] - H[4] * H[6]);
  const real Jm1 = H[0] + H[4] + H[8] + minors + det;
  const real s = (real)1. / ((real)1. + Jm1);
  const real a = (real)1. + H[0], b = (real)1. + H[4], c = (real)1. + H[8];
  Fi[0] = (b * c - H[5] * H[7]) * s;
  Fi[1] = (H[2] * H[7] - H[1] * c) * s;
  Fi[2] = (H[1] * H[5] - H[2] * b) * s;
  Fi[3] = (H[5] * H[6] - H[3] * c) * s;
  Fi[4] = (a * c - H[2] * H[6]) * s;
  Fi[5] = (H[2] * H[3] - a * H[5]) * s;
  Fi[6] = (H[3] * H[7] - b * H[6]) * s;
  Fi[7] = (H[1] * H[6] - a * H[7]) * s;
  Fi[8] = (a * b - H[1] * H[3]) * s;
#endif
  return Jm1;
}

// W, INFINITY where J <= 0, and P = dW/dH = mu (H + H^T F^-T) + lambda ln J
// F^-T
__device__ __forceinline__ real law_stress(const real (&H)[NG], real (&P)[NG]) {
  real Fi[NG];
  const real Jm1 = inverse(H, Fi);
  if (!(Jm1 > -(real)1.)) {
#pragma unroll
    for (int j = 0; j < NG; j++)
      P[j] = (real)0.;
    return __int_as_float(0x7f800000);
  }
  const real lnJ = log1p(Jm1);
  real W = (real)0.;
#pragma unroll
  for (int i = 0; i < NDIM; i++) {
    W += H[i * NDIM + i];
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.; // (H^T F^-T)_ij = sum_k H_ki Fi_jk
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += H[k * NDIM + i] * Fi[j * NDIM + k];
      P[i * NDIM + j] =
          MU * (H[i * NDIM + j] + t) + LAMBDA * lnJ * Fi[j * NDIM + i];
      W += (real)0.5 * H[i * NDIM + j] * H[i * NDIM + j];
    }
  }
  return MU * (W - lnJ) + (real)0.5 * LAMBDA * lnJ * lnJ;
}

// dP = mu dH + lambda (F^-T : dH) F^-T + (mu - lambda ln J) F^-T dH^T F^-T
__device__ __forceinline__ void
law_increment(const real (&H)[NG], const real (&dH)[NG], real (&dP)[NG]) {
  real Fi[NG], A[NG];
  const real lnJ = log1p(inverse(H, Fi));
  real trace = (real)0.; // tr(F^-1 dH)
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.; // (F^-1 dH)_ij
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += Fi[i * NDIM + k] * dH[k * NDIM + j];
      A[i * NDIM + j] = t;
      trace += i == j ? t : (real)0.;
    }
  const real g = MU - LAMBDA * lnJ;
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.; // (F^-1 dH F^-1)_ji
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += A[j * NDIM + k] * Fi[k * NDIM + i];
      dP[i * NDIM + j] =
          MU * dH[i * NDIM + j] + (LAMBDA * trace) * Fi[j * NDIM + i] + g * t;
    }
}
