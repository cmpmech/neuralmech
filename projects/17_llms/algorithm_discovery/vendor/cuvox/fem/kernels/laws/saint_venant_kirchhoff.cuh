// St. Venant-Kirchhoff, total Lagrangian, of a unit Young's modulus:
//   W = mu E : E + lambda (tr E)^2 / 2,  E = (H + H^T + H^T H) / 2
// finite whatever J; NDIM = 2 is plane strain. Prepended: LAMBDA, MU and real.

// the Green strain E of H, its trace, and S = 2 mu E + lambda tr E I
__device__ __forceinline__ real green(const real (&H)[NG], real (&E)[NG],
                                      real (&S)[NG]) {
  real trace = (real)0.;
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = (real)0.; // (H^T H)_ij
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += H[k * NDIM + i] * H[k * NDIM + j];
      E[i * NDIM + j] = (real)0.5 * (H[i * NDIM + j] + H[j * NDIM + i] + t);
      trace += i == j ? E[i * NDIM + j] : (real)0.;
    }
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++)
      S[i * NDIM + j] =
          2 * MU * E[i * NDIM + j] + (i == j ? LAMBDA * trace : (real)0.);
  return trace;
}

// W and P = F S = S + H S
__device__ __forceinline__ real law_stress(const real (&H)[NG], real (&P)[NG]) {
  real E[NG], S[NG];
  const real trace = green(H, E, S);
  real W = (real)0.;
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = S[i * NDIM + j]; // (F S)_ij
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += H[i * NDIM + k] * S[k * NDIM + j];
      P[i * NDIM + j] = t;
      W += MU * E[i * NDIM + j] * E[i * NDIM + j];
    }
  return W + (real)0.5 * LAMBDA * trace * trace;
}

// dP = dH S + F dS, dS = 2 mu dE + lambda tr dE I, dE = sym(F^T dH)
__device__ __forceinline__ void
law_increment(const real (&H)[NG], const real (&dH)[NG], real (&dP)[NG]) {
  real E[NG], S[NG], dS[NG];
  green(H, E, S);
  real trace = (real)0.; // tr dE
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = dH[i * NDIM + j] + dH[j * NDIM + i]; // 2 dE_ij
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += H[k * NDIM + i] * dH[k * NDIM + j] +
             dH[k * NDIM + i] * H[k * NDIM + j];
      dS[i * NDIM + j] = MU * t;
      trace += i == j ? (real)0.5 * t : (real)0.;
    }
#pragma unroll
  for (int i = 0; i < NDIM; i++)
    dS[i * NDIM + i] += LAMBDA * trace;
#pragma unroll
  for (int i = 0; i < NDIM; i++)
#pragma unroll
    for (int j = 0; j < NDIM; j++) {
      real t = dS[i * NDIM + j];
#pragma unroll
      for (int k = 0; k < NDIM; k++)
        t += dH[i * NDIM + k] * S[k * NDIM + j] +
             H[i * NDIM + k] * dS[k * NDIM + j];
      dP[i * NDIM + j] = t;
    }
}
