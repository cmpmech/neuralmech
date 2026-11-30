// The regularized p-Laplacian of one field, a unit coefficient:
//   W = (EPS^2 + |G|^2)^(P_EXP / 2) / P_EXP
// (nonlinear conduction, flux s^(P_EXP - 2) G with s^2 = EPS^2 + |G|^2).
// Prepended: P_EXP, EPS and real.

// W and the flux P = dW/dG
__device__ __forceinline__ real law_stress(const real (&G)[NG], real (&P)[NG]) {
  real s2 = EPS * EPS;
#pragma unroll
  for (int j = 0; j < NG; j++)
    s2 += G[j] * G[j];
  const real k = pow(s2, (P_EXP - 2) / 2);
#pragma unroll
  for (int j = 0; j < NG; j++)
    P[j] = k * G[j];
  return k * s2 / P_EXP;
}

// dP = s^(P_EXP - 2) (dG + (P_EXP - 2) (G . dG) / s^2 G)
__device__ __forceinline__ void
law_increment(const real (&G)[NG], const real (&dG)[NG], real (&dP)[NG]) {
  real s2 = EPS * EPS, gd = 0;
#pragma unroll
  for (int j = 0; j < NG; j++) {
    s2 += G[j] * G[j];
    gd += G[j] * dG[j];
  }
  const real k = pow(s2, (P_EXP - 2) / 2), c = (P_EXP - 2) * gd / s2;
#pragma unroll
  for (int j = 0; j < NG; j++)
    dP[j] = k * (dG[j] + c * G[j]);
}
