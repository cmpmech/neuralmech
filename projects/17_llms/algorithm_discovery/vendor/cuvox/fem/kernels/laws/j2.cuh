// J2 plasticity with linear isotropic hardening at small strain, of a unit
// Young's modulus: the deviatoric stress s = 2 MU (dev eps - eps_p) at the
// Gauss points by radial return onto |s| = sqrt(2/3) (YIELD + HARDENING alpha),
// the pressure BULK tr eps at the voxel centre (selective reduced integration,
// free of volumetric locking); NDIM = 2 is plane strain. W is the incremental
// potential of the step from the committed history s: eps_p 11, 22, 33 (23,
// 13 in 3D), 12 (tensor components), then alpha. Prepended: MU, BULK, YIELD,
// HARDENING, real and STATE.

#define NDEV (NDIM == 2 ? 4 : 6) // deviator components: 11, 22, 33, then shear
static_assert(STATE == NDEV + 1, "j2.cuh keeps eps_p and alpha per point");
#define LAW_CENTRE

// the deviator e of the symmetric part of G, 33 a diagonal entry in 2D
__device__ __forceinline__ void deviator(const real (&G)[NG], real (&e)[NDEV]) {
#if NDIM == 2
  const real third = (G[0] + G[3]) / 3;
  e[0] = G[0] - third;
  e[1] = G[3] - third;
  e[2] = -third;
  e[3] = (G[1] + G[2]) / 2;
#else
  const real third = (G[0] + G[4] + G[8]) / 3;
  e[0] = G[0] - third;
  e[1] = G[4] - third;
  e[2] = G[8] - third;
  e[3] = (G[5] + G[7]) / 2;
  e[4] = (G[2] + G[6]) / 2;
  e[5] = (G[1] + G[3]) / 2;
#endif
}

// a : b of two deviators, their shear entries twice
__device__ __forceinline__ real contract(const real (&a)[NDEV],
                                         const real (&b)[NDEV]) {
  real t = (real)0.;
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    t += (k < 3 ? (real)1. : (real)2.) * a[k] * b[k];
  return t;
}

// P[i NDIM + j] = the in-plane entries of the symmetric tensor of t and the
// pressure p on its diagonal
__device__ __forceinline__ void tensor(const real (&t)[NDEV], const real p,
                                       real (&P)[NG]) {
#if NDIM == 2
  P[0] = t[0] + p;
  P[1] = P[2] = t[3];
  P[3] = t[1] + p;
#else
  P[0] = t[0] + p;
  P[4] = t[1] + p;
  P[8] = t[2] + p;
  P[5] = P[7] = t[3];
  P[2] = P[6] = t[4];
  P[1] = P[3] = t[5];
#endif
}

// the radial return of G from the history s: the trial deviator t, its norm,
// the plastic increment returned (0 where elastic)
__device__ __forceinline__ real radial_return(const real (&G)[NG],
                                              const real (&s)[STATE],
                                              real (&t)[NDEV], real &norm) {
  real e[NDEV];
  deviator(G, e);
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    t[k] = 2 * MU * (e[k] - s[k]);
  norm = sqrt(contract(t, t));
  const real f = norm - sqrt((real)2. / 3) * (YIELD + HARDENING * s[NDEV]);
  return fmax(f, (real)0.) / (2 * MU + 2 * HARDENING / 3);
}

// W, the incremental potential |s|^2 / (4 MU) + HARDENING alpha^2 / 2 + the
// dissipation sqrt(2/3) YIELD dgamma, and P = s
__device__ __forceinline__ real law_stress(const real (&G)[NG],
                                           const real (&s)[STATE],
                                           real (&P)[NG]) {
  real t[NDEV], norm;
  const real dgamma = radial_return(G, s, t, norm);
  const real scale = dgamma > (real)0. ? (real)1. - 2 * MU * dgamma / norm
                                       : (real)1.; // norm > 0 where plastic
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    t[k] *= scale;
  tensor(t, (real)0., P);
  const real r = norm - 2 * MU * dgamma, root = sqrt((real)2. / 3);
  const real alpha = s[NDEV] + root * dgamma;
  return r * r / (4 * MU) + HARDENING * alpha * alpha / 2 +
         root * YIELD * dgamma;
}

// dP = 2 MU (theta de - bar (n : de) n), the consistent tangent of the return
__device__ __forceinline__ void law_increment(const real (&G)[NG],
                                              const real (&s)[STATE],
                                              const real (&dG)[NG],
                                              real (&dP)[NG]) {
  real n[NDEV], de[NDEV], norm;
  const real dgamma = radial_return(G, s, n, norm);
  const real inv = dgamma > (real)0. ? (real)1. / norm : (real)0.;
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    n[k] *= inv;
  deviator(dG, de);
  const real theta = (real)1. - 2 * MU * dgamma * inv;
  const real bar =
      dgamma > (real)0.
          ? (real)1. / ((real)1. + HARDENING / (3 * MU)) - 1 + theta
          : (real)0.;
  const real nde = contract(n, de);
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    de[k] = 2 * MU * (theta * de[k] - bar * nde * n[k]);
  tensor(de, (real)0., dP);
}

// s advanced to G: eps_p += dgamma n, alpha += sqrt(2/3) dgamma
__device__ __forceinline__ void law_commit(const real (&G)[NG],
                                           real (&s)[STATE]) {
  real t[NDEV], norm;
  const real dgamma = radial_return(G, s, t, norm);
  const real step = dgamma > (real)0. ? dgamma / norm : (real)0.;
#pragma unroll
  for (int k = 0; k < NDEV; k++)
    s[k] += step * t[k];
  s[NDEV] += sqrt((real)2. / 3) * dgamma;
}

// the centre's W = BULK (tr G)^2 / 2 and P = BULK tr G I
__device__ __forceinline__ real law_centre_stress(const real (&G)[NG],
                                                  real (&P)[NG]) {
  const real zero[NDEV] = {};
  const real p = BULK * (NDIM == 2 ? G[0] + G[3] : G[0] + G[4] + G[8]);
  tensor(zero, p, P);
  return p * p / (2 * BULK);
}

// dP = BULK tr dG I
__device__ __forceinline__ void law_centre_increment(const real (&G)[NG],
                                                     const real (&dG)[NG],
                                                     real (&dP)[NG]) {
  law_centre_stress(dG, dP);
}
