#ifndef __H2PACK_ND_KERNELS_H__
#define __H2PACK_ND_KERNELS_H__

// Kernels for points of any dimension n >= 1. The dimension is not fixed in the code:
// it is read from the kernel parameter array, which must be
//     param[0] = n (the point dimension, stored as a DTYPE)
//     param[1] = l (inverse length scale, same meaning as in the 2D / 3D kernels)
// With r = |x - y| (Euclidean distance in R^n):
//     Gaussian_ND    : K(x,y) = exp(-l * r^2)
//     Expon_ND       : K(x,y) = exp(-l * r)
//     Matern32_ND    : K(x,y) = (1 + sqrt(3) * l * r) * exp(-sqrt(3) * l * r)
//     Matern52_ND    : K(x,y) = (1 + sqrt(5) * l * r + 5/3 * l^2 * r^2) * exp(-sqrt(5) * l * r)
// These are the formulas of the 2D / 3D kernels of H2Pack, with the same parameter l.
// Coordinate layout: coord[k * ld + i] is the k-th coordinate of point i (k = 0, ..., n-1).
// The *_krnl_bimv_flop_base constants count the flops of one kernel evaluation in bimv
// without the distance; the total is base + 3 * n (statistics only).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "H2Pack_config.h"
#include "ASTER/include/aster.h"

#ifndef KRNL_EVAL_PARAM
#define KRNL_EVAL_PARAM \
    const DTYPE *coord0, const int ld0, const int n0, \
    const DTYPE *coord1, const int ld1, const int n1, \
    const void *param, DTYPE * __restrict mat, const int ldm
#endif

#ifndef KRNL_BIMV_PARAM
#define KRNL_BIMV_PARAM \
    const DTYPE *coord0, const int ld0, const int n0,            \
    const DTYPE *coord1, const int ld1, const int n1,            \
    const void *param, const DTYPE *x_in_0, const DTYPE *x_in_1, \
    DTYPE * __restrict x_out_0, DTYPE * __restrict x_out_1
#endif

#ifndef NSQRT3
#define NSQRT3 -1.7320508075688772
#endif
#ifndef NSQRT5
#define NSQRT5 -2.2360679774997896
#endif
#ifndef _1o3
#define _1o3    0.3333333333333333
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Dimension stored in param[0]; a non-integer or non-positive value is a usage error
static inline int H2P_ND_krnl_dim(const DTYPE *param_)
{
    const int dim = (int) param_[0];
    if (dim < 1 || (DTYPE) dim != param_[0])
    {
        fprintf(stderr, "[FATAL] ND kernel: param[0] must be the point dimension (integer >= 1), got %g\n", (double) param_[0]);
        fflush(stderr);
        abort();
    }
    return dim;
}

// Squared distances between point i of coord0 and points j, ..., j + SIMD_LEN - 1 of coord1
#define ND_R2_VEC(load_fn, i, j, r2)                                    \
    do {                                                                \
        r2 = vec_zero_t();                                              \
        for (int k = 0; k < dim; k++)                                   \
        {                                                               \
            vec_t d_ = vec_sub_t(vec_bcast_t(coord0 + k * ld0 + (i)),   \
                                 load_fn(coord1 + k * ld1 + (j)));      \
            r2 = vec_fmadd_t(d_, d_, r2);                               \
        }                                                               \
    } while (0)

// Squared distance between point i of coord0 and point j of coord1
#define ND_R2_SCALAR(i, j, r2)                                          \
    do {                                                                \
        r2 = 0.0;                                                       \
        for (int k = 0; k < dim; k++)                                   \
        {                                                               \
            DTYPE d_ = coord0[k * ld0 + (i)] - coord1[k * ld1 + (j)];   \
            r2 += d_ * d_;                                              \
        }                                                               \
    } while (0)

// Generate the eval and bimv functions of a radial kernel.
// VEC_F(r2) / SCALAR_F(r2) give the kernel value from the squared distance r2 (vec_t / DTYPE),
// SETUP declares the constants they use (from l = param_[1]).
#define H2P_ND_RADIAL_KERNEL(NAME, SETUP, VEC_F, SCALAR_F)                          \
static void NAME##_ND_eval_intrin_t(KRNL_EVAL_PARAM)                                \
{                                                                                   \
    const DTYPE *param_ = (DTYPE*) param;                                           \
    const int dim = H2P_ND_krnl_dim(param_);                                        \
    const DTYPE l = param_[1];                                                      \
    SETUP                                                                           \
    const int n1_vec = (n1 / SIMD_LEN) * SIMD_LEN;                                  \
    for (int i = 0; i < n0; i++)                                                    \
    {                                                                               \
        DTYPE *mat_irow = mat + i * ldm;                                            \
        for (int j = 0; j < n1_vec; j += SIMD_LEN)                                  \
        {                                                                           \
            vec_t r2;                                                               \
            ND_R2_VEC(vec_loadu_t, i, j, r2);                                       \
            vec_storeu_t(mat_irow + j, VEC_F(r2));                                  \
        }                                                                           \
        for (int j = n1_vec; j < n1; j++)                                           \
        {                                                                           \
            DTYPE r2;                                                               \
            ND_R2_SCALAR(i, j, r2);                                                 \
            mat_irow[j] = SCALAR_F(r2);                                             \
        }                                                                           \
    }                                                                               \
}                                                                                   \
                                                                                    \
/* Same contract as the 3D bimv kernels: n0 is even, n1 is a multiple of     */    \
/* SIMD_LEN, coord1, x_in_0 and x_out_1 are aligned (H2P_ext_krnl_bimv pads). */    \
static void NAME##_ND_krnl_bimv_intrin_t(KRNL_BIMV_PARAM)                           \
{                                                                                   \
    const DTYPE *param_ = (DTYPE*) param;                                           \
    const int dim = H2P_ND_krnl_dim(param_);                                        \
    const DTYPE l = param_[1];                                                      \
    SETUP                                                                           \
    for (int i = 0; i < n0; i += 2)                                                 \
    {                                                                               \
        vec_t sum_v0 = vec_zero_t();                                                \
        vec_t sum_v1 = vec_zero_t();                                                \
        const vec_t x_in_1_i0v = vec_bcast_t(x_in_1 + i);                           \
        const vec_t x_in_1_i1v = vec_bcast_t(x_in_1 + i + 1);                       \
        for (int j = 0; j < n1; j += SIMD_LEN)                                      \
        {                                                                           \
            vec_t r20, r21;                                                         \
            ND_R2_VEC(vec_load_t, i,     j, r20);                                   \
            ND_R2_VEC(vec_load_t, i + 1, j, r21);                                   \
            r20 = VEC_F(r20);                                                       \
            r21 = VEC_F(r21);                                                       \
            vec_t d0 = vec_load_t(x_in_0 + j);                                      \
            vec_t d1 = vec_load_t(x_out_1 + j);                                     \
            sum_v0 = vec_fmadd_t(d0, r20, sum_v0);                                  \
            sum_v1 = vec_fmadd_t(d0, r21, sum_v1);                                  \
            d1 = vec_fmadd_t(x_in_1_i0v, r20, d1);                                  \
            d1 = vec_fmadd_t(x_in_1_i1v, r21, d1);                                  \
            vec_store_t(x_out_1 + j, d1);                                           \
        }                                                                           \
        x_out_0[i]   += vec_reduce_add_t(sum_v0);                                   \
        x_out_0[i+1] += vec_reduce_add_t(sum_v1);                                   \
    }                                                                               \
}

// ====================   Gaussian Kernel   =================== //
// K = exp(-l * r^2)
const int Gaussian_ND_krnl_bimv_flop_base = 8;
#define GAUSS_ND_SETUP  const vec_t neg_l_v = vec_set1_t(-l); const DTYPE neg_l = -l; (void) neg_l_v; (void) neg_l;
#define GAUSS_ND_VEC(r2)     vec_exp_t(vec_mul_t(neg_l_v, (r2)))
#define GAUSS_ND_SCALAR(r2)  exp(neg_l * (r2))
H2P_ND_RADIAL_KERNEL(Gaussian, GAUSS_ND_SETUP, GAUSS_ND_VEC, GAUSS_ND_SCALAR)

// ==================   Exponential Kernel   ================== //
// K = exp(-l * r)
const int Expon_ND_krnl_bimv_flop_base = 9;
#define EXPON_ND_SETUP  const vec_t neg_l_v = vec_set1_t(-l); const DTYPE neg_l = -l; (void) neg_l_v; (void) neg_l;
#define EXPON_ND_VEC(r2)     vec_exp_t(vec_mul_t(neg_l_v, vec_sqrt_t(r2)))
#define EXPON_ND_SCALAR(r2)  exp(neg_l * sqrt(r2))
H2P_ND_RADIAL_KERNEL(Expon, EXPON_ND_SETUP, EXPON_ND_VEC, EXPON_ND_SCALAR)

// ===================   Matern 3/2 Kernel   ================== //
// t = -sqrt(3) * l * r,  K = (1 - t) * exp(t)
const int Matern32_ND_krnl_bimv_flop_base = 11;
static inline vec_t Matern32_ND_vec(const vec_t r2, const vec_t nsqrt3_l_v, const vec_t v_1)
{
    vec_t t = vec_mul_t(nsqrt3_l_v, vec_sqrt_t(r2));
    return vec_mul_t(vec_sub_t(v_1, t), vec_exp_t(t));
}
static inline DTYPE Matern32_ND_scalar(const DTYPE r2, const DTYPE nsqrt3_l)
{
    DTYPE t = nsqrt3_l * sqrt(r2);
    return (1.0 - t) * exp(t);
}
#define M32_ND_SETUP  const DTYPE nsqrt3_l = NSQRT3 * l; const vec_t nsqrt3_l_v = vec_set1_t(nsqrt3_l); \
                      const vec_t v_1 = vec_set1_t(1.0); (void) nsqrt3_l; (void) nsqrt3_l_v; (void) v_1;
#define M32_ND_VEC(r2)     Matern32_ND_vec((r2), nsqrt3_l_v, v_1)
#define M32_ND_SCALAR(r2)  Matern32_ND_scalar((r2), nsqrt3_l)
H2P_ND_RADIAL_KERNEL(Matern32, M32_ND_SETUP, M32_ND_VEC, M32_ND_SCALAR)

// ===================   Matern 5/2 Kernel   ================== //
// t = -sqrt(5) * l * r,  K = (1 - t + t^2 / 3) * exp(t)
const int Matern52_ND_krnl_bimv_flop_base = 14;
static inline vec_t Matern52_ND_vec(const vec_t r2, const vec_t nsqrt5_l_v, const vec_t v_1, const vec_t v_1o3)
{
    vec_t t   = vec_mul_t(nsqrt5_l_v, vec_sqrt_t(r2));
    vec_t val = vec_fmadd_t(v_1o3, vec_mul_t(t, t), vec_sub_t(v_1, t));
    return vec_mul_t(val, vec_exp_t(t));
}
static inline DTYPE Matern52_ND_scalar(const DTYPE r2, const DTYPE nsqrt5_l)
{
    DTYPE t = nsqrt5_l * sqrt(r2);
    return (1.0 - t + _1o3 * t * t) * exp(t);
}
#define M52_ND_SETUP  const DTYPE nsqrt5_l = NSQRT5 * l; const vec_t nsqrt5_l_v = vec_set1_t(nsqrt5_l); \
                      const vec_t v_1 = vec_set1_t(1.0); const vec_t v_1o3 = vec_set1_t(_1o3); \
                      (void) nsqrt5_l; (void) nsqrt5_l_v; (void) v_1; (void) v_1o3;
#define M52_ND_VEC(r2)     Matern52_ND_vec((r2), nsqrt5_l_v, v_1, v_1o3)
#define M52_ND_SCALAR(r2)  Matern52_ND_scalar((r2), nsqrt5_l)
H2P_ND_RADIAL_KERNEL(Matern52, M52_ND_SETUP, M52_ND_VEC, M52_ND_SCALAR)

#ifdef __cplusplus
}
#endif

#endif
