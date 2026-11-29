#ifndef __H2PACK_CONFIG_H__
#define __H2PACK_CONFIG_H__

// Parameters used in H2Pack

#define DOUBLE_SIZE     8
#define FLOAT_SIZE      4

#ifndef DTYPE_SIZE
#define DTYPE_SIZE      DOUBLE_SIZE     // Matrix data type: double or float
#endif

#if DTYPE_SIZE == DOUBLE_SIZE           // Marcos for double data type
#define DTYPE           double          // Data type
#define DTYPE_FMTSTR    "%lf"           // Data type format string
#define DABS            fabs            // Abs function
#define DLOG            log             // Natural logarithm function
#define DLOG2           log2            // Base-2 logarithm function
#define DEXP            exp             // Exponential function
#define DPOW            pow             // Power function
#define DSQRT           sqrt            // Sqrt function
#define DSIN            sin             // Sine function
#define DCOS            cos             // Cosine function
#define DERF            erf             // Erf function
#define DERFC           erfc            // Erfc function
#define DFLOOR          floor           // Floor function
#define DROUND          round           // Rounding function
#define DCEIL           ceil            // Ceiling function
#define DFMOD           fmod            // Floating point remainder function
#define CBLAS_NRM2      cblas_dnrm2     // CBLAS vector 2-norm 
#define CBLAS_DOT       cblas_ddot      // CBLAS vector dot product
#define CBLAS_GEMV      cblas_dgemv     // CBLAS matrix-vector multiplication
#define CBLAS_GEMM      cblas_dgemm     // CBLAS matrix-matrix multiplication
#define CBLAS_SYRK      cblas_dsyrk     // CBLAS symmetric rank-k update
#define CBLAS_TRSM      cblas_dtrsm     // CBLAS triangle solve
#define CBLAS_TRMM      cblas_dtrmm     // CBLAS triangle matrix multiplication
#define LAPACK_GETRF    LAPACKE_dgetrf  // LAPACK LU factorization
#define LAPACK_GETRS    LAPACKE_dgetrs  // LAPACK linear system solve using LU factorization
#define LAPACK_GETRI    LAPACKE_dgetri  // LAPACK LU inverse matrix
#define LAPACK_POTRF    LAPACKE_dpotrf  // LAPACK Cholesky factorization
#define LAPACK_POTRS    LAPACKE_dpotrs  // LAPACK linear system solve using Cholesky factorization
#define LAPACK_POTRI    LAPACKE_dpotri  // LAPACK Cholesky inverse matrix
#define LAPACK_GEQRF    LAPACKE_dgeqrf  // LAPACK QR factorization
#define LAPACK_GEQPF    LAPACKE_dgeqpf  // LAPACK QR factorization with column pivoting
#define LAPACK_ORGQR    LAPACKE_dorgqr  // LAPACK QR Q matrix explicitly construction
#define LAPACK_ORMQR    LAPACKE_dormqr  // LAPACK QR Q matrix multiples another matrix
#define LAPACK_SYEVD    LAPACKE_dsyevd  // LAPACK eigenvalue decomposition
#define LAPACK_GESVD    LAPACKE_dgesvd  // LAPACK singular value decomposition
#define N_DTYPE_64B     8               // 8 double == 64 bytes, for alignment
#define SIMD_LEN        SIMD_LEN_D      // SIMD vector length
#define D_EPS           DBL_EPSILON     // Double precision machine epsilon
#define ASTER_DTYPE_DOUBLE
#endif


#if DTYPE_SIZE == FLOAT_SIZE            // Marcos for float data type
#define DTYPE           float
#define DTYPE_FMTSTR    "%f"
#define DABS            fabsf
#define DLOG            logf
#define DLOG2           log2f
#define DEXP            expf
#define DPOW            powf
#define DSQRT           sqrtf
#define DSIN            sinf
#define DCOS            cosf
#define DERF            erff
#define DERFC           erfcf
#define DFLOOR          floorf
#define DROUND          roundf
#define DFMOD           fmodf
#define DCEIL           ceilf
#define CBLAS_NRM2      cblas_snrm2
#define CBLAS_DOT       cblas_sdot
#define CBLAS_GEMV      cblas_sgemv
#define CBLAS_GEMM      cblas_sgemm
#define CBLAS_SYRK      cblas_ssyrk
#define CBLAS_TRSM      cblas_strsm
#define CBLAS_TRMM      cblas_strmm
#define LAPACK_GETRF    LAPACKE_sgetrf
#define LAPACK_GETRS    LAPACKE_sgetrs
#define LAPACK_GETRI    LAPACKE_sgetri
#define LAPACK_POTRF    LAPACKE_spotrf
#define LAPACK_POTRS    LAPACKE_spotrs
#define LAPACK_POTRI    LAPACKE_spotri
#define LAPACK_GEQRF    LAPACKE_sgeqrf
#define LAPACK_GEQPF    LAPACKE_sgeqpf
#define LAPACK_ORGQR    LAPACKE_sorgqr
#define LAPACK_ORMQR    LAPACKE_sormqr
#define LAPACK_SYEVD    LAPACKE_ssyevd
#define LAPACK_GESVD    LAPACKE_sgesvd
#define N_DTYPE_64B     16
#define SIMD_LEN        SIMD_LEN_S
#define D_EPS           FLT_EPSILON
#define ASTER_DTYPE_FLOAT
#endif

#define QR_RANK         0               // Partial QR stop criteria: maximum rank
#define QR_REL_NRM      1               // Partial QR stop criteria: maximum relative column 2-norm
#define QR_ABS_NRM      2               // Partial QR stop criteria: maximum absolute column 2-norm

#define ALIGN_SIZE      64              // Memory allocation alignment
#define ALPHA_H2        0.999999        // Admissible coefficient for H2,  == 1 here
#define ALPHA_HSS       -0.000001       // Admissible coefficient for HSS, == 0 here

#define BD_NTASK_THREAD 10              // Average number of tasks each thread has in B & D build

// Point partitioning: a node with at least BISECT_PAR_NPTS points splits its per-point
// passes into chunks of BISECT_CHUNK_NPTS points that run as OpenMP tasks, and a child
// with at least BISECT_TASK_NPTS points is partitioned in its own task. Smaller work is
// done inline: a task costs more than it would save.
#define BISECT_CHUNK_NPTS   8192                        // Number of points in a chunk of a node's per-point passes
#define BISECT_PAR_NPTS     (4 * BISECT_CHUNK_NPTS)     // Minimum number of points for splitting those passes
#define BISECT_TASK_NPTS    2048                        // Minimum number of points for partitioning a child in a task

// Partitioning tree, chosen with H2P_set_tree() before H2P_partition_points()
//   H2P_TREE_BOX    : original H2Pack tree, each node box is cut in 2^pt_dim equal sub-boxes
//   H2P_TREE_PCA    : binary tree, a node is cut at the median of the projections of its points
//                     on their principal direction
//   H2P_TREE_2MEANS : binary tree, a node is cut in the two clusters of a 2-means clustering
//   H2P_TREE_APD    : approximate principal direction tree (McCartin-Lim, McGregor, Wang, ICML 2012): 
//                     binary tree, a node is cut at the median of the projections of its points on a 
//                     direction obtained by APD_POWER_ITERS power iterations from a random vector; a node
//                     with outliers (APD_OUTLIER_C) is cut at the median of the distances to its centroid
#define H2P_TREE_BOX        0
#define H2P_TREE_PCA        1
#define H2P_TREE_2MEANS     2
#define H2P_TREE_APD        3
#define H2P_TREE_IS_BALL(t) ((t) == H2P_TREE_PCA || (t) == H2P_TREE_2MEANS || (t) == H2P_TREE_APD)

#define H2P_BOX_MAX_DIM     3       // Box tree: maximum point dimension (2^pt_dim children per node)
#define H2P_ADM_ALPHA_DEF   1.0     // PCA / APD / 2-means trees: default admissibility coefficient alpha, nodes i and j
                                    // are admissible if |c_i - c_j| >= alpha * (r_i + r_j) (c: centroid, r: radius)
#define PCA_POWER_MAXIT     100     // PCA tree: maximum number of power iterations for the principal direction
#define PCA_POWER_TOL       1e-8    // PCA tree: power iteration stops when 1 - |v_new . v_old| < PCA_POWER_TOL
#define TWOMEANS_MAXIT      50      // 2-means tree: maximum number of Lloyd iterations of a 2-means clustering
#define APD_POWER_ITERS     2       // APD tree: number t of power iterations (t = 0: random direction, RP tree)
#define APD_SEED            19241112ULL // APD tree: fixed seed of the random start vectors (the start vector of a node
                                        // depends on this seed and on the node position: the tree is reproducible)
#define APD_OUTLIER_C       10.0    // APD tree: constant c > 0 of the outlier test (article, Definition 3.2): a node S has
                                    // outliers if D^2(S) > c * Delta_a^2(S), D(S) = max_x |x - a| (a = first point of S),
                                    // Delta_a^2(S) = 2/|S| sum_x |x - mean(S)|^2; it is then cut by a sphere around mean(S).
                                    // The article gives no value; larger c = fewer sphere cuts
#define BALL_TASK_NPTS      4096    // PCA / APD / 2-means trees: minimum number of points for partitioning a child in a task

#include "linalg_lib_wrapper.h"
#include "ASTER/include/aster.h"

#endif
