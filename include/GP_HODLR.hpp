// [HODLR_enhanced] Gaussian-process interface on top of HODLRlib.
//
// Covariance of the observations (r = ||x - x'||):
//      K(x, x') = f^2 k(r; l) + s * [x == x']
//   "gaussian"  k = exp(-r^2 / (2 l^2))
//   "matern32"  k = (1 + a) exp(-a),               a = sqrt(3) r / l
//   "matern52"  k = (1 + a + a^2 / 3) exp(-a),     a = sqrt(5) r / l
// l = length scale, f = amplitude (f^2 = signal variance), s = noise variance (nugget).
//
// Loss (negative log marginal likelihood), as in HiGP:
//      L = 1/2 ( y^T K^-1 y + log det K + N log(2 pi) )
// Gradient with respect to the RAW parameters (l, f, s):
//      dL/dt = 1/2 ( tr(K^-1 dK/dt) - alpha^T dK/dt alpha ),   alpha = K^-1 y
//      dK/ds = I,   dK/df = (2/f)(K - sI),   dK/dl = f^2 dk/dl  (second HODLR matrix, same tree)
// The traces tr(K^-1) and tr(K^-1 dK/dl) are estimated by Hutchinson's method with Rademacher probes z:
//      tr(K^-1 A) ~ mean over z of (K^-1 z)^T (A z)        (one HODLR solve per probe, all at once)
// or computed exactly with identity probes (exact_trace = true, N solves: small N / tests only).
// Everything else (alpha, log det, products) is exact for the compressed matrix.
//
// All vectors given to / returned by this class are in the ORIGINAL order of the points: the
// permutation of the tree is applied internally.
#ifndef __GP_HODLR__
#define __GP_HODLR__

#include <memory>
#include <string>
#include <vector>

#include "HODLR.hpp"

enum class KernelType { Gaussian, Matern32, Matern52 };
KernelType parseKernel(const std::string& name);

// k(r; l) and dk/dl (unit amplitude) for r^2 = r2
void kernelValueAndDerivative(KernelType type, double r2, double l, double& k, double& dk_dl);

// Kernel matrix on points stored column-wise (Xt: d x N, already in HODLR order).
//   derivative = false : K = f^2 k + s I
//   derivative = true  : dK/dl = f^2 dk/dl (zero diagonal)
class GPKernelMatrix : public HODLR_Matrix
{
public:
    GPKernelMatrix(const Mat* Xt, KernelType type, double l, double f, double s, bool derivative)
        : HODLR_Matrix(Xt->cols()), Xt(Xt), type(type), l(l), f(f), s(s), derivative(derivative) {}

    dtype getMatrixEntry(int i, int j) override;

private:
    const Mat* Xt;
    KernelType type;
    double l, f, s;
    bool derivative;
};

class GP_HODLR
{
public:
    // X: N x d (one point per row). leaf_size: about the size of the leaf blocks (HODLR "M").
    // tree: "2means" (default), "pca", "kd", "kd_hodlrlib", "none".
    GP_HODLR(const Mat& X, int leaf_size = 256, const std::string& tree = "2means", unsigned seed = 0);
    ~GP_HODLR();

    // Builds (and factorizes) K = f^2 k + s I. method: "rrqr" (default), "rrqr_exact", "aca".
    // with_grad = true also builds dK/dl (needed by lossAndGrad). Throws std::runtime_error if the
    // compressed K is not positive definite.
    void build(const std::string& kernel, double l, double f, double s,
               double tol = 1e-6, const std::string& method = "rrqr", bool with_grad = true);

    Mat matvec(const Mat& x) const;        // K x
    Mat matvecDl(const Mat& x) const;      // dK/dl x   (requires with_grad)
    Mat solve(const Mat& b) const;         // K^-1 b
    double logdet() const;                 // log det K
    double loss(const Vec& y) const;
    // returns [L, dL/dl, dL/df, dL/ds]
    Vec lossAndGrad(const Vec& y, int n_probes = 32, unsigned seed = 0, bool exact_trace = false) const;
    // posterior mean (and variance) at Xs (n x d) given the training targets y (original order).
    // include_noise: variance of y* (adds s) instead of the variance of f(x*)
    void predict(const Mat& Xs, const Vec& y, Vec& mean, Vec& var,
                 bool want_var = true, bool include_noise = false) const;
    // || (K_hodlr - K) x || / ||K||_F estimated on n_rows random rows (x standard normal)
    double estimateError(int n_rows = 1000, unsigned seed = 0) const;

    // statistics
    int N() const { return n; }
    int dim() const { return d; }
    int levels() const { return n_levels; }
    const std::vector<int>& permutation() const { return perm; }
    HODLR::Stats stats(bool derivative = false) const;
    double factorizeSeconds() const { return t_factorize; }

private:
    int n, d, leaf, n_levels;
    unsigned seed;
    std::string tree_name;
    Mat Xt;                              // d x N, HODLR order
    std::vector<int> perm;               // HODLR position -> original index
    KernelType ktype = KernelType::Gaussian;
    double l = 1, f = 1, s = 0;
    std::unique_ptr<GPKernelMatrix> Kmat, Dmat;
    std::unique_ptr<HODLR> H, Hd;
    double t_factorize = 0;

    Mat toTree(const Mat& x) const;      // original order -> HODLR order (rows)
    Mat fromTree(const Mat& x) const;    // HODLR order -> original order (rows)
    void requireBuilt() const;
};

#endif
