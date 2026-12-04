// [HODLR_enhanced] Gaussian-process interface (see GP_HODLR.hpp)
#include "GP_HODLR.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "Ordering.hpp"

KernelType parseKernel(const std::string& name)
{
    if(name == "gaussian")
        return KernelType::Gaussian;
    if(name == "matern32")
        return KernelType::Matern32;
    if(name == "matern52")
        return KernelType::Matern52;
    throw std::invalid_argument("unknown kernel '" + name + "' (gaussian, matern32, matern52)");
}

void kernelValueAndDerivative(KernelType type, double r2, double l, double& k, double& dk_dl)
{
    switch(type)
    {
    case KernelType::Gaussian:
        k     = std::exp(-r2 / (2 * l * l));
        dk_dl = k * r2 / (l * l * l);
        return;
    case KernelType::Matern32:
    {
        const double a = std::sqrt(3 * r2) / l, e = std::exp(-a);
        k     = (1 + a) * e;
        dk_dl = a * a * e / l;
        return;
    }
    case KernelType::Matern52:
    {
        const double a = std::sqrt(5 * r2) / l, e = std::exp(-a);
        k     = (1 + a + a * a / 3) * e;
        dk_dl = a * a * (1 + a) * e / (3 * l);
        return;
    }
    }
}

dtype GPKernelMatrix::getMatrixEntry(int i, int j)
{
    const int dd = Xt->rows();
    const double* xi = Xt->data() + (long long)i * dd;
    const double* xj = Xt->data() + (long long)j * dd;
    double r2 = 0;
    for(int c = 0; c < dd; ++c)
    {
        const double t = xi[c] - xj[c];
        r2 += t * t;
    }
    double k, dk;
    kernelValueAndDerivative(type, r2, l, k, dk);
    if(derivative)
        return f * f * dk;
    return f * f * k + ((i == j) ? s : 0.0);
}

GP_HODLR::GP_HODLR(const Mat& X, int leaf_size, const std::string& tree, unsigned seed)
    : n(X.rows()), d(X.cols()), leaf(leaf_size), seed(seed), tree_name(tree)
{
    if(n < 2 || d < 1)
        throw std::invalid_argument("GP_HODLR: X must be N x d with N >= 2");
    n_levels = HODLR::numberOfLevels(n, leaf_size);
    perm     = hodlrOrdering(X, n_levels, tree, seed);
    Xt.resize(d, n);
    for(int i = 0; i < n; ++i)
        Xt.col(i) = X.row(perm[i]).transpose();
}

GP_HODLR::~GP_HODLR() = default;

Mat GP_HODLR::toTree(const Mat& x) const
{
    if(x.rows() != n)
        throw std::invalid_argument("vector / matrix with " + std::to_string(x.rows()) + " rows, expected N = "
                                    + std::to_string(n));
    Mat y(n, x.cols());
    for(int i = 0; i < n; ++i)
        y.row(i) = x.row(perm[i]);
    return y;
}

Mat GP_HODLR::fromTree(const Mat& x) const
{
    Mat y(n, x.cols());
    for(int i = 0; i < n; ++i)
        y.row(perm[i]) = x.row(i);
    return y;
}

void GP_HODLR::requireBuilt() const
{
    if(!H)
        throw std::runtime_error("GP_HODLR: call build() first");
}

void GP_HODLR::build(const std::string& kernel, double l_, double f_, double s_,
                     double tol, const std::string& method, bool with_grad)
{
    if(!(l_ > 0) || !(f_ > 0) || !(s_ >= 0))
        throw std::invalid_argument("GP_HODLR::build: need l > 0, f > 0, s >= 0");
    if(method != "rrqr" && method != "rrqr_exact" && method != "aca")
        throw std::invalid_argument("unknown method '" + method + "' (rrqr, rrqr_exact, aca)");
    ktype = parseKernel(kernel);
    l = l_;
    f = f_;
    s = s_;
    const std::string lr = (method == "aca") ? "rookPivoting" : method;

    H.reset();
    Hd.reset();
    Kmat.reset(new GPKernelMatrix(&Xt, ktype, l, f, s, false));
    H.reset(new HODLR(n, leaf, tol));
    H->seed = seed;
    H->assemble(Kmat.get(), lr, true, true);
    auto t0 = std::chrono::steady_clock::now();
    try
    {
        H->factorize();
    }
    catch(...)
    {
        H.reset();
        throw;
    }
    t_factorize = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if(with_grad)
    {
        Dmat.reset(new GPKernelMatrix(&Xt, ktype, l, f, s, true));
        Hd.reset(new HODLR(n, leaf, tol));
        Hd->seed = seed + 1;
        Hd->assemble(Dmat.get(), lr, true, false);
    }
}

Mat GP_HODLR::matvec(const Mat& x) const
{
    requireBuilt();
    return fromTree(H->matmatProduct(toTree(x)));
}

Mat GP_HODLR::matvecDl(const Mat& x) const
{
    if(!Hd)
        throw std::runtime_error("GP_HODLR: dK/dl not built (build(..., with_grad=true))");
    return fromTree(Hd->matmatProduct(toTree(x)));
}

Mat GP_HODLR::solve(const Mat& b) const
{
    requireBuilt();
    return fromTree(H->solve(toTree(b)));
}

double GP_HODLR::logdet() const
{
    requireBuilt();
    return H->logDeterminant();
}

double GP_HODLR::loss(const Vec& y) const
{
    requireBuilt();
    Mat yt = toTree(y);
    Mat alpha = H->solve(yt);
    return 0.5 * (yt.col(0).dot(alpha.col(0)) + H->logDeterminant() + n * std::log(2 * 3.14159265358979323846));
}

Vec GP_HODLR::lossAndGrad(const Vec& y, int n_probes, unsigned probe_seed, bool exact_trace) const
{
    requireBuilt();
    if(!Hd)
        throw std::runtime_error("GP_HODLR: gradients need build(..., with_grad=true)");
    Mat yt    = toTree(y);
    Vec alpha = H->solve(yt).col(0);
    const double yKy  = yt.col(0).dot(alpha);
    const double aa   = alpha.squaredNorm();
    const double aDa  = alpha.dot(Hd->matmatProduct(alpha).col(0));

    double tr_Kinv = 0, tr_KinvD = 0;
    if(exact_trace)
    {
        const int bs = 256;
        for(int c0 = 0; c0 < n; c0 += bs)
        {
            const int b = std::min(bs, n - c0);
            Mat E = Mat::Zero(n, b);
            for(int j = 0; j < b; ++j)
                E(c0 + j, j) = 1;
            Mat Y  = H->solve(E);
            Mat YD = H->solve(Hd->matmatProduct(E));
            for(int j = 0; j < b; ++j)
            {
                tr_Kinv  += Y(c0 + j, j);
                tr_KinvD += YD(c0 + j, j);
            }
        }
    }
    else
    {
        if(n_probes < 1)
            throw std::invalid_argument("n_probes must be >= 1");
        std::mt19937_64 rng(probe_seed);
        std::bernoulli_distribution coin(0.5);
        Mat Z(n, n_probes);
        for(int j = 0; j < n_probes; ++j)
            for(int i = 0; i < n; ++i)
                Z(i, j) = coin(rng) ? 1.0 : -1.0;
        Mat Y  = H->solve(Z);
        Mat DZ = Hd->matmatProduct(Z);
        tr_Kinv  = Y.cwiseProduct(Z).sum() / n_probes;
        tr_KinvD = Y.cwiseProduct(DZ).sum() / n_probes;
    }

    Vec out(4);
    out(0) = 0.5 * (yKy + H->logDeterminant() + n * std::log(2 * 3.14159265358979323846));
    out(1) = 0.5 * (tr_KinvD - aDa);
    // dK/df = (2/f)(K - sI):  tr(K^-1 dK/df) = (2/f)(N - s tr(K^-1)),  a^T dK/df a = (2/f)(y^T a - s a^T a)
    out(2) = 0.5 * ((2 / f) * (n - s * tr_Kinv) - (2 / f) * (yKy - s * aa));
    out(3) = 0.5 * (tr_Kinv - aa);
    return out;
}

void GP_HODLR::predict(const Mat& Xs, const Vec& y, Vec& mean, Vec& var,
                       bool want_var, bool include_noise) const
{
    requireBuilt();
    if(Xs.cols() != d)
        throw std::invalid_argument("predict: Xs must have d columns");
    const int m = Xs.rows();
    Vec alpha = H->solve(toTree(y)).col(0);   // HODLR order, like Xt
    mean.resize(m);
    var.resize(want_var ? m : 0);

    // cross-covariances f^2 k(Xs_i, X), computed by blocks of test points (never the full m x N matrix)
    const int bs = 256;
    for(int c0 = 0; c0 < m; c0 += bs)
    {
        const int b = std::min(bs, m - c0);
        Mat Kc(n, b);
        #pragma omp parallel for
        for(int j = 0; j < b; ++j)
        {
            for(int i = 0; i < n; ++i)
            {
                double r2 = (Xt.col(i) - Xs.row(c0 + j).transpose()).squaredNorm(), k, dk;
                kernelValueAndDerivative(ktype, r2, l, k, dk);
                Kc(i, j) = f * f * k;
            }
        }
        mean.segment(c0, b) = Kc.transpose() * alpha;
        if(want_var)
        {
            Mat V = H->solve(Kc);
            for(int j = 0; j < b; ++j)
            {
                const double v = f * f - Kc.col(j).dot(V.col(j)) + (include_noise ? s : 0.0);
                var(c0 + j) = std::max(v, 0.0);
            }
        }
    }
}

double GP_HODLR::estimateError(int n_rows, unsigned err_seed) const
{
    requireBuilt();
    std::mt19937_64 rng(err_seed);
    std::normal_distribution<double> g;
    Mat x(n, 1);
    for(int i = 0; i < n; ++i)
        x(i, 0) = g(rng);
    Mat yh = H->matmatProduct(x);
    n_rows = std::min(n_rows, n);
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    std::shuffle(rows.begin(), rows.end(), rng);
    rows.resize(n_rows);
    double err_sq = 0, k_sq = 0;
    #pragma omp parallel for reduction(+:err_sq, k_sq)
    for(int a = 0; a < n_rows; ++a)
    {
        const int i = rows[a];
        double yi = 0, ksq = 0;
        for(int j = 0; j < n; ++j)
        {
            const double kij = Kmat->getMatrixEntry(i, j);
            yi  += kij * x(j, 0);
            ksq += kij * kij;
        }
        err_sq += (yh(i, 0) - yi) * (yh(i, 0) - yi);
        k_sq   += ksq;
    }
    return std::sqrt(err_sq / k_sq);
}

HODLR::Stats GP_HODLR::stats(bool derivative) const
{
    const HODLR* h = derivative ? Hd.get() : H.get();
    if(!h)
        throw std::runtime_error("GP_HODLR: matrix not built");
    return h->getStats();
}
