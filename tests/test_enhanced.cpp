// [HODLR_enhanced] self-check: every result is compared with the dense computation.
//   ./test_enhanced          (about 1 minute)
// Exit code 0 if all checks pass, 1 otherwise.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "GP_HODLR.hpp"

static int n_fail = 0, n_check = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        ++n_check;                                                         \
        bool ok_ = (cond);                                                 \
        if(!ok_) ++n_fail;                                                 \
        std::printf("  [%s] ", ok_ ? " ok " : "FAIL");                     \
        std::printf(__VA_ARGS__);                                          \
        std::printf("\n");                                                 \
    } while(0)

// points: union of 4 Gaussian clusters in R^d (+ uniform background) -> something between easy and hard
static Mat makePoints(int N, int d, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g;
    std::uniform_real_distribution<double> u(0, 1);
    Mat C(4, d);
    for(int c = 0; c < 4; ++c)
        for(int j = 0; j < d; ++j)
            C(c, j) = u(rng);
    Mat X(N, d);
    for(int i = 0; i < N; ++i)
    {
        if(i % 5 == 0)
            for(int j = 0; j < d; ++j)
                X(i, j) = u(rng);
        else
            for(int j = 0; j < d; ++j)
                X(i, j) = C(i % 4, j) + 0.15 * g(rng);
    }
    return X;
}

static Mat denseK(const Mat& X, const std::string& kernel, double l, double f, double s, bool deriv)
{
    const int N = X.rows();
    KernelType t = parseKernel(kernel);
    Mat K(N, N);
    for(int i = 0; i < N; ++i)
        for(int j = 0; j < N; ++j)
        {
            double k, dk;
            kernelValueAndDerivative(t, (X.row(i) - X.row(j)).squaredNorm(), l, k, dk);
            K(i, j) = deriv ? f * f * dk : f * f * k + (i == j ? s : 0);
        }
    return K;
}

static double rel(const Mat& a, const Mat& b) { return (a - b).norm() / b.norm(); }

int main()
{
    auto t_start = std::chrono::steady_clock::now();
    const int d = 6;
    const double l = 0.4, f = 1.3, s = 1e-2;

    std::printf("1. kernel derivatives (finite differences)\n");
    for(std::string kn : {"gaussian", "matern32", "matern52"})
    {
        KernelType t = parseKernel(kn);
        double worst = 0;
        for(double r2 : {0.01, 0.2, 1.0, 3.0})
        {
            double k1, k2, k, dk, h = 1e-6;
            kernelValueAndDerivative(t, r2, l + h, k1, dk);
            kernelValueAndDerivative(t, r2, l - h, k2, dk);
            kernelValueAndDerivative(t, r2, l, k, dk);
            worst = std::max(worst, std::fabs((k1 - k2) / (2 * h) - dk) / (std::fabs(dk) + 1e-12));
        }
        CHECK(worst < 1e-6, "%-9s dk/dl relative error %.1e", kn.c_str(), worst);
    }

    std::printf("2. compression error ||K_hodlr - K||_F / ||K||_F  (N = 3000, d = %d, leaf 128)\n", d);
    const int N = 3000;
    Mat X = makePoints(N, d, 1);
    Mat K = denseK(X, "gaussian", l, f, s, false);
    Mat I = Mat::Identity(N, N);
    for(double tol : {1e-4, 1e-6, 1e-8})
    {
        for(std::string method : {"rrqr_exact", "rrqr", "aca"})
        {
            GP_HODLR gp(X, 128, "2means", 3);
            gp.build("gaussian", l, f, s, tol, method, false);
            Mat Kh = gp.matvec(I);
            double e = rel(Kh, K), est = gp.estimateError(1000, 5);
            HODLR::Stats st = gp.stats();
            int maxr = 0;
            for(int r : st.max_rank) maxr = std::max(maxr, r);
            char msg[256];
            std::snprintf(msg, sizeof msg, "tol %.0e %-10s error %.2e (%.2f x tol, estimated %.2e)  max rank %3d  evals %.2e  stored %.1f%%",
                          tol, method.c_str(), e, e / tol, est, maxr, double(st.n_evals),
                          100.0 * st.n_stored / (double(N) * N));
            if(method == "aca")
                std::printf("  [info] %s\n", msg);   // no guarantee for ACA: reported, not checked
            else
                CHECK(e <= tol, "%s", msg);
        }
    }

    std::printf("2b. sampled rrqr where sampling is really used (N = 6000, smooth kernels): error vs dense\n");
    {
        const int n6 = 6000;
        Mat I6 = Mat::Identity(n6, n6);
        for(int dd : {2, 3})
        {
            std::mt19937_64 rng(dd);
            std::uniform_real_distribution<double> u(0, 1);
            Mat X6(n6, dd);
            for(int i = 0; i < n6; ++i)
                for(int j = 0; j < dd; ++j)
                    X6(i, j) = u(rng);
            const double l6 = (dd == 2) ? 0.3 : 0.5;
            Mat K6 = denseK(X6, "gaussian", l6, 1.0, 1e-2, false);
            for(double tol : {1e-6, 1e-8, 1e-10})
            {
                GP_HODLR gp(X6, 128, "2means", 3);
                gp.build("gaussian", l6, 1.0, 1e-2, tol, "rrqr", false);
                double e = rel(gp.matvec(I6), K6);
                HODLR::Stats st = gp.stats();
                double ev = double(st.n_evals) / (double(n6) * n6);
                CHECK(e <= tol && ev < 0.5, "d %d tol %.0e: error %.2e (%.2f x tol), evaluations %.2f N^2 (exact: 0.5), verification failures %lld",
                      dd, tol, e, e / tol, ev, st.rrqr_verify_fails);
            }
        }
    }

    std::printf("3. orderings (rrqr, tol 1e-6): error must hold for every tree, memory shows the quality\n");
    for(std::string tree : {"2means", "pca", "kd", "kd_hodlrlib", "none"})
    {
        GP_HODLR gp(X, 128, tree, 3);
        gp.build("gaussian", l, f, s, 1e-6, "rrqr", false);
        double e = rel(gp.matvec(I), K);
        HODLR::Stats st = gp.stats();
        CHECK(e <= 1e-6, "%-11s error %.2e  stored %.1f%% of dense", tree.c_str(), e, 100.0 * st.n_stored / (double(N) * N));
    }

    std::printf("4. solve / log det: exact for the compressed matrix, close to the dense K\n");
    {
        GP_HODLR gp(X, 128, "2means", 3);
        gp.build("gaussian", l, f, s, 1e-8, "rrqr", false);
        Mat Kh = gp.matvec(I);
        Kh = 0.5 * (Kh + Kh.transpose());
        Eigen::LLT<Mat> llt_h(Kh), llt(K);
        Vec b = Vec::Random(N);
        Vec x = gp.solve(b).col(0);
        double ld = gp.logdet();
        double ld_h = 2 * llt_h.matrixLLT().diagonal().array().log().sum();
        double ld_d = 2 * llt.matrixLLT().diagonal().array().log().sum();
        CHECK(rel(x, llt_h.solve(b)) < 1e-8, "solve vs dense K_hodlr: %.1e", rel(x, llt_h.solve(b)));
        CHECK(std::fabs(ld - ld_h) < 1e-8 * std::fabs(ld_h), "log det vs dense K_hodlr: %.1e", std::fabs(ld - ld_h) / std::fabs(ld_h));
        std::printf("  [info] vs dense K (true matrix): solve %.1e, log det %.1e (relative)\n",
                    rel(x, llt.solve(b)), std::fabs(ld - ld_d) / std::fabs(ld_d));
        CHECK(rel(x, llt.solve(b)) < 1e-3 && std::fabs(ld - ld_d) < 1e-3 * std::fabs(ld_d), "close to the true K at tol 1e-8");
    }

    std::printf("5. loss and gradient (N = 1500) vs dense analytic formulas\n");
    for(std::string kn : {"gaussian", "matern32", "matern52"})
    {
        const int n = 1500;
        Mat Xs = X.topRows(n);
        Mat Kd = denseK(Xs, kn, l, f, s, false), Dd = denseK(Xs, kn, l, f, s, true);
        Vec y = Vec::Random(n);
        Eigen::LLT<Mat> llt(Kd);
        Vec a = llt.solve(y);
        Mat Kinv = llt.solve(Mat::Identity(n, n));
        double Ld = 0.5 * (y.dot(a) + 2 * llt.matrixLLT().diagonal().array().log().sum() + n * std::log(2 * 3.14159265358979323846));
        Mat Kf = (2.0 / f) * (Kd - s * Mat::Identity(n, n));
        double gl = 0.5 * ((Kinv * Dd).trace() - a.dot(Dd * a));
        double gf = 0.5 * ((Kinv * Kf).trace() - a.dot(Kf * a));
        double gs = 0.5 * (Kinv.trace() - a.dot(a));
        Vec gd(4);
        gd << Ld, gl, gf, gs;

        GP_HODLR gp(Xs, 128, "2means", 3);
        gp.build(kn, l, f, s, 1e-10, "rrqr", true);
        Vec ge = gp.lossAndGrad(y, 0, 0, true);
        Vec gh = gp.lossAndGrad(y, 64, 11, false);
        double e_exact = (ge - gd).cwiseAbs().maxCoeff() / gd.tail(3).cwiseAbs().maxCoeff();
        CHECK(e_exact < 1e-5, "%-9s exact trace : L %.6e  grad (%.4e, %.4e, %.4e)  max rel. diff %.1e",
              kn.c_str(), ge(0), ge(1), ge(2), ge(3), e_exact);
        CHECK(std::fabs(gh(0) - Ld) < 1e-6 * std::fabs(Ld), "%-9s loss (Hutchinson run) exact: %.1e", kn.c_str(), std::fabs(gh(0) - Ld) / std::fabs(Ld));
        // Hutchinson: the error is statistical; 64 probes -> a few % of the trace term at most
        double e_h = (gh.tail(3) - gd.tail(3)).cwiseAbs().maxCoeff() / gd.tail(3).cwiseAbs().maxCoeff();
        CHECK(e_h < 0.1, "%-9s Hutchinson 64 probes: grad (%.4e, %.4e, %.4e), max rel. diff %.1e (statistical)",
              kn.c_str(), gh(1), gh(2), gh(3), e_h);
    }

    std::printf("6. prediction vs dense\n");
    {
        const int n = 1500;
        Mat Xs = X.topRows(n), Xq = makePoints(200, d, 9);
        Vec y = Vec::Random(n);
        Mat Kd = denseK(Xs, "gaussian", l, f, s, false);
        Eigen::LLT<Mat> llt(Kd);
        Mat Kc(n, Xq.rows());
        for(int i = 0; i < n; ++i)
            for(int j = 0; j < Xq.rows(); ++j)
            {
                double k, dk;
                kernelValueAndDerivative(KernelType::Gaussian, (Xs.row(i) - Xq.row(j)).squaredNorm(), l, k, dk);
                Kc(i, j) = f * f * k;
            }
        Vec mu = Kc.transpose() * llt.solve(y);
        Vec var = (f * f - (Kc.cwiseProduct(llt.solve(Kc))).colwise().sum().array()).matrix().transpose();
        GP_HODLR gp(Xs, 128, "2means", 3);
        gp.build("gaussian", l, f, s, 1e-10, "rrqr", false);
        Vec m, v;
        gp.predict(Xq, y, m, v, true, false);
        CHECK(rel(m, mu) < 1e-6 && (v - var).cwiseAbs().maxCoeff() < 1e-6, "mean %.1e, variance %.1e", rel(m, mu), (v - var).cwiseAbs().maxCoeff());
    }

    std::printf("7. edge cases\n");
    {
        // nearly diagonal kernel: off-diagonal blocks of rank 0
        GP_HODLR gp(X, 128, "2means", 3);
        gp.build("gaussian", 1e-3, 1.0, 0.1, 1e-6, "rrqr", true);
        Mat Kd = denseK(X, "gaussian", 1e-3, 1.0, 0.1, false);
        Vec b = Vec::Random(N);
        double e = rel(gp.solve(b).col(0), Kd.llt().solve(b));
        CHECK(e < 1e-8 && gp.stats().max_rank[0] == 0, "rank-0 blocks: solve %.1e, top rank %d", e, gp.stats().max_rank[0]);
        // non power of two, small N, leaf larger than N
        Mat Xo = makePoints(777, 3, 4);
        GP_HODLR g2(Xo, 50, "pca", 1);
        g2.build("matern32", 0.3, 1.0, 1e-2, 1e-8, "rrqr", false);
        double e2 = rel(g2.matvec(Mat::Identity(777, 777)), denseK(Xo, "matern32", 0.3, 1.0, 1e-2, false));
        CHECK(e2 < 1e-8, "N = 777, leaf 50: error %.1e (levels %d)", e2, g2.levels());
        GP_HODLR g3(Xo, 1000, "2means", 1);
        g3.build("gaussian", 0.3, 1.0, 1e-2, 1e-8, "rrqr", false);
        CHECK(g3.levels() == 0 && rel(g3.matvec(Mat::Identity(777, 777)), denseK(Xo, "gaussian", 0.3, 1.0, 1e-2, false)) < 1e-12,
              "leaf larger than N: one dense block");
        // not positive definite -> clear error, no NaN
        bool thrown = false;
        try
        {
            GP_HODLR g4(X, 128, "2means", 3);
            g4.build("gaussian", 2.0, 1.0, 0.0, 1e-2, "aca", false);
        }
        catch(const std::runtime_error& ex)
        {
            thrown = true;
            std::printf("  [info] message: %.90s...\n", ex.what());
        }
        CHECK(thrown, "loose tolerance and s = 0: factorize reports the loss of positive definiteness");
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n%d / %d checks passed (%.0f s)\n", n_check - n_fail, n_check, sec);
    return n_fail == 0 ? 0 : 1;
}
