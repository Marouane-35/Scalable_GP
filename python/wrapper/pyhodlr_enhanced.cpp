// [HODLR_enhanced] Python module "hodlr_enhanced" (pybind11).
//
//   import numpy as np, hodlr_enhanced as he
//   gp = he.GP(X, leaf_size=256, tree="2means", seed=0)
//   gp.build("gaussian", l=0.5, f=1.0, s=1e-2, tol=1e-6, method="rrqr", with_grad=True)
//   L, gl, gf, gs = gp.loss_grad(y, n_probes=32, seed=0)
//   mean, var = gp.predict(Xtest, y)
//
// The kernel is evaluated in C++ (never through Python), with OpenMP; the GIL is released during the
// heavy calls.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "GP_HODLR.hpp"

namespace py = pybind11;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

static py::dict statsDict(const HODLR::Stats& st, int N)
{
    py::dict d;
    d["n_levels"]         = st.n_levels;
    d["max_rank"]         = st.max_rank;
    d["mean_rank"]        = [&] {
        std::vector<double> m;
        for(size_t j = 0; j < st.sum_rank.size(); ++j)
            m.push_back(double(st.sum_rank[j]) / st.n_blocks[j]);
        return m;
    }();
    d["max_err_est"]      = st.max_err_est;
    d["memory_mb"]        = st.n_stored * 8.0 / (1 << 20);
    d["dense_mb"]         = double(N) * N * 8.0 / (1 << 20);
    d["n_evals"]          = st.n_evals;
    d["assemble_seconds"] = st.assemble_seconds;
    d["rrqr_resamples"]   = st.rrqr_resamples;
    d["rrqr_verify_fails"] = st.rrqr_verify_fails;
    return d;
}

PYBIND11_MODULE(hodlr_enhanced, m)
{
    m.doc() = "HODLR_enhanced_V01: HODLRlib + RRQR with error control + Gaussian-process loss, gradients "
              "and prediction. See README_HODLR_enhanced.md.";

    py::class_<GP_HODLR>(m, "GP")
        .def(py::init([](const RowMat& X, int leaf_size, const std::string& tree, unsigned seed) {
                 return new GP_HODLR(Mat(X), leaf_size, tree, seed);
             }),
             py::arg("X"), py::arg("leaf_size") = 256, py::arg("tree") = "2means", py::arg("seed") = 0,
             "X: (N, d) array. tree: '2means' (default), 'pca', 'kd', 'kd_hodlrlib', 'none'.")
        .def("build", &GP_HODLR::build, py::arg("kernel") = "gaussian", py::arg("l") = 1.0, py::arg("f") = 1.0,
             py::arg("s") = 1e-2, py::arg("tol") = 1e-6, py::arg("method") = "rrqr", py::arg("with_grad") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Build and factorize K = f^2 k(r; l) + s I (and dK/dl if with_grad). "
             "kernel: 'gaussian', 'matern32', 'matern52'. method: 'rrqr' (default), 'rrqr_exact', 'aca'. "
             "Raises RuntimeError if the compressed K is not positive definite.")
        .def("matvec", [](const GP_HODLR& g, const Vec& v) { return Vec(g.matvec(v).col(0)); }, py::arg("x"),
             py::call_guard<py::gil_scoped_release>())
        .def("matvec", [](const GP_HODLR& g, const Mat& x) { return g.matvec(x); }, py::arg("x"),
             py::call_guard<py::gil_scoped_release>(), "K @ x (x: (N,) or (N, k), original order)")
        .def("matvec_dl", [](const GP_HODLR& g, const Vec& v) { return Vec(g.matvecDl(v).col(0)); }, py::arg("x"),
             py::call_guard<py::gil_scoped_release>())
        .def("matvec_dl", [](const GP_HODLR& g, const Mat& x) { return g.matvecDl(x); }, py::arg("x"),
             py::call_guard<py::gil_scoped_release>(), "dK/dl @ x")
        .def("solve", [](const GP_HODLR& g, const Vec& v) { return Vec(g.solve(v).col(0)); }, py::arg("b"),
             py::call_guard<py::gil_scoped_release>())
        .def("solve", [](const GP_HODLR& g, const Mat& b) { return g.solve(b); }, py::arg("b"),
             py::call_guard<py::gil_scoped_release>(), "K^-1 b")
        .def("logdet", &GP_HODLR::logdet, "log det K")
        .def("loss", &GP_HODLR::loss, py::arg("y"), py::call_guard<py::gil_scoped_release>(),
             "L = 1/2 (y^T K^-1 y + log det K + N log 2 pi)")
        .def("loss_grad",
             [](const GP_HODLR& g, const Vec& y, int n_probes, unsigned seed, bool exact_trace) {
                 Vec r;
                 {
                     py::gil_scoped_release rel;
                     r = g.lossAndGrad(y, n_probes, seed, exact_trace);
                 }
                 return py::make_tuple(r(0), r(1), r(2), r(3));
             },
             py::arg("y"), py::arg("n_probes") = 32, py::arg("seed") = 0, py::arg("exact_trace") = false,
             "(L, dL/dl, dL/df, dL/ds) w.r.t. the raw parameters. Traces by Hutchinson (n_probes Rademacher "
             "probes) or exactly (exact_trace=True: N solves, small N only).")
        .def("predict",
             [](const GP_HODLR& g, const RowMat& Xs, const Vec& y, bool return_var, bool include_noise) {
                 Vec mean, var;
                 {
                     py::gil_scoped_release rel;
                     g.predict(Mat(Xs), y, mean, var, return_var, include_noise);
                 }
                 if(return_var)
                     return py::object(py::make_tuple(mean, var));
                 return py::object(py::cast(mean));
             },
             py::arg("Xs"), py::arg("y"), py::arg("return_var") = true, py::arg("include_noise") = false,
             "Posterior mean (and variance) at Xs given the training targets y.")
        .def("estimate_error", &GP_HODLR::estimateError, py::arg("n_rows") = 1000, py::arg("seed") = 0,
             py::call_guard<py::gil_scoped_release>(),
             "||(K_hodlr - K) x|| / ||K||_F on n_rows random rows (x standard normal): estimates the relative "
             "Frobenius error of the compression.")
        .def("stats", [](const GP_HODLR& g, bool derivative) { return statsDict(g.stats(derivative), g.N()); },
             py::arg("derivative") = false,
             "ranks per level, memory (MB) vs dense, number of kernel evaluations, assembly time")
        .def_property_readonly("permutation", &GP_HODLR::permutation, "HODLR position -> original index")
        .def_property_readonly("n_levels", &GP_HODLR::levels)
        .def_property_readonly("factorize_seconds", &GP_HODLR::factorizeSeconds);
}
