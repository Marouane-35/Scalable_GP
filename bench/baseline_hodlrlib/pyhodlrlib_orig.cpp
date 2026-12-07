// Python module "hodlrlib_orig": the ORIGINAL HODLRlib (SAFRAN-LAB/HODLR, commit 9bf03b7), unmodified,
// used as the baseline in notebooks/02_changements_et_gains.ipynb.
//
// Two ways to give it a kernel, as in the original library:
//   - OrigHODLR: Gaussian kernel written in C++ (the best case for the original library);
//   - PyMatrix + HODLR: the original Python interface, one Python call per matrix entry.
// Only this file is new; the sources of 9bf03b7 are compiled as they are (build_baseline.sh).
#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

// Read-only access to the tree (ranks, stored entries): the original HODLR class keeps it private.
#define private public
#include "HODLR_Matrix.hpp"
#include "LowRank.hpp"
#include "HODLR.hpp"
#include "KDTree.hpp"
#undef private

namespace py = pybind11;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// K = f^2 exp(-|x - y|^2 / (2 l^2)) + s I, same convention as hodlr_enhanced "gaussian"
class GaussMatrix : public HODLR_Matrix
{
public:
    Mat X;
    double l, f, s;
    GaussMatrix(const Mat& X_, double l_, double f_, double s_) : HODLR_Matrix(X_.rows()), X(X_), l(l_), f(f_), s(s_) {}
    dtype getMatrixEntry(int i, int j) override
    {
        double r2 = (X.row(i) - X.row(j)).squaredNorm();
        return f * f * std::exp(-r2 / (2 * l * l)) + (i == j ? s : 0.0);
    }
};

class PyMatrix : public HODLR_Matrix
{
public:
    using HODLR_Matrix::HODLR_Matrix;
    dtype getMatrixEntry(int i, int j) override { PYBIND11_OVERLOAD_PURE(dtype, HODLR_Matrix, getMatrixEntry, i, j); }
};

struct OrigHODLR
{
    GaussMatrix K;
    HODLR T;
    double assemble_seconds = 0, factorize_seconds = 0;
    OrigHODLR(const Mat& X, double l, double f, double s, int leaf, double tol, const std::string& lowrank)
        : K(X, l, f, s), T(int(X.rows()), leaf, tol)
    {
        auto t0 = std::chrono::steady_clock::now();
        T.assemble(&K, lowrank, true, true);
        auto t1 = std::chrono::steady_clock::now();
        T.factorize();
        auto t2 = std::chrono::steady_clock::now();
        assemble_seconds  = std::chrono::duration<double>(t1 - t0).count();
        factorize_seconds = std::chrono::duration<double>(t2 - t1).count();
    }
    py::dict stats() const
    {
        long long stored = 0;
        std::vector<int> max_rank;
        for(int j = 0; j < T.n_levels; j++)
        {
            int mx = 0;
            for(int k = 0; k < T.nodes_in_level[j]; k++)
            {
                HODLR_Node* nd = T.tree[j][k];
                mx = std::max(mx, nd->rank[0]);
                stored += nd->U[0].size() + nd->V[1].size();   // symmetric: V[0] = U[0], U[1] = V[1]
            }
            max_rank.push_back(mx);
        }
        for(int k = 0; k < T.nodes_in_level[T.n_levels]; k++)
            stored += (long long)T.tree[T.n_levels][k]->n_size * T.tree[T.n_levels][k]->n_size;
        py::dict d;
        d["n_levels"] = T.n_levels;
        d["max_rank"] = max_rank;
        d["memory_mb"] = stored * 8.0 / (1 << 20);
        d["dense_mb"] = double(T.N) * T.N * 8.0 / (1 << 20);
        d["assemble_seconds"] = assemble_seconds;
        d["factorize_seconds"] = factorize_seconds;
        return d;
    }
};

PYBIND11_MODULE(hodlrlib_orig, m)
{
    m.doc() = "Original HODLRlib (commit 9bf03b7), baseline for the comparison notebook";

    m.def("kd_sort", [](const RowMat& X) { Mat L = X; getKDTreeSorted(L, 0); return RowMat(L); }, py::arg("X"),
          "points sorted by the original KDTree (getKDTreeSorted(X, 0)), as the original examples do");

    py::class_<OrigHODLR>(m, "OrigHODLR")
        .def(py::init([](const RowMat& X, double l, double f, double s, int leaf, double tol, const std::string& lr) {
                 py::gil_scoped_release nogil;
                 return new OrigHODLR(Mat(X), l, f, s, leaf, tol, lr);
             }),
             py::arg("X"), py::arg("l"), py::arg("f") = 1.0, py::arg("s") = 1e-2, py::arg("leaf_size") = 256,
             py::arg("tol") = 1e-6, py::arg("lowrank") = "rookPivoting",
             "assemble (symmetric, PD) and factorize K = f^2 k + s I, Gaussian kernel in C++, points in the given order")
        .def("matvec", [](OrigHODLR& o, const Mat& x) { return o.T.matmatProduct(x); })
        .def("solve", [](OrigHODLR& o, const Mat& b) { return o.T.solve(b); })
        .def("logdet", [](OrigHODLR& o) { return o.T.logDeterminant(); })
        .def("stats", &OrigHODLR::stats);

    // the original Python interface (python/wrapper/pyhodlrlib.cpp of 9bf03b7)
    py::class_<HODLR_Matrix, PyMatrix>(m, "HODLR_Matrix")
        .def(py::init<int>())
        .def("getMatrixEntry", &HODLR_Matrix::getMatrixEntry);
    py::class_<HODLR>(m, "HODLR")
        .def(py::init<int, int, double>())
        .def("assemble", &HODLR::assemble)
        .def("matmatProduct", &HODLR::matmatProduct)
        .def("factorize", &HODLR::factorize)
        .def("solve", &HODLR::solve)
        .def("logDeterminant", &HODLR::logDeterminant);
}
