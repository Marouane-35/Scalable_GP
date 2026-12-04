// [HODLR_enhanced] orderings of the points (see Ordering.hpp)
#include "Ordering.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace
{

const int SUBSAMPLE = 2000;   // points used to compute a direction (PCA, 2-means) in large nodes

// indices of the node, or a random subsample of them
std::vector<int> sampleOf(const std::vector<int>& idx, int start, int n, std::mt19937_64& rng)
{
    std::vector<int> s(idx.begin() + start, idx.begin() + start + n);
    if(n > SUBSAMPLE)
    {
        std::shuffle(s.begin(), s.end(), rng);
        s.resize(SUBSAMPLE);
    }
    return s;
}

Eigen::VectorXd directionKD(const Mat& X, const std::vector<int>& s)
{
    const int d = X.cols();
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(d), sq = Eigen::VectorXd::Zero(d);
    for(int i : s)
    {
        mean += X.row(i).transpose();
        sq   += X.row(i).transpose().cwiseAbs2();
    }
    mean /= s.size();
    Eigen::VectorXd var = sq / s.size() - mean.cwiseAbs2();
    int j;
    var.maxCoeff(&j);
    Eigen::VectorXd dir = Eigen::VectorXd::Zero(d);
    dir(j) = 1;
    return dir;
}

Eigen::VectorXd directionPCA(const Mat& X, const std::vector<int>& s, std::mt19937_64& rng)
{
    const int d = X.cols();
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(d);
    for(int i : s)
        mean += X.row(i).transpose();
    mean /= s.size();
    Mat Y(s.size(), d);
    for(size_t a = 0; a < s.size(); ++a)
        Y.row(a) = X.row(s[a]) - mean.transpose();
    Mat Cov = Y.transpose() * Y;
    // power iteration (d is small, but this also works for large d)
    std::normal_distribution<double> g;
    Eigen::VectorXd v(d);
    for(int j = 0; j < d; ++j)
        v(j) = g(rng);
    for(int it = 0; it < 100; ++it)
    {
        Eigen::VectorXd w = Cov * v;
        double nw = w.norm();
        if(nw == 0)
            break;
        w /= nw;
        if((w - v).norm() < 1e-10)
        {
            v = w;
            break;
        }
        v = w;
    }
    return v;
}

Eigen::VectorXd direction2Means(const Mat& X, const std::vector<int>& s, std::mt19937_64& rng)
{
    const int d = X.cols(), n = s.size();
    // initial centres: c1 = point farthest from a random point, c2 = point farthest from c1
    std::uniform_int_distribution<int> u(0, n - 1);
    Eigen::VectorXd a = X.row(s[u(rng)]).transpose();
    auto farthest = [&](const Eigen::VectorXd& p) {
        double best = -1;
        int ib = 0;
        for(int i = 0; i < n; ++i)
        {
            double r = (X.row(s[i]).transpose() - p).squaredNorm();
            if(r > best)
            {
                best = r;
                ib = i;
            }
        }
        return Eigen::VectorXd(X.row(s[ib]).transpose());
    };
    Eigen::VectorXd c1 = farthest(a), c2 = farthest(c1);
    for(int it = 0; it < 20; ++it)
    {
        Eigen::VectorXd m1 = Eigen::VectorXd::Zero(d), m2 = Eigen::VectorXd::Zero(d);
        int n1 = 0, n2 = 0;
        for(int i : s)
        {
            Eigen::VectorXd p = X.row(i).transpose();
            if((p - c1).squaredNorm() <= (p - c2).squaredNorm())
            {
                m1 += p;
                ++n1;
            }
            else
            {
                m2 += p;
                ++n2;
            }
        }
        if(n1 == 0 || n2 == 0)
            break;
        m1 /= n1;
        m2 /= n2;
        bool done = (m1 - c1).norm() + (m2 - c2).norm() < 1e-12;
        c1 = m1;
        c2 = m2;
        if(done)
            break;
    }
    Eigen::VectorXd dir = c2 - c1;
    if(dir.norm() == 0)
        return directionPCA(X, s, rng);
    return dir;
}

void split(const Mat& X, std::vector<int>& idx, int start, int n, int level, int n_levels,
           const std::string& method, unsigned seed)
{
    if(level >= n_levels || n < 2)
        return;
    const int half = n / 2;   // same split as HODLR_Node: c_size[0] = n_size / 2
    auto first = idx.begin() + start, last = first + n;

    if(method == "kd_hodlrlib")
    {
        const int c = level % X.cols();
        std::stable_sort(first, last, [&](int a, int b) { return std::fabs(X(a, c)) < std::fabs(X(b, c)); });
    }
    else
    {
        std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ULL + (unsigned long long)start * 1315423911ULL + level);
        std::vector<int> s = sampleOf(idx, start, n, rng);
        Eigen::VectorXd dir;
        if(method == "kd")
            dir = directionKD(X, s);
        else if(method == "pca")
            dir = directionPCA(X, s, rng);
        else if(method == "2means")
            dir = direction2Means(X, s, rng);
        else
            throw std::invalid_argument("unknown ordering '" + method + "' (kd, pca, 2means, kd_hodlrlib, none)");
        std::vector<double> proj(X.rows());
        for(auto it = first; it != last; ++it)
            proj[*it] = X.row(*it).dot(dir.transpose());
        std::nth_element(first, first + half, last, [&](int a, int b) { return proj[a] < proj[b]; });
    }

    split(X, idx, start, half, level + 1, n_levels, method, seed);
    split(X, idx, start + half, n - half, level + 1, n_levels, method, seed);
}

} // namespace

std::vector<int> hodlrOrdering(const Mat& X, int n_levels, const std::string& method, unsigned seed)
{
    std::vector<int> idx(X.rows());
    std::iota(idx.begin(), idx.end(), 0);
    if(method == "none")
        return idx;
    split(X, idx, 0, X.rows(), 0, n_levels, method, seed);
    return idx;
}
