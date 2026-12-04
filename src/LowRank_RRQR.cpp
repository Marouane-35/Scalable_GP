// [HODLR_enhanced] RRQR compression of an off-diagonal block with error control.
//
// Both methods build an interpolative decomposition (ID) of the block A (n_rows x n_cols):
//
//      A  ~  L * A(I, :)        L : n_rows x k interpolation matrix, I : k "skeleton" rows of A
//
// returned as A ~ L * R^T with R = A(I, :)^T, which is the convention of the other methods of LowRank.
//
// The skeleton rows are chosen by a column-pivoted Householder QR of C^T, where C holds columns of A:
//      C^T P = Q [R11 R12; 0 R22]   ->   C ~ L * C(I, :),  L = P [I ; (R11^-1 R12)^T]
// and the error of this ID on C is exactly ||R22||_F. The QR stops at the first rank k for which
// ||R22||_F^2 <= tolerance^2 * ||C||_F^2 (relative Frobenius error).
//
//  "rrqr_exact": C = A (every column). The bound ||A - L A(I,:)||_F <= tolerance * ||A||_F is exact,
//                but the block is built in full (n_rows * n_cols entries, O(n_rows n_cols k) flops).
//  "rrqr"      : C = random subset S of the columns (n_rows * |S| entries). The ID is then checked on
//                fresh random columns T: the error on T, scaled by (n_cols - |S|) / |T|, estimates the
//                error on the columns that were not sampled. If the estimate is above the tolerance,
//                T and more random columns are added to S and the ID is recomputed. The cost is about
//                (n_rows + n_cols) * (k + oversampling) entries instead of n_rows * n_cols, and the
//                guarantee is statistical (it is the "sample, then verify on control points" idea of
//                Mohamed Chabani's note of 20 October on H2Pack, applied to HODLR blocks).
//
// With a relative tolerance tol on every block, ||K - K_hodlr||_F <= tol * ||K||_F for the whole matrix
// (exactly for "rrqr_exact", up to the estimation error for "rrqr").
#include "LowRank.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace
{

// Early-stopping column-pivoted Householder QR of M (overwritten).
// Stops at the first k with (squared Frobenius norm of the trailing block) <= stop_sq, or at k = k_max.
// On return the first k rows of M hold [R11 R12] (columns in the order perm), and *rem_sq the squared
// Frobenius norm of R22.
// Each step makes ONE pass over the trailing columns (apply the reflector + downdate the column norm),
// in parallel over the columns; norms are recomputed when the downdate loses accuracy (as in LAPACK
// xGEQP3) and every 32 steps, and the final remainder is always recomputed exactly.
int pivotedQR(Mat& M, double stop_sq, int k_max, std::vector<int>& perm, double* rem_sq)
{
    const int m = M.rows(), n = M.cols();
    perm.resize(n);
    std::iota(perm.begin(), perm.end(), 0);
    Vec norms = M.colwise().squaredNorm().transpose();
    Vec ref   = norms;                       // norm at the last exact recomputation
    k_max = std::min(k_max, std::min(m, n));
    const double eps_down = 1e-8;            // relative size below which a downdated norm is recomputed

    int k = 0;
    double rem = norms.sum();
    while(k < k_max && rem > stop_sq)
    {
        int j;
        norms.tail(n - k).maxCoeff(&j);
        j += k;
        if(norms(j) <= 0)
            break;
        if(j != k)
        {
            M.col(k).swap(M.col(j));
            std::swap(norms(k), norms(j));
            std::swap(ref(k), ref(j));
            std::swap(perm[k], perm[j]);
        }

        // Householder reflector H = I - tau v v^T sending M(k:m, k) to beta * e1:
        Vec v = M.col(k).tail(m - k);
        const double alpha = v.norm();
        const double beta  = (v(0) > 0) ? -alpha : alpha;
        v(0) -= beta;
        const double vn2 = v.squaredNorm();
        const double tau = vn2 > 0 ? 2.0 / vn2 : 0.0;
        M.col(k).tail(m - k).setZero();
        M(k, k) = beta;
        norms(k) = 0;

        const int k1 = k + 1;
        double* Md = M.data();
        const double* vd = v.data();
        const int len = m - k;
        #pragma omp parallel for schedule(static)
        for(int c = k1; c < n; ++c)
        {
            double* col = Md + (long long)c * m + k;
            double dot = 0;
            for(int r = 0; r < len; ++r)
                dot += vd[r] * col[r];
            dot *= tau;
            for(int r = 0; r < len; ++r)
                col[r] -= dot * vd[r];
            // the trailing block loses row k: downdate the norm of the column
            double nc = norms(c) - col[0] * col[0];
            if(nc <= eps_down * ref(c))
            {
                nc = 0;
                for(int r = 1; r < len; ++r)
                    nc += col[r] * col[r];
                ref(c) = nc;
            }
            norms(c) = nc;
        }
        ++k;

        if(k % 32 == 0 && k < m)
        {
            norms.tail(n - k) = M.block(k, k, m - k, n - k).colwise().squaredNorm().transpose();
            ref.tail(n - k)   = norms.tail(n - k);
        }
        rem = (k < m) ? norms.tail(n - k).sum() : 0.0;
    }

    // exact remainder
    rem = (k < m && k < n) ? M.block(k, k, m - k, n - k).squaredNorm() : 0.0;
    *rem_sq = rem;
    return k;
}

// Builds the interpolation matrix L (m x k) from the pivoted QR of C^T (s x m) stored in M.
Mat interpolationMatrix(const Mat& M, int k, const std::vector<int>& perm)
{
    const int m = perm.size();
    Mat L = Mat::Zero(m, k);
    if(k == 0)
        return L;
    Mat Z = M.topLeftCorner(k, k).triangularView<Eigen::Upper>().solve(M.block(0, k, k, m - k));
    for(int l = 0; l < k; ++l)
        L(perm[l], l) = 1.0;
    for(int j = 0; j < m - k; ++j)
        L.row(perm[k + j]) = Z.col(j).transpose();
    return L;
}

// Seed of a block: depends only on the base seed and on the position of the block.
unsigned long long blockSeed(unsigned seed, int r0, int c0, int nr, int nc)
{
    unsigned long long x = seed;
    for(long long v : {(long long)r0, (long long)c0, (long long)nr, (long long)nc})
    {
        x ^= (unsigned long long)v + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 31;
    }
    return x;
}

} // namespace

double LowRank::rrqrID(Mat& L, Mat& R, double tolerance_or_rank,
                       int n_row_start, int n_col_start,
                       int n_rows, int n_cols, bool sampled)
{
    const int m = n_rows, n = n_cols;
    if(m == 0 || n == 0)
    {
        L = Mat::Zero(m, 0);
        R = Mat::Zero(n, 0);
        return 0.0;
    }

    const bool fixed_rank = tolerance_or_rank >= 1;
    const double tol      = fixed_rank ? 0.0 : tolerance_or_rank;
    const int k_fixed     = fixed_rank ? int(tolerance_or_rank) : 0;

    std::vector<int> rows(m);
    for(int a = 0; a < m; ++a)
        rows[a] = n_row_start + a;

    // Order in which columns enter the sample: natural for "rrqr_exact"; for "rrqr", random with probability
    // proportional to the squared norm of the column (estimated on a few random rows), so that the columns
    // that matter most (points close to the other cluster) are sampled first.
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    int s = n;
    std::mt19937_64 rng(blockSeed(seed, n_row_start, n_col_start, n_rows, n_cols));
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    if(sampled)
    {
        const int r_sk = std::min(m, 32);
        std::vector<int> sk(m);
        std::iota(sk.begin(), sk.end(), n_row_start);
        std::shuffle(sk.begin(), sk.end(), rng);
        sk.resize(r_sk);
        std::vector<int> all(n);
        std::iota(all.begin(), all.end(), n_col_start);
        Vec w = A->getEntries(sk, all).colwise().squaredNorm().transpose();
        const double floor_w = 0.1 * w.mean() + 1e-300;
        // weighted sampling without replacement (Efraimidis-Spirakis): sort by log(u) / w, largest first
        std::vector<double> key(n);
        for(int b = 0; b < n; ++b)
            key[b] = std::log(std::max(unif(rng), 1e-300)) / (w(b) + floor_w);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] > key[b]; });
        s = std::min(n, std::max(rrqr_init_samples, fixed_rank ? k_fixed + 16 : 2 * rank_hint + 32));
    }

    // When the sample would cover half of the block or more, sampling no longer saves anything
    // (and adds the verification): the whole block is used (exact).
    auto clampSample = [&](int v) { return (sampled && 2 * v >= n) ? n : std::min(n, v); };
    s = clampSample(s);

    Mat C(m, 0);           // sampled columns A(:, order[0:s_done])
    int s_done = 0;
    std::vector<int> perm;
    const int oversampling = 10;

    while(true)
    {
        // Evaluate the new sampled columns:
        if(s > s_done)
        {
            std::vector<int> cols(order.begin() + s_done, order.begin() + s);
            for(int& c : cols)
                c += n_col_start;
            Mat Cnew = A->getEntries(rows, cols);
            Mat tmp(m, s);
            tmp << C, Cnew;
            C.swap(tmp);
            s_done = s;
        }

        const double normC_sq = C.squaredNorm();
        const double eta      = (sampled && s < n) ? rrqr_safety : 1.0;
        const double stop_sq  = fixed_rank ? -1.0 : eta * eta * tol * tol * normC_sq;
        const int k_max       = fixed_rank ? k_fixed : std::min(m, s);

        Mat M = C.transpose();
        double rem_sq;
        const int k = pivotedQR(M, stop_sq, k_max, perm, &rem_sq);

        // The rank reached the size of the sample: the sample is too small to see the rank.
        // The sample must be about twice the rank, otherwise the rows chosen fit the sampled columns but
        // not the others (and the verification fails): enlarge it first.
        if(!fixed_rank && s < n && k > s / 2 - oversampling && k < m)
        {
            ++rrqr_resamples;
            s = clampSample(std::max(2 * s, 2 * k + 32));
            continue;
        }

        L = interpolationMatrix(M, k, perm);
        std::vector<int> skel(k);
        for(int l = 0; l < k; ++l)
            skel[l] = n_row_start + perm[l];
        std::vector<int> all_cols(n);
        for(int b = 0; b < n; ++b)
            all_cols[b] = n_col_start + b;

        // Exact: every column was used, the error is ||R22||_F.
        if(s == n)
        {
            // Here C = A(:, order); the skeleton rows of A are rows of C (no new evaluation).
            Mat Askel(k, n);
            for(int b = 0; b < n; ++b)
                for(int l = 0; l < k; ++l)
                    Askel(l, order[b]) = C(perm[l], b);
            R = Askel.transpose();
            return normC_sq > 0 ? std::sqrt(rem_sq / normC_sq) : 0.0;
        }

        R = (k > 0) ? Mat(A->getEntries(skel, all_cols).transpose()) : Mat(Mat::Zero(n, 0));

        // Verification. The error on the sampled columns is known exactly (rem_sq). For the other columns
        // it is estimated on random rows drawn with probability q_i proportional to the squared norm of the
        // row in the sample C (importance sampling, unbiased): the residual of an ID is largest where A is
        // largest, so these rows are the ones to check.
        const int n_out = n - s;
        std::vector<int> out(order.begin() + s, order.end());
        std::vector<int> out_glob(out);
        for(int& c : out_glob)
            c += n_col_start;
        Vec q = C.rowwise().squaredNorm();
        q.array() += 0.1 * q.mean() + 1e-300;
        q /= q.sum();
        const int r_t = std::max(rrqr_test_samples, s / 4);
        std::discrete_distribution<int> pick(q.data(), q.data() + m);
        std::vector<int> count(m, 0);
        for(int a = 0; a < r_t; ++a)
            ++count[pick(rng)];
        std::vector<int> ur, ur_glob;
        for(int i = 0; i < m; ++i)
            if(count[i] > 0)
            {
                ur.push_back(i);
                ur_glob.push_back(n_row_start + i);
            }
        Mat AU = A->getEntries(ur_glob, out_glob);                  // |ur| x n_out
        Mat Rout(n_out, k);
        for(int b = 0; b < n_out; ++b)
            Rout.row(b) = R.row(out[b]);
        Mat LU(ur.size(), k);
        for(size_t a = 0; a < ur.size(); ++a)
            LU.row(a) = L.row(ur[a]);
        Mat EU = AU - LU * Rout.transpose();
        double err_out = 0, norm_out = 0;
        Vec col_res = Vec::Zero(n_out);
        for(size_t a = 0; a < ur.size(); ++a)
        {
            const double wgt = count[ur[a]] / (double(r_t) * q(ur[a]));
            err_out  += wgt * EU.row(a).squaredNorm();
            norm_out += wgt * AU.row(a).squaredNorm();
            col_res  += wgt * EU.row(a).cwiseAbs2().transpose();
        }
        const double err_sq  = rem_sq + err_out;
        const double norm_sq = normC_sq + norm_out;

        if(fixed_rank || err_sq <= tol * tol * norm_sq)
            return norm_sq > 0 ? std::sqrt(err_sq / norm_sq) : 0.0;

        ++rrqr_verify_fails;
        // Failed: the columns with the largest estimated residual enter the sample first, and the sample
        // at least doubles.
        std::vector<int> idx(n_out);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return col_res(a) > col_res(b); });
        const int n_add = std::min(n_out, std::max(32, s));
        std::vector<int> next(order.begin(), order.begin() + s);
        std::vector<char> used(n_out, 0);
        for(int a = 0; a < n_add; ++a)
        {
            next.push_back(out[idx[a]]);
            used[idx[a]] = 1;
        }
        for(int b = 0; b < n_out; ++b)
            if(!used[b])
                next.push_back(out[b]);
        order.swap(next);
        s = clampSample(s + n_add);
    }
}
