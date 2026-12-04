#ifndef __LowRank__
#define __LowRank__

#include <Eigen/Dense>
#include <atomic>
#include "HODLR_Matrix.hpp"

class LowRank
{
private:
    // Used by the rook-pivoting routine:
    void maxAbsVector(const Vec& v, 
                      const std::set<int>& allowed_indices, 
                      dtype& max, int& index
                     );

    void rookPiv(Mat& L,  Mat& R, double rank_or_tolerance,
                 int n_row_start, int n_col_start, 
                 int n_rows, int n_cols
                );

    void queenPiv(Mat& L,  Mat& R, double rank_or_tolerance,
                  int n_row_start, int n_col_start, 
                  int n_rows, int n_cols
                 );

    void SVD(Mat& L,  Mat& R, double rank_or_tolerance,
             int n_row_start, int n_col_start, 
             int n_rows, int n_cols
            );

    void rSVD(Mat& L,  Mat& R, int rank,
              int n_row_start, int n_col_start, 
              int n_rows, int n_cols
             );

    void RRQR(Mat& L,  Mat& R, double rank_or_tolerance,
              int n_row_start, int n_col_start, 
              int n_rows, int n_cols
             );

    // [HODLR_enhanced] interpolative decomposition A ~ L * R^T (L = interpolation matrix, R^T = skeleton rows
    // of A) computed by a column-pivoted QR that stops as soon as the relative Frobenius error <= tolerance.
    //  sampled = false ("rrqr_exact"): QR on the whole block -> the error bound is exact.
    //  sampled = true  ("rrqr")      : QR on random columns of the block, then verification on fresh random
    //                                  columns; more columns are added until the estimate passes.
    // Returns the (estimated) relative Frobenius error of the block.
    double rrqrID(Mat& L, Mat& R, double rank_or_tolerance,
                  int n_row_start, int n_col_start,
                  int n_rows, int n_cols, bool sampled
                 );

public:

    HODLR_Matrix* A;
    // Global size of the matrix:
    int N;
    // Type for the factorization:
    std::string type;
    // Matrices in which the factorization is stored
    Mat L, R;

    // [HODLR_enhanced] base seed for the random column sampling of "rrqr" (each block derives its own
    // generator from it and from its position, so results do not depend on the number of threads).
    unsigned seed = 0;
    // [HODLR_enhanced] parameters of the sampled RRQR (see LowRank_RRQR.cpp)
    int    rrqr_init_samples = 96;   // initial number of sampled columns
    int    rrqr_test_samples = 32;   // minimum number of fresh columns used for the verification
    double rrqr_safety       = 0.5;  // the QR on the sample stops at safety * tolerance
    // hint for the rank of the blocks being compressed (HODLR::assemble sets it to the largest rank of the
    // previous level: ranks decrease down the tree, so the first sample is then large enough at once)
    int    rank_hint         = 0;
    // counters (statistics): sample too small for the rank / verification failed
    std::atomic<long long> rrqr_resamples{0}, rrqr_verify_fails{0};

    // Constructor:
    LowRank(HODLR_Matrix* A, std::string type = "rookPivoting")
    {
        this->type = type;
        this->A    = A;
        this->N    = A->N;
    }

    // err_est (optional): estimated relative Frobenius error of the block ("rrqr", "rrqr_exact"),
    // -1 for the methods that do not estimate it (ACA / rook pivoting, ...).
    void getFactorization(Mat& L,  Mat& R, double rank_or_tolerance = 1e-8,
                          int n_row_start = 0, int n_col_start = 0, 
                          int n_rows = -1, int n_cols = -1,
                          double* err_est = nullptr
                         );

    // The following functions are needed for the Python Interface:
    void factorize(double rank_or_tolerance,
                   int n_row_start = 0, int n_col_start = 0, 
                   int n_rows = -1, int n_cols = -1
                  )
    {
        getFactorization(L, R, rank_or_tolerance, n_row_start, n_col_start, n_rows, n_cols);
    }

    Mat getL()
    {
        return L;
    }

    Mat getR()
    {
        return R;
    }
};

#endif
