// [HODLR_enhanced] Ordering of the points before building a HODLR matrix.
//
// HODLR splits every node of the index range [start, start + n) into [start, start + n/2) and the rest,
// for a fixed number of levels. The quality of the compression therefore depends only on the ORDER of the
// points: each half must be a compact cluster. All the orderings below split a node at the MEDIAN of a
// projection of its points on a direction, so that they fit the HODLR halving exactly:
//
//   "kd"          direction = coordinate axis with the largest variance in the node
//   "pca"         direction = first principal axis of the node
//   "2means"      direction = c2 - c1, where c1, c2 are the centres found by 2-means on the node
//                 (balanced 2-means: the node is cut at the median along that direction)
//   "kd_hodlrlib" ordering of the original HODLRlib (getKDTreeSorted): coordinate (level mod d), sorted by
//                 ABSOLUTE value (fabs), which puts x and -x in the same half on centred data. Kept only for
//                 comparisons.
//   "none"        the order given by the user
#ifndef __HODLR_Ordering__
#define __HODLR_Ordering__

#include <string>
#include <vector>
#include "HODLR_Matrix.hpp"

// X: N x d points (one point per row). n_levels: as HODLR::numberOfLevels(N, M).
// Returns perm such that X(perm[i], :) is the i-th point of the HODLR ordering.
std::vector<int> hodlrOrdering(const Mat& X, int n_levels, const std::string& method, unsigned seed = 0);

#endif
