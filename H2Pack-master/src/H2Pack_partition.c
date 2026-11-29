#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include <omp.h>

#include "H2Pack_config.h"
#include "H2Pack_typedef.h"
#include "H2Pack_aux_structs.h"
#include "H2Pack_utils.h"
#include "H2Pack_partition.h"
#include "utils.h"

// First pass over points [i_s, i_e) of a node: find the sub-box of each point and 
// count the points falling in each sub-box
static void H2P_bisect_count_chunk(
    const int i_s, const int i_e, const int pt_dim, const int n_point, const DTYPE *enbox, 
    const DTYPE *coord_s_ptr, int *child_idx, int *sub_cnt
)
{
    for (int i = i_s; i < i_e; i++) child_idx[i] = 0;
    for (int j = 0; j < pt_dim; j++)
    {
        const DTYPE enbox_corner_j = enbox[j];
        const DTYPE enbox_width_j  = enbox[pt_dim + j];
        const DTYPE *coord_dim_j_s = coord_s_ptr + j * n_point;
        for (int i = i_s; i < i_e; i++)
        {
            DTYPE rel_coord = coord_dim_j_s[i] - enbox_corner_j;
            int rel_idx = (2.0 * rel_coord >= enbox_width_j) ? 1 : 0;
            child_idx[i] += rel_idx << j;
        }
    }
    for (int i = i_s; i < i_e; i++) sub_cnt[child_idx[i]]++;
}

// Second pass over points [i_s, i_e) of a node: move each point to the next free slot 
// of its sub-box. sub_pos[c] is where the first point of this chunk that falls in sub-box 
// c goes, so that the chunks together perform one stable bucket sort.
static void H2P_bisect_scatter_chunk(
    const int i_s, const int i_e, const int xpt_dim, const int n_point, const int *child_idx, int *sub_pos, 
    const DTYPE *src_coord, const int *src_idx, DTYPE *dst_coord, int *dst_idx
)
{
    // Notice: we need to copy both coordinates and extended information
    if (xpt_dim == 2)
    {
        const DTYPE *src_coord1 = src_coord + n_point;
        DTYPE *dst_coord1 = dst_coord + n_point;
        for (int i = i_s; i < i_e; i++)
        {
            int dst = sub_pos[child_idx[i]]++;
            dst_coord[dst]  = src_coord[i];
            dst_coord1[dst] = src_coord1[i];
            dst_idx[dst]    = src_idx[i];
        }
        return;
    }
    for (int i = i_s; i < i_e; i++)
    {
        int dst = sub_pos[child_idx[i]]++;
        for (int j = 0; j < xpt_dim; j++)
            dst_coord[j * n_point + dst] = src_coord[j * n_point + i];
        dst_idx[dst] = src_idx[i];
    }
}

// Recursive part of H2P_bisection_partition_points(). It does not touch any shared 
// counter (the post-order indices are assigned afterwards by H2P_tree_set_po_idx()), and 
// a node only accesses its own range [coord_s, coord_e] of the point arrays, so sibling 
// sub-trees can be partitioned concurrently.
// The points of this node are in (src_coord, src_idx). Sorting them by sub-box moves 
// them to (dst_coord, dst_idx), where the children find them: the two buffers swap roles 
// on each level instead of being copied back, and a leaf that ends up in the temporary 
// buffer copies its points to (coord, coord_idx). 
// child_idx is a work array for the points of this node, n_thread == 1 disables tasking.
static H2P_tree_node_p H2P_bisect_recursive(
    const int level, const int coord_s, const int coord_e, const int pt_dim, const int xpt_dim, 
    const int n_point, const DTYPE max_leaf_size, const int max_leaf_points, const DTYPE *enbox, 
    DTYPE *coord, int *coord_idx, DTYPE *src_coord, int *src_idx, DTYPE *dst_coord, int *dst_idx, 
    int *child_idx, const int n_thread
)
{
    int node_npts = coord_e - coord_s + 1;
    int max_child = 1 << pt_dim;
    DTYPE box_size = enbox[pt_dim];
    
    H2P_tree_node_p node;
    H2P_tree_node_init(&node, pt_dim);
    node->pt_cluster[0] = coord_s;
    node->pt_cluster[1] = coord_e;
    node->po_idx = -1;
    node->level  = level;
    memcpy(node->enbox, enbox, sizeof(DTYPE) * pt_dim * 2);
    
    // 1. If the size of current box or the number of points in current box
    //    is smaller than the threshold, set current box as a leaf node
    if ((node_npts <= max_leaf_points) || (box_size <= max_leaf_size))
    {
        if (src_coord != coord)
        {
            for (int j = 0; j < xpt_dim; j++)
            {
                int dim_j_offset = j * n_point + coord_s;
                memcpy(coord + dim_j_offset, src_coord + dim_j_offset, sizeof(DTYPE) * node_npts);
            }
            memcpy(coord_idx + coord_s, src_idx + coord_s, sizeof(int) * node_npts);
        }
        node->n_child = 0;
        node->n_node  = 1;
        node->height  = 0;
        return node;
    }
    
    // 2. Bisection partition points in current box: get the sub-box each point is in 
    //    and the number of points in each sub-box
    int n_chunk = 1;
    if (n_thread > 1 && node_npts >= BISECT_PAR_NPTS)
    {
        n_chunk = node_npts / BISECT_CHUNK_NPTS;
        if (n_chunk > n_thread) n_chunk = n_thread;
    }
    int *sub_cnt = (int*) malloc(sizeof(int) * (n_chunk + 1) * max_child);
    int *sub_displs = (int*) malloc(sizeof(int) * (max_child + 1));
    ASSERT_PRINTF(
        sub_cnt != NULL && sub_displs != NULL,
        "Failed to allocate working buffer of size %d for sub-nodes\n",
        (n_chunk + 2) * max_child + 1
    );
    memset(sub_cnt, 0, sizeof(int) * (n_chunk + 1) * max_child);
    const DTYPE *src_coord_s = src_coord + coord_s;
    if (n_chunk == 1)
    {
        H2P_bisect_count_chunk(0, node_npts, pt_dim, n_point, enbox, src_coord_s, child_idx, sub_cnt);
    } else {
        for (int k = 0; k < n_chunk; k++)
        {
            int i_s = (int) ((long long) node_npts * k / n_chunk);
            int i_e = (int) ((long long) node_npts * (k + 1) / n_chunk);
            int *sub_cnt_k = sub_cnt + k * max_child;
            #pragma omp task firstprivate(i_s, i_e, sub_cnt_k)
            H2P_bisect_count_chunk(i_s, i_e, pt_dim, n_point, enbox, src_coord_s, child_idx, sub_cnt_k);
        }
        #pragma omp taskwait
    }
    
    // 3. Bucket sort all points according to the sub-box a point in. 
    //    Turn sub_cnt[k, c] into the position of the first point of chunk k in sub-box c.
    int *sub_node_npts = sub_cnt + n_chunk * max_child;
    sub_displs[0] = 0;
    for (int c = 0; c < max_child; c++)
    {
        int pos = coord_s + sub_displs[c];
        for (int k = 0; k < n_chunk; k++)
        {
            int cnt_kc = sub_cnt[k * max_child + c];
            sub_cnt[k * max_child + c] = pos;
            pos += cnt_kc;
        }
        sub_node_npts[c]  = pos - coord_s - sub_displs[c];
        sub_displs[c + 1] = sub_displs[c] + sub_node_npts[c];
    }
    ASSERT_PRINTF(
        sub_displs[max_child] == node_npts, 
        "Error in children nodes partitioning, level = %d, point indices = [%d, %d]\n",
        level, coord_s, coord_e
    );
    const int *src_idx_s = src_idx + coord_s;
    if (n_chunk == 1)
    {
        H2P_bisect_scatter_chunk(
            0, node_npts, xpt_dim, n_point, child_idx, sub_cnt, 
            src_coord_s, src_idx_s, dst_coord, dst_idx
        );
    } else {
        for (int k = 0; k < n_chunk; k++)
        {
            int i_s = (int) ((long long) node_npts * k / n_chunk);
            int i_e = (int) ((long long) node_npts * (k + 1) / n_chunk);
            int *sub_pos_k = sub_cnt + k * max_child;
            #pragma omp task firstprivate(i_s, i_e, sub_pos_k)
            H2P_bisect_scatter_chunk(
                i_s, i_e, xpt_dim, n_point, child_idx, sub_pos_k, 
                src_coord_s, src_idx_s, dst_coord, dst_idx
            );
        }
        #pragma omp taskwait
    }
    
    // 4. Prepare enclosing box data for each sub-box
    int n_child = 0;
    DTYPE *sub_box      = (DTYPE*) malloc(sizeof(DTYPE) * max_child * pt_dim * 2);
    int   *sub_coord_se = (int*)   malloc(sizeof(int)   * max_child * 2);
    ASSERT_PRINTF(
        sub_box != NULL && sub_coord_se != NULL,
        "Failed to allocate working buffer of size %d for sub-nodes\n",
        max_child * (pt_dim + 1) * 2
    );
    for (int i = 0; i < max_child; i++)
    {
        if (sub_node_npts[i] == 0) continue;
        DTYPE *sub_box_child = sub_box + n_child * pt_dim * 2;
        for (int j = 0; j < pt_dim; j++)
        {
            // Bit j of a sub-box index tells which half of dimension j the sub-box is
            int sub_rel_idx_ij = (i >> j) & 1;
            sub_box_child[j] = enbox[j] + 0.5 * enbox[pt_dim + j] * sub_rel_idx_ij - 1e-12;
            sub_box_child[pt_dim + j] = 0.5 * enbox[pt_dim + j] + 2e-12;
        }
        sub_coord_se[2 * n_child + 0] = coord_s + sub_displs[i];
        sub_coord_se[2 * n_child + 1] = coord_s + sub_displs[i + 1] - 1;
        n_child++;
    }
    
    // 5. Recursively partition each sub-box, the sorted points are in the dst buffers now
    for (int i = 0; i < n_child; i++)
    {
        int coord_s_i = sub_coord_se[2 * i + 0];
        int coord_e_i = sub_coord_se[2 * i + 1];
        DTYPE *sub_box_i = sub_box + i * pt_dim * 2;
        int *child_idx_i = child_idx + (coord_s_i - coord_s);
        #pragma omp task firstprivate(i, coord_s_i, coord_e_i, sub_box_i, child_idx_i) \
                         if(n_thread > 1 && coord_e_i - coord_s_i + 1 >= BISECT_TASK_NPTS)
        node->children[i] = H2P_bisect_recursive(
            level + 1, coord_s_i, coord_e_i, pt_dim, xpt_dim, n_point, 
            max_leaf_size, max_leaf_points, sub_box_i, 
            coord, coord_idx, dst_coord, dst_idx, src_coord, src_idx, 
            child_idx_i, n_thread
        );
    }
    #pragma omp taskwait
    
    // 6. Store information of this node
    int n_node = 1, max_child_height = 0;
    for (int i = 0; i < n_child; i++)
    {
        H2P_tree_node_p child_node_i = (H2P_tree_node_p) node->children[i];
        n_node += child_node_i->n_node;
        max_child_height = MAX(max_child_height, child_node_i->height);
    }
    node->n_child = n_child;
    node->n_node  = n_node;
    node->height  = max_child_height + 1;

    // 7. Free temporary arrays
    free(sub_coord_se);
    free(sub_box);
    free(sub_displs);
    free(sub_cnt);
    
    return node;
}

// Index the nodes of a sub-tree in post order and count its leaves and levels
static void H2P_tree_set_po_idx(H2P_tree_node_p node, H2P_partition_vars_p part_vars)
{
    if (node->level > part_vars->max_level) part_vars->max_level = node->level;
    for (int i = 0; i < node->n_child; i++)
        H2P_tree_set_po_idx((H2P_tree_node_p) node->children[i], part_vars);
    if (node->n_child == 0) part_vars->n_leaf_node++;
    node->po_idx = part_vars->curr_po_idx;
    part_vars->curr_po_idx++;
}

// Hierarchical partitioning of the given points.
// Tree nodes are indexed in post order.
// Input parameters:
//   level           : Level of current node (root == 0)
//   coord_s         : Index of the first point in this box
//   coord_e         : Index of the last point in this box
//   pt_dim          : Dimension of point coordinate
//   xpt_dim         : Dimension of extended point coordinate (for RPY)
//   n_point         : Total number of points
//   max_leaf_size   : Maximum box size for leaf nodes
//   max_leaf_points : Maximum number of points for leaf nodes
//   enbox           : Box that encloses all points in this node. 
//                     enbox[0 : pt_dim-1] are the corner with the smallest
//                     x/y/z/... coordinates. enbox[pt_dim : 2*pt_dim-1] are  
//                     the sizes of this box.
//   coord           : Array, size n_point * pt_dim, point coordinates.
//   coord_tmp       : Temporary array for sorting coord
//   coord_idx       : Array, size n_point, original index of each point
//   coord_idx_tmp   : Temporary array for sorting coord_idx
//   part_vars       : Structure for storing working variables and arrays in point partitioning
//   n_thread        : Number of threads to use in the partitioning
// Output parameters:
//   coord           : Sorted coordinates
//   <return>        : Information of current node
// The sub-trees are built concurrently with OpenMP tasks when n_thread > 1 and this 
// function is called outside a parallel region. Sorting the points of a node is a stable 
// bucket sort whatever the number of threads, and the nodes are indexed afterwards in one 
// serial traversal, so the result does not depend on the number of threads.
H2P_tree_node_p H2P_bisection_partition_points(
    int level, int coord_s, int coord_e, const int pt_dim, const int xpt_dim, const int n_point, 
    const DTYPE max_leaf_size, const int max_leaf_points, DTYPE *enbox, 
    DTYPE *coord, DTYPE *coord_tmp, int *coord_idx, int *coord_idx_tmp, 
    H2P_partition_vars_p part_vars, const int n_thread
)
{
    int node_npts = coord_e - coord_s + 1;
    
    // 1. Check the enclosing box
    int alloc_enbox = 0;
    if (enbox == NULL)
    {
        alloc_enbox = 1;
        enbox = (DTYPE*) malloc(sizeof(DTYPE) * pt_dim * 2);
        DTYPE *center = (DTYPE*) malloc(sizeof(DTYPE) * pt_dim);
        memset(center, 0, sizeof(DTYPE) * pt_dim);
        // Calculate the center of points in this box
        for (int j = 0; j < pt_dim; j++)
        {
            DTYPE *coord_dim_j = coord + j * n_point;
            for (int i = coord_s; i <= coord_e; i++)
                center[j] += coord_dim_j[i];
        }
        DTYPE semi_box_size = 0.0;
        DTYPE npts = (DTYPE) node_npts;
        for (int j = 0; j < pt_dim; j++) center[j] /= npts;
        // Calculate the box size
        for (int j = 0; j < pt_dim; j++)
        {
            DTYPE *coord_dim_j = coord + j * n_point;
            DTYPE center_j = center[j];
            for (int i = coord_s; i <= coord_e; i++)
            {
                DTYPE tmp = DABS(coord_dim_j[i] - center_j);
                semi_box_size = MAX(semi_box_size, tmp);
            }
        }
        semi_box_size = semi_box_size + 1e-8;
        // Give the center a small random shift to prevent highly symmetric point distributions
        // Use a fixed random seed here to get the same partitioning for repeated tests
        DTYPE shift_scale = semi_box_size * 1e-3;
        srand48(19241112);
        for (int j = 0; j < pt_dim; j++) 
        {
            DTYPE shift_j = (DTYPE) drand48() * 0.5 + 0.25;
            center[j] += shift_j * shift_scale;
        }
        // Recalculate the box size
        semi_box_size = 0.0;
        for (int j = 0; j < pt_dim; j++)
        {
            DTYPE *coord_dim_j = coord + j * n_point;
            DTYPE center_j = center[j];
            for (int i = coord_s; i <= coord_e; i++)
            {
                DTYPE tmp = DABS(coord_dim_j[i] - center_j);
                semi_box_size = MAX(semi_box_size, tmp);
            }
        }
        semi_box_size = semi_box_size + 1e-8;
        for (int j = 0; j < pt_dim; j++)
        {
            enbox[j] = center[j] - semi_box_size - 2e-12;
            enbox[pt_dim + j] = 2 * semi_box_size + 4e-12;
        }
        free(center);
    }  // End of "if (enbox == NULL)"
    
    // 2. Build the sub-tree of this node
    int *child_idx = (int*) malloc(sizeof(int) * node_npts);
    ASSERT_PRINTF(child_idx != NULL, "Failed to allocate index array of size %d for bisection partitioning\n", node_npts);
    int part_n_thread = n_thread;
    if (part_n_thread < 1 || omp_in_parallel() || node_npts < BISECT_PAR_NPTS) part_n_thread = 1;
    H2P_tree_node_p node = NULL;
    if (part_n_thread > 1)
    {
        #pragma omp parallel num_threads(part_n_thread)
        #pragma omp single
        node = H2P_bisect_recursive(
            level, coord_s, coord_e, pt_dim, xpt_dim, n_point, max_leaf_size, max_leaf_points, enbox, 
            coord, coord_idx, coord, coord_idx, coord_tmp, coord_idx_tmp, child_idx, part_n_thread
        );
    } else {
        node = H2P_bisect_recursive(
            level, coord_s, coord_e, pt_dim, xpt_dim, n_point, max_leaf_size, max_leaf_points, enbox, 
            coord, coord_idx, coord, coord_idx, coord_tmp, coord_idx_tmp, child_idx, 1
        );
    }
    free(child_idx);
    if (alloc_enbox) free(enbox);
    
    // 3. Index the nodes in post order
    H2P_tree_set_po_idx(node, part_vars);
    
    return node;
}

// ======================================================================================
// PCA, APD and 2-means trees (binary trees, H2P_TREE_PCA, H2P_TREE_APD, H2P_TREE_2MEANS)
// ======================================================================================

// Projection of a point of a node on the principal direction, with its position in the point arrays
typedef struct
{
    DTYPE key;
    int   pos;
} H2P_ball_key_t;

// Strict total order on the keys: by projection, ties broken by position (deterministic, and no two 
// keys are equal, so the selection below has no equal elements to handle)
static inline int H2P_ball_key_less(const H2P_ball_key_t *a, const H2P_ball_key_t *b)
{
    return (a->key < b->key) || (a->key == b->key && a->pos < b->pos);
}

static inline void H2P_ball_key_swap(H2P_ball_key_t *a, H2P_ball_key_t *b)
{
    H2P_ball_key_t t = *a; *a = *b; *b = t;
}

// Quickselect: reorder keys[0 : m-1] so that keys[0 : k-1] are the k smallest keys (in any order) and 
// keys[k : m-1] the others, 0 < k < m. Average cost O(m), no full sort. Pivot: median of the first, 
// middle and last keys of the current range (worst case O(m^2), not met on usual data).
static void H2P_ball_key_select(H2P_ball_key_t *keys, const int m, const int k)
{
    int lo = 0, hi = m - 1;
    while (hi > lo)
    {
        // Median of three moved to keys[hi], then Lomuto partition of [lo, hi]
        int mid = lo + (hi - lo) / 2;
        if (H2P_ball_key_less(&keys[mid], &keys[lo])) H2P_ball_key_swap(&keys[mid], &keys[lo]);
        if (H2P_ball_key_less(&keys[hi],  &keys[lo])) H2P_ball_key_swap(&keys[hi],  &keys[lo]);
        if (H2P_ball_key_less(&keys[mid], &keys[hi])) H2P_ball_key_swap(&keys[mid], &keys[hi]);
        const H2P_ball_key_t pivot = keys[hi];
        int store = lo;
        for (int i = lo; i < hi; i++)
            if (H2P_ball_key_less(&keys[i], &pivot)) H2P_ball_key_swap(&keys[i], &keys[store++]);
        H2P_ball_key_swap(&keys[store], &keys[hi]);
        // keys[lo : store-1] < pivot = keys[store] < keys[store+1 : hi]
        if (store == k) return;
        if (store < k) lo = store + 1;
        else hi = store - 1;
    }
}

// Squared distance between point i (column of coord, leading dimension n_point) and vector c
static inline DTYPE H2P_ball_dist2(const DTYPE *coord, const int n_point, const int pt_dim, const int i, const DTYPE *c)
{
    DTYPE d2 = 0.0;
    for (int k = 0; k < pt_dim; k++)
    {
        DTYPE t = coord[k * n_point + i] - c[k];
        d2 += t * t;
    }
    return d2;
}

// Principal direction of the points [s, e] (centroid c): power iteration on the covariance 
// matrix sum_i (x_i - c) (x_i - c)^T, never formed. Start vector: x_far - c, where x_far is 
// the point farthest from c. Stops when 1 - |v_new . v_old| < PCA_POWER_TOL or after 
// PCA_POWER_MAXIT iterations. If all points coincide with c, v = first unit vector.
static void H2P_pca_direction(
    const DTYPE *coord, const int n_point, const int pt_dim, const int s, const int e, 
    const DTYPE *c, const int i_far, DTYPE *v, DTYPE *w
)
{
    DTYPE nv = 0.0;
    for (int k = 0; k < pt_dim; k++)
    {
        v[k] = coord[k * n_point + i_far] - c[k];
        nv += v[k] * v[k];
    }
    if (nv == 0.0)
    {
        memset(v, 0, sizeof(DTYPE) * pt_dim);
        v[0] = 1.0;
        return;
    }
    nv = DSQRT(nv);
    for (int k = 0; k < pt_dim; k++) v[k] /= nv;
    for (int it = 0; it < PCA_POWER_MAXIT; it++)
    {
        // w = sum_i ((x_i - c) . v) (x_i - c)
        memset(w, 0, sizeof(DTYPE) * pt_dim);
        for (int i = s; i <= e; i++)
        {
            DTYPE p = 0.0;
            for (int k = 0; k < pt_dim; k++) p += (coord[k * n_point + i] - c[k]) * v[k];
            for (int k = 0; k < pt_dim; k++) w[k] += p * (coord[k * n_point + i] - c[k]);
        }
        DTYPE nw = 0.0, dot = 0.0;
        for (int k = 0; k < pt_dim; k++) nw += w[k] * w[k];
        if (nw == 0.0) return;
        nw = DSQRT(nw);
        for (int k = 0; k < pt_dim; k++)
        {
            w[k] /= nw;
            dot += w[k] * v[k];
        }
        memcpy(v, w, sizeof(DTYPE) * pt_dim);
        if (1.0 - DABS(dot) < PCA_POWER_TOL) return;
    }
}

// splitmix64: next 64-bit pseudo-random value of the generator state x
static inline unsigned long long H2P_apd_rand64(unsigned long long *x)
{
    unsigned long long z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Splitting direction of the APD tree (McCartin-Lim, McGregor, Wang, ICML 2012, Algorithm 2) for 
// the points [s, e] with centroid c:
//   v = random vector with independent standard normal entries (uniformly distributed direction), 
//       generator seeded with APD_SEED and the node position (s, e): reproducible, independent of 
//       the number of threads
//   repeat APD_POWER_ITERS times: v = C v / |C v|, C = sum_i (x_i - c) (x_i - c)^T (never formed)
// The article writes the iteration with the points x_h and assumes mean(S) = 0: the points are 
// centered here. If C v = 0 (all points coincide with c), the iteration stops and v is kept.
static void H2P_apd_direction(
    const DTYPE *coord, const int n_point, const int pt_dim, const int s, const int e, 
    const DTYPE *c, DTYPE *v, DTYPE *w
)
{
    unsigned long long state = APD_SEED ^ (0x632BE59BD9B4E019ULL * (unsigned long long) (s + 1))
                                        ^ (0x8CB92BA72F3D8DD7ULL * (unsigned long long) (e + 1));
    DTYPE nv = 0.0;
    for (int k = 0; k < pt_dim; k++)
    {
        // Box-Muller: u1 in (0, 1], u2 in [0, 1)
        DTYPE u1 = ((DTYPE) (H2P_apd_rand64(&state) >> 11) + 1.0) * (1.0 / 9007199254740992.0);
        DTYPE u2 =  (DTYPE) (H2P_apd_rand64(&state) >> 11)        * (1.0 / 9007199254740992.0);
        v[k] = DSQRT(-2.0 * DLOG(u1)) * DCOS(2.0 * M_PI * u2);
        nv += v[k] * v[k];
    }
    nv = DSQRT(nv);
    for (int k = 0; k < pt_dim; k++) v[k] /= nv;
    for (int it = 0; it < APD_POWER_ITERS; it++)
    {
        // w = C v = sum_i ((x_i - c) . v) (x_i - c)
        memset(w, 0, sizeof(DTYPE) * pt_dim);
        for (int i = s; i <= e; i++)
        {
            DTYPE p = 0.0;
            for (int k = 0; k < pt_dim; k++) p += (coord[k * n_point + i] - c[k]) * v[k];
            for (int k = 0; k < pt_dim; k++) w[k] += p * (coord[k * n_point + i] - c[k]);
        }
        DTYPE nw = 0.0;
        for (int k = 0; k < pt_dim; k++) nw += w[k] * w[k];
        if (nw == 0.0) return;
        nw = DSQRT(nw);
        for (int k = 0; k < pt_dim; k++) v[k] = w[k] / nw;
    }
}

// Outlier test of the APD tree (McCartin-Lim, McGregor, Wang, ICML 2012, Algorithm 1 and Definition 3.2)
// for the points [s, e]: S has outliers if D^2(S) > APD_OUTLIER_C * Delta_a^2(S), where
//   D(S) = max_x |x - a|, a = x_s (the article allows any point a of S; Delta(S)/2 <= D(S) <= Delta(S))
//   Delta_a^2(S) = 1/|S|^2 sum_{x,y} |x - y|^2 = 2/|S| sum_x |x - mean(S)|^2 (Definition 2.1)
// sum_d2 = sum_x |x - mean(S)|^2, already computed by the caller.
static int H2P_apd_has_outliers(
    const DTYPE *coord, const int n_point, const int pt_dim, const int s, const int e,
    const DTYPE sum_d2, DTYPE *a
)
{
    for (int k = 0; k < pt_dim; k++) a[k] = coord[k * n_point + s];
    DTYPE D2 = 0.0;
    for (int i = s; i <= e; i++) D2 = MAX(D2, H2P_ball_dist2(coord, n_point, pt_dim, i, a));
    const DTYPE avg_diam2 = 2.0 * sum_d2 / (DTYPE) (e - s + 1);
    return (D2 > APD_OUTLIER_C * avg_diam2);
}

// 2-means clustering of the points [s, e]: label[i] = 0 or 1 for i in [s, e].
// Initial centers: c0 = the point farthest from the centroid (i_far), c1 = the point farthest 
// from c0. Lloyd iterations: each point goes to the nearest center (ties: cluster 0), then 
// each center becomes the mean of its cluster; stops when no label changes or after 
// TWOMEANS_MAXIT iterations.
// Return the number of points in cluster 0, or -1 if a cluster is empty (all points 
// coincide, or a cluster lost all its points during the iterations).
static int H2P_2means(
    const DTYPE *coord, const int n_point, const int pt_dim, const int s, const int e, 
    const int i_far, int *label, DTYPE *c0, DTYPE *c1
)
{
    for (int k = 0; k < pt_dim; k++) c0[k] = coord[k * n_point + i_far];
    int i_far2 = i_far;
    DTYPE d2_max = 0.0;
    for (int i = s; i <= e; i++)
    {
        DTYPE d2 = H2P_ball_dist2(coord, n_point, pt_dim, i, c0);
        if (d2 > d2_max) { d2_max = d2; i_far2 = i; }
    }
    if (d2_max == 0.0) return -1;
    for (int k = 0; k < pt_dim; k++) c1[k] = coord[k * n_point + i_far2];

    for (int i = s; i <= e; i++) label[i] = -1;
    int n0 = 0;
    for (int it = 0; it < TWOMEANS_MAXIT; it++)
    {
        // Assignment step
        int n_changed = 0;
        n0 = 0;
        for (int i = s; i <= e; i++)
        {
            DTYPE d0 = H2P_ball_dist2(coord, n_point, pt_dim, i, c0);
            DTYPE d1 = H2P_ball_dist2(coord, n_point, pt_dim, i, c1);
            int lab = (d1 < d0) ? 1 : 0;
            if (lab != label[i]) n_changed++;
            label[i] = lab;
            n0 += (lab == 0);
        }
        if (n0 == 0 || n0 == e - s + 1) return -1;
        if (n_changed == 0) break;
        // Update step
        memset(c0, 0, sizeof(DTYPE) * pt_dim);
        memset(c1, 0, sizeof(DTYPE) * pt_dim);
        for (int i = s; i <= e; i++)
        {
            DTYPE *c = (label[i] == 0) ? c0 : c1;
            for (int k = 0; k < pt_dim; k++) c[k] += coord[k * n_point + i];
        }
        DTYPE inv0 = 1.0 / (DTYPE) n0, inv1 = 1.0 / (DTYPE) (e - s + 1 - n0);
        for (int k = 0; k < pt_dim; k++)
        {
            c0[k] *= inv0;
            c1[k] *= inv1;
        }
    }
    return n0;
}

// Recursive part of H2P_ball_partition_points(). The points of this node are coord[:, s : e] 
// (leading dimension n_point, xpt_dim rows); they are reordered in place so that the points 
// of the first child come first. coord_tmp, idx_tmp, label are work arrays of size n_point 
// (x xpt_dim for coord_tmp), only their range [s, e] is used: sibling sub-trees use disjoint 
// ranges and can be built concurrently.
static H2P_tree_node_p H2P_ball_recursive(
    const int tree_type, const int level, const int s, const int e, const int pt_dim, 
    const int xpt_dim, const int n_point, const DTYPE max_leaf_size, const int max_leaf_points, 
    DTYPE *coord, int *coord_idx, DTYPE *coord_tmp, int *idx_tmp, int *label, const int n_thread
)
{
    const int npts = e - s + 1;
    H2P_tree_node_p node;
    H2P_tree_node_init_nchild(&node, pt_dim, 2);
    node->pt_cluster[0] = s;
    node->pt_cluster[1] = e;
    node->po_idx  = -1;
    node->level   = level;
    node->n_child = 0;
    node->n_node  = 1;
    node->height  = 0;

    // 1. Minimal enclosing box, centroid, radius and farthest point from the centroid
    DTYPE *buf = (DTYPE *) malloc(sizeof(DTYPE) * pt_dim * 4);
    ASSERT_PRINTF(buf != NULL, "Failed to allocate a work buffer of size %d\n", pt_dim * 4);
    DTYPE *c = buf, *v = buf + pt_dim, *w = buf + 2 * pt_dim, *c1 = buf + 3 * pt_dim;
    for (int k = 0; k < pt_dim; k++)
    {
        const DTYPE *x_k = coord + k * n_point;
        DTYPE min_k = x_k[s], max_k = x_k[s], sum_k = 0.0;
        for (int i = s; i <= e; i++)
        {
            min_k = MIN(min_k, x_k[i]);
            max_k = MAX(max_k, x_k[i]);
            sum_k += x_k[i];
        }
        node->enbox[k] = min_k;
        node->enbox[pt_dim + k] = max_k - min_k;
        c[k] = sum_k / (DTYPE) npts;
    }
    int i_far = s;
    DTYPE r2_max = 0.0, sum_d2 = 0.0;
    for (int i = s; i <= e; i++)
    {
        DTYPE d2 = H2P_ball_dist2(coord, n_point, pt_dim, i, c);
        sum_d2 += d2;
        if (d2 > r2_max) { r2_max = d2; i_far = i; }
    }
    const DTYPE radius = DSQRT(r2_max);

    // 2. Leaf node: few enough points, or diameter 2 * radius small enough
    if ((npts <= max_leaf_points) || (max_leaf_size > 0.0 && 2.0 * radius <= max_leaf_size))
    {
        free(buf);
        return node;
    }

    // 3. Split the points in two groups, n_left points in the first one. 
    //    pos_order[t], t = 0, ..., npts-1: position (in [s, e]) of the t-th point after reordering
    int n_left = 0;
    int *pos_order = (int *) malloc(sizeof(int) * npts);
    ASSERT_PRINTF(pos_order != NULL, "Failed to allocate an index array of size %d\n", npts);
    if (tree_type == H2P_TREE_PCA || tree_type == H2P_TREE_APD)
    {
        // Keys: projections on the splitting direction v (PCA: principal direction, APD: approximate
        // principal direction), or, for an APD node with outliers, squared distances to the centroid
        // (sphere cut); first child = the floor(npts/2) smallest keys
        const int sphere_cut = (tree_type == H2P_TREE_APD) && H2P_apd_has_outliers(coord, n_point, pt_dim, s, e, sum_d2, w);
        if (tree_type == H2P_TREE_PCA) H2P_pca_direction(coord, n_point, pt_dim, s, e, c, i_far, v, w);
        else if (!sphere_cut) H2P_apd_direction(coord, n_point, pt_dim, s, e, c, v, w);
        H2P_ball_key_t *keys = (H2P_ball_key_t *) malloc(sizeof(H2P_ball_key_t) * npts);
        ASSERT_PRINTF(keys != NULL, "Failed to allocate a key array of size %d\n", npts);
        for (int i = s; i <= e; i++)
        {
            DTYPE p = 0.0;
            if (sphere_cut) p = H2P_ball_dist2(coord, n_point, pt_dim, i, c);
            else for (int k = 0; k < pt_dim; k++) p += (coord[k * n_point + i] - c[k]) * v[k];
            keys[i - s].key = p;
            keys[i - s].pos = i;
        }
        n_left = npts / 2;
        H2P_ball_key_select(keys, npts, n_left);
        for (int t = 0; t < npts; t++) pos_order[t] = keys[t].pos;
        free(keys);
    } else {
        // 2-means clusters, original order inside each cluster
        n_left = H2P_2means(coord, n_point, pt_dim, s, e, i_far, label, c, c1);
        if (n_left < 0)
        {
            // A cluster is empty: the node cannot be split, it is kept as a leaf
            free(pos_order);
            free(buf);
            return node;
        }
        int t0 = 0, t1 = n_left;
        for (int i = s; i <= e; i++)
        {
            if (label[i] == 0) pos_order[t0++] = i;
            else pos_order[t1++] = i;
        }
    }
    free(buf);

    // 4. Reorder the points of this node (coordinates, extended coordinates and indices)
    for (int t = 0; t < npts; t++) idx_tmp[s + t] = coord_idx[pos_order[t]];
    memcpy(coord_idx + s, idx_tmp + s, sizeof(int) * npts);
    for (int k = 0; k < xpt_dim; k++)
    {
        DTYPE *x_k = coord + k * n_point;
        DTYPE *t_k = coord_tmp + k * n_point;
        for (int t = 0; t < npts; t++) t_k[s + t] = x_k[pos_order[t]];
        memcpy(x_k + s, t_k + s, sizeof(DTYPE) * npts);
    }
    free(pos_order);

    // 5. Build the two children
    const int se[4] = {s, s + n_left - 1, s + n_left, e};
    for (int i = 0; i < 2; i++)
    {
        const int s_i = se[2 * i], e_i = se[2 * i + 1];
        #pragma omp task firstprivate(i, s_i, e_i) if(n_thread > 1 && e_i - s_i + 1 >= BALL_TASK_NPTS)
        node->children[i] = H2P_ball_recursive(
            tree_type, level + 1, s_i, e_i, pt_dim, xpt_dim, n_point, max_leaf_size, max_leaf_points, 
            coord, coord_idx, coord_tmp, idx_tmp, label, n_thread
        );
    }
    #pragma omp taskwait
    node->n_child = 2;
    for (int i = 0; i < 2; i++)
    {
        H2P_tree_node_p child_i = (H2P_tree_node_p) node->children[i];
        node->n_node += child_i->n_node;
        node->height  = MAX(node->height, child_i->height + 1);
    }
    return node;
}

// Hierarchical partitioning of all points with the PCA, APD or 2-means tree (binary tree). 
// The points are reordered in place in h2pack->coord and h2pack->coord_idx. coord_tmp (size 
// xpt_dim * n_point) and idx_tmp (size n_point) are work arrays.
static H2P_tree_node_p H2P_ball_partition_points(
    H2Pack_p h2pack, const int n_point, const DTYPE max_leaf_size, const int max_leaf_points, 
    DTYPE *coord_tmp, int *idx_tmp, H2P_partition_vars_p part_vars
)
{
    const int pt_dim  = h2pack->pt_dim;
    const int xpt_dim = h2pack->xpt_dim;
    int *label = (int *) malloc(sizeof(int) * n_point);
    ASSERT_PRINTF(label != NULL, "Failed to allocate a label array of size %d for the PCA / APD / 2-means tree\n", n_point);
    int n_thread = h2pack->n_thread;
    if (n_thread < 1 || omp_in_parallel()) n_thread = 1;
    H2P_tree_node_p root = NULL;
    if (n_thread > 1)
    {
        #pragma omp parallel num_threads(n_thread)
        #pragma omp single
        root = H2P_ball_recursive(
            h2pack->tree_type, 0, 0, n_point - 1, pt_dim, xpt_dim, n_point, max_leaf_size, max_leaf_points, 
            h2pack->coord, h2pack->coord_idx, coord_tmp, idx_tmp, label, n_thread
        );
    } else {
        root = H2P_ball_recursive(
            h2pack->tree_type, 0, 0, n_point - 1, pt_dim, xpt_dim, n_point, max_leaf_size, max_leaf_points, 
            h2pack->coord, h2pack->coord_idx, coord_tmp, idx_tmp, label, 1
        );
    }
    free(label);
    H2P_tree_set_po_idx(root, part_vars);
    return root;
}

// PCA / APD / 2-means trees: centroid and radius of the points of each node
static void H2P_ball_calc_node_balls(H2Pack_p h2pack)
{
    const int pt_dim  = h2pack->pt_dim;
    const int n_node  = h2pack->n_node;
    const int n_point = h2pack->n_point;
    const DTYPE *coord = h2pack->coord;
    h2pack->node_center = (DTYPE *) malloc(sizeof(DTYPE) * n_node * pt_dim);
    h2pack->node_radius = (DTYPE *) malloc(sizeof(DTYPE) * n_node);
    ASSERT_PRINTF(
        h2pack->node_center != NULL && h2pack->node_radius != NULL,
        "Failed to allocate node centers and radii for %d nodes\n", n_node
    );
    #pragma omp parallel for schedule(dynamic) num_threads(h2pack->n_thread)
    for (int node = 0; node < n_node; node++)
    {
        const int s = h2pack->pt_cluster[2 * node], e = h2pack->pt_cluster[2 * node + 1];
        DTYPE *c = h2pack->node_center + node * pt_dim;
        for (int k = 0; k < pt_dim; k++)
        {
            DTYPE sum_k = 0.0;
            for (int i = s; i <= e; i++) sum_k += coord[k * n_point + i];
            c[k] = sum_k / (DTYPE) (e - s + 1);
        }
        DTYPE r2_max = 0.0;
        for (int i = s; i <= e; i++) r2_max = MAX(r2_max, H2P_ball_dist2(coord, n_point, pt_dim, i, c));
        h2pack->node_radius[node] = DSQRT(r2_max);
    }
}

// ==========================================================================================
// Admissibilité par voisins (phase 3, 28/11/2026), arbres pca / apd / 2means seulement.
// Inspirée d'ASKIT / GOFMM (ce n'est pas une réimplémentation) :
//   H2P_ADM_KNN=k (défaut 0 = désactivé) : graphe exact des k plus proches voisins (force brute) ;
//   H2P_ADM_KNN_THR=p (pourcent, défaut 30) : la paire (n0, n1) est PROCHE si plus de p % des points de
//   n0 ont un de leurs k voisins dans n1, ou l'inverse ; sinon elle est admissible. Le test géométrique
//   par boules n'est alors plus utilisé.
// ==========================================================================================
static int  h2p_knn_k   = 0;
static int  h2p_knn_thr = 30;
static int *h2p_knn_nb  = NULL;     // n_point x k, indices dans l'ordre permuté des points

// Graphe des k plus proches voisins (hors le point lui-même), coord : xpt_dim x n_point (colonnes = points)
static void H2P_knn_graph(const DTYPE *coord, const int n_point, const int pt_dim, const int k, int *nb, const int n_thread)
{
    #pragma omp parallel num_threads(n_thread)
    {
        DTYPE *bd = (DTYPE *) malloc(sizeof(DTYPE) * (k + 1));
        int   *bi = (int *)   malloc(sizeof(int)   * (k + 1));
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n_point; i++)
        {
            int cnt = 0;
            for (int j = 0; j < n_point; j++)
            {
                if (j == i) continue;
                DTYPE d2 = 0.0;
                for (int t = 0; t < pt_dim; t++) { DTYPE v = coord[t * n_point + i] - coord[t * n_point + j]; d2 += v * v; }
                if (cnt == k && d2 >= bd[k - 1]) continue;
                int p = (cnt < k) ? cnt++ : k - 1;           // insertion dans la liste triée des k meilleurs
                while (p > 0 && bd[p - 1] > d2) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
                bd[p] = d2; bi[p] = j;
            }
            for (int t = 0; t < k; t++) nb[(size_t) i * k + t] = (t < cnt) ? bi[t] : i;
        }
        free(bd); free(bi);
    }
}

// Fraction des points de [s0, e0] ayant au moins un voisin dans [s1, e1]
static DTYPE H2P_knn_frac(const int s0, const int e0, const int s1, const int e1)
{
    int hit = 0;
    for (int i = s0; i <= e0; i++)
    {
        const int *nb = h2p_knn_nb + (size_t) i * h2p_knn_k;
        for (int t = 0; t < h2p_knn_k; t++)
            if (nb[t] >= s1 && nb[t] <= e1) { hit++; break; }
    }
    return (DTYPE) hit / (DTYPE) (e0 - s0 + 1);
}

// Is the pair of nodes (n0, n1) admissible?
//   box tree           : original H2Pack criterion on the node boxes, coefficient alpha
//   PCA / APD / 2-means tree : |c_n0 - c_n1| >= h2pack->adm_alpha * (r_n0 + r_n1)
//   PCA / APD / 2-means tree + H2P_ADM_KNN : test par voisins (voir ci-dessus)
static int H2P_check_node_admissible(H2Pack_p h2pack, const int n0, const int n1, const DTYPE alpha)
{
    const int pt_dim = h2pack->pt_dim;
    if (!H2P_TREE_IS_BALL(h2pack->tree_type))
    {
        const DTYPE *enbox = h2pack->enbox;
        return H2P_check_box_admissible(enbox + n0 * pt_dim * 2, enbox + n1 * pt_dim * 2, pt_dim, alpha);
    }
    if (h2p_knn_nb != NULL)
    {
        const int *pc = h2pack->pt_cluster;
        DTYPE thr = (DTYPE) h2p_knn_thr / 100.0;
        if (H2P_knn_frac(pc[2 * n0], pc[2 * n0 + 1], pc[2 * n1], pc[2 * n1 + 1]) > thr) return 0;
        if (H2P_knn_frac(pc[2 * n1], pc[2 * n1 + 1], pc[2 * n0], pc[2 * n0 + 1]) > thr) return 0;
        return 1;
    }
    const DTYPE *c0 = h2pack->node_center + n0 * pt_dim;
    const DTYPE *c1 = h2pack->node_center + n1 * pt_dim;
    DTYPE d2 = 0.0;
    for (int k = 0; k < pt_dim; k++)
    {
        DTYPE t = c0[k] - c1[k];
        d2 += t * t;
    }
    const DTYPE rsum = h2pack->node_radius[n0] + h2pack->node_radius[n1];
    return (DSQRT(d2) >= h2pack->adm_alpha * rsum);
}

// Convert a linked list H2 tree to arrays
// Input parameter:
//   node   : Current node of linked list H2 tree
// Output parameter:
//   h2pack : H2Pack structure with H2 tree partitioning in arrays
void H2P_tree_to_array(H2P_tree_node_p node, H2Pack_p h2pack)
{
    int pt_dim    = h2pack->pt_dim;
    int pt_dim2   = pt_dim * 2;
    int max_child = h2pack->max_child;
    int node_idx  = node->po_idx;
    int n_child   = node->n_child;
    int level     = node->level;
    int height    = node->height;
    
    // 1. Recursively convert sub-trees to arrays
    for (int i = 0; i < node->n_child; i++)
    {
        H2P_tree_node_p child_i = (H2P_tree_node_p) node->children[i];
        H2P_tree_to_array(child_i, h2pack);
    }
    
    // 2. Copy information of current node to arrays
    int *node_children = h2pack->children + node_idx * max_child;
    for (int i = 0; i < n_child; i++)
    {
        H2P_tree_node_p child_i = (H2P_tree_node_p) node->children[i];
        int child_idx = child_i->po_idx;
        node_children[i] = child_idx;
        h2pack->parent[child_idx] = node_idx;
    }
    for (int i = n_child; i < max_child; i++) node_children[i] = -1;
    h2pack->pt_cluster[node_idx * 2 + 0] = node->pt_cluster[0];
    h2pack->pt_cluster[node_idx * 2 + 1] = node->pt_cluster[1];
    memcpy(h2pack->enbox + node_idx * pt_dim2, node->enbox, sizeof(DTYPE) * pt_dim2);
    h2pack->node_level[node_idx]  = level;
    h2pack->node_height[node_idx] = height;
    h2pack->n_child[node_idx] = node->n_child;
    int level_idx  = level  * h2pack->n_leaf_node + h2pack->level_n_node[level];
    int height_idx = height * h2pack->n_leaf_node + h2pack->height_n_node[height];
    h2pack->level_nodes[level_idx]   = node_idx;
    h2pack->height_nodes[height_idx] = node_idx;
    h2pack->level_n_node[level]++;
    h2pack->height_n_node[height]++;
}

// Calculate reduced (in)admissible pairs of a H2 tree
// Input parameters:
//   h2pack    : H2Pack structure with H2 tree partitioning in arrays
//   alpha     : Admissible pair coefficient
//   n0, n1    : Node pair
//   part_vars : Structure for storing working variables and arrays in point partitioning
// Output parameter:
//   h2pack : H2Pack structure reduced (in)admissible pairs
void H2P_calc_reduced_adm_pairs(H2Pack_p h2pack, const DTYPE alpha, const int n0, const int n1, H2P_partition_vars_p part_vars)
{
    int   max_child     = h2pack->max_child;
    int   min_adm_level = h2pack->min_adm_level;
    int   *children     = h2pack->children;
    int   *n_child      = h2pack->n_child;
    int   *node_level   = h2pack->node_level;
    
    if (n0 == n1)
    {
        // Self box interaction
        
        // 1. Leaf node, nothing to do
        int n_child_n0 = n_child[n0];
        if (n_child_n0 == 0) return;
        
        // 2. Non-leaf node, check each children node
        int *child_node = children + n0 * max_child;
        // (1) Children node self box interaction
        for (int i = 0; i < n_child_n0; i++)
        {
            int child_idx = child_node[i];
            H2P_calc_reduced_adm_pairs(h2pack, alpha, child_idx, child_idx, part_vars);
        }
        // (2) Interaction between different children nodes
        for (int i = 0; i < n_child_n0; i++)
        {
            int child_idx_i = child_node[i];
            for (int j = i + 1; j < n_child_n0; j++)
            {
                int child_idx_j = child_node[j];
                H2P_calc_reduced_adm_pairs(h2pack, alpha, child_idx_i, child_idx_j, part_vars);
            }
        }
    } else {
        // Interaction between two different nodes
        int n_child_n0 = n_child[n0];
        int n_child_n1 = n_child[n1];
        int level_n0   = node_level[n0];
        int level_n1   = node_level[n1];
        
        // 1. Admissible pair and the level of both node is larger than 
        //    the minimum level of reduced admissible box pair 
        if (H2P_check_node_admissible(h2pack, n0, n1, alpha) &&
            (level_n0 >= min_adm_level) && (level_n1 >= min_adm_level))
        {
            H2P_int_vec_push_back(part_vars->r_adm_pairs, n0);
            H2P_int_vec_push_back(part_vars->r_adm_pairs, n1);
            // min_adm_level: every node of level >= min_adm_level gets a basis. Box tree: original 
            // rule (deeper level of the pair). PCA / APD / 2-means trees: shallower level of the pair, 
            // both nodes of an admissible pair need a basis (their levels can differ a lot).
            int lvl_n01 = H2P_TREE_IS_BALL(h2pack->tree_type) ? MIN(level_n0, level_n1) : MAX(level_n0, level_n1);
            part_vars->min_adm_level = MIN(part_vars->min_adm_level, lvl_n01);
            return;
        }
        
        // 2. Two inadmissible leaf node
        if ((n_child_n0 == 0) && (n_child_n1 == 0))
        {
            H2P_int_vec_push_back(part_vars->r_inadm_pairs, n0);
            H2P_int_vec_push_back(part_vars->r_inadm_pairs, n1);
            return;
        }
        
        // 3. n0 is leaf node, n1 is non-leaf node: check n0 with n1's children
        if ((n_child_n0 == 0) && (n_child_n1 > 0))
        {
            int *child_n1 = children + n1 * max_child;
            for (int j = 0; j < n_child_n1; j++)
            {
                int n1_child_j = child_n1[j];
                H2P_calc_reduced_adm_pairs(h2pack, alpha, n0, n1_child_j, part_vars);
            }
            return;
        }
        
        // 4. n0 is non-leaf node, n1 is leaf node: check n1 with n0's children
        if ((n_child_n0 > 0) && (n_child_n1 == 0))
        {
            int *child_n0 = children + n0 * max_child;
            for (int i = 0; i < n_child_n0; i++)
            {
                int n0_child_i = child_n0[i];
                H2P_calc_reduced_adm_pairs(h2pack, alpha, n0_child_i, n1, part_vars);
            }
            return;
        }
        
        // 5. Neither n0 nor n1 is leaf node, check their children
        if ((n_child_n0 > 0) && (n_child_n1 > 0))
        {
            int *child_n0 = children + n0 * max_child;
            int *child_n1 = children + n1 * max_child;
            for (int i = 0; i < n_child_n0; i++)
            {
                int n0_child_i = child_n0[i];
                for (int j = 0; j < n_child_n1; j++)
                {
                    int n1_child_j = child_n1[j];
                    H2P_calc_reduced_adm_pairs(h2pack, alpha, n0_child_i, n1_child_j, part_vars);
                }
            }
        }
    }  // End of "if (n0 == n1)"
}

// Calculate the inadmissible node list for each node, required by HSS construction
// Input parameter:
//   h2pack : H2Pack structure with H2 tree partitioning in arrays
// Output parameter:
//   h2pack : H2Pack structure with calculated node inadmissible lists
void H2P_calc_node_inadm_lists(H2Pack_p h2pack)
{
    int   pt_dim        = h2pack->pt_dim;
    int   max_neighbor  = h2pack->max_neighbor;
    int   n_node        = h2pack->n_node;
    int   max_level     = h2pack->max_level;
    int   min_adm_level = h2pack->HSS_min_adm_level;
    int   n_leaf_node   = h2pack->n_leaf_node;
    int   *leaf_nodes   = h2pack->height_nodes;
    int   *node_level   = h2pack->node_level;
    int   *level_n_node = h2pack->level_n_node;
    int   *level_nodes  = h2pack->level_nodes;
    DTYPE *enbox        = h2pack->enbox;

    H2P_int_vec_p target_list;
    H2P_int_vec_init(&target_list, 2 * n_leaf_node);
    int *node_inadm_lists = (int*) malloc(sizeof(int) * n_node * max_neighbor);
    int *node_n_r_inadm   = (int*) malloc(sizeof(int) * n_node);
    ASSERT_PRINTF(
        node_inadm_lists != NULL && node_n_r_inadm != NULL,
        "Failed to allocate node inadmissible list array of size %d", n_node * max_neighbor
    );
    memset(node_n_r_inadm, 0, sizeof(int) * n_node);

    for (int i = max_level; i >= min_adm_level; i--)
    {
        // 1. Prepare target node list of this level
        target_list->length = 0;
        int *level_i_nodes = level_nodes + i * n_leaf_node;
        // (1) All nodes on this level
        for (int j = 0; j < level_n_node[i]; j++)
            H2P_int_vec_push_back(target_list, level_i_nodes[j]);
        // (2) All leaf nodes higher than this level
        for (int j = 0; j < n_leaf_node; j++)
        {
            int leaf_j = leaf_nodes[j];
            if (node_level[leaf_j] < i) 
                H2P_int_vec_push_back(target_list, leaf_j);
        }

        // 2. Find H2 inadmissible nodes in the target node list
        for (int j = 0; j < level_n_node[i]; j++)
        {
            int node = level_i_nodes[j];
            DTYPE *node_enbox = enbox + node * 2 * pt_dim;
            int *node_inadm_list = node_inadm_lists + node * max_neighbor;
            int n_r_inadm = 0;
            for (int k = 0; k < target_list->length; k++)
            {
                int target_k = target_list->data[k];
                DTYPE *target_enbox = enbox + target_k * 2 * pt_dim;
                int is_H2_adm  = H2P_check_box_admissible(node_enbox, target_enbox, pt_dim, ALPHA_H2);
                int is_HSS_adm = H2P_check_box_admissible(node_enbox, target_enbox, pt_dim, ALPHA_HSS);
                if (is_H2_adm == 0 && is_HSS_adm == 1 && target_k != node)
                {
                    node_inadm_list[n_r_inadm] = target_k;
                    n_r_inadm++;
                }
                node_n_r_inadm[node] = n_r_inadm;
            }
        }  // End of j loop
    }  // End of i loop

    h2pack->node_inadm_lists = node_inadm_lists;
    h2pack->node_n_r_inadm   = node_n_r_inadm;
    H2P_int_vec_destroy(&target_list);
}

// Calculate reduced (in)admissible pairs for HSS
void H2P_HSS_calc_adm_inadm_pairs(H2Pack_p h2pack)
{
    H2P_partition_vars_p part_vars;
    H2P_partition_vars_init(&part_vars);

    // Calculate reduced HSS (in)admissible pairs
    int H2_min_adm_level = h2pack->min_adm_level;
    h2pack->min_adm_level = 0;
    part_vars->min_adm_level = h2pack->max_level;
    H2P_calc_reduced_adm_pairs(h2pack, ALPHA_HSS, h2pack->root_idx, h2pack->root_idx, part_vars);
    h2pack->min_adm_level     = H2_min_adm_level;
    h2pack->HSS_min_adm_level = part_vars->min_adm_level;
    ASSERT_PRINTF(h2pack->HSS_min_adm_level == 1, "HSS matrix minimal admissible level should be 1!\n");

    // Copy reduced HSS (in)admissible pairs from H2P_int_vec to h2pack arrays
    h2pack->HSS_n_r_inadm_pair = part_vars->r_inadm_pairs->length / 2;
    h2pack->HSS_n_r_adm_pair   = part_vars->r_adm_pairs->length   / 2;
    size_t HSS_r_inadm_pairs_msize = sizeof(int) * h2pack->HSS_n_r_inadm_pair * 2;
    size_t HSS_r_adm_pairs_msize   = sizeof(int) * h2pack->HSS_n_r_adm_pair   * 2;
    h2pack->HSS_r_inadm_pairs = (int*) malloc(HSS_r_inadm_pairs_msize);
    h2pack->HSS_r_adm_pairs   = (int*) malloc(HSS_r_adm_pairs_msize);
    ASSERT_PRINTF(
        h2pack->HSS_r_inadm_pairs != NULL && h2pack->HSS_r_adm_pairs != NULL,
        "Failed to allocate arrays of size %d and %d for HSS (in)admissible pairs\n",
        h2pack->HSS_n_r_inadm_pair * 2, h2pack->HSS_n_r_adm_pair   * 2
    );
    memcpy(h2pack->HSS_r_inadm_pairs, part_vars->r_inadm_pairs->data, HSS_r_inadm_pairs_msize);
    memcpy(h2pack->HSS_r_adm_pairs,   part_vars->r_adm_pairs->data,   HSS_r_adm_pairs_msize);

    // Calculate inadmissible node list for each node
    H2P_calc_node_inadm_lists(h2pack);

    H2P_partition_vars_destroy(&part_vars);
}

// Partition points for a H2 tree
void H2P_partition_points(
    H2Pack_p h2pack, const int n_point, const DTYPE *coord, 
    int max_leaf_points, DTYPE max_leaf_size
)
{
    const int pt_dim  = h2pack->pt_dim;
    const int xpt_dim = h2pack->xpt_dim;
    const int is_ball = H2P_TREE_IS_BALL(h2pack->tree_type);
    double st, et;
    
    st = get_wtime_sec();

    // 0. Check the tree type
    ASSERT_PRINTF(
        h2pack->tree_type == H2P_TREE_BOX || is_ball,
        "Unknown tree type %d (H2P_set_tree())\n", h2pack->tree_type
    );
    ASSERT_PRINTF(
        is_ball || pt_dim <= H2P_BOX_MAX_DIM,
        "The box tree is limited to point dimensions <= %d (2^pt_dim children per node), pt_dim = %d: "
        "use the PCA, APD or 2-means tree (H2P_set_tree())\n", H2P_BOX_MAX_DIM, pt_dim
    );
    ASSERT_PRINTF(
        !is_ball || h2pack->is_HSS == 0,
        "The HSS mode needs the box tree, the %s tree is not available in HSS mode\n", H2P_tree_type_name(h2pack->tree_type)
    );

    H2P_partition_vars_p part_vars;
    H2P_partition_vars_init(&part_vars);
    
    // 1. Copy input point coordinates
    h2pack->n_point = n_point;
    if (max_leaf_points <= 0)
    {
        if (pt_dim == 2) max_leaf_points = 200;
        else max_leaf_points = 400;
    }
    h2pack->max_leaf_points = max_leaf_points;
    h2pack->max_leaf_size   = max_leaf_size;
    h2pack->coord_idx       = (int*)   malloc(sizeof(int)   * n_point);
    h2pack->coord           = (DTYPE*) malloc(sizeof(DTYPE) * n_point * xpt_dim);
    h2pack->coord0          = (DTYPE*) malloc(sizeof(DTYPE) * n_point * xpt_dim);
    ASSERT_PRINTF(
        h2pack->coord != NULL && h2pack->coord0 != NULL && h2pack->coord_idx != NULL,
        "Failed to allocate matrix of size %d * %d for storing point coordinates\n", xpt_dim, n_point
    );
    memcpy(h2pack->coord,  coord, sizeof(DTYPE) * n_point * xpt_dim);
    memcpy(h2pack->coord0, coord, sizeof(DTYPE) * n_point * xpt_dim);
    for (int i = 0; i < n_point; i++) h2pack->coord_idx[i] = i;
    
    // 2. Partition points for H2 tree using linked list 
    int   *coord_idx_tmp = (int*)   malloc(sizeof(int)   * n_point);
    DTYPE *coord_tmp     = (DTYPE*) malloc(sizeof(DTYPE) * n_point * xpt_dim);
    ASSERT_PRINTF(
        coord_tmp != NULL && coord_idx_tmp != NULL,
        "Failed to allocate matrix of size %d * %d for temporarily storing point coordinates\n", 
        pt_dim, n_point
    );
    H2P_tree_node_p root = NULL;
    if (is_ball)
    {
        root = H2P_ball_partition_points(h2pack, n_point, max_leaf_size, max_leaf_points, coord_tmp, coord_idx_tmp, part_vars);
    } else {
        root = H2P_bisection_partition_points(
            0, 0, n_point-1, pt_dim, xpt_dim, n_point, 
            max_leaf_size, max_leaf_points, h2pack->root_enbox, 
            h2pack->coord, coord_tmp, h2pack->coord_idx, coord_idx_tmp, part_vars, h2pack->n_thread
        );
    }
    free(coord_tmp);
    free(coord_idx_tmp);
    
    // 3. Convert linked list H2 tree partition to arrays
    int n_node    = root->n_node;
    int max_child = h2pack->max_child;
    int max_level = part_vars->max_level;
    h2pack->n_node        = n_node;
    h2pack->root_idx      = n_node - 1;
    h2pack->n_leaf_node   = part_vars->n_leaf_node;
    h2pack->max_child     = max_child;
    h2pack->max_level     = max_level++;
    size_t int_n_node_msize    = sizeof(int)   * n_node;
    size_t int_max_level_msize = sizeof(int)   * max_level;
    size_t enbox_msize         = sizeof(DTYPE) * n_node * 2 * pt_dim;
    h2pack->parent        = malloc(int_n_node_msize);
    h2pack->children      = malloc(int_n_node_msize * max_child);
    h2pack->pt_cluster    = malloc(int_n_node_msize * 2);
    h2pack->mat_cluster   = malloc(int_n_node_msize * 2);
    h2pack->n_child       = malloc(int_n_node_msize);
    h2pack->node_level    = malloc(int_n_node_msize);
    h2pack->node_height   = malloc(int_n_node_msize);
    h2pack->level_n_node  = malloc(int_max_level_msize);
    h2pack->level_nodes   = malloc(int_max_level_msize * h2pack->n_leaf_node);
    h2pack->height_n_node = malloc(int_max_level_msize);
    h2pack->height_nodes  = malloc(int_max_level_msize * h2pack->n_leaf_node);
    h2pack->enbox         = malloc(enbox_msize);
    ASSERT_PRINTF(h2pack->parent        != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->children      != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->pt_cluster    != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->mat_cluster   != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->n_child       != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->node_level    != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->node_height   != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->level_n_node  != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->level_nodes   != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->height_n_node != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->height_nodes  != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    ASSERT_PRINTF(h2pack->enbox         != NULL, "Failed to allocate hierarchical partitioning tree arrays\n");
    memset(h2pack->level_n_node,  0, int_max_level_msize);
    memset(h2pack->height_n_node, 0, int_max_level_msize);
    H2P_tree_to_array(root, h2pack);
    h2pack->parent[h2pack->root_idx] = -1;  // Root node doesn't have parent
    H2P_tree_node_destroy(&root);  // We don't need the linked list H2 tree anymore
    if (is_ball) H2P_ball_calc_node_balls(h2pack);
    
    // In H2ERI, mat_cluster and krnl_mat_size will be set outside and we don't need xT, yT
    if (h2pack->is_H2ERI == 0)
    {
        for (int i = 0; i < n_node; i++)
        {
            int i20 = i * 2;
            int i21 = i * 2 + 1;
            h2pack->mat_cluster[i20] = h2pack->krnl_dim * h2pack->pt_cluster[i20];
            h2pack->mat_cluster[i21] = h2pack->krnl_dim * (h2pack->pt_cluster[i21] + 1) - 1;
        }
        h2pack->krnl_mat_size = h2pack->krnl_dim * h2pack->n_point;
        h2pack->xT    = (DTYPE*) malloc(sizeof(DTYPE) * h2pack->krnl_mat_size);
        h2pack->yT    = (DTYPE*) malloc(sizeof(DTYPE) * h2pack->krnl_mat_size);
        h2pack->pmt_x = (DTYPE*) malloc(sizeof(DTYPE) * h2pack->krnl_mat_size);
        h2pack->pmt_y = (DTYPE*) malloc(sizeof(DTYPE) * h2pack->krnl_mat_size);
        ASSERT_PRINTF(
            h2pack->xT != NULL && h2pack->yT != NULL && h2pack->pmt_x != NULL && h2pack->pmt_y != NULL,
            "Failed to allocate working arrays of size %d for matvec\n", 4 * h2pack->krnl_mat_size
        );
    }
    
    // 4. Calculate reduced (in)admissible pairs
    // h2pack->min_adm_level can be set manually to restrict the minimal admissible level
    // If h2pack->min_adm_level != 0, part_vars->min_adm_level is useless
    h2pack->min_adm_level = 0;
    part_vars->min_adm_level = h2pack->max_level;
    GET_ENV_INT_VAR(h2p_knn_k,   "H2P_ADM_KNN",     "adm_knn_k",   0, 0, 1024);
    GET_ENV_INT_VAR(h2p_knn_thr, "H2P_ADM_KNN_THR", "adm_knn_thr", 30, 0, 100);
    if (is_ball && h2p_knn_k > 0)
    {
        h2p_knn_nb = (int *) malloc(sizeof(int) * (size_t) n_point * h2p_knn_k);
        ASSERT_PRINTF(h2p_knn_nb != NULL, "Failed to allocate the %d-NN graph of %d points\n", h2p_knn_k, n_point);
        double kt = get_wtime_sec();
        H2P_knn_graph(h2pack->coord, n_point, pt_dim, h2p_knn_k, h2p_knn_nb, h2pack->n_thread);
        if (getenv("H2P_SAMPLE_VERBOSE") != NULL)
            INFO_PRINTF("kNN admissibility: k = %d, threshold = %d %%, graph built in %.2f s\n",
                        h2p_knn_k, h2p_knn_thr, get_wtime_sec() - kt);
    }
    H2P_calc_reduced_adm_pairs(h2pack, ALPHA_H2, h2pack->root_idx, h2pack->root_idx, part_vars);
    h2pack->min_adm_level = part_vars->min_adm_level;
    if (h2p_knn_nb != NULL) { free(h2p_knn_nb); h2p_knn_nb = NULL; }
    
    // 5. Copy reduced (in)admissible pairs from H2P_int_vec to h2pack arrays
    h2pack->n_r_inadm_pair = part_vars->r_inadm_pairs->length / 2;
    h2pack->n_r_adm_pair   = part_vars->r_adm_pairs->length   / 2;
    size_t r_inadm_pairs_msize = sizeof(int) * h2pack->n_r_inadm_pair * 2;
    size_t r_adm_pairs_msize   = sizeof(int) * h2pack->n_r_adm_pair   * 2;
    h2pack->r_inadm_pairs = (int*) malloc(r_inadm_pairs_msize);
    h2pack->r_adm_pairs   = (int*) malloc(r_adm_pairs_msize);
    ASSERT_PRINTF(
        h2pack->r_inadm_pairs != NULL && h2pack->r_adm_pairs != NULL,
        "Failed to allocate arrays of sizes %d and %d for storing (in)admissible pairs\n",
        h2pack->n_r_inadm_pair * 2, h2pack->n_r_adm_pair   * 2
    );
    memcpy(h2pack->r_inadm_pairs, part_vars->r_inadm_pairs->data, r_inadm_pairs_msize);
    memcpy(h2pack->r_adm_pairs,   part_vars->r_adm_pairs->data,   r_adm_pairs_msize);

    // 6. Initialize thread-local buffer
    h2pack->tb = (H2P_thread_buf_p*) malloc(sizeof(H2P_thread_buf_p) * h2pack->n_thread);
    ASSERT_PRINTF(h2pack->tb != NULL, "Failed to allocate %d thread buffers\n", h2pack->n_thread);
    for (int i = 0; i < h2pack->n_thread; i++)
        H2P_thread_buf_init(&h2pack->tb[i], h2pack->krnl_mat_size);
    
    // 7. Construct a DAG_task_queue for H2P_build_H2_UJ_proxy 
    int min_adm_level  = h2pack->min_adm_level;
    int *node_level    = h2pack->node_level;
    int *parent        = h2pack->parent;
    int *DAG_src_ptr   = (int*) malloc(sizeof(int) * (n_node + 1));
    int *DAG_dst_idx   = (int*) malloc(sizeof(int) * n_node);
    ASSERT_PRINTF(
        DAG_src_ptr != NULL && DAG_dst_idx != NULL, 
        "Failed to allocate working buffer for DAG task queue construction\n"
    );
    for (int node = 0; node < n_node; node++)
    {
        DAG_src_ptr[node] = node;
        if (node_level[node] < min_adm_level) DAG_dst_idx[node] = node;
        else DAG_dst_idx[node] = parent[node];
    }
    DAG_src_ptr[n_node] = n_node;
    DAG_task_queue_init(n_node, n_node, DAG_src_ptr, DAG_dst_idx, &h2pack->upward_tq);
    free(DAG_src_ptr);
    free(DAG_dst_idx);

    // 8: Optional: calculate reduced (in)admissible pairs for HSS
    if (h2pack->is_HSS == 1) H2P_HSS_calc_adm_inadm_pairs(h2pack);

    H2P_partition_vars_destroy(&part_vars);

    et = get_wtime_sec();
    h2pack->timers[PT_TIMER_IDX] = et - st;
}
