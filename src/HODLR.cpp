#include "HODLR.hpp"
#include <chrono>
#include <stdexcept>
#ifdef _OPENMP
    #include <omp.h>
#endif

// [HODLR_enhanced] number of levels without floating-point rounding (see HODLR.hpp)
int HODLR::numberOfLevels(int N, int M)
{
    if(M < 1)
        throw std::invalid_argument("HODLR: leaf size M must be >= 1");
    int L = 0;
    while((N >> (L + 1)) >= M)
        ++L;
    return L;
}

// Contructor for the HODLR class:
HODLR::HODLR(int N, int M, double tolerance) 
{
    this->N         = N;
    this->n_levels  = numberOfLevels(N, M);
    this->tolerance = tolerance;
    nodes_in_level.push_back(1);
    for (int j = 1; j <= n_levels; j++) 
    {
        nodes_in_level.push_back(2 * nodes_in_level.back());
    }
    
    this->createTree();
}

// Destructor:
HODLR::~HODLR() 
{
    for(int j = 0; j <= n_levels; j++) 
    {
        #pragma omp parallel for
        for(int k = 0; k < nodes_in_level[j]; k++) 
        {
            delete tree[j][k];
        }
    }

    delete F;
}

// Creates the node at the root level:
void HODLR::createRoot() 
{
    HODLR_Node* root = new HODLR_Node(0, 0, 0, 0, N, tolerance);
    std::vector<HODLR_Node*> level;
    level.push_back(root);
    tree.push_back(level);
}

// Function that adds on children for the given level and node number:
void HODLR::createChildren(int level_number, int node_number) 
{
    //  Adding left child:
    HODLR_Node* left = new HODLR_Node(level_number + 1, 2 * node_number, 0, 
                                      tree[level_number][node_number]->c_start[0], 
                                      tree[level_number][node_number]->c_size[0], 
                                      tolerance
                                     );
    tree[level_number + 1].push_back(left);

    //  Adding right child
    HODLR_Node* right = new HODLR_Node(level_number + 1, 2 * node_number + 1, 1, 
                                       tree[level_number][node_number]->c_start[1], 
                                       tree[level_number][node_number]->c_size[1], 
                                       tolerance
                                      );
    tree[level_number + 1].push_back(right);
}

// Creates the tree structure:
// Depending upon the parameters set by the user, this function
// creates a tree having required number of nodes in the tree
void HODLR::createTree() 
{
    this->createRoot();
    
    for(int j = 0; j < n_levels; j++) 
    {
        std::vector<HODLR_Node*> level;
        tree.push_back(level);
        
        for(int k = 0; k < nodes_in_level[j]; k++) 
        {
            this->createChildren(j, k);
        }
    }
}

// This function assembles the elements of the tree:
// That is:
// For leaf nodes, it directly evaluates the matrix entries:
// For nonleaf nodes, it gets the low rank representation of the underlying matrix:
void HODLR::assemble(HODLR_Matrix* A, std::string lowrank_type, bool is_sym, bool is_pd) 
{
    auto t0 = std::chrono::steady_clock::now();
    long long evals0 = A->n_evals;
    delete this->F;
    this->F      = new LowRank(A, lowrank_type);
    this->F->seed = this->seed;
    this->is_sym = is_sym;
    this->is_pd  = is_pd;
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    // Assembly of nonleaf nodes:
    for(int j = 0; j < n_levels; j++) 
    {
        // [HODLR_enhanced] on the first levels there are fewer nodes than threads: the nodes are then
        // assembled one after the other so that the loops inside each block use all the threads
        // (in the original code the top-level block, the largest one, ran on a single thread).
        if(nodes_in_level[j] >= n_threads)
        {
            #pragma omp parallel for schedule(dynamic)
            for(int k = 0; k < nodes_in_level[j]; k++) 
            {
                tree[j][k]->assembleNonLeafNode(this->F, is_sym);
            }
        }
        else
        {
            for(int k = 0; k < nodes_in_level[j]; k++) 
            {
                tree[j][k]->assembleNonLeafNode(this->F, is_sym);
            }
        }
        int max_rank = 0;
        for(int k = 0; k < nodes_in_level[j]; k++)
            max_rank = std::max(max_rank, std::max(tree[j][k]->rank[0], tree[j][k]->rank[1]));
        this->F->rank_hint = max_rank;
    }

    // Assembly of leaf nodes:
    #pragma omp parallel for
    for (int k = 0; k < nodes_in_level[n_levels]; k++) 
    {
        tree[n_levels][k]->assembleLeafNode(A);
    }
    last_assemble_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    last_assemble_evals   = A->n_evals - evals0;
}

// [HODLR_enhanced] statistics of the assembled matrix
HODLR::Stats HODLR::getStats() const
{
    Stats st;
    st.n_levels = n_levels;
    st.n_stored = 0;
    for(int j = 0; j < n_levels; j++)
    {
        int mx = 0, sm = 0;
        double me = -1;
        for(int k = 0; k < nodes_in_level[j]; k++)
        {
            HODLR_Node* nd = tree[j][k];
            for(int c = 0; c < 2; c++)
            {
                mx = std::max(mx, nd->rank[c]);
                sm += nd->rank[c];
                me = std::max(me, nd->err_est[c]);
            }
            // U[0], V[1] (and U[1], V[0] in the non-symmetric case) are stored:
            st.n_stored += (long long)(nd->U[0].size() + nd->V[1].size());
            if(!is_sym)
                st.n_stored += (long long)(nd->U[1].size() + nd->V[0].size());
        }
        st.max_rank.push_back(mx);
        st.sum_rank.push_back(sm);
        st.n_blocks.push_back(2 * nodes_in_level[j]);
        st.max_err_est.push_back(me);
    }
    for(int k = 0; k < nodes_in_level[n_levels]; k++)
        st.n_stored += (long long)tree[n_levels][k]->n_size * tree[n_levels][k]->n_size;
    st.n_evals          = last_assemble_evals;
    st.assemble_seconds = last_assemble_seconds;
    st.rrqr_resamples    = F ? (long long)F->rrqr_resamples : 0;
    st.rrqr_verify_fails = F ? (long long)F->rrqr_verify_fails : 0;
    return st;
}

// Used mainly to debug:
// Prints the details of the considered nodes:
void HODLR::printNodeDetails(int level_number, int node_number)
{
    tree[level_number][node_number]->printNodeDetails();
}

// Used mainly to debug:
// Prints details of all the nodes in the tree:
void HODLR::printTreeDetails()
{
    for(int j = 0; j <= n_levels; j++)
    {
        for(int k = 0; k < nodes_in_level[j]; k++)
        {
            this->printNodeDetails(j, k);
            std::cout << "=======================================================================================================================================" << std::endl;
        }
        std::cout << std::endl << std::endl;
    }
}

// Performs a MatMat product with the given matrix X.
Mat HODLR::matmatProduct(Mat x) 
{
    // Initializing matrix b:
    Mat b = Mat::Zero(N, x.cols());

    // At non-leaf levels:
    for (int j = 0; j < n_levels; j++) 
    {
        #pragma omp parallel for
        for (int k = 0; k < nodes_in_level[j]; k++) 
        {
            tree[j][k]->matmatProductNonLeaf(x, b);
        }
    }

    // At leaf level:
    #pragma omp parallel for
    for(int k = 0; k < nodes_in_level[n_levels]; k++) 
    {
        tree[n_levels][k]->matmatProductLeaf(x, b);
    }

    return b;
} 

// Factorizes the matrix to get LU for each block in case of the nonSPD
// and L for each block in case the matrix is SPD
void HODLR::factorize()
{
    if(is_sym == true && is_pd == true)
        this->factorizeSPD();
    else
        this->factorizeNonSPD();
}

// Returns x, by solving Ax = b, where A is the matrix represented by the HODLR structure
Mat HODLR::solve(Mat b)
{
    if(is_sym == true && is_pd == true)
        return this->solveSPD(b);
    else
        return this->solveNonSPD(b);
}

// Returns the log determinant of the matrix represented by the HODLR structure
dtype HODLR::logDeterminant()
{
    if(is_sym == true && is_pd == true)
        return this->logDeterminantSPD();
    else
        return this->logDeterminantNonSPD();
}

// Creates a plot of the HODLR matrix represented.
// Basically, this function shows the extent of "lowrankness" through
// different intensity of colors in the plots.
// Additionally, it also shows the ranks of the blocks. Again useful to debug:
void HODLR::plotTree(std::string image_name)
{
    std::string hodlr_path = std::getenv("HODLR_PATH");
    std::string file       = hodlr_path + "/src/plot_tree.py ";
    std::string command    = "python " + file + image_name;
    std::ofstream myfile;
    myfile.open ("rank.txt");
    // First entry is the number of levels:
    myfile << n_levels << std::endl;
    for(int j = 0; j < n_levels; j++)
    {
        for(int k = 0; k < nodes_in_level[j]; k++)
        {
            myfile << tree[j][k]->rank[0] << std::endl;
        }
    }
    // Closing the file:
    myfile.close();
    std::cout << "Plotting Tree..." << std::endl;
    system(command.c_str());
}
