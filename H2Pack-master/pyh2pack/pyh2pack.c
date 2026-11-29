#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <time.h>
#include <omp.h>
#include "H2Pack.h"
#include "pyh2pack.h"
#include "pyh2pack_kernel.h"
#include "structmember.h"


/*************************************
    MODULE CLASS:  H2Mat 
**************************************/

//  MODULE CLASS management methods
static void H2Mat_dealloc(H2Mat *self)
{   
    if (self->flag_setup)
        clean(self);
    Py_TYPE(self)->tp_free((PyObject *) self);
}

static int H2Mat_init(H2Mat *self, PyObject *args, PyObject *kwds)
{
    if (h2setup(self, args, kwds))
        return 0;
    else 
        return -1;
}

//  MODULE CLASS methods
static PyMethodDef H2Mat_methods[] = {
    {"setup", (PyCFunction) h2setup, METH_VARARGS|METH_KEYWORDS, description_h2setup},
    {"matvec", (PyCFunction) h2matvec, METH_VARARGS, description_h2matvec},
    {"matmul", (PyCFunction) h2matmul, METH_VARARGS, description_h2matmul},
    {"direct_matvec", (PyCFunction) direct_matvec, METH_VARARGS, description_directmatvec},
    {"print_statistic", (PyCFunction) print_statistic, METH_VARARGS, description_printstat},
    {"get_statistic", (PyCFunction) get_statistic, METH_VARARGS, description_getstat},
    {"print_setting", (PyCFunction) print_setting, METH_VARARGS, description_printset},
    {"clean", (PyCFunction) clean, METH_VARARGS, "Reset pyh2pack and free allocated memories."},
    {NULL, NULL, 0, NULL}
};


//  MODULE CLASS definition
static PyTypeObject H2PackType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pyh2pack.H2Mat",
    .tp_doc = "H2 matrix data structure in PyH2Pack",
    .tp_basicsize = sizeof(H2Mat),
    .tp_itemsize = 0,
    .tp_init = (initproc) H2Mat_init,
    .tp_dealloc = (destructor) H2Mat_dealloc,
    .tp_methods = H2Mat_methods,
    .tp_new = PyType_GenericNew
};


/*************************************
    MODULE CLASS:  HSSMat 
**************************************/

//  MODULE CLASS management methods
static void HSSMat_dealloc(H2Mat *self)
{   
    if (self->flag_setup)
        clean(self);
    Py_TYPE(self)->tp_free((PyObject *) self);
}

static int HSSMat_init(H2Mat *self, PyObject *args, PyObject *kwds)
{
    if (hss_setup(self, args, kwds))
        return 0;
    else 
        return -1;
}

//  MODULE CLASS methods
static PyMethodDef HSSMat_methods[] = {
    {"setup", (PyCFunction) hss_setup,  METH_VARARGS|METH_KEYWORDS, description_hsssetup},
    {"factorize", (PyCFunction) hss_ulv,  METH_VARARGS|METH_KEYWORDS, description_hssULV},
    {"solve", (PyCFunction) hss_solve,  METH_VARARGS|METH_KEYWORDS, description_hssSolve},
    {"logdet", (PyCFunction) hss_logdet, METH_VARARGS, description_hsslogdet},
    {"matvec", (PyCFunction) h2matvec, METH_VARARGS, description_h2matvec},
    {"matmul", (PyCFunction) h2matmul, METH_VARARGS, description_h2matmul},
    {"direct_matvec", (PyCFunction) direct_matvec, METH_VARARGS, description_directmatvec},
    {"print_statistic", (PyCFunction) print_statistic, METH_VARARGS, description_printstat},
    {"print_setting", (PyCFunction) print_setting, METH_VARARGS, description_printset},
    {"clean", (PyCFunction) clean, METH_VARARGS, "Reset pyh2pack and free allocated memories."},
    {NULL, NULL, 0, NULL}
};

//  MODULE CLASS definition
static PyTypeObject HSSPackType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pyh2pack.HSSMat",
    .tp_doc = "HSS matrix data structure in PyH2Pack",
    .tp_basicsize = sizeof(H2Mat),
    .tp_itemsize = 0,
    .tp_init = (initproc) HSSMat_init,
    .tp_dealloc = (destructor) HSSMat_dealloc,
    .tp_methods = HSSMat_methods,
    .tp_new = PyType_GenericNew
};



/****************************
 * MODULE INITIALIZATION
 ****************************/

//  MODULE methods 
static PyMethodDef PyH2Pack_methods[] = {
    {"print_kernels", (PyCFunction) print_kernels, METH_VARARGS,               description_printkernel},
    {"kernel_matvec", (PyCFunction) kernel_matvec, METH_VARARGS|METH_KEYWORDS, description_kernelmatvec},
    {"kernel_block",  (PyCFunction) kernel_block,  METH_VARARGS|METH_KEYWORDS, description_kernelblock},
    {NULL, NULL, 0, NULL}
};

//  MODULE definition
static PyModuleDef PyH2Pack_Module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "pyh2pack",
    .m_doc = "Python Interface for H2Pack: A fast summation method for kernel matrices.",
    .m_size = -1,
    .m_methods= PyH2Pack_methods
};


//  MODULE initialization
PyMODINIT_FUNC PyInit_pyh2pack(void) {
    PyObject *tmp;

    if (PyType_Ready(&H2PackType) < 0 || PyType_Ready(&HSSPackType) < 0)
        return NULL;

    import_array();
    tmp = PyModule_Create(&PyH2Pack_Module);
    if (tmp == NULL)
        return NULL;



    Py_INCREF(&H2PackType);
    if (PyModule_AddObject(tmp, "H2Mat", (PyObject *) &H2PackType) < 0) {
        Py_DECREF(&H2PackType);
        Py_DECREF(tmp);
        return NULL;
    }

    Py_INCREF(&HSSPackType);
    if (PyModule_AddObject(tmp, "HSSMat", (PyObject *) &HSSPackType) < 0) {
        Py_DECREF(&HSSPackType);
        Py_DECREF(tmp);
        return NULL;
    }

    return tmp;
}


/***********************************************
 *        Implementation of member functions      
 ***********************************************/

//  Parameter array passed to the C kernel: the user parameters (krnl_param, or the defaults of 
//  the kernel), preceded by the point dimension for the kernels of any dimension (any_dim == 1, 
//  see H2Pack_ND_kernels.h). Return 0, or -1 with a Python exception set.
static int build_krnl_param(
    const H2P_kernel *kinfo, const int pts_dim, PyArrayObject *kernel_param, 
    DTYPE **krnl_param_, int *krnl_param_len_
)
{
    const int n_user = kinfo->krnl_param_len;
    const int offset = kinfo->any_dim ? 1 : 0;
    if (kernel_param != NULL && (PyArray_NDIM(kernel_param) > 1 || PyArray_SIZE(kernel_param) != n_user))
    {
        PyErr_Format(PyExc_ValueError, "Wrong kernel parameters. Rule: %s\n", kinfo->param_descr);
        return -1;
    }
    DTYPE *krnl_param = (DTYPE*) malloc(sizeof(DTYPE) * (n_user + offset));
    if (offset) krnl_param[0] = (DTYPE) pts_dim;
    for (int i = 0; i < n_user; i++)
        krnl_param[offset + i] = (kernel_param == NULL) ? kinfo->krnl_param[i] : *((double*)PyArray_GETPTR1(kernel_param, i));
    *krnl_param_ = krnl_param;
    *krnl_param_len_ = n_user + offset;
    return 0;
}

static PyObject *h2setup(H2Mat *self, PyObject *args, PyObject *keywds) {
    PyArrayObject *coord = NULL, *kernel_param = NULL;
    char *krnl_name_in;                 //  kernel name
    char *pp_fname = NULL;
    double st, et;                      //  timing variable.
    int flag_proxysurface_in = -1;      //  flag for the use of proxy surface points
    int flag_samplept_in = -1;          //  flag for the use of sample points
    int max_leaf_points = 0;
    double max_leaf_size = 0.0;
    char *tree_in = "box";              //  partitioning tree: "box" (default, original H2Pack), "pca" or "2means"
    double adm_alpha = NAN;             //  pca / apd / 2means: admissibility coefficient, NAN = not given (default)
    
    //  Step 1: check whether h2mat has been setup before. 
    if (self->flag_setup)
    {
        free_aligned(self->params.pts_coord);
        free(self->params.krnl_param);
        H2P_destroy(&self->h2mat);
        self->flag_setup = 0;        
    }
    
    //  Step 2: parse input variables
    static char *keywdslist[] = {"kernel", "krnl_dim", "pt_coord", "pt_dim", 
                                "rel_tol", "JIT_mode", "krnl_param",  "proxy_surface", 
                                "sample_pt", "pp_filename", "max_leaf_pts", "max_leaf_size", "tree", "adm_alpha", NULL};
    self->params.BD_JIT = 1;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "siO!id|iO!iisidsd", keywdslist,
                                    &krnl_name_in, &(self->params.krnl_dim), &PyArray_Type, &coord, &(self->params.pts_dim), 
                                    &(self->params.rel_tol), &(self->params.BD_JIT), &PyArray_Type, &kernel_param, &flag_proxysurface_in, 
                                    &flag_samplept_in, &pp_fname, &max_leaf_points, &max_leaf_size, &tree_in, &adm_alpha))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input arguments for initializing an h2pack structure. Refer to help(pyh2pack.setup) for detailed description of the function inputs"
            );
        return NULL;
    }

    //  Step 2.0: partitioning tree. No fallback: an invalid choice is an error.
    const int tree_type = H2P_tree_type_from_name(tree_in);
    if (tree_type < 0)
    {
        PyErr_Format(PyExc_ValueError, "tree must be 'box', 'pca', 'apd' or '2means', got '%s'.\n", tree_in);
        return NULL;
    }
    const int is_ball = H2P_TREE_IS_BALL(tree_type);
    if (tree_type == H2P_TREE_BOX && !isnan(adm_alpha))
    {
        PyErr_SetString(PyExc_ValueError, "adm_alpha is only used by tree='pca', tree='apd' and tree='2means', the box tree uses the original admissibility.\n");
        return NULL;
    }
    if (is_ball && !isnan(adm_alpha) && !(adm_alpha > 0.0))
    {
        char msg[128];   //  PyErr_Format() has no %g
        snprintf(msg, sizeof(msg), "adm_alpha must be > 0, got %g.\n", adm_alpha);
        PyErr_SetString(PyExc_ValueError, msg);
        return NULL;
    }
    if (is_ball && (flag_samplept_in == 0 || flag_proxysurface_in == 1))
    {
        PyErr_Format(PyExc_ValueError, "tree='%s' needs sample points: proxy points (sample_pt=0, proxy_surface=1) need tree='box'.\n", tree_in);
        return NULL;
    }

    //  Step 2.1: process the information of points
    if (coord == NULL) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (not_doublematrix(coord)) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (self->params.pts_dim != coord->dimensions[0] && self->params.pts_dim != coord->dimensions[1]) 
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        coord->dimensions[0], coord->dimensions[1], self->params.pts_dim);
        return NULL;
    }
    if (self->params.pts_dim < 1)
    {
        PyErr_Format(PyExc_ValueError, "pt_dim must be >= 1, got %d.\n", self->params.pts_dim);
        return NULL;
    }
    if (tree_type == H2P_TREE_BOX && self->params.pts_dim > H2P_BOX_MAX_DIM)
    {
        PyErr_Format(PyExc_ValueError, "tree='box' is limited to pt_dim <= %d (2^pt_dim children per node), got pt_dim = %d: use tree='pca', tree='apd' or tree='2means'.\n", 
                     H2P_BOX_MAX_DIM, self->params.pts_dim);
        return NULL;
    }
    self->params.pts_coord = (DTYPE*) malloc_aligned(sizeof(DTYPE) * coord->dimensions[0] * coord->dimensions[1], 64);
    //  self->params.pts_coord is stored row-wisely and each column corresponds to one point.
    if (self->params.pts_dim == coord->dimensions[0])
    {
        self->params.pts_num = coord->dimensions[1];
        for (int i = 0; i < self->params.pts_dim; i++)
            for (int j = 0; j < self->params.pts_num; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(coord, i, j);
                self->params.pts_coord[i * self->params.pts_num + j] = *tmp;
            }
    }
    else // when test_params.pt_dim == coord->dimensions[1]
    {
        self->params.pts_num = coord->dimensions[0];
        for (int i = 0; i < self->params.pts_dim; i++)
            for (int j = 0; j < self->params.pts_num; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(coord, j, i);
                self->params.pts_coord[i * self->params.pts_num + j] = *tmp;
            }
    }
    self->params.krnl_mat_size = self->params.pts_num * self->params.krnl_dim;


    //   Step 2.2: Process the information of kernel function.
    H2P_kernel kernel_info = identify_kernel_info(krnl_name_in, self->params.krnl_dim, self->params.pts_dim);
    if (kernel_info.krnl_name == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "PyH2Pack presently does not support the specified kernel\n");
        free_aligned(self->params.pts_coord);
        return NULL;
    }

    //   A special treatment of the RPY kernel with 4th dimension being the radius.
    if (strcmp(krnl_name_in, "RPY"))
        self->params.pts_xdim = 4;
    else
        self->params.pts_xdim = self->params.pts_dim;

    snprintf(self->params.krnl_name, sizeof(self->params.krnl_name), "%s", krnl_name_in);
    snprintf(self->params.krnl_param_descr, sizeof(self->params.krnl_param_descr), "%s", kernel_info.param_descr);
    self->params.krnl_eval = kernel_info.krnl_eval;
    self->params.krnl_bimv = kernel_info.krnl_bimv;
    self->params.krnl_bimv_flops = kernel_info.krnl_bimv_flops + (kernel_info.any_dim ? 3 * self->params.pts_dim : 0);
    if (build_krnl_param(&kernel_info, self->params.pts_dim, kernel_param, &self->params.krnl_param, &self->params.krnl_param_len) != 0)
    {
        free_aligned(self->params.pts_coord);
        return NULL;
    }

    //  Step 2.3: parameters for partitioning and proxy points.
    max_leaf_points = (max_leaf_points > 0) ? max_leaf_points : 0;
    max_leaf_size = (max_leaf_size > 0) ? max_leaf_size : 0;

    self->params.flag_proxypoint = 1;

    if (flag_proxysurface_in < 0)
        self->params.flag_proxysurface = kernel_info.flag_proxysurface;
    else
        self->params.flag_proxysurface = flag_proxysurface_in;

    if (flag_samplept_in < 0)
        self->params.flag_samplept = kernel_info.flag_samplept;
    else
        self->params.flag_samplept = flag_samplept_in;
    if (is_ball) self->params.flag_samplept = 1;   //  pca / apd / 2means: sample points (proxy points refused above)

    if (self->params.flag_samplept == 1)
    {
        self->params.flag_proxypoint = 0;
        self->params.flag_proxysurface = 0;
    }

    if (self->params.flag_proxysurface == 1)
    {
        self->params.flag_proxypoint = 0;
        self->params.flag_samplept = 0;
    }

    if (pp_fname != NULL)
        snprintf(self->params.pp_fname, sizeof(self->params.pp_fname), "%s", pp_fname);
    else
        self->params.pp_fname[0] = '\0';
        
    //  Main Step 1: initialize H2Pack 
    H2P_init(&self->h2mat, self->params.pts_dim, self->params.krnl_dim, QR_REL_NRM, &self->params.rel_tol);
    H2P_set_tree(self->h2mat, tree_type, isnan(adm_alpha) ? 0.0 : adm_alpha);

    //  Main Step 2: hierarchical partitioning of points
    H2P_calc_enclosing_box(self->params.pts_dim, self->params.pts_num, self->params.pts_coord, pp_fname, &self->h2mat->root_enbox);
    H2P_partition_points(self->h2mat, self->params.pts_num, self->params.pts_coord, max_leaf_points, max_leaf_size);

    //  Main Step 3: construction of the proxy points / proxy surface / sample points
    H2P_dense_mat_p *pp = NULL;
    H2P_dense_mat_p *sample_pt = NULL;
    self->samplept_time = 0.0;
    self->proxypt_time = 0.0;
    if (self->params.flag_proxypoint == 1)
    {
        //  Numerical selection of the proxy points
        st = get_wtime_sec();
        H2P_generate_proxy_point_ID_file(
            self->h2mat, self->params.krnl_param, self->params.krnl_eval, pp_fname, &pp
        );
        et = get_wtime_sec();
        self->proxypt_time = et - st;
        // PySys_WriteStdout("Step 1: H2Pack generate/load NUMERICAL proxy points used %.3lf (s)\n", et - st);
    }
    if (self->params.flag_proxysurface == 1) 
    {
        //  Proxy surface points
        DTYPE max_L = self->h2mat->root_enbox[self->params.pts_dim];
        int num_pp = ceil(-log10(self->params.rel_tol));
        if (num_pp < 4 ) num_pp = 4;
        if (num_pp > 10) num_pp = 10;
        num_pp = 2 * self->params.pts_dim * num_pp * num_pp;
        st = get_wtime_sec();
        H2P_generate_proxy_point_surface(
            self->params.pts_dim, self->params.pts_xdim, num_pp, self->h2mat->max_level, 
            self->h2mat->min_adm_level, max_L, &pp
        );
        et = get_wtime_sec();
        self->proxypt_time = et - st;
        // PySys_WriteStdout("Step 1: H2Pack generate SURFACE proxy points used %.3lf (s)\n", et - st);
    }
    if (self->params.flag_samplept == 1)
    {
        // Sample point algorithm
        DTYPE tau = 0.7;
        st = get_wtime_sec();
        H2P_select_sample_point(
            self->h2mat, self->params.krnl_param, self->params.krnl_eval, 
            tau, &sample_pt
        );
        et = get_wtime_sec();
        self->samplept_time = et - st;
        // PySys_WriteStdout("Step 1: H2Pack generate sample points used %.3lf (s)\n", et - st);
    }
    // PySys_WriteStdout("number of proxy points at different layers %d %d\n", pp[2]->ncol, pp[3]->ncol);

    //  Main Step 4: H2 Matrix Construction
    st = get_wtime_sec();
    if ((self->params.flag_proxypoint == 1) || (self->params.flag_proxysurface == 1))
    {
        H2P_build(
            self->h2mat, pp, self->params.BD_JIT, self->params.krnl_param, 
            self->params.krnl_eval, self->params.krnl_bimv, self->params.krnl_bimv_flops
        );
    }
    if (self->params.flag_samplept == 1)
    {
        H2P_build_with_sample_point(
            self->h2mat, sample_pt, self->params.BD_JIT, self->params.krnl_param, 
            self->params.krnl_eval, self->params.krnl_bimv, self->params.krnl_bimv_flops
        );
    }
    et = get_wtime_sec();
    // PySys_WriteStdout("Step 2: H2Pack constructs the H2 matrix rep. used %.3lf (s)\n", et - st);
 
    //  set "setup" flag and return 
    self->flag_setup = 1;
    Py_RETURN_NONE;
}

//  HSS matrix construction
static PyObject *hss_setup(H2Mat *self, PyObject *args, PyObject *keywds) {
    PyArrayObject *coord = NULL, *kernel_param = NULL;
    char *krnl_name_in;                 //  kernel name
    char *pp_fname = NULL;
    double st, et;                      //  timing variable.
    int flag_proxysurface_in = -1;      //  flag for the use of proxy surface points
    int max_leaf_points = 0;
    double max_leaf_size = 0.0;
    
    int flag_spdhss = 0;               //  flag for the SPD HSS construction
    DTYPE spdhss_reltol = 0.0;
    self->shift = 0.0;

    self->params.max_rank = -1;
    self->params.rel_tol = -1;
    

    //  Step 1: check whether h2mat has been setup before. 
    if (self->flag_setup)
    {
        free_aligned(self->params.pts_coord);
        free(self->params.krnl_param);
        H2P_destroy(&self->h2mat);
        self->flag_setup = 0;
    }
    
    //  Step 2: parse input variables
    static char *keywdslist[] = {"kernel", "krnl_dim", "pt_coord", "pt_dim", 
                                "rel_tol", "rank",  "JIT_mode", "krnl_param",  "proxy_surface", 
                                "pp_filename", "max_leaf_pts", "max_leaf_size", "spdhss", "spdhss_shift", "spdhss_rel_tol", NULL};
    self->params.BD_JIT = 1;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "siO!i|diiO!isididd", keywdslist,
                                    &krnl_name_in, &(self->params.krnl_dim), &PyArray_Type, &coord, &(self->params.pts_dim), 
                                    &(self->params.rel_tol), &(self->params.max_rank), &(self->params.BD_JIT), &PyArray_Type, &kernel_param, &flag_proxysurface_in, 
                                    &pp_fname, &max_leaf_points, &max_leaf_size, &flag_spdhss, &self->shift, &spdhss_reltol))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input arguments for initializing an h2pack structure. Refer to help(pyh2pack.setup) for detailed description of the function inputs"
            );
        return NULL;
    }

    //  Step 2.1: process the information of points
    if (coord == NULL) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (not_doublematrix(coord)) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (self->params.pts_dim != coord->dimensions[0] && self->params.pts_dim != coord->dimensions[1]) 
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        coord->dimensions[0], coord->dimensions[1], self->params.pts_dim);
        return NULL;
    }
    if (self->params.pts_dim != 1 && self->params.pts_dim != 2 && self->params.pts_dim != 3)    
    {
        PyErr_SetString(PyExc_ValueError, "PyH2Pack only supports 1D, 2D, and 3D problems. \n");
        return NULL;
    }
    self->params.pts_coord = (DTYPE*) malloc_aligned(sizeof(DTYPE) * coord->dimensions[0] * coord->dimensions[1], 64);
    //  self->params.pts_coord is stored row-wisely and each column corresponds to one point.
    if (self->params.pts_dim == coord->dimensions[0])
    {
        self->params.pts_num = coord->dimensions[1];
        for (int i = 0; i < self->params.pts_dim; i++)
            for (int j = 0; j < self->params.pts_num; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(coord, i, j);
                self->params.pts_coord[i * self->params.pts_num + j] = *tmp;
            }
    }
    else // when test_params.pt_dim == coord->dimensions[1]
    {
        self->params.pts_num = coord->dimensions[0];
        for (int i = 0; i < self->params.pts_dim; i++)
            for (int j = 0; j < self->params.pts_num; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(coord, j, i);
                self->params.pts_coord[i * self->params.pts_num + j] = *tmp;
            }
    }
    self->params.krnl_mat_size = self->params.pts_num * self->params.krnl_dim;


    //   Step 2.2: Process the information of kernel function.
    H2P_kernel kernel_info = identify_kernel_info(krnl_name_in, self->params.krnl_dim, self->params.pts_dim);
    if (kernel_info.krnl_name == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "PyH2Pack presently does not support the specified kernel\n");
        free_aligned(self->params.pts_coord);
        return NULL;
    }

    //   A special treatment of the RPY kernel with 4th dimension being the radius.
    if (strcmp(krnl_name_in, "RPY"))
        self->params.pts_xdim = 4;
    else
        self->params.pts_xdim = self->params.pts_dim;

    snprintf(self->params.krnl_name, sizeof(self->params.krnl_name), "%s", krnl_name_in);
    snprintf(self->params.krnl_param_descr, sizeof(self->params.krnl_param_descr), "%s", kernel_info.param_descr);
    self->params.krnl_eval = kernel_info.krnl_eval;
    self->params.krnl_bimv = kernel_info.krnl_bimv;
    self->params.krnl_bimv_flops = kernel_info.krnl_bimv_flops + (kernel_info.any_dim ? 3 * self->params.pts_dim : 0);
    if (build_krnl_param(&kernel_info, self->params.pts_dim, kernel_param, &self->params.krnl_param, &self->params.krnl_param_len) != 0)
    {
        free_aligned(self->params.pts_coord);
        return NULL;
    }

    //  Step 2.3: parameters for partitioning and proxy points.
    max_leaf_points = (max_leaf_points > 0) ? max_leaf_points : 0;
    max_leaf_size = (max_leaf_size > 0) ? max_leaf_size : 0;

    if (flag_proxysurface_in < 0)
        self->params.flag_proxysurface = kernel_info.flag_proxysurface;
    else
        self->params.flag_proxysurface = flag_proxysurface_in;

    if (pp_fname != NULL)
        snprintf(self->params.pp_fname, sizeof(self->params.pp_fname), "%s", pp_fname);
    else
        self->params.pp_fname[0] = '\0';
    
    //  STANDARD HSS CONSTRUCTION
    if (flag_spdhss == 0)
    {
        //  Main Step 1: initialize H2Pack  (rank threshold has higher priority)
        if (self->params.max_rank > 0)
        {
            H2P_init(&self->h2mat, self->params.pts_dim, self->params.krnl_dim, QR_RANK, &(self->params.max_rank));
            H2P_run_HSS(self->h2mat);
        }
        else if (self->params.rel_tol > 0 && self->params.rel_tol < 1)
        {
            H2P_init(&self->h2mat, self->params.pts_dim, self->params.krnl_dim, QR_REL_NRM, &(self->params.rel_tol));
            H2P_run_HSS(self->h2mat);
        }
        else{
            PyErr_Format(PyExc_ValueError, "Either max rank or relative error tolerance for HSS is not provided");
        }

        //  Main Step 2: hierarchical partitioning of points
        H2P_calc_enclosing_box(self->params.pts_dim, self->params.pts_num, self->params.pts_coord, pp_fname, &self->h2mat->root_enbox);
        H2P_partition_points(self->h2mat, self->params.pts_num, self->params.pts_coord, max_leaf_points, max_leaf_size);


        //  Main Step 3: construction of the proxy points
        H2P_dense_mat_p *pp;
        if (self->params.flag_proxysurface == 0)   
        {
            //  Numerical selection of the proxy points
            st = get_wtime_sec();
            H2P_generate_proxy_point_ID_file(
                self->h2mat, self->params.krnl_param, self->params.krnl_eval, pp_fname, &pp
            );
            et = get_wtime_sec();
            // PySys_WriteStdout("Step 1: H2Pack generate/load NUMERICAL proxy points used %.3lf (s)\n", et - st);
        }
        else    
        {
            //  Proxy surface points
            DTYPE max_L = self->h2mat->root_enbox[self->params.pts_dim];
            int num_pp = ceil(-log10(self->params.rel_tol));
            if (num_pp < 4 ) num_pp = 4;
            if (num_pp > 10) num_pp = 10;
            num_pp = 2 * self->params.pts_dim * num_pp * num_pp;
            st = get_wtime_sec();
            H2P_generate_proxy_point_surface(
                self->params.pts_dim, self->params.pts_xdim, num_pp, self->h2mat->max_level, 
                self->h2mat->HSS_min_adm_level, max_L, &pp
            );
            et = get_wtime_sec();
            // PySys_WriteStdout("Step 1: H2Pack generate SURFACE proxy points used %.3lf (s)\n", et - st);
        }
        // PySys_WriteStdout("number of proxy points at different layers %d %d\n", pp[2]->ncol, pp[3]->ncol);

        //  Main Step 4: H2 Matrix Construction
        st = get_wtime_sec();
        H2P_build(
            self->h2mat, pp, self->params.BD_JIT, self->params.krnl_param, 
            self->params.krnl_eval, self->params.krnl_bimv, self->params.krnl_bimv_flops
        );
        et = get_wtime_sec();
        // PySys_WriteStdout("Step 2: H2Pack constructs the H2 matrix rep. used %.3lf (s)\n", et - st);
    
        //  set "setup" flag and return 
        self->flag_setup = 1;
        self->flag_chol = 0; 
        self->flag_ulv  = 0; 
        Py_RETURN_NONE;
    }
    else    //  SPDHSS construction
    {
        if (self->params.max_rank < 0)
        {
            PySys_WriteStdout("Maximum rank of SPDHSS not provided, and set to default value 100");
            self->params.max_rank = 100;
        }
        if (self->params.rel_tol < 0)
        {
            PySys_WriteStdout("Relative error threshold for H2 construction in SPDHSS not provided, and set to default value 1e-6");
            self->params.rel_tol = 1e-6;
        }

        //  Main Step 1: construct an H2 matrix
        H2Pack_p h2_tmp;
        H2P_init(&h2_tmp, self->params.pts_dim, self->params.krnl_dim, QR_REL_NRM, &(self->params.rel_tol));
        H2P_calc_enclosing_box(self->params.pts_dim, self->params.pts_num, self->params.pts_coord, pp_fname, &h2_tmp->root_enbox);
        H2P_partition_points(h2_tmp, self->params.pts_num, self->params.pts_coord, max_leaf_points, max_leaf_size);
        H2P_HSS_calc_adm_inadm_pairs(h2_tmp);

        H2P_dense_mat_p *pp;
        if (self->params.flag_proxysurface == 0)   
        {
            //  Numerical selection of the proxy points
            st = get_wtime_sec();
            H2P_generate_proxy_point_ID_file(
                h2_tmp, self->params.krnl_param, self->params.krnl_eval, pp_fname, &pp
            );
            et = get_wtime_sec();
            // PySys_WriteStdout("Step 1: H2Pack generate/load NUMERICAL proxy points used %.3lf (s)\n", et - st);
        }
        else    
        {
            //  Proxy surface points
            DTYPE max_L = h2_tmp->root_enbox[self->params.pts_dim];
            int num_pp = ceil(-log10(self->params.rel_tol));
            if (num_pp < 4 ) num_pp = 4;
            if (num_pp > 10) num_pp = 10;
            num_pp = 2 * self->params.pts_dim * num_pp * num_pp;
            st = get_wtime_sec();
            H2P_generate_proxy_point_surface(
                self->params.pts_dim, self->params.pts_xdim, num_pp, h2_tmp->max_level, 
                h2_tmp->min_adm_level, max_L, &pp
            );
            et = get_wtime_sec();
            // PySys_WriteStdout("Step 1: H2Pack generate SURFACE proxy points used %.3lf (s)\n", et - st);
        }

        st = get_wtime_sec();
        H2P_build(
            h2_tmp, pp, self->params.BD_JIT, self->params.krnl_param, 
            self->params.krnl_eval, self->params.krnl_bimv, self->params.krnl_bimv_flops
        );
        et = get_wtime_sec();
        // PySys_WriteStdout("Step 2: H2Pack constructs the H2 matrix rep. used %.3lf (s)\n", et - st);

        //  Main Step 2: construct an SPDHSS matrix
        H2P_SPDHSS_H2_build(self->params.max_rank, spdhss_reltol, self->shift, h2_tmp, &(self->h2mat));

        if (!self->h2mat->is_HSS_SPD)
        {
            PyErr_Format(PyExc_ValueError, "The given matrix with shift %f and H2 reltol %e is not SPD, cannot construct an SPDHSS\n",
                self->shift, self->params.rel_tol);        
            //  TODO: need free intermeidate block when ULV fails in H2Pack
            self->flag_setup = 0;
        }
        else 
            self->flag_setup = 1;

        self->flag_chol = 0; 
        self->flag_ulv  = 0; 
        H2P_destroy(&h2_tmp);
        Py_RETURN_NONE;
    }
}



static PyObject *hss_ulv(H2Mat *self, PyObject *args, PyObject *kywds)
{
    if (self->flag_setup == 0)
    {
        PyErr_SetString(PyExc_ValueError, "HSS matrix is not constructed yet. Run .setup()");
        Py_RETURN_NONE;
    }

    if (self->flag_ulv)
    {
        free(self->h2mat->ULV_Ls);
        if (self->h2mat->ULV_idx != NULL)
        {
            for (int i = 0; i < self->h2mat->n_node; i++)
                H2P_int_vec_destroy(&self->h2mat->ULV_idx[i]);
            free(self->h2mat->ULV_idx);
        }            
        if (self->h2mat->ULV_p != NULL)
        {
            for (int i = 0; i < self->h2mat->n_node; i++)
                H2P_int_vec_destroy(&self->h2mat->ULV_p[i]);
            free(self->h2mat->ULV_p);
        }
        if (self->h2mat->ULV_Q != NULL)
        {
            for (int i = 0; i < self->h2mat->n_node; i++)
            {
                H2P_dense_mat_destroy(&self->h2mat->ULV_Q[i]);
                H2P_dense_mat_destroy(&self->h2mat->ULV_L[i]);
            }
            free(self->h2mat->ULV_Q);
            free(self->h2mat->ULV_L);
        }
        self->flag_ulv = 0;
    }
    

    //  Parse input variables
    DTYPE shift = 0.0;
    static char *keywdslist[] = {"is_cholesky", "shift", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kywds, "i|d", keywdslist, &self->flag_chol, &shift))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input of .factorize(): two parameters (is_cholesky, shift)"
            );
        Py_RETURN_NONE;
    }

    if (self->flag_chol)
    {
        H2P_HSS_ULV_Cholesky_factorize(self->h2mat, shift);
        if (!self->h2mat->is_HSS_SPD)
        {
            PyErr_SetString(PyExc_TypeError, 
                "The HSS matrix with given shift is not SPD, cannot be decomposed into Cholesky ULV form"
            );
            self->flag_ulv = 0;
            //  TODO: need free intermediate block when ULV fails in H2Pack
            Py_RETURN_NONE;
        }
    }        
    else
    {
        H2P_HSS_ULV_LU_factorize(self->h2mat, shift);
        if (!self->h2mat->is_HSS_SPD)
        {
            PyErr_SetString(PyExc_TypeError, 
                "The HSS matrix is singular, cannot be decomposed into ULV form"
            );            
            self->flag_ulv = 0;
            Py_RETURN_NONE;
        }
    }

    self->shift = shift; 
    self->flag_ulv = 1;
    Py_RETURN_NONE;
}

static PyObject *hss_solve(H2Mat *self, PyObject *args, PyObject *keywds)
{
    if (self->flag_setup == 0)
    {
        PyErr_SetString(PyExc_ValueError, "HSS matrix is not constructed yet. Run .setup()");
        return NULL;
    }
    if (self->flag_ulv == 0)
    {
        PyErr_SetString(PyExc_ValueError, "ULV decomposition is not constructed yet. Run .factorize()");
        return NULL;
    }
    
    //  Parse input variables
    PyArrayObject *vec_in, *vec_out;
    DTYPE *b, *x;
    char* operation = NULL; 
    static char *keywdslist[] = {"rhs", "op", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O!|s", keywdslist, &PyArray_Type, &vec_in, &operation))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input of HSSMat.solve: two parameters (rhs, op)"
            );
        return NULL;
    }
    
    //  Check Input
    if (vec_in->descr->type_num != NPY_DOUBLE || vec_in->nd != 1) 
    {
        PyErr_SetString(PyExc_ValueError, "Input of .solve() should be a one-dimensional float NumPy array");
        return NULL; 
    }
    if (vec_in->dimensions[0] != self->params.krnl_mat_size)
    {
        PyErr_Format(PyExc_ValueError, "Vector dimension %ld doesn't match kernel matrix dimension %d\n", vec_in->dimensions[0], self->params.krnl_mat_size);
        return NULL; 
    }

    //  Copy to the local vector x
    b = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size, 64);
    x = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size, 64);
    if (x == NULL || b == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate vector storage failed!\n");
        return NULL;
    } 
    for (int i = 0; i < self->params.krnl_mat_size; i++)
        b[i] = *((double*)PyArray_GETPTR1(vec_in, i));


    //  HSS ULV solve
    int op_idx; 
    if (operation == NULL)
        op_idx = 3; 
    else if (!strcmp(operation, "L"))
        op_idx = 1; 
    else if (!strcmp(operation, "U"))
        op_idx = 2; 
    else 
        op_idx = 3;

    if (self->flag_chol)
        H2P_HSS_ULV_Cholesky_solve(self->h2mat, op_idx, b, x);
    else
        H2P_HSS_ULV_LU_solve(self->h2mat, op_idx, b, x);

    //  Return the result
    npy_intp dim[] = {self->params.krnl_mat_size};
    vec_out = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    for (int i = 0; i < self->params.krnl_mat_size; i++)
        *(double*)PyArray_GETPTR1(vec_out, i) = x[i];

    free_aligned(x);
    free_aligned(b);
    return PyArray_Return(vec_out);

}

static PyObject *hss_logdet(H2Mat *self, PyObject *args)
{
    if (self->flag_ulv == 0)
    {
        PyErr_SetString(PyExc_ValueError, "ULV decomposition is not constructed yet. Run .factorize()");
        return Py_BuildValue("d", 0.0);
    }

    return  Py_BuildValue("d", self->h2mat->HSS_logdet);
}


static PyObject *h2matvec(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 0)
    {
        PyErr_SetString(PyExc_ValueError, "H2 matrix is not set up yet. Run .setup()");
        return NULL;
    }

    PyArrayObject *x_in, *y_out;
    DTYPE *x, *y;
    if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &x_in))
    {
        PyErr_SetString(PyExc_ValueError, "Error in the input argument!");
        return NULL;
    }

    //  Check Input
    if (x_in->descr->type_num != NPY_DOUBLE || x_in->nd != 1) 
    {
        PyErr_SetString(PyExc_ValueError, "Input of h2matvec should be a one-dimensional float NumPy array");
        return NULL; 
    }
    if (x_in->dimensions[0] != self->params.krnl_mat_size)
    {
        PyErr_Format(PyExc_ValueError, "Vector dimension %ld doesn't match kernel matrix dimension %d\n", x_in->dimensions[0], self->params.krnl_mat_size);
        return NULL; 
    }

    //  Copy to the local vector x
    x = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size, 64);
    y = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size, 64);
    if (x == NULL || y == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate vector storage failed!\n");
        return NULL;
    } 
    for (int i = 0; i < self->params.krnl_mat_size; i++)
        x[i] = *((double*)PyArray_GETPTR1(x_in, i));

    //  Matrix Vector Multiplication
    H2P_matvec(self->h2mat, x, y);

    //  Return the result
    npy_intp dim[] = {self->params.krnl_mat_size};
    y_out = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    for (int i = 0; i < self->params.krnl_mat_size; i++)
        *(double*)PyArray_GETPTR1(y_out, i) = y[i];

    free_aligned(x);
    free_aligned(y);
    return PyArray_Return(y_out);
}


static PyObject *h2matmul(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 0)
    {
        PyErr_SetString(PyExc_ValueError, "H2 matrix is not set up yet. Run .setup()");
        return NULL;
    }

    PyArrayObject *x_in, *y_out;
    DTYPE *x, *y;
    if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &x_in))
    {
        PyErr_SetString(PyExc_ValueError, "Error in the input argument!");
        return NULL;
    }

    //  Check Input
    if (x_in->descr->type_num != NPY_DOUBLE || x_in->nd != 2) 
    {
        PyErr_SetString(PyExc_ValueError, "Input of h2matmul should be a two-dimensional float NumPy array");
        return NULL; 
    }
    if (x_in->dimensions[0] != self->params.krnl_mat_size)
    {
        PyErr_Format(PyExc_ValueError, "Vector dimension %ld doesn't match kernel matrix dimension %d\n", x_in->dimensions[0], self->params.krnl_mat_size);
        return NULL; 
    }

    int n_vec = x_in->dimensions[1];
    //  Copy to the local vector x
    x = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size * n_vec, 64);
    y = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size * n_vec, 64);
    if (x == NULL || y == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate vector storage failed!\n");
        return NULL;
    } 
    for (int i = 0; i < n_vec; i++)
        for (int j = 0; j < self->params.krnl_mat_size; j++)
            x[i * self->params.krnl_mat_size + j] = *((double*)PyArray_GETPTR2(x_in, j, i));


    //  MatMul
    H2P_matmul(self->h2mat, CblasColMajor, n_vec, x, self->params.krnl_mat_size, y, self->params.krnl_mat_size);

    //  Return the result
    npy_intp dim[] = {self->params.krnl_mat_size, n_vec};
    y_out = (PyArrayObject *)PyArray_SimpleNew(2, dim, NPY_DOUBLE);
    for (int i = 0; i < n_vec; i++)
        for (int j = 0; j < self->params.krnl_mat_size; j++)
            *(double*)PyArray_GETPTR2(y_out, j, i) = y[i * self->params.krnl_mat_size + j];

    free_aligned(x);
    free_aligned(y);
    return PyArray_Return(y_out);
}


static PyObject *direct_matvec(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 0)
    {
        PyErr_SetString(PyExc_ValueError, "The H2 matrix is not set up yet. Run .setup() first.");
        return NULL;
    }

    PyArrayObject *x_in, *y_out;
    DTYPE *x, *y;
    int check_pt_start = 0, check_pt_end = self->params.pts_num-1;
    if (!PyArg_ParseTuple(args, "O!|ii", &PyArray_Type, &x_in, &check_pt_start, &check_pt_end))
    {
        PyErr_SetString(PyExc_ValueError, "Error in the input argument!");
        return NULL;
    }

    //  Check Input
    if (x_in->descr->type_num != NPY_DOUBLE || x_in->nd != 1) 
    {
        PyErr_SetString(PyExc_ValueError, "Input of direct_matvec should be a one-dimensional float NumPy array");
        return NULL; 
    }
    if (x_in->dimensions[0] != self->params.krnl_mat_size)
    {
        PyErr_Format(PyExc_ValueError, "Vector dimension %ld doesn't match kernel matrix dimension %d\n", x_in->dimensions[0], self->params.krnl_mat_size);
        return NULL; 
    }
    if (check_pt_start < 0 || check_pt_start > self->params.pts_num -1 || 
        check_pt_end < 0 || check_pt_end > self->params.pts_num -1 ||
        check_pt_end < check_pt_start)
    {
        PyErr_Format(PyExc_ValueError, "Range of the target particles is incorrect!\n");
        return NULL; 
    }

    int n_check_pt = check_pt_end - check_pt_start + 1;
    //  Copy to a local vector 
    x = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_mat_size, 64);
    y = (DTYPE*) malloc_aligned(sizeof(DTYPE) * self->params.krnl_dim * n_check_pt, 64);
    if (x == NULL || y == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate vector storage failed!\n");
        return NULL;
    }
    for (int i = 0; i < self->params.krnl_mat_size; i++)
        x[i] = *((double*)PyArray_GETPTR1(x_in, i));

    //  Matrix Vector Multiplication
    direct_nbody(
        self->params.krnl_param, self->params.krnl_eval, self->params.pts_dim, self->params.krnl_dim, 
        self->params.pts_coord, self->params.pts_num, self->params.pts_num, x,
        self->params.pts_coord + check_pt_start, self->params.pts_num, n_check_pt, y
    );

    //  Return the result
    npy_intp dim[] = {self->params.krnl_dim * n_check_pt};
    y_out = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    for (int i = 0; i < self->params.krnl_dim * n_check_pt; i++)
        *(double*)PyArray_GETPTR1(y_out, i) = y[i];

    free_aligned(x);
    free_aligned(y);
    return PyArray_Return(y_out);
}


static PyObject *clean(H2Mat *self) {
    if (self->flag_setup == 1)
    {
        free_aligned(self->params.pts_coord);
        free(self->params.krnl_param);
        H2P_destroy(&(self->h2mat));
        self->flag_setup = 0;
        self->flag_ulv = 0;
    }
    Py_RETURN_NONE;
}


static PyObject *print_statistic(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 1)
        H2P_print_statistic(self->h2mat);
    else
        PySys_WriteStdout("The H2 matrix representation has not been constructed yet!\n");
    Py_RETURN_NONE;
}

//  Add an int array of size n to a dict under the given key
static int dict_set_int_array(PyObject *dict, const char *key, const int *val, const int n)
{
    npy_intp dim[] = {n};
    PyArrayObject *arr = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_INT);
    if (arr == NULL) return -1;
    memcpy(PyArray_DATA(arr), val, sizeof(int) * n);
    int ret = PyDict_SetItemString(dict, key, (PyObject *) arr);
    Py_DECREF(arr);
    return ret;
}

//  Add a scalar (built with Py_BuildValue format fmt) to a dict under the given key
#define DICT_SET(dict, key, fmt, val) do {                          \
    PyObject *obj_ = Py_BuildValue(fmt, val);                       \
    if (obj_ == NULL || PyDict_SetItemString(dict, key, obj_) != 0) \
    { Py_XDECREF(obj_); Py_DECREF(dict); return NULL; }             \
    Py_DECREF(obj_);                                                \
} while (0)

static PyObject *get_statistic(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 0 || self->h2mat->U == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "The H2 matrix is not set up yet. Run .setup() first.");
        return NULL;
    }
    H2Pack_p h2mat = self->h2mat;
    const int n_node = h2mat->n_node;
    PyObject *d = PyDict_New();
    if (d == NULL) return NULL;

    //  Tree info
    DICT_SET(d, "tree", "s", H2P_tree_type_name(h2mat->tree_type));
    DICT_SET(d, "n_point", "i", h2mat->n_point);
    DICT_SET(d, "n_node", "i", n_node);
    DICT_SET(d, "n_leaf_node", "i", h2mat->n_leaf_node);
    DICT_SET(d, "n_level", "i", h2mat->max_level + 1);
    DICT_SET(d, "max_leaf_points", "i", h2mat->max_leaf_points);
    DICT_SET(d, "n_r_adm_pair", "i", h2mat->n_r_adm_pair);
    DICT_SET(d, "n_r_inadm_pair", "i", h2mat->n_r_inadm_pair);
    DICT_SET(d, "BD_JIT", "i", h2mat->BD_JIT);

    //  Timers (s); matvec timers are totals over n_matvec matvecs
    const double *timers = h2mat->timers;
    DICT_SET(d, "t_partition", "d", timers[PT_TIMER_IDX]);
    DICT_SET(d, "t_samplept", "d", self->samplept_time);
    DICT_SET(d, "t_proxypt", "d", self->proxypt_time);
    DICT_SET(d, "t_build_U", "d", timers[U_BUILD_TIMER_IDX]);
    DICT_SET(d, "t_build_B", "d", timers[B_BUILD_TIMER_IDX]);
    DICT_SET(d, "t_build_D", "d", timers[D_BUILD_TIMER_IDX]);
    DICT_SET(d, "n_matvec", "i", h2mat->n_matvec);
    DICT_SET(d, "t_mv_fwd", "d", timers[MV_FWD_TIMER_IDX]);
    DICT_SET(d, "t_mv_mid", "d", timers[MV_MID_TIMER_IDX]);
    DICT_SET(d, "t_mv_bwd", "d", timers[MV_BWD_TIMER_IDX]);
    DICT_SET(d, "t_mv_den", "d", timers[MV_DEN_TIMER_IDX]);
    DICT_SET(d, "t_mv_vop", "d", timers[MV_VOP_TIMER_IDX]);

    //  Storage (number of DTYPE), B and D sizes are computed even in JIT mode
    DICT_SET(d, "size_U", "K", (unsigned long long) h2mat->mat_size[U_SIZE_IDX]);
    DICT_SET(d, "size_B", "K", (unsigned long long) h2mat->mat_size[B_SIZE_IDX]);
    DICT_SET(d, "size_D", "K", (unsigned long long) h2mat->mat_size[D_SIZE_IDX]);

    //  Per-node arrays
    int *buf = (int*) malloc(sizeof(int) * n_node);
    if (buf == NULL)
    {
        Py_DECREF(d);
        PyErr_SetString(PyExc_MemoryError, "Allocate buffer failed!\n");
        return NULL;
    }
    int err = 0;
    for (int i = 0; i < n_node; i++) buf[i] = (i < h2mat->n_UJ && h2mat->U[i] != NULL) ? h2mat->U[i]->ncol : 0;
    err |= dict_set_int_array(d, "rank", buf, n_node);
    for (int i = 0; i < n_node; i++) buf[i] = (h2mat->n_child[i] == 0);
    err |= dict_set_int_array(d, "is_leaf", buf, n_node);
    err |= dict_set_int_array(d, "level", h2mat->node_level, n_node);
    for (int i = 0; i < n_node; i++) buf[i] = h2mat->pt_cluster[2 * i + 1] - h2mat->pt_cluster[2 * i] + 1;
    err |= dict_set_int_array(d, "npts", buf, n_node);
    free(buf);
    //  Reduced admissible / inadmissible pairs, flattened (node0, node1, node0, node1, ...)
    err |= dict_set_int_array(d, "r_adm_pairs", h2mat->r_adm_pairs, 2 * h2mat->n_r_adm_pair);
    err |= dict_set_int_array(d, "r_inadm_pairs", h2mat->r_inadm_pairs, 2 * h2mat->n_r_inadm_pair);
    err |= dict_set_int_array(d, "parent", h2mat->parent, n_node);
    if (err)
    {
        Py_DECREF(d);
        return NULL;
    }
    return d;
}

static PyObject *print_setting(H2Mat *self, PyObject *args) {
    if (self->flag_setup == 1)
    {
        PySys_WriteStdout("==================== Kernel Function Information ====================\n");
        PySys_WriteStdout("  * Kernel Function Name           : %s\n", self->params.krnl_name);
        PySys_WriteStdout("  * Dimension of kernel's output   : %d\n", self->params.krnl_dim);
        PySys_WriteStdout("  * Dimension of input points      : %d\n", self->params.pts_dim);
        PySys_WriteStdout("  * Number of kernel parameters    : %d\n", self->params.krnl_param_len);
        PySys_WriteStdout("  * Kernel parameters (C array)    : ");
        for (int i = 0; i < self->params.krnl_param_len; i++)
            PySys_WriteStdout("%f ", self->params.krnl_param[i]);
        PySys_WriteStdout("\n");
        PySys_WriteStdout("  * Parameter Description          : %s\n", self->params.krnl_param_descr);
        PySys_WriteStdout("==================================================================\n\n");


        PySys_WriteStdout("==================== H2Pack Setup Information ====================\n");
        PySys_WriteStdout("  * Number of Points               : %d\n", self->params.pts_num);
        PySys_WriteStdout("  * Compression relative tol       : %e\n", self->params.rel_tol);
        if (self->params.BD_JIT != 0)
            PySys_WriteStdout("  * JIT_mode                       : on\n");
        else
            PySys_WriteStdout("  * JIT_mode                       : off\n");
        if (self->params.flag_proxysurface == 1)
            PySys_WriteStdout("  * Select scheme for proxy points : proxy surface\n");
        if (self->params.flag_proxypoint == 1)
            PySys_WriteStdout("  * Select scheme for proxy points : QR\n");
        if (self->params.flag_samplept == 1)
            PySys_WriteStdout("  * Using data-driven sample point method\n");
        PySys_WriteStdout("  * Partitioning tree              : %s\n", H2P_tree_type_name(self->h2mat->tree_type));
        if (H2P_TREE_IS_BALL(self->h2mat->tree_type))
            PySys_WriteStdout("  * Admissibility coefficient alpha: %g\n", self->h2mat->adm_alpha);
        if (self->params.pp_fname[0] != '\0')
            PySys_WriteStdout("  * Proxy points file loaded from/written to: %s", self->params.pp_fname);
        PySys_WriteStdout("==================================================================\n\n");
    }
    else
        PySys_WriteStdout("PyH2Pack has not been set up yet!\n");
    Py_RETURN_NONE;
}



//  Package methods

static PyObject *print_kernels(PyObject *self, PyObject *args) {
    int num_kernel = sizeof(kernel_list)/sizeof(H2P_kernel);
    PySys_WriteStdout("==================== Supported kernel functions ====================\n");
    for (int i = 0 ; i < num_kernel; i++)
    {
        const H2P_kernel* ktmp = kernel_list + i;
        PySys_WriteStdout(" * KERNEL %d: %s\n", i, ktmp->krnl_name);
        PySys_WriteStdout("    - dimension of kernel output   : %d * %d\n", ktmp->krnl_dim, ktmp->krnl_dim);
        if (ktmp->any_dim)
            PySys_WriteStdout("    - dimension of input point     : any (pt_dim)\n");
        else
            PySys_WriteStdout("    - dimension of input point     : %d\n", ktmp->pts_dim);
        PySys_WriteStdout("    - number of kernel parameters  : %d\n", ktmp->krnl_param_len);
        PySys_WriteStdout("    - default kernel parameters    : ");
        for (int j = 0; j < ktmp->krnl_param_len; j++)
            PySys_WriteStdout("%f ", ktmp->krnl_param[j]);
        PySys_WriteStdout("\n");
        PySys_WriteStdout("    - kernel parameter description : %s\n", ktmp->param_descr);
        if (ktmp->flag_proxysurface != 0)
            PySys_WriteStdout("    - default proxy point select   : proxy surface\n");
        else
            PySys_WriteStdout("    - default proxy point select   : QR\n");
    }
    Py_RETURN_NONE;
}

static PyObject *kernel_matvec(PyObject *self, PyObject *args, PyObject *keywds) {
    PyArrayObject *source_coord = NULL, *target_coord = NULL, *kernel_param = NULL;
    PyArrayObject *y_out = NULL, *x_in = NULL;
    
    char *krnl_name_in;                 //  kernel name
    int krnl_dim; 
    int pts_dim; 

    //  Step 1: parse input variables
    static char *keywdslist[] = {"kernel", "krnl_dim", "pt_dim", "krnl_param", "source", "target", 
                                "x_in", NULL};    
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "siiO!O!O!O!", keywdslist,
                                    &krnl_name_in, &krnl_dim, &pts_dim, &PyArray_Type, &kernel_param, 
                                    &PyArray_Type, &source_coord, &PyArray_Type, &target_coord, 
                                    &PyArray_Type, &x_in))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input arguments for initializing an kernel_matvec"
            );
        return NULL;
    }

    //  Step 1.1: process the information of points
    if (source_coord == NULL || target_coord == NULL) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (not_doublematrix(source_coord) || not_doublematrix(target_coord)) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (pts_dim != source_coord->dimensions[0] && pts_dim != source_coord->dimensions[1]) 
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        source_coord->dimensions[0], source_coord->dimensions[1], pts_dim);
        return NULL;
    }
    if (pts_dim != target_coord->dimensions[0] && pts_dim != target_coord->dimensions[1])
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        target_coord->dimensions[0], target_coord->dimensions[1], pts_dim);
        return NULL;
    }
    if (pts_dim < 1)
    {
        PyErr_Format(PyExc_ValueError, "pt_dim must be >= 1, got %d.\n", pts_dim);
        return NULL;
    }

    DTYPE *source_coord_c = (DTYPE*) malloc_aligned(sizeof(DTYPE) * source_coord->dimensions[0] * source_coord->dimensions[1], 64);
    DTYPE *target_coord_c = (DTYPE*) malloc_aligned(sizeof(DTYPE) * target_coord->dimensions[0] * target_coord->dimensions[1], 64);
    int npt_source, npt_target;

    //  coord is stored row-wisely and each column corresponds to one point.
    if (pts_dim == source_coord->dimensions[0])
    {
        npt_source = source_coord->dimensions[1];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_source; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(source_coord, i, j);
                source_coord_c[i * npt_source + j] = *tmp;
            }
    }
    else // when pt_dim == coord->dimensions[1]
    {
        npt_source = source_coord->dimensions[0];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_source; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(source_coord, j, i);
                source_coord_c[i * npt_source + j] = *tmp;
            }
    }

    if (pts_dim == target_coord->dimensions[0])
    {
        npt_target = target_coord->dimensions[1];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_target; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(target_coord, i, j);
                target_coord_c[i * npt_target + j] = *tmp;
            }
    }
    else // when pt_dim == coord->dimensions[1]
    {
        npt_target = target_coord->dimensions[0];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_target; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(target_coord, j, i);
                target_coord_c[i * npt_target + j] = *tmp;
            }
    }


    //   Step 1.2: Process the information of kernel function.
    H2P_kernel kernel_info = identify_kernel_info(krnl_name_in, krnl_dim, pts_dim);
    if (kernel_info.krnl_name == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "PyH2Pack presently does not support the specified kernel\n");
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);
        return NULL;
    }

    DTYPE *krnl_param = NULL;
    int krnl_param_len = 0;
    if (build_krnl_param(&kernel_info, pts_dim, kernel_param, &krnl_param, &krnl_param_len) != 0)
    {
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);
        return NULL;
    }
    (void) krnl_param_len;


    DTYPE *x, *y;

    //  Check Input Vector
    if (x_in->descr->type_num != NPY_DOUBLE || x_in->nd != 1) 
    {
        PyErr_SetString(PyExc_ValueError, "Input of kernel_matvec should be a one-dimensional float NumPy array");
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);   
        free(krnl_param);
        return NULL; 
    }
    
    if (x_in->dimensions[0] != krnl_dim * npt_source)
    {
        PyErr_Format(PyExc_ValueError, "Vector dimension %ld doesn't match kernel matrix dimension %d\n", x_in->dimensions[0], krnl_dim * npt_source);
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);   
        free(krnl_param);
        return NULL; 
    }

    //  Copy to a local vector 
    x = (DTYPE*) malloc_aligned(sizeof(DTYPE) * krnl_dim * npt_source, 64);
    y = (DTYPE*) malloc_aligned(sizeof(DTYPE) * krnl_dim * npt_target, 64);
    if (x == NULL || y == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate vector storage failed!\n");
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);   
        free(krnl_param);
        return NULL;
    }
    for (int i = 0; i < krnl_dim * npt_source; i++)
        x[i] = *((double*)PyArray_GETPTR1(x_in, i));

    //  Matrix Vector Multiplication
    direct_nbody(
        krnl_param, kernel_info.krnl_eval, pts_dim, krnl_dim, 
        source_coord_c, npt_source, npt_source, x,
        target_coord_c, npt_target, npt_target, y
    );

    //  Return the result
    npy_intp dim[] = {krnl_dim * npt_target};
    y_out = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    for (int i = 0; i < krnl_dim * npt_target; i++)
        *(double*)PyArray_GETPTR1(y_out, i) = y[i];

    free_aligned(x);
    free_aligned(y);
    free_aligned(source_coord_c);
    free_aligned(target_coord_c);
    free(krnl_param);
    return PyArray_Return(y_out);
}

static PyObject *kernel_block(PyObject *self, PyObject *args, PyObject *keywds) {
    PyArrayObject *source_coord = NULL, *target_coord = NULL, *kernel_param = NULL;    
    char *krnl_name_in;                 //  kernel name
    int krnl_dim; 
    int pts_dim; 

    //  Step 1: parse input variables
    static char *keywdslist[] = {"kernel", "krnl_dim", "pt_dim", "krnl_param", "source", "target", NULL};    
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "siiO!O!O!", keywdslist,
                                    &krnl_name_in, &krnl_dim, &pts_dim, &PyArray_Type, &kernel_param, 
                                    &PyArray_Type, &source_coord, &PyArray_Type, &target_coord))
    {
        PyErr_SetString(PyExc_TypeError, 
            "Error in the input arguments for initializing an kernel_matvec"
            );
        return NULL;
    }

    //  Step 1.1: process the information of points
    if (source_coord == NULL || target_coord == NULL) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (not_doublematrix(source_coord) || not_doublematrix(target_coord)) 
    {
        PyErr_SetString(PyExc_ValueError, "Provided point coordinates are not valid.\n");
        return NULL;
    }
    if (pts_dim != source_coord->dimensions[0] && pts_dim != source_coord->dimensions[1]) 
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        source_coord->dimensions[0], source_coord->dimensions[1], pts_dim);
        return NULL;
    }
    if (pts_dim != target_coord->dimensions[0] && pts_dim != target_coord->dimensions[1])
    {
        PyErr_Format(PyExc_ValueError, "Provided point coordinates are of dimension %ld * %ld, not matching the specified point dimension %ld.\n", 
                        target_coord->dimensions[0], target_coord->dimensions[1], pts_dim);
        return NULL;
    }
    if (pts_dim < 1)
    {
        PyErr_Format(PyExc_ValueError, "pt_dim must be >= 1, got %d.\n", pts_dim);
        return NULL;
    }

    DTYPE *source_coord_c = (DTYPE*) malloc_aligned(sizeof(DTYPE) * source_coord->dimensions[0] * source_coord->dimensions[1], 64);
    DTYPE *target_coord_c = (DTYPE*) malloc_aligned(sizeof(DTYPE) * target_coord->dimensions[0] * target_coord->dimensions[1], 64);
    int npt_source, npt_target;

    //  coord is stored row-wisely and each column corresponds to one point.
    if (pts_dim == source_coord->dimensions[0])
    {
        npt_source = source_coord->dimensions[1];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_source; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(source_coord, i, j);
                source_coord_c[i * npt_source + j] = *tmp;
            }
    }
    else // when pt_dim == coord->dimensions[1]
    {
        npt_source = source_coord->dimensions[0];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_source; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(source_coord, j, i);
                source_coord_c[i * npt_source + j] = *tmp;
            }
    }

    if (pts_dim == target_coord->dimensions[0])
    {
        npt_target = target_coord->dimensions[1];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_target; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(target_coord, i, j);
                target_coord_c[i * npt_target + j] = *tmp;
            }
    }
    else // when pt_dim == coord->dimensions[1]
    {
        npt_target = target_coord->dimensions[0];
        for (int i = 0; i < pts_dim; i++)
            for (int j = 0; j < npt_target; j++)
            {
                double *tmp = (double*)PyArray_GETPTR2(target_coord, j, i);
                target_coord_c[i * npt_target + j] = *tmp;
            }
    }


    //   Step 1.2: Process the information of kernel function.
    H2P_kernel kernel_info = identify_kernel_info(krnl_name_in, krnl_dim, pts_dim);
    if (kernel_info.krnl_name == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "PyH2Pack presently does not support the specified kernel\n");
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);
        return NULL;
    }

    DTYPE *krnl_param = NULL;
    int krnl_param_len = 0;
    if (build_krnl_param(&kernel_info, pts_dim, kernel_param, &krnl_param, &krnl_param_len) != 0)
    {
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);
        return NULL;
    }
    (void) krnl_param_len;

    int nrow = krnl_dim * npt_target;
    int ncol = krnl_dim * npt_source; 

    DTYPE *K  = (DTYPE*) malloc_aligned(sizeof(DTYPE) * nrow * ncol, 64);
    if (K == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Allocate matrix storage failed!\n");
        free_aligned(target_coord_c);
        free_aligned(source_coord_c);   
        free(krnl_param);
        return NULL;
    }

    //  Construct the kernel matrix
    kernel_info.krnl_eval(
        target_coord_c, npt_target, npt_target, 
        source_coord_c, npt_source, npt_source, 
        krnl_param, K, ncol
    );

    //  Return the result
    npy_intp dim[] = {nrow, ncol};
    PyArrayObject *Kmat = (PyArrayObject *)PyArray_SimpleNew(2, dim, NPY_DOUBLE);

    for (int i = 0; i < nrow; i++)
        for (int j = 0; j < ncol; j++)    
            *(double*)PyArray_GETPTR2(Kmat, i, j) = K[i * ncol + j];

    free_aligned(source_coord_c);
    free_aligned(target_coord_c);
    free_aligned(K);
    free(krnl_param);
    return PyArray_Return(Kmat);
}
