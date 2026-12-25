from libc.stdint cimport uint8_t

cdef extern from *:
    """
    #ifndef SHENGJI_REAL
    #define SHENGJI_REAL
    /* Half precision doubles the speed where the CPU computes in it natively. */
    #if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    typedef _Float16 real;
    #else
    typedef float real;
    #endif
    /* What weights are kept in. x86 rarely computes in half precision but widens it while
       loading, and weights half the size are worth that: reading them is what takes longest.
       Their rows are padded to whole vectors. */
    #if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)
    #define HALF_WEIGHTS
    typedef unsigned short stored;
    #define PADDED(h) (((h) + 15) & ~15)
    #else
    typedef real stored;
    #define PADDED(h) (h)
    #endif
    #endif
    """
    ctypedef float real
    ctypedef struct stored:     # opaque: only the C code in net.pyx looks inside
        pass
    int PADDED(int h) nogil


cdef enum:
    MAXL = 6            # layers
    MAXH = 1024         # hidden units
    HEADS = 3
    BATCH = 16          # rows finished together


# Fully connected ReLU network. w[l] is (inputs, PADDED(outputs)), row major. The HEADS outputs of
# a value network are the expected (win, levels, points) after an action.
ctypedef struct CNet:
    int nl
    int size[MAXL + 1]
    stored* w[MAXL]
    real* b[MAXL]


cdef void net_input(CNet* net, uint8_t* x, int offset, int n, const real* start,
                    real* acc) noexcept nogil
cdef void net_finish(CNet* net, real* acc, int n, float* out) noexcept nogil


cdef class Net:
    cdef CNet c
