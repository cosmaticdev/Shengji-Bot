from libc.stdint cimport uint8_t

cdef enum:
    MAXL = 6            # layers
    MAXH = 1024         # hidden units


# Fully connected ReLU network with one output. w[l] is (inputs, outputs), row major.
ctypedef struct CNet:
    int nl
    int size[MAXL + 1]
    float* w[MAXL]
    float* b[MAXL]


cdef void net_begin(CNet* net, float* acc) noexcept nogil
cdef void net_input(CNet* net, uint8_t* x, int offset, int n, float* acc) noexcept nogil
cdef float net_finish(CNet* net, float* acc) noexcept nogil


cdef class Net:
    cdef CNet c
