"""Small-network inference without the GIL.

The first layer is accumulated from the non-zero inputs only. Candidate plays
share a state, so its contribution is computed once per decision and each
candidate adds its own few features on top.
"""

import numpy as np

from libc.stdlib cimport calloc, free
from libc.string cimport memcpy

from shengji_bot.engine.features cimport ONE


cdef void net_begin(CNet* net, float* acc) noexcept nogil:
    memcpy(acc, net.b[0], net.size[1] * sizeof(float))


cdef void net_input(CNet* net, uint8_t* x, int offset, int n, float* acc) noexcept nogil:
    cdef int i, j, h = net.size[1]
    cdef float v
    cdef float* row
    for i in range(n):
        if x[i]:
            v = x[i]
            row = net.w[0] + <size_t>(offset + i) * h
            for j in range(h):
                acc[j] += v * row[j]


cdef float net_finish(CNet* net, float* acc) noexcept nogil:
    cdef float buf[2][MAXH]
    cdef float* src = acc
    cdef float* dst
    cdef float* row
    cdef float v
    cdef int l, i, j, h
    for l in range(1, net.nl):
        h = net.size[l + 1]
        dst = buf[l & 1]
        memcpy(dst, net.b[l], h * sizeof(float))
        for i in range(net.size[l]):
            v = src[i]
            if v > 0:
                row = net.w[l] + <size_t>i * h
                for j in range(h):
                    dst[j] += v * row[j]
        src = dst
    return src[0]


cdef class Net:
    """Weights copied from [(w, b), ...] with w shaped (inputs, outputs)."""

    def __cinit__(self, layers):
        cdef float[:, ::1] w
        cdef float[::1] b
        cdef int l
        if not 2 <= len(layers) <= MAXL:
            raise ValueError("unsupported number of layers")
        self.c.nl = len(layers)
        for l, (weight, bias) in enumerate(layers):
            weight = np.ascontiguousarray(weight, np.float32)
            if l == 0:
                weight = weight / np.float32(ONE)
            w = weight.copy()
            b = np.ascontiguousarray(bias, np.float32).copy()
            if w.shape[1] != b.shape[0] or w.shape[1] > MAXH:
                raise ValueError("bad layer shape")
            if l and w.shape[0] != self.c.size[l]:
                raise ValueError("layers do not connect")
            self.c.size[l] = w.shape[0]
            self.c.size[l + 1] = w.shape[1]
            self.c.w[l] = <float*>calloc(w.shape[0] * w.shape[1], sizeof(float))
            self.c.b[l] = <float*>calloc(w.shape[1], sizeof(float))
            if self.c.w[l] == NULL or self.c.b[l] == NULL:
                raise MemoryError
            memcpy(self.c.w[l], &w[0, 0], w.shape[0] * w.shape[1] * sizeof(float))
            memcpy(self.c.b[l], &b[0], w.shape[1] * sizeof(float))
        if self.c.size[self.c.nl] != 1:
            raise ValueError("the network must have one output")

    def __dealloc__(self):
        cdef int l
        for l in range(MAXL):
            free(self.c.w[l])
            free(self.c.b[l])

    @property
    def inputs(self):
        return self.c.size[0]

    def __call__(self, const uint8_t[:, ::1] x):
        """Outputs for a batch of encoded inputs."""
        cdef float acc[MAXH]
        cdef int i
        if x.shape[1] != self.c.size[0]:
            raise ValueError("wrong input width")
        out = np.zeros(x.shape[0], np.float32)
        cdef float[::1] o = out
        for i in range(x.shape[0]):
            net_begin(&self.c, acc)
            net_input(&self.c, <uint8_t*>&x[i, 0], 0, x.shape[1], acc)
            o[i] = net_finish(&self.c, acc)
        return out
