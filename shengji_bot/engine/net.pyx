"""Small-network inference without the GIL.

The first layer is accumulated from the non-zero inputs only. Candidate plays
share a state, so its contribution is computed once per decision and each
candidate adds its own few features on top.
"""

import numpy as np

from libc.stdint cimport uint64_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy

from shengji_bot.engine.features cimport ONE

cdef enum:
    BLOCK = 64          # inputs gathered before adding their rows

cdef extern from *:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
    #define restrict __restrict
    #endif
    /* y += sum of v[k] * rows[k]. Eight rows at a time, so that y is loaded and stored once
       per eight multiplications: memory traffic, not arithmetic, limits this loop. */
    static void add_rows(real* restrict y, const real* const* rows, const real* v,
                         int n, int h) {
        int k = 0, j;
        for (; k + 8 <= n; k += 8) {
            const real *a = rows[k], *b = rows[k + 1], *c = rows[k + 2], *d = rows[k + 3];
            const real *e = rows[k + 4], *f = rows[k + 5], *g = rows[k + 6], *i = rows[k + 7];
            const real p = v[k], q = v[k + 1], r = v[k + 2], s = v[k + 3];
            const real t = v[k + 4], u = v[k + 5], w = v[k + 6], x = v[k + 7];
            for (j = 0; j < h; j++)
                y[j] += ((p * a[j] + q * b[j]) + (r * c[j] + s * d[j]))
                      + ((t * e[j] + u * f[j]) + (w * g[j] + x * i[j]));
        }
        for (; k < n; k++) {
            const real *a = rows[k];
            const real p = v[k];
            for (j = 0; j < h; j++) y[j] += p * a[j];
        }
    }
    """
    void add_rows(real* y, const real** rows, const real* v, int n, int h) noexcept nogil


cdef void net_begin(CNet* net, real* acc) noexcept nogil:
    memcpy(acc, net.b[0], net.size[1] * sizeof(real))


cdef void net_input(CNet* net, uint8_t* x, int offset, int n, real* acc) noexcept nogil:
    cdef const real* rows[BLOCK + 8]
    cdef real v[BLOCK + 8]
    cdef uint64_t word
    cdef int i, j, k = 0, h = net.size[1]
    for i in range(0, n, 8):
        word = 0
        memcpy(&word, x + i, min(8, n - i))
        if word == 0:  # most features are
            continue
        for j in range(i, min(n, i + 8)):
            rows[k] = net.w[0] + <size_t>(offset + j) * h
            v[k] = x[j] * <float>(1.0 / ONE)
            k += x[j] != 0
        if k >= BLOCK:
            add_rows(acc, rows, v, k, h)
            k = 0
    add_rows(acc, rows, v, k, h)


cdef void net_finish(CNet* net, real* acc, float* out) noexcept nogil:
    cdef real buf[2][MAXH]
    cdef const real* rows[MAXH]
    cdef real v[MAXH]
    cdef real* src = acc
    cdef real* dst
    cdef int l, i, k, h
    for l in range(1, net.nl):
        h = net.size[l + 1]
        dst = buf[l & 1]
        memcpy(dst, net.b[l], h * sizeof(real))
        k = 0
        for i in range(net.size[l]):  # no branch: which units are on is unpredictable
            rows[k] = net.w[l] + <size_t>i * h
            v[k] = src[i]
            k += src[i] > 0
        add_rows(dst, rows, v, k, h)
        src = dst
    for i in range(HEADS):
        out[i] = src[i]


cdef class Net:
    """Weights copied from [(w, b), ...] with w shaped (inputs, outputs)."""

    def __cinit__(self, layers):
        cdef const float[:, ::1] w
        cdef const float[::1] b
        cdef int l
        cdef Py_ssize_t i, j
        if not 2 <= len(layers) <= MAXL:
            raise ValueError("unsupported number of layers")
        self.c.nl = len(layers)
        for l, (weight, bias) in enumerate(layers):
            weight = np.ascontiguousarray(weight, np.float32)
            w = weight
            b = np.ascontiguousarray(bias, np.float32)
            if w.shape[1] != b.shape[0] or w.shape[1] > MAXH:
                raise ValueError("bad layer shape")
            if l and w.shape[0] != self.c.size[l]:
                raise ValueError("layers do not connect")
            self.c.size[l] = w.shape[0]
            self.c.size[l + 1] = w.shape[1]
            self.c.w[l] = <real*>calloc(w.shape[0] * w.shape[1], sizeof(real))
            self.c.b[l] = <real*>calloc(w.shape[1], sizeof(real))
            if self.c.w[l] == NULL or self.c.b[l] == NULL:
                raise MemoryError
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    self.c.w[l][i * w.shape[1] + j] = w[i, j]
            for j in range(w.shape[1]):
                self.c.b[l][j] = b[j]
        if self.c.size[self.c.nl] != HEADS:
            raise ValueError(f"the network must have {HEADS} outputs")

    def __dealloc__(self):
        cdef int l
        for l in range(MAXL):
            free(self.c.w[l])
            free(self.c.b[l])

    @property
    def inputs(self):
        return self.c.size[0]

    def __call__(self, const uint8_t[:, ::1] x):
        """Outputs for a batch of encoded inputs, shaped (batch, 3)."""
        cdef real acc[MAXH]
        cdef int i
        if x.shape[1] != self.c.size[0]:
            raise ValueError("wrong input width")
        out = np.zeros((x.shape[0], HEADS), np.float32)
        cdef float[:, ::1] o = out
        for i in range(x.shape[0]):
            net_begin(&self.c, acc)
            net_input(&self.c, <uint8_t*>&x[i, 0], 0, x.shape[1], acc)
            net_finish(&self.c, acc, &o[i, 0])
        return out
