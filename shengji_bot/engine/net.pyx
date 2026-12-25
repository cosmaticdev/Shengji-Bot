"""Small-network inference without the GIL.

The first layer is accumulated from the non-zero inputs only. Candidate plays
share a state, so its contribution is computed once per decision and each
candidate adds its own few features on top.
"""

import numpy as np

from libc.stdint cimport uint16_t
from libc.stdlib cimport calloc, free

from shengji_bot.engine.features cimport ONE

cdef enum:
    MAXX = 4096             # inputs
    CACHED = 128 * 1024     # weights up to this many bytes are used in one go
    PIECE = 128 * 1024      # and larger ones in pieces that stay in the L1 cache

cdef extern from *:
    """
    #include <string.h>
    #if defined(_MSC_VER) && !defined(__clang__)
    #define restrict __restrict
    #endif

    /* Vectors of the CPU's natural width, and how many running sums to keep in registers. */
    #if defined(__GNUC__) || defined(__clang__)
      #if defined(__AVX512F__)
        #define WIDTH 64
        #define SUMS 16
      #elif defined(__AVX__)
        #define WIDTH 32
        #define SUMS 4
      #elif defined(__aarch64__)
        #define WIDTH 16
        #define SUMS 16
      #endif
    #endif
    #ifdef WIDTH
    #define TILE (SUMS * (int)(WIDTH / sizeof(real)))
    typedef real vec __attribute__((vector_size(WIDTH)));
    typedef real loose __attribute__((vector_size(WIDTH), aligned(sizeof(real)), may_alias));
    #endif

    #ifdef HALF_WEIGHTS
    #include <immintrin.h>
      #ifdef __AVX512F__
        #define LANES_PER 16
        #define F32 __m512
        #define LOAD _mm512_loadu_ps
        #define STORE _mm512_storeu_ps
        #define SPLAT _mm512_set1_ps
        #define MUL _mm512_mul_ps
        #define ADD _mm512_add_ps
        #define MULADD _mm512_fmadd_ps
        #define WIDEN(p) _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p)))
        #define MANY(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7) \\
                         DO(8) DO(9) DO(10) DO(11) DO(12) DO(13) DO(14) DO(15)
        #define MANY_SUMS 16
      #else
        #define LANES_PER 8
        #define F32 __m256
        #define LOAD _mm256_loadu_ps
        #define STORE _mm256_storeu_ps
        #define SPLAT _mm256_set1_ps
        #define MUL _mm256_mul_ps
        #define ADD _mm256_add_ps
        #define MULADD _mm256_fmadd_ps
        #define WIDEN(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p)))
        #define MANY(DO) DO(0) DO(1) DO(2) DO(3)
        #define MANY_SUMS 4
      #endif
    #define ONCE(DO) DO(0)

    /* MSVC keeps arrays of vectors in memory, so every running sum is a variable. */
    #define BEGIN(j) F32 s##j = LOAD(start + from + j * LANES_PER);
    #define EIGHT(j) { \\
        const int at = from + j * LANES_PER; \\
        F32 t = MUL(v0, WIDEN(r[0] + at)); \\
        t = MULADD(v1, WIDEN(r[1] + at), t); t = MULADD(v2, WIDEN(r[2] + at), t); \\
        t = MULADD(v3, WIDEN(r[3] + at), t); t = MULADD(v4, WIDEN(r[4] + at), t); \\
        t = MULADD(v5, WIDEN(r[5] + at), t); t = MULADD(v6, WIDEN(r[6] + at), t); \\
        t = MULADD(v7, WIDEN(r[7] + at), t); \\
        s##j = ADD(s##j, t); }
    #define SINGLE(j) s##j = MULADD(p, WIDEN(row + j * LANES_PER), s##j);
    #define FINISH(j) STORE(y + from + j * LANES_PER, s##j);

    /* Columns from `from`, as many tiles of SUMS vectors as fit. Returns where it stopped. */
    #define TILES(NAME, SUMS, EACH) \\
    static int NAME(real* y, const real* start, const stored* const* rows, const real* v, \\
                    int n, int from, int h) { \\
        for (; from + SUMS * LANES_PER <= h; from += SUMS * LANES_PER) { \\
            int k = 0; \\
            EACH(BEGIN) \\
            for (; k + 8 <= n; k += 8) { \\
                const stored* const* r = rows + k; \\
                const F32 v0 = SPLAT(v[k]), v1 = SPLAT(v[k + 1]), v2 = SPLAT(v[k + 2]); \\
                const F32 v3 = SPLAT(v[k + 3]), v4 = SPLAT(v[k + 4]), v5 = SPLAT(v[k + 5]); \\
                const F32 v6 = SPLAT(v[k + 6]), v7 = SPLAT(v[k + 7]); \\
                EACH(EIGHT) \\
            } \\
            for (; k < n; k++) { \\
                const stored* row = rows[k] + from; \\
                const F32 p = SPLAT(v[k]); \\
                EACH(SINGLE) \\
            } \\
            EACH(FINISH) \\
        } \\
        return from; \\
    }
    TILES(wide_tiles, MANY_SUMS, MANY)
    TILES(single_tiles, 1, ONCE)

    /* y = start + sum of v[k] * rows[k]. */
    static void add_rows(real* y, const real* start, const stored* const* rows, const real* v,
                         int n, int h) {
        single_tiles(y, start, rows, v, n, wide_tiles(y, start, rows, v, n, 0, PADDED(h)),
                     PADDED(h));
    }

    static void store_weights(stored* to, const float* from, int n) {
        int i, j;
        for (i = 0; i < n; i += 8) {
            float eight[8] = {0};
            for (j = 0; j < 8 && i + j < n; j++) eight[j] = from[i + j];
            _mm_storeu_si128((__m128i*)(to + i), _mm256_cvtps_ph(_mm256_loadu_ps(eight), 0));
        }
    }
    #else

    static void store_weights(stored* to, const float* from, int n) {
        int i;
        for (i = 0; i < n; i++) to[i] = from[i];
    }

    /* y += sum of v[k] * rows[k] for columns from `from`. Eight rows at a time, so that y is
       loaded and stored less often. */
    static void rest(real* restrict y, const real* const* rows, const real* restrict v,
                     int n, int from, int h) {
        int k = 0, j;
        for (; k + 8 <= n; k += 8) {
            const real *a = rows[k], *b = rows[k + 1], *c = rows[k + 2], *d = rows[k + 3];
            const real *e = rows[k + 4], *f = rows[k + 5], *g = rows[k + 6], *i = rows[k + 7];
            const real p = v[k], q = v[k + 1], r = v[k + 2], s = v[k + 3];
            const real t = v[k + 4], u = v[k + 5], w = v[k + 6], x = v[k + 7];
            for (j = from; j < h; j++)
                y[j] += ((p * a[j] + q * b[j]) + (r * c[j] + s * d[j]))
                      + ((t * e[j] + u * f[j]) + (w * g[j] + x * i[j]));
        }
        for (; k < n; k++) {
            const real *a = rows[k];
            const real p = v[k];
            for (j = from; j < h; j++) y[j] += p * a[j];
        }
    }

    /* y = start + sum of v[k] * rows[k]. */
    static void add_rows(real* y, const real* start, const real* const* rows,
                         const real* restrict v, int n, int h) {
        int from = 0;
    #ifdef WIDTH
        int k, j;
        for (; from + TILE <= h; from += TILE) {
            const loose* in = (const loose*)(start + from);
            loose* out = (loose*)(y + from);
            vec sum[SUMS];
            for (j = 0; j < SUMS; j++) sum[j] = in[j];
            /* Adding eight rows up first rounds less than one long chain of additions. */
            for (k = 0; k + 8 <= n; k += 8) {
    #define ROW(i) const loose* r##i = (const loose*)(rows[k + i] + from); \\
                   const real v##i = v[k + i]
                ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5); ROW(6); ROW(7);
    #undef ROW
                #pragma GCC unroll 16
                for (j = 0; j < SUMS; j++) {
                    vec t = v0 * r0[j];
                    t += v1 * r1[j]; t += v2 * r2[j]; t += v3 * r3[j]; t += v4 * r4[j];
                    t += v5 * r5[j]; t += v6 * r6[j]; t += v7 * r7[j];
                    sum[j] += t;
                }
            }
            for (; k < n; k++) {
                const loose* row = (const loose*)(rows[k] + from);
                const real p = v[k];
                #pragma GCC unroll 16
                for (j = 0; j < SUMS; j++) sum[j] += p * row[j];
            }
            for (j = 0; j < SUMS; j++) out[j] = sum[j];
        }
    #endif
        if (from == h) return;
        if (y != start) memcpy(y + from, start + from, (h - from) * sizeof(real));
        rest(y, rows, v, n, from, h);
    }
    #endif  /* HALF_WEIGHTS */

    /* LANES[m] lists the bits set in m, COUNT[m] says how many there are. */
    static uint16_t LANES[256][8];
    static uint8_t COUNT[256];

    static void fill_tables(void) {
        int m, b;
        for (m = 0; m < 256; m++)
            for (b = 0; b < 8; b++)
                if (m >> b & 1) LANES[m][COUNT[m]++] = (uint16_t)b;
    }

    /* Append `at` + the places of the bytes in `word` that are 1 (the others are 0).
       Branch-free, because which units are on is unpredictable. */
    static inline int list_ones(uint64_t word, int at, uint16_t* index, int k) {
        const int m = (int)((word * 0x0102040810204080ULL) >> 56);
        int b;
        for (b = 0; b < 8; b++) index[k + b] = (uint16_t)(LANES[m][b] + at);
        return k + COUNT[m];
    }

    /* Places in [from, to) where x > 0. Needs room for 8 more. */
    static int list_active(const real* x, int from, int to, uint16_t* index) {
        int i = from, k = 0, b;
        for (; i + 8 <= to; i += 8) {
            uint8_t on[8];
            uint64_t word;
            for (b = 0; b < 8; b++) on[b] = x[i + b] > 0;
            memcpy(&word, on, 8);
            k = list_ones(word, i, index, k);
        }
        for (; i < to; i++) {
            index[k] = (uint16_t)i;
            k += x[i] > 0;
        }
        return k;
    }

    /* The same for bytes that are not zero, most of which are. */
    static int list_nonzero(const uint8_t* x, int n, uint16_t* index) {
        const uint64_t low = 0x7f7f7f7f7f7f7f7fULL;
        int i, k = 0;
        for (i = 0; i < n; i += 8) {
            uint64_t word = 0;
            if (i + 8 <= n) memcpy(&word, x + i, 8);
            else memcpy(&word, x + i, n - i);
            if (word == 0) continue;
            word = ((((word & low) + low) | word) & ~low) >> 7;
            k = list_ones(word, i, index, k);
        }
        return k;
    }
    """
    void add_rows(real* y, const real* start, const stored** rows, const real* v, int n,
                  int h) noexcept nogil
    void store_weights(stored* to, const float* source, int n) nogil
    void fill_tables()
    int list_active(const real* x, int start, int to, uint16_t* index) noexcept nogil
    int list_nonzero(const uint8_t* x, int n, uint16_t* index) noexcept nogil

fill_tables()


cdef void net_input(CNet* net, uint8_t* x, int offset, int n, const real* start,
                    real* acc) noexcept nogil:
    """acc = start + the first layer's sums for inputs `offset` to `offset` + n.

    `start` is NULL for the biases.
    """
    cdef uint16_t index[MAXX + 8]
    cdef const stored* rows[MAXX]
    cdef real v[MAXX]
    cdef const real* first = net.b[0]
    cdef int k, m = list_nonzero(x, n, index), h = net.size[1]
    if start != NULL:
        first = start
    for k in range(m):
        rows[k] = net.w[0] + <size_t>(offset + index[k]) * PADDED(h)
        v[k] = x[index[k]] * <float>(1.0 / ONE)
    add_rows(acc, first, rows, v, m, h)


cdef void net_finish(CNet* net, real* acc, int n, float* out) noexcept nogil:
    """Outputs from the first layer's sums for n <= BATCH rows of MAXH, together.

    Large weights are read piece by piece, each for all rows, to load them only once.
    """
    cdef real buf[2][BATCH][MAXH]
    cdef uint16_t index[MAXH + 8]
    cdef const stored* rows[MAXH]
    cdef real v[MAXH]
    cdef real* src
    cdef real* dst
    cdef int l, i, k, m, h, at, end, piece, inputs, active
    for l in range(1, net.nl):
        inputs = net.size[l]
        h = net.size[l + 1]
        piece = inputs
        if inputs * h * <int>sizeof(stored) > CACHED:
            piece = max(8, PIECE // (h * <int>sizeof(stored)))
        at = 0
        while at < inputs:
            end = min(inputs, at + piece)
            for m in range(n):
                src = acc + <size_t>m * MAXH if l == 1 else buf[~l & 1][m]
                dst = buf[l & 1][m]
                active = list_active(src, at, end, index)
                for k in range(active):
                    rows[k] = net.w[l] + <size_t>index[k] * PADDED(h)
                    v[k] = src[index[k]]
                add_rows(dst, net.b[l] if at == 0 else dst, rows, v, active, h)
            at = end
    l = net.nl
    h = net.size[l]
    for m in range(n):
        for i in range(h):
            out[m * h + i] = buf[~l & 1][m][i]


cdef class Net:
    """Weights copied from [(w, b), ...] with w shaped (inputs, outputs)."""

    def __cinit__(self, layers):
        cdef const float[:, ::1] w
        cdef const float[::1] b
        cdef int l
        cdef Py_ssize_t i, j, width
        if not 2 <= len(layers) <= MAXL:
            raise ValueError("unsupported number of layers")
        self.c.nl = len(layers)
        for l, (weight, bias) in enumerate(layers):
            weight = np.ascontiguousarray(weight, np.float32)
            w = weight
            b = np.ascontiguousarray(bias, np.float32)
            if w.shape[1] != b.shape[0] or w.shape[1] > MAXH or w.shape[0] > MAXX:
                raise ValueError("bad layer shape")
            if l and w.shape[0] != self.c.size[l]:
                raise ValueError("layers do not connect")
            self.c.size[l] = w.shape[0]
            self.c.size[l + 1] = w.shape[1]
            width = PADDED(<int>w.shape[1])
            self.c.w[l] = <stored*>calloc(w.shape[0] * width, sizeof(stored))
            self.c.b[l] = <real*>calloc(width, sizeof(real))
            if self.c.w[l] == NULL or self.c.b[l] == NULL:
                raise MemoryError
            for i in range(w.shape[0]):
                store_weights(self.c.w[l] + i * width, &w[i, 0], <int>w.shape[1])
            for j in range(w.shape[1]):
                self.c.b[l][j] = b[j]

    def __dealloc__(self):
        cdef int l
        for l in range(MAXL):
            free(self.c.w[l])
            free(self.c.b[l])

    @property
    def inputs(self):
        return self.c.size[0]

    @property
    def outputs(self):
        return self.c.size[self.c.nl]

    def __call__(self, const uint8_t[:, ::1] x):
        """Outputs for a batch of encoded inputs, shaped (batch, outputs)."""
        cdef real acc[MAXH]
        cdef int i
        if x.shape[1] != self.c.size[0]:
            raise ValueError("wrong input width")
        out = np.zeros((x.shape[0], self.outputs), np.float32)
        cdef float[:, ::1] o = out
        for i in range(x.shape[0]):
            net_input(&self.c, <uint8_t*>&x[i, 0], 0, x.shape[1], NULL, acc)
            net_finish(&self.c, acc, 1, &o[i, 0])
        return out
