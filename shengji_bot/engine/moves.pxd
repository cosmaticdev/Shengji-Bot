from libc.stdint cimport uint8_t, uint64_t

from shengji_bot.engine.game cimport Round
from shengji_bot.engine.rules cimport NCARD, Cache, Play, Trump, Unit

cdef enum:
    MAXC = 160


ctypedef struct Moves:
    int n
    Play p[MAXC]
    uint64_t h[MAXC]


cdef void unseen_cards(Round* R, int seat, int tier, uint8_t* out) noexcept nogil
cdef bint others_void(Round* R, int seat, int tier, int es) noexcept nogil
cdef void play_moves(Cache* cache, Round* R, int seat, int tier, Moves* M) noexcept nogil
