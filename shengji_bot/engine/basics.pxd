from libc.stdint cimport int64_t

from shengji_bot.engine.game cimport Round
from shengji_bot.engine.moves cimport MAXC, Moves

cdef enum:
    BASICS = 7          # rules, in the order of basics.RULES


# How far each candidate play strays from each rule: 0 if it does not.
ctypedef float Faults[MAXC][BASICS]


cdef bint find_faults(Round* R, int seat, int tier, Moves* M, Faults out) noexcept nogil
cdef void weigh_faults(Faults faults, int n, float* out) noexcept nogil
cdef void tally_faults(Faults faults, int n, int chosen, int64_t* tally) noexcept nogil
