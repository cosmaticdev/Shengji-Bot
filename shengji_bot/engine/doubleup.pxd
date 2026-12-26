from libc.stdint cimport uint8_t

from shengji_bot.engine.game cimport Bid, Round
from shengji_bot.engine.rules cimport NES, Play

cdef enum:
    STYLE = 64          # numbers that describe a way of playing


# What one player notices about the position, shared by all candidate plays.
ctypedef struct Facts:
    int seat, left              # cards left in hand
    int length[NES]             # and per suit
    int unseen[NES]             # cards of each suit that others may hold
    int top[NES]                # strength of the best of them, or -1
    int top_pair[NES]           # and of the best pair
    int best[NES]               # strength of the best card of all
    double foes_out[NES]        # opponents known to be out of the suit, on the scale of two
    double mates_out[NES]       # share of partners known to be
    int shown                   # strongest trump that an opponent has shown and not played
    bint attack, foe_next, mate_next    # who has still to play to this trick
    double end, urgency


cdef void look(Round* R, int seat, uint8_t* unseen, Facts* F) noexcept nogil
cdef float rate_lead(Round* R, Facts* F, uint8_t* unseen, Play* p, double* w) noexcept nogil
cdef float rate_follow(Round* R, Facts* F, Play* p, double* w) noexcept nogil
cdef float rate_bid(Round* R, int seat, Bid* b, double* w) noexcept nogil
cdef int pick_bury(Round* R, double* w) noexcept nogil
