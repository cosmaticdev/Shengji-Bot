from libc.stdint cimport uint8_t

from shengji_bot.engine.game cimport Bid, Round
from shengji_bot.engine.rules cimport NCARD, NES, Play

cdef enum:
    ONE = 100           # features are bytes; this one stands for 1.0
    SLOTS = 58          # cards after relabelling suits (see View)
    MEMORY = 5          # other players whose cards tier 5 remembers one by one
    # Blocks were added at the end of each of these three as more rules were supported. Models
    # from before that have zeros there, see shengji_bot/model.py. What format 5 added is zero
    # at 4-8 players with 2-4 decks unless one of the rules that came with it is in use.
    PLAY_STATE_3 = 1352
    PLAY_ACTION_3 = 204
    SETUP_DIM_3 = 433
    PLAY_STATE_4 = PLAY_STATE_3 + 16 + 2 * SLOTS
    PLAY_ACTION_4 = PLAY_ACTION_3 + SLOTS
    SETUP_DIM_4 = SETUP_DIM_3 + 24 + SLOTS
    TABLE = 56          # features about the table and its rules
    FAR = 16            # about players further than seven seats away
    PLAY_STATE = PLAY_STATE_4 + TABLE + FAR + 3 * SLOTS
    PLAY_ACTION = PLAY_ACTION_4 + 8
    SETUP_DIM = SETUP_DIM_4 + TABLE + 8 + 2 * SLOTS
    NEAR = 8            # seats from here on are only summarised
    HOLDERS = MEMORY + 1        # the next players, then the kitty
    BELIEF = SLOTS * HOLDERS


# Suits as one player sees them: trump first, then plain suits longest first.
# Strategically identical positions therefore look identical to the network.
ctypedef struct View:
    uint8_t slot[NCARD]
    uint8_t suit[NES]       # effective suit -> column


# Per-decision facts shared by all candidate plays.
ctypedef struct Context:
    View V
    uint8_t unseen[NCARD]
    uint8_t free_suit[NES]


cdef void encode_state(Round* R, int seat, int tier, Context* C, uint8_t* x) noexcept nogil
cdef void encode_play(Round* R, int seat, Context* C, Play* p, uint8_t* x) noexcept nogil
cdef void encode_holders(Round* R, int seat, View* V, uint8_t* x) noexcept nogil
cdef void encode_bid(Round* R, int seat, Bid* b, uint8_t* x) noexcept nogil
cdef void encode_bury(Round* R, int card, uint8_t* x) noexcept nogil
cdef void encode_call(Round* R, int card, int skip, uint8_t* x) noexcept nogil
