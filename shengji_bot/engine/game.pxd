from libc.stdint cimport int8_t, int16_t, uint8_t, uint64_t

from shengji_bot.engine.rules cimport MAXN, NCARD, NES, Cache, Format, Play, Trump

cdef enum:
    DRAW = 0
    BURY = 1
    CALL = 2        # naming friend cards
    PLAY = 3
    DONE = 4
    MAXDECK = 216
    MAXF = 3        # friends
    MAXB = 24       # bid options


ctypedef struct Rng:
    uint64_t s


ctypedef struct Bid:
    int8_t seat     # -1 when nobody has bid
    int8_t card
    int8_t count


# House rules, in the order of HouseRules in shengji_bot/house.py. Zeros are the defaults.
cdef enum:
    HOUSE = 13

ctypedef struct House:
    int8_t friends, kitty, power, throw_penalty, bonus, uncapped, single_join, first_bidder
    int8_t bidding, joker_bids, reinforce, kitty_bid, friend_cards


# One round, from the first draw to the score. Plain data, so search can copy it.
ctypedef struct Round:
    House H
    int8_t n, d, ff, phase
    int8_t rank             # 13: the no-trump rank after ace, where no card has the rank
    int8_t landlord         # -1 until the first bid of a new match settles it
    int8_t open_seat        # whether the bid winner becomes landlord
    int8_t turn
    int8_t starter          # draws first
    int16_t ncards, drawn, ksize, buried
    uint8_t deck[MAXDECK]   # the kitty is the tail
    Trump T
    Bid bid
    int8_t bid_no           # number of bids so far
    int8_t first_bid        # seat of the first bid, or -1
    int8_t bade[MAXN]       # the card each seat bid last, or -1
    int8_t bade_n[MAXN]     # and how many of it
    int8_t asked[MAXN]      # bid_no when each seat last chose, or -1
    int8_t redeals          # opening deals on which nobody bid
    int8_t closing          # consecutive seats that passed after the last card

    uint8_t hand[MAXN][NCARD]
    int16_t hn[MAXN]
    uint8_t kitty[NCARD]

    # Public knowledge accumulated during the round.
    uint8_t seen[NCARD]             # cards played
    uint8_t by[MAXN][NCARD]         # and who played them
    uint8_t known[MAXN][NCARD]      # shown (bids, failed throws) and not yet played
    int8_t voids[MAXN][NES]
    int8_t nopair[MAXN][NES]

    int8_t team[MAXN]       # 1 defending, 0 attacking, -1 not revealed yet
    int8_t nf, called
    int8_t fcard[MAXF]
    int8_t fskip[MAXF]
    int8_t fseat[MAXF]
    int16_t pts[MAXN]
    int16_t fines[MAXN]     # points lost by failed throws

    int8_t leader, played, winner
    int16_t tpts            # points on the table
    int16_t tricks
    Format lead, win
    Play plays[MAXN]
    int8_t thrown           # cards taken back from a failed throw in this trick

    int att                 # attackers' final points
    int bonus               # part of att that came from the kitty
    int8_t delta            # levels gained by the defenders (negative: attackers)
    int8_t defended


cdef uint64_t rnd(Rng* g) noexcept nogil
cdef int rnd_below(Rng* g, int n) noexcept nogil
cdef double rnd_unit(Rng* g) noexcept nogil

cdef int kitty_size(int n, int d) noexcept nogil
cdef int friends(int n) noexcept nogil
cdef void round_init(Round* R, House* H, int n, int d, int ff, int rank, int landlord,
                     Rng* g) noexcept nogil
cdef void round_draw(Round* R, Rng* g) noexcept nogil
cdef int bid_options(Round* R, int seat, Bid* out) noexcept nogil
cdef void apply_bid(Round* R, Bid* b, Rng* g) noexcept nogil
cdef void apply_bury(Round* R, int card) noexcept nogil
cdef bint call_ok(Round* R, int card, int skip) noexcept nogil
cdef void apply_call(Round* R, int card, int skip) noexcept nogil
cdef void apply_play(Round* R, Play* p) noexcept nogil
cdef int attack_points(Round* R) noexcept nogil
cdef int level_delta(int points, int decks, bint uncapped) noexcept nogil


cdef int read_house(House* H, row, int players, int decks, bint ff) except -1


cdef class Table:
    cdef Round R
    cdef Rng g
    cdef Cache* cache
    cdef list _log
    cdef int _seat(self, int seat) except -1
    cdef int _need(self, int phase) except -1
    cdef int _play(self, cards, Play* p) except -1
