from libc.stdint cimport int8_t, uint8_t, uint64_t

cdef enum:
    NCARD = 54
    SMALL_JOKER = 52
    BIG_JOKER = 53
    TRUMP = 4          # effective-suit index of the trump suit
    NES = 5            # number of effective suits
    RAINBOW = 5        # stands for the suit of a rainbow lead
    MAXD = 16          # decks
    MAXN = 16          # players
    MAXP = 64          # cards in one play
    MAXU = 32          # units in one play
    MAXI = 18          # distinct cards in one effective suit
    MAXT = 16          # longest tractor


# Trick rules that the online game lets players change; zeros are the usual ones.
ctypedef struct Policy:
    int8_t protect          # which formats a follower has to match, see PROTECT_*
    int8_t throw_win        # 0: every unit must win, 1: the highest card, 2: the longest units
    int8_t width, length    # smallest tractor, relative to two pairs
    int8_t bombs            # 1: four or more identical cards in any suit, 2: following suit
    int8_t rainbow          # fewest cards of one rank over four suits to lead, 0: not allowed


cdef enum:
    PROTECT_LONGER = 1      # a triple need not be split for a pair, and so on
    PROTECT_TRACTORS = 2    # only tractors draw tractors
    PROTECT_BOTH = 3
    PROTECT_ALL = 4         # following suit is enough


ctypedef struct Trump:
    Policy P
    int rank                    # 0 (two) .. 12 (ace)
    int suit                    # 0..3, or -1 for no-trump
    int8_t es[NCARD]            # effective suit of each card
    int8_t pos[NCARD]           # strength of each card within its effective suit
    uint8_t order_all[NCARD]    # place of each card in the reference's order of all cards
    int8_t idx[NCARD]           # index of each card in order[es]
    int8_t n[NES]               # number of distinct cards per effective suit
    int8_t order[NES][MAXI]     # cards, weakest first
    int8_t opos[NES][MAXI]      # strengths, parallel to order
    int8_t nsucc[NES][MAXI]
    int8_t succ[NES][MAXI][3]   # indices that extend a tractor upwards


# `w` copies of each of `len` consecutive cards; len == 1 is a single, pair, triple...
ctypedef struct Unit:
    uint8_t w
    uint8_t len
    uint8_t c[MAXT]


ctypedef struct Format:
    int suit
    int size
    int nu
    Unit u[MAXU]


ctypedef struct Play:
    uint8_t n
    uint8_t c[MAXP]


# One step of the "match the format as best you can" ladder.
ctypedef struct Req:
    uint8_t nadj
    uint8_t alen[8]
    uint8_t aw[8][MAXT]
    uint8_t nt[MAXD + 1]        # nt[w]: identical groups of w cards that must be shown
    uint8_t flat[MAXD + 1]      # the same with chains taken apart
    int next                    # first later step whose `flat` differs


ctypedef struct ReqList:
    int n
    Req* r


cdef enum:
    CACHE_SIZE = 4096


# Private to one thread, so look-ups need neither a lock nor the GIL.
ctypedef struct Cache:
    uint64_t key[CACHE_SIZE]
    ReqList* val[CACHE_SIZE]
    int used
    int steps


cdef Cache* cache_new() noexcept nogil
cdef void cache_free(Cache* c) noexcept nogil
cdef void trump_init(Trump* T, int rank, int suit, Policy* P) noexcept nogil
cdef void play_counts(Play* p, uint8_t* out) noexcept nogil
cdef int decompose(Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil
cdef int format_from_play(Trump* T, Play* p, Format* f) noexcept nogil
cdef ReqList* requirements(Cache* cache, Trump* T, Format* f) noexcept nogil
cdef bint can_match(Trump* T, int es, int8_t* cnt, Req* r) noexcept nogil
cdef Req* binding_req(Cache* cache, Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil
cdef Req* whole_req(Cache* cache, Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil
cdef bint is_legal_follow(Cache* cache, Trump* T, uint8_t* hand, Format* f, Play* p) noexcept nogil
cdef bint is_legal_lead(Trump* T, uint8_t* hand, Play* p) noexcept nogil
cdef bint is_bomb(Trump* T, Play* p) noexcept nogil
cdef bint rainbow_fits(uint8_t* cards, Format* f) noexcept nogil
cdef void set_winner(Format* f, Play* p, Format* win) noexcept nogil
cdef bint beats(Trump* T, Format* f, Format* win, Play* p, Format* out) noexcept nogil
cdef bint unit_beatable(Trump* T, int es, int8_t* cnt, Unit* u) noexcept nogil
cdef int beatable(Trump* T, uint8_t* cards, Format* f) noexcept nogil
cdef list readings(Trump* T, Play* p)
cdef int reading_format(Trump* T, Play* p, units, Format* f) except -1


# Called too often to be worth a function call from other modules.
cdef inline int card_points(int c) noexcept nogil:
    cdef int r
    if c >= SMALL_JOKER:
        return 0
    r = c % 13
    if r == 3:
        return 5
    return 10 if (r == 8 or r == 11) else 0


cdef inline int suit_counts(Trump* T, uint8_t* hand, int es, int8_t* cnt) noexcept nogil:
    cdef int i, total = 0
    for i in range(T.n[es]):
        cnt[i] = hand[T.order[es][i]]
        total += cnt[i]
    return total
