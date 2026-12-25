"""Policies, look-ahead search and multi-threaded self-play.

An agent scores every candidate action with a value network and takes the best.
With `worlds` > 0 it then double-checks its favourite plays: it deals the unseen
cards at random in ways that fit everything known about the other hands, plays each
deal to the end, and averages. The other hands are never looked at.
"""

import secrets

import numpy as np

from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memset

from shengji_bot.engine.features cimport (
    PLAY_ACTION,
    PLAY_STATE,
    SETUP_DIM,
    Context,
    encode_bid,
    encode_bury,
    encode_call,
    encode_play,
    encode_state,
)
from shengji_bot.engine.game cimport (
    BURY,
    CALL,
    DONE,
    DRAW,
    MAXB,
    PLAY,
    Bid,
    Rng,
    Round,
    Table,
    apply_bid,
    apply_bury,
    apply_call,
    apply_play,
    bid_options,
    call_ok,
    rnd,
    rnd_below,
    rnd_unit,
    round_draw,
    round_init,
)
from shengji_bot.engine.moves cimport MAXC, Moves, play_moves, unseen_cards
from shengji_bot.engine.net cimport MAXH, CNet, Net, net_begin, net_finish, net_input
from shengji_bot.engine.rules cimport (
    MAXN,
    NCARD,
    NES,
    SMALL_JOKER,
    TRUMP,
    Cache,
    Format,
    Play,
    beats,
    cache_free,
    cache_new,
    card_points,
    format_from_play,
    suit_counts,
    unit_beatable,
)

cdef enum:
    NET = 0
    RANDOM = 1
    RULES = 2
    PLAY_DIM = PLAY_STATE + PLAY_ACTION
    MAXO = 64           # options in one bidding, burying or calling decision
    DEALT = 255


ctypedef struct CAgent:
    int kind
    int tier
    CNet* play
    CNet* setup
    float eps           # chance of a random action
    float goal[3]       # weights of (win, levels, points) in the value being learnt
    int worlds          # sampled deals per decision, 0 for no search
    int width           # plays compared by search
    int slot            # which learner gets this agent's decisions, or -1


ctypedef struct Scratch:
    Cache* cache
    Moves M
    Context C
    float q[MAXC]
    float base[MAXH]
    uint8_t state[PLAY_STATE]
    uint8_t action[MAXC][PLAY_ACTION]
    uint8_t setup[MAXO][SETUP_DIM]


# Decisions of one kind, waiting for the round's outcome.
ctypedef struct Tape:
    uint8_t* x
    float* y            # outcome (win, levels, points)
    int16_t* slot
    int8_t* seat
    int dim, n, cap


cdef Scratch* _scratch() noexcept nogil:
    cdef Scratch* S = <Scratch*>malloc(sizeof(Scratch))
    if S != NULL:
        S.cache = cache_new()
        if S.cache == NULL:
            free(S)
            return NULL
    return S


cdef void _scratch_free(Scratch* S) noexcept nogil:
    if S != NULL:
        cache_free(S.cache)
        free(S)


# ---------------------------------------------------------------------------- outcome

cdef void outcome(Round* R, int seat, float* out) noexcept nogil:
    """(win, levels, points) for one seat, each within [-1, 1]."""
    cdef float side = 1 if R.team[seat] == 1 else -1
    cdef float half = 40 * R.d
    out[0] = side if R.defended else -side
    out[1] = side * R.delta / 3
    out[2] = side * max(-1.0, (half - R.att) / half)


cdef inline float _value(CAgent* A, float* o) noexcept nogil:
    return A.goal[0] * o[0] + A.goal[1] * o[1] + A.goal[2] * o[2]


# ---------------------------------------------------------------- rule-based baseline

cdef float _rule_play(Round* R, int seat, Context* C, Play* p) noexcept nogil:
    cdef Format f, out
    cdef int8_t cnt[18]
    cdef int i, c, pts = 0, trumps = 0, high = 0, big = 1, friend
    cdef float split = 0
    cdef bint safe = True, win
    for i in range(p.n):
        c = p.c[i]
        pts += card_points(c)
        trumps += R.T.es[c] == TRUMP
        high += R.T.pos[c]
        if R.hand[seat][c] > 1 and p.n == 1:
            split += 4
    if R.played == 0:
        format_from_play(&R.T, p, &f)
        suit_counts(&R.T, C.unseen, f.suit, cnt)
        for i in range(f.nu):
            big = max(big, f.u[i].w * f.u[i].len)
            if unit_beatable(&R.T, f.suit, cnt, &f.u[i]):
                safe = False
        if safe:
            return 40 + 6 * p.n + pts - 8 * (trumps > 0)
        return 5 * big - 1.5 * pts - 0.3 * high - 3 * (trumps > 0) - split
    friend = R.team[seat] >= 0 and R.team[R.winner] == R.team[seat]
    win = beats(&R.T, &R.lead, &R.win, p, &out)
    if win and not friend:
        suit_counts(&R.T, C.unseen, out.suit, cnt)
        for i in range(out.nu):
            if unit_beatable(&R.T, out.suit, cnt, &out.u[i]):
                safe = False
        if safe or R.played == R.n - 1:
            return 10 + R.tpts + pts - 0.2 * high - 2 * trumps
        return 3 + 0.5 * R.tpts - pts - 0.2 * high - 2 * trumps
    if friend and (R.played == R.n - 1 or R.win.suit == TRUMP):
        return pts - 0.3 * high - 6 * trumps * (R.lead.suit != TRUMP) - split
    return -2 * pts - 0.3 * high - 6 * trumps * (R.lead.suit != TRUMP) - split


cdef float _rule_bid(Round* R, int seat, Bid* b) noexcept nogil:
    cdef int c, trumps = 0, s
    if b.count == 0:
        return 0
    s = -1 if b.card >= SMALL_JOKER else b.card // 13
    for c in range(NCARD):
        if c >= SMALL_JOKER or c % 13 == R.rank or c // 13 == s:
            trumps += R.hand[seat][c]
    if s < 0:
        return trumps - 0.3 * R.hn[seat]
    return trumps - 0.38 * R.hn[seat] - 1


cdef float _rule_bury(Round* R, int c) noexcept nogil:
    cdef int8_t cnt[18]
    cdef int es = R.T.es[c]
    if es == TRUMP:
        return -100 - R.T.pos[c]
    return (-R.T.pos[c] - 2 * card_points(c) - 5 * (R.hand[R.landlord][c] > 1)
            - 1.5 * suit_counts(&R.T, R.hand[R.landlord], es, cnt))


cdef float _rule_call(Round* R, int c, int skip) noexcept nogil:
    # A high card the landlord does not hold, first copy.
    return c % 13 - 20 * R.hand[R.landlord][c] - 3 * skip


# -------------------------------------------------------------------------- decisions

cdef void _tape_add(Tape* t, uint8_t* a, int na, uint8_t* b, int nb, int slot,
                    int seat) noexcept nogil:
    cdef uint8_t* x
    if t.n == t.cap:
        return
    x = t.x + <size_t>t.n * t.dim
    memcpy(x, a, na)
    if nb:
        memcpy(x + na, b, nb)
    t.slot[t.n] = slot
    t.seat[t.n] = seat
    t.n += 1


cdef int _argmax(float* q, int n, Rng* g) noexcept nogil:
    cdef int i, best = 0
    for i in range(1, n):
        if q[i] > q[best]:
            best = i
    return best


cdef float _run(CNet* net, uint8_t* x, int n) noexcept nogil:
    cdef float acc[MAXH]
    net_begin(net, acc)
    net_input(net, x, 0, n, acc)
    return net_finish(net, acc)


cdef void score_plays(Scratch* S, Round* R, CAgent* A, Rng* g) noexcept nogil:
    """List candidate plays in S.M and score them in S.q."""
    cdef int i, seat = R.turn, h
    cdef float acc[MAXH]
    play_moves(S.cache, R, seat, A.tier, &S.M)
    if S.M.n == 1:
        S.q[0] = 0
        return
    if A.kind == RANDOM:
        for i in range(S.M.n):
            S.q[i] = rnd_unit(g)
        return
    encode_state(R, seat, A.tier, &S.C, S.state)
    if A.kind == RULES:
        for i in range(S.M.n):
            S.q[i] = _rule_play(R, seat, &S.C, &S.M.p[i])
        return
    h = A.play.size[1]
    net_begin(A.play, S.base)
    net_input(A.play, S.state, 0, PLAY_STATE, S.base)
    for i in range(S.M.n):
        encode_play(R, seat, &S.C, &S.M.p[i], S.action[i])
        memcpy(acc, S.base, h * sizeof(float))
        net_input(A.play, S.action[i], PLAY_STATE, PLAY_ACTION, acc)
        S.q[i] = net_finish(A.play, acc)


cdef int choose_play(Scratch* S, Scratch* S2, Round* R, CAgent* A, Rng* g,
                     Tape* tape) noexcept nogil:
    cdef int k
    score_plays(S, R, A, g)
    if S.M.n == 1:
        return 0
    if A.eps > 0 and rnd_unit(g) < A.eps:
        k = rnd_below(g, S.M.n)
    else:
        if A.worlds > 0:
            search(S, S2, R, A, g)
        k = _argmax(S.q, S.M.n, g)
    if tape != NULL and A.slot >= 0:
        _tape_add(tape, S.state, PLAY_STATE, S.action[k], PLAY_ACTION, A.slot, R.turn)
    return k


cdef int _pick_setup(Scratch* S, int n, CAgent* A, Rng* g, Tape* tape,
                     int seat) noexcept nogil:
    """Choose among n encoded set-up options (S.q is already set for rule-based agents)."""
    cdef int i, k
    if n == 1:
        return 0
    if A.kind == NET:
        for i in range(n):
            S.q[i] = _run(A.setup, S.setup[i], SETUP_DIM)
    elif A.kind == RANDOM:
        for i in range(n):
            S.q[i] = rnd_unit(g)
    if A.eps > 0 and rnd_unit(g) < A.eps:
        k = rnd_below(g, n)
    else:
        k = _argmax(S.q, n, g)
    if tape != NULL and A.slot >= 0:
        _tape_add(tape, S.setup[k], SETUP_DIM, NULL, 0, A.slot, seat)
    return k


cdef void choose_bid(Scratch* S, Round* R, CAgent* A, Rng* g, Tape* tape, Bid* out) noexcept nogil:
    cdef Bid opts[MAXB + 1]
    cdef int i, n
    opts[0].seat = R.turn
    opts[0].card = 0
    opts[0].count = 0
    n = 1 + bid_options(R, R.turn, &opts[1])
    for i in range(n):
        if A.kind == NET:
            encode_bid(R, R.turn, &opts[i], S.setup[i])
        else:
            S.q[i] = _rule_bid(R, R.turn, &opts[i])
    out[0] = opts[_pick_setup(S, n, A, g, tape, R.turn)]


cdef int choose_bury(Scratch* S, Round* R, CAgent* A, Rng* g, Tape* tape) noexcept nogil:
    cdef int c, n = 0
    cdef uint8_t opts[NCARD]
    for c in range(NCARD):
        if R.hand[R.landlord][c]:
            opts[n] = c
            if A.kind == NET:
                encode_bury(R, c, S.setup[n])
            else:
                S.q[n] = _rule_bury(R, c)
            n += 1
    return opts[_pick_setup(S, n, A, g, tape, R.landlord)]


cdef void choose_call(Scratch* S, Round* R, CAgent* A, Rng* g, Tape* tape, int* card,
                      int* skip) noexcept nogil:
    """Friends are named by one of the two highest plain ranks."""
    cdef int s, c, k, n = 0, r = 13, found = 0
    cdef uint8_t oc[MAXO]
    cdef uint8_t ok[MAXO]
    while found < 2:
        r -= 1
        if r == R.rank:
            continue
        found += 1
        for s in range(4):
            c = s * 13 + r
            for k in range(R.d):
                if call_ok(R, c, k):
                    oc[n] = c
                    ok[n] = k
                    if A.kind == NET:
                        encode_call(R, c, k, S.setup[n])
                    else:
                        S.q[n] = _rule_call(R, c, k)
                    n += 1
    k = _pick_setup(S, n, A, g, tape, R.landlord)
    card[0] = oc[k]
    skip[0] = ok[k]


# ----------------------------------------------------------------------------- search

cdef inline double _bury_odds(Round* R, int c) noexcept nogil:
    return 0.02 if R.T.es[c] == TRUMP else 0.3 if card_points(c) else 1.0


cdef bint _deal_world(Round* R, int me, Rng* g, bint strict, Round* W) noexcept nogil:
    """Copy R into W with the unseen cards dealt at random.

    Respects hand sizes, shown cards and, if strict, suits and pairs that players have
    run out of. Reads nothing hidden: not the other hands, nor the kitty unless `me`
    buried it. Seat R.n stands for the kitty.
    """
    cdef uint8_t left[NCARD]
    cdef uint8_t cards[256]
    cdef uint8_t tight[256]
    cdef int cap[MAXN + 1]
    cdef double w[MAXN + 1]
    cdef double total, roll
    cdef int s, c, i, j, k, n = 0, es, holders = R.n
    cdef uint8_t t
    W[0] = R[0]
    memset(W.deck, 0, sizeof(W.deck))
    unseen_cards(R, me, 4, left)
    for s in range(R.n):
        if s != me:
            memset(W.hand[s], 0, NCARD)
            cap[s] = R.hn[s]
    cap[me] = 0
    if me != R.landlord:
        memset(W.kitty, 0, NCARD)
        cap[R.n] = R.ksize
        holders += 1
    for s in range(R.n):
        if s == me:
            continue
        for c in range(NCARD):
            k = min(R.known[s][c], min(left[c], cap[s]))
            W.hand[s][c] += k
            left[c] -= k
            cap[s] -= k
    for c in range(NCARD):
        k = 0
        for s in range(holders):
            if s != me and (s == R.n or not R.voids[s][R.T.es[c]]):
                k += 1
        for i in range(left[c]):
            cards[n] = c
            tight[n] = k
            n += 1
    for i in range(n - 1, 0, -1):
        j = rnd_below(g, i + 1)
        t = cards[i]
        cards[i] = cards[j]
        cards[j] = t
        t = tight[i]
        tight[i] = tight[j]
        tight[j] = t
    # The kitty first. Dealt like another hand it would soak up trumps late in the
    # round, but landlords rarely bury trumps and avoid burying points.
    if me != R.landlord:
        for i in range(n):
            if strict and tight[i] == 1:  # nobody else can hold this card
                if cap[R.n] == 0:
                    return False
                W.kitty[cards[i]] += 1
                cap[R.n] -= 1
                tight[i] = DEALT
        while cap[R.n]:
            total = 0
            for i in range(n):
                if tight[i] != DEALT:
                    total += _bury_odds(R, cards[i])
            roll = rnd_unit(g) * total
            j = -1
            for i in range(n):
                if tight[i] == DEALT:
                    continue
                j = i
                roll -= _bury_odds(R, cards[i])
                if roll < 0:
                    break
            if j < 0:
                return False
            W.kitty[cards[j]] += 1
            cap[R.n] -= 1
            tight[j] = DEALT
    # Then the hands, cards with the fewest possible holders first.
    for k in range(MAXN + 2):
        for i in range(n):
            if tight[i] != k:
                continue
            c = cards[i]
            es = R.T.es[c]
            total = 0
            for s in range(R.n):
                w[s] = cap[s]
                if strict and (R.voids[s][es] or (R.nopair[s][es] and W.hand[s][c])):
                    w[s] = 0
                total += w[s]
            if total <= 0:
                if strict:
                    return False
                continue
            roll = rnd_unit(g) * total
            for s in range(R.n):
                if w[s] <= 0:
                    continue
                j = s
                roll -= w[s]
                if roll < 0:
                    break
            cap[j] -= 1
            W.hand[j][c] += 1
    return True


cdef void search(Scratch* S, Scratch* S2, Round* R, CAgent* A, Rng* g) noexcept nogil:
    """Refine S.q for the most promising plays by playing out sampled deals."""
    cdef int order[MAXC]
    cdef double total[MAXC]
    cdef Round W, base
    cdef CAgent P = A[0]
    cdef float o[3]
    cdef int i, j, k, w, t, me = R.turn, width = min(A.width, S.M.n)
    P.worlds = 0
    P.eps = 0
    for i in range(S.M.n):
        j = i
        while j > 0 and S.q[order[j - 1]] < S.q[i]:
            order[j] = order[j - 1]
            j -= 1
        order[j] = i
    for k in range(width):
        total[k] = 0
    for w in range(A.worlds):
        for t in range(9):
            if _deal_world(R, me, g, t < 8, &base):
                break
        for k in range(width):
            W = base
            apply_play(&W, &S.M.p[order[k]])
            while W.phase == PLAY:
                score_plays(S2, &W, &P, g)
                apply_play(&W, &S2.M.p[_argmax(S2.q, S2.M.n, g)])
            outcome(&W, me, o)
            total[k] += _value(A, o)
    # The network's own estimate counts as a few extra samples.
    for k in range(width):
        S.q[order[k]] = (total[k] + 4 * S.q[order[k]]) / (A.worlds + 4)
    for k in range(width, S.M.n):
        S.q[order[k]] = -1e9


# -------------------------------------------------------------------------- self-play

cdef void _finish_tape(Tape* t, int start, Round* R) noexcept nogil:
    cdef int i
    for i in range(start, t.n):
        outcome(R, t.seat[i], t.y + 3 * <size_t>i)


cdef void play_round(Scratch* S, Scratch* S2, Round* R, CAgent** who, Rng* deal, Rng* g,
                     Tape* plays, Tape* setups) noexcept nogil:
    cdef Bid b
    cdef int card, skip, p0 = plays.n if plays != NULL else 0
    cdef int s0 = setups.n if setups != NULL else 0
    round_draw(R, deal)
    while R.phase != DONE:
        if R.phase == PLAY:
            card = choose_play(S, S2, R, who[R.turn], g, plays)
            apply_play(R, &S.M.p[card])
        elif R.phase == DRAW:
            choose_bid(S, R, who[R.turn], g, setups, &b)
            apply_bid(R, &b, deal)
        elif R.phase == BURY:
            apply_bury(R, choose_bury(S, R, who[R.turn], g, setups))
        else:
            choose_call(S, R, who[R.turn], g, setups, &card, &skip)
            apply_call(R, card, skip)
    if plays != NULL:
        _finish_tape(plays, p0, R)
    if setups != NULL:
        _finish_tape(setups, s0, R)


cdef class Agent:
    """A policy. kind is 'net', 'random' or 'rules'."""
    cdef CAgent c
    cdef readonly object play_net
    cdef readonly object setup_net

    def __init__(self, str kind="net", Net play=None, Net setup=None, int tier=4,
                 float eps=0, goal=(1 / 3, 1 / 3, 1 / 3), int worlds=0, int width=5,
                 int slot=-1):
        kinds = {"net": NET, "random": RANDOM, "rules": RULES}
        if kind not in kinds:
            raise ValueError(f"unknown agent kind {kind!r}")
        if not 1 <= tier <= 4:
            raise ValueError("tier must be 1..4")
        if worlds and tier < 4:
            raise ValueError("search deals out unseen cards, which takes card counting (tier 4)")
        if worlds and kind != "net":
            raise ValueError("search needs a network")
        if worlds < 0 or width < 1:
            raise ValueError("worlds must be >= 0 and width >= 1")
        if kind == "net":
            if play is None or setup is None:
                raise ValueError("a net agent needs both networks")
            if play.inputs != PLAY_DIM or setup.inputs != SETUP_DIM:
                raise ValueError("network does not match this version's features")
            self.c.play = &play.c
            self.c.setup = &setup.c
        self.play_net = play  # keeps the weights alive
        self.setup_net = setup
        self.c.kind = kinds[kind]
        self.c.tier = tier
        self.c.eps = eps
        self.c.goal[0], self.c.goal[1], self.c.goal[2] = goal
        self.c.worlds = worlds
        self.c.width = width
        self.c.slot = slot


GAME_FIELDS = ("players", "decks", "finding_friends", "rank", "landlord", "seed")


def run_rounds(list agents, const int64_t[:, ::1] games, const int32_t[:, ::1] seats,
               int64_t seed, int play_cap=0, int setup_cap=0):
    """Play one round per row of `games` (columns GAME_FIELDS; landlord -1 = open bid).

    seats[g, s] is the index of the agent in seat s. Releases the GIL, so call it from
    several threads. Returns (outcomes[g, seat, 3], points[g], plays, setups), where the
    last two are (features, outcomes, slots) of recorded decisions or None.
    """
    cdef int n_games = games.shape[0], i, s, n = len(agents)
    cdef CAgent* pool
    cdef CAgent* who[MAXN]
    cdef Scratch* S
    cdef Scratch* S2
    cdef Round* R
    cdef Rng deal, g
    cdef Tape tp, ts
    cdef Tape* ptp = NULL
    cdef Tape* pts = NULL
    if games.shape[1] != 6 or seats.shape[1] != MAXN or seats.shape[0] != n_games:
        raise ValueError("bad shapes")
    for i in range(n_games):
        p, d, ff, r, l = (games[i, j] for j in range(5))
        if not (4 <= p <= 8 and 2 <= d <= 4 and 0 <= r < 13 and -1 <= l < p and (ff or p % 2 == 0)):
            raise ValueError(f"bad game {[games[i, j] for j in range(6)]}")
        for s in range(p):
            if not 0 <= seats[i, s] < n:
                raise ValueError("no such agent")
    out = np.zeros((n_games, MAXN, 3), np.float32)
    points = np.zeros(n_games, np.int32)
    cdef float[:, :, ::1] o = out
    cdef int32_t[::1] pv = points
    cdef uint8_t[:, ::1] px
    cdef uint8_t[:, ::1] sx
    cdef float[:, ::1] py
    cdef float[:, ::1] sy
    cdef int16_t[::1] pk
    cdef int16_t[::1] sk
    cdef int8_t[::1] pe
    cdef int8_t[::1] se
    pa = sa = None
    if play_cap > 0:
        pa = (np.empty((play_cap, PLAY_DIM), np.uint8), np.empty((play_cap, 3), np.float32),
              np.empty(play_cap, np.int16))
        px, py, pk = pa
        pe = np.empty(play_cap, np.int8)
        tp.x, tp.y, tp.slot, tp.seat = &px[0, 0], &py[0, 0], &pk[0], &pe[0]
        tp.dim, tp.n, tp.cap = PLAY_DIM, 0, play_cap
        ptp = &tp
    if setup_cap > 0:
        sa = (np.empty((setup_cap, SETUP_DIM), np.uint8), np.empty((setup_cap, 3), np.float32),
              np.empty(setup_cap, np.int16))
        sx, sy, sk = sa
        se = np.empty(setup_cap, np.int8)
        ts.x, ts.y, ts.slot, ts.seat = &sx[0, 0], &sy[0, 0], &sk[0], &se[0]
        ts.dim, ts.n, ts.cap = SETUP_DIM, 0, setup_cap
        pts = &ts
    pool = <CAgent*>malloc(max(1, n) * sizeof(CAgent))
    S = _scratch()
    S2 = _scratch()
    R = <Round*>malloc(sizeof(Round))
    if pool == NULL or S == NULL or S2 == NULL or R == NULL:
        free(pool)
        _scratch_free(S)
        _scratch_free(S2)
        free(R)
        raise MemoryError
    g.s = seed
    try:
        for i in range(n):
            pool[i] = (<Agent?>agents[i]).c
        with nogil:
            for i in range(n_games):
                deal.s = games[i, 5]
                round_init(R, games[i, 0], games[i, 1], games[i, 2], games[i, 3],
                           games[i, 4], &deal)
                for s in range(R.n):
                    who[s] = &pool[seats[i, s]]
                play_round(S, S2, R, who, &deal, &g, ptp, pts)
                for s in range(R.n):
                    outcome(R, s, &o[i, s, 0])
                pv[i] = R.att
    finally:
        free(pool)
        _scratch_free(S)
        _scratch_free(S2)
        free(R)
    if pa is not None:
        pa = tuple(a[:tp.n] for a in pa)
    if sa is not None:
        sa = tuple(a[:ts.n] for a in sa)
    return out, points, pa, sa


cdef class Player:
    """Lets an agent act at a Table."""
    cdef readonly Agent agent
    cdef Scratch* S
    cdef Scratch* S2
    cdef Rng g

    def __cinit__(self, *args, **kwargs):
        self.S = _scratch()
        self.S2 = _scratch()
        if self.S == NULL or self.S2 == NULL:
            raise MemoryError

    def __dealloc__(self):
        _scratch_free(self.S)
        _scratch_free(self.S2)

    def __init__(self, Agent agent not None, seed=None):
        self.agent = agent
        self.g.s = secrets.randbits(63) if seed is None else seed & (2**63 - 1)

    def sample_deal(self, Table table):
        """One guess at the hidden cards, as search makes them: (hands, kitty)."""
        cdef Round W
        cdef int t, s, c
        if table.R.phase != PLAY:
            raise ValueError("not in the play phase")
        for t in range(9):
            if _deal_world(&table.R, table.R.turn, &self.g, t < 8, &W):
                break
        hands = [[c for c in range(NCARD) for _ in range(W.hand[s][c])] for s in range(W.n)]
        return hands, [c for c in range(NCARD) for _ in range(W.kitty[c])]

    def rank_plays(self, Table table):
        """[(cards, value)] for the seat to act, best first."""
        cdef Round* R = &table.R
        cdef CAgent* A = &self.agent.c
        if R.phase != PLAY:
            raise ValueError("not in the play phase")
        with nogil:
            score_plays(self.S, R, A, &self.g)
            if A.worlds > 0 and self.S.M.n > 1:
                search(self.S, self.S2, R, A, &self.g)
        plays = [(sorted(self.S.M.p[i].c[j] for j in range(self.S.M.p[i].n)), self.S.q[i])
                 for i in range(self.S.M.n)]
        return sorted((p for p in plays if p[1] > -1e8), key=lambda p: -p[1])

    def act(self, Table table):
        """Take one action for the seat to act and describe it as (phase, details)."""
        cdef Round* R = &table.R
        cdef CAgent* A = &self.agent.c
        cdef Bid b
        cdef int k, card, skip
        phase = table.phase
        if R.phase == PLAY:
            with nogil:
                k = choose_play(self.S, self.S2, R, A, &self.g, NULL)
            cards = [self.S.M.p[k].c[i] for i in range(self.S.M.p[k].n)]
            return phase, table.play(cards)
        if R.phase == DRAW:
            choose_bid(self.S, R, A, &self.g, NULL, &b)
            if b.count == 0:
                table.pass_bid()
                return phase, None
            table.bid(b.card, b.count)
            return phase, (b.card, b.count)
        if R.phase == BURY:
            card = choose_bury(self.S, R, A, &self.g, NULL)
            table.bury([card])
            return phase, card
        if R.phase == CALL:
            choose_call(self.S, R, A, &self.g, NULL, &card, &skip)
            table.call(card, skip)
            return phase, (card, skip)
        raise ValueError("the round is over")
