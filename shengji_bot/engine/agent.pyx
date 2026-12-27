"""Policies, look-ahead search and multi-threaded self-play.

An agent scores every candidate action with a value network and takes the best.
With `worlds` > 0 it then double-checks its favourite plays: it deals the unseen
cards at random in ways that fit everything known about the other hands, plays each
deal on, and averages. The other hands are never looked at. With `depth` 0 every deal is
played to the end. Otherwise it stops at the player's depth-th real choice, where the
network's own estimate takes over, and half of the plays are dropped again and again so
that the close ones get more deals. A belief network makes the deals more realistic by
guessing who holds what from how everyone has played.
"""

import secrets

import numpy as np

from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t
from libc.math cimport exp
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset

from shengji_bot.engine.basics cimport (
    BASICS,
    Faults,
    find_faults,
    tally_faults,
    weigh_faults,
)
from shengji_bot.engine.doubleup cimport (
    STYLE,
    Facts,
    look,
    pick_bury,
    rate_bid,
    rate_follow,
    rate_lead,
)
from shengji_bot.engine.features cimport (
    BELIEF,
    HOLDERS,
    MEMORY,
    SLOTS,
    PLAY_ACTION,
    PLAY_STATE,
    SETUP_DIM,
    Context,
    encode_bid,
    encode_bury,
    encode_call,
    encode_holders,
    encode_play,
    encode_state,
)
from shengji_bot.engine.game cimport (
    BURY,
    CALL,
    DONE,
    DRAW,
    HOUSE,
    MAXB,
    PLAY,
    STEAL,
    Bid,
    House,
    Rng,
    Round,
    Table,
    apply_bid,
    apply_bury,
    apply_call,
    apply_play,
    bid_options,
    bid_rank,
    call_ok,
    read_house,
    rnd,
    rnd_below,
    rnd_unit,
    round_draw,
    round_init,
)
from shengji_bot.engine.moves cimport MAXC, Moves, play_moves, unseen_cards
from shengji_bot.engine.net cimport (
    BATCH,
    HEADS,
    MAXH,
    CNet,
    Net,
    net_finish,
    net_input,
    real,
)
from shengji_bot.engine.game cimport MAXDECK
from shengji_bot.engine.rules cimport (
    MAXD,
    MAXN,
    NCARD,
    NES,
    SMALL_JOKER,
    TRUMP,
    Cache,
    Format,
    Play,
    beatable,
    beats,
    cache_free,
    cache_new,
    card_points,
    format_from_play,
    suit_counts,
)

cdef double DEAL_SHARE = 0.05    # of decisions are kept for training the belief network

cdef enum:
    NET = 0
    RANDOM = 1
    RULES = 2
    STYLED = 3          # the bot of doubleup.pyx
    PLAY_DIM = PLAY_STATE + PLAY_ACTION
    MAXO = 14 * MAXD    # options in one bidding, burying or calling decision
    DEALT = 255


ctypedef struct CAgent:
    int kind
    int tier
    CNet* play
    CNet* setup
    CNet* belief        # guesses who holds what, for search; may be NULL
    float eps           # chance of a random action
    float goal[3]       # weights of (win, levels, points) in the value being learnt
    int worlds          # sampled deals per decision, 0 for no search
    int width           # plays compared by search
    int depth           # own choices looked ahead, 0 to play to the end
    int slot            # which learner gets this agent's decisions, or -1
    double style[STYLE] # how a styled bot plays
    float basics        # charge for straying from the rules of basics.pyx


ctypedef float Odds[NCARD]


ctypedef struct Scratch:
    Cache* cache
    Moves M
    Context C
    float q[MAXO]
    real base[MAXH]
    real acc[BATCH][MAXH]
    uint8_t state[PLAY_STATE]
    uint8_t action[MAXC][PLAY_ACTION]
    uint8_t setup[MAXO][SETUP_DIM]
    float mean[MAXC][HEADS]     # what search found for each play, if deals[i] > 0
    int deals[MAXC]
    Odds odds[MAXN + 1]         # belief: how likely each holder is, seat R.n the kitty
    float logit[BELIEF]
    Faults faults
    float charge[MAXC]          # what those cost each play, if they were worked out
    int64_t* tally              # counts how often each learner keeps to the rules, or NULL


# Decisions of one kind, waiting for the round's outcome.
ctypedef struct Tape:
    uint8_t* x
    float* y            # outcome (win, levels, points), less any charge
    int16_t* slot
    int8_t* seat
    int dim, n, cap


cdef Scratch* _scratch() noexcept nogil:
    cdef Scratch* S = <Scratch*>malloc(sizeof(Scratch))
    if S != NULL:
        S.tally = NULL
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
    """(win, levels / 3, points) for one seat, within [-1, 1] when levels are capped.

    Beyond five levels it makes no difference how many there are: they are too rare to
    learn from and would drown out everything else.
    """
    cdef float side = 1 if R.team[seat] == 1 else -1
    cdef float half = R.S.need
    cdef int levels = -5 if R.fallen else R.delta  # falling back to two costs the most
    out[0] = side if R.defended else -side
    out[1] = side * max(-5, min(5, levels)) / 3.0
    out[2] = side * max(-1.0, min(1.0, (half - R.att) / half))


cdef inline float _value(CAgent* A, float* o) noexcept nogil:
    return A.goal[0] * o[0] + A.goal[1] * o[1] + A.goal[2] * o[2]


# ---------------------------------------------------------------- rule-based baseline

cdef float _rule_play(Round* R, int seat, Context* C, Play* p) noexcept nogil:
    cdef Format f, out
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
        for i in range(f.nu):
            big = max(big, f.u[i].w * f.u[i].len)
        safe = beatable(&R.T, C.unseen, &f) < 0
        if safe:
            return 40 + 6 * p.n + pts - 8 * (trumps > 0)
        return 5 * big - 1.5 * pts - 0.3 * high - 3 * (trumps > 0) - split
    friend = R.team[seat] >= 0 and R.team[R.winner] == R.team[seat]
    win = beats(&R.T, &R.lead, &R.win, p, &out)
    if win and not friend:
        safe = beatable(&R.T, C.unseen, &out) < 0
        if safe or R.played == R.n - 1:
            return 10 + R.tpts + pts - 0.2 * high - 2 * trumps
        return 3 + 0.5 * R.tpts - pts - 0.2 * high - 2 * trumps
    if friend and (R.played == R.n - 1 or R.win.suit == TRUMP):
        return pts - 0.3 * high - 6 * trumps * (R.lead.suit != TRUMP) - split
    return -2 * pts - 0.3 * high - 6 * trumps * (R.lead.suit != TRUMP) - split


cdef float _rule_bid(Round* R, int seat, Bid* b) noexcept nogil:
    cdef int c, trumps = 0, s, rank = bid_rank(R, seat)
    if b.count == 0:
        return 0
    s = -1 if b.card >= SMALL_JOKER else b.card // 13
    for c in range(NCARD):
        if c >= SMALL_JOKER or c % 13 == rank or c // 13 == s:
            trumps += R.hand[seat][c]
    if s < 0:
        return trumps - 0.3 * R.hn[seat]
    return trumps - 0.38 * R.hn[seat] - 1


cdef float _rule_bury(Round* R, int c) noexcept nogil:
    cdef int8_t cnt[18]
    cdef int es = R.T.es[c]
    if es == TRUMP:
        return -100 - R.T.pos[c]
    return (-R.T.pos[c] - 2 * card_points(c) - 5 * (R.hand[R.burier][c] > 1)
            - 1.5 * suit_counts(&R.T, R.hand[R.burier], es, cnt))


cdef float _rule_call(Round* R, int c, int skip) noexcept nogil:
    # A high card the landlord does not hold, first copy.
    return c % 13 - 20 * R.hand[R.landlord][c] - 3 * skip


# -------------------------------------------------------------------------- decisions

cdef void _tape_add(Tape* t, uint8_t* a, int na, uint8_t* b, int nb, int slot,
                    int seat, float charge=0) noexcept nogil:
    cdef uint8_t* x
    if t.n == t.cap:
        return
    x = t.x + <size_t>t.n * t.dim
    memcpy(x, a, na)
    if nb:
        memcpy(x + na, b, nb)
    if t.slot != NULL:
        t.slot[t.n] = slot
        t.seat[t.n] = seat
        t.y[3 * <size_t>t.n] = charge   # until the outcome is known
    t.n += 1


cdef int _argmax(float* q, int n, Rng* g) noexcept nogil:
    cdef int i, best = 0
    for i in range(1, n):
        if q[i] > q[best]:
            best = i
    return best


cdef void _play_heads(Scratch* S, CAgent* A, int i, float* out) noexcept nogil:
    """The play network's outputs for candidate i of an encoded position."""
    cdef real acc[MAXH]
    net_input(A.play, S.action[i], PLAY_STATE, PLAY_ACTION, S.base, acc)
    net_finish(A.play, acc, 1, out)


cdef void score_plays(Scratch* S, Round* R, CAgent* A, Rng* g) noexcept nogil:
    """List candidate plays in S.M and score them in S.q."""
    cdef int i, k, at, seat = R.turn
    cdef float out[BATCH][HEADS]
    cdef Facts F
    play_moves(S.cache, R, seat, A.tier, &S.M)
    if S.M.n == 1:
        S.q[0] = 0
        return
    if A.kind == RANDOM:
        for i in range(S.M.n):
            S.q[i] = rnd_unit(g)
        return
    if A.kind == RULES:
        unseen_cards(R, seat, A.tier, S.C.unseen)
        for i in range(S.M.n):
            S.q[i] = _rule_play(R, seat, &S.C, &S.M.p[i])
        return
    if A.kind == STYLED:
        unseen_cards(R, seat, A.tier, S.C.unseen)
        look(R, seat, S.C.unseen, &F)
        for i in range(S.M.n):
            S.q[i] = (rate_follow(R, &F, &S.M.p[i], A.style) if R.played
                      else rate_lead(R, &F, S.C.unseen, &S.M.p[i], A.style))
        return
    encode_state(R, seat, A.tier, &S.C, S.state)
    net_input(A.play, S.state, 0, PLAY_STATE, NULL, S.base)
    at = 0
    while at < S.M.n:
        k = min(BATCH, S.M.n - at)
        for i in range(k):
            encode_play(R, seat, &S.C, &S.M.p[at + i], S.action[at + i])
            net_input(A.play, S.action[at + i], PLAY_STATE, PLAY_ACTION, S.base, S.acc[i])
        net_finish(A.play, S.acc[0], k, out[0])
        for i in range(k):
            S.q[at + i] = _value(A, out[i])
        at += BATCH


cdef bint _charge(Scratch* S, Round* R, CAgent* A) noexcept nogil:
    """Fill S.charge for the plays in S.M; whether any rule applies, with S.faults filled."""
    cdef int i
    if (A.basics > 0 or S.tally != NULL) and find_faults(R, R.turn, A.tier, &S.M, S.faults):
        weigh_faults(S.faults, S.M.n, S.charge)
        for i in range(S.M.n):
            S.charge[i] *= A.basics
        return True
    for i in range(S.M.n):
        S.charge[i] = 0
    return False


cdef int choose_play(Scratch* S, Scratch* S2, Round* R, CAgent* A, Rng* g,
                     Tape* tape, Tape* deals) noexcept nogil:
    cdef int k
    cdef uint8_t answer[BELIEF]
    cdef bint watched = A.slot >= 0 and (tape != NULL or S.tally != NULL), found
    score_plays(S, R, A, g)
    if S.M.n == 1:
        return 0
    if A.eps > 0 and rnd_unit(g) < A.eps:
        k = rnd_below(g, S.M.n)
    else:
        if A.worlds > 0:
            search(S, S2, R, A, g)
        k = _argmax(S.q, S.M.n, g)
    if watched:
        found = _charge(S, R, A)
        if found and S.tally != NULL:
            tally_faults(S.faults, S.M.n, k, S.tally + 2 * BASICS * A.slot)
        if tape != NULL:
            _tape_add(tape, S.state, PLAY_STATE, S.action[k], PLAY_ACTION, A.slot, R.turn,
                      S.charge[k])
    if deals != NULL and A.slot >= 0 and rnd_unit(g) < DEAL_SHARE:
        encode_holders(R, R.turn, &S.C.V, answer)
        _tape_add(deals, S.state, PLAY_STATE, answer, BELIEF, 0, 0)
    return k


cdef int _pick_setup(Scratch* S, int n, CAgent* A, Rng* g, Tape* tape,
                     int seat) noexcept nogil:
    """Choose among n encoded set-up options (S.q is already set for rule-based agents)."""
    cdef int i, k, at
    cdef float out[BATCH][HEADS]
    if n == 1:
        return 0
    if A.kind == NET:
        at = 0
        while at < n:
            k = min(BATCH, n - at)
            for i in range(k):
                net_input(A.setup, S.setup[at + i], 0, SETUP_DIM, NULL, S.acc[i])
            net_finish(A.setup, S.acc[0], k, out[0])
            for i in range(k):
                S.q[at + i] = _value(A, out[i])
            at += BATCH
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
    cdef int i, n, loose
    opts[0].seat = R.turn
    opts[0].card = 0
    opts[0].count = 0
    loose = R.loose
    R.loose = False  # never repeat a bid, or two bots could go on forever
    n = 1 + bid_options(R, R.turn, &opts[1])
    R.loose = loose
    for i in range(n):
        if A.kind == NET:
            encode_bid(R, R.turn, &opts[i], S.setup[i])
        elif A.kind == STYLED:
            S.q[i] = rate_bid(R, R.turn, &opts[i], A.style)
        else:
            S.q[i] = _rule_bid(R, R.turn, &opts[i])
    out[0] = opts[_pick_setup(S, n, A, g, tape, R.turn)]


cdef int choose_bury(Scratch* S, Round* R, CAgent* A, Rng* g, Tape* tape) noexcept nogil:
    cdef int c, n = 0
    cdef uint8_t opts[NCARD]
    if A.kind == STYLED:
        return pick_bury(R, A.style)
    for c in range(NCARD):
        if R.hand[R.burier][c]:
            opts[n] = c
            if A.kind == NET:
                encode_bury(R, c, S.setup[n])
            else:
                S.q[n] = _rule_bury(R, c)
            n += 1
    return opts[_pick_setup(S, n, A, g, tape, R.burier)]


cdef void choose_call(Scratch* S, Round* R, CAgent* A, Rng* g, Tape* tape, int* card,
                      int* skip) noexcept nogil:
    """Friends are named by the two highest ranks allowed, and by trumps where allowed."""
    cdef int s, c, k, r, most, n = 0, found = 0, before
    cdef uint8_t cards[16]
    cdef uint8_t oc[MAXO]
    cdef uint8_t ok[MAXO]
    cdef int listed = 0
    for most in range(2):
        for r in range(12, -1, -1):
            if found == 2:
                break
            if r == R.rank:
                continue
            before = listed
            for s in range(4):
                c = s * 13 + r
                # Not copies that nobody can play, unless there is nothing else to name.
                for k in range(R.d if most else R.copies[c]):
                    if call_ok(R, c, k):
                        cards[listed] = c
                        listed += 1
                        break
            found += listed > before
        if R.H.friend_cards == 1 and not most:
            for s in range(4):
                if R.rank < 13:
                    cards[listed] = s * 13 + R.rank
                    listed += 1
            cards[listed] = SMALL_JOKER
            cards[listed + 1] = SMALL_JOKER + 1
            listed += 2
        for s in range(listed):
            c = cards[s]
            for k in range(R.d if most else R.copies[c]):
                if call_ok(R, c, k):
                    oc[n] = c
                    ok[n] = k
                    if A.kind == NET:
                        encode_call(R, c, k, S.setup[n])
                    else:
                        S.q[n] = _rule_call(R, c, k)
                    n += 1
        if n:
            break
    k = _pick_setup(S, n, A, g, tape, R.landlord)
    card[0] = oc[k]
    skip[0] = ok[k]


# ----------------------------------------------------------------------------- search

cdef inline double _bury_odds(Round* R, int c) noexcept nogil:
    return 0.02 if R.T.es[c] == TRUMP else 0.3 if card_points(c) else 1.0


cdef void _guess_holders(Scratch* S, Round* R, CAgent* A) noexcept nogil:
    """Fill S.odds from the belief network. Needs the encoded position in S."""
    cdef real acc[MAXH]
    cdef double total
    cdef float* z
    cdef int c, k, s, me = R.turn
    net_input(A.belief, S.state, 0, PLAY_STATE, NULL, acc)
    net_finish(A.belief, acc, 1, S.logit)
    for c in range(NCARD):
        z = S.logit + S.C.V.slot[c] * HOLDERS
        for s in range(R.n + 1):
            S.odds[s][c] = 1
        for k in range(HOLDERS):
            s = R.n if k == MEMORY else (me + k + 1) % R.n if k + 1 < R.n else -1
            if s >= 0:
                S.odds[s][c] = exp(min(8.0, max(-8.0, <double>z[k])))
        # Relative to the average holder, so that cards can be compared as well.
        total = 0
        for s in range(R.n):
            if s != me:
                total += R.hn[s] * S.odds[s][c]
        if me != R.burier:
            total += R.ksize * S.odds[R.n][c]
        for s in range(R.n + 1):
            S.odds[s][c] /= total


cdef bint _deal_world(Round* R, int me, Rng* g, bint strict, Round* W,
                      Odds* odds) noexcept nogil:
    """Copy R into W with the unseen cards dealt at random.

    `odds[s][c]` is how much likelier than chance seat s holds card c, or NULL if unknown.
    Respects hand sizes, shown cards and, if strict, suits and pairs that players have
    run out of. Reads nothing hidden: not the other hands, nor the kitty unless `me`
    buried it. Seat R.n stands for the kitty.
    """
    cdef uint8_t left[NCARD]
    cdef uint8_t cards[MAXDECK]
    cdef uint8_t tight[MAXDECK]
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
    if me != R.burier:
        memset(W.kitty, 0, NCARD)
        cap[R.n] = R.ksize
        holders += 1
    for s in range(R.n):
        if s == me:
            continue
        # Assumes that nobody buried a card shown in a bid; nearly all are trumps.
        for c in range(NCARD):
            k = min(R.known[s][c], min(left[c], cap[s]))
            W.hand[s][c] += k
            left[c] -= k
            cap[s] -= k
    if me != R.burier:
        # Cards turned up from the kitty are still there or with whoever took it.
        s = R.burier
        for c in range(NCARD):
            if R.turned[c]:
                for i in range(min(left[c], R.turned[c] - R.by[s][c])):
                    if cap[s] and (cap[R.n] == 0 or R.T.es[c] == TRUMP or rnd_below(g, 2)):
                        W.hand[s][c] += 1
                        cap[s] -= 1
                    elif cap[R.n]:
                        W.kitty[c] += 1
                        cap[R.n] -= 1
                    else:
                        break
                    left[c] -= 1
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
    if me != R.burier:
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
                    total += odds[R.n][cards[i]] if odds != NULL else _bury_odds(R, cards[i])
            roll = rnd_unit(g) * total
            j = -1
            for i in range(n):
                if tight[i] == DEALT:
                    continue
                j = i
                roll -= odds[R.n][cards[i]] if odds != NULL else _bury_odds(R, cards[i])
                if roll < 0:
                    break
            if j < 0:
                return False
            W.kitty[cards[j]] += 1
            cap[R.n] -= 1
            tight[j] = DEALT
    # Then the hands, cards with the fewest possible holders first.
    for k in range(R.n + 2):
        for i in range(n):
            if tight[i] != k:
                continue
            c = cards[i]
            es = R.T.es[c]
            total = 0
            for s in range(R.n):
                w[s] = cap[s] * odds[s][c] if odds != NULL else cap[s]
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


cdef void _play_on(Scratch* S, Round* W, CAgent* A, Rng* g, int me, int depth,
                   float* out) noexcept nogil:
    """Play a sampled deal on without search; what does `me` get out of it?"""
    cdef int k, mine = 0
    while W.phase == PLAY:
        score_plays(S, W, A, g)
        k = _argmax(S.q, S.M.n, g)
        if depth and W.turn == me and S.M.n > 1:
            mine += 1
            if mine == depth:
                _play_heads(S, A, k, out)
                return
        apply_play(W, &S.M.p[k])
    outcome(W, me, out)


cdef void _sort_plays(float* q, int* order, int n) noexcept nogil:
    cdef int i, j, k
    for i in range(1, n):
        k = order[i]
        j = i
        while j > 0 and q[order[j - 1]] < q[k]:
            order[j] = order[j - 1]
            j -= 1
        order[j] = k


cdef void search(Scratch* S, Scratch* S2, Round* R, CAgent* A, Rng* g) noexcept nogil:
    """Refine S.q for the most promising plays by playing out sampled deals."""
    cdef int order[MAXC]
    cdef float prior[MAXC]
    cdef float out[HEADS]
    cdef Round W, base
    cdef CAgent P = A[0]
    cdef int i, j, k, w, t, deals, me = R.turn
    cdef int left = min(A.width, S.M.n), stages = 1, budget
    cdef Odds* odds = NULL
    if A.belief != NULL:
        _guess_holders(S, R, A)
        odds = S.odds
    P.worlds = 0
    P.eps = 0
    for i in range(S.M.n):
        order[i] = i
        S.deals[i] = 0
        prior[i] = S.q[i]
    memset(S.mean, 0, S.M.n * sizeof(S.mean[0]))
    _charge(S, R, A)
    _sort_plays(S.q, order, S.M.n)
    for k in range(left, S.M.n):
        S.q[order[k]] = -1e9
    if A.depth:
        stages = 0
        while (left - 1) >> stages:
            stages += 1
    budget = A.worlds * left
    while True:
        deals = max(1, budget // (stages * left))
        for w in range(deals):
            for t in range(9):
                if _deal_world(R, me, g, t < 8, &base, odds):
                    break
            for k in range(left):
                i = order[k]
                W = base
                apply_play(&W, &S.M.p[i])
                _play_on(S2, &W, &P, g, me, A.depth, out)
                S.deals[i] += 1
                for j in range(HEADS):
                    S.mean[i][j] += (out[j] - S.mean[i][j]) / S.deals[i]
        # The network's own estimate counts as a few extra samples.
        for k in range(left):
            i = order[k]
            # It has learnt what straying from the basics costs, which deals do not show.
            S.q[i] = (S.deals[i] * (_value(A, S.mean[i]) - S.charge[i]) + 4 * prior[i]) / (
                S.deals[i] + 4)
        if not A.depth or left <= 2:
            return
        _sort_plays(S.q, order, left)
        for k in range((left + 1) // 2, left):
            S.q[order[k]] = -1e9
        left = (left + 1) // 2


# -------------------------------------------------------------------------- self-play

cdef void _finish_tape(Tape* t, int start, Round* R) noexcept nogil:
    cdef int i, k
    cdef float charge
    cdef float* y
    for i in range(start, t.n):
        y = t.y + 3 * <size_t>i
        charge = y[0]
        outcome(R, t.seat[i], y)
        for k in range(3):  # so that it counts the same whatever the goal
            y[k] -= charge


cdef void play_round(Scratch* S, Scratch* S2, Round* R, CAgent** who, Rng* deal, Rng* g,
                     Tape* plays, Tape* setups, Tape* deals) noexcept nogil:
    cdef Bid b
    cdef int card, skip, p0 = plays.n if plays != NULL else 0
    cdef int s0 = setups.n if setups != NULL else 0
    round_draw(R, deal)
    while R.phase != DONE:
        if R.phase == PLAY:
            card = choose_play(S, S2, R, who[R.turn], g, plays, deals)
            apply_play(R, &S.M.p[card])
        elif R.phase == DRAW or R.phase == STEAL:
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
    """A policy. kind is 'net', 'random', 'rules' or 'styled', which takes a style (styles.py)."""
    cdef CAgent c
    cdef readonly object play_net
    cdef readonly object setup_net
    cdef readonly object belief_net

    def __init__(self, str kind="net", Net play=None, Net setup=None, int tier=4,
                 float eps=0, goal=(1 / 3, 1 / 3, 1 / 3), int worlds=0, int width=5,
                 int slot=-1, int depth=0, Net belief=None, style=None, float basics=0):
        kinds = {"net": NET, "random": RANDOM, "rules": RULES, "styled": STYLED}
        if kind not in kinds:
            raise ValueError(f"unknown agent kind {kind!r}")
        if not 1 <= tier <= 5:
            raise ValueError("tier must be 1..5")
        if worlds and tier < 4:
            raise ValueError("search deals out unseen cards, which takes card counting (tier 4)")
        if worlds and kind != "net":
            raise ValueError("search needs a network")
        if worlds < 0 or width < 1 or depth < 0:
            raise ValueError("worlds and depth must be >= 0 and width >= 1")
        if not 0 <= basics <= 1:
            raise ValueError("basics must be 0..1")
        if kind == "net":
            if play is None or setup is None:
                raise ValueError("a net agent needs both networks")
            if play.inputs != PLAY_DIM or setup.inputs != SETUP_DIM:
                raise ValueError("network does not match this version's features")
            if play.outputs != HEADS or setup.outputs != HEADS:
                raise ValueError(f"a value network has {HEADS} outputs")
            if belief is not None:
                if belief.inputs != PLAY_STATE or belief.outputs != BELIEF:
                    raise ValueError("belief network does not match this version's features")
                self.c.belief = &belief.c
            self.c.play = &play.c
            self.c.setup = &setup.c
        if (style is None) == (kind == "styled") or (style is not None and len(style) != STYLE):
            raise ValueError(f"a styled agent, and no other, needs {STYLE} numbers for its style")
        for i, x in enumerate(style if style is not None else ()):
            self.c.style[i] = x
        self.play_net = play  # keeps the weights alive
        self.setup_net = setup
        self.belief_net = belief
        self.c.kind = kinds[kind]
        self.c.tier = tier
        self.c.eps = eps
        self.c.goal[0], self.c.goal[1], self.c.goal[2] = goal
        self.c.worlds = worlds
        self.c.width = width
        self.c.slot = slot
        self.c.depth = depth
        self.c.basics = basics


SEATS = MAXN
# Optionally followed by the house rules, as in HouseRules.row().
GAME_FIELDS = ("players", "decks", "finding_friends", "rank", "landlord", "seed")


def run_rounds(list agents, const int64_t[:, ::1] games, const int32_t[:, ::1] seats,
               int64_t seed, int play_cap=0, int setup_cap=0, int deal_cap=0, tally=None):
    """Play one round per row of `games` (columns GAME_FIELDS; landlord -1 = open bid).

    seats[g, s] is the index of the agent in seat s, with SEATS columns. Releases the GIL, so call it from
    several threads. Returns (outcomes[g, seat, 3], points[g], plays, setups, deals).
    plays and setups are (features, outcomes, slots) of recorded decisions. deals holds some of
    the positions, each followed by the answer a belief network should give. All three are
    None unless there is room for them. `tally`, an int64 array [slots, 2 * rules], gets how
    often each rule of basics.pyx came up for the agents with a slot, and how often they kept
    to it.
    """
    cdef int n_games = games.shape[0], i, s, n = len(agents)
    cdef CAgent* pool
    cdef CAgent* who[MAXN]
    cdef Scratch* S
    cdef Scratch* S2
    cdef Round* R
    cdef House* H
    cdef int8_t ranks[MAXN]
    cdef Rng deal, g
    cdef Tape tp, ts, td
    cdef Tape* ptp = NULL
    cdef Tape* pts = NULL
    cdef Tape* ptd = NULL
    cdef uint8_t[:, ::1] dx
    cdef int64_t[:, ::1] counts
    cdef int64_t* tallies = NULL
    if tally is not None:
        counts = tally
        slots = max((<Agent?>a).c.slot for a in agents) + 1
        if counts.shape[1] != 2 * BASICS or counts.shape[0] < max(1, slots):
            raise ValueError("bad shape of tally")
        tallies = &counts[0, 0]
    if games.shape[1] not in (6, 6 + HOUSE) or seats.shape[1] != MAXN or seats.shape[0] != n_games:
        raise ValueError("bad shapes")
    for i in range(n_games):
        p, d, ff, r, l = (games[i, j] for j in range(5))
        if not (4 <= p <= MAXN and 1 <= d <= min(p, MAXD) and 0 <= r <= 13 and -1 <= l < p
                and (ff or p % 2 == 0)):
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
    pa = sa = da = None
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
    if deal_cap > 0:
        da = np.empty((deal_cap, PLAY_STATE + BELIEF), np.uint8)
        dx = da
        td.x, td.slot, td.dim, td.n, td.cap = &dx[0, 0], NULL, PLAY_STATE + BELIEF, 0, deal_cap
        ptd = &td
    pool = <CAgent*>malloc(max(1, n) * sizeof(CAgent))
    S = _scratch()
    S2 = _scratch()
    R = <Round*>malloc(sizeof(Round))
    H = <House*>calloc(max(1, n_games), sizeof(House))
    if pool == NULL or S == NULL or S2 == NULL or R == NULL or H == NULL:
        free(pool)
        _scratch_free(S)
        _scratch_free(S2)
        free(R)
        free(H)
        raise MemoryError
    g.s = seed
    S.tally = tallies
    try:
        for i in range(n):
            pool[i] = (<Agent?>agents[i]).c
        if games.shape[1] > 6:
            for i, row in enumerate(np.asarray(games[:, 6:]).tolist()):
                read_house(&H[i], row, games[i, 0], games[i, 1], games[i, 2], (games[i, 3],))
        with nogil:
            for i in range(n_games):
                deal.s = games[i, 5]
                memset(ranks, games[i, 3], MAXN)
                round_init(R, &H[i], games[i, 0], games[i, 1], games[i, 2], ranks,
                           games[i, 4], &deal)
                for s in range(R.n):
                    who[s] = &pool[seats[i, s]]
                play_round(S, S2, R, who, &deal, &g, ptp, pts, ptd)
                for s in range(R.n):
                    outcome(R, s, &o[i, s, 0])
                pv[i] = R.att
    finally:
        free(pool)
        _scratch_free(S)
        _scratch_free(S2)
        free(R)
        free(H)
    if pa is not None:
        pa = tuple(a[:tp.n] for a in pa)
    if sa is not None:
        sa = tuple(a[:ts.n] for a in sa)
    if da is not None:
        da = da[:td.n]
    return out, points, pa, sa, da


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
        cdef Odds* odds = NULL
        if self.agent.c.belief != NULL:
            encode_state(&table.R, table.R.turn, self.agent.c.tier, &self.S.C, self.S.state)
            _guess_holders(self.S, &table.R, &self.agent.c)
            odds = self.S.odds
        for t in range(9):
            if _deal_world(&table.R, table.R.turn, &self.g, t < 8, &W, odds):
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

    def choose(self, Table table):
        """What the agent would do for the seat to act, as (phase, details), without doing it.

        Works on tables made by Table.from_view too. The details are (card, count) or None for
        a bid or pass, the cards to bury, [(card, nth)] naming friends, or the cards to play.
        """
        cdef Round* R = &table.R
        cdef Round W
        cdef CAgent* A = &self.agent.c
        cdef Bid b
        cdef int k, card, skip
        phase = table.phase
        if R.phase == PLAY:
            with nogil:
                k = choose_play(self.S, self.S2, R, A, &self.g, NULL, NULL)
            return phase, sorted(self.S.M.p[k].c[i] for i in range(self.S.M.p[k].n))
        if R.phase == DRAW or R.phase == STEAL:
            choose_bid(self.S, R, A, &self.g, NULL, &b)
            return phase, (b.card, b.count) if b.count else None
        out = []
        W = R[0]
        if R.phase == BURY:
            for _ in range(R.ksize - R.buried):
                card = choose_bury(self.S, &W, A, &self.g, NULL)
                apply_bury(&W, card)
                out.append(card)
            return phase, out
        if R.phase == CALL:
            while W.phase == CALL:
                choose_call(self.S, &W, A, &self.g, NULL, &card, &skip)
                apply_call(&W, card, skip)
                out.append((card, skip))
            return phase, out
        raise ValueError("the round is over")

    def act(self, Table table):
        """Take one action for the seat to act and describe it as (phase, details)."""
        cdef Round* R = &table.R
        cdef CAgent* A = &self.agent.c
        cdef int card, skip
        phase = table.phase
        if R.phase == BURY:  # card by card
            card = choose_bury(self.S, R, A, &self.g, NULL)
            table.bury([card])
            return phase, card
        if R.phase == CALL:
            choose_call(self.S, R, A, &self.g, NULL, &card, &skip)
            table.call(card, skip)
            return phase, (card, skip)
        _, did = self.choose(table)
        if R.phase == PLAY:
            return phase, table.play(did)
        if did is None:
            table.pass_bid()
        else:
            table.bid(*did)
        return phase, did
