"""What a bot sees, as network inputs.

Information is layered by tier, and a tier is a hard limit: blocks above it stay
zero in training and in play.

    tier 1  own hand, the trick on the table, trump, seats and teams
    tier 2  + the score
    tier 3  + who has shown out of which suit, and (as landlord) the buried cards
    tier 4  + card counting: every card not yet accounted for, and who has run out
              of pairs in which suit
    tier 5  + who played each card, and which cards players have shown but still hold
              (for the next five players)

Features are bytes in units of 1/ONE so that self-play can store them compactly;
the network divides by ONE.
"""

import numpy as np

from libc.stdint cimport int8_t
from libc.string cimport memset

from shengji_bot.engine.game cimport BURY, CALL, DRAW, Table, attack_points, friends
from shengji_bot.engine.moves cimport others_void, unseen_cards
from shengji_bot.engine.rules cimport (
    MAXI,
    MAXN,
    SMALL_JOKER,
    TRUMP,
    Format,
    Trump,
    beats,
    card_points,
    format_from_play,
    suit_counts,
    trump_init,
    unit_beatable,
)


cdef inline uint8_t _q(int num, int den) noexcept nogil:
    """num / den as a byte, saturating."""
    cdef int v = (num * ONE + den // 2) // den
    return 0 if v < 0 else 250 if v > 250 else v


cdef inline uint8_t _flag(bint b) noexcept nogil:
    return ONE if b else 0


cdef void _make_view(Trump* T, uint8_t* hand, View* V) noexcept nogil:
    cdef int len[4]
    cdef int order[4]
    cdef int col[4]
    cdef int s, r, i, j, c
    for s in range(4):
        len[s] = 0
        for r in range(13):
            if r != T.rank:
                len[s] += hand[s * 13 + r]
        if s == T.suit:
            len[s] = 1000
        order[s] = s
    for i in range(1, 4):
        j = i
        while j > 0 and len[order[j - 1]] < len[order[j]]:
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    for i in range(4):
        col[order[i]] = i
    for c in range(SMALL_JOKER):
        s = col[c // 13]
        V.slot[c] = 52 + s if c % 13 == T.rank else s * 13 + c % 13
    V.slot[SMALL_JOKER] = 56
    V.slot[SMALL_JOKER + 1] = 57
    V.suit[TRUMP] = 0
    for s in range(4):
        # With a trump suit, plain suits are columns 1..3; without one, 1..4.
        V.suit[s] = col[s] + (1 if T.suit < 0 else 0)


cdef inline void _thermo(View* V, uint8_t* counts, int planes, uint8_t* x) noexcept nogil:
    """planes one-hot-style layers: at least 1, at least 2, at least 3 copies."""
    cdef int c, k
    for c in range(NCARD):
        for k in range(min(planes, counts[c])):
            x[k * SLOTS + V.slot[c]] = ONE


cdef inline void _fourth(View* V, uint8_t* counts, uint8_t* x) noexcept nogil:
    cdef int c
    for c in range(NCARD):
        if counts[c] > 3:
            x[V.slot[c]] = ONE


cdef void _house(Round* R, uint8_t* x) noexcept nogil:
    """The house rules that matter once trumps are known: 10 features."""
    cdef int named = R.H.friends if R.H.friends else friends(R.n)
    x[0] = _q(named, 2) if R.ff else 0
    x[1] = _q(R.ksize, 10)
    x[2] = _flag(R.H.power)
    x[3] = _flag(R.H.throw_penalty)
    x[4] = _flag(R.H.bonus and R.ff)
    x[5] = _flag(R.H.uncapped)
    x[6] = _flag(R.H.single_join and R.ff)
    x[7] = _flag(R.H.friend_cards == 1 and R.ff)
    x[8] = _flag(R.rank == 13)
    x[9] = _flag(R.H.first_bidder)


cdef inline void _plane(View* V, Play* p, uint8_t* x) noexcept nogil:
    cdef int i
    for i in range(p.n):
        x[V.slot[p.c[i]]] = min(250, x[V.slot[p.c[i]]] + ONE // 2)


cdef inline int _relation(Round* R, int me, int s) noexcept nogil:
    """0 teammate, 1 opponent, 2 unknown."""
    if s == me:
        return 0
    if R.team[me] < 0 or R.team[s] < 0:
        return 2
    return R.team[s] != R.team[me]


cdef void encode_state(Round* R, int seat, int tier, Context* C, uint8_t* x) noexcept nogil:
    cdef Trump* T = &R.T
    cdef View* V = &C.V
    cdef int8_t cnt[MAXI]
    cdef int i, s, k, es, v, open_calls, own, others, hidden, step = 20 * R.d
    cdef int rel[3]
    cdef uint8_t* last = x + PLAY_STATE_3
    memset(x, 0, PLAY_STATE)
    _make_view(T, R.hand[seat], V)
    unseen_cards(R, seat, tier, C.unseen)
    for es in range(NES):
        C.free_suit[es] = others_void(R, seat, tier, es)

    # -- tier 1: hand, table, trump, seats --
    _thermo(V, R.hand[seat], 3, x)
    x += 3 * SLOTS
    if R.played:
        _plane(V, &R.plays[R.leader], x)
        _plane(V, &R.plays[R.winner], x + SLOTS)
    x += 2 * SLOTS
    x[T.rank] = ONE
    x[13] = _flag(T.suit < 0)
    x[14 + R.n - 4] = ONE
    x[19 + R.d - 2] = ONE
    x[22] = _flag(R.ff)
    x[23] = _flag(seat == R.landlord)
    x[24] = _flag(R.team[seat] == 1)
    x[25] = _flag(R.team[seat] == 0)
    x[26] = _flag(R.team[seat] < 0)
    x[27] = _flag(R.played == 0)
    x[28] = _flag(R.played == R.n - 1)
    x[29] = _q(R.played, R.n)
    x[30] = _q(R.hn[seat], 25)
    x += 31
    if R.played:
        x[_relation(R, seat, R.winner)] = ONE
        rel[0] = rel[1] = rel[2] = 0
        for k in range(R.played + 1, R.n):
            rel[_relation(R, seat, (R.leader + k) % R.n)] += 1
        for k in range(3):
            x[3 + k] = _q(rel[k], 4)
        x[6] = _q(R.tpts, 40)
        x[7] = _flag(R.tpts > 0)
        x[8] = _q(R.lead.size, 5)
        x[9] = _q(R.lead.nu, 4)
        for i in range(R.lead.nu):
            x[10] = max(x[10], _q(R.lead.u[i].w, 2))
            x[11] = max(x[11], _q(R.lead.u[i].len, 3))
        x[12 + V.suit[R.lead.suit]] = ONE
        x[17] = _flag(R.win.suit == TRUMP)
        x[18] = _q(T.pos[R.win.u[R.win.nu - 1].c[0]], 12)
    x += 19
    for es in range(NES):
        v = suit_counts(T, R.hand[seat], es, cnt)
        x[V.suit[es]] = _q(v, 10)
        x[5 + V.suit[es]] = _flag(v == 0)
    v = 0
    for i in range(NCARD):
        v += R.hand[seat][i] * card_points(i)
    x[10] = _q(v, 60)
    x += 11
    for k in range(1, R.n):  # who sits where
        s = (seat + k) % R.n
        x[(k - 1) * 3 + _relation(R, seat, s)] = ONE
        x[21 + k - 1] = _flag(s == R.landlord)
    x += 28
    if R.ff:
        open_calls = 0
        for i in range(R.nf):
            if R.fseat[i] < 0:
                open_calls += 1
                x[V.slot[R.fcard[i]]] = _q(R.fskip[i] + 1, 2)
                if R.hand[seat][R.fcard[i]]:
                    x[SLOTS] = ONE
                    x[SLOTS + 1] = _flag(R.fskip[i] == 0)
        x[SLOTS + 2] = _q(open_calls, 2)
    x += SLOTS + 3

    # -- tier 2: the score --
    if tier >= 2:
        own = 0
        others = 0
        hidden = 0
        for s in range(R.n):
            k = _relation(R, seat, s)
            if s == seat or k == 0:
                own += R.pts[s]
            elif k == 1:
                others += R.pts[s]
            else:
                hidden += R.pts[s]
        v = attack_points(R)
        x[0] = _q(v, 2 * step)
        x[1] = _q(own, 2 * step)
        x[2] = _q(others, 2 * step)
        x[3] = _q(hidden, 2 * step)
        for i in range(10):  # each level boundary, and halfway to it
            x[4 + i] = _flag(v >= (step * i) // 2 and v > 0)
    x += 14

    # -- tier 3: remembered voids and the landlord's own kitty --
    if tier >= 3:
        for k in range(1, R.n):
            s = (seat + k) % R.n
            for es in range(NES):
                x[(k - 1) * NES + V.suit[es]] = _flag(R.voids[s][es])
        if seat == R.landlord:
            for i in range(NCARD):
                x[7 * NES + V.slot[i]] = _q(R.kitty[i], 2)
    x += 7 * NES + SLOTS

    # -- tier 4: card counting --
    if tier >= 4:
        _thermo(V, C.unseen, 3, x)
        x += 3 * SLOTS
        for k in range(1, R.n):
            s = (seat + k) % R.n
            for es in range(NES):
                x[(k - 1) * NES + V.suit[es]] = _flag(R.nopair[s][es])
        x += 7 * NES
        for es in range(NES):
            v = suit_counts(T, C.unseen, es, cnt)
            x[V.suit[es]] = _q(v, 12)
            x[NES + V.suit[es]] = _flag(v == 0)
            k = 0
            v = 0
            for i in range(T.n[es] - 1, -1, -1):
                # Own cards that nothing outstanding beats.
                if k == 0:
                    v += R.hand[seat][T.order[es][i]]
                k += cnt[i]
            x[2 * NES + V.suit[es]] = _q(v, 3)
        v = 0
        for i in range(NCARD):
            v += C.unseen[i] * card_points(i)
        x[3 * NES] = _q(v, 50 * R.d)
    x += 3 * NES + 1

    # -- tier 5: who played what --
    if tier >= 5:
        for k in range(1, min(R.n, MEMORY + 1)):
            s = (seat + k) % R.n
            for i in range(NCARD):
                if R.by[s][i]:
                    x[V.slot[i]] = _q(R.by[s][i], 2)
                if R.known[s][i]:
                    x[SLOTS + V.slot[i]] = _q(R.known[s][i], 2)
            x += 2 * SLOTS

    # -- house rules (tier 1) and fourth copies --
    _house(R, last)
    _fourth(V, R.hand[seat], last + 16)
    if tier >= 4:
        _fourth(V, C.unseen, last + 16 + SLOTS)


cdef void encode_play(Round* R, int seat, Context* C, Play* p, uint8_t* x) noexcept nogil:
    cdef Trump* T = &R.T
    cdef uint8_t counts[NCARD]
    cdef uint8_t used[NES]
    cdef int8_t cnt[MAXI]
    cdef int i, c, es, pts = 0, trumps = 0, suits = 0, split = 0, emptied = 0, big = 0
    cdef int wide = 0, long_ = 0
    cdef bint win, safe
    cdef Format f, out
    memset(x, 0, PLAY_ACTION)
    memset(counts, 0, NCARD)
    memset(used, 0, NES)
    for i in range(p.n):
        c = p.c[i]
        counts[c] += 1
        used[T.es[c]] += 1
        pts += card_points(c)
        big = max(big, T.pos[c])
        trumps += T.es[c] == TRUMP
    _thermo(&C.V, counts, 3, x)
    _fourth(&C.V, counts, x + PLAY_ACTION_3)
    x += 3 * SLOTS
    for c in range(NCARD):
        # Breaking up a pair (or more) that stays partly in hand.
        if counts[c] and R.hand[seat][c] > 1 and counts[c] < R.hand[seat][c]:
            split += 1
    for es in range(NES):
        if used[es]:
            suits += 1
            x[C.V.suit[es]] = _q(used[es], 4)
            i = suit_counts(T, R.hand[seat], es, cnt) - used[es]
            x[5 + C.V.suit[es]] = _q(i, 10)
            emptied += i == 0
    x += 10
    x[0] = _q(p.n, 5)
    x[1] = _q(pts, 20)
    x[2] = _flag(pts > 0)
    x[3] = _flag(suits > 1)
    x[4] = _q(split, 2)
    x[5] = _q(emptied, 2)
    x[6] = _q(trumps, 4)
    x[7] = _q(big, 12)
    if R.played == 0:
        format_from_play(T, p, &f)
        suit_counts(T, C.unseen, f.suit, cnt)
        safe = True
        for i in range(f.nu):
            wide = max(wide, f.u[i].w)
            long_ = max(long_, f.u[i].len)
            if not C.free_suit[f.suit] and unit_beatable(T, f.suit, cnt, &f.u[i]):
                safe = False
        x[8] = _flag(safe)
        x[9] = _flag(f.nu > 1)
        x[10] = _flag(f.nu > 1 and not safe)
        x[11] = _q(wide, 2)
        x[12] = _q(long_, 3)
        x[13] = _flag(f.suit == TRUMP)
    else:
        win = beats(T, &R.lead, &R.win, p, &out)
        x[14] = _flag(win)
        x[15] = _flag(win and T.es[p.c[0]] == TRUMP and R.lead.suit != TRUMP)
        x[16] = _flag(win and R.played == R.n - 1)
        # Points moving towards or away from this player's side.
        i = _relation(R, seat, R.winner)
        x[17] = _q(pts, 20) if win or i == 0 else 0
        x[18] = _q(pts, 20) if not win and i == 1 else 0
        if win:
            suit_counts(T, C.unseen, out.suit, cnt)
            safe = True
            for i in range(out.nu):
                if unit_beatable(T, out.suit, cnt, &out.u[i]):
                    safe = False
            x[19] = _flag(safe)


cdef void encode_holders(Round* R, int seat, View* V, uint8_t* x) noexcept nogil:
    """Where the unseen cards really are: copies by slot and holder.

    The answer that a belief network is trained to guess, never an input. Shown cards are
    left out, as are players beyond the ones tier 5 remembers.
    """
    cdef int c, k, s
    memset(x, 0, BELIEF)
    for c in range(NCARD):
        for k in range(1, min(R.n, MEMORY + 1)):
            s = (seat + k) % R.n
            # The landlord may have buried a card shown in a bid, which nobody else can tell.
            x[V.slot[c] * HOLDERS + k - 1] = max(0, R.hand[s][c] - R.known[s][c])
        if seat != R.landlord:
            x[V.slot[c] * HOLDERS + MEMORY] = R.kitty[c]


# ----------------------------------------------------------- bidding, kitty, friends

cdef void _encode_setup(Round* R, int seat, Trump* T, View* V, uint8_t* x) noexcept nogil:
    """Hand under trump T, and the table: the first 3 * SLOTS + 60 features and the last block."""
    cdef int8_t cnt[MAXI]
    cdef int es, i, v, pairs, runs
    cdef uint8_t* last = x + SETUP_DIM_3
    _house(R, last)
    last[10] = _flag(R.H.bidding == 1)
    last[11] = _flag(R.H.bidding == 2)
    last[12] = _flag(R.H.joker_bids == 1)
    last[13] = _flag(R.H.joker_bids == 2)
    last[14] = _flag(R.H.joker_bids == 3)
    last[15] = _flag(R.H.reinforce == 1)
    last[16] = _flag(R.H.reinforce == 2)
    last[17] = _flag(R.H.kitty_bid == 1)
    last[18] = _flag(R.H.friend_cards == 2 and R.ff)
    last[19] = _flag(R.H.friend_cards == 3 and R.ff)
    _fourth(V, R.hand[seat], last + 24)
    _thermo(V, R.hand[seat], 3, x)
    x += 3 * SLOTS
    x[T.rank] = ONE
    x[13] = _flag(T.suit < 0)
    x[14 + R.n - 4] = ONE
    x[19 + R.d - 2] = ONE
    x[22] = _flag(R.ff)
    x[23] = _q(R.hn[seat], 25)
    x[24] = _flag(R.phase == DRAW)
    x[25] = _flag(R.phase == BURY)
    x[26] = _flag(R.phase == CALL)
    x[27] = _flag(R.open_seat)
    x[28] = _flag(seat == R.landlord)
    x[29] = _flag(R.landlord >= 0 and seat != R.landlord and not R.ff
                  and (seat - R.landlord) % 2 == 0)
    x += 30
    for es in range(NES):
        v = suit_counts(T, R.hand[seat], es, cnt)
        pairs = 0
        runs = 0
        for i in range(T.n[es]):
            if cnt[i] > 1:
                pairs += 1
                if T.nsucc[es][i] and cnt[T.succ[es][i][0]] > 1:
                    runs += 1
        x[V.suit[es]] = _q(v, 10)
        x[NES + V.suit[es]] = _q(pairs, 4)
        x[2 * NES + V.suit[es]] = _q(runs, 2)
        x[3 * NES + V.suit[es]] = _flag(v == 0)
    v = 0
    for i in range(NCARD):
        v += R.hand[seat][i] * card_points(i)
    x[20] = _q(v, 60)


cdef void encode_bid(Round* R, int seat, Bid* b, uint8_t* x) noexcept nogil:
    """The hand as it would play under the trump that stands after this bid or pass."""
    cdef Trump T
    cdef View V
    cdef Bid* top = b if b.count else &R.bid
    cdef int who
    memset(x, 0, SETUP_DIM)
    trump_init(&T, R.rank, -1 if top.seat < 0 or top.card >= SMALL_JOKER else top.card // 13)
    _make_view(&T, R.hand[seat], &V)
    _encode_setup(R, seat, &T, &V, x)
    x += 3 * SLOTS + 60
    x[0] = _flag(b.count > 0)
    x[1] = _flag(top.seat < 0)
    x[2] = _q(top.count, 2) if top.seat >= 0 else 0
    if top.seat >= 0:
        who = top.seat
        x[3] = _flag(who == seat)
        x[4] = _flag(who != seat and not R.ff and (who - seat) % 2 == 0)
        x[5] = _flag(top.card == SMALL_JOKER)
        x[6] = _flag(top.card > SMALL_JOKER)
        x[7] = _flag(who == R.landlord)
    x[8] = _q(R.drawn, R.ncards - R.ksize)
    x[9] = _flag(R.drawn == R.ncards - R.ksize)


cdef void encode_bury(Round* R, int card, uint8_t* x) noexcept nogil:
    cdef View V
    cdef int c, es = R.T.es[card], s = R.landlord
    cdef int8_t cnt[MAXI]
    memset(x, 0, SETUP_DIM)
    _make_view(&R.T, R.hand[s], &V)
    _encode_setup(R, s, &R.T, &V, x)
    x += 3 * SLOTS + 70
    x[V.slot[card]] = ONE
    for c in range(NCARD):
        x[SLOTS + V.slot[c]] = _q(R.kitty[c], 2)
    x += 2 * SLOTS
    x[0] = _q(R.ksize - R.buried, 8)
    x[1] = _q(card_points(card), 10)
    x[2] = _flag(es == TRUMP)
    x[3] = _flag(R.hand[s][card] > 1)
    x[4] = _q(suit_counts(&R.T, R.hand[s], es, cnt), 10)
    x[5] = _q(R.T.pos[card], 12)


cdef void encode_call(Round* R, int card, int skip, uint8_t* x) noexcept nogil:
    cdef View V
    cdef int i, s = R.landlord
    memset(x, 0, SETUP_DIM)
    _make_view(&R.T, R.hand[s], &V)
    _encode_setup(R, s, &R.T, &V, x)
    x += 3 * SLOTS + 70 + 2 * SLOTS + 6
    x[V.slot[card]] = ONE
    x[SLOTS + skip] = ONE
    x[SLOTS + 4] = _q(R.hand[s][card], 2)
    x[SLOTS + 5] = _flag(R.hand[s][card] > skip)
    for i in range(R.called):
        x[SLOTS + 6 + i] = _flag(R.fcard[i] == card)


# ------------------------------------------------------------------ Python interface

DIMS = {"play_state": PLAY_STATE, "play_action": PLAY_ACTION, "setup": SETUP_DIM, "one": ONE}
BELIEF_DIMS = (SLOTS, HOLDERS)
DIMS_3 = {"play_state": PLAY_STATE_3, "play_action": PLAY_ACTION_3, "setup": SETUP_DIM_3}


def state_features(Table table, int seat, int tier):
    """Encoded play-phase state for one seat (for tests and inspection)."""
    cdef Context C
    out = np.zeros(PLAY_STATE, np.uint8)
    cdef uint8_t[::1] x = out
    table._seat(seat)
    if table.phase != "play":
        raise ValueError("not in the play phase")
    encode_state(&table.R, seat, tier, &C, &x[0])
    return out


def play_features(Table table, cards, int tier):
    """Encoded candidate play for the seat to act."""
    cdef Context C
    cdef Play p
    cdef uint8_t s[PLAY_STATE]
    out = np.zeros(PLAY_ACTION, np.uint8)
    cdef uint8_t[::1] x = out
    if not table.is_legal(cards):
        raise ValueError("illegal play")
    table._play(cards, &p)
    encode_state(&table.R, table.R.turn, tier, &C, s)
    encode_play(&table.R, table.R.turn, &C, &p, &x[0])
    return out
