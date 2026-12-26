"""One round of shengji: drawing and bidding, the kitty, friends, tricks and scoring.

The `cdef` functions run without the GIL and drive self-play and search. `Table`
wraps the same state for Python and validates everything it is given.

Bidding, kitty and scoring rules follow https://robertying.com/shengji/rules.html
and the settings of https://github.com/rbtying/shengji (MIT), see shengji_bot/house.py.
"""

import secrets

from shengji_bot.house import COLUMNS, PAGE

from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.string cimport memcpy, memset

from shengji_bot.engine.rules cimport (
    BIG_JOKER,
    MAXD,
    MAXP,
    SMALL_JOKER,
    RAINBOW,
    TRUMP,
    beatable,
    beats,
    cache_free,
    cache_new,
    card_points,
    format_from_play,
    is_bomb,
    is_legal_follow,
    is_legal_lead,
    play_counts,
    reading_format,
    readings,
    set_winner,
    trump_init,
)


cdef inline uint64_t rnd(Rng* g) noexcept nogil:  # splitmix64
    cdef uint64_t z
    g.s += 0x9E3779B97F4A7C15ULL
    z = g.s
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline int rnd_below(Rng* g, int n) noexcept nogil:
    return <int>(((rnd(g) >> 32) * <uint64_t>n) >> 32)


cdef inline double rnd_unit(Rng* g) noexcept nogil:
    return (rnd(g) >> 11) * (1.0 / 9007199254740992.0)


# --------------------------------------------------------------------------- set-up

cdef int friends(int n) noexcept nogil:
    return n // 2 - 1


cdef enum:
    BAD_KITTY = 1
    BAD_REMOVAL = 2
    BAD_RANK = 3
    BAD_STEP = 4


cdef int _make_deck(Round* R) noexcept nogil:
    """Choose the cards and the size of the kitty. Returns 0 or what is wrong with the rules."""
    cdef House* H = &R.H
    cdef int i, r, s, c, low, n = 0, total = 0, least = 12, remove, size, full = 0
    cdef bint bad[13]
    for c in range(NCARD):
        R.copies[c] = R.d
    for i in range(R.d):
        low = (H.lowest[i // 8] >> (4 * (i % 8))) & 15 if i < 16 else 0
        if low < least:
            least = low
            full = 0
        full += low == least
        for r in range(low):
            for s in range(4):
                R.copies[s * 13 + r] -= 1
    R.copies[SMALL_JOKER] -= min(R.d, H.no_small)
    R.copies[BIG_JOKER] -= min(R.d, H.no_big)
    for c in range(NCARD):
        n += R.copies[c]
        total += R.copies[c] * card_points(c)
    R.total = total
    R.S.step = R.d * (20 + H.step) + H.step_extra
    R.S.need = R.S.step * (2 + H.turnover)
    R.S.free = R.S.need + R.S.step * (1 + H.deadzone)
    R.S.even = H.even
    R.S.uncapped = H.uncapped
    if R.S.step <= (0 if H.even else 5) or R.S.step > total or R.S.step % 5:
        return BAD_STEP
    for i in range(R.n):
        if (R.open_seat or i == R.landlord) and R.ranks[i] < 13 and R.copies[R.ranks[i]] == 0:
            return BAD_RANK
    if H.kitty == 0:
        size = n % R.n
        if size == 0:
            size = R.n
        if size < 5:
            size += R.n
    else:
        size = H.kitty - 1
        # Take out low cards until the rest deals evenly, but not a rank that somebody needs.
        r = least
        if R.open_seat:
            memset(bad, 0, sizeof(bad))
            bad[3] = bad[8] = bad[11] = True
            for i in range(R.n):
                if R.ranks[i] < 13:
                    bad[R.ranks[i]] = True
            while r < 13 and bad[r]:
                r += 1
            if r == 13:
                r = least
        elif R.ranks[R.landlord] == least and least < 12:
            r += 1
        remove = (n - size) % R.n if size < n else 0
        if remove > 4 * full:
            return BAD_REMOVAL
        for i in range(remove):
            c = (3 - i % 4) * 13 + r
            if R.copies[c] == 0:
                return BAD_REMOVAL
            R.copies[c] -= 1
        n -= remove
    if size > n - R.n:
        return BAD_KITTY
    R.ncards = n
    R.ksize = size
    return 0


cdef void _shuffle(Round* R, Rng* g) noexcept nogil:
    cdef int i = 0, j, c, k
    cdef uint8_t t
    for k in range(R.d):
        for c in range(NCARD):
            if R.copies[c] > k:
                R.deck[i] = c
                i += 1
    for i in range(R.ncards - 1, 0, -1):
        j = rnd_below(g, i + 1)
        t = R.deck[i]
        R.deck[i] = R.deck[j]
        R.deck[j] = t


cdef void round_init(Round* R, House* rules, int n, int d, int ff, int8_t* ranks, int landlord,
                     Rng* g) noexcept nogil:
    """Shuffle. landlord=-1 means the bid decides, as in the first round of a match."""
    cdef House H = rules[0]
    cdef int8_t own[MAXN]
    cdef int i
    memcpy(own, ranks, MAXN)
    memset(R, 0, sizeof(Round))
    R.H = H
    R.n = n
    R.d = d
    R.ff = ff
    memcpy(R.ranks, own, MAXN)
    R.landlord = landlord
    R.burier = landlord
    R.open_seat = landlord < 0
    R.rank = R.ranks[max(0, landlord)]
    _make_deck(R)
    _shuffle(R, g)
    R.starter = landlord if landlord >= 0 else rnd_below(g, n)
    R.bid.seat = -1
    R.first_bid = -1
    for i in range(MAXN):
        R.asked[i] = -1
        R.bade[i] = -1
    R.phase = DRAW


# ----------------------------------------------------------------- drawing and bidding

cdef int bid_rank(Round* R, int seat) noexcept nogil:
    """The rank whose cards a seat bids with."""
    return R.ranks[seat] if R.open_seat else R.rank


cdef int _joker_minimum(Round* R, int rank, int card) noexcept nogil:
    """Jokers needed for a no-trump bid."""
    if R.H.joker_bids == 0:
        return 1 if rank == 13 else 2
    if R.H.joker_bids == 3:
        return MAXD + 1
    return R.d - (R.H.joker_bids == 2 and card == BIG_JOKER)


cdef bint _outbids(Round* R, int card, int count) noexcept nogil:
    """Whether a bid by somebody else beats the top bid."""
    cdef Bid* top = &R.bid
    if top.seat < 0 or count != top.count:
        return top.seat < 0 or count > top.count
    if R.H.bidding == 2:
        return False
    if card >= SMALL_JOKER or top.card >= SMALL_JOKER:
        return card >= SMALL_JOKER and card > top.card
    # Suits rank spades, hearts, clubs, diamonds, and only for pairs or more.
    return (R.H.bidding == 1 and count > 1
            and _suit_rank(card // 13) > _suit_rank(top.card // 13))


cdef inline int _suit_rank(int suit) noexcept nogil:
    return 3 - suit if suit < 2 else suit - 2


cdef int bid_options(Round* R, int seat, Bid* out) noexcept nogil:
    cdef int i, card, k, m = 0, rank = bid_rank(R, seat)
    cdef bint joker, ok
    cdef Bid* top = &R.bid
    if R.rank == 13 and not R.open_seat:
        return 0  # there is nothing to choose
    for i in range(6):
        joker = i >= 4
        if not joker and rank == 13:
            continue
        card = SMALL_JOKER + i - 4 if joker else i * 13 + rank
        for k in range(1, R.hand[seat][card] + 1):
            if top.seat == seat and R.H.reinforce != 1:
                ok = card == top.card and k > top.count
            else:
                ok = _outbids(R, card, k) and not (joker and k < _joker_minimum(R, rank, card))
                if R.H.reinforce == 2 and top.seat >= 0 and card == R.bade[seat]:
                    # Bots need more cards than before, or two of them could go on forever.
                    ok = ok or (k == top.count and top.card < SMALL_JOKER
                                and (R.loose or k > R.bade_n[seat]))
            if not ok:
                continue
            out[m].seat = seat
            out[m].card = card
            out[m].count = k
            m += 1
    return m


# Spades, hearts, diamonds, clubs.
cdef int[4] KITTY_ORDER = [3, 4, 2, 1]


cdef int _kitty_bid(Round* R) noexcept nogil:
    """The kitty card that names trump when nobody bid. Everyone sees the cards turned up."""
    cdef int i, c, best, tail = R.ncards - R.ksize
    if R.ksize == 0:
        return BIG_JOKER
    best = R.deck[tail]
    if R.H.kitty_bid == 0:
        R.turned[best] += 1
        return best
    for i in range(tail, R.ncards):
        c = R.deck[i]
        R.turned[c] += 1
        if c >= SMALL_JOKER or c % 13 == R.rank:
            return c
        # Otherwise the last card in the reference's sorting order, which goes by suit.
        if KITTY_ORDER[c // 13] > KITTY_ORDER[best // 13]:
            best = c
    return best


cdef void _take_kitty(Round* R, Rng* g) noexcept nogil:
    cdef int i, c, tail = R.ncards - R.ksize
    if R.landlord < 0:
        R.landlord = R.starter if R.bid.seat < 0 else (
            R.first_bid if R.H.first_bidder else R.bid.seat)
        R.rank = R.ranks[R.landlord]
    R.burier = R.landlord
    if R.rank == 13:
        c = BIG_JOKER
    else:
        c = R.bid.card if R.bid.seat >= 0 else _kitty_bid(R)
    trump_init(&R.T, R.rank, -1 if c >= SMALL_JOKER else c // 13, &R.H.P)
    for i in range(tail, R.ncards):
        R.hand[R.landlord][R.deck[i]] += 1
    R.hn[R.landlord] += R.ksize
    for i in range(R.n):
        if R.ff:
            R.team[i] = 1 if i == R.landlord else -1
        else:
            R.team[i] = (i - R.landlord) % 2 == 0
    R.nf = 0 if not R.ff else R.H.friends if R.H.friends else friends(R.n)
    _open_kitty(R)


cdef void _open_kitty(Round* R) noexcept nogil:
    R.phase = BURY
    R.turn = R.burier
    if R.ksize == 0:
        _buried(R)


cdef enum:
    MAX_REDEALS = 20
    MOST = 100      # levels, to fit the field


cdef bint _ask_round(Round* R) noexcept nogil:
    """Find the next seat that could still bid, until all have passed since the last bid."""
    cdef Bid opts[MAXB]
    cdef int seat, first = R.burier + 1 if R.phase == STEAL else R.starter
    while R.closing < R.n:
        seat = (first + R.closing) % R.n
        if bid_options(R, seat, opts):
            R.turn = seat
            return True
        R.closing += 1
    return False


cdef void round_draw(Round* R, Rng* g) noexcept nogil:
    """Deal until somebody has a bid worth asking about, or drawing is over."""
    cdef int seat, card, redeals, loose, tail = R.ncards - R.ksize
    cdef Bid opts[MAXB]
    while R.drawn < tail:
        seat = (R.starter + R.drawn) % R.n
        card = R.deck[R.drawn]
        R.drawn += 1
        R.hand[seat][card] += 1
        R.hn[seat] += 1
        # Ask when the choice changed, and now and then as the hand takes shape.
        # After the last card everybody is asked below.
        if R.drawn < tail and (card >= SMALL_JOKER or card % 13 == bid_rank(R, seat)
                or R.asked[seat] != R.bid_no
                or R.hn[seat] % 5 == 0):
            if bid_options(R, seat, opts):
                R.turn = seat
                return
    if _ask_round(R):
        return
    if (R.bid.seat < 0 and R.redeals < MAX_REDEALS
            and (R.landlord < 0 or (R.ksize == 0 and R.rank < 13))):
        # Nobody bid, and there is no landlord to turn up kitty cards, or no kitty: deal
        # again. The limit keeps players who never bid from dealing forever; after it, the
        # first to draw becomes landlord.
        redeals = R.redeals + 1
        loose = R.loose
        round_init(R, &R.H, R.n, R.d, R.ff, R.ranks, R.landlord, g)
        R.redeals = redeals
        R.loose = loose
        round_draw(R, g)
        return
    _take_kitty(R, g)


cdef void apply_bid(Round* R, Bid* b, Rng* g) noexcept nogil:
    """Record a bid (or a pass, count == 0) by the seat to act and keep dealing."""
    cdef int seat = R.turn
    cdef bint dealt = R.drawn == R.ncards - R.ksize
    if b.count:
        R.bid = b[0]
        R.bade[seat] = b.card
        R.bade_n[seat] = b.count
        if R.first_bid < 0:
            R.first_bid = seat
        R.bid_no += 1
        R.known[seat][b.card] = max(R.known[seat][b.card], b.count)
        R.closing = 0
    R.asked[seat] = R.bid_no
    if (dealt or R.phase == STEAL) and not b.count:
        R.closing += 1
    if R.phase == STEAL:
        _offer_kitty(R)
    else:
        round_draw(R, g)


# --------------------------------------------------------------------- kitty, friends

cdef void _start_play(Round* R) noexcept nogil:
    R.phase = PLAY
    R.leader = R.landlord
    R.turn = R.landlord
    R.winner = R.landlord


cdef void _settled(Round* R) noexcept nogil:
    """Trumps and the kitty are final."""
    if R.nf:
        R.phase = CALL
        R.turn = R.landlord
    else:
        _start_play(R)


cdef void _offer_kitty(Round* R) noexcept nogil:
    """Let everyone outbid the last bid; the winner takes the kitty and changes trumps."""
    cdef int c, seat
    if _ask_round(R):
        return
    if R.bid_no == R.before:
        _settled(R)
        return
    seat = R.bid.seat
    c = R.bid.card
    trump_init(&R.T, R.rank, -1 if c >= SMALL_JOKER or R.rank == 13 else c // 13, &R.H.P)
    R.burier = seat
    for c in range(NCARD):
        R.hand[seat][c] += R.kitty[c]
    memset(R.kitty, 0, NCARD)
    R.hn[seat] += R.ksize
    R.buried = 0
    _open_kitty(R)


cdef void _buried(Round* R) noexcept nogil:
    if R.H.steal and R.bid.seat >= 0:
        R.phase = STEAL
        R.before = R.bid_no
        R.closing = 0
        _offer_kitty(R)
    else:
        _settled(R)


cdef void apply_bury(Round* R, int card) noexcept nogil:
    R.hand[R.burier][card] -= 1
    R.hn[R.burier] -= 1
    R.kitty[card] += 1
    R.buried += 1
    if R.buried == R.ksize:
        _buried(R)


cdef bint call_ok(Round* R, int card, int skip) noexcept nogil:
    cdef int i, r = card % 13
    if not (0 <= card < NCARD and 0 <= skip < R.d):
        return False
    if R.H.friend_cards != 1 and R.T.es[card] == TRUMP:
        return False
    if R.H.friend_cards == 2 and (r == 12 or (R.rank == 12 and r == 11)):
        return False
    if R.H.friend_cards == 3 and card_points(card) and not (R.rank == 12 and r == 11):
        return False
    for i in range(R.called):
        if R.fcard[i] == card and R.fskip[i] == skip:
            return False
    return True


cdef void apply_call(Round* R, int card, int skip) noexcept nogil:
    R.fcard[R.called] = card
    R.fskip[R.called] = skip
    R.fseat[R.called] = -1
    R.called += 1
    if R.called == R.nf:
        _start_play(R)


# ------------------------------------------------------------------------- the tricks

cdef int attack_points(Round* R) noexcept nogil:
    cdef int i, t = 0
    for i in range(R.n):
        if R.team[i] == 0:
            t += R.pts[i] - R.fines[i]
        elif R.team[i] == 1:
            t += R.fines[i]
    return t


cdef int level_delta(Scale* S, int points) noexcept nogil:
    """Levels won by the defenders; zero or less once the attackers take over."""
    cdef int turnover = S.need // S.step, levels
    if points >= S.need:
        levels = 0 if points < S.free else (S.free - points) // S.step - 1
    elif points >= S.step or S.even:
        levels = turnover - points // S.step if points >= 0 else (
            turnover + (S.step - 1 - points) // S.step)
    elif points >= 5:
        levels = turnover
    else:  # nothing, or less than that after fines
        levels = turnover + 1 + (4 - points) // S.step
    return levels if S.uncapped else max(-3, min(3, levels))


cdef int _pending_fine(Round* R, int seat) noexcept nogil:
    """A failed throw costs points only once its trick is over."""
    return 10 if R.H.throw_penalty and R.played and R.thrown and seat == R.leader else 0


cdef bint _decided(Round* R) noexcept nogil:
    """Whether the points still out cannot change the result, leaving the kitty aside."""
    cdef int i, left = R.total, now = 0, after, levels, fine
    for i in range(R.n):
        left -= R.pts[i]
        fine = R.fines[i] - _pending_fine(R, i)
        now += fine if R.team[i] == 1 else R.pts[i] - fine
    levels = level_delta(&R.S, now)
    for i in range(1, 1000):
        after = now + 5 * i
        if after > now + left:
            break
        if level_delta(&R.S, after) != levels or (after < R.S.need) != (now < R.S.need):
            return False
    return True


cdef int _objection(Round* R) noexcept nogil:
    """The unit of a throw that somebody can beat, or -1."""
    cdef int k, i
    for k in range(1, R.n):
        i = beatable(&R.T, R.hand[(R.leader + k) % R.n], &R.lead)
        if i >= 0:
            return i
    return -1


cdef void _fail_throw(Round* R, Play* p, int i) noexcept nogil:
    """Lead only unit i. Everyone saw the rest."""
    cdef int j, w
    cdef Play kept
    cdef uint8_t shown[NCARD]
    play_counts(p, shown)
    for j in range(NCARD):
        R.known[R.leader][j] = max(R.known[R.leader][j], shown[j])
    kept.n = 0
    if R.lead.suit == RAINBOW:
        for j in range(p.n):
            if p.c[j] % 13 == R.lead.u[i].c[0] % 13:
                kept.c[kept.n] = p.c[j]
                kept.n += 1
    else:
        for j in range(R.lead.u[i].len):
            for w in range(R.lead.u[i].w):
                kept.c[kept.n] = R.lead.u[i].c[j]
                kept.n += 1
    R.thrown = p.n - kept.n
    if R.H.throw_penalty:
        R.fines[R.leader] += 10
    R.lead.u[0] = R.lead.u[i]
    R.lead.nu = 1
    R.lead.size = kept.n
    p[0] = kept


cdef void _note_follow(Round* R, int seat, Play* p) noexcept nogil:
    """What the table learns from how a player followed."""
    cdef int i, need = 0, have = 0, in_suit = 0, widest = 1, s = R.lead.suit
    cdef uint8_t c[NCARD]
    if s == RAINBOW:
        return
    for i in range(p.n):
        if R.T.es[p.c[i]] == s:
            in_suit += 1
    if in_suit < p.n:
        # A bomb may be played although the player could have followed.
        if not (is_bomb(&R.T, p) and (R.H.P.bombs == 1 or R.T.es[p.c[0]] == TRUMP)):
            R.voids[seat][s] = 1
            R.nopair[seat][s] = 1
        return
    if R.H.P.protect not in (0, 2):
        return  # they may be keeping a longer tuple, or need not show anything
    for i in range(R.lead.nu):
        widest = max(widest, R.lead.u[i].w)
        if R.lead.u[i].w == 2:
            need += R.lead.u[i].len
    if widest != 2:
        return
    memset(c, 0, NCARD)
    for i in range(p.n):
        c[p.c[i]] += 1
        if c[p.c[i]] % 2 == 0:
            have += 1
    if have < need:
        R.nopair[seat][s] = 1


cdef void _finish(Round* R) noexcept nogil:
    cdef int i, k = 0, big = 0
    R.att = attack_points(R)
    if R.team[R.winner] == 0 and not R.early:
        for i in range(NCARD):
            k += R.kitty[i] * card_points(i)
        for i in range(R.lead.nu):
            big = max(big, R.lead.u[i].w * R.lead.u[i].len)
        R.bonus = k * (1 << min(big, 20) if R.H.power else 2 * big)
        R.att += R.bonus
    R.delta = max(-MOST, min(MOST, level_delta(&R.S, R.att)))
    R.defended = R.att < R.S.need
    # Rank jack, and the attackers won the last trick with a single jack.
    R.fallen = R.H.jacks and R.rank == 9 and R.jack and R.team[R.jack - 1] == 0
    if R.H.bonus and R.ff and R.defended:
        k = 0
        for i in range(R.n):
            k += R.team[i] == 1
        R.delta += k < R.nf + 1
    R.phase = DONE


cdef void _sort_play(Trump* T, Play* p) noexcept nogil:
    cdef int i, j
    cdef uint8_t c
    for i in range(1, p.n):
        c = p.c[i]
        j = i
        while j > 0 and T.order_all[p.c[j - 1]] > T.order_all[c]:
            p.c[j] = p.c[j - 1]
            j -= 1
        p.c[j] = c


cdef void _end_trick(Round* R) noexcept nogil:
    cdef int k, i, f, s, open_calls = 0
    cdef Play p
    if R.ff:
        for k in range(R.n):
            s = (R.leader + k) % R.n
            p = R.plays[s]
            if R.H.single_join and p.n > 1:
                _sort_play(&R.T, &p)  # the first friend card to count makes the others void
            for i in range(p.n):
                for f in range(R.nf):
                    if R.fcard[f] != p.c[i]:
                        continue
                    if R.fskip[f]:
                        R.fskip[f] -= 1
                    elif R.fseat[f] < 0 and not (R.H.single_join and R.team[s] == 1):
                        R.fseat[f] = s
                        R.team[s] = 1
        for f in range(R.nf):
            open_calls += R.fseat[f] < 0
        if open_calls == 0 or R.hn[R.leader] == 0:
            for s in range(R.n):
                if R.team[s] < 0:
                    R.team[s] = 0
    p = R.plays[R.winner]
    R.jack = 1 + R.winner if p.n == 1 and p.c[0] < SMALL_JOKER and p.c[0] % 13 == 9 else 0
    R.pts[R.winner] += R.tpts
    R.tricks += 1
    if R.hn[R.leader] == 0:
        _finish(R)
        return
    R.leader = R.winner
    R.turn = R.winner
    R.played = 0
    R.tpts = 0


cdef void apply_play(Round* R, Play* p) noexcept nogil:
    """Play cards for the seat to act. The play must already be known to be legal."""
    if R.played == 0:
        format_from_play(&R.T, p, &R.lead)
        _put_down(R, p, _objection(R) if R.lead.nu > 1 else -1)
    else:
        _put_down(R, p, -1)


cdef void _put_down(Round* R, Play* play, int failed) noexcept nogil:
    """apply_play once R.lead is set, and it is known which unit of a throw fails, if any."""
    cdef int seat = R.turn, i, c
    cdef Play p = play[0]
    cdef Format out
    if R.played == 0:
        R.thrown = 0
        if failed >= 0:
            _fail_throw(R, &p, failed)
        set_winner(&R.lead, &p, &R.win)
        R.winner = seat
        if R.lead.suit < NES:
            R.rounds[R.lead.suit] += 1
    else:
        if beats(&R.T, &R.lead, &R.win, &p, &out):
            R.win = out
            R.winner = seat
        _note_follow(R, seat, &p)
    for i in range(p.n):
        c = p.c[i]
        R.hand[seat][c] -= 1
        R.seen[c] += 1
        R.by[seat][c] += 1
        if R.known[seat][c]:
            R.known[seat][c] -= 1
        R.tpts += card_points(c)
    R.hn[seat] -= p.n
    R.plays[seat] = p
    R.played += 1
    if R.played == R.n:
        _end_trick(R)
    else:
        R.turn = (seat + 1) % R.n


# ------------------------------------------------------------------ Python interface

PHASES = ("draw", "bury", "call", "play", "done", "steal")
MAX_PLAYERS, MAX_DECKS = MAXN, MAXD


cdef list _cards(uint8_t* counts):
    return [c for c in range(NCARD) for _ in range(counts[c])]


def levels_for(int attack_points, int decks, bint uncapped=False, house=None):
    """Levels won by the defenders for this score (negative: won by the attackers)."""
    cdef Round R
    cdef House H
    cdef int8_t ranks[MAXN]
    cdef Rng g
    memset(ranks, 13, MAXN)
    cdef int players = 4 if decks <= 4 else MAXN
    read_house(&H, (house or PAGE).row(), players, decks, False, (13,))
    if house is None:
        H.uncapped = uncapped
    g.s = 0
    round_init(&R, &H, players, decks, False, ranks, 0, &g)
    return level_delta(&R.S, attack_points)


def check_house(house, int players, int decks, bint finding_friends, ranks=None):
    """Raise ValueError unless these house rules (or their row) fit this table.

    `ranks` are the ranks that will be played, if some are missing from the decks."""
    cdef House H
    row = house.row() if hasattr(house, "row") else house
    read_house(&H, row, players, decks, finding_friends, ranks)


cdef int read_house(House* H, row, int players, int decks, bint ff, ranks) except -1:
    """Check and store HouseRules.row(). `ranks`: that of the landlord, or of every player."""
    cdef Round R
    cdef int i, f, bad
    if len(row) != HOUSE:
        raise ValueError(f"house rules have {HOUSE} numbers, not {len(row)}")
    if not (4 <= players <= MAXN and 1 <= decks <= min(MAXD, players)):
        raise ValueError(f"supported: 4-{MAXN} players, and 1 deck up to one per player")
    if players % 2 and not ff:
        raise ValueError("an odd number of players needs to find friends")
    row = [int(v) for v in row]
    f = row[0]
    if ff and not 0 <= f <= min(MAXF, players - 2):
        raise ValueError(f"name 1 to {min(MAXF, players - 2)} friends at this table")
    H.friends = f
    H.kitty = min(row[1], 30000)
    H.power, H.throw_penalty, H.bonus, H.uncapped, H.single_join, H.first_bidder = row[2:8]
    H.bidding, H.joker_bids, H.reinforce, H.kitty_bid, H.friend_cards = row[8:13]
    H.P.protect, H.P.throw_win, H.P.width, H.P.length, H.P.bombs, H.P.rainbow = row[13:19]
    H.jacks, H.steal, H.step, H.step_extra, H.turnover, H.deadzone, H.even = row[19:26]
    H.lowest[0], H.lowest[1], H.no_small, H.no_big = row[26:30]
    if any(row[26 + i // 8] >> (4 * (i % 8)) & 15 for i in range(decks, 16)) or max(
            row[28:30]) > decks:
        raise ValueError(f"these rules change more than {decks} decks")
    memset(&R, 0, sizeof(Round))
    R.H = H[0]
    R.n = players
    R.d = decks
    ranks = (13,) if ranks is None else ranks
    R.open_seat = len(ranks) > 1
    for i in range(players):
        R.ranks[i] = ranks[i % len(ranks)]
    bad = _make_deck(&R)
    if bad == BAD_KITTY:
        raise ValueError("a kitty of this size leaves no cards to deal")
    if bad == BAD_REMOVAL:
        raise ValueError("a kitty of this size takes too many cards out of the decks")
    if bad == BAD_RANK:
        raise ValueError("the decks lack the cards of a rank that is played")
    if bad == BAD_STEP:
        raise ValueError(
            f"{R.S.step} points per level will not do: it takes a multiple of 5 above"
            f" {0 if R.S.even else 5} and up to the {R.total} points in the decks")
    return 0


assert COLUMNS == HOUSE


cdef class Table:
    """A round that checks every action. Seats are 0..players-1 in playing order.

    landlord=None opens a new match: whoever wins the bid becomes the landlord. The players
    may then have different `ranks`, and everyone bids with cards of their own.
    """

    def __cinit__(self, *args, **kwargs):
        self._viewer = -1
        self.cache = cache_new()
        if self.cache == NULL:
            raise MemoryError

    def __dealloc__(self):
        cache_free(self.cache)

    def __init__(self, int players=4, int decks=2, bint finding_friends=False, int rank=0,
                 landlord=None, seed=None, house=PAGE, ranks=None):
        cdef House H
        cdef int8_t own[MAXN]
        cdef int i
        ranks = [rank] * players if ranks is None else list(ranks)
        if len(ranks) != players or any(not 0 <= r <= 13 for r in ranks):
            raise ValueError("a rank per player, from 0 (two) to 12 (ace), or 13 (no-trump)")
        if landlord is not None and not 0 <= landlord < players:
            raise ValueError("landlord must be a seat")
        read_house(&H, house.row(), players, decks, finding_friends,
                   ranks if landlord is None else ranks[landlord:landlord + 1])
        self.g.s = secrets.randbits(63) if seed is None else seed & (2**64 - 1)
        self._log = []
        self._undo = []
        memset(own, 0, MAXN)
        for i in range(players):
            own[i] = ranks[i]
        round_init(&self.R, &H, players, decks, finding_friends, own,
                   -1 if landlord is None else landlord, &self.g)
        self.R.loose = True
        round_draw(&self.R, &self.g)

    @classmethod
    def from_hands(cls, hands, kitty, *, int rank, suit, int landlord=0, int decks=2,
                   calls=None, house=PAGE):
        """Start at the first trick with known cards. `calls` (friends) implies finding friends."""
        cdef Table t = cls(len(hands), decks, calls is not None, rank, landlord, 0, house)
        cdef Round* R = &t.R
        cdef int s, c
        if suit is not None and (rank == 13 or not 0 <= suit < 4):
            raise ValueError("suit must be 0..3 or None, and None at the no-trump rank")
        deck = [*kitty, *(c for h in hands for c in h)]
        if any(not 0 <= c < NCARD for c in deck) or any(
                deck.count(c) > R.copies[c] for c in set(deck)):
            raise ValueError("cards do not come from these decks")
        if len({len(h) for h in hands}) != 1:
            raise ValueError("hands must be the same size")
        round_init(R, &R.H, R.n, decks, R.ff, R.ranks, landlord, &t.g)
        t._dealt(hands, kitty, suit, calls)
        return t

    def _dealt(self, hands, kitty, suit, calls):
        """Set the position at the first trick, after round_init."""
        cdef Round* R = &self.R
        cdef int s, c
        trump_init(&R.T, R.rank, -1 if suit is None else suit, &R.H.P)
        for s, hand in enumerate(hands):
            for c in hand:
                R.hand[s][c] += 1
            R.hn[s] = len(hand)
            R.team[s] = (1 if s == R.landlord else -1) if R.ff else (s - R.landlord) % 2 == 0
        for c in kitty:
            R.kitty[c] += 1
        R.drawn = R.ncards - R.ksize
        R.ksize = R.buried = len(kitty)
        R.turn = R.landlord
        if R.ff:
            R.nf = R.H.friends if R.H.friends else friends(R.n)
            R.phase = CALL
            for card, nth in calls:
                self.call(card, nth)
        else:
            _start_play(R)

    @classmethod
    def from_view(cls, int seat, hand, *, phase="play", int players=4, int decks=2,
                  bint finding_friends=False, int rank=0, ranks=None, landlord=None, suit=None,
                  bids=(), drawn=None, starter=None, kitty=None, burier=None, turned=(),
                  calls=(), house=PAGE):
        """The game as one player sees it, for bots that play somewhere else.

        Other hands are made up to fit what is known; bots never look at them. Ask
        `Player.choose` for a decision, and report every play with `record`.

        hand    the player's cards at the start of this phase, for "bury" with the kitty
        phase   "draw", "bury", "steal", "call" or "play" (at the first trick)
        bids    [(seat, card, count)] so far, in order
        drawn   how many cards have been drawn by everyone, in the draw phase
        kitty   the buried cards, if this player buried them; or else None
        burier  who did, if the kitty was stolen
        turned  kitty cards that everyone saw because nobody bid
        calls   [(card, nth)] naming friends
        """
        cdef Table t = cls(players, decks, finding_friends, rank, landlord, 0, house, ranks)
        cdef Round* R = &t.R
        cdef int s, c, i, k, lord, dealt
        cdef uint8_t left[NCARD]
        cdef Bid b
        if phase not in ("draw", "bury", "steal", "call", "play"):
            raise ValueError(f"no phase {phase!r} to look at")
        if not 0 <= seat < players:
            raise ValueError(f"no seat {seat}")
        round_init(R, &R.H, players, decks, finding_friends, R.ranks, R.landlord
                   if landlord is not None else -1, &t.g)
        R.loose = True
        t._viewer = seat
        dealt = R.ncards - R.ksize
        if phase == "draw":
            if starter is not None:
                R.starter = starter % players
            drawn = dealt if drawn is None else drawn
            if not 0 <= drawn <= dealt:
                raise ValueError(f"{dealt} cards are drawn in all")
            R.drawn = drawn
            for i in range(drawn):
                R.hn[(R.starter + i) % players] += 1
        else:
            for s in range(players):
                R.hn[s] = dealt // players
        for i, (s, c, k) in enumerate(bids):
            if not (0 <= s < players and 0 <= c < NCARD and 0 < k <= R.copies[c]):
                raise ValueError("bad bid")
            b.seat, b.card, b.count = s, c, k
            R.bid = b
            R.bade[s], R.bade_n[s] = c, k
            if i == 0:
                R.first_bid = s
            R.bid_no += 1
            R.known[s][c] = max(R.known[s][c], k)
        if phase != "draw":
            if R.landlord < 0:
                if not bids:
                    raise ValueError("say who the landlord is")
                R.landlord = R.first_bid if R.H.first_bidder else R.bid.seat
                R.rank = R.ranks[R.landlord]
            R.burier = R.landlord if burier is None else burier
            if suit is not None and (R.rank == 13 or not 0 <= suit < 4):
                raise ValueError("suit must be 0..3 or None, and None at the no-trump rank")
        if phase == "bury":
            R.burier = seat
            R.hn[seat] += R.ksize
        for c in turned:
            if not 0 <= c < NCARD:
                raise ValueError(f"bad card {c}")
            R.turned[c] += 1
        # Hand out the cards: own ones, shown ones, then the rest at random.
        hand, own = list(hand), list(kitty or ())
        if len(hand) != R.hn[seat]:
            raise ValueError(f"a hand has {R.hn[seat]} cards here, not {len(hand)}")
        if kitty is not None and (phase in ("draw", "bury") or len(own) != R.ksize):
            raise ValueError(f"the kitty has {R.ksize} cards, and only once it is buried")
        memcpy(left, R.copies, NCARD)
        for c in hand + own:
            if not 0 <= c < NCARD or left[c] == 0:
                raise ValueError("cards do not come from these decks")
            left[c] -= 1
        hands = [[] for _ in range(players)]
        hands[seat] = hand
        for s in range(players):
            if s == seat:
                for c in range(NCARD):
                    R.known[s][c] = min(R.known[s][c], hand.count(c))
                continue
            for c in range(NCARD):
                R.known[s][c] = min(R.known[s][c], left[c])
                hands[s] += [c] * R.known[s][c]
                left[c] -= R.known[s][c]
        rest = _cards(left)
        for i in range(len(rest) - 1, 0, -1):
            k = rnd_below(&t.g, i + 1)
            rest[i], rest[k] = rest[k], rest[i]
        for s in range(players):
            while len(hands[s]) < R.hn[s]:
                hands[s].append(rest.pop())
        for s in range(players):
            for c in hands[s]:
                R.hand[s][c] += 1
        if phase == "draw":
            # What nobody has drawn yet goes back to the deck.
            for i, c in enumerate(rest):
                R.deck[R.drawn + i] = c
            R.turn = seat
            return t
        lord = R.landlord
        trump_init(&R.T, R.rank, -1 if suit is None else suit, &R.H.P)
        for s in range(players):
            R.team[s] = (1 if s == lord else -1) if R.ff else (s - lord) % 2 == 0
        R.drawn = dealt
        R.nf = 0 if not R.ff else R.H.friends if R.H.friends else friends(R.n)
        if phase == "bury":
            R.phase = BURY
            R.turn = seat
            return t
        for c in own or rest:
            R.kitty[c] += 1
        R.buried = R.ksize
        if phase == "steal":
            R.phase = STEAL
            R.before = R.bid_no
            R.closing = (seat - R.burier - 1 + players) % players
            R.turn = seat
            return t
        _settled(R)
        if phase == "play":
            for card, nth in calls:
                t.call(card, nth)
            t._need(PLAY)
        return t

    # -- state --

    @property
    def players(self):
        return self.R.n

    @property
    def decks(self):
        return self.R.d

    @property
    def finding_friends(self):
        return bool(self.R.ff)

    @property
    def phase(self):
        """draw, bury, steal (bidding for the buried kitty), call, play or done."""
        return PHASES[self.R.phase]

    @property
    def turn(self):
        """Seat that must act now, or None when the round is over."""
        return None if self.R.phase == DONE else self.R.turn

    @property
    def rank(self):
        return self.R.rank

    @property
    def ranks(self):
        """The rank whose cards each player bids with, while there is no landlord."""
        return [self.R.ranks[i] for i in range(self.R.n)]

    @property
    def landlord(self):
        return None if self.R.landlord < 0 else self.R.landlord

    @property
    def opening(self):
        """Whether bidding decides who becomes the landlord."""
        return bool(self.R.open_seat)

    @property
    def burier(self):
        """Who has the kitty or buried it: the landlord, unless it was stolen."""
        return None if self.R.phase == DRAW else self.R.burier

    @property
    def deck(self):
        """Every card in play."""
        return _cards(self.R.copies)

    @property
    def deal(self):
        """(who draws first, cards in the order they are drawn, kitty), to replay a round."""
        cards = [self.R.deck[i] for i in range(self.R.ncards)]
        return self.R.starter, cards[:self.R.ncards - self.R.ksize], cards[
            self.R.ncards - self.R.ksize:]

    @property
    def drawn(self):
        """How many cards everyone has drawn so far."""
        return self.R.drawn

    @property
    def turned_up(self):
        """Kitty cards that everyone saw because nobody bid."""
        return _cards(self.R.turned)

    @property
    def trump_suit(self):
        """0..3, None for no trump suit. Only meaningful once drawing is over."""
        return None if self.R.phase == DRAW or self.R.T.suit < 0 else self.R.T.suit

    @property
    def top_bid(self):
        """(seat, card, count) or None."""
        b = self.R.bid
        return None if b.seat < 0 else (b.seat, b.card, b.count)

    @property
    def kitty_size(self):
        return self.R.ksize

    @property
    def calls(self):
        """[(card, copies still to be skipped, seat or None)] for each named friend."""
        R = &self.R
        return [(R.fcard[i], R.fskip[i], None if R.fseat[i] < 0 else R.fseat[i])
                for i in range(R.called)]

    @property
    def teams(self):
        """'defend', 'attack' or None (not revealed) per seat."""
        if self.R.phase == DRAW:
            return [None] * self.R.n
        return [{1: "defend", 0: "attack"}.get(self.R.team[i]) for i in range(self.R.n)]

    @property
    def points(self):
        """Points captured in tricks, per seat."""
        return [self.R.pts[i] for i in range(self.R.n)]

    @property
    def fines(self):
        """Points lost by failed throws, per seat."""
        return [self.R.fines[i] for i in range(self.R.n)]

    @property
    def attack_points(self):
        return self.R.att if self.R.phase == DONE else attack_points(&self.R)

    @property
    def trick(self):
        """[(seat, cards)] on the table, leader first."""
        R = &self.R
        if R.phase != PLAY:
            return []
        return [(s, sorted(R.plays[s].c[i] for i in range(R.plays[s].n)))
                for s in ((R.leader + k) % R.n for k in range(R.played))]

    @property
    def trick_winner(self):
        """Seat winning the current trick, or that won the last one."""
        return self.R.winner

    @property
    def history(self):
        """[(seat, cards)] for every play so far."""
        return list(self._log)

    @property
    def result(self):
        """Outcome once done: levels is positive for the defenders, negative for the attackers."""
        R = &self.R
        if R.phase != DONE:
            return None
        return {"defended": bool(R.defended), "levels": R.delta, "attack_points": R.att,
                "kitty_bonus": R.bonus, "back_to_two": bool(R.fallen), "early": bool(R.early)}

    def hand(self, int seat):
        self._seat(seat)
        return _cards(self.R.hand[seat])

    def kitty(self):
        """The buried cards. Only the `burier` may look before the round ends."""
        return _cards(self.R.kitty)

    def effective_suit(self, int card):
        """0..3, or 4 for trump."""
        if self.R.phase == DRAW or not 0 <= card < NCARD:
            raise ValueError("no trump yet, or bad card")
        return self.R.T.es[card]

    def strength(self, int card):
        self.effective_suit(card)
        return self.R.T.pos[card]

    # -- variations, for testing what bots can see --

    def with_hidden(self, hands, kitty):
        """A copy of this position with other cards in the hands and the kitty."""
        cdef Table t = Table()
        cdef Round* R = &t.R
        cdef int s, c
        self._need(PLAY)
        before = sorted(c for s in range(self.R.n) for c in self.hand(s)) + self.kitty()
        if sorted(before) != sorted([*(c for h in hands for c in h), *kitty]) or [
                len(h) for h in hands] != [self.R.hn[s] for s in range(self.R.n)]:
            raise ValueError("not a rearrangement of the hidden cards")
        t.R = self.R
        t.g = self.g
        t._log = list(self._log)
        memset(R.hand, 0, sizeof(R.hand))
        memset(R.kitty, 0, sizeof(R.kitty))
        for s in range(R.n):
            for c in hands[s]:
                R.hand[s][c] += 1
        for c in kitty:
            R.kitty[c] += 1
        return t

    def with_history_erased(self):
        """A copy in which nobody remembers the cards of completed tricks."""
        cdef Table t = self.with_hidden([self.hand(s) for s in range(self.R.n)], self.kitty())
        cdef int k, s, i
        memset(t.R.seen, 0, sizeof(t.R.seen))
        memset(t.R.by, 0, sizeof(t.R.by))
        memset(t.R.nopair, 0, sizeof(t.R.nopair))
        for k in range(t.R.played):
            s = (t.R.leader + k) % t.R.n
            for i in range(t.R.plays[s].n):
                t.R.seen[t.R.plays[s].c[i]] += 1
                t.R.by[s][t.R.plays[s].c[i]] += 1
        t._log = []
        return t

    # -- actions --

    cdef int _seat(self, int seat) except -1:
        if not 0 <= seat < self.R.n:
            raise ValueError(f"no seat {seat}")
        return 0

    cdef int _need(self, int phase) except -1:
        if self.R.phase != phase:
            raise ValueError(f"not possible in the {self.phase} phase")
        return 0

    def _bidding(self):
        if self.R.phase != STEAL:
            self._need(DRAW)

    def bids(self, seat=None):
        """[(card, count)] the seat to act, or any other, may bid."""
        cdef Bid out[MAXB]
        self._bidding()
        seat = self.R.turn if seat is None else seat
        self._seat(seat)
        return [(out[i].card, out[i].count) for i in range(bid_options(&self.R, seat, out))]

    def bid(self, int card, int count, seat=None):
        """Bid for the seat to act. Others may interrupt: give their seat."""
        cdef Bid b
        if (card, count) not in self.bids(seat):
            raise ValueError("illegal bid")
        self._remember(False)
        if seat is not None:
            self.R.turn = seat
        b.seat = self.R.turn
        b.card = card
        b.count = count
        apply_bid(&self.R, &b, &self.g)

    def _remember(self, bint fresh):
        """Keep the position for take_back, after dropping older ones if fresh."""
        if fresh:
            self._undo.clear()
        self._undo.append((PyBytes_FromStringAndSize(<char*>&self.R, sizeof(Round)), self.g.s))

    def take_back(self):
        """Undo the last bid or play, for players who may take them back.

        That is possible until the kitty is touched or the next trick is led. Everybody keeps
        in mind which cards they saw. Returns the seat that took back.
        """
        cdef uint8_t seen[NCARD]
        cdef int c, seat
        cdef const char* old
        if not self._undo:
            raise ValueError("nothing to take back")
        data, g = self._undo.pop()
        old = data
        bidding = self.R.phase != PLAY and self.R.phase != DONE
        if bidding:
            seat = self.R.bid.seat
            memset(seen, 0, NCARD)
            seen[self.R.bid.card] = self.R.bid.count
        else:
            seat, _ = self._log.pop()
        known = [self.R.known[seat][c] for c in range(NCARD)]
        if not bidding:
            play_counts(&self.R.plays[seat], seen)
        memcpy(&self.R, old, sizeof(Round))
        self.g.s = g
        for c in range(NCARD):
            if bidding:
                self.R.known[seat][c] = max(self.R.known[seat][c], seen[c])
            else:
                self.R.known[seat][c] = min(self.R.hand[seat][c], known[c] + seen[c])
        return seat

    def pass_bid(self):
        cdef Bid b
        self._bidding()
        b.seat = self.R.turn
        b.card = 0
        b.count = 0
        apply_bid(&self.R, &b, &self.g)

    def bury(self, cards):
        """Put cards from the burier's hand into the kitty (all at once or in parts)."""
        self._need(BURY)
        cards = list(cards)
        if len(cards) > self.R.ksize - self.R.buried:
            raise ValueError(f"the kitty holds {self.R.ksize} cards")
        hand = self.hand(self.R.burier)
        if any(cards.count(c) > hand.count(c) for c in set(cards)):
            raise ValueError("cards not in hand")
        self._undo.clear()
        for c in cards:
            apply_bury(&self.R, c)

    def call(self, int card, int nth):
        """Name a friend: whoever plays the nth copy (0 = first) of a card."""
        self._need(CALL)
        if not call_ok(&self.R, card, nth):
            raise ValueError("that card cannot name a friend here")
        apply_call(&self.R, card, nth)

    cdef int _play(self, cards, Play* p) except -1:
        if not 0 < len(cards) <= MAXP:
            raise ValueError("wrong number of cards")
        p.n = len(cards)
        for i, c in enumerate(cards):
            if not 0 <= c < NCARD:
                raise ValueError(f"bad card {c}")
            p.c[i] = c
        return 0

    def is_legal(self, cards):
        """Whether the seat to act may play these cards."""
        cdef Play p
        self._need(PLAY)
        try:
            self._play(cards, &p)
        except ValueError:
            return False
        if self.R.played == 0:
            return bool(is_legal_lead(&self.R.T, self.R.hand[self.R.turn], &p))
        return bool(is_legal_follow(self.cache, &self.R.T, self.R.hand[self.R.turn],
                                    &self.R.lead, &p))

    def readings(self, cards):
        """Every way to read a lead as units: [[(copies, [cards]), ...], ...].

        The first is what `play` assumes unless told otherwise.
        """
        cdef Play p
        self._need(PLAY)
        self._play(cards, &p)
        return readings(&self.R.T, &p)

    def play(self, cards, units=None):
        """Play cards and return those that count: a failed throw leads only one unit.

        A lead can sometimes be read in several ways, say as a tractor and a pair or as three
        pairs. `units` chooses one of `readings`.
        """
        cdef Play p
        cdef Round* R = &self.R
        cdef int seat = R.turn
        cards = list(cards)
        if self._viewer >= 0:
            raise ValueError("this table knows only one hand: use record")
        if not self.is_legal(cards):
            raise ValueError("illegal play")
        self._play(cards, &p)
        if units is not None and R.played:
            raise ValueError("only a lead can be read in different ways")
        if R.played == 0:
            reading_format(&R.T, &p, units, &R.lead)
        self._remember(R.played == 0)
        _put_down(R, &p, _objection(R) if R.played == 0 and R.lead.nu > 1 else -1)
        return self._noted(seat)

    def _noted(self, int seat):
        done = sorted(self.R.plays[seat].c[i] for i in range(self.R.plays[seat].n))
        self._log.append((seat, done))
        return done

    def record(self, cards, returned=(), units=None):
        """Report what the seat to act played, at a table made by `from_view`.

        `returned` are cards taken back after a failed throw, and `units` is how a lead was
        read if not in the usual way. The hidden hands are rearranged to fit. Legality is not
        checked: that was up to whoever runs the game.
        """
        cdef Play p
        cdef Format f
        cdef Round* R = &self.R
        cdef int seat = R.turn, i, failed = -1
        self._need(PLAY)
        cards, returned = sorted(cards), list(returned)
        if not cards or len(cards) + len(returned) > R.hn[seat] or (
                R.played and (returned or len(cards) != R.lead.size)):
            raise ValueError("wrong number of cards")
        self._play(cards + returned, &p)
        if R.played == 0:
            reading_format(&R.T, &p, units, &f)
            if returned:
                for i in range(f.nu):
                    if f.suit == RAINBOW:
                        unit = [c for c in cards + returned if c % 13 == f.u[i].c[0] % 13]
                    else:
                        unit = [f.u[i].c[j] for j in range(f.u[i].len) for _ in range(f.u[i].w)]
                    if sorted(unit) == cards:
                        failed = i
                if failed < 0:
                    raise ValueError("a failed throw leads one of its parts")
        self._remember(R.played == 0)
        if self._hold(seat, cards + returned):
            self._undo.pop()
            raise ValueError("somebody else has one of these cards, or it was played before")
        if R.played == 0:
            R.lead = f
        _put_down(R, &p, failed)
        return self._noted(seat)

    cdef int _hold(self, int seat, cards) except -1:
        """Swap hidden cards so that `seat` has these. Returns 1 if that cannot be."""
        cdef Round* R = &self.R
        cdef Round before = R[0]
        cdef int c, s, e, last, pass_
        cdef uint8_t* pile
        need = {c: cards.count(c) for c in set(cards)}
        for c, n in need.items():
            while R.hand[seat][c] < n:
                last = -1
                for pass_ in range(2):  # rather not from somebody who has shown the card
                    for s in range(R.n + 1):
                        if s == seat or s == self._viewer or (
                                s == R.n and self._viewer == R.burier):
                            continue
                        pile = &R.kitty[0] if s == R.n else &R.hand[s][0]
                        if pile[c] > (0 if s == R.n or pass_ else R.known[s][c]):
                            last = s
                            break
                    if last >= 0:
                        break
                if last < 0 or seat == self._viewer:
                    R[0] = before
                    return 1
                for pass_ in range(2):
                    for e in range(NCARD):
                        if R.hand[seat][e] > max(need.get(e, 0), 0 if pass_ else R.known[seat][e]):
                            break
                    else:
                        continue
                    break
                else:
                    R[0] = before
                    return 1
                pile = &R.kitty[0] if last == R.n else &R.hand[last][0]
                pile[c] -= 1
                pile[e] += 1
                R.hand[seat][c] += 1
                R.hand[seat][e] -= 1
                if last < R.n:
                    R.known[last][c] = min(R.known[last][c], R.hand[last][c])
                R.known[seat][e] = min(R.known[seat][e], R.hand[seat][e])
        return 0

    @property
    def can_finish(self):
        """Whether the points still in play cannot change who gains how many levels.

        As in the online game, this leaves the kitty aside.
        """
        return self.R.phase == PLAY and bool(_decided(&self.R))

    def finish(self):
        """End the round early, which takes `can_finish`. Nobody wins the kitty."""
        cdef int s
        if not self.can_finish:
            raise ValueError("there are still points to play for")
        self._undo.clear()
        self.R.early = True
        for s in range(self.R.n):
            self.R.fines[s] -= _pending_fine(&self.R, s)
            if self.R.team[s] < 0:
                self.R.team[s] = 0
        _finish(&self.R)
