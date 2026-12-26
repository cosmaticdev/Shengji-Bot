"""A bot from another project, with a way of playing that self-play did not come up with.

This is a port of the policy of maohuajie1114/shengji ("Double Up", src/strategy.cpp and
src/deal.cpp, MIT licence, see THIRD_PARTY_NOTICES.md). It rates plays by rules of thumb that
people use too: cash sure winners, keep pairs and points together, feed a partner who is
winning. 64 numbers say how much each of them counts. Zeros are that project's plain version,
and shengji_bot/styles.py has the numbers it found by training.

That project plays one game: four players, two decks, twos always trump. For that table two
things are missing here: its search over the last six cards, and playing harder as attackers
at king or ace, whose rank is not always known. Strengths of cards are rescaled, as twos are
ordinary cards. Elsewhere, "the other pair" becomes everybody on the other side, and anything
that wins in identical copies counts as a pair. Bidding differs more, as here everyone may bid
from the first card on.
"""

from libc.stdint cimport int8_t, uint8_t
from libc.string cimport memcpy, memset

from shengji_bot.engine.game cimport STEAL, attack_points
from shengji_bot.engine.rules cimport (
    MAXI,
    NCARD,
    SMALL_JOKER,
    TRUMP,
    Format,
    Trump,
    beatable,
    beats,
    card_points,
    format_from_play,
)

cdef enum:
    PLAN = 16           # cards to bury that are planned together


cdef inline bint _mates(Round* R, int a, int b) noexcept nogil:
    if a == b:
        return True
    return R.team[a] >= 0 and R.team[a] == R.team[b]


cdef inline double _strength(Round* R, Facts* F, int c) noexcept nogil:
    """From 0 to 1 within the suit."""
    cdef int es = R.T.es[c]
    return R.T.pos[c] / <double>max(1, F.best[es])


cdef void look(Round* R, int seat, uint8_t* unseen, Facts* F) noexcept nogil:
    cdef int c, es, s, k, foes = 0, mates = 0, now, goal
    memset(F, 0, sizeof(Facts))
    F.seat = seat
    F.left = R.hn[seat]
    F.shown = -1
    for es in range(NES):
        F.top[es] = -1
        F.top_pair[es] = -1
        if R.T.n[es]:
            F.best[es] = R.T.pos[R.T.order[es][R.T.n[es] - 1]]
    for c in range(NCARD):
        es = R.T.es[c]
        F.length[es] += R.hand[seat][c]
        if unseen[c]:
            F.unseen[es] += unseen[c]
            F.top[es] = max(F.top[es], R.T.pos[c])
            if unseen[c] > 1:
                F.top_pair[es] = max(F.top_pair[es], R.T.pos[c])
    for s in range(R.n):
        if s == seat:
            continue
        if _mates(R, s, seat):
            mates += 1
            for es in range(NES):
                F.mates_out[es] += R.voids[s][es] != 0
            continue
        foes += 1
        for es in range(NES):
            F.foes_out[es] += R.voids[s][es] != 0
        for c in range(NCARD):
            if R.known[s][c] and R.T.es[c] == TRUMP:
                F.shown = max(F.shown, R.T.pos[c])
    for es in range(NES):
        F.foes_out[es] *= 2.0 / max(1, foes)
        F.mates_out[es] /= max(1, mates)
    for k in range(R.played + 1, R.n):
        s = (R.leader + k) % R.n
        if _mates(R, s, seat):
            F.mate_next = True
        else:
            F.foe_next = True
    F.attack = R.team[seat] != 1
    if not F.attack and R.rank >= 11:
        F.urgency = 1       # the last ranks before winning the match
    F.end = max(0.0, (9.0 - F.left) / 8)
    now = attack_points(R)
    goal = R.S.need
    if now >= goal:
        goal += R.S.step * ((now - goal) // R.S.step + 1)
    if goal - now <= R.tpts + 10:
        F.urgency += 0.5
    if seat == R.burier:
        for c in range(NCARD):
            if R.kitty[c] and card_points(c):
                F.urgency += F.end
                break


cdef float rate_lead(Round* R, Facts* F, uint8_t* unseen, Play* p, double* w) noexcept nogil:
    cdef Format f
    cdef int i, d, points = 0, n = p.n
    cdef bint pair, tractor, throwing, trump, secure, split = False
    cdef double high = 0, risk, price, v = 0
    format_from_play(&R.T, p, &f)
    d = f.suit
    if d >= NES:
        return -30 - n      # a rainbow, which that game does not have
    for i in range(n):
        points += card_points(p.c[i])
        high = max(high, _strength(R, F, p.c[i]))
    for i in range(f.nu):
        if f.u[i].w == 1 and R.hand[F.seat][f.u[i].c[0]] > 1:
            split = True
    trump = d == TRUMP
    throwing = f.nu > 1
    tractor = f.nu == 1 and f.u[0].len > 1
    pair = f.nu == 1 and f.u[0].len == 1 and f.u[0].w > 1
    secure = beatable(&R.T, unseen, &f) < 0
    if throwing and not secure:
        return -30 - n
    price = points / 10.0
    risk = 0
    if not trump:
        risk = (F.foes_out[d] + 0.16 * R.rounds[d]
                + max(0.0, 1 - F.unseen[d] / <double>((R.n - 1) * n)))
    risk = min(1.0, risk)
    if secure:
        v += 4.1 + 1.3 * w[0]
    if pair:
        v += 1.8 + 1.2 * w[1] + high * (1 + w[2])
    if tractor:
        v += 3.9 + 1.45 * w[3] + 0.45 * n
    if throwing:
        v += 1.8 + 0.5 * n + 1.3 * w[4]
    if trump:
        v += -1.1 + 1.4 * w[5] + (F.length[d] / <double>F.left - 0.38) * (5 + 2 * w[6])
        v += (-1 if F.attack else 1) * (0.6 + w[7])
        v -= high * (1.2 + w[8]) * (1 - F.end)
        if F.unseen[d] == 0 and n != F.left:
            v -= 4
    else:
        v -= risk * (2.7 + 1.2 * w[9])
        if F.length[d] == n:
            v += 0.6 + 0.9 * w[10]
        v += high * (1 + 1.4 * w[11])
    if split:
        v -= 3 + w[12]
    v -= price * (risk if secure else 1) * (1.2 + 0.6 * w[13])
    if n == F.left:
        v += 6 + F.urgency
    elif secure and trump:
        v -= F.end * (2.8 + 1.8 * w[14] + F.urgency)
    if not trump:
        v += w[32] * F.mates_out[d] + w[33] * F.foes_out[d]
        v += w[34] * (R.rounds[d] == 0) * high + w[35] * F.length[d] / 6.0
        v += w[36] * secure * (1 - risk) + w[37] * price * secure
    else:
        v += w[38] * secure + w[39] * (F.unseen[d] / <double>((R.n - 1) * F.left))
        v += w[40] * (pair or tractor) + w[41] * (high < 0.5 and not secure)
        v += w[42] * (F.shown > R.T.pos[p.c[0]])
    return v + w[43] * F.end * (pair or tractor)


cdef float rate_follow(Round* R, Facts* F, Play* p, double* w) noexcept nogil:
    cdef Format out
    cdef Format* best
    cdef uint8_t used[NCARD]
    cdef int in_suit[NES]
    cdef int i, c, es, d = R.lead.suit, n = p.n, trumps = 0, split = 0, clears = 0, points = 0
    cdef bint mate = _mates(R, R.winner, F.seat), last = R.played == R.n - 1
    cdef bint win, us, cut, safe = last
    cdef double cost = 0, peak = 0, power, stake, gift, v
    win = beats(&R.T, &R.lead, &R.win, p, &out)
    us = mate or win
    memset(used, 0, sizeof(used))
    memset(in_suit, 0, sizeof(in_suit))
    for i in range(n):
        c = p.c[i]
        es = R.T.es[c]
        points += card_points(c)
        trumps += es == TRUMP
        used[c] += 1
        in_suit[es] += 1
        if in_suit[es] == F.length[es] and es != TRUMP and es != d:
            clears += 1
        power = _strength(R, F, c)
        cost += power + (0.42 if power > 0.99 else 0.0)
        peak = max(peak, power)
    for i in range(n):
        c = p.c[i]
        if used[c] and used[c] < R.hand[F.seat][c]:
            split += 1
        used[c] = 0
    cut = d != TRUMP and trumps == n
    if us and not last:
        best = &out if win else &R.win
        if best.nu == 1 and best.u[0].len == 1 and best.suit < NES:
            es = best.suit
            i = R.T.pos[best.u[0].c[0]]
            safe = (i >= (F.top[es] if best.u[0].w == 1 else F.top_pair[es])
                    and (es == TRUMP or not _foe_out(R, F, d)))
    stake = R.tpts / 10.0
    gift = points / 10.0
    v = -cost * (1 + 0.36 * w[15]) - split * (1.5 + 0.65 * w[16])
    v += clears * (0.65 + 0.55 * w[17])
    if d != TRUMP:
        v -= trumps * (1.65 + 0.72 * w[18])
    if win and not mate:
        v += 2.5 + 0.95 * w[19] + stake * (1.25 + 0.53 * w[20]) + F.end * (1.7 + F.urgency)
        if not last:
            v += peak * (0.8 + 0.8 * w[21])
        if cut and R.tpts == 0:
            v -= 0.65
        if safe:
            v += 0.8
    elif win:
        v -= 1.5 if last else 0.3
    if us:
        v += gift * (3.2 if safe else 0.55 + 0.75 * w[22])
        v += gift * (w[44] if last else (w[45] if mate else w[46]) + w[47] * safe)
    else:
        v -= gift * (1.25 + 0.7 * w[23] if F.mate_next else 3.2)
        if not last:
            v += gift * (w[48] if F.mate_next else w[49])
    if win:
        v += w[50] * mate + w[51] * last + w[52] * cut + w[53] * (d == TRUMP)
        v += w[54] * (R.tpts == 0) + w[55] * F.end + w[56] * (F.mate_next and safe)
        v += w[57] * (not last and not F.mate_next and not safe) * peak
    if not last and _foe_out(R, F, d):
        v += w[58] * gift
    v += w[59] * F.end * trumps + w[60] * F.end * split
    return v + w[61] * (1 if F.attack else -1) * trumps


cdef bint _foe_out(Round* R, Facts* F, int es) noexcept nogil:
    """Whether an opponent who has still to play is out of the suit that was led."""
    cdef int k, s
    if es >= NES:
        return False
    for k in range(R.played + 1, R.n):
        s = (R.leader + k) % R.n
        if R.voids[s][es] and not _mates(R, s, F.seat):
            return True
    return False


# --------------------------------------------------------------------- bids, the kitty

cdef double _quality(Round* R, int seat, int suit, int rank, double* w) noexcept nogil:
    """How good a trump suit (-1: none) would be for this hand."""
    cdef int c, k, n = R.hn[seat]
    cdef double v = 0
    if suit < 0:
        for c in range(NCARD):
            if c >= SMALL_JOKER or c % 13 == rank:
                v += R.hand[seat][c]
        return 0.24 * n + 0.65 * (v - n / 9.0) + 3 * w[27]
    for c in range(13 * suit, 13 * suit + 13):
        k = R.hand[seat][c]
        v += k + (1.4 if k > 1 else 0.0)
    return v


cdef float rate_bid(Round* R, int seat, Bid* b, double* w) noexcept nogil:
    """Above zero if the bid is better than passing."""
    cdef Bid* top = &R.bid
    cdef bint friendly, taken = R.phase == STEAL
    cdef int rank = R.ranks[seat] if R.open_seat else R.rank
    cdef double v
    if b.count == 0:
        return 0
    v = _quality(R, seat, -1 if b.card >= SMALL_JOKER else b.card // 13, rank, w)
    if b.count > 1 and b.card < SMALL_JOKER:
        v += 1.8 + 1.6 * w[24]
    if top.seat < 0:
        # Rather a suit that is longer than usual, except to become the landlord.
        return v - 0.24 * R.hn[seat] - (-3 if R.open_seat else 1)
    v -= _quality(R, seat, -1 if top.card >= SMALL_JOKER else top.card // 13, rank, w)
    friendly = top.seat == seat or (not R.ff and (top.seat - seat) % 2 == 0)
    v += -2.5 + 3.4 * w[25] if friendly else 5.5
    if top.seat == seat:
        v += -4 if taken else 1
    if not taken:
        v -= 2 + 4 * w[26]
    elif friendly and top.seat != seat:
        v += 2.8
    if b.card >= SMALL_JOKER:
        v += 0.7 * (3 + (b.card > SMALL_JOKER))
    return v


cdef int pick_bury(Round* R, double* w) noexcept nogil:
    """The next card to bury, from the cheapest way to bury all of them.

    Whole suits are planned at once, since getting rid of one is worth a lot. The plan is made
    again for every card, from the hand as it was before the first, so it stays the same. Very
    large kitties are planned in parts.
    """
    cdef Trump* T = &R.T
    cdef uint8_t hand[NCARD]
    cdef uint8_t* gone = NULL
    cdef double total[PLAN + 1]
    cdef double local[PLAN + 1]
    cdef double old[PLAN + 1]
    cdef int8_t take[NES][MAXI][PLAN + 1]
    cdef int8_t share[NES][PLAN + 1]
    cdef int8_t upto[NES]
    cdef int es, i, j, k, c, v, most, length, need
    cdef bint attack = R.team[R.burier] != 1, linked
    cdef double cost, broken, bonus
    memcpy(hand, R.hand[R.burier], NCARD)
    if R.ksize <= PLAN:
        gone = R.kitty
        need = R.ksize
        for c in range(NCARD):
            hand[c] += gone[c]
    else:
        need = min(PLAN, R.ksize - R.buried)
    total[0] = 0
    for j in range(1, need + 1):
        total[j] = 1e18
    for es in range(NES):
        length = 0
        for i in range(T.n[es]):
            length += hand[T.order[es][i]]
        local[0] = 0
        for j in range(1, need + 1):
            local[j] = 1e18
        most = 0
        for i in range(T.n[es]):
            c = T.order[es][i]
            for j in range(need + 1):
                old[j] = local[j]
                take[es][i][j] = 0
            if not hand[c]:
                continue
            # Strengths on that project's scale, where aces are 10 and big jokers 16 or 3.
            v = T.pos[c] - T.pos[T.order[es][T.n[es] - 1]]
            v += 10 if es != TRUMP else 16 if T.suit >= 0 else 3
            cost = 1 + 0.25 * v
            if es == TRUMP:
                cost += (9.5 + 0.45 * v) * max(0.4, 1 + 0.3 * w[31])
            elif v >= 9:
                cost += (10 if v == 10 else 3) * max(0.4, 1 + 0.3 * w[31])
            cost += 0.1 * card_points(c) * (
                (-1.5 if attack else 6.0) - 4.5 * w[28] + (3 if attack else -3) * w[62])
            if es != TRUMP:
                cost += 0.4 * w[63] * length
            broken = 0
            if hand[c] > 1:
                linked = False
                for k in range(T.n[es]):
                    if hand[T.order[es][k]] > 1 and abs(
                            T.pos[T.order[es][k]] - T.pos[c]) == 1:
                        linked = True
                broken = max(0.0, 6 + 3 * w[30]) * (2 if linked else 1)
            most = min(need, most + hand[c])
            for j in range(1, most + 1):
                for k in range(1, min(j, hand[c]) + 1):
                    if old[j - k] + k * cost + broken < local[j]:
                        local[j] = old[j - k] + k * cost + broken
                        take[es][i][j] = k
        upto[es] = most
        for j in range(need, -1, -1):
            share[es][j] = 0
            for k in range(1, min(j, most) + 1):
                bonus = 0
                if es != TRUMP:
                    bonus = 8 if length == k else 2 if length == k + 1 else 0
                cost = total[j - k] + local[k] - bonus * (1 + 0.5 * w[29])
                if cost < total[j]:
                    total[j] = cost
                    share[es][j] = k
    j = need
    for es in range(NES - 1, -1, -1):
        k = share[es][j]
        j -= k
        for i in range(T.n[es] - 1, -1, -1):
            if k and take[es][i][k]:
                c = T.order[es][i]
                if gone == NULL or take[es][i][k] > gone[c]:
                    return c
                k -= take[es][i][k]
    for c in range(NCARD):      # not reached
        if R.hand[R.burier][c]:
            return c
    return 0
