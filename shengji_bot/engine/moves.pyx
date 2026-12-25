"""Candidate plays for bots.

A follower can have thousands of legal plays that differ only in which low cards
are thrown away. Bots choose from a list of at most MAXC: every single, tuple and
tractor worth leading, every way to meet the led format, and a spread of sensible
discards. Everything listed is legal; `tests/test_game.py` checks that.

What a bot may know when generating moves depends on its tier (see features.pyx).
Only tiers that count cards use played cards to tell which throws are safe.
"""

from libc.stdint cimport int8_t
from libc.string cimport memcpy, memset

from shengji_bot.engine.game cimport PLAY
from shengji_bot.engine.game cimport Table
from shengji_bot.engine.rules cimport (
    MAXD,
    MAXI,
    MAXT,
    MAXU,
    NES,
    PROTECT_ALL,
    PROTECT_BOTH,
    PROTECT_LONGER,
    RAINBOW,
    SMALL_JOKER,
    TRUMP,
    Format,
    Req,
    Unit,
    beatable,
    beats,
    binding_req,
    can_match,
    card_points,
    decompose,
    format_from_play,
    is_legal_follow,
    rainbow_fits,
    requirements,
    suit_counts,
    unit_beatable,
    whole_req,
)


cdef inline uint64_t _mix(int c) noexcept nogil:
    cdef uint64_t z = <uint64_t>(c + 1) * 0x9E3779B97F4A7C15ULL
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef void _add(Moves* M, Play* p) noexcept nogil:
    cdef uint64_t h = 0
    cdef int i
    if M.n == MAXC or p.n == 0:
        return
    for i in range(p.n):
        h += _mix(p.c[i])
    for i in range(M.n):
        if M.h[i] == h:
            return
    M.p[M.n] = p[0]
    M.h[M.n] = h
    M.n += 1


# ---------------------------------------------------------------- what the bot knows

cdef void unseen_cards(Round* R, int seat, int tier, uint8_t* out) noexcept nogil:
    """Cards that could still be in another hand, as far as this tier can tell."""
    cdef int c, k, i, s
    for c in range(NCARD):
        out[c] = R.copies[c] - R.hand[seat][c]
        if tier >= 4:
            out[c] -= R.seen[c]
        if tier >= 3 and seat == R.burier:
            out[c] -= R.kitty[c]
    if tier < 4:
        for k in range(R.played):  # cards on the table are in plain sight
            s = (R.leader + k) % R.n
            for i in range(R.plays[s].n):
                out[R.plays[s].c[i]] -= 1


cdef bint others_void(Round* R, int seat, int tier, int es) noexcept nogil:
    cdef int s
    if tier < 3:
        return False
    for s in range(R.n):
        if s != seat and not R.voids[s][es]:
            return False
    return True


# --------------------------------------------------------------------------- discards

cdef struct Pool:
    int n
    uint8_t card[NCARD]
    uint8_t cnt[NCARD]
    int key[NCARD]


cdef void _greedy(Pool* P, Play* base, int need, Moves* M) noexcept nogil:
    """Extend `base` with the `need` cards of lowest key."""
    cdef Play p = base[0]
    cdef uint8_t used[NCARD]
    cdef int i, best, k
    memset(used, 0, NCARD)
    while need > 0:
        best = -1
        for i in range(P.n):
            if not used[i] and (best < 0 or P.key[i] < P.key[best]):
                best = i
        if best < 0:
            return
        used[best] = 1
        for k in range(min(need, P.cnt[best])):
            p.c[p.n] = P.card[best]
            p.n += 1
        need -= min(need, P.cnt[best])
    _add(M, &p)


cdef void _every(Pool* P, int at, Play* p, int need, Moves* M) noexcept nogil:
    cdef int k, i
    if need == 0:
        _add(M, p)
        return
    if at == P.n:
        return
    for k in range(min(need, P.cnt[at]), -1, -1):
        for i in range(k):
            p.c[p.n + i] = P.card[at]
        p.n += k
        _every(P, at + 1, p, need - k, M)
        p.n -= k


cdef void _fill(Trump* T, uint8_t* pool, Play* base, int need, Moves* M) noexcept nogil:
    """Extend `base` with `need` cards from `pool`: all ways if few, else a spread."""
    cdef Pool P
    cdef Play tmp
    cdef double ways[64]
    cdef int low[NCARD]
    cdef int c, i, j, k, v, es
    cdef bint suits[NES]
    if need == 0:
        _add(M, base)
        return
    P.n = 0
    memset(suits, 0, sizeof(suits))
    for c in range(NCARD):
        if pool[c]:
            P.card[P.n] = c
            P.cnt[P.n] = pool[c]
            P.n += 1
            suits[T.es[c]] = True
    memset(ways, 0, sizeof(ways))
    ways[0] = 1
    for i in range(P.n):
        for j in range(min(need, 63), 0, -1):
            for k in range(1, min(j, P.cnt[i]) + 1):
                ways[j] += ways[j - k]
    if need == 1 or ways[min(need, 63)] <= 24:
        tmp = base[0]
        _every(&P, 0, &tmp, need, M)
        return
    for i in range(P.n):
        c = P.card[i]
        low[i] = T.pos[c] + (200 if T.es[c] == TRUMP else 0)
    # Cheapest cards, keeping points and pairs.
    for i in range(P.n):
        P.key[i] = low[i] + 60 * (card_points(P.card[i]) > 0) + 20 * (P.cnt[i] > 1)
    _greedy(&P, base, need, M)
    # The same, but emptying one plain suit first.
    for es in range(4):
        if suits[es]:
            for i in range(P.n):
                P.key[i] = (low[i] + 60 * (card_points(P.card[i]) > 0)
                            - 100 * (T.es[P.card[i]] == es))
            _greedy(&P, base, need, M)
    # Cheapest regardless of pairs, then regardless of points.
    for i in range(P.n):
        P.key[i] = low[i] + 60 * (card_points(P.card[i]) > 0)
    _greedy(&P, base, need, M)
    for i in range(P.n):
        P.key[i] = low[i]
    _greedy(&P, base, need, M)
    # Never points, even at the price of trumps.
    for i in range(P.n):
        v = card_points(P.card[i])
        P.key[i] = low[i] + (400 if v == 10 else 300 if v == 5 else 0)
    _greedy(&P, base, need, M)
    # As many points as possible (for a partner who is winning), tens before kings.
    for i in range(P.n):
        v = card_points(P.card[i])
        P.key[i] = low[i] - (400 if v == 10 else 350 if v == 5 else 0)
    _greedy(&P, base, need, M)
    for i in range(P.n):
        v = card_points(P.card[i])
        P.key[i] = (T.pos[P.card[i]] - (400 if v == 10 else 350 if v == 5 else 0)
                    + (600 if T.es[P.card[i]] == TRUMP else 0))
    _greedy(&P, base, need, M)
    # A single point card with cheap company.
    for v in range(5, 11, 5):
        k = -1
        for i in range(P.n):
            P.key[i] = low[i] + 60 * (card_points(P.card[i]) > 0) + 20 * (P.cnt[i] > 1)
            if card_points(P.card[i]) == v and (k < 0 or low[i] < low[k]):
                k = i
        if k >= 0:
            tmp = base[0]
            tmp.c[tmp.n] = P.card[k]
            tmp.n += 1
            P.cnt[k] -= 1
            if P.cnt[k] == 0:
                P.key[k] = 10000
            _greedy(&P, &tmp, need - 1, M)
            P.cnt[k] += 1
    # Highest cards.
    for i in range(P.n):
        P.key[i] = -T.pos[P.card[i]] + (200 if T.es[P.card[i]] == TRUMP else 0)
    _greedy(&P, base, need, M)


# ------------------------------------------------------------- meeting a requirement

cdef struct Enum:
    Trump* T
    int es
    int size
    int cap             # stop once M.n reaches this
    int step            # +1 weakest first, -1 strongest first
    int nodes
    bint whole          # use only whole piles, where longer tuples are protected
    Req* r
    Moves* M
    int8_t cnt[MAXI]
    int8_t took[MAXI]


cdef void _emit(Enum* E) noexcept nogil:
    cdef Play p
    cdef uint8_t pool[NCARD]
    cdef int i, k, n = E.T.n[E.es]
    p.n = 0
    memset(pool, 0, NCARD)
    for i in range(n):
        for k in range(E.took[i]):
            p.c[p.n] = E.T.order[E.es][i]
            p.n += 1
        pool[E.T.order[E.es][i]] = E.cnt[i]
    _fill(E.T, pool, &p, E.size - p.n, E.M)


cdef void _tuples(Enum* E, int w, int left, int at) noexcept nogil:
    cdef int n = E.T.n[E.es]
    E.nodes += 1
    if E.M.n >= E.cap or E.nodes > 4000:
        return
    while left == 0:
        w -= 1
        if w < 2:
            _emit(E)
            return
        left = E.r.nt[w]
        at = 0 if E.step > 0 else n - 1
    while 0 <= at < n:
        if E.cnt[at] == w or (E.cnt[at] > w and not E.whole):
            E.cnt[at] -= w
            E.took[at] += w
            _tuples(E, w, left - 1, at)
            E.cnt[at] += w
            E.took[at] -= w
        at += E.step


cdef void _chains(Enum* E, int k, int j, int at) noexcept nogil:
    cdef int s, i, w, n = E.T.n[E.es]
    E.nodes += 1
    if E.M.n >= E.cap or E.nodes > 4000:
        return
    if k == E.r.nadj:
        _tuples(E, MAXD + 1, 0, 0)
        return
    if j < 0:
        i = 0 if E.step > 0 else n - 1
        while 0 <= i < n:
            if E.cnt[i] >= E.r.aw[k][0]:
                _chains(E, k, 0, i)
            i += E.step
        return
    w = E.r.aw[k][j]
    if E.cnt[at] < w or (E.whole and E.cnt[at] > w):
        return
    E.cnt[at] -= w
    E.took[at] += w
    if j + 1 == E.r.alen[k]:
        _chains(E, k + 1, -1, 0)
    else:
        for s in range(E.T.nsucc[E.es][at]):
            _chains(E, k, j + 1, E.T.succ[E.es][at][s])
    E.cnt[at] += w
    E.took[at] -= w


cdef void _meet(Trump* T, int es, int8_t* cnt, Req* r, int size, int room, bint whole,
                Moves* M) noexcept nogil:
    """List plays from one suit that satisfy `r`, cheap ones and strong ones first."""
    cdef Enum E
    cdef int turn, start = M.n
    E.T = T
    E.es = es
    E.size = size
    E.r = r
    E.M = M
    E.whole = whole
    memcpy(E.cnt, cnt, MAXI)
    memset(E.took, 0, MAXI)
    for turn in range(2):
        E.step = -1 if turn else 1
        E.cap = min(MAXC, start + (room // 2 if E.step > 0 else room))
        E.nodes = 0
        _chains(&E, 0, -1, 0)


# ---------------------------------------------------------------------------- leading

cdef void _push(Trump* T, int es, int idx, int w, Play* p) noexcept nogil:
    cdef int i
    for i in range(w):
        p.c[p.n] = T.order[es][idx]
        p.n += 1


cdef void _runs(Trump* T, int es, int8_t* cnt, int w, int at, Play* p, int len,
                Moves* M) noexcept nogil:
    cdef int s
    if cnt[at] < w or len == MAXT or M.n >= MAXC - 64:  # leave room for all groups of a hand
        return
    _push(T, es, at, w, p)
    if len >= 1 + T.P.length:
        _add(M, p)
    for s in range(T.nsucc[es][at]):
        _runs(T, es, cnt, w, T.succ[es][at][s], p, len + 1, M)
    p.n -= w


cdef void _rainbow_leads(Trump* T, uint8_t* hand, uint8_t* unseen, Moves* M) noexcept nogil:
    """Cards of one rank over four suits: all of them, as few as possible, and safe throws."""
    cdef Play every, few, safe
    cdef Format f
    cdef int r, s, i, c, sure = 0
    safe.n = 0
    for r in range(13):
        every.n = 0
        few.n = 0
        for s in range(4):
            c = s * 13 + r
            for i in range(hand[c]):
                every.c[every.n] = c
                every.n += 1
            if hand[c]:
                few.c[few.n] = c
                few.n += 1
        for s in range(4):
            c = s * 13 + r
            for i in range(1, hand[c]):
                if few.n < T.P.rainbow:
                    few.c[few.n] = c
                    few.n += 1
        if every.n < T.P.rainbow or not format_from_play(T, &every, &f) or f.suit != RAINBOW:
            continue
        _add(M, &every)
        _add(M, &few)
        if beatable(T, unseen, &f) < 0:
            sure += 1
            for i in range(every.n):
                safe.c[safe.n] = every.c[i]
                safe.n += 1
    if sure > 1:
        _add(M, &safe)


cdef void _lead_moves(Round* R, int seat, int tier, Moves* M) noexcept nogil:
    cdef Trump* T = &R.T
    cdef uint8_t unseen[NCARD]
    cdef int8_t cnt[MAXI]
    cdef int8_t out[MAXI]
    cdef int es, i, j, k, w, total, safe, top
    cdef bint free_suit
    cdef Play p, whole
    cdef Format f
    unseen_cards(R, seat, tier, unseen)
    if T.P.rainbow:
        _rainbow_leads(T, R.hand[seat], unseen, M)
    for es in range(NES):
        total = suit_counts(T, R.hand[seat], es, cnt)
        if total == 0:
            continue
        # Throws: every unit nobody can beat, and (as a gamble) a whole plain suit.
        decompose(T, es, cnt, &f)
        if f.nu > 1:
            suit_counts(T, unseen, es, out)
            free_suit = others_void(R, seat, tier, es)
            p.n = 0
            whole.n = 0
            safe = 0
            for i in range(f.nu):
                for j in range(f.u[i].len):
                    _push(T, es, T.idx[f.u[i].c[j]], f.u[i].w, &whole)
                if free_suit or not unit_beatable(T, es, out, &f.u[i]):
                    safe += 1
                    for j in range(f.u[i].len):
                        _push(T, es, T.idx[f.u[i].c[j]], f.u[i].w, &p)
            if safe > 1:
                _add(M, &p)
            if es != TRUMP and total <= 10:
                _add(M, &whole)
        top = 0
        for i in range(T.n[es]):
            top = max(top, cnt[i])
        for w in range(top, max(1, 1 + T.P.width), -1):
            for i in range(T.n[es]):
                p.n = 0
                _runs(T, es, cnt, w, i, &p, 0, M)
        for w in range(top, 0, -1):
            for i in range(T.n[es]):
                if cnt[i] >= w:
                    p.n = 0
                    _push(T, es, i, w, &p)
                    _add(M, &p)


# -------------------------------------------------------------------------- following

cdef bint _take_run(Trump* T, int8_t* cnt, int w, int left, int at, Play* p) noexcept nogil:
    """Move a trump group, or a run of `left` groups, from cnt to p."""
    cdef int s
    if cnt[at] < w:
        return False
    cnt[at] -= w
    _push(T, TRUMP, at, w, p)
    if left == 1:
        return True
    for s in range(T.nsucc[TRUMP][at]):
        if _take_run(T, cnt, w, left - 1, T.succ[TRUMP][at][s], p):
            return True
    cnt[at] += w
    p.n -= w
    return False


cdef void _cheapest_overruff(Round* R, int8_t* trumps, Moves* M) noexcept nogil:
    """Add the lowest trumps that beat an earlier ruff of a throw, unit by unit."""
    cdef Trump* T = &R.T
    cdef int8_t cnt[MAXI]
    cdef bint used[MAXU]
    cdef Format out
    cdef Play p
    cdef Unit* u
    cdef Unit* v
    cdef int i, k, b
    cdef bint ok
    memcpy(cnt, trumps, MAXI)
    memset(used, 0, sizeof(used))
    p.n = 0
    for k in range(R.win.nu):
        b = -1
        for i in range(R.win.nu):  # longest, then widest, then strongest unit to beat
            if used[i]:
                continue
            if b < 0:
                b = i
                continue
            u = &R.win.u[i]
            v = &R.win.u[b]
            if u.len != v.len:
                ok = u.len > v.len
            elif u.w != v.w:
                ok = u.w > v.w
            else:
                ok = T.pos[u.c[0]] > T.pos[v.c[0]]
            if ok:
                b = i
        used[b] = True
        ok = False
        for i in range(T.n[TRUMP]):
            if (T.opos[TRUMP][i] > T.pos[R.win.u[b].c[0]]
                    and _take_run(T, cnt, R.win.u[b].w, R.win.u[b].len, i, &p)):
                ok = True
                break
        if not ok:
            return
    if beats(T, &R.lead, &R.win, &p, &out):
        _add(M, &p)


cdef struct Ranks:
    Trump* T
    Format* f
    Moves* M
    uint8_t* hand
    uint8_t have[13]
    uint8_t take[13]
    int step, cap, nodes


cdef void _answer_ranks(Ranks* E, int k) noexcept nogil:
    """Choose the ranks that answer each unit of a rainbow."""
    cdef int r, s, i, left, turn
    cdef Play p
    E.nodes += 1
    if E.M.n >= E.cap or E.nodes > 4000:
        return
    if k == E.f.nu:
        p.n = 0
        for r in range(13):
            left = E.take[r]
            for turn in range(2):  # trumps last
                for s in range(4):
                    if (E.T.es[s * 13 + r] == TRUMP) != turn:
                        continue
                    for i in range(min(left, E.hand[s * 13 + r])):
                        p.c[p.n] = s * 13 + r
                        p.n += 1
                    left -= min(left, E.hand[s * 13 + r])
        _add(E.M, &p)
        return
    r = 0 if E.step > 0 else 12
    while 0 <= r < 13:
        if E.have[r] >= E.f.u[k].w:
            E.have[r] -= E.f.u[k].w
            E.take[r] += E.f.u[k].w
            _answer_ranks(E, k + 1)
            E.have[r] += E.f.u[k].w
            E.take[r] -= E.f.u[k].w
        r += E.step


cdef void _answer_rainbow(Round* R, int seat, Moves* M) noexcept nogil:
    cdef Ranks E
    cdef Play none
    cdef int c
    if not rainbow_fits(R.hand[seat], &R.lead):
        none.n = 0
        _fill(&R.T, R.hand[seat], &none, R.lead.size, M)
        return
    E.T = &R.T
    E.f = &R.lead
    E.M = M
    E.hand = R.hand[seat]
    memset(E.have, 0, sizeof(E.have))
    memset(E.take, 0, sizeof(E.take))
    for c in range(SMALL_JOKER):
        E.have[c % 13] += E.hand[c]
    E.step = 1
    E.cap = 32
    E.nodes = 0
    _answer_ranks(&E, 0)
    E.step = -1
    E.cap = 64
    E.nodes = 0
    _answer_ranks(&E, 0)


cdef void _keep_legal(Cache* cache, Round* R, int seat, Moves* M) noexcept nogil:
    cdef int i, n = 0
    for i in range(M.n):
        if is_legal_follow(cache, &R.T, R.hand[seat], &R.lead, &M.p[i]):
            M.p[n] = M.p[i]
            M.h[n] = M.h[i]
            n += 1
    M.n = n


cdef bint _find_legal(Cache* cache, Round* R, int seat, int8_t* cnt, int at, Play* p,
                      Moves* M) noexcept nogil:
    """Try all ways to follow suit until one is legal."""
    cdef int k, i, es = R.lead.suit, need = R.lead.size - p.n
    if need == 0:
        if not is_legal_follow(cache, &R.T, R.hand[seat], &R.lead, p):
            return False
        _add(M, p)
        return True
    if at == R.T.n[es]:
        return False
    for i in range(min(need, cnt[at]) + 1):
        k = min(need, cnt[at]) - i
        _push(&R.T, es, at, k, p)
        if _find_legal(cache, R, seat, cnt, at + 1, p, M):
            return True
        p.n -= k
    return False


cdef void _follow_suit(Cache* cache, Round* R, int seat, int8_t* cnt, Moves* M) noexcept nogil:
    """Choose from more cards of the led suit than are needed."""
    cdef Trump* T = &R.T
    cdef Format* f = &R.lead
    cdef uint8_t pool[NCARD]
    cdef Play none
    cdef Req* r
    cdef int c, protect = T.P.protect
    if protect not in (PROTECT_ALL, PROTECT_LONGER, PROTECT_BOTH):
        _meet(T, f.suit, cnt, binding_req(cache, T, f.suit, cnt, f), f.size, 64, False, M)
        return
    memset(pool, 0, NCARD)
    for c in range(T.n[f.suit]):
        pool[T.order[f.suit][c]] = cnt[c]
    none.n = 0
    if protect == PROTECT_ALL:
        r = &requirements(cache, T, f).r[0]
        if can_match(T, f.suit, cnt, r):
            _meet(T, f.suit, cnt, r, f.size, 48, False, M)
        _fill(T, pool, &none, f.size, M)
        return
    _meet(T, f.suit, cnt, whole_req(cache, T, f.suit, cnt, f), f.size, 48, True, M)
    _meet(T, f.suit, cnt, binding_req(cache, T, f.suit, cnt, f), f.size, 48, False, M)
    _fill(T, pool, &none, f.size, M)
    _keep_legal(cache, R, seat, M)
    if M.n == 0:
        _find_legal(cache, R, seat, cnt, 0, &none, M)


cdef void _follow_moves(Cache* cache, Round* R, int seat, Moves* M) noexcept nogil:
    cdef Trump* T = &R.T
    cdef Format* f = &R.lead
    cdef uint8_t pool[NCARD]
    cdef int8_t cnt[MAXI]
    cdef Play base
    cdef int c, i, have, trumps, need = f.size
    if f.suit == RAINBOW:
        _answer_rainbow(R, seat, M)
        return
    if T.P.bombs and need >= 4:
        for c in range(NCARD):
            if R.hand[seat][c] >= need:
                base.n = need
                for i in range(need):
                    base.c[i] = c
                if is_legal_follow(cache, T, R.hand[seat], f, &base):
                    _add(M, &base)
    have = suit_counts(T, R.hand[seat], f.suit, cnt)
    base.n = 0
    if have > need:
        if need == 1:
            for c in range(T.n[f.suit]):
                if cnt[c]:
                    base.n = 0
                    _push(T, f.suit, c, 1, &base)
                    _add(M, &base)
        else:
            _follow_suit(cache, R, seat, cnt, M)
        return
    for c in range(T.n[f.suit]):
        _push(T, f.suit, c, cnt[c], &base)
    if have == need:
        _add(M, &base)
        return
    if have == 0 and f.suit != TRUMP and need > 1:
        trumps = suit_counts(T, R.hand[seat], TRUMP, cnt)
        if trumps >= need:
            if R.win.suit == TRUMP and f.nu > 1:
                _cheapest_overruff(R, cnt, M)
            _meet(T, TRUMP, cnt, &requirements(cache, T, f).r[0], need, 48, False, M)
    memcpy(pool, R.hand[seat], NCARD)
    for c in range(NCARD):
        if T.es[c] == f.suit:
            pool[c] = 0
    _fill(T, pool, &base, need - have, M)


cdef void play_moves(Cache* cache, Round* R, int seat, int tier, Moves* M) noexcept nogil:
    M.n = 0
    if R.played == 0:
        _lead_moves(R, seat, tier, M)
    else:
        _follow_moves(cache, R, seat, M)


def candidates(Table table, int tier=5):
    """The plays a bot of this tier would consider for the seat to act."""
    cdef Moves M
    if table.R.phase != PLAY:
        raise ValueError("not in the play phase")
    play_moves(table.cache, &table.R, table.R.turn, tier, &M)
    return [[M.p[i].c[j] for j in range(M.p[i].n)] for i in range(M.n)]
