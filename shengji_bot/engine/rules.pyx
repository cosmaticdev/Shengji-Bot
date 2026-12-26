"""Shengji card ordering, trick formats and move legality.

This module is a Cython port of the move-validation logic in Robert Ying's
`shengji` (https://github.com/rbtying/shengji, MIT licensed, commit 71f8d43),
specifically `mechanics/src/{types,ordered_card,format_match,trick}.rs`:

    Trump::successor / compare_effective      -> trump_init
    find_tractors_from_start                  -> _tractors_from
    TrickUnit::find_plays, TrickFormat::from_cards -> decompose
    full_/subsequent_decomposition_ordering   -> _full_ordering / _ladder
    UnitLike::check_play                      -> can_match
    TrickFormat::is_legal_play                -> is_legal_follow
    TrickFormat::matches + Trick::_defeats    -> beats
    Trick::play_cards (throw check)           -> beatable
    try_rainbow_format, rainbow_play_combo    -> _rainbow_format, set_winner

`tools/oracle` runs the original Rust next to this port, and
`tests/test_oracle.py` checks that the two agree. See THIRD_PARTY_NOTICES.md.

Cards are integers: suit * 13 + rank with suits spades, hearts, diamonds, clubs
and ranks 0 (two) .. 12 (ace); 52 is the small joker and 53 the big joker.
"""

from functools import lru_cache
from itertools import product

cimport cython
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcmp, memcpy, memset


# --------------------------------------------------------------------------- cards

# Order of the plain suits (spades, hearts, diamonds, clubs) in the reference, by trump suit.
cdef int[5][4] SUIT_ORDER = [
    [4, 1, 3, 2], [3, 4, 2, 1], [1, 2, 4, 3], [2, 3, 1, 4], [3, 4, 2, 1],
]


cdef void trump_init(Trump* T, int rank, int suit, Policy* P) noexcept nogil:
    cdef int s, r, e, i, j, p, c, k
    memset(T, 0, sizeof(Trump))
    if P != NULL:
        T.P = P[0]
    T.rank = rank
    T.suit = suit
    for s in range(4):
        for r in range(13):
            c = s * 13 + r
            if r == rank:
                T.es[c] = TRUMP
                if suit < 0:
                    T.pos[c] = 0
                else:
                    T.pos[c] = 13 if s == suit else 12
            else:
                T.es[c] = TRUMP if s == suit else s
                T.pos[c] = r - (1 if r > rank else 0)
    T.es[SMALL_JOKER] = TRUMP
    T.es[BIG_JOKER] = TRUMP
    T.pos[SMALL_JOKER] = 1 if suit < 0 else 14
    T.pos[BIG_JOKER] = 2 if suit < 0 else 15
    # Card ids already run in the reference's tie-break order, so a stable sweep
    # by strength reproduces its total order.
    for p in range(16):
        for c in range(NCARD):
            if T.pos[c] == p:
                e = T.es[c]
                T.idx[c] = T.n[e]
                T.order[e][T.n[e]] = c
                T.opos[e][T.n[e]] = p
                T.n[e] += 1
    k = 0
    for p in range(1, 6):
        for e in range(NES):
            if p == (5 if e == TRUMP else SUIT_ORDER[4 if suit < 0 else suit][e]):
                for i in range(T.n[e]):
                    T.order_all[T.order[e][i]] = k
                    k += 1
    for e in range(NES):
        for i in range(T.n[e]):
            k = 0
            for j in range(i + 1, T.n[e]):
                if T.opos[e][j] == T.opos[e][i] + 1:
                    T.succ[e][i][k] = j
                    k += 1
            T.nsucc[e][i] = k


cdef inline void play_counts(Play* p, uint8_t* out) noexcept nogil:
    cdef int i
    memset(out, 0, NCARD)
    for i in range(p.n):
        out[p.c[i]] += 1


# --------------------------------------------------------- splitting cards into units

ctypedef struct Path:
    uint8_t len
    uint8_t nxt
    uint8_t m[MAXT]


ctypedef struct Search:
    Unit cur[MAXU]
    int ncur
    Unit best[MAXU]
    int nbest
    int key
    int nodes


cdef int _tractors_from(Trump* T, int es, int start, int8_t* cnt, int minw, int minl,
                        Unit* out, int cap) noexcept nogil:
    """All tractors whose lowest card is `start` (members are suit indices)."""
    cdef Path a[16]
    cdef Path b[16]
    cdef Path* cur = a
    cdef Path* nxt = b
    cdef Path* tmp
    cdef Path p
    cdef int ncur = 0, nn, i, k, found = 0, width = cnt[start], c
    if width < minw:
        return 0
    for k in range(T.nsucc[es][start]):
        cur[ncur].len = 1
        cur[ncur].m[0] = start
        cur[ncur].nxt = T.succ[es][start][k]
        ncur += 1
    while ncur:
        nn = 0
        for i in range(ncur):
            p = cur[i]
            c = cnt[p.nxt]
            if c < 2:
                continue
            if c < width:
                width = c
            p.m[p.len] = p.nxt
            p.len += 1
            if width >= minw and p.len >= minl and found < cap:
                out[found].w = width
                out[found].len = p.len
                memcpy(out[found].c, p.m, MAXT)
                found += 1
            if p.len < MAXT:
                for k in range(T.nsucc[es][p.nxt]):
                    if nn < 16:
                        nxt[nn] = p
                        nxt[nn].nxt = T.succ[es][p.nxt][k]
                        nn += 1
        tmp = cur
        cur = nxt
        nxt = tmp
        ncur = nn
    return found


cdef inline void _consider(Search* S) noexcept nogil:
    cdef int i, key = 0, k
    for i in range(S.ncur):
        k = 2 * S.cur[i].w * S.cur[i].len + (S.cur[i].len > 1)
        if k > key:
            key = k
    if key >= S.key:
        S.key = key
        S.nbest = S.ncur
        memcpy(S.best, S.cur, S.ncur * sizeof(Unit))


cdef void _splits(Trump* T, int es, int8_t* cnt, int num, int lo, Search* S) noexcept nogil:
    cdef Unit starts[40]
    cdef int n, i, j, card = -1
    cdef bint consumed
    S.nodes += 1
    if S.nodes > 20000:
        return
    for i in range(lo, T.n[es]):
        if cnt[i]:
            card = i
            break
    if card < 0 or S.ncur >= MAXU:
        return
    n = _tractors_from(T, es, card, cnt, 2 + T.P.width, 2 + T.P.length, starts, 39)
    consumed = n > 0
    for i in range(n):
        for j in range(starts[i].len):
            if cnt[starts[i].c[j]] != starts[i].w:
                consumed = False
    if not consumed:
        starts[n].w = cnt[card]
        starts[n].len = 1
        starts[n].c[0] = card
        n += 1
    for i in range(n):
        if starts[i].w * starts[i].len == num:
            S.cur[S.ncur] = starts[i]
            S.ncur += 1
            _consider(S)
            S.ncur -= 1
            return
    for i in range(n):
        for j in range(starts[i].len):
            cnt[starts[i].c[j]] -= starts[i].w
        S.cur[S.ncur] = starts[i]
        S.ncur += 1
        _splits(T, es, cnt, num - starts[i].w * starts[i].len, starts[i].c[0], S)
        S.ncur -= 1
        for j in range(starts[i].len):
            cnt[starts[i].c[j]] += starts[i].w


cdef int decompose(Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil:
    """Read a one-suit set of cards as units, preferring the longest single unit."""
    cdef Search S
    cdef int8_t tmp[MAXI]
    cdef int i, j, total = 0, distinct = 0, last = 0
    cdef Unit u
    for i in range(T.n[es]):
        total += cnt[i]
        if cnt[i]:
            distinct += 1
            last = i
    f.suit = es
    f.size = total
    f.nu = 0
    if total == 0:
        return 0
    if distinct == 1:
        f.nu = 1
        f.u[0].w = cnt[last]
        f.u[0].len = 1
        f.u[0].c[0] = T.order[es][last]
        return 1
    memcpy(tmp, cnt, MAXI)
    S.ncur = 0
    S.nbest = 0
    S.key = -1
    S.nodes = 0
    _splits(T, es, tmp, total, 0, &S)
    for i in range(S.nbest):
        u = S.best[S.nbest - 1 - i]  # the reference lists the last split first
        j = i
        while j > 0 and (f.u[j - 1].w * f.u[j - 1].len > u.w * u.len or (
                f.u[j - 1].w * f.u[j - 1].len == u.w * u.len and f.u[j - 1].c[0] > u.c[0])):
            f.u[j] = f.u[j - 1]
            j -= 1
        f.u[j] = u
    f.nu = S.nbest
    for i in range(f.nu):
        for j in range(f.u[i].len):
            f.u[i].c[j] = T.order[es][f.u[i].c[j]]
    return f.nu


cdef int _rainbow_format(Trump* T, Play* p, Format* f) noexcept nogil:
    """One unit per rank, if each comes in four suits. Returns 0 for anything else."""
    cdef uint8_t count[13]
    cdef uint8_t suits[13]
    cdef uint8_t first[13]
    cdef int i, c, r, s
    memset(count, 0, sizeof(count))
    memset(suits, 0, sizeof(suits))
    for i in range(p.n):
        c = p.c[i]
        if c >= SMALL_JOKER:
            return 0
        r = c % 13
        if count[r] == 0 or T.order_all[c] < T.order_all[first[r]]:
            first[r] = c
        count[r] += 1
        suits[r] |= 1 << T.es[c]
    f.suit = RAINBOW
    f.size = p.n
    f.nu = 0
    for r in range(13):
        if count[r] == 0:
            continue
        s = 0
        for i in range(NES):
            s += (suits[r] >> i) & 1
        if s < 4 or count[r] < T.P.rainbow:
            return 0
        f.u[f.nu].w = count[r]
        f.u[f.nu].len = 1
        f.u[f.nu].c[0] = first[r]
        f.nu += 1
    return f.nu


cdef int format_from_play(Trump* T, Play* p, Format* f) noexcept nogil:
    """Format set by a lead; returns 0 when the cards span several suits."""
    cdef int8_t cnt[MAXI]
    cdef int i, es
    if p.n == 0:
        return 0
    es = T.es[p.c[0]]
    memset(cnt, 0, MAXI)
    for i in range(p.n):
        if T.es[p.c[i]] != es:
            return _rainbow_format(T, p, f) if T.P.rainbow else 0
        cnt[T.idx[p.c[i]]] += 1
    return decompose(T, es, cnt, f)


# ------------------------------------------------------------- the matching ladder

EXACT = 20          # cards in one unit up to which the ladder is complete
LONGEST = 20000     # steps for units beyond that


@cython.wraparound(True)
def _partitions(n, top):
    """Integer partitions of n with parts up to `top`, largest parts first."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, top), 0, -1):
        for rest in _partitions(n - first, first):
            yield (first, *rest)


@lru_cache(maxsize=None)
@cython.wraparound(True)
def _chains_of(values):
    """Ways to string groups of these sizes together, longest chains first.

    Follows the reference, which numbers the groups, but drops arrangements that look the
    same as an earlier one at every step: there are far fewer of those.
    """
    if len(values) == 1:
        return ((values,),)
    new, out = values[-1:], []
    for part in _chains_of(values[:-1]):
        for i in range(len(part)):
            out.append((*part[:i], part[i] + new, *part[i + 1:]))
        out.append((*part, new))
    out = list(dict.fromkeys(out))
    out.sort(key=lambda a: (-max(map(len, a)), len(a)))
    return tuple(out)


@cython.wraparound(True)
def _perms(values):
    """Distinct permutations of a descending tuple, in descending order."""
    if not values:
        yield ()
        return
    for i, v in enumerate(values):
        if i and values[i - 1] == v:
            continue
        for rest in _perms(values[:i] + values[i + 1:]):
            yield (v, *rest)


@lru_cache(maxsize=256)
@cython.wraparound(True)
def _simpler(width, length):
    """Every way to structure the cards of one unit that ranks below the unit itself, hardest
    to satisfy first.

    The reference cannot list them in reasonable time for more than about EXACT cards. There,
    groups of different sizes are never asked to be adjacent.
    """
    unit, num, seen = (width,) * length, width * length, {}
    for part in _partitions(num, width):
        big = tuple(v for v in part if v > 1)
        ones = ((1,),) * (len(part) - len(big))
        if not big:
            seen.setdefault(ones)
            continue
        if num <= EXACT:
            arrangements = _chains_of(big)
        elif len(seen) >= LONGEST:
            continue
        elif big[0] == big[-1]:
            arrangements = [[big[:k] for k in chain] for chain in _partitions(len(big), len(big))]
        else:
            arrangements = [[(v,) for v in big]]
        for groups in arrangements:
            if all(g[0] == g[-1] for g in groups):
                options = [groups]
            else:
                options = product(*(list(_perms(g)) for g in groups))
            for option in options:
                seen.setdefault(tuple(sorted((*option, *ones), reverse=True)))
    order = list(seen)
    # Tractors of singles, which a house rule allows, have nothing simpler.
    return order[order.index((unit,)) + 1:] if (unit,) in seen else []


@lru_cache(maxsize=4096)
@cython.wraparound(True)
def _ladder(shape, tractors_only):
    """Requirements a follower must try, in order, for a lead with these units.

    With tractors_only, units that are no tractors never ask for one.
    """
    pending = [_simpler(unit[0], len(unit))[::-1] for unit in shape]
    current = [(unit,) for unit in shape]
    ladder = [tuple(shape)]
    index = list(range(len(shape)))
    while True:
        index.sort(key=lambda i: -len(pending[i]))
        i = index[0]
        if not pending[i]:
            return tuple(ladder)
        current[i] = pending[i].pop()
        if tractors_only and any(
            len(g) > 1 for j in index if len(shape[j]) == 1 for g in current[j]
        ):
            continue
        ladder.append(tuple(sorted((g for j in index for g in current[j]), reverse=True)))


cdef ReqList* _build(object shape, bint tractors_only) except NULL:
    ladder = [
        req for req in _ladder(shape, tractors_only)
        if sum(len(g) > 1 for g in req) <= 8 and all(len(g) <= MAXT for g in req)
    ]
    cdef ReqList* out = <ReqList*>malloc(sizeof(ReqList))
    cdef Req* r
    cdef int i, k, w
    if out == NULL:
        raise MemoryError
    out.n = len(ladder)
    out.r = <Req*>calloc(max(1, out.n), sizeof(Req))
    if out.r == NULL:
        free(out)
        raise MemoryError
    for i, req in enumerate(ladder):
        r = &out.r[i]
        for group in req:
            if len(group) > 1:
                r.alen[r.nadj] = len(group)
                for k, w in enumerate(group):
                    r.aw[r.nadj][k] = w
                r.nadj += 1
            else:
                r.nt[group[0]] += 1
            for w in group:
                r.flat[w] += 1
    for i in range(out.n - 1, -1, -1):
        out.r[i].next = i + 1
        if i + 1 < out.n and memcmp(out.r[i].flat, out.r[i + 1].flat, MAXD + 1) == 0:
            out.r[i].next = out.r[i + 1].next
    return out


cdef Cache* cache_new() noexcept nogil:
    return <Cache*>calloc(1, sizeof(Cache))


cdef void cache_free(Cache* c) noexcept nogil:
    cdef int i
    if c == NULL:
        return
    for i in range(CACHE_SIZE):
        if c.val[i] != NULL:
            free(c.val[i].r)
            free(c.val[i])
    free(c)


cdef void _cache_clear(Cache* c) noexcept nogil:
    cdef int i
    for i in range(CACHE_SIZE):
        if c.val[i] != NULL:
            free(c.val[i].r)
            free(c.val[i])
    memset(c, 0, sizeof(Cache))


cdef ReqList* _requirements_miss(Format* f, bint tractors_only) noexcept with gil:
    cdef int i
    return _build(tuple((f.u[i].w,) * f.u[i].len for i in range(f.nu)), tractors_only)


cdef ReqList* requirements(Cache* cache, Trump* T, Format* f) noexcept nogil:
    cdef uint64_t h = 1469598103934665603ULL
    cdef int i, slot
    cdef bint tractors_only = T.P.protect == PROTECT_TRACTORS or T.P.protect == PROTECT_BOTH
    if tractors_only:
        h = (h ^ 1000003) * 1099511628211ULL
    for i in range(f.nu):
        h = (h ^ (f.u[i].w * 32 + f.u[i].len)) * 1099511628211ULL
    h |= 1
    slot = (h >> 20) & (CACHE_SIZE - 1)
    while cache.key[slot]:
        if cache.key[slot] == h:
            return cache.val[slot]
        slot = (slot + 1) & (CACHE_SIZE - 1)
    if cache.used > CACHE_SIZE // 2 or cache.steps > 200000:
        _cache_clear(cache)
        slot = (h >> 20) & (CACHE_SIZE - 1)
    cache.val[slot] = _requirements_miss(f, tractors_only)
    cache.key[slot] = h
    cache.used += 1
    cache.steps += cache.val[slot].n
    return cache.val[slot]


# ---------------------------------------------------------------- matching and legality

cdef bint _pack(int* c, uint8_t* nt, int w, int left, int* nodes) noexcept nogil:
    """Whether `left` groups of w cards and the narrower ones in nt fit piles; c[k] of size k."""
    cdef int have
    nodes[0] += 1
    if nodes[0] > 5000:
        return False
    while left == 0:
        w -= 1
        if w < 2:
            return True
        left = nt[w]
    for have in range(w, MAXD + 1):
        if c[have]:
            c[have] -= 1
            c[have - w] += 1
            if _pack(c, nt, w, left - 1, nodes):
                return True
            c[have] += 1
            c[have - w] -= 1
    return False


cdef bint _tuples_fit(int n, int8_t* cnt, uint8_t* nt) noexcept nogil:
    # Taking each wide group from the tightest pile that holds it is optimal for
    # piles of up to four cards. Larger ones may need a second look.
    cdef int c[MAXD + 1]
    cdef int whole[MAXD + 1]
    cdef int i, w, need, have, top = 0, nodes = 0
    memset(c, 0, sizeof(c))
    for i in range(n):
        if cnt[i] > 0:
            c[cnt[i]] += 1
            if cnt[i] > top:
                top = cnt[i]
    for w in range(MAXD, top, -1):
        if nt[w]:
            return False
    if top > 4:
        memcpy(whole, c, sizeof(c))
    for w in range(top, 1, -1):
        need = nt[w]
        if need == 0:
            continue
        for have in range(w, top + 1):
            while need and c[have]:
                c[have] -= 1
                c[have - w] += 1
                need -= 1
        # What is left of a pile may hold more of the same.
        for have in range(w, top + 1):
            while need and c[have]:
                c[have] -= 1
                c[have - w] += 1
                need -= 1
        if need:
            return top > 4 and _pack(whole, nt, MAXD + 1, 0, &nodes)
    return True


cdef bint _tuples_exact(int n, int8_t* cnt, uint8_t* nt) noexcept nogil:
    """The same when every group, singles too, has to be all copies of its card."""
    cdef int c[MAXD + 1]
    cdef int i, w
    memset(c, 0, sizeof(c))
    for i in range(n):
        c[cnt[i]] += 1
    for w in range(1, MAXD + 1):
        if c[w] < nt[w]:
            return False
    return True


cdef bint _chain(Trump* T, int es, int8_t* cnt, Req* r, int k, int j, int at,
                 bint exact) noexcept nogil:
    cdef int s, w = r.aw[k][j]
    cdef bint ok = False
    if cnt[at] < w or (exact and cnt[at] != w):
        return False
    cnt[at] -= w
    if j + 1 == r.alen[k]:
        ok = _match_adj(T, es, cnt, r, k + 1, exact)
    else:
        for s in range(T.nsucc[es][at]):
            if _chain(T, es, cnt, r, k, j + 1, T.succ[es][at][s], exact):
                ok = True
                break
    cnt[at] += w
    return ok


cdef bint _match_adj(Trump* T, int es, int8_t* cnt, Req* r, int k, bint exact) noexcept nogil:
    cdef int i
    if k == r.nadj:
        if exact:
            return _tuples_exact(T.n[es], cnt, r.nt)
        return _tuples_fit(T.n[es], cnt, r.nt)
    for i in range(T.n[es]):
        if cnt[i] >= r.aw[k][0] and _chain(T, es, cnt, r, k, 0, i, exact):
            return True
    return False


cdef bint can_match(Trump* T, int es, int8_t* cnt, Req* r) noexcept nogil:
    return _match_adj(T, es, cnt, r, 0, False)


cdef Req* binding_req(Cache* cache, Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil:
    """The hardest rung of the ladder that these cards can meet.

    A play is drawn from the hand, so if it met a harder rung the hand would too.
    The reference's "walk down until the play or the hand matches" is therefore the
    same as "the play must match the first rung the hand can match". That does not hold
    where longer tuples are protected, see _protected_ok.
    """
    cdef ReqList* L = requirements(cache, T, f)
    cdef int i = 0
    while i < L.n:
        if _match_adj(T, es, cnt, &L.r[i], 0, False):
            return &L.r[i]
        if L.r[i].nadj and _tuples_fit(T.n[es], cnt, L.r[i].flat):
            i += 1
        else:
            i = L.r[i].next  # the groups do not even fit without being adjacent
    return &L.r[L.n - 1]


cdef Req* whole_req(Cache* cache, Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil:
    """The hardest rung that these cards can meet with whole piles only, or else the last."""
    cdef ReqList* L = requirements(cache, T, f)
    cdef int i = 0
    while i < L.n:
        if _match_adj(T, es, cnt, &L.r[i], 0, True):
            return &L.r[i]
        if L.r[i].nadj and _tuples_exact(T.n[es], cnt, L.r[i].flat):
            i += 1
        else:
            i = L.r[i].next
    return &L.r[L.n - 1]


cdef bint _dodges(Trump* T, int es, int8_t* mine, int8_t* cnt, Req* r) noexcept nogil:
    """Whether a play splits longer tuples although the hand has the ones asked for."""
    cdef int w, i, need, left
    for w in range(2, MAXD + 1):
        need = r.nt[w]
        if need == 0:
            continue
        left = 0
        for i in range(T.n[es]):
            need -= mine[i] == w
            left += cnt[i] - mine[i] == w
        if need > 0 and left >= need:
            return True
    return False


cdef bint _protected_ok(Cache* cache, Trump* T, int es, int8_t* mine, int8_t* cnt,
                        Format* f) noexcept nogil:
    """Whether `mine` out of `cnt` follows when tuples longer than those led are protected."""
    cdef ReqList* L = requirements(cache, T, f)
    cdef Req* r
    cdef int i = 0
    while i < L.n:
        r = &L.r[i]
        if _match_adj(T, es, mine, r, 0, False):
            return not _dodges(T, es, mine, cnt, r)
        if _match_adj(T, es, cnt, r, 0, True):
            return False
        if r.nadj and (_tuples_fit(T.n[es], mine, r.flat) or _tuples_exact(T.n[es], cnt, r.flat)):
            i += 1
        else:
            i = r.next
    return True


cdef bint _holds(uint8_t* hand, Play* p) noexcept nogil:
    cdef uint8_t have[NCARD]
    cdef int i
    memcpy(have, hand, NCARD)
    for i in range(p.n):
        if p.c[i] >= NCARD or have[p.c[i]] == 0:
            return False
        have[p.c[i]] -= 1
    return True


cdef bint is_bomb(Trump* T, Play* p) noexcept nogil:
    cdef int i
    if not T.P.bombs or p.n < 4:
        return False
    for i in range(1, p.n):
        if p.c[i] != p.c[0]:
            return False
    return True


cdef bint _split_ranks(uint8_t* have, Format* f, int k) noexcept nogil:
    cdef int r
    if k == f.nu:
        return True
    for r in range(13):
        if have[r] >= f.u[k].w:
            have[r] -= f.u[k].w
            if _split_ranks(have, f, k + 1):
                have[r] += f.u[k].w
                return True
            have[r] += f.u[k].w
    return False


cdef bint rainbow_fits(uint8_t* cards, Format* f) noexcept nogil:
    """Whether these cards (counts) have as many of one rank as each unit of a rainbow."""
    cdef uint8_t have[13]
    cdef int c
    memset(have, 0, sizeof(have))
    for c in range(SMALL_JOKER):
        have[c % 13] += cards[c]
    return _split_ranks(have, f, 0)


cdef bint is_legal_follow(Cache* cache, Trump* T, uint8_t* hand, Format* f, Play* p) noexcept nogil:
    cdef uint8_t shown[NCARD]
    cdef int8_t cnt[MAXI]
    cdef int8_t mine[MAXI]
    cdef int i, in_suit = 0, have
    if p.n != f.size or not _holds(hand, p):
        return False
    if f.suit == RAINBOW:
        play_counts(p, shown)
        return rainbow_fits(shown, f) or not rainbow_fits(hand, f)
    if is_bomb(T, p):
        i = T.es[p.c[0]]
        if T.P.bombs == 1 or i == f.suit or i == TRUMP or suit_counts(T, hand, f.suit, cnt) == 0:
            return True
    memset(mine, 0, MAXI)
    for i in range(p.n):
        if T.es[p.c[i]] == f.suit:
            mine[T.idx[p.c[i]]] += 1
            in_suit += 1
    have = suit_counts(T, hand, f.suit, cnt)
    if in_suit < f.size:
        return in_suit == have
    if f.size == 1 or have == f.size or T.P.protect == PROTECT_ALL:
        return True
    if T.P.protect == PROTECT_LONGER or T.P.protect == PROTECT_BOTH:
        return _protected_ok(cache, T, f.suit, mine, cnt, f)
    return can_match(T, f.suit, mine, binding_req(cache, T, f.suit, cnt, f))


cdef bint is_legal_lead(Trump* T, uint8_t* hand, Play* p) noexcept nogil:
    cdef int i
    cdef Format f
    if p.n == 0 or not _holds(hand, p):
        return False
    for i in range(1, p.n):
        if T.es[p.c[i]] != T.es[p.c[0]]:
            return T.P.rainbow > 0 and _rainbow_format(T, p, &f) > 0
    return True


# ------------------------------------------------------------------------- winning

ctypedef struct Matcher:
    Trump* T
    Format* f
    Format* win
    Format* out
    int es
    bint outranks       # trump play over a plain-suit winner
    int ns              # units of the same shape form a group
    uint8_t group[MAXU][MAXU]
    uint8_t size[MAXU]
    int8_t cnt[MAXI]
    int nodes


cdef inline int _versus(Matcher* M, int u) noexcept nogil:
    """How unit u of the play compares with its counterpart: positive, zero or negative."""
    if M.outranks:
        return 1
    return M.T.pos[M.out.u[u].c[0]] - M.T.pos[M.win.u[u].c[0]]


cdef int _top(Trump* T, Format* f) noexcept nogil:
    cdef int i, top = -1
    for i in range(f.nu):
        top = max(top, T.pos[f.u[i].c[f.u[i].len - 1]])
    return top


cdef bint _defeats(Matcher* M) noexcept nogil:
    """Compare a complete match with the winner, by whichever rule is in force."""
    cdef int i, size, versus, best = 0, sign = 0, widest = 0
    if M.T.P.throw_win == 0:
        return True  # _match_group checked each unit
    if M.T.P.throw_win == 1:
        return M.outranks or _top(M.T, M.out) > _top(M.T, M.win)
    # The longest units that differ decide. Singles count only if there is nothing else.
    for i in range(M.f.nu):
        widest = max(widest, M.f.u[i].w * M.f.u[i].len)
    for i in range(M.f.nu):
        size = M.f.u[i].w * M.f.u[i].len
        if size <= best or (size == 1 and widest > 1):
            continue
        versus = _versus(M, i)
        if versus:
            best = size
            sign = versus
    return sign > 0


cdef bint _group_done(Matcher* M, int k) noexcept nogil:
    cdef int i
    if M.T.P.throw_win == 0:
        for i in range(M.size[k]):
            if _versus(M, M.group[k][i]) <= 0:
                return False
    return _match_group(M, k + 1)


cdef bint _match_group(Matcher* M, int k) noexcept nogil:
    """Assign the play's cards to the units of the lead, group by group.

    Units are filled in the order in which the reference searches, because the first match
    that wins is the one that later plays have to beat: narrow units before wide ones, and
    high cards before low ones.
    """
    cdef int card[MAXI]
    cdef int most[MAXI]
    cdef int cur[MAXI]
    cdef int n = 0, i, j, left, w, at
    cdef bint ok
    M.nodes += 1
    if M.nodes > 100000:
        return False
    if k == M.ns:
        return _defeats(M)
    w = M.f.u[M.group[k][0]].w
    if M.f.u[M.group[k][0]].len > 1:
        return _match_runs(M, k, 0)
    for i in range(M.T.n[M.es] - 1, -1, -1):
        if M.cnt[i] >= w:
            card[n] = i
            most[n] = M.cnt[i] // w
            cur[n] = 0
            n += 1
    left = M.size[k]
    for i in range(n):  # start with the highest cards
        cur[i] = min(left, most[i])
        left -= cur[i]
    if left:
        return False
    while True:
        at = 0
        for i in range(n):
            M.cnt[card[i]] -= cur[i] * w
            for j in range(cur[i]):
                M.out.u[M.group[k][at]].c[0] = M.T.order[M.es][card[i]]
                at += 1
        ok = _group_done(M, k)
        for i in range(n):
            M.cnt[card[i]] += cur[i] * w
        if ok:
            return True
        # Move one group from the highest card in use to the next one with room.
        i = 0
        while cur[i] == 0:
            i += 1
        left = cur[i]
        cur[i] = 0
        while True:
            i += 1
            if i >= n:
                return False
            if cur[i] < most[i]:
                break
            left += cur[i]
            cur[i] = 0
        cur[i] += 1
        left -= 1
        i = 0
        while left:
            cur[i] = min(left, most[i])
            left -= cur[i]
            i += 1


cdef bint _match_runs(Matcher* M, int k, int j) noexcept nogil:
    """Choose the j-th tractor of group k, none higher than the one before it."""
    cdef int i, hi = M.T.n[M.es] - 1
    if j == M.size[k]:
        return _group_done(M, k)
    if j:
        hi = M.T.idx[M.out.u[M.group[k][j - 1]].c[0]]
    for i in range(hi, -1, -1):
        if _match_run(M, k, j, 0, i, j > 0 and i == hi):
            return True
    return False


cdef bint _match_run(Matcher* M, int k, int j, int m, int at, bint tied) noexcept nogil:
    """`tied`: so far this tractor has the same cards as the previous one."""
    cdef int s, nxt, u = M.group[k][j], w = M.f.u[u].w
    cdef int before = 99
    cdef bint ok = False
    if M.cnt[at] < w:
        return False
    M.cnt[at] -= w
    M.out.u[u].c[m] = M.T.order[M.es][at]
    if m + 1 == M.f.u[u].len:
        ok = _match_runs(M, k, j + 1)
    else:
        if tied:
            before = M.T.idx[M.out.u[M.group[k][j - 1]].c[m + 1]]
        for s in range(M.T.nsucc[M.es][at] - 1, -1, -1):
            nxt = M.T.succ[M.es][at][s]
            if nxt <= before and _match_run(M, k, j, m + 1, nxt, tied and nxt == before):
                ok = True
                break
    M.cnt[at] += w
    return ok


cdef void _rainbow_ranks(Format* f, Play* p, Format* out) noexcept nogil:
    """The ranks a play answers a rainbow with, highest first; nu = 0 if it does not."""
    cdef uint8_t have[13]
    cdef uint8_t sizes[MAXU]
    cdef int i, j, r, w
    memset(have, 0, sizeof(have))
    for i in range(p.n):
        if p.c[i] < SMALL_JOKER:
            have[p.c[i] % 13] += 1
    for i in range(f.nu):
        w = f.u[i].w
        j = i
        while j > 0 and sizes[j - 1] < w:
            sizes[j] = sizes[j - 1]
            j -= 1
        sizes[j] = w
    out.suit = RAINBOW
    out.size = p.n
    out.nu = 0
    for i in range(f.nu):
        r = 12
        while r >= 0 and have[r] < sizes[i]:
            r -= 1
        if r < 0:
            out.nu = 0
            return
        have[r] -= sizes[i]
        j = i
        while j > 0 and out.u[j - 1].c[0] < r:
            out.u[j] = out.u[j - 1]
            j -= 1
        out.u[j].w = sizes[i]
        out.u[j].len = 1
        out.u[j].c[0] = r
        out.nu += 1


cdef void set_winner(Format* f, Play* p, Format* win) noexcept nogil:
    """The winning units right after a lead."""
    if f.suit == RAINBOW:
        _rainbow_ranks(f, p, win)
    else:
        win[0] = f[0]


cdef bint beats(Trump* T, Format* f, Format* win, Play* p, Format* out) noexcept nogil:
    """Whether p takes the trick from `win`; fills `out` with the winning units.

    Usually every unit has to beat its counterpart, in the led suit or in trump.
    """
    cdef Matcher M
    cdef int i, j, k, u, v, need, room, es = T.es[p.c[0]]
    cdef bint bombed
    if p.n != f.size:
        return False
    if f.suit == RAINBOW:
        _rainbow_ranks(f, p, out)
        for i in range(out.nu):
            if out.u[i].c[0] != win.u[i].c[0]:
                return out.u[i].c[0] > win.u[i].c[0]
        return False
    bombed = T.P.bombs and win.nu == 1 and win.u[0].len == 1 and win.u[0].w >= 4
    if is_bomb(T, p):
        if bombed and T.es[win.u[0].c[0]] == es:
            if T.pos[p.c[0]] <= T.pos[win.u[0].c[0]]:
                return False
        elif bombed and T.order_all[p.c[0]] < T.order_all[win.u[0].c[0]]:
            return False
        out.suit = es
        out.size = p.n
        out.nu = 1
        out.u[0].w = p.n
        out.u[0].len = 1
        out.u[0].c[0] = p.c[0]
        return True
    if bombed or (es != f.suit and es != TRUMP) or (win.suit == TRUMP and es != TRUMP):
        return False
    for i in range(1, p.n):
        if T.es[p.c[i]] != es:
            return False
    M.outranks = es == TRUMP and win.suit != TRUMP
    if f.nu == 1 and f.u[0].len == 1:
        for i in range(1, p.n):
            if p.c[i] != p.c[0]:
                return False
        if not M.outranks and T.pos[p.c[0]] <= T.pos[win.u[0].c[0]]:
            return False
        out.suit = es
        out.size = f.size
        out.nu = 1
        out.u[0].w = f.size
        out.u[0].len = 1
        out.u[0].c[0] = p.c[0]
        return True
    memset(M.cnt, 0, MAXI)
    for i in range(p.n):
        M.cnt[T.idx[p.c[i]]] += 1
    # Most discards fail here: too few groups of some width.
    for i in range(f.nu):
        if f.u[i].w > 1:
            need = 0
            for j in range(f.nu):
                if f.u[j].w >= f.u[i].w:
                    need += f.u[j].len
            room = 0
            for j in range(T.n[es]):
                room += M.cnt[j] // f.u[i].w
            if room < need:
                return False
    M.T = T
    M.f = f
    M.win = win
    M.out = out
    M.es = es
    M.nodes = 0
    M.ns = 0
    out.suit = es
    out.size = f.size
    out.nu = f.nu
    for i in range(f.nu):
        out.u[i].w = f.u[i].w
        out.u[i].len = f.u[i].len
        k = 0
        while k < M.ns:
            u = M.group[k][0]
            if f.u[u].w == f.u[i].w and f.u[u].len == f.u[i].len:
                break
            k += 1
        if k < M.ns:
            M.group[k][M.size[k]] = i
            M.size[k] += 1
            continue
        # A new shape. Keep them in order: by width, then by length.
        while k > 0:
            v = M.group[k - 1][0]
            if f.u[v].w < f.u[i].w or (f.u[v].w == f.u[i].w and f.u[v].len < f.u[i].len):
                break
            M.size[k] = M.size[k - 1]
            memcpy(M.group[k], M.group[k - 1], M.size[k])
            k -= 1
        M.group[k][0] = i
        M.size[k] = 1
        M.ns += 1
    return _match_group(&M, 0)


cdef bint unit_beatable(Trump* T, int es, int8_t* cnt, Unit* u) noexcept nogil:
    """Whether a player holding `cnt` in this suit can beat one unit of a throw."""
    cdef Unit found[2]
    cdef int i
    if u.len == 1:
        for i in range(T.n[es] - 1, -1, -1):
            if T.opos[es][i] <= T.pos[u.c[0]]:
                return False
            if cnt[i] >= u.w:
                return True
        return False
    for i in range(T.idx[u.c[1]], T.n[es]):
        if cnt[i] and _tractors_from(T, es, i, cnt, u.w, u.len, found, 1):
            return True
    return False


cdef int beatable(Trump* T, uint8_t* cards, Format* f) noexcept nogil:
    """The first unit of a lead that a player holding `cards` can beat, or -1."""
    cdef int8_t cnt[MAXI]
    cdef uint8_t have[13]
    cdef int i, c, r
    if f.suit == RAINBOW:
        memset(have, 0, sizeof(have))
        for c in range(SMALL_JOKER):
            have[c % 13] += cards[c]
        for i in range(f.nu):
            for r in range(f.u[i].c[0] % 13 + 1, 13):
                if have[r] >= f.u[i].w:
                    return i
        return -1
    if suit_counts(T, cards, f.suit, cnt) == 0:
        return -1
    for i in range(f.nu):
        if unit_beatable(T, f.suit, cnt, &f.u[i]):
            return i
    return -1


# ----------------------------------------------------------- other readings of a lead

cdef list _all_splits(Trump* T, int es, int8_t* cnt, int num, int lo, int* nodes):
    cdef Unit starts[40]
    cdef int n, i, j, card = -1
    cdef bint consumed
    nodes[0] += 1
    for i in range(lo, T.n[es]):
        if cnt[i]:
            card = i
            break
    if num == 0 or card < 0 or nodes[0] > 20000:
        return []
    n = _tractors_from(T, es, card, cnt, 2 + T.P.width, 2 + T.P.length, starts, 39)
    consumed = n > 0
    for i in range(n):
        for j in range(starts[i].len):
            if cnt[starts[i].c[j]] != starts[i].w:
                consumed = False
    if not consumed:
        starts[n].w = cnt[card]
        starts[n].len = 1
        starts[n].c[0] = card
        n += 1
    out = []
    for i in range(n):
        unit = (starts[i].w * starts[i].len, starts[i].c[0], starts[i].w,
                tuple(starts[i].c[j] for j in range(starts[i].len)))
        if unit[0] == num:
            return [[unit]]
    for i in range(n):
        unit = (starts[i].w * starts[i].len, starts[i].c[0], starts[i].w,
                tuple(starts[i].c[j] for j in range(starts[i].len)))
        for j in range(starts[i].len):
            cnt[starts[i].c[j]] -= starts[i].w
        for rest in _all_splits(T, es, cnt, num - unit[0], starts[i].c[0], nodes):
            out.append([*rest, unit])
        for j in range(starts[i].len):
            cnt[starts[i].c[j]] += starts[i].w
    return out


cdef list readings(Trump* T, Play* p):
    """Every way to read a lead as units, [(copies, [cards]), ...] each, the usual one first."""
    cdef Format f
    cdef int8_t cnt[MAXI]
    cdef int i, j, nodes = 0
    if not format_from_play(T, p, &f):
        return []
    usual = [(f.u[i].w, [f.u[i].c[j] for j in range(f.u[i].len)]) for i in range(f.nu)]
    out = [usual]
    if f.suit == RAINBOW:
        return out
    memset(cnt, 0, MAXI)
    for i in range(p.n):
        cnt[T.idx[p.c[i]]] += 1
    for split in _all_splits(T, f.suit, cnt, p.n, 0, &nodes):
        split.sort(key=lambda u: u[:2])
        units = [(u[2], [T.order[f.suit][i] for i in u[3]]) for u in split]
        if units not in out:
            out.append(units)
    return out


cdef int reading_format(Trump* T, Play* p, units, Format* f) except -1:
    """The format of a lead whose player chose how to read it, or the usual one for None."""
    cdef int i, j
    if not format_from_play(T, p, f):
        raise ValueError("lead spans several suits")
    if units is None:
        return 0
    asked = sorted((w, sorted(cards)) for w, cards in units)
    for option in readings(T, p):
        if sorted((w, sorted(cards)) for w, cards in option) == asked:
            f.nu = len(option)
            for i, (w, cards) in enumerate(option):
                f.u[i].w = w
                f.u[i].len = len(cards)
                for j, c in enumerate(cards):
                    f.u[i].c[j] = c
            return 0
    raise ValueError("these cards cannot be read that way")


cdef int read_policy(Policy* P, row) except -1:
    P.protect, P.throw_win, P.width, P.length, P.bombs, P.rainbow = row
    return 0


# ------------------------------------------------------------------ Python interface

cdef class Rules:
    """Legality queries for one trump declaration. suit=None means no-trump.

    `policy` is HouseRules.trick_rules(), for other trick rules than the usual ones.
    """
    cdef Trump T
    cdef Cache* cache

    def __cinit__(self, int rank, suit=None, policy=(0, 0, 0, 0, 0, 0)):
        cdef Policy P
        if not 0 <= rank < 13 + (suit is None) or (suit is not None and not 0 <= suit < 4):
            raise ValueError("rank must be 0..12, or 13 without a suit, and suit 0..3 or None")
        read_policy(&P, policy)
        trump_init(&self.T, rank, -1 if suit is None else suit, &P)
        self.cache = cache_new()
        if self.cache == NULL:
            raise MemoryError

    def __dealloc__(self):
        cache_free(self.cache)

    cdef int _play(self, cards, Play* p) except -1:
        if len(cards) > MAXP:
            raise ValueError("too many cards")
        p.n = len(cards)
        for i, c in enumerate(cards):
            if not 0 <= c < NCARD:
                raise ValueError(f"bad card {c}")
            if cards.count(c) > MAXD:
                raise ValueError("more copies of a card than decks")
            p.c[i] = c
        return 0

    cdef int _card(self, int card) except -1:
        if not 0 <= card < NCARD:
            raise ValueError(f"bad card {card}")
        return card

    cdef int _hand(self, cards, uint8_t* hand) except -1:
        memset(hand, 0, NCARD)
        for c in cards:
            if not 0 <= c < NCARD:
                raise ValueError(f"bad card {c}")
            hand[c] += 1
            if hand[c] > MAXD:
                raise ValueError("more copies of a card than decks")
        return 0

    def effective_suit(self, int card):
        return self.T.es[self._card(card)]

    def strength(self, int card):
        return self.T.pos[self._card(card)]

    def units(self, cards):
        """[(copies, [cards])] for a one-suit lead, or None if suits are mixed."""
        cdef Play p
        cdef Format f
        self._play(cards, &p)
        if not format_from_play(&self.T, &p, &f):
            return None
        return [(f.u[i].w, [f.u[i].c[j] for j in range(f.u[i].len)]) for i in range(f.nu)]

    def readings(self, cards):
        """Every way to read a lead, like `units`. The first is used unless another is chosen."""
        cdef Play p
        self._play(cards, &p)
        return readings(&self.T, &p)

    def is_legal_lead(self, hand, cards):
        cdef uint8_t h[NCARD]
        cdef Play p
        self._hand(hand, h)
        self._play(cards, &p)
        return bool(is_legal_lead(&self.T, h, &p))

    def is_legal_follow(self, hand, lead, cards, reading=None):
        cdef uint8_t h[NCARD]
        cdef Play p, q
        cdef Format f
        self._hand(hand, h)
        self._play(lead, &q)
        self._play(cards, &p)
        reading_format(&self.T, &q, reading, &f)
        return bool(is_legal_follow(self.cache, &self.T, h, &f, &p))

    def winner(self, plays, reading=None):
        """Index of the winning play; plays[0] is the lead."""
        cdef Format f, win, out
        cdef Play p
        cdef int best = 0
        if not plays:
            raise ValueError("no plays")
        self._play(plays[0], &p)
        reading_format(&self.T, &p, reading, &f)
        set_winner(&f, &p, &win)
        for i, cards in enumerate(plays[1:], 1):
            self._play(cards, &p)
            if beats(&self.T, &f, &win, &p, &out):
                win = out
                best = i
        return best

    def check_throw(self, cards, others, reading=None):
        """Cards actually led when `others` (hands in turn order) may object."""
        cdef Format f
        cdef Play p
        cdef uint8_t h[NCARD]
        cdef int i, j
        self._play(cards, &p)
        reading_format(&self.T, &p, reading, &f)
        if f.nu > 1:
            for hand in others:
                self._hand(hand, h)
                i = beatable(&self.T, h, &f)
                if i >= 0 and f.suit == RAINBOW:
                    return sorted(c for c in cards if c % 13 == f.u[i].c[0] % 13)
                if i >= 0:
                    return [f.u[i].c[j] for j in range(f.u[i].len) for _ in range(f.u[i].w)]
        return sorted(cards)
