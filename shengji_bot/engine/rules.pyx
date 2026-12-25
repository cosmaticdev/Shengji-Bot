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
    Trick::play_cards (throw check)           -> unit_beatable

`tools/oracle` runs the original Rust next to this port, and
`tests/test_oracle.py` checks that the two agree. See THIRD_PARTY_NOTICES.md.

Cards are integers: suit * 13 + rank with suits spades, hearts, diamonds, clubs
and ranks 0 (two) .. 12 (ace); 52 is the small joker and 53 the big joker.
"""

from functools import lru_cache
from itertools import product

from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset


# --------------------------------------------------------------------------- cards

cdef void trump_init(Trump* T, int rank, int suit) noexcept nogil:
    cdef int s, r, e, i, j, p, c, k
    memset(T, 0, sizeof(Trump))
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
    for e in range(NES):
        for i in range(T.n[e]):
            k = 0
            for j in range(i + 1, T.n[e]):
                if T.opos[e][j] == T.opos[e][i] + 1:
                    T.succ[e][i][k] = j
                    k += 1
            T.nsucc[e][i] = k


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
    n = _tractors_from(T, es, card, cnt, 2, 2, starts, 39)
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
            return 0
        cnt[T.idx[p.c[i]]] += 1
    return decompose(T, es, cnt, f)


# ------------------------------------------------------------- the matching ladder

def _partitions(n, top=None):
    """Integer partitions of n, largest parts first."""
    top = n if top is None else top
    if n == 0:
        yield ()
        return
    for first in range(min(n, top), 0, -1):
        for rest in _partitions(n - first, first):
            yield (first, *rest)


@lru_cache(maxsize=None)
def _assignments(n):
    """Ways to chain n groups into adjacent runs, longest chains first."""
    if n == 1:
        return [[[0]]]
    out = []
    for part in _assignments(n - 1):
        for i in range(len(part)):
            out.append([[*p, n - 1] if i == j else p for j, p in enumerate(part)])
        out.append([*part, [n - 1]])
    out.sort(key=lambda a: (-max(map(len, a)), len(a)))
    return out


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


@lru_cache(maxsize=None)
def _full_ordering(num):
    """Every way to structure `num` cards, hardest to satisfy first."""
    seen = {}
    for part in _partitions(num):
        big = tuple(v for v in part if v > 1)
        ones = [(1,)] * (len(part) - len(big))
        # Groups wider than MAXD identical cards cannot exist. The chain
        # enumeration grows as a Bell number, so skip those here.
        if big and big[0] > MAXD:
            continue
        if not big:
            seen.setdefault(tuple(ones))
            continue
        for chains in _assignments(len(big)):
            groups = [tuple(big[i] for i in c) for c in chains]
            if all(len(set(g)) == 1 for g in groups):
                options = [groups]
            else:
                options = product(*(list(_perms(g)) for g in groups))
            for option in options:
                seen.setdefault(tuple(sorted([*option, *ones], reverse=True)))
    return tuple(seen)


@lru_cache(maxsize=None)
def _ladder(shape):
    """Requirements a follower must try, in order, for a lead with these units."""
    pending = []
    for unit in shape:
        order = _full_ordering(sum(unit)) if unit[0] <= MAXD else ()
        if (unit,) in order:
            order = order[order.index((unit,)) + 1:]
        pending.append(list(reversed(order)))
    current = [((*unit,),) for unit in shape]
    ladder = [tuple(shape)]
    index = list(range(len(shape)))
    while True:
        index.sort(key=lambda i: -len(pending[i]))
        i = index[0]
        if not pending[i]:
            return tuple(ladder)
        current[i] = pending[i].pop()
        ladder.append(tuple(sorted((g for j in index for g in current[j]), reverse=True)))


cdef ReqList* _build(object shape) except NULL:
    ladder = [
        req for req in _ladder(shape)
        if sum(len(g) > 1 for g in req) <= 8 and all(len(g) <= MAXT for g in req)
    ]
    cdef ReqList* out = <ReqList*>malloc(sizeof(ReqList))
    cdef Req* r
    out.n = len(ladder)
    out.r = <Req*>calloc(max(1, out.n), sizeof(Req))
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


cdef ReqList* _requirements_miss(Format* f) noexcept with gil:
    cdef int i
    return _build(tuple((f.u[i].w,) * f.u[i].len for i in range(f.nu)))


cdef ReqList* requirements(Cache* cache, Format* f) noexcept nogil:
    cdef uint64_t h = 1469598103934665603ULL
    cdef int i, slot
    for i in range(f.nu):
        h = (h ^ (f.u[i].w * 32 + f.u[i].len)) * 1099511628211ULL
    h |= 1
    slot = (h >> 20) & (CACHE_SIZE - 1)
    while cache.key[slot]:
        if cache.key[slot] == h:
            return cache.val[slot]
        slot = (slot + 1) & (CACHE_SIZE - 1)
    if cache.used > CACHE_SIZE // 2:
        _cache_clear(cache)
        slot = (h >> 20) & (CACHE_SIZE - 1)
    cache.val[slot] = _requirements_miss(f)
    cache.key[slot] = h
    cache.used += 1
    return cache.val[slot]


# ---------------------------------------------------------------- matching and legality

cdef bint _tuples_fit(int n, int8_t* cnt, Req* r) noexcept nogil:
    # Taking each wide group from the tightest pile that holds it is optimal for
    # piles of up to four cards.
    cdef int c[MAXD + 1]
    cdef int i, w, need, have
    memset(c, 0, sizeof(c))
    for i in range(n):
        if cnt[i] > 0:
            c[cnt[i]] += 1
    for w in range(MAXD, 1, -1):
        need = r.nt[w]
        if need == 0:
            continue
        for have in range(w, MAXD + 1):
            while need and c[have]:
                c[have] -= 1
                c[have - w] += 1
                need -= 1
        # A pile of four holds two pairs; the leftovers were pushed back above.
        while need and w == 2 and c[2]:
            c[2] -= 1
            need -= 1
        if need:
            return False
    return True


cdef bint _chain(Trump* T, int es, int8_t* cnt, Req* r, int k, int j, int at) noexcept nogil:
    cdef int s, w = r.aw[k][j]
    cdef bint ok = False
    if cnt[at] < w:
        return False
    cnt[at] -= w
    if j + 1 == r.alen[k]:
        ok = _match_adj(T, es, cnt, r, k + 1)
    else:
        for s in range(T.nsucc[es][at]):
            if _chain(T, es, cnt, r, k, j + 1, T.succ[es][at][s]):
                ok = True
                break
    cnt[at] += w
    return ok


cdef bint _match_adj(Trump* T, int es, int8_t* cnt, Req* r, int k) noexcept nogil:
    cdef int i
    if k == r.nadj:
        return _tuples_fit(T.n[es], cnt, r)
    for i in range(T.n[es]):
        if cnt[i] >= r.aw[k][0] and _chain(T, es, cnt, r, k, 0, i):
            return True
    return False


cdef bint can_match(Trump* T, int es, int8_t* cnt, Req* r) noexcept nogil:
    return _match_adj(T, es, cnt, r, 0)


cdef Req* binding_req(Cache* cache, Trump* T, int es, int8_t* cnt, Format* f) noexcept nogil:
    """The hardest rung of the ladder that these cards can meet.

    A play is drawn from the hand, so if it met a harder rung the hand would too.
    The reference's "walk down until the play or the hand matches" is therefore the
    same as "the play must match the first rung the hand can match".
    """
    cdef ReqList* L = requirements(cache, f)
    cdef int i
    for i in range(L.n):
        if _match_adj(T, es, cnt, &L.r[i], 0):
            return &L.r[i]
    return &L.r[L.n - 1]


cdef bint _holds(uint8_t* hand, Play* p) noexcept nogil:
    cdef uint8_t have[NCARD]
    cdef int i
    memcpy(have, hand, NCARD)
    for i in range(p.n):
        if p.c[i] >= NCARD or have[p.c[i]] == 0:
            return False
        have[p.c[i]] -= 1
    return True


cdef bint is_legal_follow(Cache* cache, Trump* T, uint8_t* hand, Format* f, Play* p) noexcept nogil:
    cdef int8_t cnt[MAXI]
    cdef int8_t mine[MAXI]
    cdef int i, in_suit = 0, have
    if p.n != f.size or not _holds(hand, p):
        return False
    memset(mine, 0, MAXI)
    for i in range(p.n):
        if T.es[p.c[i]] == f.suit:
            mine[T.idx[p.c[i]]] += 1
            in_suit += 1
    have = suit_counts(T, hand, f.suit, cnt)
    if in_suit < f.size:
        return in_suit == have
    if f.size == 1 or have == f.size:
        return True
    return can_match(T, f.suit, mine, binding_req(cache, T, f.suit, cnt, f))


cdef bint is_legal_lead(Trump* T, uint8_t* hand, Play* p) noexcept nogil:
    cdef int i
    if p.n == 0 or not _holds(hand, p):
        return False
    for i in range(1, p.n):
        if T.es[p.c[i]] != T.es[p.c[0]]:
            return False
    return True


# ------------------------------------------------------------------------- winning

ctypedef struct Matcher:
    Trump* T
    Format* f
    Format* win
    Format* out
    int es
    bint outranks       # trump play over a plain-suit winner: any match wins
    uint8_t seq[MAXU]   # order in which units are assigned: tractors, then widest
    int8_t cnt[MAXI]
    int nodes


cdef bint _assign(Matcher* M, int k) noexcept nogil:
    cdef int u, i, hi, prev
    cdef bint same
    M.nodes += 1
    if M.nodes > 20000:
        return False
    if k == M.f.nu:
        return True
    u = M.seq[k]
    hi = M.T.n[M.es] - 1
    if k:
        prev = M.seq[k - 1]
        same = M.f.u[prev].w == M.f.u[u].w and M.f.u[prev].len == M.f.u[u].len
        if same:
            hi = M.T.idx[M.out.u[prev].c[0]]
    for i in range(hi, -1, -1):
        if M.cnt[i] < M.f.u[u].w:
            continue
        if not M.outranks and M.T.opos[M.es][i] <= M.T.pos[M.win.u[u].c[0]]:
            return False
        if _assign_chain(M, k, u, 0, i):
            return True
    return False


cdef bint _assign_chain(Matcher* M, int k, int u, int j, int at) noexcept nogil:
    cdef int s, w = M.f.u[u].w
    cdef bint ok = False
    if M.cnt[at] < w:
        return False
    M.cnt[at] -= w
    M.out.u[u].c[j] = M.T.order[M.es][at]
    if j + 1 == M.f.u[u].len:
        ok = _assign(M, k + 1)
    else:
        for s in range(M.T.nsucc[M.es][at]):
            if _assign_chain(M, k, u, j + 1, M.T.succ[M.es][at][s]):
                ok = True
                break
    M.cnt[at] += w
    return ok


cdef bint beats(Trump* T, Format* f, Format* win, Play* p, Format* out) noexcept nogil:
    """Whether p takes the trick from `win`; fills `out` with the winning units.

    Every unit has to beat its counterpart, in the led suit or in trump.
    """
    cdef Matcher M
    cdef int i, j, es = T.es[p.c[0]]
    if p.n != f.size or (es != f.suit and es != TRUMP) or (win.suit == TRUMP and es != TRUMP):
        return False
    for i in range(1, p.n):
        if T.es[p.c[i]] != es:
            return False
    M.outranks = es == TRUMP and win.suit != TRUMP
    if f.size == 1:
        if not M.outranks and T.pos[p.c[0]] <= T.pos[win.u[0].c[0]]:
            return False
        out.suit = es
        out.size = 1
        out.nu = 1
        out.u[0].w = 1
        out.u[0].len = 1
        out.u[0].c[0] = p.c[0]
        return True
    M.T = T
    M.f = f
    M.win = win
    M.out = out
    M.es = es
    M.nodes = 0
    memset(M.cnt, 0, MAXI)
    for i in range(p.n):
        M.cnt[T.idx[p.c[i]]] += 1
    out.suit = es
    out.size = f.size
    out.nu = f.nu
    for i in range(f.nu):
        out.u[i].w = f.u[i].w
        out.u[i].len = f.u[i].len
        j = i
        while j > 0 and _before(&f.u[i], &f.u[M.seq[j - 1]]):
            M.seq[j] = M.seq[j - 1]
            j -= 1
        M.seq[j] = i
    return _assign(&M, 0)


cdef inline bint _before(Unit* a, Unit* b) noexcept nogil:
    if a.len != b.len:
        return a.len > b.len
    return a.w > b.w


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


# ------------------------------------------------------------------ Python interface

cdef class Rules:
    """Legality queries for one trump declaration. suit=None means no-trump."""
    cdef Trump T
    cdef Cache* cache

    def __cinit__(self, int rank, suit=None):
        if not 0 <= rank < 13 + (suit is None) or (suit is not None and not 0 <= suit < 4):
            raise ValueError("rank must be 0..12, or 13 without a suit, and suit 0..3 or None")
        trump_init(&self.T, rank, -1 if suit is None else suit)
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

    def is_legal_lead(self, hand, cards):
        cdef uint8_t h[NCARD]
        cdef Play p
        self._hand(hand, h)
        self._play(cards, &p)
        return bool(is_legal_lead(&self.T, h, &p))

    def is_legal_follow(self, hand, lead, cards):
        cdef uint8_t h[NCARD]
        cdef Play p, q
        cdef Format f
        self._hand(hand, h)
        self._play(lead, &q)
        self._play(cards, &p)
        if not format_from_play(&self.T, &q, &f):
            raise ValueError("lead spans several suits")
        return bool(is_legal_follow(self.cache, &self.T, h, &f, &p))

    def winner(self, plays):
        """Index of the winning play; plays[0] is the lead."""
        cdef Format f, win, out
        cdef Play p
        cdef int best = 0
        if not plays:
            raise ValueError("no plays")
        self._play(plays[0], &p)
        if not format_from_play(&self.T, &p, &f):
            raise ValueError("lead spans several suits")
        win = f
        for i, cards in enumerate(plays[1:], 1):
            self._play(cards, &p)
            if beats(&self.T, &f, &win, &p, &out):
                win = out
                best = i
        return best

    def check_throw(self, cards, others):
        """Cards actually led when `others` (hands in turn order) may object."""
        cdef Format f
        cdef Play p
        cdef uint8_t h[NCARD]
        cdef int8_t cnt[MAXI]
        cdef int i
        self._play(cards, &p)
        if not format_from_play(&self.T, &p, &f):
            raise ValueError("lead spans several suits")
        if f.nu > 1:
            for hand in others:
                self._hand(hand, h)
                suit_counts(&self.T, h, f.suit, cnt)
                for i in range(f.nu):
                    if unit_beatable(&self.T, f.suit, cnt, &f.u[i]):
                        return [f.u[i].c[j] for j in range(f.u[i].len) for _ in range(f.u[i].w)]
        return sorted(cards)
