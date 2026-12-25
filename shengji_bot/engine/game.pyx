"""One round of shengji: drawing and bidding, the kitty, friends, tricks and scoring.

The `cdef` functions run without the GIL and drive self-play and search. `Table`
wraps the same state for Python and validates everything it is given.

Bidding, kitty and scoring rules follow https://robertying.com/shengji/rules.html
and the default settings of https://github.com/rbtying/shengji (MIT).
"""

import secrets

from libc.string cimport memset

from shengji_bot.engine.rules cimport (
    BIG_JOKER,
    MAXD,
    MAXP,
    SMALL_JOKER,
    TRUMP,
    beats,
    cache_free,
    cache_new,
    card_points,
    format_from_play,
    is_legal_follow,
    is_legal_lead,
    play_counts,
    suit_counts,
    trump_init,
    unit_beatable,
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

cdef int kitty_size(int n, int d) noexcept nogil:
    cdef int k = (54 * d) % n
    if k == 0:
        k = n
    return k + n if k < 5 else k


cdef int friends(int n) noexcept nogil:
    return n // 2 - 1


cdef void _shuffle(Round* R, Rng* g) noexcept nogil:
    cdef int i, j
    cdef uint8_t t
    for i in range(R.ncards):
        R.deck[i] = i % NCARD
    for i in range(R.ncards - 1, 0, -1):
        j = rnd_below(g, i + 1)
        t = R.deck[i]
        R.deck[i] = R.deck[j]
        R.deck[j] = t


cdef void round_init(Round* R, int n, int d, int ff, int rank, int landlord,
                     Rng* g) noexcept nogil:
    """Shuffle. landlord=-1 means the bid decides, as in the first round of a match."""
    memset(R, 0, sizeof(Round))
    R.n = n
    R.d = d
    R.ff = ff
    R.rank = rank
    R.landlord = landlord
    R.open_seat = landlord < 0
    R.ncards = NCARD * d
    R.ksize = kitty_size(n, d)
    _shuffle(R, g)
    R.starter = landlord if landlord >= 0 else rnd_below(g, n)
    R.bid.seat = -1
    memset(R.asked, -1, MAXN)
    R.phase = DRAW


# ----------------------------------------------------------------- drawing and bidding

cdef int bid_options(Round* R, int seat, Bid* out) noexcept nogil:
    cdef int i, card, k, have, m = 0
    cdef bint joker
    cdef Bid* top = &R.bid
    for i in range(6):
        joker = i >= 4
        card = SMALL_JOKER + i - 4 if joker else i * 13 + R.rank
        have = R.hand[seat][card]
        for k in range(2 if joker else 1, have + 1):
            if top.seat == seat:
                # The leading bidder may only reinforce.
                if card != top.card or k <= top.count:
                    continue
            elif top.seat >= 0 and k <= top.count:
                if k < top.count or not joker or top.card >= card:
                    continue
            out[m].seat = seat
            out[m].card = card
            out[m].count = k
            m += 1
    return m


cdef void _take_kitty(Round* R, Rng* g) noexcept nogil:
    cdef int i, c, tail = R.ncards - R.ksize
    c = R.bid.card if R.bid.seat >= 0 else R.deck[tail]
    if R.landlord < 0:
        R.landlord = R.bid.seat if R.bid.seat >= 0 else R.starter
    trump_init(&R.T, R.rank, -1 if c >= SMALL_JOKER else c // 13)
    for i in range(tail, R.ncards):
        R.hand[R.landlord][R.deck[i]] += 1
    R.hn[R.landlord] += R.ksize
    for i in range(R.n):
        if R.ff:
            R.team[i] = 1 if i == R.landlord else -1
        else:
            R.team[i] = (i - R.landlord) % 2 == 0
    R.nf = friends(R.n) if R.ff else 0
    R.phase = BURY
    R.turn = R.landlord


cdef enum:
    MAX_REDEALS = 20


cdef void round_draw(Round* R, Rng* g) noexcept nogil:
    """Deal until somebody has a bid worth asking about, or drawing is over."""
    cdef int seat, card, redeals, tail = R.ncards - R.ksize
    cdef Bid opts[MAXB]
    while R.drawn < tail:
        seat = (R.starter + R.drawn) % R.n
        card = R.deck[R.drawn]
        R.drawn += 1
        R.hand[seat][card] += 1
        R.hn[seat] += 1
        # Ask when the choice changed, and now and then as the hand takes shape.
        # After the last card everybody is asked below.
        if R.drawn < tail and (card >= SMALL_JOKER or card % 13 == R.rank or R.asked[seat] != R.bid_no
                or R.hn[seat] % 5 == 0):
            if bid_options(R, seat, opts):
                R.turn = seat
                return
    while R.closing < R.n:
        seat = (R.starter + R.closing) % R.n
        if bid_options(R, seat, opts):
            R.turn = seat
            return
        R.closing += 1
    if R.bid.seat < 0 and R.landlord < 0 and R.redeals < MAX_REDEALS:
        # Nobody bid in the opening round: deal again. The limit keeps players who
        # never bid from dealing forever; after it, the first to draw becomes landlord.
        redeals = R.redeals + 1
        round_init(R, R.n, R.d, R.ff, R.rank, -1, g)
        R.redeals = redeals
        round_draw(R, g)
        return
    _take_kitty(R, g)


cdef void apply_bid(Round* R, Bid* b, Rng* g) noexcept nogil:
    """Record a bid (or a pass, count == 0) by the seat to act and keep dealing."""
    cdef int seat = R.turn
    cdef bint dealt = R.drawn == R.ncards - R.ksize
    if b.count:
        R.bid = b[0]
        R.bid_no += 1
        R.known[seat][b.card] = max(R.known[seat][b.card], b.count)
        R.closing = 0
    R.asked[seat] = R.bid_no
    if dealt and not b.count:
        R.closing += 1
    round_draw(R, g)


# --------------------------------------------------------------------- kitty, friends

cdef void _start_play(Round* R) noexcept nogil:
    R.phase = PLAY
    R.leader = R.landlord
    R.turn = R.landlord
    R.winner = R.landlord


cdef void apply_bury(Round* R, int card) noexcept nogil:
    R.hand[R.landlord][card] -= 1
    R.hn[R.landlord] -= 1
    R.kitty[card] += 1
    R.buried += 1
    if R.buried == R.ksize:
        if R.nf:
            R.phase = CALL
        else:
            _start_play(R)


cdef bint call_ok(Round* R, int card, int skip) noexcept nogil:
    cdef int i
    if not 0 <= card < SMALL_JOKER or not 0 <= skip < R.d or R.T.es[card] == TRUMP:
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
            t += R.pts[i]
    return t


cdef int level_delta(int points, int decks) noexcept nogil:
    """Levels won by the defenders; zero or less once the attackers take over."""
    cdef int step = 20 * decks
    if points == 0:
        return 3
    if points < 2 * step:
        return 2 if points < step else 1
    return -min(3, points // step - 2)


cdef void _resolve_throw(Round* R, Play* p) noexcept nogil:
    cdef int k, i, j, w, s
    cdef int8_t cnt[18]
    cdef Play kept
    cdef uint8_t shown[NCARD]
    for k in range(1, R.n):
        s = (R.leader + k) % R.n
        if suit_counts(&R.T, R.hand[s], R.lead.suit, cnt) == 0:
            continue
        for i in range(R.lead.nu):
            if not unit_beatable(&R.T, R.lead.suit, cnt, &R.lead.u[i]):
                continue
            # The throw fails: lead only this unit. Everyone saw the rest.
            play_counts(p, shown)
            for j in range(NCARD):
                R.known[R.leader][j] = max(R.known[R.leader][j], shown[j])
            kept.n = 0
            for j in range(R.lead.u[i].len):
                for w in range(R.lead.u[i].w):
                    kept.c[kept.n] = R.lead.u[i].c[j]
                    kept.n += 1
            R.thrown = p.n - kept.n
            R.lead.u[0] = R.lead.u[i]
            R.lead.nu = 1
            R.lead.size = kept.n
            p[0] = kept
            return


cdef void _note_follow(Round* R, int seat, Play* p) noexcept nogil:
    """What the table learns from how a player followed."""
    cdef int i, need = 0, have = 0, in_suit = 0, widest = 1, s = R.lead.suit
    cdef uint8_t c[NCARD]
    for i in range(p.n):
        if R.T.es[p.c[i]] == s:
            in_suit += 1
    if in_suit < p.n:
        R.voids[seat][s] = 1
        R.nopair[seat][s] = 1
        return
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
    if R.team[R.winner] == 0:
        for i in range(NCARD):
            k += R.kitty[i] * card_points(i)
        for i in range(R.lead.nu):
            big = max(big, R.lead.u[i].w * R.lead.u[i].len)
        R.bonus = 2 * big * k
        R.att += R.bonus
    R.delta = level_delta(R.att, R.d)
    R.defended = R.att < 40 * R.d
    R.phase = DONE


cdef void _end_trick(Round* R) noexcept nogil:
    cdef int k, i, f, s, open_calls = 0
    if R.ff:
        for k in range(R.n):
            s = (R.leader + k) % R.n
            for i in range(R.plays[s].n):
                for f in range(R.nf):
                    if R.fcard[f] != R.plays[s].c[i]:
                        continue
                    if R.fskip[f]:
                        R.fskip[f] -= 1
                    elif R.fseat[f] < 0:
                        R.fseat[f] = s
                        R.team[s] = 1
        for f in range(R.nf):
            open_calls += R.fseat[f] < 0
        if open_calls == 0 or R.hn[R.leader] == 0:
            for s in range(R.n):
                if R.team[s] < 0:
                    R.team[s] = 0
    R.pts[R.winner] += R.tpts
    R.tricks += 1
    if R.hn[R.leader] == 0:
        _finish(R)
        return
    R.leader = R.winner
    R.turn = R.winner
    R.played = 0
    R.tpts = 0


cdef void apply_play(Round* R, Play* play) noexcept nogil:
    """Play cards for the seat to act. The play must already be known to be legal."""
    cdef int seat = R.turn, i, c
    cdef Play p = play[0]
    cdef Format out
    if R.played == 0:
        R.thrown = 0
        format_from_play(&R.T, &p, &R.lead)
        if R.lead.nu > 1:
            _resolve_throw(R, &p)
        R.win = R.lead
        R.winner = seat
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

PHASES = ("draw", "bury", "call", "play", "done")


cdef list _cards(uint8_t* counts):
    return [c for c in range(NCARD) for _ in range(counts[c])]


def levels_for(int attack_points, int decks):
    """Levels won by the defenders for this score (negative: won by the attackers)."""
    return level_delta(attack_points, decks)


cdef class Table:
    """A round that checks every action. Seats are 0..players-1 in playing order.

    landlord=None opens a new match: whoever wins the bid becomes the landlord.
    """

    def __cinit__(self, *args, **kwargs):
        self.cache = cache_new()
        if self.cache == NULL:
            raise MemoryError

    def __dealloc__(self):
        cache_free(self.cache)

    def __init__(self, int players=4, int decks=2, bint finding_friends=False, int rank=0,
                 landlord=None, seed=None):
        if not 4 <= players <= 8 or not 2 <= decks <= MAXD:
            raise ValueError("supported: 4-8 players and 2-4 decks")
        if players % 2 and not finding_friends:
            raise ValueError("an odd number of players needs finding_friends=True")
        if not 0 <= rank < 13:
            raise ValueError("rank must be 0 (two) to 12 (ace)")
        if landlord is not None and not 0 <= landlord < players:
            raise ValueError("landlord must be a seat")
        self.g.s = secrets.randbits(63) if seed is None else seed & (2**64 - 1)
        self._log = []
        round_init(&self.R, players, decks, finding_friends, rank,
                   -1 if landlord is None else landlord, &self.g)
        round_draw(&self.R, &self.g)

    @classmethod
    def from_hands(cls, hands, kitty, *, int rank, suit, int landlord=0, int decks=2,
                   calls=None):
        """Start at the first trick with known cards. `calls` (friends) implies finding friends."""
        cdef Table t = cls(len(hands), decks, calls is not None, rank, landlord, 0)
        cdef Round* R = &t.R
        cdef int s, c
        if suit is not None and not 0 <= suit < 4:
            raise ValueError("suit must be 0..3 or None")
        deck = [*kitty, *(c for h in hands for c in h)]
        if any(not 0 <= c < NCARD for c in deck) or any(deck.count(c) > decks for c in set(deck)):
            raise ValueError("cards do not come from these decks")
        if len({len(h) for h in hands}) != 1:
            raise ValueError("hands must be the same size")
        round_init(R, len(hands), decks, calls is not None, rank, landlord, &t.g)
        trump_init(&R.T, rank, -1 if suit is None else suit)
        for s, hand in enumerate(hands):
            for c in hand:
                R.hand[s][c] += 1
            R.hn[s] = len(hand)
            R.team[s] = (1 if s == landlord else -1) if R.ff else (s - landlord) % 2 == 0
        for c in kitty:
            R.kitty[c] += 1
        R.ksize = R.buried = len(kitty)
        R.turn = landlord
        if R.ff:
            R.nf = friends(R.n)
            R.phase = CALL
            for card, nth in calls:
                t.call(card, nth)
        else:
            _start_play(R)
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
        """draw, bury, call, play or done."""
        return PHASES[self.R.phase]

    @property
    def turn(self):
        """Seat that must act now, or None when the round is over."""
        return None if self.R.phase == DONE else self.R.turn

    @property
    def rank(self):
        return self.R.rank

    @property
    def landlord(self):
        return None if self.R.landlord < 0 else self.R.landlord

    @property
    def trump_suit(self):
        """0..3, None for no-trump. Only meaningful once drawing is over."""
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
                "kitty_bonus": R.bonus}

    def hand(self, int seat):
        self._seat(seat)
        return _cards(self.R.hand[seat])

    def kitty(self):
        """The buried cards. Only the landlord may look before the round ends."""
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

    def bids(self):
        """[(card, count)] the seat to act may bid."""
        cdef Bid out[MAXB]
        self._need(DRAW)
        return [(out[i].card, out[i].count)
                for i in range(bid_options(&self.R, self.R.turn, out))]

    def bid(self, int card, int count):
        cdef Bid b
        if (card, count) not in self.bids():
            raise ValueError("illegal bid")
        b.seat = self.R.turn
        b.card = card
        b.count = count
        apply_bid(&self.R, &b, &self.g)

    def pass_bid(self):
        cdef Bid b
        self._need(DRAW)
        b.seat = self.R.turn
        b.card = 0
        b.count = 0
        apply_bid(&self.R, &b, &self.g)

    def bury(self, cards):
        """Put cards from the landlord's hand into the kitty (all at once or in parts)."""
        self._need(BURY)
        cards = list(cards)
        if len(cards) > self.R.ksize - self.R.buried:
            raise ValueError(f"the kitty holds {self.R.ksize} cards")
        hand = self.hand(self.R.landlord)
        if any(cards.count(c) > hand.count(c) for c in set(cards)):
            raise ValueError("cards not in hand")
        for c in cards:
            apply_bury(&self.R, c)

    def call(self, int card, int nth):
        """Name a friend: whoever plays the nth copy (0 = first) of a card."""
        self._need(CALL)
        if not call_ok(&self.R, card, nth):
            raise ValueError("friends are named by a non-trump card that is still callable")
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

    def play(self, cards):
        """Play cards and return those that count: a failed throw leads only one unit."""
        cdef Play p
        cdef int seat = self.R.turn
        cards = list(cards)
        if not self.is_legal(cards):
            raise ValueError("illegal play")
        self._play(cards, &p)
        apply_play(&self.R, &p)
        done = sorted(self.R.plays[seat].c[i] for i in range(self.R.plays[seat].n))
        self._log.append((seat, done))
        return done
