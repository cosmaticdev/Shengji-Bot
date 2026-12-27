"""The basics of playing as a team, which self-play alone does not teach reliably.

Copies of one network win just as often with habits that no human partner would follow. Most
of these cost nothing between copies, so nothing ever corrects them. The rules here are what
people expect of each other instead:

    leading, in the first half of a round
      trump     do not lead a single trump that others can beat
      winner    with a sure winner in a fresh plain suit, lead it (or a pair, tractor or throw)
      points    do not lead a single five, ten or king that others can beat
    following, once it is clear who wins the trick
      take      take it from the opponents if there are ten points or more in it
      feed      give a partner who wins it as many points as possible
      overtake  do not beat a partner without adding points
      keep      give opponents who win it as few points as possible

A bot in training is charged a little for breaking one (`basics` in shengji_bot/model.py), so
it still does whenever that wins clearly more. The charge is part of what its network learns to
predict, which is why the habits stay in the weights and need no code to play.

Only what the player can know is used: the own hand, and what the tier remembers.
"""

from libc.stdint cimport int64_t, uint8_t
from libc.string cimport memset

from shengji_bot.engine.game cimport PLAY, Table
from shengji_bot.engine.moves cimport others_void, play_moves, unseen_cards
from shengji_bot.engine.rules cimport (
    NCARD,
    NES,
    TRUMP,
    Format,
    beatable,
    beats,
    card_points,
    format_from_play,
)

RULES = ("trump", "winner", "points", "take", "feed", "overtake", "keep")

cdef enum:
    LONE_TRUMP = 0
    WINNER = 1
    LONE_POINTS = 2
    TAKE = 3
    FEED = 4
    OVERTAKE = 5
    KEEP = 6

# What the rules count for, relative to each other. Those about following have fewer exceptions.
cdef float[BASICS] WEIGHT = [1, 0.75, 0.5, 3, 3, 3, 2]


cdef void weigh_faults(Faults faults, int n, float* out) noexcept nogil:
    """Per candidate, how much worse it keeps to the rules than the best of the n."""
    cdef float least = 1e9
    cdef int i, k
    for i in range(n):
        out[i] = 0
        for k in range(BASICS):
            out[i] += WEIGHT[k] * faults[i][k]
        least = min(least, out[i])
    for i in range(n):
        out[i] -= least


cdef void tally_faults(Faults faults, int n, int chosen, int64_t* tally) noexcept nogil:
    """Count, for every rule that some of the n candidates break and others do not, that it
    came up (tally[2 * rule]) and whether the chosen one keeps to it (the next number)."""
    cdef float least, most
    cdef int i, k
    for k in range(BASICS):
        least = most = faults[0][k]
        for i in range(1, n):
            least = min(least, faults[i][k])
            most = max(most, faults[i][k])
        if most > least:
            tally[2 * k] += 1
            tally[2 * k + 1] += faults[chosen][k] == least


cdef bint find_faults(Round* R, int seat, int tier, Moves* M, Faults out) noexcept nogil:
    """Rate every candidate in M by every rule. False, with `out` unset, if none applies."""
    if M.n < 2:
        return False
    if R.played:
        return _following(R, seat, tier, M, out)
    if 2 * R.hn[seat] * R.n > R.ncards - R.ksize:
        return _leading(R, seat, tier, M, out)
    return False


cdef inline int _side(Round* R, int me, int s) noexcept nogil:
    """1 partner, -1 opponent, 0 not known yet."""
    if s == me:
        return 1
    if R.team[me] < 0 or R.team[s] < 0:
        return 0
    return 1 if R.team[s] == R.team[me] else -1


cdef bint _ruffed(Round* R, int seat, int tier, int es, int first) noexcept nogil:
    """Whether somebody who may be an opponent, `first` seats after `seat` or later, is out of
    this plain suit and not known to be out of trumps."""
    cdef int k, s
    if tier < 3 or es == TRUMP:
        return False
    for k in range(first, R.n):
        s = (seat + k) % R.n
        if R.played and (s - R.leader + R.n) % R.n < R.played:
            continue            # has played to this trick
        if R.voids[s][es] and not R.voids[s][TRUMP] and _side(R, seat, s) != 1:
            return True
    return False


cdef bint _leading(Round* R, int seat, int tier, Moves* M, Faults out) noexcept nogil:
    cdef Format f
    cdef uint8_t unseen[NCARD]
    cdef uint8_t strong[MAXC]
    cdef int i, es, weak
    cdef bint lone, winner = False
    unseen_cards(R, seat, tier, unseen)
    memset(out, 0, sizeof(Faults))
    for i in range(M.n):
        format_from_play(&R.T, &M.p[i], &f)
        es = f.suit
        strong[i] = True
        if es >= NES:
            continue
        lone = M.p[i].n == 1
        weak = -1
        if (lone or f.nu > 1) and not others_void(R, seat, tier, es):
            weak = beatable(&R.T, unseen, &f)
        if weak >= 0:
            # Others can beat it, or take a throw back to the part that they can beat.
            strong[i] = False
            if f.u[weak].w == 1 and f.u[weak].len == 1:
                if es == TRUMP:
                    out[i][LONE_TRUMP] = 1
                else:
                    out[i][LONE_POINTS] = card_points(f.u[weak].c[0]) > 0
        elif lone and (es == TRUMP or _ruffed(R, seat, tier, es, 1)):
            strong[i] = False
        elif lone:
            winner |= R.rounds[es] == 0
    if winner:
        for i in range(M.n):
            out[i][WINNER] = not strong[i]
    return True


cdef bint _following(Round* R, int seat, int tier, Moves* M, Faults out) noexcept nogil:
    cdef Format won
    cdef uint8_t unseen[NCARD]
    cdef int points[MAXC]
    cdef uint8_t wins[MAXC]
    cdef int i, k, j, side = _side(R, seat, R.winner), most = 0, least = 10000
    cdef int most_winning = 0
    cdef bint ruff, can_win = False, can_lose = False
    cdef float sure = 1
    if side == 0 or (side < 0 and R.played + 1 < R.n):
        return False
    for k in range(R.played + 1, R.n):
        if _side(R, seat, (R.leader + k) % R.n) != 1:
            sure = 0
    if not sure:
        # A partner may also be sure to win before everybody has played.
        if R.win.suit >= NES:
            return False
        unseen_cards(R, seat, tier, unseen)
        if beatable(&R.T, unseen, &R.win) >= 0:
            return False
        if R.win.suit != TRUMP and (R.rounds[R.win.suit] > 1 or _ruffed(R, seat, tier, R.win.suit, 1)):
            return False
        sure = 0.5
    memset(out, 0, sizeof(Faults))
    for i in range(M.n):
        points[i] = 0
        ruff = False
        for j in range(M.p[i].n):
            points[i] += card_points(M.p[i].c[j])
            ruff |= R.T.es[M.p[i].c[j]] == TRUMP
        wins[i] = beats(&R.T, &R.lead, &R.win, &M.p[i], &won)
        if wins[i]:
            can_win = True
            if not ruff or R.lead.suit == TRUMP:
                most_winning = max(most_winning, points[i])
            continue
        can_lose = True
        least = min(least, points[i])
        # Nobody has to spend trumps to give points.
        if not ruff or R.lead.suit == TRUMP:
            most = max(most, points[i])
    if not can_lose:
        most = most_winning
    for i in range(M.n):
        if side > 0:
            out[i][FEED] = sure * min(20, max(0, most - points[i])) / 10.0
            if wins[i] and can_lose and points[i] <= most:
                out[i][OVERTAKE] = sure
        elif not wins[i]:
            if can_win and R.tpts >= 10:
                out[i][TAKE] = min(2.0, R.tpts / 10.0)
            out[i][KEEP] = min(20, points[i] - least) / 10.0
    return True


def faults(Table table, int tier=5):
    """[(cards, {rule: fault})] for the plays a bot of this tier considers, for study and tests."""
    cdef Moves M
    cdef Faults out
    cdef int i, j, k
    if table.R.phase != PLAY:
        raise ValueError("not in the play phase")
    play_moves(table.cache, &table.R, table.R.turn, tier, &M)
    if not find_faults(&table.R, table.R.turn, tier, &M, out):
        memset(out, 0, sizeof(Faults))
    return [
        ([M.p[i].c[j] for j in range(M.p[i].n)],
         {RULES[k]: out[i][k] for k in range(BASICS) if out[i][k]})
        for i in range(M.n)
    ]
