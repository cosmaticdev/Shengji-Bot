# Shengji-Bot

Bots for the card game [Shengji](https://robertying.com/shengji/rules.html) (升级, also called
tractor or 80 points) that teach themselves to play. Populations of neural networks play
each other, learn from the results, and evolve over generations, for as long as you let
them. Six trained levels are included, from a novice to a grandmaster that counts cards,
guesses who holds the rest, and plays out likely deals before it commits.

[Quick start](#quick-start) · [Levels](#the-levels) · [Commands](#commands) ·
[Training](#training-your-own) · [Using a bot in code](#using-a-bot-in-your-own-code) ·
[Rules](#rules) · [Tests](#tests)

- **Fast.** The rules, bots, network inference and self-play are Cython running without the
  GIL, so every core plays at once.
- **Correct.** The rules are a port of [rbtying/shengji](https://github.com/rbtying/shengji),
  the online game, with every option it has. Tests replay whole rounds in the original Rust
  code, with random settings, and compare each step.
- **Honest.** Bots see their own hand and what is public. Tests rearrange the hidden cards
  and check that no decision changes.

## Quick start

You need Python 3.11+ and a C compiler (Xcode Command Line Tools, gcc or MSVC).

```bash
git clone https://github.com/cosmaticdev/Shengji-Bot && cd Shengji-Bot
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

On Windows, in PowerShell:

```powershell
git clone https://github.com/cosmaticdev/Shengji-Bot; cd Shengji-Bot
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[dev]"
```

To train on a GPU, install the [right PyTorch build](#gpus) instead of the last line. Then play
a match against three level 3 bots, or choose each bot:

```bash
shengji play level3
shengji play level2 level6 level2
```

Seat 2 is your partner, seats 1 and 3 are your opponents. When it is your turn to play
cards, type `hint` to see what the first bot would do, or pick another adviser with `--hints
level6`.

## The levels

| Level | Sees | Counts cards | Networks (play) | Looks ahead |
|---|---|---|---|---|
| 1 Novice | own hand, current trick, trump, teams | no | 32 | no |
| 2 Casual | + the score | no | 64-64 | no |
| 3 Regular | + who is out of which suit; own buried cards | no | 192-192-96 | no |
| 4 Expert | + every card played so far | **yes** | 256-256-128 | no |
| 5 Master | same as level 4 | **yes** | 512-256-128 | **yes** |
| 6 Grandmaster | + who played each card | **yes** | 1024-512-256 | **yes**, smarter |

Levels differ in what they may know, how much they can learn, and how long they train.
The limits are enforced where positions are encoded
([features.pyx](shengji_bot/engine/features.pyx)) and where moves are generated
([moves.pyx](shengji_bot/engine/moves.pyx)), so a level 3 bot cannot count cards even by
accident.

Level 5 starts from level 4's final population, trains further, and also searches. For its
six best-looking plays it deals the unseen cards at random in 60 ways that fit what it knows
(hand sizes, exhausted suits, cards shown in bids and failed throws). It plays each deal on until
two more decisions of its own, asks its network how good that position is, and picks the play
with the best average, counting the network's own first estimate as four more deals.

Level 6 starts from level 5's final population and trains for 10 hours. It differs from level 5
in three ways:

- It remembers who played each card, not just which cards are gone.
- A second network learns to guess who holds each unseen card, so the deals it samples are
  likely ones rather than merely possible ones.
- Its networks are larger and trained on over 100 million rounds, and it compares eight plays
  over 100 deals.

All this takes level 6 about 0.17 s per play in the usual game (one thread of a Ryzen 7
9800X3D), and at times 0.6 s. Level 5 needs about 0.03 s.

No bot can win every round. The deal decides many of them, and other players' cards are
hidden. As a yardstick, a cheating version of an earlier level 5 that saw all hands and the
kitty still lost 8% of its rounds against that level's network.

### Results

Share of rounds won in the usual game: four players, two decks, the rules page. Every deal is
played twice with the sides swapped, and each side is one level.

| Level | vs the level below | vs rule-based bot | Self-play rounds | Training time |
|---|---|---|---|---|
| 1 Novice | 91.6% (vs random play) | 53.0% | 48 thousand | 7 s |
| 2 Casual | 59.8% | 55.9% | 384 thousand | 35 s |
| 3 Regular | 56.6% | 63.1% | 2.4 million | 5 min |
| 4 Expert | 57.2% | 70.7% | 15.2 + 4.6 million | 30 + 10 min |
| 5 Master | 61.8% | 79.0% | + 9.1 + 7.6 million | + 18 + 28 min |
| 6 Grandmaster | 57.3% | 83.3% | + 87.2 + 14.4 million | + 10 h + 1.5 h |

Second figures are for the further training in [playing as a team](#playing-as-a-team).

Levels 1-4 played 10,000 rounds per pairing (within about 1 point). Level 5 is slower because
it searches, so it played 3,000 rounds against level 4 (within about 2 points) and 1,000
against the rule-based bot (within about 3). Its edge is the search: its network alone wins only
50.1% of rounds against level 4's. Level 6 played 1,000 rounds in each pairing (within about 3
points). Without search on either side, its network beats level 5's in 59.3% of rounds (40,000,
within about half a point).

Against [`doubleup`](#opponents-from-outside), search lifts level 5 from 52.5% of rounds to 63.3%
(1,600 rounds) and level 6 from 62.1% to 69.5% (1,200 rounds), each within about 3 points.

The bots also beat the rule-based bot at every other table. Level 6's network alone, without
search, wins this share of rounds (4,000 per table, within about 2 points):

| Decks | 4 players | 6 players | 8 players |
|---|---|---|---|
| 1 | 71.7% | 66.6% | 63.5% |
| 2 | 78.3% | 74.2% | 68.7% |
| 3 | 76.5% | 76.4% | 73.7% |
| 4 | 78.4% | 78.1% | 75.9% |

| Finding friends | 4 players | 5 players | 6 players | 7 players | 8 players |
|---|---|---|---|---|---|
| 1 deck | 57.8% | 55.6% | 54.3% | 52.7% | 52.6% |
| 2 decks | 60.4% | 58.1% | 56.1% | 55.3% | 55.2% |
| 3 decks | 61.6% | 59.9% | 57.7% | 56.4% | 55.3% |
| 4 decks | 61.3% | 61.2% | 58.3% | 57.2% | 55.5% |

Shares are closer to half when finding friends because teams form during play, so both bots
usually sit on both sides. In an earlier test, a network that practised nothing else for seven
minutes won only 50.3% against one that spent the same time on every table.

Larger tables get only 3% of the practice. With fixed teams the network still wins 76.3% with
10 players and 5 decks, 74.6% with 12 and 6, and 70.3% with 16 and 8 (4,000 rounds each, within
about 2 points).

Over the 32 tables with 4-8 players and all [house rules](#house-rules) together, without search,
level 5 wins 50.0% of rounds against level 4 and level 6 wins 54.2% against level 5 (30,000
rounds each, within about 1 point).

The first training took 54 minutes for levels 1-5 and 10 hours for level 6, on Windows with a
Ryzen 7 9800X3D (8 cores, 32 GB) and a GeForce RTX 5070 Ti. On that computer `shengji bench`
measures 13,000 rounds per second for level 4 and 145,000 for the rule-based bot. An Apple M5 (10
cores, 16 GB) manages 9,900 and 154,000. Levels 1-3 and the further training of the others ran on
the M5.

## Commands

| Command | What it does |
|---|---|
| `shengji play level3` | play against bots in the terminal |
| `shengji train mybot --time 2h` | [train a bot](#training-your-own) |
| `shengji watch` | follow a run that trains in another window |
| `shengji compare old.npz new.npz` | [find out which model is better](#measuring-strength) |
| `shengji habits level4 level6` | see how often bots keep to [the basics of team play](#playing-as-a-team) |
| `shengji tournament level3 level5` | rank several bots, or all of them |
| `shengji bench level4` | measure how fast a bot plays |
| `shengji export level4 level4.pt` | [write a model for other tools](#weight-files), or rename it |

A bot is a bundled level, an `.npz` file, `rules` (a rule-based bot), `doubleup` (a stronger one
[from another project](#opponents-from-outside)) or `random`. Add `--help` to
any command for its options.

## Training your own

Name a bot and say when to stop. The best network of the final generation is kept as
`shengji_bot/models/<name>.npz`, ready for every command here.

```bash
shengji train mybot --time 2h
shengji train mybot --generations 40 --population 8
```

In a terminal, training shows a live dashboard:

![The training dashboard: progress, strength by generation and the population](docs/training.svg)

Redirected output gets one plain line per generation instead, as does `--plain`. For a run that
trains in the background, `shengji watch` opens the same dashboard.

Limits can be a training time, a number of generations or a total number of self-play
rounds. Training stops at whichever comes first, and the learning rate winds down towards it.

| Option | Meaning |
|---|---|
| `--title "My Bot"` | display name stored in the file (default: Untitled) |
| `--time 1h30m` | stop after this much training time |
| `--generations N` | stop after N generations |
| `--total-rounds N` | stop after N self-play rounds |
| `--population N` | networks per generation (default 6) |
| `--rounds N` | self-play rounds per generation, in steps of 4,000 (default 150,000) |
| `--tier N` | what it may know, 1-5; 4 counts cards, 5 also remembers who played them (default 4) |
| `--hidden 256 256 128` | layer sizes of the network that plays; `--setup-hidden` for the other |
| `--worlds 24` | finished bot searches this many deals per play; `--width` plays compared, `--depth` own plays to look ahead |
| `--belief-hidden 384 256` | add a network that guesses hidden cards for the search |
| `--against level4 level5` | more opponents to practise against |
| `--start-from RUN` | begin with the final population of another run, or with a finished model (an `.npz` file); the new networks may be wider |
| `--basics 0.15` | how much to charge for straying from [the basics of team play](#playing-as-a-team), 0 for nothing |
| `--format 4p2d 5p2d-ff` | table formats to practise, in equal shares (default: [all](#rules)) |
| `--house site` | [house rules](#house-rules) to practise (default `mixed`) |
| `--device cpu` | default: any working GPU, else the CPU |
| `--models DIR`, `--runs DIR` | where to keep models, and checkpoints with history |
| `--fresh` | ignore checkpoints and start over |
| `--plain` | a line per generation instead of the dashboard |

Every generation is saved to `runs/<name>/`, along with the best bot so far (`latest.npz`)
and `history.jsonl`, which records fitness, evolved settings and strength against the
rule-based bot. Stop with Ctrl-C and run the same command to continue. Limits count the whole
run, so raising one trains a finished bot further.

### Retraining the levels

The levels are only recipes for this trainer. They live in
[train_levels.py](train_levels.py), which retrains them all or just the ones you name. On
another computer, clone the project, install it with the right [GPU build](#gpus), and run:

```bash
python train_levels.py 1 2 3 4 5
```

That practises every table and option below and replaces the bundled files. Add `--fresh` where
older checkpoints are in `runs/`. To continue a run from elsewhere, copy its folder in `runs/`
first.

To keep the bundled files and earlier runs, train somewhere else and compare:

```bash
python train_levels.py --runs runs/team --models runs/team/models
shengji compare runs/team/models/level4.npz level4
```

Add `--refine 0.3` to go on from the bundled levels for 0.3 times the usual training, instead of
starting over.

Level 5's recipe now has a wider network (512-256-128) and level 6's kind of look-ahead (60 deals,
six plays, two decisions ahead). With the previous network, those search settings won 65.8% of
rounds against `doubleup` instead of 54.2%, in about the same time (600 rounds each, within about
4 points).

### GPUs

Training uses a GPU by itself if PyTorch can reach one. Before relying on it, the trainer
takes a few steps on both the GPU and the CPU and compares them. If the card fails, training
continues on the CPU and says why. Half precision is checked the same way. The first line of
the log names the device in use.

What matters is installing the PyTorch build for your card. On Linux and Windows,
[uv](https://docs.astral.sh/uv/guides/integration/pytorch/) can pick it for you:

```bash
uv pip install -e ".[dev]" --torch-backend=auto
```

| Card | Linux | Windows | macOS |
|---|---|---|---|
| NVIDIA | automatic, also with plain `pip` | automatic with `uv` | - |
| AMD Radeon | automatic with `uv` | install [AMD's own build](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) first | - |
| Intel Arc | automatic with `uv` | automatic with `uv` | - |
| Apple M series | - | - | automatic, also with plain `pip` |

So far this has been run on an Apple M5 and on an NVIDIA card in Windows; the others follow
PyTorch's documentation.

The GPU only does the learning. Self-play runs on the CPU at the same time, so both matter.
For one step of level 6 on an Apple M5, self-play took 1.2 s, and learning took 1.3 s on the
GPU or 6.2 s on the CPU. A faster GPU soon waits for self-play: with a Ryzen 7 9800X3D and an
RTX 5070 Ti, that is about 70% of level 6's training time, so more CPU cores would help most.
Small networks gain less from a GPU.

Updating the weights used to take a third to a half of each step on the GPU. PyTorch's fused Adam
does it in one pass over memory, which made whole steps 17-38% shorter on the M5. The trainer
checks it against the plain version first and falls back to that if they differ. If the first
line of a run ends in "fast optimizer", it is in use. Level 5 then trained in 26% less time and came
out as strong; level 6 took as long as before, because there self-play is what takes the time.

### Weight files

A model is one `.npz` file (NumPy arrays plus JSON metadata). The metadata has the display name
and the number of parameters, and both are printed when a model is saved. To rename one:

```bash
shengji export mybot renamed.npz --title "Dragon"
```

`format` in the metadata is 5 for bots that have practised the rarer options, such as the
bundled ones, as those options need more inputs. Bots that never saw them are saved as format
4, so programs that read only that still work. `dims` has the number of inputs.

Export for other tools as safetensors or a PyTorch file:

```bash
shengji export level4 level4.safetensors
shengji export level4 level4.pt
```

It holds two plain networks, `play` for cards and `setup` for bidding, burying and naming
friends, plus `belief` for guessing hidden cards if the bot has one. Each is a stack of
linear layers with ReLU between them, and the keys load straight into `torch.nn.Sequential`.
The input is the byte features from [features.pyx](shengji_bot/engine/features.pyx) divided
by 100. The first two return the expected (win, levels, points) after one action, which the
bot weighs by the `goal` in the metadata. Search is code, not weights, so level 5 and 6
files play at full strength only with this engine.

### How it works

One generation:

1. **Self-play.** Six networks play rounds against themselves, each other and a league: past
   champions, [bots that never learned from self-play](#opponents-from-outside), and any you
   add. Levels also face the two below them.
2. **Learning.** Each network predicts how a round will end, given what the player knows and
   the play it is considering. It is trained on the real outcomes of its own decisions, and
   plays whatever it rates highest, plus a little random exploration. This is deep Monte
   Carlo control, the method behind [DouZero](https://arxiv.org/abs/2106.06135).
3. **Tournament.** Networks are ranked in levels won per round. Every deal is played twice
   with the sides swapped, which removes most of the luck.
4. **Evolution.** Up to a third of the networks, the weakest, are replaced by copies of the
   strongest with slightly mutated weights and settings: learning rate, exploration, and how
   much to value winning, levels and points. A network is spared if its gap to the copy's
   parent could be luck.

Bidding, burying the kitty and naming friends are learned the same way by a second, smaller
network.

### Playing as a team

Copies of one network win just as often with habits that no human partner would follow, so
self-play never corrects them. Training therefore charges a little for straying from seven rules
that people expect of each other ([basics.pyx](shengji_bot/engine/basics.pyx)):

| When | Rule |
|---|---|
| leading, first half of the round | no single trump that others can beat |
| | with a sure winner in a fresh plain suit, lead it, or a pair, tractor or throw |
| | no single five, ten or king that others can beat |
| the trick is decided, opponents win | take it if there are ten points or more in it |
| | otherwise give as few points as possible |
| the trick is decided, partner wins | give as many points as possible |
| | do not beat the partner without adding points |

"Decided" means that you play last, or that nobody after you can beat your partner. The bot knows
that only from its own hand and the cards it has seen played.

They are not hard rules: a bot still breaks one when that wins clearly more. The charge is taken
off the outcomes that the network learns to predict, so the habits are in the weights, and stay
there on a website or in an export. `shengji habits` shows how often a bot keeps to each rule.

Levels 1-3 were trained with this charge from the start. Levels 4-6 were first trained without it
and then further with it, which changed their habits but hardly their strength. Shares of the
times that each rule came up, without search:

| Rule | level 5 before | after | level 6 before | after |
|---|---|---|---|---|
| no beatable single trump early | 89% | 99% | 80% | 99% |
| lead a sure winner or a combination early | 85% | 97% | 72% | 97% |
| no beatable single 5, 10 or K early | 94% | 95% | 95% | 99% |
| take tricks of ten points or more | 95% | 96% | 93% | 97% |
| give the partner the most points | 76% | 89% | 78% | 93% |
| do not beat the partner for nothing | 83% | 94% | 88% | 97% |
| give opponents the fewest points | 93% | 97% | 92% | 98% |
| **rounds won against `doubleup`** | 51.9% | 52.8% | 62.0% | 62.3% |
| **whole matches won against `doubleup`** | 57.9% | 63.5% | 94.1% | 95.3% |

Rounds are within about 0.3 points and matches within about 1.3. `doubleup` was also a training
opponent, so this says less about strangers. Against its older self, the new level 6 wins 49.6% of
rounds in the usual game and only 45-46% at one-deck tables with fixed teams.

#### Beyond the seven rules

Good players have more habits than these, and a bot that leaves one may be wrong or may have seen
something. In 5,300 such decisions by levels 5 and 6 (usual game, without search), both its play
and the usual one were played to the end on 60 sampled deals. For no habit did leaving it lose
measurably, though the rarer ones came up only 13-50 times. Level 6 gained a little from leading
suits that an opponent can trump:

| Habit | level 5 keeps to it | level 6 |
|---|---|---|
| playing last, win with the cheapest card that does | 88% | 92% |
| playing last, spend no joker on a trick without points | 94% | 96% |
| unable to win or follow, keep the trumps | 97% | 97% |
| losing a single, do not split a pair | 99.8% | 99.6% |
| losing a single, play one of the two lowest cards | 80% | 80% |
| do not trump the partner's ace | 85% | 72% |
| lead no suit that an opponent can trump | 74% | 74% |
| attacking, lead the suit that the partner can trump | 45% | 36% |

The bot itself plays the sampled deals on, so this cannot show a mistake that it also makes later
in the round.

### Opponents from outside

Bots that only meet their own kind can settle on habits that work with nobody else. So 30% of
the rounds are against a league, and in another 15% league players are partners as well. The
league has:

- `rules`, this project's rule-based bot;
- `doubleup`, the trained bot of [maohuajie1114/shengji](https://github.com/maohuajie1114/shengji)
  without its endgame search, ported to run inside the engine
  ([doubleup.pyx](shengji_bot/engine/doubleup.pyx)). It rates plays by 64 weighted rules of
  thumb, such as cashing sure winners and keeping pairs whole;
- four players with random weights for the same rules, new in every generation, so that no
  single style can be learnt by heart;
- past champions, and bots added with `--against`;
- when training goes on from a finished bot, that bot.

The better one of them does against the bots in training, the more often it comes up: twice the
share of rounds won means four times as often. In runs of 1.2 million rounds, too short to say much,
this made levels 5 and 6 neither stronger nor weaker than picking everyone equally often.

`doubleup` wins 69.7% of rounds against `rules`. Without search it also beats levels 1-3, and is
a little behind levels 4 and 5 (40,000 rounds each, within about half a point):

| `doubleup` against | level 1 | level 2 | level 3 | level 4 | level 5 | level 6 |
|---|---|---|---|---|---|---|
| rounds won | 69.4% | 61.4% | 54.8% | 47.4% | 47.5% | 37.9% |

Before these players joined, levels 4 and 6 often led a lone trump that could still be beaten in
the first six tricks of a round (11% and 16% of their leads; `doubleup` 5%). Replaying such deals
with `doubleup`'s choice instead showed that the habit cost about 0.7% of those rounds when the
others were `doubleup` (both levels together, within about 0.4%). Among copies of level 6 it cost
nothing measurable, which is why there is a [charge](#playing-as-a-team) for it.

In a small test (level 4's networks, 1.8 million rounds of the usual game, two seeds each), the
new league made bots about 1% better at winning rounds against the same bots trained with the old
one. It did not reliably change how often they lead lone trumps in so short a run.

## Measuring strength

To find out which of two models is better, give two files or names:

```bash
shengji compare old.npz new.npz
```

It deals up to 20,000 rounds and plays each deal twice with the sides swapped, so neither
model gains from better cards. It stops early once the gap is too large to be luck (3.5
standard errors), and otherwise says that the two are too close to call.

| Option | Meaning |
|---|---|
| `--rounds N`, `--time 10m` | give up after this much |
| `--full` | play all rounds even when the answer is clear, for a more exact gap |
| `--every-format` | all 32 tables: 4-8 players, 1-4 decks, fixed teams and finding friends |
| `--format 4p2d 5p3d-ff` | only these tables |
| `--house site` | play by other [house rules](#house-rules), or `mixed` |
| `--no-search` | compare the networks alone, which is far faster |

`shengji tournament` plays every pair of bots and works out ratings. It takes `--rounds`,
`--format` and `--house` as well.

## Using a bot in your own code

```python
from shengji_bot.cards import names
from shengji_bot.engine.agent import Player
from shengji_bot.engine.game import Table
from shengji_bot.model import load_model

bot = Player(load_model("level5").agent())
table = Table(players=4, decks=2, rank=0, landlord=None, seed=1)
while table.phase != "done":
    if table.phase == "play" and not table.trick:
        cards, value = bot.rank_plays(table)[0]
        print(f"seat {table.turn} likes to lead {names(cards)} ({value:+.2f})")
    bot.act(table)  # one bid, buried card, friend or play for the seat to act
print(table.result)
```

`Table` validates everything, so people and other programs can use it as a referee:
`table.is_legal(cards)`, `table.play(cards)`, `table.bids()`, and so on.

If the game runs somewhere else, such as on a website, describe what one player sees. Then
report every play, including the bot's own:

```python
from shengji_bot.house import SITE

view = Table.from_view(2, hand, landlord=0, suit=1, bids=[(0, 13, 1)], house=SITE)
if view.turn == 2:
    phase, cards = bot.choose(view)
view.record([39, 39])  # what the seat to act played
```

`from_view` also covers the earlier phases: `phase="draw"`, `"bury"`, `"steal"` or `"call"`.

Bots only bid if they are asked. While the cards are dealt, ask each bot whenever it draws a
joker or a card of the trump rank, after somebody else bids, and once more after the last card:

```python
table = dict(landlord=0, rank=0, drawn=48, starter=0, bids=[(1, 13, 1)], house=SITE)
view = Table.from_view(seat, hand, phase="draw", **table)
_, bid = bot.choose(view)  # (card, count), or None to pass
```

`drawn` counts the cards everyone has drawn, `starter` drew first, and `bids` lists earlier bids as
(seat, card, count). In the opening round leave out `landlord`.

## Rules

The game follows [Robert Ying's rules](https://robertying.com/shengji/rules.html), with fixed
teams (升级) or finding friends (找朋友), for 4-16 players and any number of decks from one up to
one per player. The online game sets no limit on players; 16 is this project's.

If nobody bids, the first kitty card sets the trump; in the opening round the cards are dealt
again.

Bots mostly practise tables of 4-8 players with 1-4 decks, and now and then larger ones. The
usual game, four players with two decks, gets 23% of the rounds. Half of all rounds follow the
rules page, a quarter the defaults of the
[online game](https://github.com/rbtying/shengji), and a quarter random house rules. The
networks are told which rules apply.

### House rules

`--house` works with `play`, `train`, `tournament` and `compare`. It takes `page` (the rules
page), `site` (the online game's defaults) or changes to either:

```bash
shengji play level4 --format 6p3d-ff --house site,friends=1,throw_penalty
```

| Option | Default | Others |
|---|---|---|
| `friends` | half the players, less one | how many friends to name, up to all players but two |
| `kitty` | the usual size | any size, also 0; cards are taken out if it does not deal evenly |
| `power` | off | the kitty counts 2^n times instead of 2n, for a last trick won with n cards |
| `throw_penalty` | off | ten points for a failed throw |
| `bonus` | off (`site`: on) | an extra level for defending with fewer friends than named |
| `uncapped` | off (`site`: on) | sides can gain more than three levels |
| `single_join` | off | a friend card does not count when a known defender plays it |
| `first_bidder` | off | the first bidder leads the opening round, not the highest |
| `bidding` | `joker` | among equal bids, `suit`: higher suits win too; `longer`: none wins |
| `joker_bids` | `two` | jokers for a no-trump bid: `all`, `all-but-one` (for big jokers), `never` |
| `reinforce` | `same` | `overturn`: the top bidder may change suit; `match`: others may draw level |
| `kitty_bid` | `first` | `rank`: the first kitty card of the trump rank, or joker, sets the trump |
| `friend_cards` | `plain` | `any`, also trumps; `not-highest`; `no-points` |

Off the rules page, ranks go on to a no-trump rank after ace, where only jokers are trump. A
`mixed` value trains or compares under the mix described above.

#### Rarer options

| Option | Default | Others |
|---|---|---|
| `protect` | `none` | what following suit does not ask for: `longer` tuples than led, `tractors`, `both`, `all` |
| `throw_win` | `all` | to beat a throw with trumps, win its `highest` card or `longest` part only |
| `tractor_width`, `tractor_length` | 2, 2 | copies of each card, and cards in a row, that make a tractor |
| `bombs` | `never` | four or more of a kind beat other plays: `any` time, or if you `follow` suit |
| `rainbow` | 0 | lead cards of one rank in all four suits, at least this many |
| `steal` | off | after the kitty is buried, a higher bid takes it and changes the trump |
| `jacks` | off | at rank jack, defenders who lose the last trick to a single jack go back to two |
| `step`, `step_extra` | 20, 0 | points per level: this much per deck, plus this much |
| `turnover`, `deadzone` | 2, 1 | levels' worth of points to win the deal, and more before gaining a level |
| `even_steps` | off | no extra level for keeping the attackers to nothing |
| `lowest` | all from two | lowest rank per deck, such as `lowest=5/5` for two decks without 2-4 |
| `no_small`, `no_big` | 0 | decks without the small or the big joker |
| `advance` | `last` | ranks that must be defended: also `points` (5, 10, K), or none (`free`) |
| `last_rank` | `ace` (`site`: `no-trump`) | the rank that wins the match |

Players may also bid with different ranks in an opening round, take back bids and plays, and
end a round early once the points left cannot matter (type `end`). The online game's other
settings only change what the screen shows.

## Project layout

```
shengji_bot/
  engine/rules.pyx      card order, trick formats, legality (port of rbtying/shengji)
  engine/game.pyx       a round from the first draw to the score
  house.py              house rules
  engine/moves.pyx      candidate plays
  engine/features.pyx   what each level may see, as network inputs
  engine/basics.pyx     the basics of team play, and how far a play strays from them
  engine/net.pyx        network inference (weights in half precision)
  engine/agent.pyx      decisions, look-ahead search, threaded self-play
  train/                learner, evolution, training loop (PyTorch) and its dashboard
  model.py, export.py   trained models and other weight formats
  evaluate.py           duplicate-deal matches and Elo
  match.py, play.py     whole matches and the terminal game
  cli.py, ui.py         the commands, and colours for the terminal
train_levels.py         recipes for the levels; edit this to change them
tools/oracle/           runs the original Rust rules and whole games for comparison
```

## Tests

Run `pytest`. The comparison with the original engine needs [Rust](https://rustup.rs) and is
skipped otherwise. To include it, build it first:

```bash
cargo build --release --manifest-path tools/oracle/Cargo.toml
```

It replays 60 random rounds. For more, set the environment variable `SITE_ROUNDS`, say to 2000.

After editing a `.pyx` file, rebuild with `python setup.py build_ext --inplace`.

## Credits

- Move validation is ported from [rbtying/shengji](https://github.com/rbtying/shengji) by
  Robert Ying (MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Rules: <https://robertying.com/shengji/rules.html>.
- Learning method: Zha et al., [DouZero](https://arxiv.org/abs/2106.06135), 2021; Jaderberg
  et al., [Population Based Training](https://arxiv.org/abs/1711.09846), 2017.

Licensed under the [MIT License](LICENSE).
