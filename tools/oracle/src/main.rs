//! Answers rules questions using the original rbtying/shengji mechanics crate.
//!
//! Reads one JSON object per line and writes one JSON answer per line:
//!   {"op":"legal","rank":r,"suit":s|null,"hand":[..],"lead":[..],"play":[..]}  -> true/false
//!   {"op":"units","rank":r,"suit":s|null,"lead":[..]}                          -> [[copies,[cards]]]
//!   {"op":"trick","rank":r,"suit":s|null,"hands":[[..]],"plays":[[..]]}
//!        -> {"led":[..],"ok":[bool],"winner":i}
//!   {"op":"bids","rank":r,"seat":i,"landlord":i|null,"decks":d,"hand":[..],
//!    "bids":[[seat,card,count]],"policy":[bidding,joker_bids,reinforce]}        -> [[card,count]]
//!   {"op":"score","points":p,"decks":d,"small":bool}  -> levels won by the defenders (or < 0)
//! Rank 13 is the no-trump rank. Policies are numbered as in shengji_bot/house.py. Cards use
//! the numbering documented in shengji_bot/engine/rules.pyx. The first three ops also take
//! "rules", which is HouseRules.trick_rules(), and "score" takes
//! "scoring":[step,extra,turnover,deadzone,even]. Whole rounds are in bin/site.rs.

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};
use shengji_mechanics::bidding::{Bid, BidPolicy, BidReinforcementPolicy, JokerBidPolicy};
use shengji_mechanics::deck::Deck;
use shengji_mechanics::hands::Hands;
use shengji_mechanics::player::Player;
use shengji_mechanics::scoring::{compute_level_deltas, GameScoringParameters};
use shengji_mechanics::trick::{
    BombPolicy, CompoundFormats, PlayCards, ThrowEvaluationPolicy, TractorRequirements, Trick,
    TrickDrawPolicy, TrickFormat, TrickUnit,
};
use shengji_mechanics::types::{Card, Number, PlayerID, Rank, Suit, Trump, FULL_DECK};

const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
const NUMBERS: [Number; 13] = [
    Number::Two,
    Number::Three,
    Number::Four,
    Number::Five,
    Number::Six,
    Number::Seven,
    Number::Eight,
    Number::Nine,
    Number::Ten,
    Number::Jack,
    Number::Queen,
    Number::King,
    Number::Ace,
];

fn card(id: usize) -> Card {
    match id {
        52 => Card::SmallJoker,
        53 => Card::BigJoker,
        _ => Card::Suited {
            suit: SUITS[id / 13],
            number: NUMBERS[id % 13],
        },
    }
}

fn id(c: Card) -> usize {
    (0..FULL_DECK.len()).find(|i| card(*i) == c).unwrap()
}

fn cards(v: &Value) -> Vec<Card> {
    let list = v.as_array().expect("card list");
    list.iter()
        .map(|c| card(c.as_u64().unwrap() as usize))
        .collect()
}

struct Rules {
    draw: TrickDrawPolicy,
    throws: ThrowEvaluationPolicy,
    tractors: TractorRequirements,
    bombs: BombPolicy,
    compound: CompoundFormats,
}

fn rules(q: &Value) -> Rules {
    let n = |i: usize| q["rules"][i].as_i64().unwrap_or(0);
    Rules {
        draw: match n(0) {
            0 => TrickDrawPolicy::NoProtections,
            1 => TrickDrawPolicy::LongerTuplesProtected,
            2 => TrickDrawPolicy::OnlyDrawTractorOnTractor,
            3 => TrickDrawPolicy::LongerTuplesProtectedAndOnlyDrawTractorOnTractor,
            _ => TrickDrawPolicy::NoFormatBasedDraw,
        },
        throws: match n(1) {
            0 => ThrowEvaluationPolicy::All,
            1 => ThrowEvaluationPolicy::Highest,
            _ => ThrowEvaluationPolicy::TrickUnitLength,
        },
        tractors: TractorRequirements {
            min_count: (2 + n(2)) as usize,
            min_length: (2 + n(3)) as usize,
        },
        bombs: match n(4) {
            0 => BombPolicy::NoBombs,
            1 => BombPolicy::AllowBombs,
            _ => BombPolicy::AllowBombsSuitFollowing,
        },
        compound: CompoundFormats {
            rainbows: Some(n(5) as usize).filter(|n| *n > 0),
        },
    }
}

fn format(trump: Trump, q: &Value) -> TrickFormat {
    let r = rules(q);
    TrickFormat::from_cards(trump, r.tractors, &cards(&q["lead"]), None, r.compound).unwrap()
}

fn units(trump: Trump, q: &Value) -> Value {
    // TrickFormat keeps its units private, but serialises them.
    let v = serde_json::to_value(format(trump, q)).unwrap();
    let parsed: Vec<TrickUnit> = serde_json::from_value(v["units"].clone()).unwrap();
    parsed
        .iter()
        .map(|u| match u {
            TrickUnit::Tractor { count, members } => {
                json!([count, members.iter().map(|c| id(c.card)).collect::<Vec<_>>()])
            }
            TrickUnit::Repeated { count, card } => json!([count, [id(card.card)]]),
        })
        .collect()
}

fn trick(trump: Trump, q: &Value) -> Value {
    let players: Vec<PlayerID> = (0..q["hands"].as_array().unwrap().len())
        .map(PlayerID)
        .collect();
    let mut hands = Hands::new(players.iter().copied());
    hands.set_trump(trump);
    for (p, h) in players.iter().zip(q["hands"].as_array().unwrap()) {
        hands.add(*p, cards(h)).unwrap();
    }
    let r = rules(q);
    let mut trick = Trick::new(trump, players.iter().copied(), r.bombs);
    let mut ok = vec![];
    for (p, play) in players.iter().zip(q["plays"].as_array().unwrap()) {
        let result = trick.play_cards(PlayCards {
            id: *p,
            hands: &mut hands,
            cards: &cards(play),
            trick_draw_policy: r.draw,
            throw_eval_policy: r.throws,
            format_hint: None,
            hide_throw_halting_player: false,
            tractor_requirements: r.tractors,
            bomb_policy: r.bombs,
            compound_formats: r.compound.clone(),
        });
        ok.push(result.is_ok());
        if result.is_err() {
            break;
        }
    }
    let led = trick.played_cards().first().map(|pc| {
        let mut v: Vec<usize> = pc.cards.iter().map(|c| id(*c)).collect();
        v.sort();
        v
    });
    json!({"led": led, "ok": ok, "winner": trick.complete().ok().map(|e| e.winner.0)})
}

fn bids(q: &Value) -> Value {
    let int = |v: &Value| v.as_u64().unwrap() as usize;
    let me = PlayerID(int(&q["seat"]));
    let mut hands = Hands::new([me]);
    hands.add(me, cards(&q["hand"])).unwrap();
    let rank = NUMBERS
        .get(int(&q["rank"]))
        .map_or(Rank::NoTrump, |n| Rank::Number(*n));
    let players: Vec<Player> = (0..8)
        .map(|i| {
            let mut p = Player::new(PlayerID(i), i.to_string());
            p.set_rank(rank);
            p
        })
        .collect();
    let earlier: Vec<Bid> = q["bids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| Bid {
            id: PlayerID(int(&b[0])),
            card: card(int(&b[1])),
            count: int(&b[2]),
            epoch: 0,
        })
        .collect();
    let mut answer: Vec<(usize, usize)> = Bid::valid_bids(
        me,
        &earlier,
        &hands,
        &players,
        q["landlord"].as_u64().map(|i| PlayerID(i as usize)),
        0,
        match int(&q["policy"][0]) {
            0 => BidPolicy::JokerOrGreaterLength,
            1 => BidPolicy::JokerOrHigherSuit,
            _ => BidPolicy::GreaterLength,
        },
        match int(&q["policy"][2]) {
            0 => BidReinforcementPolicy::ReinforceWhileWinning,
            1 => BidReinforcementPolicy::OverturnOrReinforceWhileWinning,
            _ => BidReinforcementPolicy::ReinforceWhileEquivalent,
        },
        match int(&q["policy"][1]) {
            0 => JokerBidPolicy::BothTwoOrMore,
            1 => JokerBidPolicy::BothNumDecks,
            2 => JokerBidPolicy::LJNumDecksHJNumDecksLessOne,
            _ => JokerBidPolicy::Disabled,
        },
        int(&q["decks"]),
    )
    .unwrap()
    .iter()
    .map(|b| (id(b.card), b.count))
    .collect();
    answer.sort();
    answer.dedup();
    json!(answer)
}

fn score(q: &Value) -> Value {
    let decks = vec![Deck::default(); q["decks"].as_u64().unwrap() as usize];
    let points = q["points"].as_i64().unwrap() as isize;
    let small = q["small"].as_bool().unwrap();
    let mut scoring = serde_json::to_value(GameScoringParameters::default()).unwrap();
    if let Some(v) = q["scoring"].as_array() {
        scoring["step_size_per_deck"] = v[0].clone();
        scoring["step_adjustments"] = json!({ decks.len().to_string(): v[1] });
        scoring["num_steps_to_non_landlord_turnover"] = v[2].clone();
        scoring["deadzone_size"] = v[3].clone();
        scoring["truncate_zero_crossing_window"] = json!(v[4] == 0);
    }
    let scoring: GameScoringParameters = serde_json::from_value(scoring).unwrap();
    match compute_level_deltas(&scoring, &decks, points, small) {
        Ok(r) => json!(r.landlord_delta as i64 - r.non_landlord_delta as i64),
        Err(_) => Value::Null,
    }
}

fn main() {
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in io::stdin().lock().lines() {
        let q: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let number = NUMBERS
            .get(q["rank"].as_u64().unwrap_or(0) as usize)
            .copied();
        let trump = match q["suit"].as_u64() {
            Some(s) => Trump::Standard {
                number: number.unwrap(),
                suit: SUITS[s as usize],
            },
            None => Trump::NoTrump { number },
        };
        let answer = match q["op"].as_str().unwrap() {
            "legal" => json!(format(trump, &q).is_legal_play(
                &Card::count(cards(&q["hand"])),
                &cards(&q["play"]),
                rules(&q).draw,
                rules(&q).bombs,
            )),
            "units" => units(trump, &q),
            "bids" => bids(&q),
            "score" => score(&q),
            "trick" => trick(trump, &q),
            op => panic!("unknown op {op}"),
        };
        writeln!(out, "{answer}").unwrap();
    }
}
