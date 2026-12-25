//! Answers rules questions using the original rbtying/shengji mechanics crate.
//!
//! Reads one JSON object per line and writes one JSON answer per line:
//!   {"op":"legal","rank":r,"suit":s|null,"hand":[..],"lead":[..],"play":[..]}  -> true/false
//!   {"op":"units","rank":r,"suit":s|null,"lead":[..]}                          -> [[copies,[cards]]]
//!   {"op":"trick","rank":r,"suit":s|null,"hands":[[..]],"plays":[[..]]}
//!        -> {"led":[..],"ok":[bool],"winner":i}
//! Cards use the numbering documented in shengji_bot/engine/rules.pyx.

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};
use shengji_mechanics::hands::Hands;
use shengji_mechanics::trick::{
    BombPolicy, CompoundFormats, PlayCards, ThrowEvaluationPolicy, TractorRequirements, Trick,
    TrickDrawPolicy, TrickFormat, TrickUnit,
};
use shengji_mechanics::types::{Card, Number, PlayerID, Suit, Trump, FULL_DECK};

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

fn format(trump: Trump, lead: &[Card]) -> TrickFormat {
    TrickFormat::from_cards(
        trump,
        TractorRequirements::default(),
        lead,
        None,
        CompoundFormats::default(),
    )
    .unwrap()
}

fn units(trump: Trump, lead: &[Card]) -> Value {
    // TrickFormat keeps its units private, but serialises them.
    let v = serde_json::to_value(format(trump, lead)).unwrap();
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
    let mut trick = Trick::new(trump, players.iter().copied(), BombPolicy::NoBombs);
    let mut ok = vec![];
    for (p, play) in players.iter().zip(q["plays"].as_array().unwrap()) {
        let result = trick.play_cards(PlayCards {
            id: *p,
            hands: &mut hands,
            cards: &cards(play),
            trick_draw_policy: TrickDrawPolicy::NoProtections,
            throw_eval_policy: ThrowEvaluationPolicy::All,
            format_hint: None,
            hide_throw_halting_player: false,
            tractor_requirements: TractorRequirements::default(),
            bomb_policy: BombPolicy::NoBombs,
            compound_formats: CompoundFormats::default(),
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

fn main() {
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in io::stdin().lock().lines() {
        let q: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let number = NUMBERS[q["rank"].as_u64().unwrap() as usize];
        let trump = match q["suit"].as_u64() {
            Some(s) => Trump::Standard {
                number,
                suit: SUITS[s as usize],
            },
            None => Trump::NoTrump {
                number: Some(number),
            },
        };
        let answer = match q["op"].as_str().unwrap() {
            "legal" => json!(format(trump, &cards(&q["lead"])).is_legal_play(
                &Card::count(cards(&q["hand"])),
                &cards(&q["play"]),
                TrickDrawPolicy::NoProtections,
                BombPolicy::NoBombs,
            )),
            "units" => units(trump, &cards(&q["lead"])),
            "trick" => trick(trump, &q),
            op => panic!("unknown op {op}"),
        };
        writeln!(out, "{answer}").unwrap();
    }
}
