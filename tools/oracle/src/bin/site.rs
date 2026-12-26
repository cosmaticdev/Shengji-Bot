//! Plays whole games with the original rbtying/shengji game code.
//!
//! Reads one JSON object per line and writes one JSON answer per line:
//!   {"op":"new","players":n}
//!   {"op":"act","id":i,"action":..}   -> {"ok":[messages]} or {"err":".."}
//!   {"op":"try","id":i,"action":..}   the same, but nothing changes
//!   {"op":"deck","deck":[..],"kitty":[..],"position":i}   stacks the deck before drawing
//!   {"op":"dump"}   -> the whole state
//!   {"op":"next"}   -> whose turn it is
//! Actions are written as in the original. Cards are {"$":id} in questions and plain numbers in
//! answers, as in main.rs.

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};
use shengji_core::game_state::GameState;
use shengji_core::interactive::{Action, InteractiveGame};
use shengji_mechanics::types::{Card, Number, PlayerID, Suit};

fn deck() -> Vec<Value> {
    use Number::*;
    let numbers = [
        Two, Three, Four, Five, Six, Seven, Eight, Nine, Ten, Jack, Queen, King, Ace,
    ];
    let mut out = vec![];
    for suit in [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs] {
        out.extend(numbers.map(|number| Card::Suited { suit, number }));
    }
    out.extend([Card::SmallJoker, Card::BigJoker]);
    out.iter()
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
}

/// Replace {"$":5} by the original's name for the card.
fn encode(v: &Value, deck: &[Value]) -> Value {
    match v {
        Value::Object(o) => match o.get("$") {
            Some(i) => deck[i.as_u64().unwrap() as usize].clone(),
            None => o.iter().map(|(k, x)| (k.clone(), encode(x, deck))).collect(),
        },
        Value::Array(a) => a.iter().map(|x| encode(x, deck)).collect(),
        x => x.clone(),
    }
}

fn decode(v: &Value, deck: &[Value]) -> Value {
    let id = |v: &Value| deck.iter().position(|c| c == v);
    match v {
        Value::String(_) => id(v).map_or(v.clone(), |i| json!(i)),
        Value::Object(o) => o
            .iter()
            .map(|(k, x)| {
                let key = id(&json!(k)).map_or(k.clone(), |i| i.to_string());
                (key, decode(x, deck))
            })
            .collect(),
        Value::Array(a) => a.iter().map(|x| decode(x, deck)).collect(),
        x => x.clone(),
    }
}

fn main() {
    let log = slog::Logger::root(slog::Discard, slog::o!());
    let cards = deck();
    let mut game = InteractiveGame::new();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let q = encode(&serde_json::from_str(&line.unwrap()).unwrap(), &cards);
        let answer = match q["op"].as_str().unwrap() {
            "new" => {
                game = InteractiveGame::new();
                for i in 0..q["players"].as_u64().unwrap() {
                    game.register(format!("p{i}")).unwrap();
                }
                json!(true)
            }
            op @ ("act" | "try") => {
                let action: Action = serde_json::from_value(q["action"].clone()).unwrap();
                let id = PlayerID(q["id"].as_u64().unwrap() as usize);
                let result = if op == "act" {
                    game.interact(action, id, &log)
                } else {
                    InteractiveGame::new_from_state(game.dump_state().unwrap())
                        .interact(action, id, &log)
                };
                match result {
                    Ok(messages) => json!({"ok": messages
                        .iter()
                        .map(|(m, _)| serde_json::to_value(m).unwrap()["variant"].clone())
                        .collect::<Vec<_>>()}),
                    Err(e) => json!({"err": e.to_string()}),
                }
            }
            "deck" => {
                let mut state = serde_json::to_value(game.dump_state().unwrap()).unwrap();
                for key in ["deck", "kitty", "position"] {
                    state["Draw"][key] = q[key].clone();
                }
                let state: GameState = serde_json::from_value(state).unwrap();
                game = InteractiveGame::new_from_state(state);
                json!(true)
            }
            "dump" => decode(
                &serde_json::to_value(game.dump_state().unwrap()).unwrap(),
                &cards,
            ),
            "next" => json!(game.next_player().ok().map(|p| p.0)),
            op => panic!("unknown op {op}"),
        };
        writeln!(out, "{answer}").unwrap();
        out.flush().unwrap();
    }
}
