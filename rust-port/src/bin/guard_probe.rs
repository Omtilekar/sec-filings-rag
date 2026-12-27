//! JSON-lines probe used for Python/Rust differential guard testing.

use sec_filings_rag_rust_port::check_input;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Input {
    question: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let input: Input = serde_json::from_str(&line?)?;
        let decision = check_input(&input.question, 2_000);
        let output = json!({"allowed": decision.allowed, "reason_code": decision.reason_code});
        println!("{}", serde_json::to_string(&output)?);
        io::stdout().flush()?;
    }
    Ok(())
}
