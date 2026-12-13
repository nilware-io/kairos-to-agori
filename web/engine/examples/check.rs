//! Native parity/speed check:  cargo run --release --example check -- ../www/assets check.json
//! check.json = {"user": [[12 ids], ...]} (from web/check_parity.py). Prints greedy model frames
//! as JSON on stdout and Mimi/model timings on stderr.
use kairos_wasm::{EngineCore, Sampling, FRAME};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&args[1]);
    let check: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
    let user: Vec<Vec<u32>> = serde_json::from_value(check["user"].clone())?;

    let mut core = EngineCore::new(
        std::fs::read(dir.join("model.safetensors"))?,
        &std::fs::read_to_string(dir.join("model.json"))?,
        std::fs::read(dir.join("mimi.safetensors"))?,
        1,
    )?;
    core.model.sampling = Sampling { temp: 0.0, top_k: 0, temp_ac: 0.0, top_k_ac: 0 };
    core.reset()?;
    let t = Instant::now();
    let mut frames = vec![];
    for u in &user {
        frames.push(core.model.step(Some(u))?.unwrap());
    }
    let tm = t.elapsed().as_secs_f64() * 1e3 / user.len() as f64;

    let pcm = vec![0.01f32; FRAME];
    let (mut te, mut td) = (0.0, 0.0);
    let n = 50;
    for i in 0..n {
        let t = Instant::now();
        let c = core.encode(&pcm)?;
        let e = t.elapsed().as_secs_f64();
        let t = Instant::now();
        if let Some(c) = c {
            core.decode(&c)?;
        }
        if i >= 5 {
            te += e;
            td += t.elapsed().as_secs_f64();
        }
    }
    eprintln!(
        "native single-thread-ish: model step {:.1} ms | mimi encode {:.1} ms | decode {:.1} ms",
        tm,
        te * 1e3 / (n - 5) as f64,
        td * 1e3 / (n - 5) as f64
    );
    println!("{}", serde_json::to_string(&serde_json::json!({ "frames": frames }))?);
    Ok(())
}
