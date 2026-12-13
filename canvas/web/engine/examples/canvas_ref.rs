// reference dump for the WebGPU port: cargo run --release --example canvas_ref -- assets_dir users.json out.json
// greedy, noise 0, gate forced open -> deterministic frames/gates/surprises
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use kairos_wasm::canvas::{CanvasCfg, CanvasModel};
use kairos_wasm::Sampling;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let cfg: CanvasCfg = serde_json::from_str(&std::fs::read_to_string(dir.join("model.json"))?)?;
    let vb = VarBuilder::from_buffered_safetensors(std::fs::read(dir.join("model.safetensors"))?, DType::F32, &Device::Cpu)?;
    let mut m = CanvasModel::new(cfg, vb, 1)?;
    let users: Vec<Vec<u32>> = serde_json::from_str(&std::fs::read_to_string(&a[2])?)?;
    m.noise_scale = 0.0;
    m.gate_threshold = -1.0;
    m.sampling = Sampling { temp: 0.0, top_k: 0, temp_ac: 0.0, top_k_ac: 0 };
    let (mut frames, mut gates, mut surp, mut slots) = (vec![], vec![], vec![], vec![]);
    for i in 0..users.len() {
        let f = m.step(if i == 0 { None } else { Some(&users[i - 1]) })?;
        frames.push(f); gates.push(m.last_gate); surp.push(m.last_surprise); slots.push(m.n_slots());
    }
    std::fs::write(&a[3], serde_json::to_string(&serde_json::json!({"users": users, "frames": frames, "gates": gates, "surprise": surp, "slots": slots}))?)?;
    println!("{} frames, max slots {}", frames.len(), slots.iter().max().unwrap());
    Ok(())
}
