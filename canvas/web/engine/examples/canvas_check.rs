// native parity/timing:  cargo run --release --example canvas_check -- assets_dir check.json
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
    let chk: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[2])?)?;
    let users: Vec<Vec<u32>> = serde_json::from_value(chk["users"].clone())?;
    let frames: Vec<Vec<u32>> = serde_json::from_value(chk["frames"].clone())?;
    let gates: Vec<f32> = serde_json::from_value(chk["gates"].clone())?;
    m.noise_scale = 0.0;
    m.gate_threshold = -1.0;
    m.sampling = Sampling { temp: 0.0, top_k: 0, temp_ac: 0.0, top_k_ac: 0 };
    let (mut same, mut gerr) = (0, 0f32);
    let t0 = std::time::Instant::now();
    for i in 0..users.len() {
        let f = m.step(if i == 0 { None } else { Some(&users[i]) })?;
        if f == frames[i] { same += 1 }
        gerr = gerr.max((m.last_gate - gates[i]).abs());
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / users.len() as f64;
    println!("frames identical {same}/{} | max |gate diff| {gerr:.4} | {ms:.1} ms/frame (gate forced open), slots {}", users.len(), m.n_slots());
    m.gate_threshold = 2.0; // closed: no depth
    let t0 = std::time::Instant::now();
    for i in 0..users.len() { m.step(Some(&users[i]))?; }
    println!("{:.1} ms/frame with gate closed", t0.elapsed().as_secs_f64() * 1e3 / users.len() as f64);
    Ok(())
}
