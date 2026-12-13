// streaming Mimi reference for the WebGPU port:  cargo run --release --example mimi_ref -- mimi.safetensors in.f32 out_prefix
// in.f32 = raw f32 pcm @ 24 kHz; writes out_prefix.codes.json (per-frame codes) and out_prefix.pcm.f32 (decode of those codes)
use candle_core::{DType, Device, IndexOp, StreamTensor, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::mimi;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let vb = VarBuilder::from_buffered_safetensors(std::fs::read(&a[1])?, DType::F32, &Device::Cpu)?;
    let mut enc = mimi::Model::new(mimi::Config::v0_1(Some(12)), vb.clone())?;
    let mut dec = mimi::Model::new(mimi::Config::v0_1(Some(12)), vb)?;
    let raw = std::fs::read(&a[2])?;
    let pcm: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (mut codes, mut out) = (vec![], vec![]);
    for ch in pcm.chunks_exact(1920) {
        let x = Tensor::from_slice(ch, (1, 1, 1920), &Device::Cpu)?;
        let c = enc.encode_step(&StreamTensor::from_tensor(x))?;
        let Some(c) = c.as_option() else { anyhow::bail!("encoder buffered") };
        let c: Vec<u32> = c.i((0, .., 0))?.to_vec1()?;
        let t = Tensor::from_slice(&c, (1, 12, 1), &Device::Cpu)?;
        let y = dec.decode_step(&StreamTensor::from_tensor(t))?;
        let y: Vec<f32> = y.as_option().map(|y| y.flatten_all().unwrap().to_vec1().unwrap()).unwrap_or_default();
        assert_eq!(y.len(), 1920, "decoder output len");
        out.extend(y);
        codes.push(c);
    }
    std::fs::write(format!("{}.codes.json", a[3]), serde_json::to_string(&codes)?)?;
    std::fs::write(format!("{}.pcm.f32", a[3]), out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    println!("{} frames", codes.len());
    Ok(())
}
