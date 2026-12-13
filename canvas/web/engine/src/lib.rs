//! kairos-lite in the browser: the dual-stream RQ-Transformer (port of model.py's streaming
//! `step`) + kyutai Mimi streaming codec (candle-transformers), one 80 ms frame per `feed`.

use candle_core::{DType, Device, IndexOp, Module, Result, StreamTensor, Tensor};
use candle_nn::{RmsNorm, VarBuilder};
use candle_transformers::models::mimi;
use wasm_bindgen::prelude::*;

pub mod canvas;

pub const FRAME: usize = 1920; // 80 ms @ 24 kHz

#[derive(serde::Deserialize, Clone, Debug)]
pub struct Cfg {
    pub n_q: usize,
    pub card: usize,
    pub context: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub rope_theta: f64,
    pub depth_d_model: usize,
    pub depth_n_layers: usize,
    pub depth_n_heads: usize,
    pub depth_ffn_dim: usize,
    pub norm_eps: f64,
}

// ------------------------------------------------------------------------- layers

pub(crate) struct Lin {
    wt: Tensor, // (in, out), contiguous
}

impl Lin {
    pub(crate) fn new(vb: VarBuilder, d_in: usize, d_out: usize) -> Result<Self> {
        let w = vb.get((d_out, d_in), "weight")?;
        Ok(Self { wt: w.t()?.contiguous()? })
    }
    pub(crate) fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.wt)
    }
}

/// Single-step attention over a fixed-size ring-buffer KV cache (keys stored after RoPE),
/// unfilled slots masked. Same semantics as model.py's KVCache.
pub(crate) struct Attn {
    qkv: Lin,
    proj: Lin,
    h: usize,
    hd: usize,
    k: Tensor, // (h, size, hd)
    v: Tensor,
    size: usize,
    filled: usize,
    mask: Vec<f32>,
}

impl Attn {
    fn new(vb: VarBuilder, d: usize, h: usize, size: usize) -> Result<Self> {
        let hd = d / h;
        let dev = vb.device().clone();
        Ok(Self {
            qkv: Lin::new(vb.pp("qkv"), d, 3 * d)?,
            proj: Lin::new(vb.pp("proj"), d, d)?,
            h,
            hd,
            k: Tensor::zeros((h, size, hd), DType::F32, &dev)?,
            v: Tensor::zeros((h, size, hd), DType::F32, &dev)?,
            size,
            filled: 0,
            mask: vec![f32::NEG_INFINITY; size],
        })
    }

    pub(crate) fn reset(&mut self) {
        self.filled = 0;
        self.mask.iter_mut().for_each(|m| *m = f32::NEG_INFINITY);
    }

    /// x (1, d) -> (1, d); `pos` = absolute step index (ring slot = pos % size)
    fn step(&mut self, x: &Tensor, rope: Option<&(Tensor, Tensor)>, pos: usize) -> Result<Tensor> {
        let qkv = self.qkv.fwd(x)?.reshape((3, self.h, self.hd))?;
        let (mut q, mut k) = (qkv.i(0)?, qkv.i(1)?);
        let v = qkv.i(2)?;
        if let Some((cos, sin)) = rope {
            q = apply_rope(&q, cos, sin)?;
            k = apply_rope(&k, cos, sin)?;
        }
        let slot = pos % self.size;
        self.k.slice_set(&k.unsqueeze(1)?.contiguous()?, 1, slot)?;
        self.v.slice_set(&v.unsqueeze(1)?.contiguous()?, 1, slot)?;
        if self.filled < self.size {
            self.mask[slot] = 0.0;
            self.filled += 1;
        }
        let dev = x.device();
        let scale = 1.0 / (self.hd as f64).sqrt();
        let att = (q.unsqueeze(1)?.matmul(&self.k.t()?)? * scale)?; // (h, 1, size)
        let att = att.broadcast_add(&Tensor::from_slice(&self.mask, (1, 1, self.size), dev)?)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&self.v)?.reshape((1, self.h * self.hd))?;
        self.proj.fwd(&y)
    }
}

/// half-split rotation, x (h, hd), cos/sin (1, hd/2)
pub(crate) fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = x.dim(1)? / 2;
    let x1 = x.narrow(1, 0, half)?;
    let x2 = x.narrow(1, half, half)?;
    let a = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let b = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
    Tensor::cat(&[a, b], 1)
}

pub(crate) struct Block {
    norm1: RmsNorm,
    pub(crate) attn: Attn,
    norm2: RmsNorm,
    w_in: Lin,
    w_out: Lin,
    hidden: usize,
}

impl Block {
    fn new(vb: VarBuilder, d: usize, h: usize, ffn: usize, eps: f64, size: usize) -> Result<Self> {
        Self::new_named(vb, d, h, ffn, eps, size, "norm1", "norm2")
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_named(vb: VarBuilder, d: usize, h: usize, ffn: usize, eps: f64, size: usize, n1: &str, n2: &str) -> Result<Self> {
        Ok(Self {
            norm1: candle_nn::rms_norm(d, eps, vb.pp(n1))?,
            attn: Attn::new(vb.pp("attn"), d, h, size)?,
            norm2: candle_nn::rms_norm(d, eps, vb.pp(n2))?,
            w_in: Lin::new(vb.pp("mlp").pp("w_in"), d, 2 * ffn)?,
            w_out: Lin::new(vb.pp("mlp").pp("w_out"), ffn, d)?,
            hidden: ffn,
        })
    }
    pub(crate) fn step(&mut self, x: &Tensor, rope: Option<&(Tensor, Tensor)>, pos: usize) -> Result<Tensor> {
        let x = (x + self.attn.step(&self.norm1.forward(x)?, rope, pos)?)?;
        let ab = self.w_in.fwd(&self.norm2.forward(&x)?)?;
        let a = ab.narrow(1, 0, self.hidden)?;
        let b = ab.narrow(1, self.hidden, self.hidden)?;
        let y = self.w_out.fwd(&(candle_nn::ops::silu(&a)? * b)?)?;
        x + y
    }
}

// ------------------------------------------------------------------------- sampling

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    pub(crate) fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        ((r >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
}

pub(crate) fn sample(logits: &Tensor, temp: f32, top_k: usize, rng: &mut Rng) -> Result<u32> {
    let l: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    if temp <= 0.0 {
        let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
        for (i, &x) in l.iter().enumerate() {
            if x > best {
                best = x;
                bi = i;
            }
        }
        return Ok(bi as u32);
    }
    let mut idx: Vec<usize> = (0..l.len()).collect();
    let k = if top_k == 0 || top_k >= l.len() { l.len() } else { top_k };
    if k < l.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| l[b].partial_cmp(&l[a]).unwrap());
        idx.truncate(k);
    }
    let mx = idx.iter().map(|&i| l[i]).fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = idx.iter().map(|&i| ((l[i] - mx) / temp).exp()).collect();
    let mut u = rng.next_f32() * p.iter().sum::<f32>();
    for (j, &pj) in p.iter().enumerate() {
        u -= pj;
        if u <= 0.0 {
            return Ok(idx[j] as u32);
        }
    }
    Ok(idx[k - 1] as u32)
}

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temp: f32,
    pub top_k: usize,
    pub temp_ac: f32,
    pub top_k_ac: usize,
}

// ------------------------------------------------------------------------- RQ-Transformer

pub struct RqModel {
    cfg: Cfg,
    dev: Device,
    emb: Tensor, // (24*V, d)
    layers: Vec<Block>,
    norm: RmsNorm,
    head0: Lin,
    inv_freq: Vec<f32>,
    // depth
    d_in_proj: Lin,
    d_emb: Tensor,   // (11*V, dd)
    d_pos: Tensor,   // (11, dd)
    d_layers: Vec<Block>,
    d_norm: RmsNorm,
    d_heads: Vec<Tensor>, // 11 x (dd, card)
    // stream state
    pos: usize,
    prev_delayed: Vec<u32>,
    pub sampling: Sampling,
    rng: Rng,
}

impl RqModel {
    pub fn new(cfg: Cfg, vb: VarBuilder, seed: u64) -> Result<Self> {
        let dev = vb.device().clone();
        let v = cfg.card + 1;
        let s = 2 * cfg.n_q;
        let t = vb.pp("temporal");
        let layers = (0..cfg.n_layers)
            .map(|i| Block::new(t.pp("layers").pp(i), cfg.d_model, cfg.n_heads, cfg.ffn_dim, cfg.norm_eps, cfg.context))
            .collect::<Result<Vec<_>>>()?;
        let hd = cfg.d_model / cfg.n_heads;
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / (cfg.rope_theta as f32).powf((2 * i) as f32 / hd as f32))
            .collect();
        let dv = vb.pp("depth");
        let n = cfg.n_q - 1;
        let dd = cfg.depth_d_model;
        let d_layers = (0..cfg.depth_n_layers)
            .map(|i| Block::new(dv.pp("layers").pp(i), dd, cfg.depth_n_heads, cfg.depth_ffn_dim, cfg.norm_eps, n))
            .collect::<Result<Vec<_>>>()?;
        let heads = dv.get((n, cfg.card, dd), "heads")?;
        let d_heads = (0..n)
            .map(|j| heads.i(j)?.t()?.contiguous())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            emb: t.get((s * v, cfg.d_model), "emb.weight")?,
            layers,
            norm: candle_nn::rms_norm(cfg.d_model, cfg.norm_eps, t.pp("norm"))?,
            head0: Lin::new(vb.pp("head0"), cfg.d_model, cfg.card)?,
            inv_freq,
            d_in_proj: Lin::new(dv.pp("in_proj"), cfg.d_model, dd)?,
            d_emb: dv.get((n * v, dd), "emb.weight")?,
            d_pos: dv.get((n, dd), "pos")?,
            d_layers,
            d_norm: candle_nn::rms_norm(dd, cfg.norm_eps, dv.pp("norm"))?,
            d_heads,
            pos: 0,
            prev_delayed: vec![cfg.card as u32; cfg.n_q],
            sampling: Sampling { temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 },
            rng: Rng::new(seed),
            cfg,
            dev,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.prev_delayed = vec![self.cfg.card as u32; self.cfg.n_q];
        for l in self.layers.iter_mut() {
            l.attn.reset();
        }
    }

    fn rope(&self, pos: usize) -> Result<(Tensor, Tensor)> {
        let f: Vec<f32> = self.inv_freq.iter().map(|&w| pos as f32 * w).collect();
        let cos: Vec<f32> = f.iter().map(|x| x.cos()).collect();
        let sin: Vec<f32> = f.iter().map(|x| x.sin()).collect();
        let n = f.len();
        Ok((Tensor::from_vec(cos, (1, n), &self.dev)?, Tensor::from_vec(sin, (1, n), &self.dev)?))
    }

    /// tokens S[t-1] (24 ids) -> D[t] (n_q ids)
    fn decode(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let v = (self.cfg.card + 1) as u32;
        let ids: Vec<u32> = tokens.iter().enumerate().map(|(s, &t)| t + s as u32 * v).collect();
        let ids = Tensor::from_vec(ids, tokens.len(), &self.dev)?;
        let mut x = self.emb.index_select(&ids, 0)?.sum_keepdim(0)?; // (1, d)
        let rope = self.rope(self.pos)?;
        let pos = self.pos;
        for l in self.layers.iter_mut() {
            x = l.step(&x, Some(&rope), pos)?;
        }
        let h = self.norm.forward(&x)?;
        let s = self.sampling;
        let mut seq = vec![sample(&self.head0.fwd(&h)?, s.temp, s.top_k, &mut self.rng)?];

        for l in self.d_layers.iter_mut() {
            l.attn.reset();
        }
        let hp = self.d_in_proj.fwd(&h)?; // (1, dd)
        for j in 0..self.cfg.n_q - 1 {
            let id = Tensor::new(&[seq[j] + j as u32 * v], &self.dev)?;
            let mut z = ((&hp + self.d_emb.index_select(&id, 0)?)? + self.d_pos.narrow(0, j, 1)?)?;
            for l in self.d_layers.iter_mut() {
                z = l.step(&z, None, j)?;
            }
            let logits = self.d_norm.forward(&z)?.matmul(&self.d_heads[j])?;
            seq.push(sample(&logits, s.temp_ac, s.top_k_ac, &mut self.rng)?);
        }
        Ok(seq)
    }

    /// One 80 ms step. user_prev = u[t-1] (None at t=0). Returns completed model frame m[t-1].
    pub fn step(&mut self, user_prev: Option<&[u32]>) -> Result<Option<Vec<u32>>> {
        let nq = self.cfg.n_q;
        let bos = self.cfg.card as u32;
        let tokens: Vec<u32> = match (self.pos, user_prev) {
            (0, _) => vec![bos; 2 * nq],
            (_, Some(u)) => u.iter().chain(self.prev_delayed.iter()).copied().collect(),
            (_, None) => candle_core::bail!("user_prev is required after the first step"),
        };
        let mut delayed = self.decode(&tokens)?;
        let frame = if self.pos == 0 {
            delayed[1..].iter_mut().for_each(|x| *x = bos);
            None
        } else {
            let mut f = vec![self.prev_delayed[0]];
            f.extend_from_slice(&delayed[1..]);
            Some(f)
        };
        self.prev_delayed = delayed;
        self.pos += 1;
        Ok(frame)
    }
}

// ------------------------------------------------------------------------- engine

pub struct EngineCore {
    pub model: RqModel,
    mimi: mimi::Model,
    dev: Device,
    pub last_frame: Vec<u32>,
}

impl EngineCore {
    pub fn new(model_st: Vec<u8>, model_json: &str, mimi_st: Vec<u8>, seed: u64) -> Result<Self> {
        let dev = Device::Cpu;
        let cfg: Cfg = serde_json::from_str(model_json).map_err(candle_core::Error::wrap)?;
        let vb = VarBuilder::from_buffered_safetensors(model_st, DType::F32, &dev)?;
        let model = RqModel::new(cfg.clone(), vb, seed)?;
        let vb = VarBuilder::from_buffered_safetensors(mimi_st, DType::F32, &dev)?;
        let mimi = mimi::Model::new(mimi::Config::v0_1(Some(cfg.n_q)), vb)?;
        let mut e = Self { model, mimi, dev, last_frame: vec![] };
        e.reset()?;
        Ok(e)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.mimi.reset_state();
        self.model.reset();
        self.model.step(None)?; // D[0]
        Ok(())
    }

    pub fn encode(&mut self, pcm: &[f32]) -> Result<Option<Vec<u32>>> {
        let x = Tensor::from_slice(pcm, (1, 1, pcm.len()), &self.dev)?;
        match self.mimi.encode_step(&StreamTensor::from_tensor(x))?.as_option() {
            None => Ok(None),
            Some(c) => Ok(Some(c.i((0, .., 0))?.to_vec1::<u32>()?)),
        }
    }

    pub fn decode(&mut self, frame: &[u32]) -> Result<Option<Vec<f32>>> {
        let c = Tensor::from_slice(frame, (1, frame.len(), 1), &self.dev)?;
        match self.mimi.decode_step(&StreamTensor::from_tensor(c))?.as_option() {
            None => Ok(None),
            Some(y) => Ok(Some(y.flatten_all()?.to_vec1::<f32>()?)),
        }
    }

    /// user pcm (1920 samples) -> model pcm (1920 samples)
    pub fn feed(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let Some(u) = self.encode(pcm)? else { return Ok(vec![0.0; FRAME]) };
        let Some(frame) = self.model.step(Some(&u))? else { return Ok(vec![0.0; FRAME]) };
        self.last_frame = frame.clone();
        let mut out = self.decode(&frame)?.unwrap_or_default();
        out.resize(FRAME, 0.0);
        Ok(out)
    }
}

fn js(e: candle_core::Error) -> JsError {
    JsError::new(&e.to_string())
}

fn init_panic_hook() {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();
}

// The browser runs three pipelined Web Workers (encode | model | decode), each with its own
// instance of this module, so per-frame throughput is set by the slowest stage, not the sum.

#[wasm_bindgen]
pub struct MimiEncoder {
    mimi: mimi::Model,
}

#[wasm_bindgen]
impl MimiEncoder {
    #[wasm_bindgen(constructor)]
    pub fn new(mimi_st: Vec<u8>, n_q: usize) -> std::result::Result<MimiEncoder, JsError> {
        init_panic_hook();
        let vb = VarBuilder::from_buffered_safetensors(mimi_st, DType::F32, &Device::Cpu).map_err(js)?;
        Ok(Self { mimi: mimi::Model::new(mimi::Config::v0_1(Some(n_q)), vb).map_err(js)? })
    }
    pub fn reset(&mut self) {
        self.mimi.reset_state();
    }
    /// 1920 samples @ 24 kHz -> n_q codes (empty while the codec is still buffering)
    pub fn encode(&mut self, pcm: &[f32]) -> std::result::Result<Vec<u32>, JsError> {
        let x = Tensor::from_slice(pcm, (1, 1, pcm.len()), &Device::Cpu).map_err(js)?;
        match self.mimi.encode_step(&StreamTensor::from_tensor(x)).map_err(js)?.as_option() {
            None => Ok(vec![]),
            Some(c) => c.i((0, .., 0)).and_then(|c| c.to_vec1::<u32>()).map_err(js),
        }
    }
}

#[wasm_bindgen]
pub struct MimiDecoder {
    mimi: mimi::Model,
}

#[wasm_bindgen]
impl MimiDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new(mimi_st: Vec<u8>, n_q: usize) -> std::result::Result<MimiDecoder, JsError> {
        init_panic_hook();
        let vb = VarBuilder::from_buffered_safetensors(mimi_st, DType::F32, &Device::Cpu).map_err(js)?;
        Ok(Self { mimi: mimi::Model::new(mimi::Config::v0_1(Some(n_q)), vb).map_err(js)? })
    }
    pub fn reset(&mut self) {
        self.mimi.reset_state();
    }
    /// n_q codes -> 1920 samples (zeros while the codec is still buffering)
    pub fn decode(&mut self, codes: &[u32]) -> std::result::Result<Vec<f32>, JsError> {
        let c = Tensor::from_slice(codes, (1, codes.len(), 1), &Device::Cpu).map_err(js)?;
        let mut out = match self.mimi.decode_step(&StreamTensor::from_tensor(c)).map_err(js)?.as_option() {
            None => vec![],
            Some(y) => y.flatten_all().and_then(|y| y.to_vec1::<f32>()).map_err(js)?,
        };
        out.resize(FRAME, 0.0);
        Ok(out)
    }
}

#[wasm_bindgen]
pub struct Model {
    model: canvas::CanvasModel,
}

#[wasm_bindgen]
impl Model {
    #[wasm_bindgen(constructor)]
    pub fn new(model_st: Vec<u8>, model_json: String, seed: f64) -> std::result::Result<Model, JsError> {
        init_panic_hook();
        let cfg: canvas::CanvasCfg = serde_json::from_str(&model_json).map_err(|e| JsError::new(&e.to_string()))?;
        let vb = VarBuilder::from_buffered_safetensors(model_st, DType::F32, &Device::Cpu).map_err(js)?;
        let mut m = Self { model: canvas::CanvasModel::new(cfg, vb, seed as u64).map_err(js)? };
        m.reset()?;
        Ok(m)
    }
    pub fn set_sampling(&mut self, temp: f32, top_k: usize, temp_ac: f32, top_k_ac: usize) {
        self.model.sampling = Sampling { temp, top_k, temp_ac, top_k_ac };
    }
    pub fn set_gate_threshold(&mut self, thr: f32) {
        self.model.gate_threshold = thr;
    }
    /// new conversation (also takes step 0, which needs no user input; its frame is dropped)
    pub fn reset(&mut self) -> std::result::Result<(), JsError> {
        self.model.reset();
        self.model.step(None).map_err(js)?;
        Ok(())
    }
    /// user codes u[t] -> model frame m[t+1] (n_q codes)
    pub fn step(&mut self, user: &[u32]) -> std::result::Result<Vec<u32>, JsError> {
        self.model.step(Some(user)).map_err(js)
    }
    /// speak probability of the last frame
    pub fn gate(&self) -> f32 {
        self.model.last_gate
    }
    /// distance of the last "now" prediction of the user from what was heard
    pub fn surprise(&self) -> f32 {
        self.model.last_surprise
    }
    pub fn slots(&self) -> usize {
        self.model.n_slots()
    }
}
