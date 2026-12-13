//! "Canvas of the future" streaming model (port of canvas/canvas_model.py `_decode`).
//! MIT license.

use crate::{sample, Block, Lin, Rng, Sampling};
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor};
use candle_nn::{RmsNorm, VarBuilder};

#[derive(serde::Deserialize, Clone, Debug)]
pub struct CanvasCfg {
    pub n_q: usize,
    pub card: usize,
    pub context: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub horizon: usize,
    pub max_block: usize,
    pub d_lat: usize,
    pub d_enc: usize,
    pub d_can: usize,
    pub den_layers: usize,
    pub den_heads: usize,
    pub den_ffn: usize,
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub depth_d_model: usize,
    pub depth_n_layers: usize,
    pub depth_n_heads: usize,
    pub depth_ffn_dim: usize,
    pub depth_factor: usize,
    #[serde(default)]
    pub s_max: usize,
}

// ------------------------------------------------------------------------- geometry

/// Slots with absolute spans; same rules as canvas/geometry.py (incremental, no table limit).
pub struct Geometry {
    pub slots: Vec<(u64, u64)>, // (start, size)
    pub parent: Vec<i64>,
    h: u64,
    max_block: u64,
}

impl Geometry {
    pub fn new(h: usize, max_block: usize) -> Self {
        let mut g = Self { slots: vec![], parent: vec![], h: h as u64, max_block: max_block as u64 };
        g.spawn(0);
        g.parent = vec![-1; g.slots.len()];
        g
    }
    fn spawn(&mut self, t: u64) {
        let mut end = self.slots.last().map(|&(a, s)| a + s).unwrap_or(t);
        while end < t + self.h {
            let (mut best, mut s) = (1u64, 1u64);
            while s <= self.max_block {
                if end % s == 0 && s <= (end - t).max(1) {
                    best = s;
                }
                s *= 2;
            }
            self.slots.push((end, best));
            end += best;
        }
    }
    /// advance from t-1 to t
    pub fn advance(&mut self, t: u64) {
        let old = std::mem::take(&mut self.slots);
        let mut parent = vec![];
        for (i, &(a, s)) in old.iter().enumerate() {
            if a + s <= t {
                continue;
            }
            let mut stack = std::collections::VecDeque::from([(a, s)]);
            while let Some((a2, s2)) = stack.pop_front() {
                if a2 + s2 <= t {
                    continue;
                }
                if s2 > (a2.saturating_sub(t)).max(1) {
                    let h = s2 / 2;
                    stack.push_front((a2 + h, h));
                    stack.push_front((a2, h));
                } else {
                    self.slots.push((a2, s2));
                    parent.push(i as i64);
                }
            }
        }
        let n_old = self.slots.len();
        self.spawn(t);
        parent.extend(std::iter::repeat(-1).take(self.slots.len() - n_old));
        self.parent = parent;
    }
}

// ------------------------------------------------------------------------- pieces

struct LinB {
    l: Lin,
    b: Tensor,
}
impl LinB {
    fn new(vb: VarBuilder, i: usize, o: usize) -> Result<Self> {
        Ok(Self { l: Lin::new(vb.clone(), i, o)?, b: vb.get(o, "bias")? })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        self.l.fwd(x)?.broadcast_add(&self.b)
    }
}

struct FrameEnc {
    emb: Tensor, // (12*card, d_enc)
    norm: RmsNorm,
    out: Lin,
    card: u32,
}
impl FrameEnc {
    fn new(vb: VarBuilder, c: &CanvasCfg) -> Result<Self> {
        Ok(Self {
            emb: vb.get((c.n_q * c.card, c.d_enc), "emb.weight")?,
            norm: candle_nn::rms_norm(c.d_enc, c.norm_eps, vb.pp("norm"))?,
            out: Lin::new(vb.pp("out"), c.d_enc, c.d_lat)?,
            card: c.card as u32,
        })
    }
    /// 12 codes -> (1, d_lat)
    fn fwd(&self, codes: &[u32]) -> Result<Tensor> {
        let ids: Vec<u32> = codes.iter().enumerate().map(|(k, &c)| c.min(self.card - 1) + k as u32 * self.card).collect();
        let ids = Tensor::from_vec(ids, codes.len(), self.emb.device())?;
        let x = self.emb.index_select(&ids, 0)?.sum_keepdim(0)?;
        self.out.fwd(&self.norm.forward(&x)?)
    }
}

/// Full (non-cached) block over a short token set with a key mask (denoiser).
struct FullBlock {
    n1: RmsNorm,
    qkv: Lin,
    proj: Lin,
    n2: RmsNorm,
    w_in: Lin,
    w_out: Lin,
    h: usize,
    ffn: usize,
}
impl FullBlock {
    fn new(vb: VarBuilder, d: usize, h: usize, ffn: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            n1: candle_nn::rms_norm(d, eps, vb.pp("n1"))?,
            qkv: Lin::new(vb.pp("attn").pp("qkv"), d, 3 * d)?,
            proj: Lin::new(vb.pp("attn").pp("proj"), d, d)?,
            n2: candle_nn::rms_norm(d, eps, vb.pp("n2"))?,
            w_in: Lin::new(vb.pp("mlp").pp("w_in"), d, 2 * ffn)?,
            w_out: Lin::new(vb.pp("mlp").pp("w_out"), ffn, d)?,
            h,
            ffn,
        })
    }
    /// x (S, d), mask (1, 1, S) additive
    fn fwd(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (s, d) = x.dims2()?;
        let hd = d / self.h;
        let qkv = self.qkv.fwd(&self.n1.forward(x)?)?.reshape((s, 3, self.h, hd))?.permute((1, 2, 0, 3))?; // (3,h,S,hd)
        let (q, k, v) = (qkv.i(0)?.contiguous()?, qkv.i(1)?.contiguous()?, qkv.i(2)?.contiguous()?);
        let att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?.broadcast_add(mask)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v)?.transpose(0, 1)?.reshape((s, d))?;
        let x = (x + self.proj.fwd(&y)?)?;
        let ab = self.w_in.fwd(&self.n2.forward(&x)?)?;
        let a = ab.narrow(1, 0, self.ffn)?;
        let b = ab.narrow(1, self.ffn, self.ffn)?;
        x + self.w_out.fwd(&(candle_nn::ops::silu(&a)? * b)?)?
    }
}

// ------------------------------------------------------------------------- model

pub struct CanvasModel {
    pub cfg: CanvasCfg,
    dev: Device,
    start: Tensor,
    layers: Vec<Block>,
    norm: RmsNorm,
    inv_freq: Vec<f32>,
    enc_user: FrameEnc,
    enc_self: FrameEnc,
    tgt_user: FrameEnc,
    in_user: Lin,
    in_self: Lin,
    slot_in: Lin,
    time1: LinB,
    time2: LinB,
    loop_q: Tensor, // (hh, 1, C/hh)
    loop_norm: RmsNorm,
    loop_kv: Lin,
    loop_out: Lin,
    den_cond: Lin,
    den: Vec<FullBlock>,
    den_norm: RmsNorm,
    den_out: Lin,
    gate1: LinB,
    gate2: LinB,
    dep_h: Lin,
    dep_slot: Lin,
    dep_emb: Tensor,
    dep_emb_proj: Lin,
    dep_pos: Tensor,
    dep_layers: Vec<Block>,
    dep_norm: RmsNorm,
    dep_out: Lin,
    dep_heads: Vec<Tensor>, // 12 x (F, card)
    silence: Vec<u32>,
    // state
    geo: Geometry,
    x0: Vec<f32>, // (S_cur, 2, L) flattened, previous frame's estimates
    prev_user: Vec<u32>,
    prev_self: Vec<u32>,
    pos: usize,
    pub sampling: Sampling,
    pub gate_threshold: f32,
    pub noise_scale: f32,
    pub last_gate: f32,
    pub last_surprise: f32,
    rng: Rng,
}

impl CanvasModel {
    pub fn new(cfg: CanvasCfg, vb: VarBuilder, seed: u64) -> Result<Self> {
        let dev = vb.device().clone();
        let c = &cfg;
        let (d, cc, l, dd) = (c.d_model, c.d_can, c.d_lat, c.depth_d_model);
        let layers = (0..c.n_layers)
            .map(|i| Block::new_named(vb.pp("layers").pp(i), d, c.n_heads, c.ffn_dim, c.norm_eps, c.context, "n1", "n2"))
            .collect::<Result<Vec<_>>>()?;
        let hd = d / c.n_heads;
        let inv_freq = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        let den = (0..c.den_layers)
            .map(|i| FullBlock::new(vb.pp("den_layers").pp(i), cc, c.den_heads, c.den_ffn, c.norm_eps))
            .collect::<Result<Vec<_>>>()?;
        let dep_layers = (0..c.depth_n_layers)
            .map(|i| Block::new_named(vb.pp("dep_layers").pp(i), dd, c.depth_n_heads, c.depth_ffn_dim, c.norm_eps, c.n_q, "n1", "n2"))
            .collect::<Result<Vec<_>>>()?;
        let heads = vb.get((c.n_q, c.card, c.depth_factor), "dep_heads")?;
        let dep_heads = (0..c.n_q).map(|j| heads.i(j)?.t()?.contiguous()).collect::<Result<Vec<_>>>()?;
        let silence: Vec<u32> = vb.get(c.n_q, "silence_frame")?.to_vec1::<f32>()?.iter().map(|&x| x as u32).collect();
        let hh = c.den_heads;
        Ok(Self {
            start: vb.get(d, "start")?.reshape((1, d))?,
            layers,
            norm: candle_nn::rms_norm(d, c.norm_eps, vb.pp("norm"))?,
            inv_freq,
            enc_user: FrameEnc::new(vb.pp("enc_user"), c)?,
            enc_self: FrameEnc::new(vb.pp("enc_self"), c)?,
            tgt_user: FrameEnc::new(vb.pp("tgt_user"), c)?,
            in_user: Lin::new(vb.pp("in_user"), l, d)?,
            in_self: Lin::new(vb.pp("in_self"), l, d)?,
            slot_in: Lin::new(vb.pp("slot_in"), 2 * l, cc)?,
            time1: LinB::new(vb.pp("time_mlp").pp(0), 4, cc)?,
            time2: LinB::new(vb.pp("time_mlp").pp(2), cc, cc)?,
            loop_q: vb.get((1, hh, 1, cc / hh), "loop_query")?.reshape((hh, 1, cc / hh))?,
            loop_norm: candle_nn::rms_norm(cc, c.norm_eps, vb.pp("loop_norm"))?,
            loop_kv: Lin::new(vb.pp("loop_kv"), cc, 2 * cc)?,
            loop_out: Lin::new(vb.pp("loop_out"), cc, d)?,
            den_cond: Lin::new(vb.pp("den_cond"), d, cc)?,
            den,
            den_norm: candle_nn::rms_norm(cc, c.norm_eps, vb.pp("den_norm"))?,
            den_out: Lin::new(vb.pp("den_out"), cc, 2 * l)?,
            gate1: LinB::new(vb.pp("gate").pp(0), cc + l, cc)?,
            gate2: LinB::new(vb.pp("gate").pp(2), cc, 1)?,
            dep_h: Lin::new(vb.pp("dep_h"), d, dd)?,
            dep_slot: Lin::new(vb.pp("dep_slot"), cc + l, dd)?,
            dep_emb: vb.get((c.n_q * (c.card + 1), c.depth_factor), "dep_emb.weight")?,
            dep_emb_proj: Lin::new(vb.pp("dep_emb_proj"), c.depth_factor, dd)?,
            dep_pos: vb.get((c.n_q, dd), "dep_pos")?,
            dep_layers,
            dep_norm: candle_nn::rms_norm(dd, c.norm_eps, vb.pp("dep_norm"))?,
            dep_out: Lin::new(vb.pp("dep_out"), dd, c.depth_factor)?,
            dep_heads,
            silence,
            geo: Geometry::new(c.horizon, c.max_block),
            x0: vec![],
            prev_user: vec![0; c.n_q],
            prev_self: vec![0; c.n_q],
            pos: 0,
            sampling: Sampling { temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 },
            gate_threshold: 0.5,
            noise_scale: 1.0,
            last_gate: 0.0,
            last_surprise: 0.0,
            rng: Rng::new(seed),
            cfg,
            dev,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.geo = Geometry::new(self.cfg.horizon, self.cfg.max_block);
        self.x0.clear();
        for l in self.layers.iter_mut() {
            l.attn.reset();
        }
    }

    pub fn n_slots(&self) -> usize {
        self.geo.slots.len()
    }

    fn rope(&self, pos: usize) -> Result<(Tensor, Tensor)> {
        let f: Vec<f32> = self.inv_freq.iter().map(|&w| pos as f32 * w).collect();
        let n = f.len();
        let cos: Vec<f32> = f.iter().map(|x| x.cos()).collect();
        let sin: Vec<f32> = f.iter().map(|x| x.sin()).collect();
        Ok((Tensor::from_vec(cos, (1, n), &self.dev)?, Tensor::from_vec(sin, (1, n), &self.dev)?))
    }

    fn gauss(&mut self) -> f32 {
        let u1 = self.rng.next_f32().max(1e-7);
        let u2 = self.rng.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    /// per-slot features (rel_a, rel_b, sigma, size) exactly as canvas_model._register_geometry
    fn slot_feats(&self, t: u64) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let lh = (1.0 + c.horizon as f64).log2();
        let mut feats = vec![];
        let mut sig = vec![];
        for &(a, s) in &self.geo.slots {
            let ra = (a - t) as f64;
            let rb = ra + s as f64;
            let center = ra + s as f64 / 2.0;
            let lam = ((1.0 + center).log2() / lh).clamp(0.0, 1.0);
            let sigma = (c.sigma_min + (c.sigma_max - c.sigma_min) * lam) as f32;
            let sigma = sigma as f64; // python computes in f64 then casts
            sig.push(sigma as f32);
            feats.extend_from_slice(&[
                ((1.0 + ra).log2() / 9.0) as f32,
                ((1.0 + rb).log2() / 9.0) as f32,
                sigma as f32,
                ((s as f64).log2() / 8.0) as f32,
            ]);
        }
        (feats, sig)
    }

    /// One frame: user_prev = u[t-1] (ignored at t=0) -> model frame m[t].
    pub fn step(&mut self, user_prev: Option<&[u32]>) -> Result<Vec<u32>> {
        let c = self.cfg.clone();
        let (l, nq) = (c.d_lat, c.n_q);
        let t = self.pos as u64;
        if t > 0 {
            self.geo.advance(t);
        }
        let s_n = self.geo.slots.len();
        // surprise: previous now-slot's user prediction vs what was heard
        if t > 0 {
            let u = user_prev.unwrap_or(&self.prev_user).to_vec();
            self.prev_user = u.clone();
            let tu: Vec<f32> = self.tgt_user.fwd(&u)?.flatten_all()?.to_vec1()?;
            let m = tu.iter().sum::<f32>() / l as f32;
            let v = tu.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / l as f32;
            let tn: Vec<f32> = tu.iter().map(|x| (x - m) / (v + 1e-5).sqrt()).collect();
            self.last_surprise = (0..l).map(|i| (self.x0[i] - tn[i]).powi(2)).sum::<f32>() / l as f32;
        }
        let e_prev = if t == 0 {
            self.start.clone()
        } else {
            (self.in_user.fwd(&self.enc_user.fwd(&self.prev_user)?)? + self.in_self.fwd(&self.enc_self.fwd(&self.prev_self)?)?)?
        };
        // canvas carried through the parent map, re-noised
        let (feats, sig) = self.slot_feats(t);
        let mut z = vec![0f32; s_n * 2 * l];
        for j in 0..s_n {
            let p = self.geo.parent[j];
            let alpha = (1.0 - sig[j] * sig[j]).sqrt();
            for k in 0..2 * l {
                let carried = if t > 0 && p >= 0 { self.x0[p as usize * 2 * l + k] } else { 0.0 };
                z[j * 2 * l + k] = alpha * carried + sig[j] * self.noise_scale * self.gauss();
            }
        }
        let z = Tensor::from_vec(z, (s_n, 2 * l), &self.dev)?;
        let feats = Tensor::from_vec(feats, (s_n, 4), &self.dev)?;
        let tf = self.time2.fwd(&candle_nn::ops::silu(&self.time1.fwd(&feats)?)?)?;
        let tok = (self.slot_in.fwd(&z)? + tf)?; // (S, C)
        // loop encoder (all slots valid here: no padding needed)
        let cc = c.d_can;
        let hh = c.den_heads;
        let kv = self.loop_kv.fwd(&self.loop_norm.forward(&tok)?)?.reshape((s_n, 2, hh, cc / hh))?.permute((1, 2, 0, 3))?;
        let (k, v) = (kv.i(0)?.contiguous()?, kv.i(1)?.contiguous()?);
        let att = (self.loop_q.matmul(&k.t()?)? / ((cc / hh) as f64).sqrt())?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let pooled = att.matmul(&v)?.reshape((1, cc))?;
        let x = (e_prev + self.loop_out.fwd(&pooled)?)?;
        // temporal
        let rope = self.rope(self.pos)?;
        let mut x = x;
        let pos = self.pos;
        for b in self.layers.iter_mut() {
            x = b.step(&x, Some(&rope), pos)?;
        }
        let h = self.norm.forward(&x)?; // (1, d)
        // denoiser
        let mask = Tensor::zeros((1, 1, s_n), DType::F32, &self.dev)?;
        let mut y = tok.broadcast_add(&self.den_cond.fwd(&h)?)?;
        for b in &self.den {
            y = b.fwd(&y, &mask)?;
        }
        let hid = self.den_norm.forward(&y)?;
        let x0 = self.den_out.fwd(&hid)?; // (S, 2L)
        self.x0 = x0.flatten_all()?.to_vec1()?;
        let now_feat = Tensor::cat(&[hid.narrow(0, 0, 1)?, x0.narrow(0, 0, 1)?.narrow(1, l, l)?], 1)?; // (1, C+L)
        let g = self.gate2.fwd(&candle_nn::ops::silu(&self.gate1.fwd(&now_feat)?)?)?;
        let g: f32 = g.flatten_all()?.to_vec1::<f32>()?[0];
        self.last_gate = 1.0 / (1.0 + (-g).exp());
        let frame = if self.last_gate > self.gate_threshold {
            // voice: depth over 12 codebooks (incremental causal cache)
            for b in self.dep_layers.iter_mut() {
                b.attn.reset();
            }
            let base = (self.dep_h.fwd(&h)? + self.dep_slot.fwd(&now_feat)?)?;
            let s = self.sampling;
            let v1 = (c.card + 1) as u32;
            let mut prev_code = c.card as u32;
            let mut out = vec![];
            for j in 0..nq {
                let id = Tensor::new(&[prev_code + j as u32 * v1], &self.dev)?;
                let e = self.dep_emb_proj.fwd(&self.dep_emb.index_select(&id, 0)?)?;
                let mut zz = ((&base + e)? + self.dep_pos.narrow(0, j, 1)?)?;
                for b in self.dep_layers.iter_mut() {
                    zz = b.step(&zz, None, j)?;
                }
                let logits = self.dep_out.fwd(&self.dep_norm.forward(&zz)?)?.matmul(&self.dep_heads[j])?;
                let (temp, k) = if j == 0 { (s.temp, s.top_k) } else { (s.temp_ac, s.top_k_ac) };
                prev_code = sample(&logits, temp, k, &mut self.rng)?;
                out.push(prev_code);
            }
            out
        } else {
            self.silence.clone()
        };
        self.prev_self = frame.clone();
        self.pos += 1;
        Ok(frame)
    }
}
