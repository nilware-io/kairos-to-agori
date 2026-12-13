# canvas4: phonetic mind on top of the auditory cortex

Status: design, 2026-12-13. Base: canvas3 x2 (40 ms frames, polyphase Mimi). MIT license.

## Picture

```
 adult audio ─► Mimi ─► AUDITORY CORTEX (canvas3, 40 ms frames) ─► Mimi ─► child audio
                        │  perception (CTC)        ▲ thought injection (zero-init)
                        ▼                          │
                 heard events (other)       emitted self thoughts (gated, timed)
                 own vocalisation (self)           │
                        └──────────► MIND ─────────┘
                       (event transformer, time-RoPE + index RoPE, φ(z) time inputs,
                        thought canvas: masked discrete diffusion over future tokens
                        for OTHER and SELF + time heads + gate on output)
```

## Tokens (canvas/phonetics.py, V = 175)

* 5 specials: `<pad> <bos> <eos> <unk> <mask>`
* 74 phones: Greek phone set (5 vowels x stress 0/1, 27 consonants incl. palatals ç ʝ c ɟ ɲ ʎ, ts dz ŋ),
  each word-initial / word-internal, as kairos Υ6Φ.
* 79 letters + digits: every Greek letter, lower/upper, tonos, dialytika, final sigma, 0-9.
* 17 punctuation / space: `. , ; ! · : « » " ' ( ) - – — …` and the word space.

Three tiers in one vocabulary: phones and letters are timed (onset, duration), punctuation and space
are instant events at word boundaries. G2P is rule-based (letter spans per phone kept).

## Data (canvas/align_v4.py)

Each line of every rendered dialogue is cut from its own channel and force-aligned to its text with the
MMS-1b-all Greek character CTC (Viterbi). Letters get onsets from the CTC; a letter lasts until the next
letter of its word; phones inherit the span of their letters (ξ ψ split in half); punctuation/space at
the word boundary. Output: events `[ch, tok, t0, t1, word]`, ch 0 = other (adult), 1 = self (child).

## Auditory cortex = canvas3 (unchanged core)

Frame i covers the 80 ms of audio ending at (i+1)·40 ms (prep_v3 fixed to end-time order).

## Perception (sense -> mind)

Small causal Transformer per channel (2 layers) over the online frame encodings of canvas3 (user, self),
two CTC heads per channel: phones and letters+punctuation+space. Trained with CTC on the aligned events
(window-cut). Streaming: greedy CTC per frame; an emitted label becomes an event with onset = frame time.
At train time the mind sees ground-truth events; a perception-replacement curriculum (p_perc 0 -> 0.5)
makes the mind robust to its own ears.

## Mind (event transformer, as kairos Υ6Φ)

* Input per event: `E_tok[tok] + E_ch[ch] + E_tier[tier]`; time: `h += W_δ φ(z(d)) + W_γ φ(z(γ))`
  (zero-init), z(x) = sign(x)·ln(1 + |x|/10 ms), φ(z) = [z/4, sin ω_k z, cos ω_k z − 1], 12 periods 0.3..30.
* Attention per head: index RoPE pairs (position in the stream) + time RoPE pairs at the event's
  availability time (periods 0.05..50 s), as Υ6Φ.
* Events become available when perceived (t1 + perception latency), so the mind is causal in real time.
* d 256, 6 layers, 4 heads (~5 M parameters).

## Thought canvas (the same diffuse method, discrete)

At every cortex frame the mind holds two canvases of K = 16 future tokens each: OTHER (what the adult
will say next) and SELF (what I will say). Slot k carries token x_k, gap γ_k and duration δ_k.

* Noise = absorbing mask; mask probability grows with slot index (like canvas σ grows with horizon):
  m_k = m_min + (m_max − m_min)·(k/K)^ρ, re-noised every frame (diffusion forcing).
* Carry: when a slot's token is realised (perceived for OTHER, emitted for SELF) the canvas shifts by
  one and a fully masked slot enters at the end, as canvas3's parent map.
* Denoiser: 3 Transformer layers over the 2K slots conditioned on the mind state; outputs
  token logits (x0 prediction), and per slot interval-censored time distributions:
  γ = P(0) + (1 − P(0))·mixture of 4 log-normals, δ = mixture of 4 log-normals (Υ6Φ heads).
* Gate on output (SELF only): P(slot 0 is emitted now) from the hazard of γ_0 given the time elapsed
  since the last self event, as Υ6Φ akroatis (elapsed silence t: h += W_t φ(z(t)), query at τ + t).
  Threshold = settings option (default 0.5), like the canvas2 gate.

## Mind -> auditory cortex

Each cortex frame cross-attends (1 layer, zero-init output) to the thought tokens:
emitted SELF tokens and the current OTHER/SELF canvases, keyed by `E_tok + φ(z(t_token − t_frame))`.
So the cortex hears its own inner speech and its expectation of the adult, with times.

## Losses

canvas3 losses + perception CTC (w 0.5) + mind: token CE on masked slots + γ/δ nats on real slots
(w 1) + gate BCE (w 0.5). Window = 1024 frames (41 s) with its events.

## Options (defaults first)

* base: canvas3 x2 | canvas2 x1
* thought representation: discrete masked diffusion | latent
* perception: learned CTC | external ASR
* tiers in the mind: phones + letters + punct | phones only
* K: 16 | 8 | 32
* gate threshold 0.5

## Plan

1. align_v4 on mix_s0..2 (done in background), stats + listening check.
2. prep_v3 --rate 2 re-run (end-time order), canvas3_r2 re-trained (~20 min), eval_v3 re-run.
3. data_v4: events per training window (manifest -> episode -> frame times).
4. canvas4_model.py: perception + mind + thought canvas + injection; train from canvas3_r2.
5. eval: perception PER/CER on val, thought prediction accuracy by slot, gate timing, and the
   eval_v3 metrics (Whisper) vs canvas3.
6. Later: Rust/WebGPU port; the app shows the thoughts live (phones/letters, OTHER and SELF).
