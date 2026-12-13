#!/usr/bin/env python3
"""
infer_live.py — real-time full-duplex loop: microphone -> streaming Mimi -> RQ-Transformer
                -> streaming Mimi -> speaker, one step per 80 ms frame.

Modes
  live (default)         python infer_live.py --ckpt runs/poc1/ckpt_best.pt [--record session.wav]
  file simulation        python infer_live.py --ckpt ... --input_wav user.wav --out_wav dialog.wav
                         (no audio devices needed; output is stereo [user | model])
  codec parity check     python infer_live.py --check_codec some_speech.wav
                         compares transformers-Mimi (used by prepare_data.py) with moshi-Mimi
                         offline and streaming; per-codebook token agreement should be ~100%.
  list audio devices     python infer_live.py --list_devices

Timing per frame t: the mic block u[t] arrives -> encode -> model.step(u[t]) yields m[t+1,0]
and m[t,1..11] -> the completed frame m[t] is decoded and queued for playback.
Latency ~ 80 ms capture + compute + output jitter buffer (--prefill frames x 80 ms).

Codecs
  --codec moshi   (default) true streaming Mimi from the `moshi` package (stateful convs).
  --codec hf      fallback using transformers' MimiModel: re-encodes/decodes a sliding window
                  of --hf_window frames each step. Heavier and slightly approximate, but has no
                  extra dependency.

Barge-in is learned by the model (training data contains [INTERRUPT] episodes). --hard_barge_in
additionally drops audio already queued for playback as soon as the mic VAD fires while the
model is speaking. Use headphones: the model was trained with only mild echo leakage.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from model import ModelConfig, RQTransformer, Sampling

SR = 24_000
FRAME = 1920


# =========================================================================== utils


def load_wav_mono(path: str | Path) -> np.ndarray:
    from scipy.signal import resample_poly

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return wav


def dbfs(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: str, device: torch.device, dtype: torch.dtype) -> RQTransformer:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model = RQTransformer(cfg)
    model.load_state_dict(sd)
    model = model.to(device=device, dtype=dtype).eval()
    print(f"loaded {ckpt_path} (step {ckpt.get('step', '?')}, {model.param_report()['total'] / 1e6:.1f}M params)")
    return model


# =========================================================================== codecs


class MoshiMimi:
    """True streaming Mimi (moshi package): one 1920-sample block in, one frame of codes out."""

    def __init__(self, device: torch.device, n_q: int):
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders

        self.model = loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device=device)
        self.model.set_num_codebooks(n_q)
        self.model.eval()
        self.device, self.n_q = device, n_q
        self._stack: ExitStack | None = None

    def start(self):
        self._stack = ExitStack()
        self._stack.enter_context(self.model.streaming(1))

    def stop(self):
        if self._stack:
            self._stack.close()
            self._stack = None

    @torch.no_grad()
    def encode_frame(self, pcm: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(pcm).to(self.device)[None, None]
        return self.model.encode(x)[0, :, 0]                       # (n_q,)

    @torch.no_grad()
    def decode_frame(self, codes: torch.Tensor) -> np.ndarray:
        out = self.model.decode(codes.long()[None, :, None])         # (1, 1, 1920)
        return out[0, 0].float().cpu().numpy()

    @torch.no_grad()
    def encode_offline(self, wav: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(wav).to(self.device)[None, None]
        return self.model.encode(x)[0].cpu().numpy()                 # (n_q, F)


class HFWindowMimi:
    """Fallback: transformers MimiModel over a sliding window (not stateful, approximate)."""

    def __init__(self, device: torch.device, n_q: int, window: int):
        from transformers import MimiModel

        self.model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
        self.device, self.n_q, self.window = device, n_q, window

    def start(self):
        self.audio = np.zeros(0, dtype=np.float32)
        self.codes: list[torch.Tensor] = []

    def stop(self):
        pass

    @torch.no_grad()
    def encode_frame(self, pcm: np.ndarray) -> torch.Tensor:
        self.audio = np.concatenate([self.audio, pcm])[-self.window * FRAME:]
        x = torch.from_numpy(self.audio).to(self.device)[None, None]
        return self.model.encode(x, num_quantizers=self.n_q).audio_codes[0, :, -1]

    @torch.no_grad()
    def decode_frame(self, codes: torch.Tensor) -> np.ndarray:
        self.codes = (self.codes + [codes.long()])[-self.window:]
        c = torch.stack(self.codes, dim=-1)[None]
        return self.model.decode(c).audio_values[0, 0, -FRAME:].float().cpu().numpy()

    @torch.no_grad()
    def encode_offline(self, wav: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(wav).to(self.device)[None, None]
        return self.model.encode(x, num_quantizers=self.n_q).audio_codes[0].cpu().numpy()


def make_codec(args, device, n_q):
    if args.codec == "moshi":
        return MoshiMimi(device, n_q)
    return HFWindowMimi(device, n_q, args.hf_window)


# =========================================================================== duplex engine


class Engine:
    """Model + codec state for one conversation. feed(user_pcm) -> model_pcm, one frame per call."""

    def __init__(self, model: RQTransformer, codec, args, device):
        self.model, self.codec, self.args, self.device = model, codec, args, device
        self.step_ms: list[float] = []

    def start(self):
        self.codec.start()
        a = self.args
        sampling = Sampling(temp=a.temp, top_k=a.top_k, temp_ac=a.temp_ac, top_k_ac=a.top_k_ac)
        use_graph = self.device.type == "cuda" and not a.no_cuda_graph
        self.state = self.model.init_state(1, sampling, cuda_graph=use_graph)
        self.model.step(self.state, None)                             # D[0]: model's c0 for frame 0

    def stop(self):
        self.codec.stop()

    @torch.no_grad()
    def feed(self, user_pcm: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        u = self.codec.encode_frame(user_pcm)                         # u[t]
        _, frame = self.model.step(self.state, u[None])                # -> m[t]
        pcm = self.codec.decode_frame(frame[0])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.step_ms.append((time.perf_counter() - t0) * 1e3)
        return pcm


def warmup(engine: Engine, n: int = 12):
    """Run a few frames of silence so kernels are loaded before real audio flows, then reset."""
    engine.start()
    for _ in range(n):
        engine.feed(np.zeros(FRAME, dtype=np.float32))
    engine.stop()
    engine.step_ms.clear()


# =========================================================================== modes


def run_file(engine: Engine, args):
    wav = load_wav_mono(args.input_wav)
    tail = int(args.tail * SR)
    wav = np.concatenate([wav, np.zeros(tail, dtype=np.float32)])
    wav = np.pad(wav, (0, (-len(wav)) % FRAME))
    n = len(wav) // FRAME
    engine.start()
    out = np.zeros_like(wav)
    for t in range(n):
        out[t * FRAME:(t + 1) * FRAME] = engine.feed(wav[t * FRAME:(t + 1) * FRAME])
    engine.stop()
    # Model output is written at its own frame index (training alignment). In live use it is
    # heard one frame (plus buffering) later.
    sf.write(args.out_wav, np.stack([wav, np.clip(out, -1, 1)], axis=1), SR)
    ms = np.array(engine.step_ms)
    print(f"wrote {args.out_wav}: {n} frames | step mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms, "
          f"max {ms.max():.1f} ms (budget 80 ms)")


def run_live(engine: Engine, args):
    import sounddevice as sd

    mic_q: queue.Queue = queue.Queue()
    out_q: queue.Queue = queue.Queue()
    counters = {"underrun": 0, "status": 0}
    rec_in, rec_out = [], []
    lock = threading.Lock()

    def callback(indata, outdata, frames, time_info, status):
        if status:
            counters["status"] += 1
        mic_q.put_nowait(indata[:, 0].copy())
        try:
            block = out_q.get_nowait()
        except queue.Empty:
            block = np.zeros(frames, dtype=np.float32)
            counters["underrun"] += 1
        outdata[:, 0] = block
        if args.record:
            with lock:
                rec_in.append(indata[:, 0].copy())
                rec_out.append(block.copy())

    for _ in range(args.prefill):                                     # jitter buffer
        out_q.put(np.zeros(FRAME, dtype=np.float32))

    engine.start()
    vad_run, model_speaking, barge_t, t = 0, False, None, 0
    print("listening — Ctrl-C to stop (use headphones)")
    try:
        with sd.Stream(samplerate=SR, blocksize=FRAME, channels=1, dtype="float32",
                       device=(args.in_device, args.out_device), callback=callback, latency="low"):
            while True:
                mic = mic_q.get()
                backlog = mic_q.qsize()
                pcm = engine.feed(mic)
                t += 1

                mic_db, out_db = dbfs(mic), dbfs(pcm)
                vad_run = vad_run + 1 if mic_db > args.vad_db else 0
                user_speaking = vad_run >= 2
                if user_speaking and model_speaking and barge_t is None:
                    barge_t = t                                       # barge-in started
                    if args.hard_barge_in:
                        while not out_q.empty():
                            try:
                                out_q.get_nowait()
                            except queue.Empty:
                                break
                model_speaking = out_db > args.speech_db
                if barge_t is not None and not model_speaking:
                    print(f"\n[barge-in] model yielded after {(t - barge_t) * 80} ms")
                    barge_t = None

                out_q.put(pcm)
                if t % 12 == 0:
                    ms = engine.step_ms[-12:]
                    sys.stdout.write(
                        f"\r{t * 0.08:7.1f}s | step {np.mean(ms):5.1f}/{np.max(ms):5.1f} ms | "
                        f"mic {mic_db:6.1f} dB {'USER ' if user_speaking else '     '}| "
                        f"out {out_db:6.1f} dB {'MODEL' if model_speaking else '     '}| "
                        f"backlog {backlog} | underruns {counters['underrun']}  ")
                    sys.stdout.flush()
                if backlog > 3:
                    sys.stdout.write("\n[warn] falling behind real time (compute > 80 ms/frame)\n")
    except KeyboardInterrupt:
        print()
    finally:
        engine.stop()
        if args.record and rec_in:
            with lock:
                sf.write(args.record, np.stack([np.concatenate(rec_in), np.concatenate(rec_out)], axis=1), SR)
            print(f"recorded {args.record} (L = mic, R = played model audio)")
        ms = np.array(engine.step_ms) if engine.step_ms else np.zeros(1)
        print(f"steps {len(engine.step_ms)} | mean {ms.mean():.1f} ms | p95 {np.percentile(ms, 95):.1f} ms | "
              f"underruns {counters['underrun']} | stream status flags {counters['status']}")


def check_codec(args, device):
    """Token agreement between transformers-Mimi (training data) and moshi-Mimi (live)."""
    n_q = args.n_q
    wav = load_wav_mono(args.check_codec)[: 20 * SR]
    wav = np.pad(wav, (0, (-len(wav)) % FRAME))
    F_ = len(wav) // FRAME

    hf = HFWindowMimi(device, n_q, window=0).encode_offline(wav)[:, :F_]
    mo = MoshiMimi(device, n_q)
    mo_off = mo.encode_offline(wav)[:, :F_]
    mo.start()
    mo_stream = np.stack([mo.encode_frame(wav[t * FRAME:(t + 1) * FRAME]).cpu().numpy() for t in range(F_)], axis=1)
    mo.stop()

    def agree(a, b):
        return " ".join(f"{100 * np.mean(a[k] == b[k]):5.1f}" for k in range(n_q))

    print(f"{F_} frames, per-codebook agreement % (c0 .. c{n_q - 1}):")
    print(f"  hf offline  vs moshi offline  : {agree(hf, mo_off)}")
    print(f"  moshi offline vs moshi stream : {agree(mo_off, mo_stream)}")
    print(f"  hf offline  vs moshi stream   : {agree(hf, mo_stream)}")
    print("c0 well above 95% means training and live tokens match; acoustic codebooks drift more "
          "because tiny numeric differences flip later residual quantizer choices.")


# =========================================================================== main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="checkpoint from train.py")
    p.add_argument("--input_wav", help="simulate with this file instead of the microphone")
    p.add_argument("--out_wav", default="dialog.wav")
    p.add_argument("--tail", type=float, default=8.0, help="seconds of silence fed after --input_wav")
    p.add_argument("--check_codec", metavar="WAV", help="run the codec parity check and exit")
    p.add_argument("--list_devices", action="store_true")
    p.add_argument("--codec", choices=["moshi", "hf"], default="moshi")
    p.add_argument("--hf_window", type=int, default=25, help="frames of context for --codec hf")
    p.add_argument("--n_q", type=int, default=12, help="codebooks (parity check only; else from ckpt)")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=None,
                   help="model weights dtype (default: bf16 on CUDA, fp32 elsewhere)")
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=250)
    p.add_argument("--temp_ac", type=float, default=0.7)
    p.add_argument("--top_k_ac", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cuda_graph", action="store_true", help="disable CUDA-graph replay of the model step")
    # live
    p.add_argument("--in_device", default=None, help="sounddevice input device (index or name)")
    p.add_argument("--out_device", default=None)
    p.add_argument("--prefill", type=int, default=2, help="output jitter buffer in frames")
    p.add_argument("--record", default=None, help="save the live session as stereo WAV")
    p.add_argument("--vad_db", type=float, default=-42.0, help="mic level counted as user speech")
    p.add_argument("--speech_db", type=float, default=-45.0, help="output level counted as model speech")
    p.add_argument("--hard_barge_in", action="store_true", help="flush queued playback when the user barges in")
    args = p.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    if args.check_codec:
        check_codec(args, device)
        return
    if not args.ckpt:
        p.error("--ckpt is required")
    for name in ("in_device", "out_device"):
        v = getattr(args, name)
        if v is not None and v.isdigit():
            setattr(args, name, int(v))

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        args.dtype or ("bf16" if device.type == "cuda" else "fp32")]
    model = load_model(args.ckpt, device, dtype)
    codec = make_codec(args, device, model.cfg.n_q)
    engine = Engine(model, codec, args, device)
    warmup(engine)

    if args.input_wav:
        run_file(engine, args)
    else:
        run_live(engine, args)


if __name__ == "__main__":
    main()
