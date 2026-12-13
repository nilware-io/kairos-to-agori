#!/usr/bin/env python3
"""
prepare_data.py — Greek dialogue JSONL -> stereo TTS audio -> frozen Mimi (12 codebooks)
                  -> packed (N, 1024, 24) uint16 memory-mapped token windows.

Channels: 0 = USER (varied voices, noise/echo augmentation), 1 = MODEL (one fixed voice;
exact digital silence whenever the model is not speaking).

Input JSONL — one episode per line, either form:

  {"id": "ep1", "turns": [
      {"role": "user",  "text": "Μια φορά κι έναν καιρό, ένα μικρό γατάκι ..."},
      {"role": "model", "text": "Τι όμορφη ιστορία! Το γατάκι ήταν [INTERRUPT] πολύ θαρραλέο ..."},
      {"role": "user",  "text": "Περίμενε, πώς το έλεγαν;"},
      {"role": "model", "text": "Το έλεγαν Μίμη."}]}

  {"id": "ep2", "story": "<narrated by the user>", "qa": [{"q": "...", "a": "..."}, ...]}

[INTERRUPT] inside a MODEL turn means the following USER turn barges in at that point:
the user starts speaking where the marker is, the model keeps talking for a short reaction
time (2–6 frames), then stops with a fade-out. The rest of the model sentence is never heard.
Roles accept aliases: user/human, model/assistant/bot.

Output (in --out_dir):
  train.bin, val.bin   raw uint16, reshape to (-1, window, 24)
                       layout per frame: [user c0..c11 | model c0..c11], raw (undelayed)
  meta.json            shapes, layout, silence frame, stats
  manifest_{split}.jsonl   which episode frames ended up in each window
  preview/             optional stereo WAVs (input + Mimi reconstruction) for listening checks

Read back with:  load_split(out_dir, "train")  ->  np.memmap of shape (N, window, 24)

Parallel (CPU-bound TTS scales with processes):
  for i in 0 1 2 3 4 5; do python prepare_data.py --input eps.jsonl --out_dir data --num_shards 6 --shard $i & done; wait
  python prepare_data.py --merge --out_dir data
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR = 24_000                # Mimi sample rate
FRAME = 1920               # samples per 80 ms frame (12.5 Hz)
N_Q = 12
CARD = 2048
INTERRUPT = "[INTERRUPT]"
FORMAT = "kairos-lite/v1"

log = logging.getLogger("prepare_data")


# =========================================================================== episodes


@dataclass
class Turn:
    role: str                 # "user" | "model"
    text: str                 # full spoken text, marker removed
    prefix: str | None        # text before [INTERRUPT] (barge-in point), else None


@dataclass
class Episode:
    id: str
    turns: list[Turn]


ROLE_ALIASES = {"user": "user", "human": "user", "model": "model", "assistant": "model", "bot": "model"}


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_episode(obj: dict, idx: int) -> Episode | None:
    ep_id = str(obj.get("id", f"ep{idx:07d}"))
    raw = obj.get("turns") or obj.get("dialogue") or obj.get("messages")
    if raw is None and "story" in obj:
        raw = [{"role": "user", "text": obj["story"]}]
        for qa in obj.get("qa", []):
            raw += [{"role": "user", "text": qa["q"]}, {"role": "model", "text": qa["a"]}]
    if not raw:
        log.warning("%s: no turns, skipped", ep_id)
        return None

    turns: list[Turn] = []
    for t in raw:
        role = ROLE_ALIASES.get(str(t.get("role", t.get("speaker", ""))).lower())
        text = str(t.get("text", t.get("content", "")))
        if role is None:
            log.warning("%s: unknown role %r, episode skipped", ep_id, t.get("role"))
            return None
        prefix = None
        if INTERRUPT in text:
            pre = _clean(text.split(INTERRUPT, 1)[0])
            if role != "model":
                log.warning("%s: [INTERRUPT] in a user turn is not supported; marker removed", ep_id)
            elif not pre:
                log.warning("%s: [INTERRUPT] at start of a model turn; marker removed", ep_id)
            else:
                prefix = pre
        text = _clean(text.replace(INTERRUPT, " "))
        if text:
            turns.append(Turn(role, text, prefix))

    # A barge-in only makes sense if the next turn is the user's.
    for i, t in enumerate(turns):
        if t.prefix and (i + 1 >= len(turns) or turns[i + 1].role != "user"):
            log.warning("%s: [INTERRUPT] not followed by a user turn; ignored", ep_id)
            t.prefix = None
    return Episode(ep_id, turns) if turns else None


def load_episodes(path: Path, limit: int | None) -> list[Episode]:
    eps = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            ep = parse_episode(json.loads(line), i)
            if ep:
                eps.append(ep)
            if limit and len(eps) >= limit:
                break
    return eps


def split_of(ep_id: str, val_frac: float) -> str:
    h = int(hashlib.sha1(ep_id.encode()).hexdigest()[:8], 16) / 2**32
    return "val" if h < val_frac else "train"


# =========================================================================== audio utils


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wav.astype(np.float32)
    g = np.gcd(sr_in, sr_out)
    return resample_poly(wav, sr_out // g, sr_in // g).astype(np.float32)


def warp(wav: np.ndarray, factor: float) -> np.ndarray:
    """Speed+pitch perturbation by resampling (factor > 1 = higher and faster)."""
    if abs(factor - 1.0) < 1e-3:
        return wav
    fr = Fraction(1 / factor).limit_denominator(64)
    return resample_poly(wav, fr.numerator, fr.denominator).astype(np.float32)


def trim_silence(wav: np.ndarray, thresh_db: float = -40.0, margin_s: float = 0.03) -> np.ndarray:
    hop = SR // 100
    n = len(wav) // hop
    if n == 0:
        return wav
    e = np.sqrt(np.mean(wav[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    active = np.flatnonzero(20 * np.log10(e / e.max()) > thresh_db)
    if active.size == 0:
        return wav[:0]
    m = int(margin_s * SR)
    return wav[max(0, active[0] * hop - m): min(len(wav), (active[-1] + 1) * hop + m)]


def set_rms(wav: np.ndarray, db: float) -> np.ndarray:
    rms = np.sqrt(np.mean(wav**2) + 1e-12)
    out = wav * (10 ** (db / 20) / rms)
    peak = np.abs(out).max(initial=0.0)
    return out * (0.98 / peak) if peak > 0.98 else out


def fade_out(wav: np.ndarray, seconds: float = 0.04) -> np.ndarray:
    n = min(len(wav), int(seconds * SR))
    if n:
        wav = wav.copy()
        wav[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return wav


def decode_mp3(data: bytes) -> tuple[np.ndarray, int]:
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return wav.mean(1), sr
    except Exception:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("cannot decode MP3: upgrade soundfile (libsndfile>=1.1) or install ffmpeg")
        pcm = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                             input=data, capture_output=True, check=True).stdout
        return np.frombuffer(pcm, dtype=np.float32).copy(), SR


# =========================================================================== TTS


@dataclass(frozen=True)
class Voice:
    backend: str          # "edge" (Microsoft Edge online TTS) | "mms" (facebook/mms-tts-ell, offline)
                          # | "piper" (local Piper .onnx voice, offline, e.g. el_GR-joy-medium)
    name: str             # el-GR-AthinaNeural / el-GR-NestorasNeural / ell / path/to/voice.onnx
    rate: int = 0         # % speaking-rate change
    pitch: int = 0        # Hz (edge only)
    warp: float = 1.0     # post-synthesis resample warp
    seed: int = 0         # mms sampling seed

    @staticmethod
    def parse(spec: str) -> "Voice":
        backend, _, name = spec.partition(":")
        if backend not in ("edge", "mms", "piper") or not name:
            raise ValueError(f"voice spec must be edge:<ShortName>, mms:ell or piper:<voice.onnx>, got {spec!r}")
        return Voice(backend, name)

    def cache_key(self, text: str) -> str:
        return hashlib.sha1(f"{self.backend}|{self.name}|{self.rate}|{self.pitch}|{self.seed}|{text}".encode()).hexdigest()


class TTS:
    def __init__(self, cache_dir: Path | None, concurrency: int, device: str, cpu_threads: int = 8):
        self.cache_dir = cache_dir
        # each Piper call runs single-threaded; at most cpu_threads of them at once (avoids
        # onnxruntime opening one thread per core per call, which thrashes with several shards)
        self._piper_sem = threading.BoundedSemaphore(max(1, cpu_threads))
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.sem = asyncio.Semaphore(concurrency)
        self.device = device
        self._mms = None
        self._piper: dict[str, object] = {}
        self._piper_lock = threading.Lock()
        self._mms_lock = threading.Lock()

    async def synth(self, voice: Voice, text: str) -> np.ndarray:
        """-> mono float32 @ 24 kHz, silence-trimmed, warp applied."""
        key = voice.cache_key(text)
        path = None if self.cache_dir is None else self.cache_dir / key[:2] / f"{key}.flac"
        if path is not None and path.exists():
            wav, _ = sf.read(path, dtype="float32")
        else:
            if voice.backend == "edge":
                wav, sr = await self._edge(voice, text)
            elif voice.backend == "piper":
                wav, sr = await asyncio.to_thread(self._piper_synth, voice, text)
            else:
                wav, sr = await asyncio.to_thread(self._mms_synth, voice, text)
            wav = trim_silence(resample(wav, sr, SR))
            if wav.size == 0:
                raise RuntimeError(f"TTS produced silence for {text[:40]!r}")
            if path is not None:
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp.flac")
                sf.write(tmp, np.clip(wav, -1, 1), SR, subtype="PCM_16")
                tmp.replace(path)
        return warp(wav, voice.warp)

    async def _edge(self, voice: Voice, text: str) -> tuple[np.ndarray, int]:
        import edge_tts

        for attempt in range(5):
            try:
                async with self.sem:
                    comm = edge_tts.Communicate(text, voice.name, rate=f"{voice.rate:+d}%", pitch=f"{voice.pitch:+d}Hz")
                    buf = bytearray()
                    async for chunk in comm.stream():
                        if chunk["type"] == "audio":
                            buf.extend(chunk["data"])
                if not buf:
                    raise RuntimeError("edge-tts returned no audio")
                return decode_mp3(bytes(buf))
            except Exception as e:
                if attempt == 4:
                    raise
                log.debug("edge-tts retry %d: %s", attempt + 1, e)
                await asyncio.sleep(1.5 * 2**attempt)
        raise AssertionError("unreachable")

    def _piper_synth(self, voice: Voice, text: str) -> tuple[np.ndarray, int]:
        """Piper VITS voice on CPU via onnxruntime. Expects <voice>.onnx.json next to the .onnx.
        Piper's sampling noise lives inside the ONNX graph, so voice.seed has no effect here."""
        with self._piper_lock:
            pv = self._piper.get(voice.name)
            if pv is None:
                from piper import PiperVoice

                path = Path(voice.name).expanduser()
                if not path.exists() or not Path(f"{path}.json").exists():
                    raise FileNotFoundError(f"Piper voice needs {path} and {path}.json")
                import onnxruntime

                pv = PiperVoice.load(str(path))
                so = onnxruntime.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                so.enable_cpu_mem_arena = False   # arena + per-shape memory patterns grow without
                so.enable_mem_pattern = False     # bound on variable-length text (~5 MB per call)
                pv.session = onnxruntime.InferenceSession(str(path), sess_options=so,
                                                          providers=["CPUExecutionProvider"])
                self._piper[voice.name] = pv
        length_scale = 1.0 / (1.0 + voice.rate / 100)
        with self._piper_sem:
            return self._piper_run(pv, text, length_scale)

    @staticmethod
    def _piper_run(pv, text: str, length_scale: float) -> tuple[np.ndarray, int]:
        try:
            from piper import SynthesisConfig          # piper-tts >= 1.3
        except ImportError:                             # piper-tts 1.2.x
            raw = b"".join(pv.synthesize_stream_raw(text, length_scale=length_scale))
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            chunks = pv.synthesize(text, syn_config=SynthesisConfig(length_scale=length_scale))
            wav = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        return wav, pv.config.sample_rate

    def _mms_synth(self, voice: Voice, text: str) -> tuple[np.ndarray, int]:
        # cuDNN caches an execution plan per input length -> host RSS grows ~1.3 MB per call
        with self._mms_lock, torch.backends.cudnn.flags(enabled=False):
            return self._mms_synth_locked(voice, text)

    def _mms_synth_locked(self, voice: Voice, text: str) -> tuple[np.ndarray, int]:
        if self._mms is None:
            from transformers import AutoTokenizer, VitsModel

            repo = f"facebook/mms-tts-{voice.name}"
            tok = AutoTokenizer.from_pretrained(repo)
            if getattr(tok, "is_uroman", False):
                raise RuntimeError(f"{repo} expects romanised input (uroman); not supported here")
            self._mms = (tok, VitsModel.from_pretrained(repo).to(self.device).eval())
        tok, model = self._mms
        model.speaking_rate = 1.0 + voice.rate / 100
        inputs = tok(text, return_tensors="pt").to(self.device)
        torch.manual_seed(voice.seed)
        with torch.inference_mode():
            wav = model(**inputs).waveform[0].float().cpu().numpy()
        return wav, model.config.sampling_rate


# =========================================================================== episode rendering


def sample_user_voice(rng: random.Random, args) -> Voice:
    base = Voice.parse(rng.choice(args.user_voices))
    return Voice(
        backend=base.backend,
        name=base.name,
        rate=rng.randint(-args.rate_jitter, args.rate_jitter),
        pitch=rng.randint(-args.pitch_jitter, args.pitch_jitter) if base.backend == "edge" else 0,
        warp=round(rng.uniform(1 - args.warp_jitter, 1 + args.warp_jitter), 3) if rng.random() < 0.5 else 1.0,
        seed=rng.randrange(2**31),
    )


def gap_seconds(rng: random.Random, prev_role: str, role: str) -> float:
    if prev_role == "user" and role == "model":
        return rng.uniform(0.25, 0.8)     # model response latency
    if prev_role == "model" and role == "user":
        return rng.uniform(0.4, 1.2)
    return rng.uniform(0.3, 0.8)          # same speaker continues


async def render_episode(ep: Episode, tts: TTS, model_voice: Voice, args) -> np.ndarray:
    """-> (2, T) float32 stereo at 24 kHz, T a multiple of FRAME."""
    rng = random.Random(f"{args.seed}|{ep.id}")
    user_voice = sample_user_voice(rng, args)
    user_level = rng.uniform(-28, -16)

    async def synth_turn(turn: Turn):
        v = user_voice if turn.role == "user" else model_voice
        full = await tts.synth(v, turn.text)
        pre = await tts.synth(v, turn.prefix) if turn.prefix else None
        return full, pre

    audio = await asyncio.gather(*(synth_turn(t) for t in ep.turns))

    placed: list[tuple[int, int, np.ndarray]] = []     # (channel, start_sample, wav)
    cursor = rng.uniform(0.3, 1.0)                      # seconds; end of latest speech so far
    pending_onset: float | None = None
    for i, (turn, (wav, pre)) in enumerate(zip(ep.turns, audio)):
        ch = 0 if turn.role == "user" else 1
        if turn.role == "model":
            wav = set_rms(wav, -20.0)
            pre = None if pre is None else set_rms(pre, -20.0)
        else:
            wav = set_rms(wav, user_level + rng.uniform(-2, 2))

        if pending_onset is not None:                   # this user turn barges in
            start, pending_onset = pending_onset, None
        elif i == 0:
            start = cursor
        else:
            start = cursor + gap_seconds(rng, ep.turns[i - 1].role, turn.role)

        if pre is not None:                             # model turn that gets interrupted
            onset = start + max(0.3, len(pre) / SR - rng.uniform(0.0, 0.25))
            stop = min(onset + rng.uniform(0.16, 0.48), start + len(wav) / SR)
            wav = fade_out(wav[: int((stop - start) * SR)])
            pending_onset = onset

        placed.append((ch, int(start * SR), wav))
        cursor = max(cursor, start + len(wav) / SR)

    total = int((cursor + rng.uniform(1.0, 2.0)) * SR)
    total = -(-total // FRAME) * FRAME
    out = np.zeros((2, total), dtype=np.float32)
    for ch, s, w in placed:
        out[ch, s: s + len(w)] += w[: total - s]

    # ---- user-channel augmentation (model channel stays clean, silence stays exact zeros)
    if rng.random() < args.echo_prob:                   # speaker->mic leakage of the model voice
        d = int(rng.uniform(0.01, 0.12) * SR)
        g = 10 ** (rng.uniform(-35, -15) / 20)
        out[0, d:] += g * out[1, : total - d]
    if rng.random() < args.noise_prob:
        noise = np.random.default_rng(rng.randrange(2**32)).standard_normal(total).astype(np.float32)
        noise = np.cumsum(noise) * 0.02 + noise         # mild low-frequency tilt
        noise -= noise.mean()
        out[0] += set_rms(noise, rng.uniform(-70, -45))
    np.clip(out, -1.0, 1.0, out=out)
    return out


# =========================================================================== Mimi


class MimiCodec:
    """Frozen kyutai/mimi via transformers. Long audio is encoded in chunks with 20 s of left
    context (Mimi's encoder transformer attends 250 frames), so chunking is effectively exact."""

    def __init__(self, device: str, n_q: int = N_Q):
        from transformers import MimiModel

        self.model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
        self.device, self.n_q = device, n_q
        if self.model.config.sampling_rate != SR:
            raise RuntimeError("unexpected Mimi sample rate")

    def encode(self, wav: np.ndarray) -> np.ndarray:
        """(C, T) float32, T % FRAME == 0  ->  (F, C*n_q) uint16. Retries with shorter chunks on
        CUDA OOM (several shards share the GPU under a per-process memory cap)."""
        for chunk_frames in (750, 250, 100):
            try:
                return self._encode(wav, chunk_frames)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                log.warning("Mimi OOM with %d-frame chunks, retrying smaller", chunk_frames)
        raise RuntimeError("Mimi encode OOM even with 100-frame chunks")

    @torch.inference_mode()
    def _encode(self, wav: np.ndarray, chunk_frames: int = 750, ctx_frames: int = 250) -> np.ndarray:
        """(C, T) float32, T % FRAME == 0  ->  (F, C*n_q) uint16, channel-major."""
        C, T = wav.shape
        F_ = T // FRAME
        parts = []
        for s in range(0, F_, chunk_frames):
            a, e = max(0, s - ctx_frames), min(F_, s + chunk_frames)
            x = torch.from_numpy(wav[:, a * FRAME: e * FRAME]).to(self.device)[:, None]
            # one channel at a time: halves peak GPU memory (several shards share the GPU)
            codes = torch.cat([self.model.encode(x[c: c + 1], num_quantizers=self.n_q).audio_codes
                               for c in range(C)])                                  # (C, n_q, f)
            if codes.shape[-1] < e - a:
                raise RuntimeError(f"Mimi returned {codes.shape[-1]} frames, expected {e - a}")
            parts.append(codes[..., s - a: e - a])
        codes = torch.cat(parts, dim=-1)                                            # (C, n_q, F)
        return codes.reshape(C * self.n_q, F_).T.cpu().numpy().astype(np.uint16)

    @torch.inference_mode()
    def decode(self, codes: np.ndarray, channels: int = 2) -> np.ndarray:
        """(F, C*n_q) -> (C, T) float32."""
        c = torch.from_numpy(codes.astype(np.int64).T.reshape(channels, self.n_q, -1)).to(self.device)
        return self.model.decode(c).audio_values[:, 0].float().cpu().numpy()

    def silence_frame(self) -> np.ndarray:
        """Codes of steady-state digital silence for both channels, (2*n_q,)."""
        return self.encode(np.zeros((2, 50 * FRAME), dtype=np.float32))[25]


# =========================================================================== packing


class Packer:
    """Writes fixed (window, 24) uint16 windows to a flat .bin file.

    Episodes that fit are packed greedily into one window (each already ends with 1–2 s of
    silence); the remainder is padded with silence frames. Longer episodes are cut into
    overlapping windows (stride frames apart, last window aligned to the end)."""

    def __init__(self, path: Path, window: int, stride: int, silence: np.ndarray):
        self.f = open(path, "wb")
        self.manifest = open(path.with_name(f"manifest_{path.stem}.jsonl"), "w")
        self.window, self.stride, self.silence = window, stride, silence.astype(np.uint16)
        self.buf: list[tuple[str, np.ndarray]] = []
        self.buf_len = 0
        self.n_windows = self.real_frames = self.pad_frames = self.episodes = 0

    def add(self, ep_id: str, codes: np.ndarray):
        self.episodes += 1
        F_, W = len(codes), self.window
        if F_ > W:
            self.flush()
            starts = list(range(0, F_ - W + 1, self.stride))
            if starts[-1] != F_ - W:
                starts.append(F_ - W)
            for s in starts:
                self._write(codes[s: s + W], [{"id": ep_id, "start": s, "offset": 0, "frames": W}])
            self.real_frames += F_
            return
        if self.buf_len + F_ > W:
            self.flush()
        self.buf.append((ep_id, codes))
        self.buf_len += F_

    def flush(self):
        if not self.buf:
            return
        entries, off = [], 0
        for ep_id, c in self.buf:
            entries.append({"id": ep_id, "start": 0, "offset": off, "frames": len(c)})
            off += len(c)
        pad = self.window - off
        arr = np.concatenate([c for _, c in self.buf] + [np.tile(self.silence, (pad, 1))], axis=0)
        self._write(arr, entries)
        self.real_frames += off
        self.pad_frames += pad
        self.buf, self.buf_len = [], 0

    def _write(self, arr: np.ndarray, entries: list[dict]):
        assert arr.shape == (self.window, 2 * N_Q) and arr.dtype == np.uint16
        self.f.write(np.ascontiguousarray(arr).tobytes())
        self.manifest.write(json.dumps({"window": self.n_windows, "segments": entries}) + "\n")
        self.n_windows += 1

    def close(self) -> dict:
        self.flush()
        self.f.close()
        self.manifest.close()
        return {"windows": self.n_windows, "episodes": self.episodes,
                "real_frames": self.real_frames, "pad_frames": self.pad_frames,
                "hours_unique_audio": round(self.real_frames / 12.5 / 3600, 3)}


def load_split(out_dir: str | Path, split: str = "train") -> np.memmap:
    """Memory-map a packed split as (N, window, 24) uint16."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    W, S = meta["window"], meta["streams"]
    return np.memmap(out_dir / f"{split}.bin", dtype=np.uint16, mode="r").reshape(-1, W, S)


# =========================================================================== main


async def amain(args):
    out = Path(args.out_dir)
    episodes = load_episodes(Path(args.input), args.max_episodes)
    if args.num_shards > 1:
        episodes = episodes[args.shard::args.num_shards]
        out = out / f"shard{args.shard:02d}"
        if args.shard != 0:
            args.preview = 0
    out.mkdir(parents=True, exist_ok=True)
    log.info("loaded %d episodes -> %s", len(episodes), out)

    model_voice = Voice.parse(args.model_voice)
    if model_voice.backend == "mms":
        model_voice = Voice("mms", model_voice.name, seed=1234)        # fixed sampling = fixed voice
    if args.model_voice in args.user_voices:
        log.warning("model voice %s is also a user voice — the model may confuse who is speaking", args.model_voice)

    tts = TTS(None if args.no_cache else Path(args.cache_dir), args.concurrency, args.mms_device, args.threads)
    log.info("loading kyutai/mimi on %s", args.device)
    mimi = MimiCodec(args.device)
    silence = mimi.silence_frame()

    packers = {s: Packer(out / f"{s}.bin", args.window, args.stride, silence) for s in ("train", "val")}
    preview_dir = out / "preview"
    previews_left = args.preview
    failures = skipped_long = 0
    t0 = time.time()

    async def safe_render(ep):
        try:
            return await render_episode(ep, tts, model_voice, args)
        except Exception as e:
            log.warning("%s: render failed: %s", ep.id, e)
            return None

    chunks = [episodes[i: i + args.chunk] for i in range(0, len(episodes), args.chunk)]
    next_task = asyncio.gather(*map(safe_render, chunks[0])) if chunks else None
    for ci, chunk in enumerate(chunks):
        rendered = await next_task
        if ci + 1 < len(chunks):   # synthesize the next chunk while this one is encoded
            next_task = asyncio.gather(*map(safe_render, chunks[ci + 1]))
        for ep, wav in zip(chunk, rendered):
            if wav is None:
                failures += 1
                continue
            if not args.allow_long and wav.shape[1] // FRAME > args.window:
                skipped_long += 1      # would be split across windows: later turns lose the story start
                continue
            codes = await asyncio.to_thread(mimi.encode, wav)
            packers[split_of(ep.id, args.val_frac)].add(ep.id, codes)
            if previews_left > 0:
                previews_left -= 1
                preview_dir.mkdir(exist_ok=True)
                sf.write(preview_dir / f"{ep.id}_input.wav", wav.T, SR)
                try:   # preview only: never let it kill the shard
                    rec = await asyncio.to_thread(mimi.decode, codes)
                    sf.write(preview_dir / f"{ep.id}_mimi{N_Q}.wav", np.clip(rec.T, -1, 1), SR)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    log.warning("%s: preview decode OOM, skipped", ep.id)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()   # hand cached VRAM back so co-running shards don't overflow it
        done = min((ci + 1) * args.chunk, len(episodes))
        hours = sum(p.real_frames for p in packers.values()) / 12.5 / 3600
        log.info("%d/%d episodes | %.2f h audio | %d failed | %d skipped (> window) | %.0f s",
                 done, len(episodes), hours, failures, skipped_long, time.time() - t0)

    stats = {s: p.close() for s, p in packers.items()}
    meta = {
        "format": FORMAT,
        "dtype": "uint16",
        "window": args.window,
        "streams": 2 * N_Q,
        "shape": {s: [st["windows"], args.window, 2 * N_Q] for s, st in stats.items()},
        "layout": "per frame: user c0..c11, model c0..c11 (raw, undelayed); c0 = semantic",
        "codec": "kyutai/mimi",
        "n_q": N_Q,
        "card": CARD,
        "sample_rate": SR,
        "frame_rate": SR / FRAME,
        "silence_frame": silence.tolist(),
        "model_voice": args.model_voice,
        "user_voices": args.user_voices,
        "stride": args.stride,
        "failed_episodes": failures,
        "skipped_long_episodes": skipped_long,
        "stats": stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log.info("done: %s", json.dumps(stats))


def merge_shards(out: Path):
    """Concatenate out/shardNN/ outputs into out/ (bins, manifests, meta)."""
    shard_dirs = sorted(d for d in out.glob("shard*") if (d / "meta.json").exists())
    if not shard_dirs:
        raise SystemExit(f"no finished shards (shard*/meta.json) under {out}")
    metas = [json.loads((d / "meta.json").read_text()) for d in shard_dirs]
    for m in metas[1:]:
        if (m["window"], m["streams"], m["n_q"]) != (metas[0]["window"], metas[0]["streams"], metas[0]["n_q"]):
            raise SystemExit("shards have incompatible formats")
    meta = dict(metas[0])
    for split in ("train", "val"):
        n_win = 0
        with open(out / f"{split}.bin", "wb") as fb, open(out / f"manifest_{split}.jsonl", "w") as fm:
            for d in shard_dirs:
                with open(d / f"{split}.bin", "rb") as src:
                    shutil.copyfileobj(src, fb, 64 << 20)
                with open(d / f"manifest_{split}.jsonl") as src:
                    for line in src:
                        rec = json.loads(line)
                        rec["window"] += n_win
                        fm.write(json.dumps(rec) + "\n")
                n_win += metas[shard_dirs.index(d)]["stats"][split]["windows"]
        meta["stats"][split] = {k: sum(m["stats"][split][k] for m in metas)
                                for k in ("windows", "episodes", "real_frames", "pad_frames")}
        meta["stats"][split]["hours_unique_audio"] = round(meta["stats"][split]["real_frames"] / 12.5 / 3600, 3)
        meta["shape"][split] = [n_win, meta["window"], meta["streams"]]
    meta["failed_episodes"] = sum(m["failed_episodes"] for m in metas)
    meta["skipped_long_episodes"] = sum(m.get("skipped_long_episodes", 0) for m in metas)
    meta["merged_shards"] = [d.name for d in shard_dirs]
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"merged {len(shard_dirs)} shards into {out}: {json.dumps(meta['stats'])}")
    print(f"(shard folders can be deleted: {out}/shard*)")


def main():
    if "--merge" in sys.argv:
        p = argparse.ArgumentParser(description="merge sharded outputs")
        p.add_argument("--merge", action="store_true")
        p.add_argument("--out_dir", required=True)
        merge_shards(Path(p.parse_args().out_dir))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="episodes JSONL")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", default="tts_cache", help="TTS audio cache (makes reruns cheap; ~65 GB per 500 h)")
    p.add_argument("--no_cache", action="store_true", help="do not store synthesized audio")
    p.add_argument("--model_voice", default="piper:voices/el_GR-joy-medium.onnx")
    p.add_argument("--user_voices", nargs="+",
                   default=["piper:voices/el_GR-rapunzelina-low.onnx", "mms:ell",
                            "edge:el-GR-NestorasNeural", "edge:el-GR-AthinaNeural"],
                   help="pool sampled once per episode; each gets random rate/pitch/warp")
    p.add_argument("--rate_jitter", type=int, default=15, help="± %% speaking rate for user voices")
    p.add_argument("--pitch_jitter", type=int, default=30, help="± Hz pitch for edge user voices")
    p.add_argument("--warp_jitter", type=float, default=0.08, help="± resample warp for user voices")
    p.add_argument("--echo_prob", type=float, default=0.3, help="P(model voice leaks into user channel)")
    p.add_argument("--noise_prob", type=float, default=0.7, help="P(background noise on user channel)")
    p.add_argument("--window", type=int, default=1024, help="frames per window (= model context)")
    p.add_argument("--stride", type=int, default=512, help="window stride for episodes longer than --window")
    p.add_argument("--allow_long", action="store_true",
                   help="keep episodes longer than --window (split into overlapping windows) instead of skipping")
    p.add_argument("--val_frac", type=float, default=0.02)
    p.add_argument("--concurrency", type=int, default=8, help="parallel edge-tts requests")
    p.add_argument("--chunk", type=int, default=8, help="episodes synthesized concurrently")
    p.add_argument("--max_episodes", type=int, default=None)
    p.add_argument("--preview", type=int, default=3, help="save stereo WAVs for the first N episodes")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mms_device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="device for MMS TTS (runs with cuDNN off: its per-length plan cache leaks host RAM)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0, help="this process's shard index (see --num_shards)")
    p.add_argument("--num_shards", type=int, default=1,
                   help="split episodes across N processes; each writes out_dir/shardNN, then run --merge")
    p.add_argument("--gpu_mem_frac", type=float, default=None,
                   help="cap this process's share of GPU memory (e.g. 0.3 with 3 shards)")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU threads for this process (default: cores / num_shards)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.threads is None:
        args.threads = max(1, (os.cpu_count() or 1) // args.num_shards)
    torch.set_num_threads(args.threads)
    if args.gpu_mem_frac and torch.cuda.is_available():   # several shards share one GPU
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    if not 0 <= args.shard < args.num_shards:
        p.error("--shard must be in [0, num_shards)")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("piper", "piper_tts", "httpx", "huggingface_hub"):      # per-phoneme / per-request chatter
        logging.getLogger(noisy).setLevel(logging.ERROR)
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
