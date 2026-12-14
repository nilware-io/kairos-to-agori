# canvas6: English ear for the Υ6Φ mind, frozen Greek cortex

## What canvas5 showed (runs/canvas5_r2, streaming check with canvas/canvas5_stream.py)

- **Perception is not usable online.** Greedy CTC is blank on ~100% of frames. With a blank penalty of 4,
  the decoded symbols are just the most frequent tokens (a0 i0, space). CTC val is ~2.9.
- **The cortex lost its voice.** canvas3 at sampling defaults speaks on 17–29% of frames. canvas5 speaks on 0%:
  mean gate 0.003 with the mind's readout, 0.07 with the readout zeroed. Training the cortex together with the
  mind on 58 dialogs pulled it towards silence.
- **Decision:** canvas5 is not ported to the browser.

## canvas6

| piece | from | trains in stage |
|---|---|---|
| auditory cortex (canvas3 encoders, temporal, canvas, depth) | canvas3_r2 | never (frozen) |
| perception (per channel) + Greek CTC heads | canvas5 | A, B |
| perception ARPAbet head (Υ6Φ units, 143, blank = `<pad>`) | new | A |
| adapter (Greek + ARPAbet posteriors + perception state → trunk) | canvas5 + zero ARPAbet columns | A, B |
| trunk (Υ6Φ akroatis, 10×384) | Υ6Φ via canvas5 | A (lr ×0.05), B |
| readout, thought canvases, to_cortex | new | B |

**Stage A**: English on LibriSpeech train-clean-100, about 100 h (`canvas/train_perc6.py`).
- Data: `data_v6_libri`, made by `canvas/prep_v6.py`. Polyphase Mimi at rate 2, MFA phone events.
- Both channels' perception hear the same utterance: channel 0 through enc_user, channel 1 through enc_self.
- CTC is computed on Υ6Φ units.
- **Ear only**: the trunk gets `<spn>` ids and adapter(cortex features at the event's end frame) as input,
  and must predict the next unit with its own pretrained LM head. The adapter therefore has to carry the
  unit's identity in the trunk's language.
- Metrics: greedy PER per channel, plus the ear-only next-unit CE and accuracy.

**Stage B**: Greek dialogs, `train_canvas4.py --arch canvas6 --mind_init runs/canvas6_A/ckpt_best.pt --freeze_cortex 1`.
- The cortex is exactly canvas3, so the voice cannot get worse. The mind only adds through `to_cortex`.

**Browser gate**: port to WebGPU only once `canvas5_stream.py` on val dialogs shows all three of:
- (a) a decoded-symbol rate near the true rate of ~15/s, with a sensible PER;
- (b) speaking fraction ≈ canvas3's;
- (c) non-trivial thoughts.

## Separate pretraining of the two symbol paths before composition (2026-12-13)

The two paths are pretrained separately, then composed.

**Encoder** (audio → symbols, perception):
- E1: English. LibriSpeech-100 with Υ6Φ units, plus "ear only" adapter→trunk (`train_perc6.py`, stage A).
- E2: Greek. FLEURS el_gr (real voices) plus all cached TTS clips (child voice and adult voices).
  - MMS-aligned phones and letters, in `data_v6_greek_enc`.
  - CTC on our tokens for both channels' encoders, continuing from E1.

**Decoder** (symbols → speech, `train_dec6.py`):
- The canvas3 cortex stays frozen. The trunk, readout and `to_cortex` learn to make it say its intended symbols.
- Intent = thought events (ch 2) at t0 − lead, as in canvas4/5. Heard events are left out.
- Data: the child voice (VoxCPM) saying single lines of the generated dialogs, packed into windows, in `data_v6_greek_dec`.
- Metric: c0 cross-entropy with the mind minus c0 with the mind zeroed, on the same windows. Later: Whisper on the free-running output vs the intended text.

**Composition** (stage B): perception from E2, trunk + readout + to_cortex from D. The dialogs then train the thought canvases (what to say and when) and the adapter that joins them.

## After r6: the cortex learns the mind's outflows (decision 2026-12-14)

- **r6:** cortex frozen; measure how much of the mind's intent reaches the voice (Whisper on the output vs the
  intended phones; the outflow reader on self). Deploy to the browser if it passes the gate.
- **r6b** (after the r6 deploy): LoRA on the cortex (canvas denoiser, depth transformer, gate; encoders frozen so the
  ear does not move), low lr, canvas3-data replay, guards: speaking fraction near canvas3, Whisper CER, response
  latency; stop and keep the previous checkpoint if the speaking fraction drops.
- **r7** (after the r6 deploy): full joint training of cortex and mind, with more data and a stable mind.

## Text stage before stage B (2026-12-14, `canvas/train_text6.py`)

- **Diagnosis:** the mind learns its language only from ~1 h of unique synthetic dialogue audio and overfits after
  ~500 stage-B steps. Hypothesis: it has no text prior.
- **Test:** pretrain the trunk, readout (`r_*`), thought canvases (`t_*`, `m_tok`) and `new_*` on Greek text, then
  run stage B with `--mind_init_text <ckpt>` (loaded after `--mind_init`, keys `trunk.,new_,m_,r_,t_`).
- **How text enters:** through the same event stream as stage B. Each line gets synthetic letter times (log-normal,
  fitted on the MMS alignments of `data_v4_align_r3`), `align_v4.line_events` makes the letter / phone / punctuation
  events, the render timeline places the lines, and `silence.cdots` adds the άνω τελεία. Then
  `EventWindows.batch` builds the batches unchanged. Only the adapter term (the ear) is absent, and the cortex is
  not run (`Canvas4Model.text_forward`, which shares `thought_loss` with stage B).
- **Data:** v2_daily without the kept ids, the poc1 TinyStories-gr dialogues (`episodes.jsonl`), and TinyStories-gr
  stories (`episodes.stories.jsonl`, the first 100k by default). Val = the stage-B dialogues as text
  (v2_daily_kept + child_episodes + story_episodes), held out.
