<div align="center">

# vi-asr-bench

**A reproducible evaluation harness for Vietnamese speech recognition**

**English** · [Tiếng Việt](README.vi.md)

[![License: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Test sets: 14](https://img.shields.io/badge/test%20sets-14-orange)
![Systems: 28](https://img.shields.io/badge/systems%20re--run-31-orange)

</div>

Every model is scored with one command, on the same test sets, the same 16 kHz audio and the same text normaliser. The scoring code, the suite definitions and the rules are frozen by hash, so a number in the table can be traced back to the exact code that produced it.

- **Leaderboard:** [results/tables/vi-asr-suite-v1.md](results/tables/vi-asr-suite-v1.md): 31 systems (open models and commercial APIs), offline and streaming, scored under rules version 1.2.
- **Rules:** [docs/benchmark-rules.md](docs/benchmark-rules.md) (in Vietnamese): normalisation, scoring, model classes, the streaming check and how test sets may be used.
- **Transcripts:** every system's per-utterance output is in `results/hyps/`, so the whole table can be rescored without running any model.

## Contents

- [Test suite](#test-suite)
- [How models are scored](#how-models-are-scored)
- [Quick start](#quick-start)
- [Running a model](#running-a-model)
- [Adding a model](#adding-a-model)
- [Repository layout](#repository-layout)
- [License](#license)

## Test suite

The `vi-asr` suite has 14 public test sets in 11 scoring units, in two groups.

| Group | Unit | Test set | Utterances | Licence |
|:---:|---|---|---:|---|
| A | `bud500` | [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500) | 7,500 | CC BY-NC-SA 4.0 |
| A | `cv17` | [Common Voice 17](https://huggingface.co/datasets/fsicoli/common_voice_17_0) | 1,274 | CC0 1.0 |
| A | `fleurs` | [FLEURS](https://huggingface.co/datasets/google/fleurs) | 857 | CC BY 4.0 |
| A | `gigaspeech2` | [GigaSpeech 2](https://huggingface.co/datasets/speechcolab/gigaspeech2) | 4,422 | Apache 2.0; gated, non-commercial research terms |
| A | `lsvsc` | [LSVSC](https://huggingface.co/datasets/doof-ferb/LSVSC) | 5,683 | CC BY 4.0 (as stated on the copy) |
| A | `phoaudiobook` | [PhoAudiobook](https://huggingface.co/datasets/thivux/phoaudiobook) | 383 | research and education only, no redistribution |
| A | `vimd` | [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) | 2,026 | CC BY-NC-ND 4.0 |
| A | `vivos` | [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | 760 | CC BY-NC-SA 4.0 |
| B | `vietmed` | [VietMed](https://huggingface.co/datasets/leduckhai/VietMed) (medical) | 3,437 | MIT |
| B | `domain-block` | g-group [tech](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test), [finance](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-finance-test), [education](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-edu-test), [public administration](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test) | 2,047 | CC BY-NC 4.0 |
| B | `speech-massive` | [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test) (voice-assistant commands) | 2,974 | CC BY-NC-SA 4.0 |

**Group A** is eight widely used public test sets. **Group B** is out-of-domain and domain-specific speech; the four g-group domain sets are pooled into one unit (errors summed over all four). A group score is the mean WER of its units, and is only reported when every unit has a result.

The `vi-asr-dev` suite holds the matching dev sets, for model development.

## How models are scored

- **Normalisation.** References and outputs go through the same normaliser: Unicode NFC, lower-casing, digits written out as Vietnamese words by fixed rules, every non-letter character turned into a space, unified tone-mark placement, and equivalent spoken number forms merged.
- **WER per syllable.** The unit is the syllable. A set's WER is total errors over total reference syllables. Each result is reported two ways: `full` (every utterance) and `digit_free` (only utterances whose reference has no digits).
- **Decoding.** Open models use their authors' default decoding, with no external language model. Commercial APIs are reference points.
- **Streaming check.** A model counts as streaming only if `vi_asr_bench/probe_streaming.py` shows that its output at each chunk never depends on audio that has not arrived yet. Each model is tested at the chunk size its authors released.
- **Confidence intervals.** `eval.py --compare` runs a paired bootstrap on the difference of group means (10,000 resamples, clustered by speaker or recording where the manifest has one).
- **Training overlap.** `suites/train-overlap.yaml` records, from each model's own card, which test sources it was trained on. The table marks those cells with †; the flag never changes a score.

## Quick start

```bash
git clone https://github.com/nhathoang0110/vi-asr-bench
cd vi-asr-bench
pip install -e ".[data,dev]"
pytest
```

The harness does not redistribute audio or references. Download each set from its source, at a pinned revision; audio is converted to 16 kHz mono FLAC with a `manifest.jsonl`:

```bash
export VI_ASR_BENCH_DATA=/path/to/data          # default: ./data
python scripts/download_test_sets.py --suite vi-asr
python scripts/download_test_sets.py --suite vi-asr --only fleurs vivos
```

Four sets are gated on Hugging Face (Bud500, GigaSpeech 2, PhoAudiobook, Speech-MASSIVE test): accept the terms on each dataset page, then log in with `hf auth login`.

Rescore the published transcripts (needs the downloaded references):

```bash
python eval.py --suite vi-asr --rescore-only                  # the full table
python eval.py --suite vi-asr --compare model-a model-b       # paired bootstrap CI
python check_win_rule.py --model <model-id>                   # the class rule of docs/benchmark-rules.md
```

PhoAudiobook's licence forbids redistributing its text, so for that set only per-utterance error counts are published, in `results/errors/`. The table can still be rebuilt from them.

## Running a model

Each model has an adapter in `vi_asr_bench/adapters/` and its own Python environment, installed from a hash-pinned lock file in `envs/`:

```bash
scripts/setup_adapter_env.sh phowhisper
scripts/run_model.sh phowhisper-large --suite vi-asr
python eval.py --model phowhisper-large --suite vi-asr --rescore-only
```

An interrupted run resumes where it stopped: utterances that already have output are skipped.

> [!NOTE]
> `scripts/setup_adapter_env.sh` needs [uv](https://docs.astral.sh/uv/). The lock files target Linux x86_64 (manylinux_2_28), Python 3.12 and CUDA 12.6. On other platforms, install the harness and the model's own package in a fresh environment.

### Eliana-ASR

```bash
scripts/setup_adapter_env.sh eliana
scripts/run_model.sh eliana-asr-2.0-vi --suite vi-asr --mode offline
scripts/run_model.sh eliana-asr-2.0-vi --suite vi-asr --mode streaming-0.48
```

Replace `eliana-asr-2.0-vi` with `eliana-asr-1.0-vi` for the first release.

The adapter `vi_asr_bench/adapters/eliana.py` loads the [`eliana-asr`](https://pypi.org/project/eliana-asr/) package (2.0.0, which reads both releases) and the released weights at a pinned Hugging Face revision; it is the public way to reproduce Eliana's rows. The published Eliana results were scored from the exported checkpoint that the released `model.safetensors` re-packs losslessly (every tensor compared), with the same 28-second long-audio split and the same 0.48-second chunk mask. The full suite has not yet been re-run through the public adapter.

Test-set log (rules, section 11): Eliana's test sets were scored exactly once.

| Date | Modes | Checkpoint | Reason |
|---|---|---|---|
| 2026-12-02 | offline, streaming-0.48 | Eliana-ASR-1.0-vi: the exported checkpoint that the released `model.safetensors` re-packs losslessly | scoring the release, after the configuration and checkpoint were chosen on the dev suite |
| 2026-12-14 | offline, streaming-0.48 | Eliana-ASR-2.0-vi: the exported checkpoint that the released `model.safetensors` re-packs losslessly, with the blank penalty in its `config.json` | scoring the release, after the configuration, checkpoint and blank penalty were chosen on the dev suite |

## Adding a model

1. Subclass `vi_asr_bench.adapters.base.Adapter` and implement one method:
   `transcribe_waveforms(waveforms, sample_rate=16000, streaming_chunk_s=None) -> list[str]`.
   Set `param_count`, and `supports_streaming = True` if the model has an official streaming mode.
2. Register the model in `vi_asr_bench/adapters/__init__.py`, add `envs/<name>.in` and generate its lock file (the command is at the top of `scripts/setup_adapter_env.sh`).
3. For a streaming model, run the standard streaming check before scoring the suite:
   `scripts/run_model.sh --probe <model-id> --chunk 0.48`.

The normaliser, scoring, suite definitions and rules text are pinned by hash in `suites/FROZEN.sha256` (check with `python scripts/compute_frozen_hash.py --check`). Adding a model must not change these files.

## Repository layout

```text
eval.py                     run and/or score a suite
check_win_rule.py           check the class rule for one model
docs/benchmark-rules.md     the rules (Vietnamese)
suites/                     suite definitions, class membership, training-overlap flags, frozen hashes
vi_asr_bench/               normaliser, scoring, streaming probe, adapters
envs/                       per-adapter dependency specs and hash-pinned lock files
scripts/                    data download, adapter environments, table building
results/hyps/               per-utterance transcripts of every system
results/errors/             per-utterance error counts (PhoAudiobook)
results/streaming-probe/    streaming check results
results/tables/             the leaderboard
```

## License

The harness code is released under the [Apache License 2.0](LICENSE). It covers the code only: audio and references of each test set remain under that dataset's own licence, and the harness does not redistribute them. Model outputs in `results/` are published for evaluation and research.
