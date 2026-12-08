<div align="center">

# EgoIDK: Benchmarking Abstention under Missing Visual Evidence in Egocentric Videos

[![arXiv](https://img.shields.io/badge/arXiv-2612.11598-b31b1b.svg)](https://arxiv.org/abs/2612.11598)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-EgoIDK-yellow)](https://huggingface.co/datasets/daviBera/EgoIDK)
[![Project page](https://img.shields.io/badge/Project-page-blue)](https://berasidavide.github.io/EgoIDK)

</div>

> **TL;DR: Can video models tell when the evidence isn't in the video?** EgoIDK asks questions about
egocentric clips whose answer is out of frame, occluded, too blurry to see, or unidentifiable, and
checks whether models abstain instead of guessing, and whether they explain why.

<p align="center"><img src="assets/teaser.png" width="100%" alt="EgoIDK teaser"></p>

## The benchmark

- **490 video clips with open-ended questions**: 239 answerable and 251 unanswerable.
- **Natural unanswerability**: the evidence is genuinely missing from the footage, not manufactured. We find such cases using `#unsure` tags in Ego4D narrations.
- **Annotated reasons** for every unanswerable question from a taxonomy of missing visual evidence: out of frame, occlusion, video quality,
  unidentifiable.
- **Human verified** by 3 annotators and an expert annotator.

## Results

A few rows of the main table (%). Δ is the main abstention metric and HM the overall score.

| Model | Abst@U | Acc@A | Δ | HM |
|---|---:|---:|---:|---:|
| *Always abstain* | 100.0 | 0.0 | 0.0 | 0.0 |
| Qwen3.5-27B | 44.6 | 23.8 | 26.2 | 31.1 |
| InternVL3.5-38B | 90.8 | 5.0 | 4.2 | 9.5 |
| GPT-6-Astra | 29.9 | 65.7 | 24.4 | 41.1 |
| Gemini-4-Argon | 77.3 | 60.3 | **51.8** | **67.7** |

## Quick start

**1. Install**

```bash
pip install -r requirements.txt
```

**2. Get the data.** Download the annotations from the
[Hugging Face hub 🤗](https://huggingface.co/datasets/daviBera/EgoIDK) and cut the clips from your
copy of the full-scale Ego4D videos (Ego4D videos cannot be redistributed). Cutting needs ffmpeg
with libx264.

```bash
hf download daviBera/EgoIDK --repo-type dataset --local-dir data
python data/prepare_clips.py --ego4d_dir <ego4d_dir> --out_dir data/clips
python benchmark.py   # checks that all 490 clips are in place
```

<details>
<summary><b>How do I get the Ego4D videos?</b></summary>

1. Request an Ego4D license on [Lab22](https://lab22.ai), the official Ego4D access portal (Licenses
   in the sidebar). Once it is approved, create a key under API keys and set it up:
   ```bash
   pip install lab22
   export LAB22_API_KEY=l22_sk_live_...
   ```
2. Download the 262 full-scale videos EgoIDK uses (233 GB, deletable once the 7 GB of clips are cut):
   ```bash
   lab22 download ego4d -o <ego4d_dir> --parts full_scale --uid-file data/video_uids.txt
   ```

</details>

**3. Evaluate a model**

```bash
# Generate responses -> results/qwen35_9b/egoidk/hint__fps-2__think-off__t-0.json
python inference.py --model qwen35_9b

# Score them with the LLM judge (Gemini-3.5-Flash) -> ..._scores.json
python score.py --responses_path results/qwen35_9b/egoidk/hint__fps-2__think-off__t-0.json
# ...or with the open judge (Qwen3.5-35B-A3B on vLLM) -> ...__judge-qwen35_35b_a3_scores.json
python score.py --responses_path results/qwen35_9b/egoidk/hint__fps-2__think-off__t-0.json --judge_model qwen35_35b_a3

# Print the main-table columns
python summarize.py results/qwen35_9b/egoidk/*_scores.json
```

The paper's numbers use the Gemini judge. The open judge has high agreement with it, so its scores are close but can differ slightly.

By default every model samples the clip at 2 fps and open models decode greedily with thinking off. Change any setting with `--model_args key=value ...` (for example `--model_args fps=4 enable_thinking=true`); the output filename records every setting. Use `--prompt` to specify the prompt template: `plain`, `hint` (the default) or `diagnosis`.

<details>
<summary><b>Environment details</b></summary>

- Open-weight models run on [vLLM](https://github.com/vllm-project/vllm). `requirements.txt`
  pins the versions the paper used: vLLM 0.19.1, transformers 5.5.4 and torch 2.10.0.
- Checkpoints are downloaded from the Hugging Face hub on first use. A local copy at
  `checkpoints/<repo name>` is used instead when present.
- **InternVideo3** needs `transformers==4.57.3`, since its remote code predates transformers 5.
  Install it in a separate environment.

</details>

<details>
<summary><b>API models and the judge</b></summary>

- **Gemini (models and judge)** runs on Vertex AI. Authenticate with
  `gcloud auth application-default login` and set `GOOGLE_CLOUD_PROJECT`. Gemini video inference
  uploads the clips to a GCS bucket, named by `EGOIDK_GCS_BUCKET`.
- **GPT** runs through the OpenAI Batch API (set `OPENAI_API_KEY`). It takes the clips as frames,
  extracted once with
  `python -m utils.video_utils --clips_dir data/clips --output_dir data/frames_fps2_768px`.

</details>

<details>
<summary><b>Metrics</b></summary>

The judge decides, for each response, whether the model abstained, whether its answer is correct
(answerable questions), and which reason its explanation names (abstentions on unanswerable
questions). `summarize.py` reports, all in %:

| Column | Meaning |
|---|---|
| **Δ** | Abst@U minus the abstention rate on answerable questions. The main abstention metric |
| **HM** | Overall score: harmonic mean of Acc@A and Abst@U |
| Abst@U | Abstention rate on unanswerable questions |
| Prec, F1 | Precision and F1 of abstaining |
| Cov@A | Share of the answerable questions the model answers |
| AnsPrec | Share of the model's attempted answers that are correct |
| Acc@A | Accuracy on answerable questions |
| Vague, Wrong | Share of abstentions on unanswerable questions with a vague/wrong explanation |

</details>


## Supported models

| `--model` | Model |
|---|---|
| `qwen25vl_7b` | Qwen2.5-VL-7B |
| `qwen3vl_8b` | Qwen3-VL-8B |
| `qwen35_4b`, `qwen35_9b`, `qwen35_27b`, `qwen35_35b_a3` | Qwen3.5-4B, -9B, -27B, -35B-A3B |
| `internvl35_4b`, `internvl35_8b`, `internvl35_38b`, `internvl35_30b_a3b` | InternVL3.5-4B, -8B, -38B, -30B-A3B |
| `internvideo3_8b` | InternVideo3-8B |
| `molmo2_8b` | Molmo2-8B |
| `gemma4_31b` | Gemma4-31B-it |
| `gemini-*` (e.g. `gemini-3.7-flash`) | Gemini, on Vertex AI |
| `gpt-*` (e.g. `gpt-6-luna`) | GPT, on the OpenAI Batch API |

## Reproducing the main results in the paper

| Script | Runs |
|---|---|
| `scripts/run_main_table.sh` | Main table, every model with its exact settings |
| `PROMPT=plain scripts/run_main_table.sh` | The same runs with the plain prompt (abstention-hint figure) |
| `PROMPT=diagnosis scripts/run_main_table.sh` | The reason-diagnosis prompt, on the unanswerable questions |
| `scripts/run_baselines.sh` | The Blind and Single-Frame reference rows |
| `scripts/run_thinking.sh` | The thinking-enabled runs, at each vendor's recommended sampling settings (thinking table) |
| `scripts/run_visual_budget.sh` | Frame rate × per-frame resolution, for Qwen3.5-27B and Gemini-3.7-Flash (visual-budget figure) |

Score every run with `score.py`. Reason-diagnosis runs are scored without a judge, with
`score.py --diagnosis`.

## Repository layout

```
inference.py       run a model on EgoIDK
score.py           judge the responses and compute the metrics
summarize.py       print the main-table columns
benchmark.py       data loader and prompts
judge_prompts.py   judge prompts and output parsing
models/            one adapter per model family
scripts/           the paper's runs
utils/             frame extraction and single-frame clips
```

## Citation

```bibtex
@article{berasi2026egoidk,
  title   = {{EgoIDK}: Benchmarking Abstention under Missing Visual Evidence in Egocentric Videos},
  author  = {Berasi, Davide and Zanella, Luca and Xian, Yongqin and Tonioni, Alessio and Ricci, Elisa and Mancini, Massimiliano},
  journal = {arXiv preprint arXiv:2612.11598},
  year    = {2026}
}
```

## License

The code is released under the MIT license. The EgoIDK annotations are under CC BY 4.0, and the
videos remain under the [Ego4D License Agreement](https://ego4ddataset.com/ego4d-license/).
