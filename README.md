# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring

**Last modified:** 2026-12-22

This repository contains the code of the paper and the data used by its figures, tables and text. ESG-SC is a semantic communication system for MLLM-based wildfire monitoring. A dual-light UAV observes a wildfire with an RGB camera and a radiometric thermal camera, and a multimodal large language model (MLLM) at the ground control station (GCS) answers the questions of the operators. The UAV sends two kinds of semantics. A compact radiometric semantic description (RSD) carries the thermal evidence explicitly, and deep joint source-channel coding (JSCC) carries the RGB image as implicit semantics. In ESG-SC, the RSD that both ends hold also guides the JSCC of the RGB image:

- **STP**, the shared thermal prior, rasterizes the decoded RSD into the same prior map at the UAV and at the GCS (Sec. III-B, (13)-(17));
- **PGA**, the prior-guided allocation, assigns the nested latent channels by a weighted reverse water-filling without any mask (Sec. III-C, (20), Proposition 1);
- **PCC**, the prior-conditioned codec, conditions a lightweight UAV encoder and a large GCS decoder on the shared side information (Sec. III-D, (21));
- **AD**, the asymmetric distillation, trains the lightweight encoder from the ESG-SC teacher in two stages (Sec. III-E, (22)-(26)).

## Contents

| Path | Content |
| --- | --- |
| `esgsc/prior.py` | STP prior map from the decoded RSD, (13)-(17), and random prior maps for training images without radiometric data |
| `esgsc/alloc.py` | PGA (20) with bisection on the shift and deterministic integer rounding (Sec. III-C-3); uniform, three-level and random allocations |
| `esgsc/model.py` | ESG-SC teacher (SwinJSCC-base with nested channels and the modulation (21)), lightweight UAV encoder of ESG-SC, channel mask, AWGN transmission |
| `esgsc/vision.py` | Frozen vision encoder of Qwen2.5-VL-7B and the prior-weighted perceptual loss (23) |
| `esgsc/data.py` | Training crops of the training fold and DIV2K with their prior maps |
| `esgsc/swinjscc.py`, `esgsc/deepjscc.py` | Baselines SwinJSCC / SwinJSCC-FT (wrapper of the official code) and DeepJSCC |
| `esgsc/digital.py`, `esgsc/webp.py` | Digital baseline: WebP at the highest-rate 5G NR MCS that the SNR supports |
| `esgsc/fading.py` | Per-symbol Rician / Rayleigh fading with 4-branch MRC and unit-gain normalization (Table III) |
| `esgsc/a2g.py` | A2G channel and MCS table of the link-level evaluation (Sec. II-B, Fig. 4) |
| `esgsc/protocol.py` | Evaluation protocol: noise and fading seeds, conditioning SNR, prior shifts, thermal ROI |
| `esgsc/stats.py` | Question groups and the fold-stratified frame bootstrap |
| `esgsc/rsd/` | RSD extraction, quantization and rendering, hotspot detection, dataset loaders, multiple-choice scoring of the MLLM (explicit branch of the companion RSD paper) |
| `esgsc/shim/timm/` | The three timm helpers that the official SwinJSCC code imports |
| `scripts/build_index.py`, `scripts/prepare_data.py` | Frame index of the 738 frames, prior maps, raw-frame copies |
| `scripts/train_teacher.py` | ESG-SC teacher, loss (24); `--no_thermal_prior` gives the w/o STP teacher |
| `scripts/train_student.py` | AD stages 1 and 2, losses (25) and (26); `--no_distill` gives No distillation |
| `scripts/train_baseline.py` | SwinJSCC-FT fine-tuning and DeepJSCC training |
| `scripts/evaluate.py` | Per-frame evaluation of every scheme: AWGN SNR and CBR sweeps, SNR offsets, prior shifts, fading, PSNR metrics and MLLM answers |
| `scripts/digital_accuracy.py` | Per-frame Digital accuracy, interpolated from measured WebP accuracies (Fig. 3(a), (b), Table I) |
| `scripts/summarize_curves.py` | Accuracy curves with 95% bands (Fig. 3(a), (b), Table I) |
| `scripts/link_eval.py` | Expected visual accuracy versus distance over the A2G link and the 55% ranges (Fig. 4, Table I) |
| `scripts/summarize_comparisons.py` | Prior-region PSNR (Fig. 3(c)), seeds and folds (Table III), CBR comparison |
| `scripts/summarize_ablations.py` | STP and PGA gains (Fig. 6), AD ablation (Table II), Fig. 5 numbers |
| `scripts/summarize_robustness.py` | SNR offsets and prior shifts (Fig. 7), fading (Table III), reference numbers |
| `scripts/complexity.py` | Parameters, FLOPs and latency (Table IV) |
| `run/` | All steps of the paper in order (`00_setup.sh` to `05_summarize.sh`) and `paper.sh` |
| `paper_tools/paper_numbers.py` | Prints every table entry and result number of the paper from `paper_results/` |
| `paper_tools/figures.py` | Redraws Figs. 3, 4, 6 and 7 from `paper_results/` |
| `paper_results/` | The data used by the figures, tables and text of the paper (not all evaluated points), described below |
| `configs/` | Question gate of each MLLM and fold, accuracy without the image, and the measured WebP accuracy profile (companion RSD paper) |
| `tests/` | Unit tests of the allocation, the protocol, the prior and the link constants |

## Installation

Python 3.10 or later with a CUDA GPU for training and evaluation (`paper_tools/` and `tests/` run on a CPU).

```bash
pip install -r requirements.txt
bash run/00_setup.sh
```

`run/00_setup.sh` clones the official SwinJSCC code, which is not included here, at the commit used in the paper (`a6d0e6d` of https://github.com/semcomm/SwinJSCC) into `third_party/SwinJSCC` and moves the attention mask of `net/encoder.py` to the device of the model (two lines, needed for CPU runs). Download the pretrained `SwinJSCC_w/_SAandRA` model for high-resolution images (AWGN, PSNR) from the link in the SwinJSCC README and save it as `checkpoints/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model`. The locations can be changed with `SWINJSCC_DIR` and `SWINJSCC_CKPT`.

## Data

| Variable | Content |
| --- | --- |
| `FLAME3_DIR` | Computer-vision subset of FLAME 3 (Sycan Marsh): folders `Fire` and `No Fire`, each with `RGB/Corrected FOV`, `RGB/Raw` and `Thermal/Celsius TIFF` |
| `WFVQA_DIR` | WildFireVQA question files (Hugging Face dataset `mobiiin/WildFire_VQA`): `*vqa_response_<unit>_*.json` for `Sycan_2A_FIRE`, `Sycan_2D_FIRE` and `Sycan_2D_NoFIRE` |
| `ESG_DATA` | Working directory (default `./data`): `index.json`, `priors.npz`, `raw_ds/` |
| `ESG_DIV2K` | DIV2K root with `DIV2K_train_HR/*.png` (default `$ESG_DATA/DIV2K`) |

The MLLMs `Qwen/Qwen2.5-VL-7B-Instruct` and `Qwen/Qwen3-VL-8B-Instruct` are loaded from the Hugging Face Hub. The frames are split by burn unit, and the frames of one unit are always evaluated with the models trained on the other unit (fold 1: 316 test frames, fold 2: 422 test frames).

## Reproducing the paper

All commands run from the repository root.

```bash
bash run/01_prepare_data.sh                    # index, prior maps
bash run/02_train_esg_sc.sh                    # ESG-SC teacher and AD stages, seeds A and B, w/o STP
bash run/03_train_original_and_baselines.sh    # earlier training run, No distillation, SwinJSCC-FT, DeepJSCC
bash run/04_evaluate.sh                        # per-frame rows in results/eval/
WEBP_RECORDS=... bash run/05_summarize.sh      # results/paper_results/*.json and Table IV
python paper_tools/figures.py --data results/paper_results   # Figs. 3, 4, 6 and 7 from the new results
```

The training settings are 15,000 iterations for the teacher, 12,000 and 4,000 iterations for the two AD stages, batch size 32, bf16 autocast (fp32 for the No distillation variant), and the SNRs from -12 to 15 dB and eight average rates from 16 to 192 of Sec. IV-A. The evaluation uses kappa = 16, w0 = 0.1 and c_min = 8. Seed A uses the training seeds 0 (teacher) and 1 (student), seed B uses 1 and 2. Figs. 3 and 4, Tables I and IV, and the seed and fold rows of Table III use the models of seed A (seed B for its seed-B row), Fig. 6(a) uses both seeds, and Table II, Fig. 5, Fig. 6(b), Fig. 7 and the fading rows of Table III use the models of the earlier training run of Sec. IV-A (`run/03_train_original_and_baselines.sh`, whose tags contain `original`). The baselines SwinJSCC-FT and DeepJSCC are trained once per fold.

`scripts/evaluate.py` uses the same channel noise for every scheme at a given frame and operating point (`esgsc/protocol.py`), so all gains are paired per frame. Intervals are 95% percentile intervals of 10,000 frame-bootstrap resamples within each held-out fold.

The Digital accuracy of Figs. 3 and 4 and Table I is read from the per-frame accuracy of WebP-coded frames measured by the RSD pipeline of the companion paper at budgets from 2 to 256 kbit, interpolated in log rate at the bits of the selected MCS (`scripts/digital_accuracy.py` documents the record format, `WEBP_RECORDS` points to them). Over the A2G link, `scripts/link_eval.py` interpolates the frame means of the same measurements (`configs/webp_accuracy_profile.json`) for Digital and the Capacity bound. The Digital reconstructions of Fig. 5 come from a direct WebP transmission (`scripts/evaluate.py --codec digital`).

To print the numbers and redraw the figures of the paper from the released data only:

```bash
bash run/paper.sh            # or: python paper_tools/paper_numbers.py; python paper_tools/figures.py
pytest tests
```

The figures are written to `results/figures/` as PDF and 600-dpi EPS panels. Fig. 5 shows dataset frames and reconstructions; its PSNR values are in `paper_results/qualitative_examples.json`, and `run/04_evaluate.sh` saves its reconstructions (`--save_recon`).

## Result data

`paper_results/` holds the data used by the figures, tables and text of the paper, and the first distance beyond the 16 km axis of Fig. 4, which is needed to draw the curves and to interpolate the ranges. It is not the full set of evaluated points: operating points, metrics and intervals that the paper does not report are not included. The scripts of `run/` compute some further points, because Fig. 4 interpolates down to -21 dB and several intervals share one bootstrap generator, and the summary scripts write only the values that the paper uses, except for `awgn_means.json` (input of `link_eval.py`) and the raw output of `complexity.py`.

| File | Paper item | Produced by |
| --- | --- | --- |
| `awgn_curves.json` | Fig. 3(a), (b), Table I (Qwen2.5-VL-7B), Table IV (accuracy), Sec. IV-B-1 | `summarize_curves.py`, `summarize_comparisons.py` |
| `prior_psnr.json` | Fig. 3(c) | `summarize_comparisons.py` |
| `link_curves.json` | Fig. 4, ranges of Table I | `link_eval.py` |
| `qwen3_accuracy.json` | Table I (Qwen3-VL-8B) | `summarize_curves.py` |
| `qualitative_examples.json` | Fig. 5 | `summarize_ablations.py` |
| `stp_gain.json` | Fig. 6(a) | `summarize_ablations.py` |
| `pga_gain.json` | Fig. 6(b) | `summarize_ablations.py` |
| `distillation_ablation.json` | Table II | `summarize_ablations.py` |
| `snr_offset.json` | Fig. 7(a) | `summarize_robustness.py` |
| `prior_shift.json` | Fig. 7(b) | `summarize_robustness.py` |
| `robustness_table.json` | Table III | `summarize_comparisons.py`, `summarize_robustness.py` |
| `complexity.json` | Table IV, Sec. III-F | `complexity.py` |
| `reference_numbers.json` | Sec. I (footnote) | `summarize_robustness.py` |

Scheme keys: `digital` (Digital), `capacity_bound` (Capacity bound), `deepjscc` (DeepJSCC), `swinjscc` (SwinJSCC), `swinjscc_ft` (SwinJSCC-FT), `esg_sc_teacher` (ESG-SC teacher), `esg_sc` (ESG-SC). In `qwen3_accuracy.json`, ESG-SC and its teacher are given as table rows, of which the -12 dB columns are kept as recorded, rounded to 0.1.

## License

MIT, see `LICENSE`. The official SwinJSCC code and the datasets are not part of this repository and keep their own terms.
