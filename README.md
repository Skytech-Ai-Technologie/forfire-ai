# ForFire AI: D-Fire + Unsloth + Qwen3-VL

Research prototype. It fine-tunes a small vision-language model to describe fire
and smoke scenes as structured JSON, and evaluates the result on held-out data.
It is **not** a certified life-safety system. Every model output is a prediction
that requires human verification.

Works fully offline. Nothing is downloaded at any step.

## Start here: the double-click files

Run them in this order, in `the repository root`. Each opens a window; leave the
window open and the PC awake until it says `All steps finished.` Every step
saves its progress, so double-clicking the same file again after any
interruption continues where it stopped.

| File | What it does | Graphics card | Time |
|---|---|---|---|
| `01_MAIN_experiments.cmd` | Evaluate the trained and the base model on the test set, compare them, build the report | Yes | about 8 hours in total |
| `02_EXTRA_experiments.cmd` | Decoding check, repeat seed, 512-pixel images, folder-split training, vision LoRA | Yes | about 16 hours |
| `03_EVERYTHING_in_order.cmd` | All of the above plus the YOLO baseline | Yes | about 25 hours |
| `04_YOLO_baseline.cmd` | YOLO detector baseline only (completed 16 Dec 2026) | Yes | about 4 hours |
| `05_CHECK_STATUS.cmd` | Show what is done and what is left; starts nothing | No | seconds |
| `06_BUILD_report.cmd` | Rebuild tables, figures and `outputs\report\summary.md` | No | about a minute |
| `07_RUN_tests.cmd` | Run the automatic code tests | No | seconds |
| `08_TEST_one_image.cmd` | Analyse one image (drag it onto the icon) | Yes | about a minute |
| `09_OPEN_dashboard.cmd` | Open the dashboard in the browser | No | while open |
| `10_BACKUP_results.cmd` | Copy results and models to `D:\ForFire_backup_<date>` | No | a minute |
| `11_STOP_all_work.cmd` | Stop everything (only if a window is stuck) | No | seconds |

`resume.cmd` is the same as `01_MAIN_experiments.cmd`.

Rules: never run two of these at the same time (they refuse to), and keep the
laptop plugged in with sleep set to Never while work runs.

## Reviewer-fix experiments (v2)

These address the six weaknesses a reviewer would attack. Every file is offline
and resumable in the same way as the v1 files: finished steps are skipped,
training continues from its last checkpoint, evaluation skips images already
saved, and a window can simply be closed and double-clicked again. The v2
runner uses `outputs/pipeline_state_v2.json` and the same lock file as v1, so
the two runners still cannot run at the same time.

| File | Fix | What it does | Graphics card | Time |
|---|---|---|---|---|
| `v2_01_RUN_ALL_fixes.cmd` | A-F | Run or resume every fix below in order, then rebuild the report and the paper | Yes | about 10 GPU-hours |
| `v2_02_STATUS.cmd` | - | Show what is done and what is left; starts nothing | No | seconds |
| `v2_10_FIX_A_valid_only.cmd` | A | Schema-valid rate and accuracy among valid outputs, paired valid-only comparison against base | No | seconds |
| `v2_20_FIX_B_vision_seeds.cmd` | B | Train and evaluate two extra seeds (1234, 2025) of the vision+language model, summarise seed variance | Yes | about 5 GPU-hours |
| `v2_30_FIX_C_single_protocol.cmd` | C | Evaluate the vision+language model one image at a time on the full test set (same protocol as base) | Yes | about 5 GPU-hours |
| `v2_40_FIX_D_training_time.cmd` | D | Repeat the language-only training run to time it, refresh the timing audit | Yes | about 20-110 minutes |
| `v2_50_FIX_E_yolo_tuning.cmd` | E | Tune the YOLO scene confidence threshold on validation, evaluate test once, compare with the model | Yes | about 10 minutes |
| `v2_60_FIX_F_audit_sheet.cmd` | F | Export 60 random test images and 40 model errors with contact sheets for human annotation | No | seconds |
| `v2_61_FIX_F_eval_external_set.cmd` | F | Evaluate the model on your own external / hard-negative images | Yes | depends on set size |
| `v2_90_REBUILD_report_and_paper.cmd` | - | Rebuild reports, v2 report, numbers, figures, PDF and DOCX | No | about 2 minutes |

Fix A has already been run; its results are in the manuscript (Table 5 and the
new subsection "Format compliance and valid-only comparison"). The other fixes
are implemented and waiting for their cmd file to be double-clicked. The paper
updates itself automatically: each result enters `paper/numbers.tex` only when
its result file exists, and the text switches to the new numbers on the next
rebuild.

Fix F needs two things from you before it can produce results:

- **Audit sheet:** double-click `v2_60_FIX_F_audit_sheet.cmd`, open
  `outputs/audit/audit_template.csv`, and fill the `audit_verdict` and
  `audit_notes` columns while looking at `outputs/audit/sheet_XX.png`.
- **External set:** put images in `data/external/images/` and a CSV at
  `data/external/labels.csv` with columns `image,scene_label`
  (`scene_label` is one of `fire_only`, `smoke_only`, `fire_and_smoke`,
  `neither`; fog, steam, dust and sunset hard negatives are `neither`), then
  double-click `v2_61_FIX_F_eval_external_set.cmd`.

The combined v2 report is `outputs/report/v2_fixes_report.md`, built by
`scripts/build_v2_report.py`; it says which cmd file produces each section
that is not run yet.

## What each experiment answers

| Run | Question |
|---|---|
| `full_e1_native_r8` vs `base` | Does fine-tuning beat the zero-shot model? |
| decoding stability | How much do answers change with the generation setting? |
| `full_e1_native_r8_seed2` | How much does the result move between training runs? |
| `full_e1_r512` | What does shrinking images to 512 pixels cost? |
| `full_e1_foldersplit` | How much do leaked cameras inflate test scores? |
| `full_e1_visionlora` | Does adapting the vision tower help? |
| `yolo26n_dfire` | How does a conventional detector compare? |

## Where things are

| Part | Path |
|---|---|
| Library code | `src/forfire/` |
| Scripts | `scripts/` (pipeline runner: `resume_pipeline.py`) |
| Dashboard | `app/main.py` |
| Tests | `tests/` (`python -m pytest`) |
| Reports, metrics, predictions, runs | `outputs/` |
| Generated report | `outputs/report/summary.md`, tables in `outputs/report/tables/` |
| Consolidated results and contributions | `outputs/report/results_and_contributions.md` (`python scripts/build_results_doc.py`) |
| Reviewer-fix report (v2) | `outputs/report/v2_fixes_report.md` (`python scripts/build_v2_report.py`) |
| Annotation audit sheet (v2 Fix F) | `outputs/audit/audit_template.csv`, `outputs/audit/sheet_XX.png` |
| External / hard-negative images (v2 Fix F) | `data/external/images/`, `data/external/labels.csv` |
| Figures | `outputs/figures/` |
| Manuscript | `paper/main.tex`, `paper/numbers.tex`, `paper/ForFire_manuscript.pdf`, `paper/ForFire_manuscript.docx` |
| Dataset records | `data/processed/` (event-aware split), `data/processed_folder_split/` |
| Method and decisions | `docs/methodology.md` |
| Beginner's offline guide | `docs/guide_offline_for_beginners.md` |

## Environments

- **Data scripts, tests, report, dashboard, YOLO:** the system Python
  (PyYAML, Pillow, pytest, streamlit, ultralytics are installed). Figure
  rebuilds (`build_report.py`, `make_paper_figures.py`) need matplotlib; if
  the default `python` lacks it, use
  `python`.
- **Anything that loads the vision-language model:** the Python that has
  Unsloth, `python`
  (Unsloth 2026.12.7, Transformers 5.5.4, TRL 0.23.1, PEFT 0.18.1).
  The runner picks the right one for each step.

## Resuming by hand

- Evaluations: repeat the same command with the same `--name`; finished
  images are skipped.
- Training: repeat the training command with the same `--run-id` and `--resume`
  to continue from the latest checkpoint.
- The runner writes `outputs/pipeline_state.json` and refuses to start when
  another runner is active.

## Rebuilding the data

```
python scripts/inspect_dataset.py --config configs/data.yaml --manifest data/processed/manifest.json
python scripts/validate_dataset.py --config configs/data.yaml
python scripts/check_duplicates.py --config configs/data.yaml
python scripts/prepare_vlm_data.py --config configs/data.yaml
python scripts/prepare_vlm_data.py --config configs/data.yaml --split-source directories --output-dir data/processed_folder_split
```

## Rebuilding the manuscript

Every number in `paper/main.tex` comes from `paper/numbers.tex`, which is
generated from the saved result files. One offline command rebuilds everything
(reports, v2 report, numbers, figures, PDF and DOCX):

```
python scripts\build_paper.py
```

The same rebuild is `v2_90_REBUILD_report_and_paper.cmd` (double-click). The
individual steps, if you prefer to run them by hand:

```
python scripts/make_paper_numbers.py          # paper/numbers.tex from outputs/
python scripts/export_curve_data.py           # paper/figures/data/*.csv behind the pgfplots figures
python scripts/make_paper_figures.py          # paper/figures/*.png (needs matplotlib)
cd paper/build
TEXINPUTS="./texmf//;..//;" pdflatex ../main.tex
TEXINPUTS="./texmf//;..//;" pdflatex ../main.tex
cd ../..
python scripts/make_docx.py                   # paper/build/main.docx
copy paper\build\main.pdf  paper\ForFire_manuscript.pdf
copy paper\build\main.docx paper\ForFire_manuscript.docx
```

The manuscript reads the final model's latency from its full one-image-at-a-time
evaluation (`outputs/metrics/full_e1_visionlora_test.json`, 3,129 timed images).
`scripts/measure_latency_probe.py` and its 40-image probe report are an earlier,
smaller measurement and are no longer read by the manuscript.

## Licences

Checked on 19 December 2026 against the licence files of each source.

- **D-Fire dataset:** https://github.com/gaia-solutions-on-demand/DFireDataset
  (the older `gaia1234/DFireDataset` address is no longer reachable). The
  repository is released under CC0 1.0 Universal. Its README states that
  images whose file name starts with `PublicDataset` remain subject to the
  terms of their original providers; 1,336 images in this copy carry that
  prefix. The README asks users to cite de Venâncio, Lisboa and Barbosa,
  *Neural Computing and Applications* 34(18), 15349–15368 (2022),
  https://doi.org/10.1007/s00521-022-07467-z.
- **Qwen3-VL-2B-Instruct** (`unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit`):
  Apache-2.0 according to the model card.
- **Unsloth:** Apache-2.0 for the core package; the Studio components (the
  `unsloth_studio` environment used here) are AGPL-3.0. See
  https://github.com/unslothai/unsloth
- **YOLO26 / Ultralytics:** the package and weights are AGPL-3.0, with an
  Enterprise License for closed-source use. The starting weights are a model
  file already present on this PC
  (`weights/yolo26n.pt`).


## Reproducing the results (for reviewers)

This repository is the code and evidence for the ForFire manuscript. It contains
everything needed to re-derive every number and figure from the saved
evaluations: the library (`src/forfire/`), the scripts (`scripts/`), the
configs (`configs/`), the tests (`tests/`), the per-run metrics
(`outputs/metrics/`), the statistical comparisons (`outputs/reports/`), the
figures (`outputs/figures/`) and the generated tables
(`outputs/tables/`).

### What is *not* in the repository

The following stay on the author's machine and are not needed to check the
results, because the derived artifacts are committed:

| Excluded | Why |
|---|---|
| `dfire/` (3 GB D-Fire images and labels) | dataset, CC0 — download from the D-Fire repository (see Licences) |
| `data/yolo_view/` (3 GB) | derived copy of D-Fire in Ultralytics layout; rebuilt by `scripts/train_yolo.py` |
| `outputs/adapters/`, `outputs/runs/` (weights, checkpoints) | trained LoRA weights and checkpoints; rebuilt by training |
| `outputs/predictions/*.jsonl` (2 MB each) | raw per-image predictions; the derived metrics are committed |
| `paper/`, `conference/`, `presentation/`, `output/`, `downloaded/` | manuscript and slide material |
| `weights/` | pretrained detector weights |
| `models/` (2.3 GB) | base Qwen3-VL-2B 4-bit weights; see below |

### Base model for inference / future development

`configs/train_qwen3vl_2b.yaml` points at the local copy
`models/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit`. To recreate it (needs internet
once, ~2.3 GB):

```
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit', \
local_dir='models/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit')"
```

Then run single-image inference with the trained adapter (offline):

```
python scripts/run_inference.py --image dfire/images/test/WEB11330.jpg \
       --adapter outputs/adapters/full_e1_visionlora
```

### ForFire AI dashboard (real-time camera, images and YouTube video)

Double-click `13_RUN_ForFire_AI_Dashboard.cmd` (or run
`python -m uvicorn app.server:app --host 127.0.0.1 --port 8000` with the
Unsloth Python, which needs `ultralytics` and `opencv-python-headless` for the
detector) and open **http://127.0.0.1:8000**. Two local models are loaded once:
the trained **YOLO26n** detector (`runs/detect/yolo26n_dfire/weights/best.pt`,
validation-tuned `conf=0.15`) for real-time frames, and the exact fine-tuned
**Qwen3-VL-2B + vision&language LoRA** for structured JSON interpretation.

- **Live camera** — default *YOLO26n* engine streams webcam frames at 8/12/20
  FPS with ~12–20 ms inference and live bounding boxes; switch to *Qwen3-VL*
  for structured JSON (~5 s/frame), or press *Verify with VLM* on any frame;
- **Upload image** — drag and drop or file picker; choose *YOLO26n* for fast fire
  detection (~20–70 ms) or *Qwen3-VL LoRA* for structured JSON (~9–15 s on a
  laptop GPU, with a static KV cache and an optional 512 px fast mode);
- **Test samples** — three D-Fire test images for a quick check;
- **Upload video** — drop a local MP4/MOV/MKV/AVI/WEBM file (up to 500 MB) and
  press *Start real-time detection*. The video is decoded server-side with PyAV
  and streamed back as annotated frames at 5/8/12 FPS and 1×/2×/4× speed with
  live YOLO26n detections; switch engine to *Qwen3-VL LoRA* to analyze a
  selected frame or run a sparse VLM scan (structured JSON, ~9–15 s/frame, so
  not suitable for 8 FPS streaming); the file stays on this machine (temporary
  copy with 2 h TTL, never uploaded to the cloud);
- **YouTube video** — paste a YouTube URL and press *Load video*, then
  *Start real-time detection*. The server resolves an H.264 ≤720p stream with
  `yt-dlp`, decodes frames with PyAV over seekable HTTP range requests, and
  streams live YOLO26n detections (annotated frames + scene/flags/boxes) over
  Server-Sent Events at 5/8/12 FPS and 1×/2×/4× speed. This works even when
  browser `<video>` playback is blocked. *Analyze at time*, *Scan timeline* and
  *Analyze current frame* also support selecting the YOLO or VLM engine;
  *Play in browser* toggles native playback. YouTube is the only feature that
  needs internet; all inference runs locally on the GPU.

Every result reports `scene_label`, fire/smoke flags, boxes, latency and schema
validity. The dashboard runs entirely offline on the local GPU; camera access
requires `127.0.0.1` in Chrome or Edge. Backend: `app/server.py`; UI:
`app/dashboard.html`.

### Fast path: verify without a GPU

With the dataset in place at `dfire/` and the small derived data files
(`data/processed/*.json`, `data/external/labels.csv`) this runs on CPU in
about a minute:

```
python -m pytest -q                       # 111 tests, all pass
python scripts/build_report.py            # tables from outputs/metrics + outputs/reports
python scripts/build_results_doc.py       # outputs/report/results_and_contributions.md
python scripts/build_v2_report.py         # outputs/report/v2_fixes_report.md
python scripts/make_paper_numbers.py      # paper/numbers.tex (not committed)
python scripts/make_paper_figures.py      # paper/figures/*.png (not committed)
```

`scripts/build_paper.py` runs all of the above plus the LaTeX/DOCX build and
needs `pdflatex`; the PDF and DOCX are not committed.

### Full path: retrain and re-evaluate (GPU)

The six reviewer fixes are numbered and resumable; each finished step is
skipped and training resumes from its last checkpoint:

```
v2_01_RUN_ALL_fixes.cmd     # fixes A-F in order, then rebuilds the report
v2_02_STATUS.cmd            # show what is done / left
```

The training and evaluation commands are in `scripts/train_vlm.py`,
`scripts/train_yolo.py` and `scripts/evaluate_vlm.py`; the configuration used
for the reported runs is in `configs/` (`train_qwen3vl_2b.yaml`,
`evaluation.yaml`, `evaluation_batched.yaml`, `yolo.yaml`).

### Provenance of the reported numbers

| Result | File |
|---|---|
| Vision+language LoRA, full test (n = 3,130) | `outputs/metrics/full_e1_visionlora_test.json` |
| Base model | `outputs/metrics/base_test.json` |
| Language-only LoRA | `outputs/metrics/full_e1_native_r8_test.json` |
| YOLO26n, threshold tuned on validation | `outputs/metrics/yolo26n_dfire_tuned_test.json` |
| Paired comparisons (bootstrap, McNemar) | `outputs/reports/comparison_*.json` |
| Leak-free subset definition | `outputs/reports/leak_free_test_images.json` |
| External FIgLib validation (n = 100) | `outputs/reports/external_external.json` |
| Fusion of the two models | `outputs/reports/fusion_vlm_yolo_test.json` |
| Figures | `outputs/figures/` |

Note: the JSON files were scrubbed of machine-specific absolute paths
(e.g. `C:\Users\...`) before publication; only path strings
changed, no numeric value was edited.

## Editing the manuscript: PDF -> .tex jump (SyncTeX)

`scripts/build_paper.py` compiles with `-synctex=1` and copies the sync file
next to both `paper/build/main.pdf` and `paper/ForFire_manuscript.pdf`.

- **TeXstudio (recommended, already installed):** open `paper/main.tex`, press
  F5 / Build & View to show `paper/build/main.pdf` in the embedded viewer, then
  **Ctrl+Click (or Ctrl+Right-click) on a word in the PDF** — the cursor moves
  to the corresponding line in `paper/main.tex`. Ctrl+Click in the editor jumps
  back to the PDF.
- **From any PDF viewer:** select/copy a word or sentence from the PDF and run
  `python scripts/goto_tex.py "the text you copied"` (or double-click
  `12_GOTO_tex.cmd` and paste it). It strips LaTeX markup while tracking source
  line/column and opens TeXstudio at the exact matching text. Add
  `--editor vscode` to use VS Code instead. For an exact SyncTeX point:
  `python scripts/goto_tex.py --pdf-point 5:200:300`.
