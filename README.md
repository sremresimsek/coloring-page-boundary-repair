# Coloring Page Boundary Repair

A local CPU prototype for reducing bucket-fill leakage in AI-generated coloring pages. Short bridges are proposed from line endpoints, supported by pretrained models, and accepted only when they split a white region into meaningful components. Existing dark ink is preserved. No model training or paid inference API is required.

[Technical report (TR)](docs/Appitech_Case_Raporu.pdf) · [Visual comparisons](results/comparisons) · [Benchmark summary](results/summary.csv)

## Installation

Python 3.12 (64-bit) and Git are recommended. Run the commands from the repository root. The previous local Case folder is **not** required. The source and model downloads need internet access once; inference itself is local.

Windows PowerShell:

```powershell
git clone https://github.com/sremresimsek/coloring-page-boundary-repair.git
cd coloring-page-boundary-repair
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If using the submission ZIP instead, extract it, open its root directory and start with `python -m venv .venv`. On Linux/macOS, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

### 1. Cadmium weights (required for both modes)

Download [gap_closer_fp32.onnx](https://github.com/latentspacelabs/cadmium-oss/releases/download/models-v2/gap_closer_fp32.onnx) (~498 MB) from the [official release](https://github.com/latentspacelabs/cadmium-oss/releases/tag/models-v2) and save it as `models/gap_closer_fp32.onnx`. No colorizer model is needed. Alternatively, in PowerShell:

```powershell
curl.exe -L --fail --retry 2 -o models/gap_closer_fp32.onnx https://github.com/latentspacelabs/cadmium-oss/releases/download/models-v2/gap_closer_fp32.onnx
```

### 2. FlatMagic (only needed for Hybrid)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-hybrid.txt
git clone https://github.com/Nauhcnay/flat_magic_backend.git third_party/flat_magic_backend
```

Download [checkpoints.zip](https://drive.google.com/file/d/1NLooRQ8uZ3ZwQnAYjQAiGhOJqit5Q2_J/view?usp=sharing) via the upstream [README](https://github.com/Nauhcnay/flat_magic_backend#2-download-pretrained-models). Extract its `checkpoints` directory into `third_party/flat_magic_backend/src/flatting/` (do not nest a second `checkpoints` folder). The checkpoint used in the experiments was `CP_epoch3201.pth` from `base_512`. Use the following layout:

```text
models/gap_closer_fp32.onnx
third_party/flat_magic_backend/src/flatting/  (upstream source code)
third_party/flat_magic_backend/src/flatting/checkpoints/base_512/CP_epoch3201.pth
```

The upstream model code and weights are not redistributed in this repository. The original upstream Git commit and model file hashes were not recorded during the experiments, so a byte-identical environment cannot be guaranteed. For an existing copy of the exact weights, use those files instead of downloading new ones. Model and source terms apply (Cadmium Apache-2.0; FlatMagic GPL-3.0 source).

## Run

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe test_cases.py --suite case --method cadmium
.\.venv\Scripts\python.exe test_cases.py
```

The final command runs both modes on the five supplied images and five additional images. `--suite custom` runs only the additional five; `--method hybrid` runs only Hybrid. The default runner uses the local model paths above. Custom locations can be supplied with `--model`, `--flat-root` and `--flat-checkpoint`.

Results: `outputs/case/` and `outputs/custom/`. Each contains a four-panel comparison (original, before fill, repaired, after fill) per method, and each method directory has `metrics.csv`, repaired PNGs, label maps, added-pixel overlays and JSON decision logs. The fixed coloring seeds only generate evaluation previews; they are never passed to the repair algorithm.

For an arbitrary single image:

```powershell
.\.venv\Scripts\python.exe run.py --input path/to/image.png --output outputs/single --method cadmium
```

Add `--seed X Y` for a before/after fill preview at a chosen white pixel. For Hybrid use `--method hybrid`. CLI timings include model inference and postprocessing but exclude model initialization, file I/O and comparison rendering.

## Benchmark

The paired dataset contains 22 source controls and 22 versions with one controlled boundary gap. The source controls are references, not certified semantically perfect drawings. `results/benchmark.csv` and `results/summary.csv` store the historical 220 method/input runs. The current standalone benchmark repeats baseline and Cadmium (not all historical ablations):

```powershell
.\.venv\Scripts\python.exe benchmark.py --dataset data/test_dataset --limit 1
.\.venv\Scripts\python.exe benchmark.py --dataset data/test_dataset
```

| Method | Damaged targets passed | Mean target IoU | Mean compute time (damaged) |
|---|---:|---:|---:|
| Baseline | 0/22 | 49.74% | 0.007 s |
| Geometry | 4/22 | 82.67% | 2.47 s |
| FlatMagic-supported | 1/22 | 54.47% | 4.32 s |
| Cadmium-supported | 13/22 | 92.00% | 11.98 s |
| Hybrid | 13/22 | 92.21% | 14.10 s |

A target passes when both intended regions are separate and each has IoU ≥ 0.98 against its reference. Target IoU does not measure overall image accuracy. No repair mode exactly preserved the complete region partition and foreground on any of the 22 controls. The method can introduce unwanted splits.

Live CPU runs on the candidate's machine (mean seconds per image): five supplied images, Cadmium 10.14 / Hybrid 11.92; five additional images, Cadmium 18.69 / Hybrid 22.32. Raw CSV files and visual comparisons are under `results/`. Hybrid improved the ponytail example, but curly hair, seal and jellyfish retain leakage. The flower portrait has no obvious leakage at the selected face seed and is a control, not a repaired success. No paid API was used; computation time and electricity remain local costs.

## Pipeline

- `coloring_repair/inference.py`: overlapping 512×512 tiles (256 overlap), inverted normalized grayscale, UDF prediction and Hann-weighted stitching.
- `coloring_repair/candidates.py`: skeletonization, endpoint detection, forward direction and nearby skeleton-point search (up to 40 pixels).
- `coloring_repair/repair.py`: model support and topological split checks. At least 65% of missing bridge pixels have predicted UDF below 1.5 in Cadmium mode.
- `coloring_repair/hybrid.py`: Cadmium or FlatMagic line and region evidence, plus topology. The two modes add only accepted missing pixels, then compute 4-connected white-region labels.
- `coloring_repair/metrics.py`: seed-region IoU, leakage, missing pixels, partition split/merge metrics.

Limitations: the greedy local search can miss curved, longer or jointly required connections; meaningful area splits are not guaranteed to correspond to semantic boundaries. Fixed pixel thresholds are resolution-sensitive. There is no production or full semantic accuracy guarantee.

## Sources and contribution

- [Cadmium GapCloser](https://github.com/latentspacelabs/cadmium-oss/blob/main/docs/gap-closer-serving.md): pretrained UDF model; our tile blending and local validation are an adaptation, not the full Cadmium segmentation pipeline.
- [FlatMagic](https://github.com/Nauhcnay/flat_magic_backend): pretrained U-Net boundary prediction.
- The case implementation was developed with extensive AI coding assistance. I ran the experiments, reviewed visual failures and compared results. No new neural model was trained.

The supplied and additional test images and derived results are included for **private case evaluation only**. Do not make the repository public or redistribute third-party drawings without permission. This package excludes the original task PDF and colored reference files, which are not needed to run the code.
