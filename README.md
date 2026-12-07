# WinCLIP Reproduced

<p align="center">
  <img src="assets/evaluation-paths.svg" alt="WinCLIP reference and diagnostic evaluation paths" width="100%">
</p>

[![Verify public archive](https://github.com/hammadhaideer/winclip-reproduced/actions/workflows/archive-check.yml/badge.svg)](https://github.com/hammadhaideer/winclip-reproduced/actions/workflows/archive-check.yml)

Independent reproduction workspace for **WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation** (CVPR 2023).

This repository is part of a focused visual anomaly-detection reproduction series around CLIP-based industrial anomaly detection. The goal is to reproduce major comparison methods, document what matches, and keep transparent debugging records when a metric does not match the original paper exactly.

## Current status

The committed summary reports Accurate-WinCLIP reference values using ViT-B-16-plus-240 and the LAION-400M checkpoint. The public checkout includes the two corresponding Accurate-WinCLIP raw result logs, the aggregate CSV, and separate Anomalib diagnostic category outputs. The raw logs make the archived per-category values inspectable; they do not provide a portable rerun of the Accurate-WinCLIP reference implementation.

| Dataset | Shot | Pixel AUROC | Pixel AUPRO | Image AUROC | Image AP | Status |
|---|---:|---:|---:|---:|---:|---|
| MVTec-AD | 0 | 82.3 | 61.9 | 90.4 | 95.6 | Reported reference value |
| VisA | 0 | 73.2 | 51.0 | 75.5 | 78.7 | Reported reference value |

All values are percentages and macro-averaged across categories.

## What is included

- Dataset loaders for MVTec-AD and VisA.
- A local prototype WinCLIP implementation.
- An Anomalib-backed diagnostic runner.
- Archived Accurate-WinCLIP zero-shot reference logs for MVTec-AD and VisA.
- An aggregate table of reported Accurate-WinCLIP reference values.
- Aggregation script for paper/reference comparison.
- Documentation of the Anomalib pixel-localization diagnostic.

## Reproduction results

Aggregate table:

```text
results/summary.csv
```

Archived Accurate-WinCLIP reference logs:

```text
results/raw/mvtec_accurate_winclip_zs.log
results/raw/visa_accurate_winclip_zs.log
```

Reference note:

[`docs/REFERENCE_REPRODUCTION.md`](docs/REFERENCE_REPRODUCTION.md)

The Anomalib diagnostic note is retained at:

[`docs/WINCLIP_PIXEL_DIAGNOSTIC.md`](docs/WINCLIP_PIXEL_DIAGNOSTIC.md)

## Verify archived results

Run the lightweight archive-consistency check:

```bash
python scripts/verify_public_archive.py
```

It checks that the two archived Accurate-WinCLIP logs, category counts, and `results/summary.csv` agree. It does not execute WinCLIP or rerun inference. GitHub Actions runs this check on pushes and pull requests.

## Setup

```bash
conda env create -f environment.yml
conda activate winclip
pip install anomalib open_clip_torch
```

The server used for the current reproduction had no direct access to Hugging Face, so the OpenCLIP checkpoint was downloaded separately and provided locally.

Required checkpoint:

```text
timm/vit_base_patch16_plus_clip_240.laion400m_e31/open_clip_pytorch_model.bin
```

Local SHA256 used:

```text
fa8eec9aff58e9215b9b44a977038179712694d3fc3a73eba62546bcff13deb3
```

The checkpoint is **not** redistributed in this repository.

## Datasets

Set:

```bash
export WINCLIP_DATA_ROOT=/path/to/winclip_data
```

Expected layout:

```text
WINCLIP_DATA_ROOT/
├── mvtec_ad/
└── visa/
```

## Run

Single Anomalib-backed diagnostic category:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_winclip_anomalib.py \
  --dataset mvtec_ad \
  --category bottle \
  --shot 0 \
  --output_dir results_anomalib_zs
```

Full Anomalib diagnostic sweep:

```bash
python scripts/run_all_anomalib.py \
  --datasets mvtec_ad visa \
  --shots 0 \
  --output_dir results_anomalib_zs
```

Aggregate:

```bash
python scripts/aggregate_results.py --results_dir results_anomalib_zs --shots 0
```

## Notes on implementation paths

The earlier Anomalib 2.6.0 path produced near image-level reproduction but unstable pixel-localization behavior under the current OpenCLIP stack. The final reported numbers therefore use the Accurate-WinCLIP reference implementation, while the Anomalib diagnostic files remain in the repository for transparency.

## Evidence and limitations

The local prototype, Anomalib diagnostic runner, and Accurate-WinCLIP reference record are distinct implementation paths. The commands above run the Anomalib diagnostic and aggregate its outputs; they do not recreate the Accurate-WinCLIP table. No portable Accurate-WinCLIP runner or pinned source revision is included. Consult the [reference note](docs/REFERENCE_REPRODUCTION.md) and [pixel diagnostic](docs/WINCLIP_PIXEL_DIAGNOSTIC.md) before comparing results.

The Conda environment requests Python 3.10 and PyTorch 2.1; most pip requirements are lower bounds, so this is not an exact lockfile. A new dependency resolution may differ from the recorded diagnostic stack. Few-shot completion is not established by the zero-shot summary.

## Reproduction series

Related independent reproduction repositories:

- [AF-CLIP reproduced](https://github.com/hammadhaideer/af-clip-reproduced)
- [APRIL-GAN reproduced](https://github.com/hammadhaideer/april-gan-reproduced)
- [AnomalyCLIP reproduced](https://github.com/hammadhaideer/anomalyclip-reproduced)
- WinCLIP reproduced — Accurate-WinCLIP reference implementation results

## References

- Jeong et al., **WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation**, CVPR 2023.
- Accurate-WinCLIP PyTorch reference implementation.
- Radford et al., **Learning Transferable Visual Models From Natural Language Supervision**, ICML 2021.
- Bergmann et al., **The MVTec Anomaly Detection Dataset**, CVPR 2019.
- Zou et al., **Spot-the-Difference Self-supervised Pre-training for Anomaly Detection and Segmentation**, ECCV 2022.

## License

The independently written wrapper code and documentation in this repository are released under the MIT License. This license does not apply to WinCLIP, Accurate-WinCLIP, Anomalib, OpenCLIP, CLIP checkpoints, or the benchmark datasets.
