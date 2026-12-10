<!--
  BEFORE PUBLISHING - search this file for "TBD" and "TODO" and replace each one:
    1. Reproduced numbers in the Results tables  -> from results/*/summary.json and REPORT.md
    2. Pretrained weight links                   -> after uploading checkpoints (GitHub Release / Hugging Face / Drive)
    3. assets/*.png                              -> export the framework figure and qualitative grids into assets/
    4. Tested versions in "Installation"         -> from requirements.txt
    5. Command names and config file names       -> check against the final scripts/ and configs/
  Delete this comment when done.
-->

<div align="center">

# Mamba-Based Progressive-Recovery Framework for Multimodal Low-Light Image Enhancement

**Mohammad Mahdizadeh\*, Jianjian Cao\*, Peng Ye, Tao Chen**

School of Information Science and Technology, Fudan University

*IEEE Transactions on Multimedia, vol. 28, pp. 400-414, 2026*

[![Paper](https://img.shields.io/badge/IEEE%20TMM-10.1109%2FTMM.2025.3623502-00629B.svg)](https://doi.org/10.1109/TMM.2025.3623502)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

<sub>\* Equal contribution</sub>

</div>

<p align="center">
  <img src="assets/framework.png" width="92%" alt="Overview of the three-stage framework">
</p>

PyTorch implementation of a three-stage RGB-infrared framework that brightens low-light images, restores the detail lost during brightening, and then fuses complementary infrared information while keeping a natural RGB appearance.

## Contents

- [Highlights](#highlights)
- [Method](#method)
- [Results](#results)
- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Pretrained models](#pretrained-models)
- [Quick start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Reproducibility](#reproducibility)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [Contact](#contact)

## Highlights

- **Progressive recovery in three stages.** Illumination estimation, illumination corruption restoration, and multimodal fusion enhancement are separate modules that can be trained and evaluated independently.
- **Illumination-guided Mamba-UNet.** Each block (IISSM) combines illumination-queried attention with a four-direction selective state-space scan, at linear cost in the number of pixels.
- **Local and global cross-modal fusion.** A parameter-free channel exchange is followed by a Multimodal Mamba Block in which RGB and infrared features jointly guide the fused representation.
- **Complete pipeline.** Data preparation, two-phase training, six no-reference metrics, ablations and runtime benchmarking are all scripted and driven by configuration files.

## Method

| Stage | Module | Role |
|---|---|---|
| 1. Initial Illumination Estimation | Lightweight estimator | Builds an illumination prior from the bright channels of the RGB and IR inputs and predicts a three-channel brightness map and brightness features. |
| 2. Illumination Corruption Restoration | Mamba-UNet with IISSM blocks | Corrects under- and over-exposure, noise and colour distortion introduced by brightening. The brightness features act as the attention query so that dark regions receive the most attention. |
| 3. Multimodal Fusion Enhancement | CNN-Mamba encoder-decoder, Local Fusion Level, Global Fusion Level | Extracts local (CNN) and global (Mamba) features per modality, exchanges channels across modalities, and fuses them with the Multimodal Mamba Block before reconstruction. |

Training follows the two phases described in the paper:

| Phase | Trains | Data | Loss |
|---|---|---|---|
| 1 | Stages 1 and 2, jointly | LOL-v1 (485 / 15), with generated IR-style images for the illumination prior | Illumination consistency + reconstruction + smoothness |
| 2 | Stage 3, with stages 1 and 2 frozen | 240 night-time pairs from LLVIP | SSIM + texture + intensity |

## Results

### Quantitative comparison

Metrics: Edge Intensity (EI), Spatial Frequency (SF), Entropy (EN), Average Gradient (AG), NIQE and BRISQUE. Higher is better for EI, SF, EN and AG; lower is better for NIQE and BRISQUE.

"Paper" rows are the values reported in Table I of the publication. "This repository" rows are obtained with the released code, weights and split files.

| Dataset | Source | EI ↑ | SF ↑ | EN ↑ | AG ↑ | NIQE ↓ | BRISQUE ↓ |
|---|---|---|---|---|---|---|---|
| LLVIP | Paper | 55.236 | 18.972 | 7.583 | 5.612 | 3.476 | 26.001 |
| LLVIP | This repository | TBD | TBD | TBD | TBD | TBD | TBD |
| MSRS | Paper | 52.225 | 13.835 | 7.493 | 5.003 | 3.415 | 31.734 |
| MSRS | This repository | TBD | TBD | TBD | TBD | TBD | TBD |

Comparisons with ten single-image and multimodal baselines are given in Table I of the paper. Ablation results for every module, together with the sampling spread over random test subsets, are in [`REPORT.md`](REPORT.md).

### Runtime

Frames per second of the full three-stage model on LLVIP images.

| Hardware | 256 × 256 | 512 × 512 | 1024 × 1024 |
|---|---|---|---|
| Paper (NVIDIA RTX 4090) | 61.45 | 53.16 | 29.07 |
| This repository (NVIDIA DGX Spark, GB10) | TBD | TBD | TBD |

### Qualitative results

<p align="center">
  <img src="assets/qualitative_llvip.png" width="92%" alt="Qualitative results on LLVIP">
</p>
<p align="center">
  <img src="assets/qualitative_msrs.png" width="92%" alt="Qualitative results on MSRS">
</p>

## Installation

```bash
git clone https://github.com/PaulMahdizadeh123/MMI.git
cd MMI

python3 -m venv .venv
source .venv/bin/activate

# 1. Install PyTorch for your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuda-tag>

# 2. Install the remaining dependencies
pip install -r requirements.txt
```

The model depends on [`mamba-ssm`](https://github.com/state-spaces/mamba). On x86-64 the PyPI wheel is usually sufficient. On aarch64 systems such as the NVIDIA DGX Spark it has to be built from source against the installed PyTorch:

```bash
TORCH_CUDA_ARCH_LIST="12.1" CUDA_HOME=/usr/local/cuda \
pip install --no-build-isolation --no-binary causal-conv1d,mamba-ssm causal-conv1d mamba-ssm

python -c "import selective_scan_cuda; print('selective scan: OK')"
```

Tested configuration: TODO (OS, Python, PyTorch, CUDA and `mamba-ssm` versions).

Run the test suite to verify the installation:

```bash
pytest tests/ -q
```

## Data preparation

| Dataset | Use | Source |
|---|---|---|
| LOL-v1 | Phase 1 training and validation | [Retinexformer data links](https://github.com/caiyuanhao1998/Retinexformer#2-prepare-dataset) |
| LLVIP | Phase 2 training, testing | [bupt-ai-cz/LLVIP](https://bupt-ai-cz.github.io/LLVIP/) |
| MSRS | Testing | [Linfeng-Tang/MSRS](https://github.com/Linfeng-Tang/MSRS) |

Expected layout:

```
data/
├── LOLv1/
│   ├── Train/{input,target,ir_style}/
│   └── Test/{input,target,ir_style}/
├── LLVIP/
│   ├── visible/{train,test}/
│   └── infrared/{train,test}/
└── MSRS/
    ├── train/{vi,ir}/
    └── test/{vi,ir}/
```

LOL-v1 contains no infrared images. Following the paper, IR-style counterparts are generated with [PID](https://github.com/fangyuanmao/PID) and used only to compute the bright channel for the illumination prior.

```bash
python scripts/prepare_data.py --root data/
```

This verifies the layout and writes the fixed-seed split lists to `splits/`. The lists used for all reported numbers are already included in this repository.

## Pretrained models

| Model | Trained on | Download |
|---|---|---|
| Phase 1: illumination estimation + restoration | LOL-v1 | TODO |
| Phase 2: multimodal fusion enhancement | LLVIP (240 pairs) | TODO |

Place the files in `checkpoints/`.

## Quick start

Enhance aligned RGB-infrared pairs with the full pipeline. Files are matched by name.

```bash
python scripts/infer.py \
    --rgb path/to/visible/ \
    --ir  path/to/infrared/ \
    --out results/demo/ \
    --phase1 checkpoints/phase1_best.pth \
    --phase2 checkpoints/phase2_best.pth
```

The RGB and infrared images must be spatially registered. Misaligned pairs produce blur and ghosting in the fused output (see Section V of the paper).

## Training

**Phase 1** trains the illumination estimator and the Mamba-UNet restorer on LOL-v1:

```bash
python scripts/train.py --config configs/phase1_lolv1.yaml
```

**Phase 2** trains the fusion network on LLVIP with the phase 1 weights frozen:

```bash
python scripts/train.py --config configs/phase2_llvip.yaml \
    --phase1 checkpoints/phase1_best.pth
```

Both phases use Adam (β₁ = 0.9, β₂ = 0.999) with cosine-annealed learning rates. Runs can be resumed with `--resume <checkpoint>`, and logs are written to `runs/` for TensorBoard.

## Evaluation

```bash
# LLVIP
python scripts/evaluate.py \
    --phase1 checkpoints/phase1_best.pth --phase2 checkpoints/phase2_best.pth \
    --split splits/llvip_test50.txt --out results/llvip/

# MSRS (night-time pairs)
python scripts/evaluate.py \
    --phase1 checkpoints/phase1_best.pth --phase2 checkpoints/phase2_best.pth \
    --split splits/msrs_test50.txt --out results/msrs/

# Runtime
python scripts/benchmark_fps.py --sizes 256 512 1024
```

Each run saves the enhanced images, a per-image CSV and a summary JSON containing all six metrics. EI, SF, EN and AG are computed on 8-bit grayscale following the conventions of common infrared-visible fusion benchmarks; NIQE follows the BasicSR implementation and BRISQUE follows `pyiqa`.

## Reproducibility

- **Test subsets.** The paper evaluates on randomly selected pairs (50 from LLVIP, 50 night-time pairs from MSRS). The exact lists used here are fixed in `splits/` so every number in this README can be regenerated. `REPORT.md` additionally gives results on the full test sets and the mean and standard deviation over 20 random 50-pair draws.
- **Design decisions.** Every implementation detail that the paper leaves open (for example loss weights, the colour space used for fusion, and the generation of IR-style images) is listed in [`ASSUMPTIONS.md`](ASSUMPTIONS.md) together with the configuration flag that controls it.
- **No test-set selection.** Hyperparameters and checkpoints were chosen on a validation split that shares no image with any test list.
- **Determinism.** Seeds, resolved configurations and commit hashes are stored next to each checkpoint. Small numerical differences across GPU architectures are expected.
- **Runtime.** Throughput depends on hardware; compare the FPS table only within the same row.

## Repository structure

```
.
├── configs/          experiment configurations (phase 1, phase 2, ablations)
├── mmllie/
│   ├── models/       illumination estimator, Mamba-UNet (IISSM, IAI, DSFS), fusion network (LFL, GFL/MMB)
│   ├── data/         dataset classes and augmentation
│   ├── metrics/      EI, SF, EN, AG, NIQE, BRISQUE, PSNR, SSIM
│   ├── losses.py     enhancement loss (phase 1) and fusion loss (phase 2)
│   └── utils/
├── scripts/          prepare_data, train, evaluate, infer, benchmark_fps, make_figures
├── splits/           fixed train / validation / test lists
├── tests/            unit tests
├── ASSUMPTIONS.md    implementation decisions
├── REPORT.md         full results, ablations and analysis
└── requirements.txt
```

## Citation

If this work is useful for your research, please cite:

```bibtex
@article{mahdizadeh2026mamba,
  title   = {Mamba-Based Progressive-Recovery Framework for Multimodal Low Light Image Enhancement},
  author  = {Mahdizadeh, Mohammad and Cao, Jianjian and Ye, Peng and Chen, Tao},
  journal = {IEEE Transactions on Multimedia},
  volume  = {28},
  pages   = {400--414},
  year    = {2026},
  doi     = {10.1109/TMM.2025.3623502}
}
```

## Acknowledgements

This implementation builds on ideas and code from the following projects. We thank their authors for making their work available.

- [Mamba](https://github.com/state-spaces/mamba) and [VMamba](https://github.com/MzeroMiko/VMamba) for selective state-space models and 2D scanning
- [RetinexMamba](https://github.com/YhuoyuH/RetinexMamba) and [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) for Retinex-based illumination estimation and restoration
- [MambaDFuse](https://github.com/Lizhe1228/MambaDFuse) and [SwinFusion](https://github.com/Linfeng-Tang/SwinFusion) for multimodal fusion design and losses
- [PID](https://github.com/fangyuanmao/PID) for infrared-style image generation
- [BasicSR](https://github.com/XPixelGroup/BasicSR) and [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) for training utilities and image quality metrics
- The [LOL](https://daooshee.github.io/BMVC2018website/), [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) and [MSRS](https://github.com/Linfeng-Tang/MSRS) datasets

## License

Released under the [MIT License](LICENSE). The datasets and third-party code referenced above remain subject to their own licences.

## Contact

Questions and bug reports are welcome through [GitHub Issues](../../issues). For other enquiries, contact Mohammad Mahdizadeh at 20110720115@fudan.edu.cn.
