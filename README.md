<!--
  BEFORE PUBLISHING: search for "TBD" and "TODO" and replace each one.
    1. "This repository" rows in the results, runtime and model-zoo tables -> from results/*/summary.json and REPORT.md
    2. Checkpoint download links                                          -> after uploading the weights
    3. assets/teaser.png, assets/framework.png, assets/qualitative_*.png  -> export into assets/
    4. Tested environment table                                           -> from requirements.txt
    5. Script arguments, config names, data layout                        -> check against the final code
    6. Release date in "News" and the boxes under "Release status"
  Delete this comment when done.
-->

<div align="center">

<h1>Mamba-Based Progressive-Recovery Framework<br>for Multimodal Low-Light Image Enhancement</h1>

<p>
  <b>Mohammad Mahdizadeh</b><sup>*</sup> &nbsp;·&nbsp;
  <b>Jianjian Cao</b><sup>*</sup> &nbsp;·&nbsp;
  <b>Peng Ye</b> &nbsp;·&nbsp;
  <b>Tao Chen</b><sup>†</sup>
</p>

<p>School of Information Science and Technology, Fudan University</p>

<p><sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author</p>

<p><b>IEEE Transactions on Multimedia</b>, vol. 28, pp. 400–414, 2026</p>

<p>
  <a href="https://doi.org/10.1109/TMM.2025.3623502"><img src="https://img.shields.io/badge/Paper-IEEE%20TMM-00629B?logo=ieee&logoColor=white" alt="Paper"></a>
  <a href="https://doi.org/10.1109/TMM.2025.3623502"><img src="https://img.shields.io/badge/DOI-10.1109%2FTMM.2025.3623502-blue" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <a href="https://github.com/PaulMahdizadeh123/MMI/stargazers"><img src="https://img.shields.io/github/stars/PaulMahdizadeh123/MMI?style=social" alt="GitHub stars"></a>
</p>

<p>
  <a href="#-method"><b>Method</b></a> &nbsp;|&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;|&nbsp;
  <a href="#-installation"><b>Installation</b></a> &nbsp;|&nbsp;
  <a href="#-model-zoo"><b>Model Zoo</b></a> &nbsp;|&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;|&nbsp;
  <a href="#-training"><b>Training</b></a> &nbsp;|&nbsp;
  <a href="#-evaluation"><b>Evaluation</b></a> &nbsp;|&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

<img src="assets/teaser.png" width="95%" alt="Low-light RGB input, infrared input, and enhanced output">

</div>

<br>

> **TL;DR** &nbsp; Given a low-light RGB image and an aligned infrared image, the framework first brightens the RGB image, then repairs the degradation that brightening exposes, and finally fuses infrared detail into the darkest regions while keeping natural colour.

<details>
<summary><b>Abstract</b></summary>
<br>

Enhancing a single RGB image often fails where the scene is almost completely dark, because the detail is simply not present in the input. RGB-infrared methods can recover that detail, but they tend to produce uneven exposure, washed-out colour and an "infrared look". This work proposes a three-stage progressive-recovery framework built on Mamba state-space models. A lightweight network estimates illumination from both modalities; a Mamba-UNet restores the corruption introduced by brightening; and a CNN-Mamba encoder-decoder with local and global cross-modal fusion integrates complementary infrared information. On LLVIP and MSRS the method outperforms ten single-image and multimodal baselines on Edge Intensity, Entropy, Average Gradient, NIQE and BRISQUE, and ranks second on Spatial Frequency.

</details>

## 🔥 News

- **TODO (date)** &nbsp; Training code, evaluation code, split files and pretrained weights released.
- **2026-01** &nbsp; Paper published in IEEE Transactions on Multimedia, vol. 28.
- **2025-04** &nbsp; Paper accepted by IEEE Transactions on Multimedia.

## ✨ Highlights

- **Progressive recovery.** Illumination estimation, corruption restoration and multimodal fusion are three separate modules, each of which can be trained, evaluated and ablated on its own.
- **Illumination-guided state-space modelling.** Every block of the Mamba-UNet uses the brightness features as the attention query and a four-direction selective scan for global context, at a cost linear in the number of pixels.
- **Two-level cross-modal fusion.** A parameter-free channel exchange performs local fusion; a Multimodal Mamba Block, guided by both modalities, performs global fusion.
- **Reproducible by construction.** Fixed split files, configuration-driven experiments, unit tests, and a written record of every implementation decision.

## 🧠 Method

<p align="center">
  <img src="assets/framework.png" width="95%" alt="Architecture of the proposed framework">
</p>

```mermaid
flowchart LR
    RGB["Low-light RGB"] --> S1
    IR["Infrared"] --> S1

    subgraph S1["Stage 1 · Initial Illumination Estimation"]
        direction TB
        P["Bright-channel prior"] --> E["Lightweight estimator"]
    end

    S1 -- "lit image + brightness features" --> S2

    subgraph S2["Stage 2 · Illumination Corruption Restoration"]
        U["Mamba-UNet with IISSM blocks"]
    end

    S2 -- "enhanced RGB" --> S3
    IR --> S3

    subgraph S3["Stage 3 · Multimodal Fusion Enhancement"]
        direction TB
        F1["CNN + Mamba encoders"] --> F2["Local Fusion Level: channel exchange"]
        F2 --> F3["Global Fusion Level: Multimodal Mamba Block"]
        F3 --> F4["Mamba + CNN decoder"]
    end

    S3 --> OUT["Enhanced output"]
```

### Stage 1 · Initial Illumination Estimation

Following Retinex theory, an image is modelled as reflectance multiplied element-wise by illumination:

```math
I = R \odot L
```

The bright channels of the RGB image and the infrared image are averaged into an illumination prior. A lightweight estimator (1×1 convolution, depth-wise 5×5 convolution, 1×1 convolution) maps the RGB image and this prior to a three-channel brightness map and a brightness feature, and the brightness map lights up the input:

```math
L_p = \operatorname{mean}_c\big([\,I_1',\, I_2'\,]\big), \qquad (I_{lu},\, F_{lu}) = \mathcal{E}(I_1,\, L_p)
```

### Stage 2 · Illumination Corruption Restoration

Brightening amplifies noise, colour distortion and exposure errors. A three-scale Mamba-UNet removes them and adds its output to the lit image as a residual:

```math
I_{en} = \mathcal{R}(I_{lu},\, F_{lu}) + I_{lu}
```

Each level is built from the **Illumination Integration State Space Model (IISSM)**:

| Component | Function |
|---|---|
| **IAI** · Illumination Attention Integrator | Multi-head cross-attention in which the brightness feature is the query and the image feature provides key and value, so darker regions receive more attention. |
| **DSFS** · Dynamic Spatial Feature Scanning | Selective state-space scan unfolded from the four image corners; the state dimension grows from 16 to 64 with depth. |
| **LN + FFN** | Layer normalisation and a feed-forward network with a residual connection. |

### Stage 3 · Multimodal Fusion Enhancement

| Component | Function |
|---|---|
| **Feature mapping** | Two 3×3 convolutions with LeakyReLU capture local structure for each modality; stacked Mamba blocks then capture global context. |
| **LFL** · Local Fusion Level | Channels are exchanged between the RGB and infrared features under a fixed binary mask, with no extra parameters, and each stream is refined by a Mamba block. |
| **GFL** · Global Fusion Level | The Multimodal Mamba Block runs a selective scan on each modality and gates both with the fused feature, giving Mamba a cross-attention-like mechanism. |
| **Reconstruction** | Mamba blocks followed by a CNN decoder produce the final image. |

### Training objectives

Training has two phases. Phase 1 trains stages 1 and 2 jointly; phase 2 trains stage 3 with the earlier stages frozen.

| Phase | Trains | Data | Objective |
|:---:|---|---|---|
| **1** | Stages 1 + 2 | LOL-v1 (485 train / 15 test), with generated IR-style images for the illumination prior | Illumination consistency, reconstruction, smoothness |
| **2** | Stage 3 | 240 night-time pairs from LLVIP | Structure, texture, intensity |

```math
\mathcal{L}_{enh} = \lambda_1 \lVert L - \hat{L} \rVert_1 + \lambda_2 \lVert I_{en} - I_{gt} \rVert_1 + \lambda_3 \lVert \nabla \hat{L} \rVert_1
```

```math
\mathcal{L}_{fuse} = \lambda_1 \mathcal{L}_{ssim} + \lambda_2 \mathcal{L}_{text} + \lambda_3 \mathcal{L}_{int}
```

## 📊 Results

Six no-reference metrics are reported.

| Metric | Measures | Better |
|---|---|:---:|
| **EI** · Edge Intensity | Contrast at edges | ↑ |
| **SF** · Spatial Frequency | Overall activity and fine detail | ↑ |
| **EN** · Entropy | Information content | ↑ |
| **AG** · Average Gradient | Sharpness | ↑ |
| **NIQE** | Deviation from natural-scene statistics | ↓ |
| **BRISQUE** | Perceptual naturalness | ↓ |

### Main results

"Paper" rows are the values published in Table I. "This repository" rows are produced by the released code, weights and split files.

| Dataset | Source | EI ↑ | SF ↑ | EN ↑ | AG ↑ | NIQE ↓ | BRISQUE ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **LLVIP** | Paper | 55.236 | 18.972 | 7.583 | 5.612 | 3.476 | 26.001 |
| | This repository | TBD | TBD | TBD | TBD | TBD | TBD |
| **MSRS** | Paper | 52.225 | 13.835 | 7.493 | 5.003 | 3.415 | 31.734 |
| | This repository | TBD | TBD | TBD | TBD | TBD | TBD |

<details>
<summary><b>Comparison with state-of-the-art methods on LLVIP</b> (values as published in the paper)</summary>
<br>

Best in **bold**, second best <u>underlined</u>.

| Method | Venue | Input | EI ↑ | SF ↑ | EN ↑ | AG ↑ | NIQE ↓ | BRISQUE ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RAUS | TPAMI 2023 | RGB | 53.560 | 18.321 | 6.212 | 5.342 | 3.986 | 29.326 |
| ICSP | TCSVT 2024 | RGB | <u>54.582</u> | **21.947** | 6.754 | <u>5.557</u> | 4.889 | 32.943 |
| SSIF | DSP 2023 | RGB | 49.559 | 15.811 | 6.871 | 4.802 | 3.953 | <u>26.866</u> |
| FLWNet | arXiv 2023 | RGB | 41.442 | 12.662 | <u>7.365</u> | 3.891 | 4.512 | 32.275 |
| RetinexMamba | ICONIP 2024 | RGB | 53.079 | 16.434 | 6.642 | 5.326 | 3.908 | 27.821 |
| URetinex-Net | CVPR 2022 | RGB | 40.447 | 11.819 | 7.223 | 3.852 | 3.876 | 27.912 |
| DIVFusion | Inf. Fusion 2023 | RGB + IR | 50.214 | 18.214 | 7.317 | 5.514 | <u>3.792</u> | 29.216 |
| DenseFuse | TIP 2019 | RGB + IR | 39.846 | 11.010 | 6.005 | 3.916 | 4.787 | 33.067 |
| U2Fusion | TPAMI 2020 | RGB + IR | 40.811 | 11.213 | 6.098 | 4.121 | 4.381 | 31.216 |
| LENFusion | TIM 2024 | RGB + IR | 51.132 | 18.298 | 7.359 | 5.476 | 3.813 | 29.746 |
| **Ours** | TMM 2026 | RGB + IR | **55.236** | <u>18.972</u> | **7.583** | **5.612** | **3.476** | **26.001** |

</details>

<details>
<summary><b>Comparison with state-of-the-art methods on MSRS</b> (values as published in the paper)</summary>
<br>

Best in **bold**, second best <u>underlined</u>.

| Method | Venue | Input | EI ↑ | SF ↑ | EN ↑ | AG ↑ | NIQE ↓ | BRISQUE ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RAUS | TPAMI 2023 | RGB | 51.760 | 13.436 | 6.392 | 5.044 | 4.439 | 35.217 |
| ICSP | TCSVT 2024 | RGB | 47.285 | **14.488** | 6.629 | 4.632 | 4.321 | <u>32.214</u> |
| SSIF | DSP 2023 | RGB | 47.120 | 13.145 | 6.826 | 4.537 | 4.171 | 38.548 |
| FLWNet | arXiv 2023 | RGB | 37.042 | 8.795 | <u>7.331</u> | 3.395 | 5.252 | 48.275 |
| RetinexMamba | ICONIP 2024 | RGB | 51.565 | 11.168 | 6.792 | <u>4.886</u> | 4.315 | 33.023 |
| URetinex-Net | CVPR 2022 | RGB | 35.815 | 8.098 | 7.231 | 3.324 | 4.271 | 38.843 |
| DIVFusion | Inf. Fusion 2023 | RGB + IR | <u>51.842</u> | 13.009 | 7.214 | 2.052 | <u>3.536</u> | 32.371 |
| DenseFuse | TIP 2019 | RGB + IR | 38.639 | 8.162 | 6.103 | 2.613 | 4.561 | 47.859 |
| U2Fusion | TPAMI 2020 | RGB + IR | 39.871 | 9.465 | 6.529 | 2.902 | 4.994 | 46.372 |
| LENFusion | TIM 2024 | RGB + IR | 13.169 | 13.125 | 7.286 | 3.138 | 3.745 | 32.456 |
| **Ours** | TMM 2026 | RGB + IR | **52.225** | <u>13.835</u> | **7.493** | **5.003** | **3.415** | **31.734** |

</details>

<details>
<summary><b>Ablation study on LLVIP</b> (values as published in the paper)</summary>
<br>

| Setting | EI ↑ | SF ↑ | EN ↑ | AG ↑ | NIQE ↓ | BRISQUE ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Phase 1 output only (stages 1 + 2) | 53.812 | 18.968 | 7.598 | 5.711 | 3.569 | 26.098 |
| I. w/o global feature extraction | 53.515 | 18.969 | 7.582 | 5.610 | 3.530 | 26.177 |
| II. w/o local fuse module | 53.515 | 18.968 | 7.582 | 5.611 | 3.541 | 26.178 |
| III. No swap, no exchange | 53.515 | 18.968 | 7.582 | 5.610 | 3.551 | 26.178 |
| IV. Channel swap instead of channel exchange | 53.515 | 18.969 | 7.582 | 5.611 | 3.561 | 26.179 |
| V. w/o global fuse module | 53.513 | 18.971 | 7.581 | 5.609 | 3.572 | 26.177 |
| VI. One modality as guidance | 53.514 | 18.969 | 7.581 | 5.609 | 3.568 | 26.178 |
| VII. The other modality as guidance | 53.511 | 18.969 | 7.581 | 5.608 | 3.567 | 26.179 |
| VIII. w/o Mamba blocks in reconstruction | 53.513 | 18.970 | 7.580 | 5.610 | 3.754 | 26.178 |
| **Full model** | **54.518** | **19.125** | **7.683** | **5.916** | **3.391** | **26.093** |

The same ablations re-run with this code base are reported in [`REPORT.md`](REPORT.md).

</details>

### Runtime

Frames per second of the full three-stage model on LLVIP images.

| Hardware | 256 × 256 | 512 × 512 | 1024 × 1024 |
|---|:---:|:---:|:---:|
| NVIDIA RTX 4090 (paper) | 61.45 | 53.16 | 29.07 |
| NVIDIA DGX Spark, GB10 (this repository) | TBD | TBD | TBD |

### Visual comparison

<p align="center">
  <img src="assets/qualitative_llvip.png" width="95%" alt="Qualitative comparison on LLVIP">
  <br><em>LLVIP</em>
</p>

<p align="center">
  <img src="assets/qualitative_msrs.png" width="95%" alt="Qualitative comparison on MSRS">
  <br><em>MSRS</em>
</p>

## 🔧 Installation

**1. Clone the repository**

```bash
git clone https://github.com/PaulMahdizadeh123/MMI.git
cd MMI
```

**2. Create an environment and install PyTorch** for your CUDA version (see the [PyTorch install guide](https://pytorch.org/get-started/locally/))

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuda-tag>
```

**3. Install the remaining dependencies**

```bash
pip install -r requirements.txt
```

**4. Verify**

```bash
python -c "import torch, mamba_ssm; print(torch.__version__, torch.cuda.is_available())"
pytest tests/ -q
```

<details>
<summary><b>Building <code>mamba-ssm</code> on aarch64 (NVIDIA DGX Spark, Jetson, Grace)</b></summary>
<br>

Prebuilt `mamba-ssm` wheels on PyPI target x86-64. On ARM systems, build it from source against the installed PyTorch and confirm that the compiled selective-scan extension loads:

```bash
TORCH_CUDA_ARCH_LIST="12.1" CUDA_HOME=/usr/local/cuda \
pip install --no-build-isolation --no-binary causal-conv1d,mamba-ssm causal-conv1d mamba-ssm

python -c "import selective_scan_cuda; print('selective scan: OK')"
```

Set `TORCH_CUDA_ARCH_LIST` to the compute capability of your GPU (12.1 for the GB10 in DGX Spark).

</details>

**Tested environment**

| Component | Version |
|---|---|
| OS / architecture | TODO |
| Python | TODO |
| PyTorch / CUDA | TODO |
| mamba-ssm | TODO |
| GPU | NVIDIA DGX Spark (GB10) |

## 📦 Data Preparation

| Dataset | Used for | Pairs | Source |
|---|---|:---:|---|
| **LOL-v1** | Phase 1 training and validation | 485 / 15 | [Download links (Retinexformer)](https://github.com/caiyuanhao1998/Retinexformer#2-prepare-dataset) |
| **LLVIP** | Phase 2 training (240 pairs), testing (50 pairs) | 15,488 | [Project page](https://bupt-ai-cz.github.io/LLVIP/) |
| **MSRS** | Testing (night-time pairs) | 1,444 | [GitHub](https://github.com/Linfeng-Tang/MSRS) |

Arrange the data as follows:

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

Then check the layout and build the split lists:

```bash
python scripts/prepare_data.py --root data/
```

> [!NOTE]
> LOL-v1 has no infrared images. Following the paper, IR-style counterparts are generated with [PID](https://github.com/fangyuanmao/PID) and are used **only** to compute the bright channel for the illumination prior in phase 1. Real infrared images are used everywhere else.

## 🏛 Model Zoo

| Model | Stages | Training data | Params | Download |
|---|:---:|---|:---:|:---:|
| `phase1_best.pth` | 1 + 2 | LOL-v1 | TBD | TODO |
| `phase2_best.pth` | 3 | LLVIP (240 pairs) | TBD | TODO |

Place both files in `checkpoints/`.

## 🚀 Quick Start

Enhance a folder of aligned RGB-infrared pairs with the full pipeline. Files are matched by name.

```bash
python scripts/infer.py \
    --rgb    path/to/visible/ \
    --ir     path/to/infrared/ \
    --out    results/demo/ \
    --phase1 checkpoints/phase1_best.pth \
    --phase2 checkpoints/phase2_best.pth
```

> [!IMPORTANT]
> The RGB and infrared images must be spatially registered. Misaligned pairs lead to blur and ghosting in the output (Section V of the paper).

## 🏋 Training

**Phase 1** &nbsp; Illumination estimation and corruption restoration on LOL-v1

```bash
python scripts/train.py --config configs/phase1_lolv1.yaml
```

**Phase 2** &nbsp; Multimodal fusion enhancement on LLVIP, with phase 1 frozen

```bash
python scripts/train.py --config configs/phase2_llvip.yaml \
    --phase1 checkpoints/phase1_best.pth
```

Both phases use Adam (β₁ = 0.9, β₂ = 0.999) with a cosine-annealed learning rate. All other hyperparameters are in the configuration files.

> [!TIP]
> Resume an interrupted run with `--resume <checkpoint>`. Monitor training with `tensorboard --logdir runs/`.

## 📈 Evaluation

```bash
# LLVIP (50 test pairs)
python scripts/evaluate.py \
    --phase1 checkpoints/phase1_best.pth --phase2 checkpoints/phase2_best.pth \
    --split  splits/llvip_test50.txt     --out    results/llvip/

# MSRS (50 night-time test pairs)
python scripts/evaluate.py \
    --phase1 checkpoints/phase1_best.pth --phase2 checkpoints/phase2_best.pth \
    --split  splits/msrs_test50.txt      --out    results/msrs/

# Runtime
python scripts/benchmark_fps.py --sizes 256 512 1024
```

Each run writes the enhanced images, a per-image CSV, and a summary JSON with all six metrics.

**Metric conventions.** EI, SF, EN and AG are computed on 8-bit grayscale images, following common infrared-visible fusion benchmarks. NIQE follows the BasicSR implementation; BRISQUE follows IQA-PyTorch (`pyiqa`).

## 🔬 Reproducibility

| Aspect | How it is handled |
|---|---|
| **Test subsets** | The paper evaluates on randomly selected pairs. The exact lists used here are fixed in [`splits/`](splits/), so every reported number can be regenerated. |
| **Sampling spread** | [`REPORT.md`](REPORT.md) also gives results on the full test sets and the mean ± standard deviation over 20 random 50-pair draws. |
| **Open design choices** | Details the paper does not specify (loss weights, fusion colour space, IR-style generation, and others) are listed in [`ASSUMPTIONS.md`](ASSUMPTIONS.md) with the configuration flag that controls each. |
| **Model selection** | Hyperparameters and checkpoints were chosen on a validation split that shares no image with any test list. |
| **Determinism** | Seeds, resolved configurations and commit hashes are stored with each checkpoint. Small numerical differences across GPU architectures are expected. |
| **Runtime** | Throughput depends on hardware; compare FPS only within the same hardware row. |

## 📁 Repository Structure

```
MMI/
├── configs/            Experiment configurations (phase 1, phase 2, ablations)
├── mmllie/
│   ├── models/         Illumination estimator · Mamba-UNet (IISSM, IAI, DSFS) · fusion network (LFL, GFL / MMB)
│   ├── data/           Datasets and augmentation
│   ├── metrics/        EI, SF, EN, AG, NIQE, BRISQUE, PSNR, SSIM
│   ├── losses.py       Enhancement loss (phase 1) and fusion loss (phase 2)
│   └── utils/
├── scripts/            prepare_data · train · evaluate · infer · benchmark_fps · make_figures
├── splits/             Fixed train / validation / test lists
├── tests/              Unit tests
├── ASSUMPTIONS.md      Implementation decisions
├── REPORT.md           Full results, ablations and analysis
└── requirements.txt
```

## ✅ Release Status

- [ ] Model code for all three stages
- [ ] Training code for phase 1 and phase 2
- [ ] Evaluation and runtime benchmarking scripts
- [ ] Fixed split files
- [ ] Pretrained weights
- [ ] Ablation configurations

## 📝 Citation

If you find this work useful, please consider citing the paper and giving the repository a ⭐.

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

## 🙏 Acknowledgements

This implementation builds on the following projects. We thank their authors for releasing their work.

| Project | Used for |
|---|---|
| [Mamba](https://github.com/state-spaces/mamba) · [VMamba](https://github.com/MzeroMiko/VMamba) | Selective state-space models and 2D scanning |
| [RetinexMamba](https://github.com/YhuoyuH/RetinexMamba) · [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) | Retinex-based illumination estimation and restoration |
| [MambaDFuse](https://github.com/Lizhe1228/MambaDFuse) · [SwinFusion](https://github.com/Linfeng-Tang/SwinFusion) | Multimodal fusion design and fusion losses |
| [PID](https://github.com/fangyuanmao/PID) | Infrared-style image generation |
| [BasicSR](https://github.com/XPixelGroup/BasicSR) · [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) | Training utilities and image-quality metrics |
| [LOL](https://daooshee.github.io/BMVC2018website/) · [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) · [MSRS](https://github.com/Linfeng-Tang/MSRS) | Datasets |

## 📄 License

This project is released under the [MIT License](LICENSE). Datasets and third-party code remain subject to their own licences.

## 📬 Contact

For questions and bug reports, please open a [GitHub issue](https://github.com/PaulMahdizadeh123/MMI/issues). For other enquiries, contact Mohammad Mahdizadeh at 20110720115@fudan.edu.cn.

<div align="center">
<br>
<a href="#top">Back to top ↑</a>
</div>
