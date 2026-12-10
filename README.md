<!--
  BEFORE PUBLISHING: search for "TODO" and replace each one.
    1. Checkpoint download links                    -> after uploading the weights
    2. Tested environment table                     -> from requirements.txt
    3. Script arguments, config names, data layout  -> check against the final code
    4. Release date in "News" and the boxes under "Release status"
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
  <a href="#-installation"><b>Installation</b></a> &nbsp;|&nbsp;
  <a href="#-model-zoo"><b>Model Zoo</b></a> &nbsp;|&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;|&nbsp;
  <a href="#-training"><b>Training</b></a> &nbsp;|&nbsp;
  <a href="#-evaluation"><b>Evaluation</b></a> &nbsp;|&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<br>

> **TL;DR** &nbsp; Given a low-light RGB image and an aligned infrared image, the framework first brightens the RGB image, then repairs the degradation that brightening exposes, and finally fuses infrared detail into the darkest regions while keeping natural colour.

<details>
<summary><b>Abstract</b></summary>
<br>

Enhancing a single RGB image often fails where the scene is almost completely dark, because the detail is simply not present in the input. RGB-infrared methods can recover that detail, but they tend to produce uneven exposure, washed-out colour and an "infrared look". This work proposes a three-stage progressive-recovery framework built on Mamba state-space models. A lightweight network estimates illumination from both modalities; a Mamba-UNet restores the corruption introduced by brightening; and a CNN-Mamba encoder-decoder with local and global cross-modal fusion integrates complementary infrared information. The framework is evaluated on the LLVIP and MSRS benchmarks; experimental results are reported in the paper.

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

| Model | Stages | Training data | Download |
|---|:---:|---|:---:|
| `phase1_best.pth` | 1 + 2 | LOL-v1 | TODO |
| `phase2_best.pth` | 3 | LLVIP (240 pairs) | TODO |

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
```

Each run writes the enhanced images, a per-image CSV, and a summary JSON with the six no-reference metrics used in the paper:

| Metric | Measures | Better |
|---|---|:---:|
| **EI** · Edge Intensity | Contrast at edges | ↑ |
| **SF** · Spatial Frequency | Overall activity and fine detail | ↑ |
| **EN** · Entropy | Information content | ↑ |
| **AG** · Average Gradient | Sharpness | ↑ |
| **NIQE** | Deviation from natural-scene statistics | ↓ |
| **BRISQUE** | Perceptual naturalness | ↓ |

**Metric conventions.** EI, SF, EN and AG are computed on 8-bit grayscale images, following common infrared-visible fusion benchmarks. NIQE follows the BasicSR implementation; BRISQUE follows IQA-PyTorch (`pyiqa`).

For quantitative and qualitative results, please refer to the [paper](https://doi.org/10.1109/TMM.2025.3623502).

## 🔬 Reproducibility

| Aspect | How it is handled |
|---|---|
| **Test subsets** | The paper evaluates on randomly selected pairs. The exact lists used here are fixed in [`splits/`](splits/), so every evaluation can be repeated on the same images. |
| **Open design choices** | Details the paper does not specify (loss weights, fusion colour space, IR-style generation, and others) are listed in [`ASSUMPTIONS.md`](ASSUMPTIONS.md) with the configuration flag that controls each. |
| **Model selection** | Hyperparameters and checkpoints were chosen on a validation split that shares no image with any test list. |
| **Determinism** | Seeds, resolved configurations and commit hashes are stored with each checkpoint. Small numerical differences across GPU architectures are expected. |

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
├── scripts/            prepare_data · train · evaluate · infer
├── splits/             Fixed train / validation / test lists
├── tests/              Unit tests
├── ASSUMPTIONS.md      Implementation decisions
└── requirements.txt
```

## ✅ Release Status

- [ ] Model code for all three stages
- [ ] Training code for phase 1 and phase 2
- [ ] Evaluation scripts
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
