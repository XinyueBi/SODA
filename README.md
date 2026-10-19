<h2 align="center"><em>SODA: Selective Optimization with Deferred BN Alignment for Efficient Dataset Distillation</em></h2>

<p align="center">
  <strong>
    Xinyue Bi<sup>*1</sup>, Jiacheng Cui<sup>*1</sup>, Yaxin Luo<sup>1</sup>, Xinyi Shang<sup>2</sup>, Jiacheng Liu<sup>1</sup>, Xiaohan Zhao<sup>1</sup>, Zhiqiang Shen<sup>†1</sup>
  </strong>
</p>

<p align="center">
  <sup>1</sup>VILA Lab, MBZUAI &emsp;&emsp; <sup>2</sup>University College London
</p>

<p align="center">
  <sup>*</sup>Equal Contribution &emsp;&emsp; <sup>†</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/NeurIPS-2026-8A2BE2" alt="NeurIPS 2026"></a>
  <!-- TODO: arXiv badge -->
  <a href="https://drive.google.com/file/d/1lKGQf-w9b79r1g0AE_sxl7yXDSNgcZMW/view"><img src="https://img.shields.io/badge/GoogleDrive-Patches-blue?logo=google-drive&logoColor=white" alt="Patches"></a>
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.4.1">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/github/stars/XinyueBi/SODA" alt="GitHub stars">
</p>

## 📰 News

- 🎉 **SODA** has been accepted at **[NeurIPS 2026](https://neurips.cc/)**!
- 🚀 **[2026-10]** Code released: teacher training, image synthesis, soft-label generation and student evaluation scripts for all 15 benchmark settings, together with the [initial patches](https://drive.google.com/file/d/1lKGQf-w9b79r1g0AE_sxl7yXDSNgcZMW/view).

## 🔗 Table of Contents

- [Overview](#-overview)
  - [Contributions](#-contributions)
  - [How SODA Works](#-how-soda-works)
  - [Efficiency](#-efficiency)
  - [Main Results](#-main-results)
- [Installation](#-installation)
- [Running SODA](#-running-soda)
- [Reproduction Settings](#-reproduction-settings)
- [Distilled Images](#-distilled-images)
- [Citation](#-citation)

## 🚀 Overview

Decoupled dataset distillation methods such as SRe<sup>2</sup>L, G-VBSM and FADRM synthesize compact datasets by matching the BatchNorm (BN) statistics of pre-trained teachers. Modern networks contain many BN layers, and aligning every one of them at every iteration is both **expensive** and **unnecessary**: not all BN layers provide equally informative supervision. We propose **SODA** (**S**elective **O**ptimization with **D**eferred BN **A**lignment), a plug-in framework that *defers* BN alignment until class-discriminative structure has formed, and then *selects* only the most informative BN layers to align. SODA improves both distillation efficiency and synthetic data quality. It achieves state-of-the-art results on CIFAR-100, Tiny-ImageNet, ImageNet-1K and its subsets, surpassing FADRM+ by **+1.6%** on ImageNet-1K IPC=10 (ResNet-18) while being **1.54×** faster.

<p align="center">
  <img src="./img/pipeline.png" width="95%" alt="Overview of SODA">
</p>

<p align="center"><em>
  <b>Phase I</b> (0 → αT): BN alignment is deferred and the image is optimised with cross-entropy on the fast teacher only.
  <b>Phase II</b> (αT → T): the full teacher ensemble is used with Selective BN Alignment, which scores every BN layer by its normalised mean-variance mismatch and aligns the smallest subset that reaches coverage ρ; scores are recomputed every Δ iterations.
</em></p>

### ⭐ Contributions

- 🔍 **Two overlooked bottlenecks of BN alignment**
  The backward pass of BN alignment is memory-bandwidth-bound and accounts for about **40%** of backward latency, regardless of batch size, network depth or dataset scale. Aligning *all* BN layers also over-constrains the synthetic distribution, much like an overly large weight decay.

- ⏳ **Deferred + 🎯 Selective BN Alignment**
  A plug-in framework that removes redundant BN alignment in the *temporal* dimension (skip it early in optimisation) and the *spatial* dimension (align only the most mismatched layers), with negligible implementation overhead.

- 📈 **State-of-the-art accuracy at lower cost**
  Best results in the majority of settings across five benchmarks and three student architectures, while cutting ImageNet-1K synthesis from 15.1 h (FADRM+) to **9.8 h**.

### 🧠 How SODA Works

**⏳ Deferred BN Alignment.** Early in optimisation the cross-entropy gradient dominates the BN gradient by orders of magnitude, and BN alignment only pulls the images toward the teacher's running statistics before semantic structure exists. SODA therefore switches the BN loss off for the first αT of the T iterations, using only the fast teacher f<sub>fast</sub> (ResNet-18). BN alignment and the full teacher ensemble are added afterwards:

```math
\mathcal{L}^{(t)} =
\begin{cases}
\mathcal{L}_{\mathrm{CE}}^{(t)} & t < \lfloor \alpha T \rfloor \\
\mathcal{L}_{\mathrm{CE}}^{(t)} + \lambda\, \mathcal{L}_{\mathrm{BN}}^{(t)} & t \ge \lfloor \alpha T \rfloor
\end{cases}
```

**🎯 Selective BN Alignment.** At each active iteration every BN layer *l* is scored by the normalised mismatch between the synthetic batch statistics and the teacher's running statistics:

```math
s_l^{(t)} = \frac{1}{C_l} \sum_{c=1}^{C_l} \left( \frac{\left|\mu_l^{(t)}(c) - \mu_l^{\mathrm{run}}(c)\right|}{\sqrt{\sigma_l^{2,\mathrm{run}}(c) + \varepsilon}} + \frac{\left|\sigma_l^{2,(t)}(c) - \sigma_l^{2,\mathrm{run}}(c)\right|}{\sqrt{\sigma_l^{2,\mathrm{run}}(c) + \varepsilon}} \right)
```

Layers are ranked by score, and the smallest set *S*<sup>(t)</sup> whose scores cover a fraction ρ of the total is aligned. The loss is rescaled to keep its magnitude, and the selection is reused for Δ iterations:

```math
\mathcal{L}_{\mathrm{BN}}^{(t)} = \frac{L}{|\mathcal{S}^{(t)}|} \sum_{l \in \mathcal{S}^{(t)}} r_l^{(t)}
```

Alignment on the selected layers propagates to the unselected ones, because BN alignment gradients across layers are largely correlated (Proposition 1 in the paper).

| Paper | `recover/recover.py` flag |
|---|---|
| skip ratio α (end of the BN-skip window) | `--bn-skip-ratio-end` |
| coverage ratio ρ | `--bn-selection-coverage` |
| score interval Δ | `--bn-score-interval` |
| mean + variance score | `--bn-score-type mismatch_only` |
| coverage-based selection | `--bn-selection-mode coverage` |

### ⚡ Efficiency

Per-image generation time and total generation time for the ImageNet-1K IPC=50 set:

| Method | Time / image (s) | Total time (h) |
|---|---:|---:|
| G-VBSM | 17.28 | 240.0 |
| CV-DD | 8.20 | 113.9 |
| EDC | 4.99 | 68.1 |
| FADRM+ | 1.09 | 15.1 |
| **SODA** | **0.71** | **9.8** |

SODA is **1.54×** faster than FADRM+ and about **7×** faster than EDC, while also being more accurate.

### 📊 Main Results

Top-1 accuracy (%) of students trained on SODA-distilled data (Table 2 of the paper; the full comparison with RDED, EDC, DELT and FADRM+ is in the paper). Students are trained for 1,000 epochs on CIFAR-100 and Tiny-ImageNet IPC=1, and for 300 epochs elsewhere.

| Dataset | IPC | ResNet-18 | ResNet-50 | ResNet-101 |
|---|:---:|:---:|:---:|:---:|
| **CIFAR-100** | 1 | 41.4 ± 0.4 | 43.5 ± 0.3 | 41.4 ± 0.7 |
| | 10 | 68.5 ± 0.4 | 69.5 ± 0.1 | 69.6 ± 0.4 |
| | 50 | 72.2 ± 0.2 | 72.8 ± 0.1 | 73.1 ± 0.2 |
| **Tiny-ImageNet** | 1 | 42.8 ± 0.5 | 41.2 ± 0.2 | 43.5 ± 0.4 |
| | 10 | 53.9 ± 0.3 | 55.5 ± 0.3 | 55.9 ± 0.1 |
| | 50 | 60.0 ± 0.2 | 61.6 ± 0.4 | 61.4 ± 0.9 |
| **ImageNette** | 1 | 41.1 ± 0.7 | 34.3 ± 0.9 | 29.9 ± 0.5 |
| | 10 | 70.9 ± 0.4 | 69.8 ± 1.3 | 66.5 ± 0.2 |
| | 50 | 85.8 ± 0.1 | 86.3 ± 0.1 | 86.1 ± 0.1 |
| **ImageWoof** | 1 | 30.6 ± 1.5 | 28.0 ± 0.9 | 25.8 ± 0.5 |
| | 10 | 57.7 ± 0.4 | 53.7 ± 0.9 | 50.3 ± 0.9 |
| | 50 | 74.1 ± 0.6 | 74.9 ± 0.2 | 73.6 ± 0.2 |
| **ImageNet-1K** | 1 | 17.6 ± 0.4 | 23.4 ± 0.1 | 19.7 ± 1.2 |
| | 10 | 52.3 ± 0.3 | 58.3 ± 0.4 | 58.7 ± 0.7 |
| | 50 | 62.5 ± 0.3 | 67.9 ± 0.1 | 68.5 ± 0.1 |

## 🔧 Installation

### 📦 Step 1: Clone the repository

```bash
git clone https://github.com/XinyueBi/SODA.git
cd SODA
```

### 🧪 Step 2: Create the conda environment

```bash
conda env create -f environment.yml
conda activate SODA
```

The code runs with Python 3.10, PyTorch 2.4.1 and torchvision 0.19.1 on CUDA 12.1.

> ✅ **No PyTorch source edits needed.** SRe<sup>2</sup>L-style code (including FADRM) asks you to patch `torch/utils/data/_utils/fetch.py` so that FKD training can replay saved batches. SODA applies this patch at runtime in `relabel/utils_fkd.py`.

### 📁 Step 3: Download the required files

- 🔗 [**Initial patches**](https://drive.google.com/file/d/1lKGQf-w9b79r1g0AE_sxl7yXDSNgcZMW/view) (`patches.tar.gz`). Every synthetic image starts from a real patch selected from the training set. The patch set used by each setting is listed in [Reproduction Settings](#-reproduction-settings).
- 🔗 **CIFAR-100 IPC=1 only:** the CIFAR-100 teacher pool released with [FADRM](https://github.com/Jiacheng8/FADRM) (see the pretrained models in its README): `ResNet18.pth`, `Densenet121.pth`, `MobileNetV2.pth` and `ShuffleNetV2_0_5.pth`. Place them in `Main_Data_Path/pretrained_models/cifar100_fadrm/`. All other teachers are trained with the scripts below.

### 📝 Step 4: Set the paths in `config.sh`

| Variable | Content |
|---|---|
| `train_data_dir` | Real training sets: `<train_data_dir>/<dataset>/train/<class>/*`. Only needed to train teachers. |
| `val_dir` | Real test sets: `<val_dir>/<dataset>/<class>/*`. |
| `patch_dir` | The extracted patches, i.e. the folder that contains the `<dataset>/` directories: `<patch_dir>/<dataset>/<patch set>/<class:05d>/class<class:05d>_id<image id:05d>.jpg`. |
| `Main_Data_Path` | Output root for teachers, synthetic images, soft labels and student checkpoints. |

`<dataset>` is one of `cifar100`, `tiny_imagenet`, `imagenet-nette`, `imagewoof`, `imagenet1k`. All data folders use the torchvision `ImageFolder` layout, and class folders must sort in the standard class order.

## 🧪 Running SODA

SODA has four stages. Every stage is skipped when its output already exists.

| Stage | Code | What it does |
|---|---|---|
| 🏋 **squeeze** | `squeeze/` | Trains the teacher pool (ResNet-18, DenseNet-121, MobileNetV2, ShuffleNetV2) on the real training set. |
| 🧬 **recover** | `recover/recover.py` | Synthesises the images with Deferred + Selective BN Alignment, starting from real patches. One teacher per iteration in round robin; four stages of 500 iterations, with `x ← 0.5·x + 0.5·patch` between stages. |
| 🏷 **relabel** | `relabel/relabel.py` | Saves the crops, flips, CutMix parameters and averaged teacher logits of every batch of every epoch (FKD soft labels). |
| 📊 **validate** | `validate/train_fkd.py` | Trains a ResNet-18/50/101 student from scratch on the soft labels (KL, temperature 20, AdamW) and reports top-1 on the real test set. |

### 🏋 Step 1: Train the teachers

Each teacher run (one pool, one number of epochs) has its own script in `squeeze/scripts/<dataset>/`. The run used by each setting is listed in [Reproduction Settings](#-reproduction-settings).

```bash
# only the runs a setting needs, e.g. ImageWoof IPC=1 and ImageNet-1K
GPU=0 bash squeeze/scripts/imagewoof/train_all_rc_e10.sh
GPUS=0,1,2,3 bash squeeze/scripts/imagenet1k/train_all_rc_e90.sh            # 4-GPU DDP
GPU=0 ARCHS="resnet18" bash squeeze/scripts/cifar100/train_all_rc_e50.sh    # a single teacher

# every run of a dataset
GPU=0 bash squeeze/scripts/train_teachers.sh cifar100
GPU=0 bash squeeze/scripts/train_teachers.sh tiny_imagenet
GPU=0 bash squeeze/scripts/train_teachers.sh imagenet-nette
GPU=0 GPUS=0,1,2,3 bash squeeze/scripts/train_teachers.sh imagewoof          # 300-epoch run uses 4-GPU DDP
GPUS=0,1,2,3 bash squeeze/scripts/train_teachers.sh imagenet1k               # 4-GPU DDP
```

Checkpoints go to `Main_Data_Path/pretrained_models/<dataset>/<arch>_e<epochs>_rc/snapshots/<Arch>_ep<NNNN>.pth`, and logs to `logs/squeeze/`. The four teachers of a run share one config, `squeeze/configs/<dataset>_resnet18_e<epochs>_randomcrop.yml`; the scripts select the architecture with `--model`.

<details>
<summary>Train a single teacher by hand</summary>

```bash
python squeeze/train.py --config squeeze/configs/cifar100_resnet18_e50_randomcrop.yml --model DenseNet121 \
    --snapshot-epochs 50 --train-dir <train_data_dir>/cifar100/train --val-dir <val_dir>/cifar100 \
    --output-dir <Main_Data_Path>/pretrained_models/cifar100/densenet121_e50_rc
```

</details>

### 🧬 Step 2: Recover → relabel → validate

Each script in `scripts/<dataset>/` runs recover, relabel and validate for one cell of the results table:

```bash
# all three students, seed 0
GPU=0 bash scripts/cifar100/ipc10.sh

# one student, three seeds
GPU=0 STUDENTS="ResNet50" SEEDS="0 1 2" bash scripts/cifar100/ipc10.sh

# only re-train students on existing images and labels
GPU=0 STAGES="validate" bash scripts/imagewoof/ipc50.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | `0` | GPU used by all stages. |
| `STAGES` | `recover relabel validate` | Stages to run. |
| `STUDENTS` | every student in the script | Any subset of `ResNet18 ResNet50 ResNet101`. |
| `SEEDS` | `0` | Student seeds. The synthetic images and soft labels are shared across seeds. |
| `WANDB` | `0` | `1` logs the validate runs to the Weights & Biases project `SODA`. |
| `SODA_CONFIG` | `./config.sh` | Alternative path file. |

Logs go to `logs/<dataset>/`; the best top-1 of each student is printed when its run finishes.

**ImageNet-1K.** Some ImageNet-1K columns come from a different synthetic set:

| IPC | ResNet-18 | ResNet-50 / ResNet-101 |
|---|---|---|
| 1 | `ipc1.sh` | `ipc1.sh` |
| 10 | `ipc10.sh` (BN coverage 0.6) | `ipc10_cov05.sh`: image ids 0–9 of the `ipc50_cov05.sh` set, so run `ipc50_cov05.sh` first |
| 50 | `ipc50_cov05.sh` (offline teachers, soft labels from the ResNet-18 teacher) | `ipc50.sh` (torchvision teachers) |

> 💾 **Disk space.** Soft labels are stored for every epoch; at IPC=50 they take about 30 GB for ImageNet-1K. Delete `Main_Data_Path/generated_data/new_labels/...` once the students are trained.

<details>
<summary>Repository structure</summary>

```
SODA/
├── config.sh                  # data / output paths (edit first)
├── environment.yml
├── models/                    # CIFAR / Tiny-ImageNet ResNet, DenseNet, MobileNetV2, ShuffleNetV2
├── squeeze/                   # teacher training
│   ├── train.py, train_multi_gpu.py
│   ├── configs/               # one ResNet-18 config per teacher run
│   └── scripts/
│       ├── squeeze.sh         # teacher-training driver
│       ├── train_teachers.sh  # every teacher run of one dataset
│       └── <dataset>/train_all_rc_e<epochs>.sh   # one teacher run
├── recover/                   # SODA image synthesis
├── relabel/                   # FKD soft labels
├── validate/                  # student training / evaluation
└── scripts/
    ├── pipeline.sh            # recover -> relabel -> validate driver
    ├── cifar100/ipc{1,10,50}.sh
    ├── tiny_imagenet/ipc{1,10,50}.sh
    ├── imagenet-nette/ipc{1,10,50}.sh
    ├── imagewoof/ipc{1,10,50}.sh
    └── imagenet1k/ipc1.sh ipc10.sh ipc10_cov05.sh ipc50.sh ipc50_cov05.sh
```

</details>

## 📐 Reproduction Settings

The scripts use the settings of our runs, taken from their logs.

<details>
<summary><b>Teachers</b></summary>

Unless noted, every pool has four teachers: ResNet-18, DenseNet-121, MobileNetV2 and ShuffleNetV2 (1.0×). They are trained with SGD (lr 0.1, momentum 0.9, weight decay 1e-4), a cosine schedule to 0 and RandomCrop + horizontal flip: pad-4 crops at 32/64 px, and `Resize(256)` + 224 crop at 224 px. The checkpoint at the listed epoch is used.

| Dataset | IPC | Teacher epochs (checkpoint) | GPUs × batch per GPU | Script (`squeeze/scripts/`) |
|---|---|---|---|---|
| CIFAR-100 | 1 | FADRM CIFAR-100 pool (ShuffleNetV2 0.5×) | – | – |
| CIFAR-100 | 10, 50 | 50 | 1 × 128 | `cifar100/train_all_rc_e50.sh` |
| Tiny-ImageNet | 1 | 20; ResNet-18, MobileNetV2 and ShuffleNetV2 only | 1 × 128 | `tiny_imagenet/train_all_rc_e20.sh` |
| Tiny-ImageNet | 10, 50 | 50 | 1 × 128 | `tiny_imagenet/train_all_rc_e50.sh` |
| ImageNette | 1, 10 | epoch-10 checkpoint of a 50-epoch run | 1 × 128 | `imagenet-nette/train_all_rc_e50.sh` |
| ImageNette | 50 | 300 | 1 × 128 | `imagenet-nette/train_all_rc_e300.sh` |
| ImageWoof | 1 | 10 | 1 × 128 | `imagewoof/train_all_rc_e10.sh` |
| ImageWoof | 10 | 30 | 1 × 256 (DenseNet-121: 128) | `imagewoof/train_all_rc_e30.sh` |
| ImageWoof | 50 | 300 | 4 × 64, lr 0.1 | `imagewoof/train_all_rc_e300.sh` |
| ImageNet-1K | 1, 10 | 90 | 4 × 128, lr 0.4 | `imagenet1k/train_all_rc_e90.sh` |
| ImageNet-1K | 50 | ResNet-18 student: 90 (`ipc50_cov05.sh`); ResNet-50/101 students: torchvision ImageNet-1K weights (`ipc50.sh`) | 4 × 128, lr 0.4 | `imagenet1k/train_all_rc_e90.sh` |

</details>

<details>
<summary><b>Shared hyperparameters</b></summary>

| Stage | Setting | Value |
|---|---|---|
| recover | optimisation | 4 stages × 500 iterations at the native resolution (32 / 64 / 224) |
| | optimiser | Adam, betas (0.5, 0.9), lr 0.25, cosine decay over the 2000 iterations |
| | classes per batch | 100 (CIFAR-100, Tiny-ImageNet, ImageNet-1K), 10 (ImageNette, ImageWoof) |
| | teachers | one teacher per iteration, round robin; mixed precision |
| | augmentation | RandomResizedCrop (scale `[s_min, 1]`, below) + flip, random shift of up to 4 px (32 / 64 px) or 32 px (224 px) |
| | BN loss | `r_bn` 0.01, first BN layer weighted ×10 |
| | data residual | `x <- 0.5 * x + 0.5 * patch` between stages (`alpha` 0.5) |
| | BN-skip window | iterations 0–1199 (first 60%): cross-entropy only, ResNet-18 teacher only |
| | BN-layer score | mean over channels of `abs(mu_batch - mu_run) / sigma_run + abs(var_batch - var_run) / sigma_run` |
| | BN-layer selection | top-scored layers until their score reaches the coverage `rho` (below), at least 1 layer; BN loss × `#layers / #selected` |
| | score refresh | every 5 BN iterations of a teacher |
| relabel | soft labels | mean logits of the teacher pool; teachers in train mode (BN statistics of the synthetic batch) |
| | augmentation | RandomResizedCrop (scale `[s_min, 1]`, below) + flip, CutMix (alpha 1) |
| | storage | one set per student epoch, fp16, batch sampler seed 42 |
| validate | students | ResNet-18/50/101; 3×3-stem CIFAR ResNets at 32 / 64 px, torchvision ResNets at 224 px |
| | optimiser | AdamW, weight decay 0.01 (none on biases and BN), gradient accumulation 1 |
| | schedule | `lr * 0.5 * (1 + cos(pi * epoch / (eta * epochs)))`, so the lr ends at half of its peak when eta = 2 |
| | loss | KL divergence to the soft labels at temperature 20 |
| | evaluation | best top-1 on the real test set; tested every 10 epochs (CIFAR-100; ImageNet-1K except the IPC-50 ResNet-50/101 runs), otherwise every 10th epoch of the last 20% of training (`--simple`) |

</details>

<details>
<summary><b>Per-setting hyperparameters</b></summary>

`rho` is the BN coverage and `s_min` the lower bound of the RandomResizedCrop scale. The relabel and validate stages share the batch size and the number of epochs. lr / eta are given for the ResNet-18, ResNet-50 and ResNet-101 students.

| Dataset | IPC | Script | Patch set | `rho` | Recover `s_min` | Relabel `s_min` | Batch | Epochs | ResNet-18 | ResNet-50 | ResNet-101 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-100 | 1 | `cifar100/ipc1.sh` | `new` | 0.5 | 0.2 | 0.08 | 16 | 1000 | 5e-4 / 2 | 5e-4 / 2 | 5e-4 / 2 |
| CIFAR-100 | 10 | `cifar100/ipc10.sh` | `new` | 0.5 | 0.2 | 0.2 | 16 | 1000 | 5e-4 / 2 | 5e-4 / 2 | 5e-4 / 1 |
| CIFAR-100 | 50 | `cifar100/ipc50.sh` | `medium` (a) | 0.5 | 0.2 | 0.2 | 16 | 1000 | 1e-3 / 1 | 1e-3 / 1 | 1e-4 / 1 |
| Tiny-ImageNet | 1 | `tiny_imagenet/ipc1.sh` | `medium` | 0.5 | 0.2 | 0.08 | 16 | 1000 | 1e-3 / 2 | 5e-4 / 2 | 1e-4 / 2 |
| Tiny-ImageNet | 10 | `tiny_imagenet/ipc10.sh` | `medium` | 0.5 | 0.2 | 0.08 | 100 | 300 | 1e-3 / 2 | 5e-4 / 2 | 5e-4 / 2 |
| Tiny-ImageNet | 50 | `tiny_imagenet/ipc50.sh` | `medium` | 0.5 | 0.2 | 0.08 | 16 | 300 | 1e-3 / 1 | 5e-4 / 1 | 5e-4 / 1 |
| ImageNette | 1 | `imagenet-nette/ipc1.sh` | `medium` | 0.5 | 0.08 | 0.08 | 10 | 300 | 5e-4 / 2 | 5e-4 / 2 | 5e-4 / 2 |
| ImageNette | 10 | `imagenet-nette/ipc10.sh` | `medium` | 0.5 | 0.08 | 0.08 | 16 | 300 | 5e-4 / 1 | 5e-4 / 1 | 5e-4 / 2 |
| ImageNette | 50 | `imagenet-nette/ipc50.sh` | `medium` | 0.5 | 0.08 | 0.08 | 10 | 300 | 1e-3 / 1 | 5e-4 / 1 | 5e-4 / 1 |
| ImageWoof | 1 | `imagewoof/ipc1.sh` | `medium` | 0.5 | 0.08 | 0.08 | 10 | 300 | 5e-4 / 2 | 5e-4 / 2 | 5e-4 / 2 |
| ImageWoof | 10 | `imagewoof/ipc10.sh` | `new_cr4` (b) | 0.5 | 0.08 | 0.08 | 10 | 300 | 5e-4 / 1 | 5e-4 / 1 | 5e-4 / 1 |
| ImageWoof | 50 | `imagewoof/ipc50.sh` | `cr4` | 0.5 | 0.08 | 0.08 | 10 | 300 | 1e-3 / 2 | 5e-4 / 1 | 5e-4 / 1 |
| ImageNet-1K | 1 | `imagenet1k/ipc1.sh` | `medium` | 0.6 | 0.08 | 0.08 | 16 | 300 | 1e-3 / 2 | 5e-4 / 2 | 5e-4 / 2 |
| ImageNet-1K | 10 | R18: `imagenet1k/ipc10.sh`; R50/R101: `imagenet1k/ipc10_cov05.sh` (c) | `medium` | R18: 0.6; R50/R101: 0.5 | 0.08 | 0.08 | 16 | 300 | 1e-3 / 2 | 5e-4 / 2 | 3e-4 / 2 |
| ImageNet-1K | 50 | R18: `imagenet1k/ipc50_cov05.sh` (d); R50/R101: `imagenet1k/ipc50.sh` | R18: `medium`; R50/R101: `new` | 0.5 | 0.08 | 0.08 | 16 | 300 | 1e-3 / 1 | 1e-3 / 1 | 5e-4 / 1 |

- **(a)** The first ResNet-50/101 runs used a set recovered from the `new` patches. The other runs used `medium`.
- **(b)** The first ResNet-50 run used a set recovered from the `cr4` patches. The other runs used `new_cr4`.
- **(c)** Image ids 0–9 of every class of the `ipc50_cov05.sh` set. Each image id is optimised independently, so this equals a separate IPC-10 recover.
- **(d)** Soft labels from the ResNet-18 teacher only. `ipc50.sh` uses all four torchvision teachers for both recover and relabel.
- **Batch sizes:** ImageNette IPC 1 has 10 images, so relabel and validate see a single batch per epoch.

</details>

<details>
<summary><b>Re-runs with these scripts</b></summary>

Top-1 accuracy (%) from our runs with the settings above. Each entry is the mean ± std (population std) of three runs: the original run, and two runs with student seeds 0 and 1. Each run reports its best evaluated top-1. The two additional runs regenerate the soft labels; they reuse the original synthetic set where it was kept and otherwise recover a new one with the same settings.

| Dataset | IPC | ResNet-18 | ResNet-50 | ResNet-101 |
|---|---|---|---|---|
| CIFAR-100 | 1 | 41.3 ± 0.1 | 43.5 ± 0.3 | 41.4 ± 0.7 |
| | 10 | 68.8 ± 0.2 | 69.5 ± 0.1 | 69.9 ± 0.3 |
| | 50 | 72.2 ± 0.1 | 72.8 ± 0.1 | 73.1 ± 0.2 |
| Tiny-ImageNet | 1 | 42.8 ± 0.5 | 41.2 ± 0.2 | 43.5 ± 0.4 |
| | 10 | 53.9 ± 0.3 | 55.5 ± 0.3 | 55.9 ± 0.1 |
| | 50 | 60.0 ± 0.2 | 61.6 ± 0.4 | 61.4 ± 0.9 |
| ImageNette | 1 | 41.1 ± 0.7 | 34.3 ± 0.9 | 29.9 ± 0.5 |
| | 10 | 70.9 ± 0.4 | 69.9 ± 1.3 | 66.5 ± 0.2 |
| | 50 | 85.8 ± 0.1 | 86.3 ± 0.0 | 86.1 ± 0.0 |
| ImageWoof | 1 | 30.6 ± 1.5 | 28.0 ± 0.9 | 25.8 ± 0.5 |
| | 10 | 57.0 ± 0.4 | 53.4 ± 1.2 | 50.3 ± 0.9 |
| | 50 | 74.1 ± 0.6 | 74.9 ± 0.2 | 73.6 ± 0.2 |
| ImageNet-1K | 1 | 18.4 ± 1.3 | 23.4 ± 0.1 | 19.7 ± 1.2 |
| | 10 | 52.2 ± 0.3 | 58.3 ± 0.4 | 58.7 ± 0.7 |
| | 50 | 62.7 ± 0.1 | 67.9 ± 0.1 | 68.5 ± 0.1 |

The recover stage is not seeded, so a new run produces a different synthetic set and the numbers vary within roughly the reported spread. Pass `--seed` to `recover/recover.py` to fix the jitter offsets.

</details>

## 🎨 Distilled Images

SODA produces synthetic images with clean backgrounds, well-defined foreground objects and rich class-discriminative features.

<table>
  <tr>
    <td align="center"><img src="./img/vis_cifar100.jpg" width="100%"><br><b>CIFAR-100</b></td>
    <td align="center"><img src="./img/vis_tiny_imagenet.jpg" width="100%"><br><b>Tiny-ImageNet</b></td>
    <td align="center"><img src="./img/vis_imagenet1k.jpg" width="100%"><br><b>ImageNet-1K</b></td>
  </tr>
  <tr>
    <td align="center"><img src="./img/vis_imagenette.jpg" width="100%"><br><b>ImageNette</b></td>
    <td align="center"><img src="./img/vis_imagewoof.jpg" width="100%"><br><b>ImageWoof</b></td>
    <td></td>
  </tr>
</table>

## 🙏 Acknowledgements

This code builds on [SRe<sup>2</sup>L](https://github.com/VILA-Lab/SRe2L) (recover / FKD relabel / validate), [RDED](https://github.com/LINs-lab/RDED) (patch initialisation) and [FADRM](https://github.com/Jiacheng8/FADRM) (data-residual matching).

## 📄 License

This project is released under the [MIT License](LICENSE).

## 📚 Citation

If you find this repository helpful for your research, please consider citing our work:

```bibtex
@inproceedings{bi2026soda,
  title     = {{SODA}: Selective Optimization with Deferred {BN} Alignment for Efficient Dataset Distillation},
  author    = {Bi, Xinyue and Cui, Jiacheng and Luo, Yaxin and Shang, Xinyi and Liu, Jiacheng and Zhao, Xiaohan and Shen, Zhiqiang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
