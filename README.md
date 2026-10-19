# SODA: Selective Optimization with Deferred BN Alignment for Efficient Dataset Distillation

Xinyue Bi\*, Jiacheng Cui\*, Yaxin Luo, Xinyi Shang, Jiacheng Liu, Xiaohan Zhao, Zhiqiang Shen

**NeurIPS 2026** · \* equal contribution

<!-- TODO: arXiv link -->

Official code of **SODA**, a dataset distillation method. SODA synthesizes a small dataset from a pool of pre-trained teachers and trains students on it with soft labels.

SODA's recover stage adds two things to BatchNorm-statistics matching with data-residual patch initialisation:

- **BN-skip window.** For the first 60% of the optimisation budget the BN loss is dropped. Only the cross-entropy of a fixed ResNet-18 teacher is optimised during this window.
- **Adaptive BN-layer selection.** After the window, every BN layer of the current teacher is scored by its normalised mean/variance mismatch on the current batch. Only the smallest set of top-scored layers that covers a fixed fraction of the total score (50%; 60% for two ImageNet-1K settings) is matched. The scores are refreshed every 5 iterations, and the BN loss is rescaled by `#layers / #selected`.

## Pipeline

```
squeeze  ->  recover  ->  relabel  ->  validate
teachers     synthetic    FKD soft     student training on the
             images       labels       synthetic set + evaluation
```

| Stage | Code | What it does |
|---|---|---|
| squeeze | `squeeze/train.py`, `squeeze/train_multi_gpu.py` | Trains the teacher pool (ResNet-18, DenseNet-121, MobileNetV2, ShuffleNetV2) on the real training set. |
| recover | `recover/recover.py` | Optimises each image from a real patch. It uses cross-entropy plus selected-layer BN matching over the teacher pool, one teacher per iteration in round robin. Four stages of 500 iterations; between stages `x <- 0.5 * x + 0.5 * patch`. |
| relabel | `relabel/relabel.py` | For every training epoch, saves the random crops, flips, CutMix parameters and the averaged teacher logits of each batch. Teachers stay in train mode, so the BN statistics of the synthetic batch are used. |
| validate | `validate/train_fkd.py` | Trains a ResNet-18/50/101 student from scratch with KL loss at temperature 20 on the saved soft labels, using AdamW with cosine decay. Reports top-1 on the real test set. |

## Repository layout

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
│       └── <dataset>/train_all_rc_e<epochs>.sh   # one teacher run (see Teachers)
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

## Installation

```bash
conda env create -f environment.yml
conda activate SODA
```

The code was run with Python 3.10, PyTorch 2.4.1 and torchvision 0.19.1 on CUDA 12.1. No edits to the PyTorch source are needed. The batch-replay fetcher that SRe2L-style code puts into `torch/utils/data/_utils/fetch.py` is applied at runtime by `relabel/utils_fkd.py`.

## Data preparation

Set the four paths in `config.sh`:

| Variable | Content |
|---|---|
| `train_data_dir` | Real training sets: `<train_data_dir>/<dataset>/train/<class>/*`. Only needed to train teachers. |
| `val_dir` | Real test sets: `<val_dir>/<dataset>/<class>/*`. |
| `patch_dir` | Initial patches: `<patch_dir>/<dataset>/<patch set>/<class:05d>/class<class:05d>_id<image id:05d>.jpg`. |
| `Main_Data_Path` | Output root for teachers, synthetic images, soft labels and student checkpoints. |

`<dataset>` is one of `cifar100`, `tiny_imagenet`, `imagenet-nette`, `imagewoof`, `imagenet1k`. All data folders use the torchvision `ImageFolder` layout, and class folders must sort in the standard class order.

**Initial patches.** Recover starts every image from a real patch selected from the training set. Download the patch sets of all five datasets from [Google Drive](https://drive.google.com/file/d/1lKGQf-w9b79r1g0AE_sxl7yXDSNgcZMW/view) (`patches.tar.gz`), extract the archive and set `patch_dir` to the folder that contains the `<dataset>/` directories. The patch set of each setting is listed in [Per-setting hyperparameters](#per-setting-hyperparameters) below.

**Teachers.** Each teacher run (one pool, one number of epochs) has its own script, `squeeze/scripts/<dataset>/train_all_rc_e<epochs>.sh`; the run of each setting is listed in [Teachers](#teachers) below. `squeeze/scripts/train_teachers.sh <dataset>` runs every run of a dataset:

```bash
# only the runs a setting needs, e.g. ImageWoof IPC 1 and ImageNet-1K
GPU=0 bash squeeze/scripts/imagewoof/train_all_rc_e10.sh
GPUS=0,1,2,3 bash squeeze/scripts/imagenet1k/train_all_rc_e90.sh   # 4-GPU DDP
GPU=0 ARCHS="resnet18" bash squeeze/scripts/cifar100/train_all_rc_e50.sh   # a single teacher

# every run of a dataset
GPU=0 bash squeeze/scripts/train_teachers.sh cifar100
GPU=0 bash squeeze/scripts/train_teachers.sh tiny_imagenet
GPU=0 bash squeeze/scripts/train_teachers.sh imagenet-nette
GPU=0 GPUS=0,1,2,3 bash squeeze/scripts/train_teachers.sh imagewoof   # 300-epoch run uses 4-GPU DDP
GPUS=0,1,2,3 bash squeeze/scripts/train_teachers.sh imagenet1k        # 4-GPU DDP
```

The scripts write `Main_Data_Path/pretrained_models/<dataset>/<arch>_e<epochs>_rc/snapshots/<Arch>_ep<NNNN>.pth` and log to `logs/squeeze/`.

The four teachers of a run share one config, `squeeze/configs/<dataset>_resnet18_e<epochs>_randomcrop.yml`; the scripts select the architecture with `--model` (and `--batch-size` where a teacher differs). To train a single teacher by hand:

```bash
python squeeze/train.py --config squeeze/configs/cifar100_resnet18_e50_randomcrop.yml --model DenseNet121 \
    --snapshot-epochs 50 --train-dir <train_data_dir>/cifar100/train --val-dir <val_dir>/cifar100 \
    --output-dir <Main_Data_Path>/pretrained_models/cifar100/densenet121_e50_rc
```

The CIFAR-100 IPC-1 setting uses the CIFAR-100 teacher pool released with [FADRM](https://github.com/Jiacheng8/FADRM) (see the pretrained models in its README): `ResNet18.pth`, `Densenet121.pth`, `MobileNetV2.pth` and `ShuffleNetV2_0_5.pth`. Place them in `Main_Data_Path/pretrained_models/cifar100_fadrm/`.

## Running SODA

Each script under `scripts/<dataset>/` runs recover, relabel and validate with the settings of one table cell. Every stage is skipped when its output already exists.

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

Each validate log ends with its test accuracy. The best top-1 over the evaluated epochs is printed when the run finishes. Logs go to `logs/<dataset>/`.

**ImageNet-1K.** Some ImageNet-1K columns come from a different synthetic set:

| IPC | ResNet-18 | ResNet-50 / ResNet-101 |
|---|---|---|
| 1 | `ipc1.sh` | `ipc1.sh` |
| 10 | `ipc10.sh` (BN coverage 0.6) | `ipc10_cov05.sh`: image ids 0–9 of the `ipc50_cov05.sh` set, so run `ipc50_cov05.sh` first |
| 50 | `ipc50_cov05.sh` (offline teachers, soft labels from the ResNet-18 teacher) | `ipc50.sh` (torchvision teachers) |

**Disk space.** Soft labels are stored for every epoch. At IPC 50 they take about 30 GB for ImageNet-1K. Delete `Main_Data_Path/generated_data/new_labels/...` once the students are trained.

## Reproduction settings

These are the settings of the runs behind the [Results](#results) table, taken from their logs. The scripts in `scripts/` use them.

### Teachers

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

### Shared hyperparameters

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

### Per-setting hyperparameters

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

Notes:

- **(a)** The first ResNet-50/101 runs used a set recovered from the `new` patches. The other runs used `medium`.
- **(b)** The first ResNet-50 run used a set recovered from the `cr4` patches. The other runs used `new_cr4`.
- **(c)** Image ids 0–9 of every class of the `ipc50_cov05.sh` set. Each image id is optimised independently, so this equals a separate IPC-10 recover.
- **(d)** Soft labels from the ResNet-18 teacher only. `ipc50.sh` uses all four torchvision teachers for both recover and relabel.
- **Batch sizes:** ImageNette IPC 1 has 10 images, so relabel and validate see a single batch per epoch.

## Results

Top-1 accuracy (%) with the settings above. Each entry is the mean ± std (population std) of three runs: the original run, and two runs with student seeds 0 and 1. Each run reports its best evaluated top-1. The two additional runs regenerate the soft labels; they reuse the original synthetic set where it was kept and otherwise recover a new one with the same settings.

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

## Acknowledgements

This code builds on [SRe2L](https://github.com/VILA-Lab/SRe2L) (recover / FKD relabel / validate), [RDED](https://github.com/LINs-lab/RDED) (patch initialisation) and [FADRM](https://github.com/Jiacheng8/FADRM) (data-residual matching).

## License

This project is released under the [MIT License](LICENSE).

## Citation

```bibtex
@inproceedings{bi2026soda,
  title     = {{SODA}: Selective Optimization with Deferred {BN} Alignment for Efficient Dataset Distillation},
  author    = {Bi, Xinyue and Cui, Jiacheng and Luo, Yaxin and Shang, Xinyi and Liu, Jiacheng and Zhao, Xiaohan and Shen, Zhiqiang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
