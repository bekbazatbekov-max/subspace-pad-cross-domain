# Few-shot adaptation of face PAD to new domains: training-free subspace enrolment versus fine-tuning

Code, data splits, trained models and results for the paper

> B. Bazatbekov, A. Aitimov, A. Timuruly, M. Galiyev. *Few-shot adaptation of face presentation attack detection to new domains: training-free subspace enrolment versus fine-tuning.* (submitted)

A face presentation attack detection (PAD) network trained on CelebA-Spoof is frozen. Every class (live faces, each attack type) is an affine subspace of its L2-normalised features, and a face is scored by `min attack residual − min live residual`. A new domain is enrolled by adding the subspaces of a few of its live and attack videos — one SVD per class, no training and no source data. Tested from CelebA-Spoof to OULU-NPU and Replay-Attack with ResNet-18, MobileNetV2 and MobileNetV3-Small, and compared with fine-tuning the network (with and without rehearsal of source data, cheap partial variants), AdaBN and general-purpose foundation features (DINOv2, CLIP).

## Use the head

```python
from subspace_head import SubspaceHead
h = SubspaceHead(rank=20)
h.add_class(F_live_src, live=True, name='celeba_live')          # source classes
for t, F in attack_features_src.items(): h.add_class(F, live=False, name=f'celeba_{t}')
h.add_class(F_live_new_site, live=True, name='site_live')        # enrol a new domain: K videos per class
h.add_class(F_print_new_site, live=False, name='site_print')
s = h.score(F_test)                                              # higher = live; accept if s >= threshold
```

`F_*` are pooled backbone features (`N × D`), e.g. from the released networks.

## Repository

| Path | Content |
|---|---|
| `subspace_head.py` | the head (numpy only) |
| `notebooks/paper4_step0_oulu_crops.ipynb` | OULU-NPU: 10 frames per video → YuNet face crops 112×112 (Colab) |
| `notebooks/paper4_step1_pilot_oulu.ipynb` | pilot run with MobileNetV2 (not in the paper's tables) |
| `notebooks/paper4_step2_backbones_targets.ipynb` | trains ResNet-18 and MobileNetV3-Small (3 seeds), extracts features of CelebA-Spoof, OULU-NPU and Replay-Attack, runs all enrolment experiments → `results/results_all.csv` (Kaggle, GPU T4) |
| `notebooks/paper4_step3_finetune_baseline.ipynb` | baseline: ResNet-18 fine-tuned on the enrolment videos, with and without rehearsal of source data (Kaggle) → `results/finetune_results.csv` |
| `notebooks/paper4_step4_adabn.ipynb` | AdaBN (batch-norm statistics re-estimated on the new domain) + subspace head (Kaggle) → `results/adabn_results.csv` |
| `notebooks/paper4_step5_cheap_finetune.ipynb` | cheap fine-tuning: last block, BN + output layer, 500-image rehearsal buffer (Kaggle) → `results/cheapft_results.csv` |
| `notebooks/paper4_step6_foundation_features.ipynb` | subspace head on DINOv2 / CLIP features (Kaggle) → `results/foundation_results.csv` |
| `analysis/enrolment.py` | the same enrolment experiments on a CPU from saved features (reproduces `results_all.csv` within 0.1 EER points) |
| `analysis/make_tables.py` | Tables 1–2 (main results, ablations) from `results_all.csv` |
| `analysis/make_fig2.py` | Fig. 2 (incl. fine-tuning curves from `results/finetune_results.csv`) |
| `analysis/variants.py`, `analysis/lib/` | Table 6: PCA-P/TP and Affine-P/TP variants (CLAFIC-, SIMCA-, PCA-TP-type) |
| `analysis/extra_experiments.py`, `analysis/bootstrap.py` | held-out threshold (Table 3), two-domain enrolment (Table 5), paired bootstrap |
| `benchmark/` | ONNX export and CPU latency of the backbones and the head, CPU fine-tuning time (Sect. 5.5, 5.8) |
| `splits/images.csv`, `splits/subjects_split.csv` | image list and subject split used by `data/build_celeba_spoof_subset.py` (as in the earlier paper) |
| `splits/celeba_spoof_images.csv` | the 35,288 CelebA-Spoof images used, subject split (train/devel/test) and whether YuNet found a face; row order = feature order |
| `splits/oulu_npu_frames.csv`, `splits/replay_attack_frames.csv` | frames used from each video, in feature order |
| `data/build_celeba_spoof_subset.py` | rebuilds the CelebA-Spoof subset from the official release |
| `results/` | all per-draw results, incl. fine-tuning, AdaBN, cheap fine-tuning and foundation-feature runs (Table 4) |

## Data

CelebA-Spoof, OULU-NPU and Replay-Attack must be obtained from their authors; their licences do not allow redistribution, so this repository contains no images and no features extracted from them.

* **CelebA-Spoof** — 3,000 random subjects (seed 2027), split 70/10/20 by subject. `data/build_celeba_spoof_subset.py` rebuilds the image set; the list is in `splits/`.
* **OULU-NPU** — Train part (subjects 1–20) = enrolment pool, Dev part (subjects 21–35) = test set; 10 equally spaced frames per video.
* **Replay-Attack** — official train set = enrolment pool, official test set = test set; about 20 frames per video.

## Trained models (release v1.0)

| File | Network | Seeds |
|---|---|---|
| `pad_r18y_s{0,1,2}.pt` | ResNet-18, 512-d features | 0, 1, 2 |
| `pad_mnv3y_s{0,1,2}.pt` | MobileNetV3-Small, 576-d features | 0, 1, 2 |
| `pad_mnv2y_s{0,1,2}.pt` | MobileNetV2, 1280-d features | 0, 1, 2 (same files as in [label-free-distillation-fr-pad v1.0](https://github.com/bekbazatbekov-max/label-free-distillation-fr-pad/releases/tag/v1.0)) |

PyTorch state dicts of torchvision models with a one-logit output layer; input 112×112 YuNet crop upscaled to 224×224, ImageNet normalisation (see `make()` and `to_input()` in the step-2 notebook).

## Reproduce

See [REPRODUCE.md](REPRODUCE.md).

## Licence

Code: MIT. Model weights: CC BY-NC 4.0 (trained on non-commercial data).
