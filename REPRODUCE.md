# Reproducing the paper

```bash
pip install -r requirements.txt
```

## From the stored results (seconds)

| Paper item | Command |
|---|---|
| Table 1, Table 2 | `python analysis/make_tables.py results/results_all.csv` |
| Fig. 2 | `python analysis/make_fig2.py results/results_all.csv Fig2.pdf` |
| Table 6 | `results/variants_oulu.csv`, `results/variants_ra.csv` (mean over seeds and draws per method and K) |
| Sect. 5.8 (cost) | `python benchmark/export_onnx.py onnx --random && python benchmark/bench_latency.py onnx 1` |

## From the data (hours)

1. **CelebA-Spoof subset**: `python data/build_celeba_spoof_subset.py` (needs the official CelebA-Spoof release).
2. **OULU-NPU crops**: run `notebooks/paper4_step0_oulu_crops.ipynb` in Colab with the OULU-NPU archives on Google Drive.
3. **Replay-Attack frames**: about 20 frames per video packed into `ra_frames_{train,devel,test}.bin` (record format: see `read_bin()` in the step-2 notebook; frame list in `splits/replay_attack_frames.csv`).
4. **Networks, features, Tables 1–2, Fig. 2**: run `notebooks/paper4_step2_backbones_targets.ipynb` on Kaggle (GPU T4, about 4–5 h). It writes `results_all.csv` and `feat_{arch}_s{seed}_{celeba,OULU,RA}.npz`. To use the released networks instead of training, add them as input; the notebook loads `pad_{arch}y_s{seed}.pt` if present.
5. **CPU re-run of the enrolment experiments** from the features: `python analysis/enrolment.py FEAT_DIR r18_s0` (about 5 min per network and seed).
6. **Table 6**: `python analysis/variants.py FEAT_DIR OULU` and `... RA` (about 10 min per seed).

Random draws of enrolment videos use `numpy.random.default_rng(0)` per network and target (seed `s` per seed in `variants.py`), so the draws are identical across heads.

## Additional experiments (revision)

| Item | Command | Output |
|---|---|---|
| Enrolled classes (live only, one merged attack class), subspace rank (0 = class mean, 5, 10, 20, 40), held-out threshold with APCER/BPCER, two target domains enrolled together | `python analysis/extra_experiments.py FEAT_DIR r18_s0 r18_s1 r18_s2` (about 45 min per seed on one core) | `results/extra_r18_s*.csv`, `results/videoscores_r18_s*.pkl` |
| Paired bootstrap over test subjects (subspace head vs logistic regression and vs target-only head) | `python analysis/bootstrap.py results/videoscores_r18_s*.pkl` | `results/bootstrap_r18.csv` |
| Fine-tuning baseline (full network, target only / with rehearsal), Table 4 and Fig. 2 | `notebooks/paper4_step3_finetune_baseline.ipynb` (Kaggle, GPU T4) | `results/finetune_results.csv` |
| AdaBN + subspace head | `notebooks/paper4_step4_adabn.ipynb` (Kaggle) | `results/adabn_results.csv` |
| Cheap fine-tuning (last block, BN + output layer, 500-image buffer), Table 4 | `notebooks/paper4_step5_cheap_finetune.ipynb` (Kaggle) | `results/cheapft_results.csv` |
| Foundation features (DINOv2 ViT-S/14, CLIP ViT-B/16) + subspace head | `notebooks/paper4_step6_foundation_features.ipynb` (Kaggle) | `results/foundation_results.csv` |
| CPU fine-tuning time (Sect. 5.5) | `python benchmark/bench_finetune_cpu.py` | printed |
