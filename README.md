# KAN-ST-PINN for 2D Acoustic Wavefields

This repository contains the main KAN-ST-PINN and Pure-KAN experiment code for two-dimensional acoustic wavefield prediction. It also preserves the separate temporal-ablation implementation used to study the effects of the BiLSTM and cross-attention components.

## Contents

- `train_kan_pinn.py` and `PINNs_util/kan_pinn.py`: primary KAN-ST-PINN and Pure-KAN training and models.
- `PINNs_util/datasets.py` and `PINNs_util/PINNs_fdiff.py`: synthetic velocity models and finite-difference reference wavefields.
- `PINNs_util/PINNs_aux.py`: PDE, sampling and boundary-condition utilities.
- `compute_l2.py`, `finetune.py`, `evaluate.py` and `plot_abl.py`: evaluation, continued optimization and comparison plotting.
- `experiments/temporal_ablation/`: separately sourced temporal-ablation training and related attention, region-error and benchmark plotting scripts. It has its own `PINNs_util` and must be run from its own directory. Its training defaults and dataset loading differ from the primary implementation; do not mix files across the two versions.

## Environment

The code uses Python, PyTorch, NumPy, Matplotlib and tqdm. The temporal-ablation data utilities also use h5py for optional raw velocity inputs. These dependencies are listed in `requirements.txt`; exact package versions and the original training environment have not been verified. The repository does not include datasets, pretrained weights or experiment outputs.

## Entry points

From the repository root, the following show the available options without starting training:

```bash
python train_kan_pinn.py --help
python finetune.py --help
```

Choose `--dataset threelayer`, `marmousi` or `overthrust` and use `--pure-kan` for the Pure-KAN model. Training and plotting scripts write under their working directory; use a separate working directory and inspect their configuration and required model/data paths before running them.

For the historical temporal ablations, run `python train_kan_pinn.py --help` from `experiments/temporal_ablation/`; `--ablation` selects the two temporal variants. This implementation can load existing NPZ data or raw velocity models and has different loss and training defaults. In particular, it must not be assumed to reproduce the primary paper configuration.


