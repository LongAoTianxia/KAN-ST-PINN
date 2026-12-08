# Code index

Primary implementation: `train_kan_pinn.py`, `PINNs_util/kan_pinn.py`, `PINNs_util/datasets.py`, `PINNs_util/PINNs_fdiff.py`, and `PINNs_util/PINNs_aux.py`. Evaluation and continued optimization: `compute_l2.py`, `evaluate.py`, `finetune.py`, `plot_abl.py`, and `diag_latetime.py`.

The separate `experiments/temporal_ablation/` contains its own training, model, data and physics implementations, plus attention, region-error and benchmark plotting scripts. It is a different source version and is not interchangeable with the primary implementation.
