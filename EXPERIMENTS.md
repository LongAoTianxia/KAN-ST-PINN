# Experiments

The primary implementation provides KAN-ST-PINN and Pure-KAN experiments on three-layer, Marmousi-inspired and Overthrust-inspired velocity models. See `train_kan_pinn.py --help` for dataset and model options; the pure model uses `--pure-kan`. The temporal-ablation implementation separately supports `bilstm_no_attention` and `attention_no_bilstm` modes and the `--ablation` option.

Inputs, checkpoints and outputs are not included. This snapshot has not been verified to reproduce the paper results. In particular, the ablation implementation has different defaults and may use raw velocity crops when available. Inspect data selection and model configurations before using existing checkpoints. Numerical protocols and historical checkpoint provenance remain to be verified.
