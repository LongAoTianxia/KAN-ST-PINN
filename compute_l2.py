"""
Evaluate Rel L2 error for all 6 KAN experiments.
Usage: python eval_rel_l2.py
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

from PINNs_util.PINNs_fdiff import solver
from PINNs_util.PINNs_aux import xyt_tensor
from PINNs_util.kan_pinn import KANPinn, KANSTPinn
from PINNs_util.datasets import generate_marmousi, generate_overthrust


# ---------- Config defaults (must match training) ----------
D_MODEL = 128
N_FOURIER = 32
SPATIAL_KAN_LAYERS = 3
GRID_SIZE = 5
SPLINE_ORDER = 3
SEQ_LEN = 8
DT_HIST = 0.02
LSTM_LAYERS = 2
NUM_HEADS = 4
N_ATTN_LAYERS = 2
DROPOUT = 0.0

L_KM = 5.0
T_SEC = 2.0
C0 = 3.0
NX = 60
NY = 60

MODEL_DIR = "./trained"


def get_wave_speed_threelayer(xx, yy, device, tensor=False):
    steepness = 40.0
    if tensor:
        sig = torch.sigmoid
        ones = torch.ones_like(xx, device=device)
    else:
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        ones = np.ones_like(xx)
    return 0.5 * ones + 0.25 * sig(steepness * (yy - 0.33)) + 0.25 * sig(steepness * (yy - 0.66))


def prepare_threelayer(device):
    L = L_KM / L_KM
    T = T_SEC * C0 / L_KM

    def c_func(xx, yy, tensor=False):
        return get_wave_speed_threelayer(xx, yy, device, tensor)

    gpulse_std = 5e-2
    r_pulse = np.array([0.5, 0.5])
    def I_func(xx, yy):
        return np.exp(-0.5 * (((xx - r_pulse[0]) / gpulse_std) ** 2 +
                               ((yy - r_pulse[1]) / gpulse_std) ** 2))

    print("Solving FD reference (threelayer)...")
    p_ref, xx, yy, t, dt = solver(I_func, c_func, L, L, NX, NY, -1, T)
    p_max = np.max(np.abs(p_ref))
    if p_max > 1e-12:
        p_ref = p_ref / p_max
    xy = np.column_stack((xx.reshape(-1, 1), yy.reshape(-1, 1)))
    r_ref = xyt_tensor(xy, t, device)
    return {'p_ref': p_ref, 'r_ref': r_ref, 'n_T': t.shape[0], 'n_L': xx.shape[0],
            't': t, 'L': L, 'T': T}


def prepare_dataset(name, device):
    if name == 'threelayer':
        return prepare_threelayer(device)
    elif name == 'marmousi':
        return generate_marmousi(device, Nx=NX, Ny=NY)
    elif name == 'overthrust':
        return generate_overthrust(device, Nx=NX, Ny=NY)


def align_temporal(data):
    """根据数据的dt调整seq_len"""
    dt = DT_HIST
    sl = SEQ_LEN
    if data['n_T'] > 1:
        dt_data = float(data['t'][1] - data['t'][0])
        if dt_data > 0:
            dt = dt_data
    t_span = float(data['t'][-1] - data['t'][0]) if data['n_T'] > 1 else 0.0
    max_seq = max(1, int(np.floor((t_span + 1e-12) / dt)) + 1)
    if sl > max_seq:
        sl = max_seq
    return dt, sl


def create_model(pure_kan, device, dt_hist=DT_HIST, seq_len=SEQ_LEN):
    if pure_kan:
        model = KANPinn(
            d_hidden=D_MODEL, n_layers=SPATIAL_KAN_LAYERS,
            n_fourier=N_FOURIER, grid_size=GRID_SIZE, spline_order=SPLINE_ORDER,
        ).to(device)
    else:
        model = KANSTPinn(
            d_model=D_MODEL, seq_len=seq_len, dt_hist=dt_hist,
            n_fourier=N_FOURIER, spatial_kan_layers=SPATIAL_KAN_LAYERS,
            grid_size=GRID_SIZE, spline_order=SPLINE_ORDER,
            lstm_layers=LSTM_LAYERS, num_heads=NUM_HEADS,
            n_attn_layers=N_ATTN_LAYERS, dropout=DROPOUT,
        ).to(device)
    return model


def evaluate(model, data, device):
    """算全局和逐时刻的Rel L2"""
    batch_size = 4096
    p_est_list = []
    with torch.no_grad():
        for i in range(0, data['r_ref'].shape[0], batch_size):
            batch = data['r_ref'][i:i+batch_size]
            p_est_list.append(model(batch).cpu())
    p_est = torch.cat(p_est_list, dim=0).numpy().flatten()
    p_ref = data['p_ref'].flatten()

    rel_l2 = np.linalg.norm(p_est - p_ref) / (np.linalg.norm(p_ref) + 1e-12)
    mae = np.mean(np.abs(p_est - p_ref))

    # 逐时刻
    n_L = data['n_L']
    n_T = data['n_T']
    p_est_3d = p_est.reshape(n_L, n_L, n_T)
    p_ref_3d = data['p_ref']
    per_t = []
    for k in range(n_T):
        ref_k = p_ref_3d[:, :, k].flatten()
        est_k = p_est_3d[:, :, k].flatten()
        norm_ref = np.linalg.norm(ref_k)
        if norm_ref > 1e-12:
            per_t.append(np.linalg.norm(est_k - ref_k) / norm_ref)
        else:
            per_t.append(np.linalg.norm(est_k - ref_k))

    return {
        'rel_l2': rel_l2,
        'mae': mae,
        'per_timestep': per_t,
        'mean_per_t': np.mean(per_t),
        'max_per_t': np.max(per_t),
    }


def load_best_checkpoint(model, model_dir):
    """先找model.pt，没有就用最新的checkpoint"""
    model_path = os.path.join(model_dir, 'model.pt')
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(state, dict) and 'model_state' in state:
            model.load_state_dict(state['model_state'])
        else:
            model.load_state_dict(state)
        return 'model.pt'

    # 退而求其次：用最新checkpoint
    ckpts = sorted(
        [f for f in os.listdir(model_dir) if f.startswith('checkpoint_epoch') and f.endswith('.pt')],
        key=lambda f: int(f.replace('checkpoint_epoch', '').replace('.pt', ''))
    )
    if ckpts:
        ckpt = torch.load(os.path.join(model_dir, ckpts[-1]), map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        return ckpts[-1]
    raise FileNotFoundError(f"No checkpoint found in {model_dir}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    experiments = [
        ('kan_st_pinn', 'threelayer', False),
        ('kan_st_pinn', 'marmousi',   False),
        ('kan_st_pinn', 'overthrust', False),
        ('kan_pinn',    'threelayer', True),
        ('kan_pinn',    'marmousi',   True),
        ('kan_pinn',    'overthrust', True),
    ]

    # 旧ST-PINN基线 (threelayer only)
    old_baseline = {'threelayer': 0.113}

    results = {}
    # 缓存数据集，避免重复算FD
    dataset_cache = {}

    for tag, dataset, pure_kan in experiments:
        model_dir = os.path.join(MODEL_DIR, dataset, tag)
        if not os.path.isdir(model_dir):
            print(f"[SKIP] {tag}/{dataset}: directory not found")
            continue

        print(f"{'='*60}")
        print(f"Evaluating: {tag} / {dataset}")
        print(f"{'='*60}")

        # 取数据集（有缓存就用缓存）
        if dataset not in dataset_cache:
            dataset_cache[dataset] = prepare_dataset(dataset, device)
        data = dataset_cache[dataset]

        # 建模型，对齐时间步
        if pure_kan:
            model = create_model(True, device)
        else:
            dt, sl = align_temporal(data)
            model = create_model(False, device, dt_hist=dt, seq_len=sl)

        # 加载权重
        ckpt_name = load_best_checkpoint(model, model_dir)
        print(f"  Loaded: {ckpt_name}")

        model.eval()
        metrics = evaluate(model, data, device)

        key = f"{tag}/{dataset}"
        results[key] = metrics
        print(f"  Global Rel L2  = {metrics['rel_l2']:.6f}")
        print(f"  MAE            = {metrics['mae']:.6e}")
        print(f"  Per-step mean  = {metrics['mean_per_t']:.6f}")
        print(f"  Per-step max   = {metrics['max_per_t']:.6f}")

        if dataset in old_baseline:
            ratio = metrics['rel_l2'] / old_baseline[dataset]
            print(f"  vs Old ST-PINN = {ratio:.3f}x  ({'BETTER' if ratio < 1 else 'WORSE'})")
        print()

    # 汇总 table
    print(f"\n{'='*70}")
    print(f"{'Model':<25} {'Dataset':<12} {'Rel L2':>10} {'MAE':>12} {'vs Old':>10}")
    print(f"{'-'*70}")
    for (tag, dataset, _) in experiments:
        key = f"{tag}/{dataset}"
        if key not in results:
            continue
        m = results[key]
        vs = ''
        if dataset in old_baseline:
            ratio = m['rel_l2'] / old_baseline[dataset]
            vs = f"{ratio:.3f}x"
        name = 'KAN-ST-PINN' if 'st' in tag else 'Pure-KAN'
        print(f"{name:<25} {dataset:<12} {m['rel_l2']:>10.6f} {m['mae']:>12.6e} {vs:>10}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
