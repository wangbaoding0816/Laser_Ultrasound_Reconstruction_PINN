"""
Kirchhoff-Love Physics-Informed Neural Network (KL-PINN) for ultrasonic wavefield reconstruction.

This script trains a PINN to reconstruct dense wavefields from sparse measurements
using the Kirchhoff-Love thin-plate equation.

"""

import os
import re
import math
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from datetime import datetime
from scipy import signal

# Prevent OpenMP runtime error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ===========================
# Utilities
# ===========================
def get_args():
    parser = argparse.ArgumentParser(description="KL-PINN for Wavefield Reconstruction")

    # I/O
    # Modified: Set default path and removed required=True
    default_input = os.path.join("data", "intact", "low_snr", "intact_low_snr_50x100.pkl")
    parser.add_argument('--input', type=str, default=default_input, help='Path to input .pkl file')

    parser.add_argument('--output_dir', type=str, default='./results', help='Directory to save results')

    # Data Parameters
    parser.add_argument('--fs', type=float, default=10e6, help='Sampling rate in Hz')
    parser.add_argument('--crop', type=int, nargs=2, default=[245, 330], help='Crop columns (start end)')
    parser.add_argument('--rows', type=int, default=None, help='Manual override for grid rows (if not in filename)')
    parser.add_argument('--cols', type=int, default=None, help='Manual override for grid cols (if not in filename)')
    parser.add_argument('--dx', type=float, default=0.2e-3, help='Grid spacing along x in meters')
    parser.add_argument('--dy', type=float, default=0.2e-3, help='Grid spacing along y in meters')

    # Training Hyperparameters
    parser.add_argument('--epochs', type=int, default=10000, help='Total training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--train_ratio', type=float, default=0.25, help='Ratio of spatial points used for training')
    parser.add_argument('--batch_spatial', type=int, default=1024, help='Spatial batch size')
    parser.add_argument('--batch_pde', type=int, default=512, help='PDE collocation batch size')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Physics / PINN Terms
    parser.add_argument('--w_pde', type=float, default=0.005, help='Max weight for PDE loss')
    parser.add_argument('--warmup', type=int, default=2000, help='Epochs before PDE loss starts')
    parser.add_argument('--anneal', type=int, default=3000, help='Epochs to anneal PDE weight')
    parser.add_argument('--roi', type=int, nargs=4, default=[0, 100, 0, 50], help='ROI bounds: x0 x1 y0 y1')
    parser.add_argument('--pde_edge_margin', type=int, default=3, help='Pixels excluded near ROI/domain boundary for fourth-order KL derivatives')
    parser.add_argument('--pde_delta', type=float, default=0.1, help='Huber delta for KL PDE residual')

    # Kirchhoff-Love plate parameters
    parser.add_argument('--young_modulus', type=float, default=70e9, help="Young's modulus in Pa")
    parser.add_argument('--poisson_ratio', type=float, default=0.33, help="Poisson's ratio")
    parser.add_argument('--density', type=float, default=2700.0, help='Density in kg/m^3')
    parser.add_argument('--thickness', type=float, default=0.2e-3, help='Plate thickness in meters')

    return parser.parse_args()

def serp_idx_to_rc(i, ncols):
    """Converts linear index to (row, col) for serpentine scanning pattern."""
    r = i // ncols
    k = i % ncols
    c = k if (r % 2 == 0) else (ncols - 1 - k)
    return r, c


def prepare_dataset(pkl_path, sampling_rate_hz, crop_cols=None, force_r=None, force_c=None, dx=0.2e-3, dy=0.2e-3):
    """
    Loads and normalizes the ultrasonic dataset.

    Args:
        pkl_path: Path to the pickle file.
        sampling_rate_hz: Sampling frequency.
        crop_cols: Tuple (start, end) to crop time axis.
        force_r: Manually specify grid rows.
        force_c: Manually specify grid columns.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"File not found: {pkl_path}")

    df = pd.read_pickle(pkl_path)

    if crop_cols is not None:
        s, e = crop_cols
        df = df.iloc[:, s:e].copy()

    U = torch.tensor(df.values, dtype=torch.float32)
    Ns, Nt = U.shape
    fs = float(sampling_rate_hz)
    dt = 1.0 / fs
    t_grid = torch.linspace(0.0, (Nt - 1) * dt, Nt)

    # Determine Grid Dimensions
    if force_r and force_c:
        R, C = force_r, force_c
    else:
        # Try to infer from filename
        m = re.search(r'_(\d+)x(\d+)\.pkl$', os.path.basename(pkl_path))
        if m:
            R, C = int(m.group(1)), int(m.group(2))
        else:
            # Fallback to square
            n = int(round(math.sqrt(Ns)))
            if n * n != Ns:
                raise ValueError(
                    f"Cannot infer Grid dimensions for Ns={Ns}. Rename file to end in _RxC.pkl or use --rows/--cols args.")
            R = C = n

    if R * C != Ns:
        raise ValueError(f"Grid dimensions {R}x{C} do not match data size {Ns}")

    # Generate Coordinate Grid (Serpentine)
    r_list, c_list = [], []
    for i in range(Ns):
        r, c = serp_idx_to_rc(i, C)
        r_list.append(r)
        c_list.append(c)
    r_orig = torch.tensor(r_list, dtype=torch.float32)
    c_orig = torch.tensor(c_list, dtype=torch.float32)

    # Normalization
    x_norm = (c_orig / (C - 1)) * 2.0 - 1.0
    y_norm = (r_orig / (R - 1)) * 2.0 - 1.0

    scale = torch.max(torch.abs(U))
    U = U / (scale + 1e-12)
    t_norm = (t_grid / (t_grid[-1] + 1e-12)) * 2.0 - 1.0

    # Calculate Energy Profile for sampling
    with torch.no_grad():
        E = torch.mean(torch.abs(U), dim=0) + 1e-6
        E = E / torch.sum(E)

    Lx, Ly = (C - 1) * dx, (R - 1) * dy
    T_total = (Nt - 1) * dt

    return {
        'U': U, 'Ns': Ns, 'Nt': Nt, 'dt': dt,
        'x_norm': x_norm, 'y_norm': y_norm, 't_norm': t_norm,
        'R': R, 'C': C, 't_grid': t_grid,
        'r_orig': r_orig, 'c_orig': c_orig,
        'scale': scale, 'E_t': E,
        'dx': dx, 'dy': dy, 'lx_phys': Lx, 'ly_phys': Ly,
        'sx': 2.0 / Lx, 'sy': 2.0 / Ly, 'st': 2.0 / T_total
    }


def build_output_dir(args, pkl_path):
    base_name = os.path.splitext(os.path.basename(pkl_path))[0]
    x0, x1, y0, y1 = args.roi
    roi_tag = f"ROI_x{x0}-{x1}_y{y0}-{y1}"
    run_tag = (
        f"KL-PINN_{roi_tag}_TR{args.train_ratio}_ep{args.epochs}"
        f"_pde{args.w_pde:.0e}_h{args.thickness * 1e3:.3f}mm"
    )
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.output_dir, f"{base_name}__{run_tag}__{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ===========================
# Neural Network
# ===========================
class PlainMLP(nn.Module):
    """Standard MLP architecture."""

    def __init__(self, in_dim=3, width=128, depth=6):
        super().__init__()
        layers = []
        last = in_dim
        for _ in range(depth):
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, xyt):
        return self.net(xyt)


class KirchhoffLovePINN(nn.Module):
    """Kirchhoff-Love thin-plate PINN."""

    def __init__(self, young_modulus=70e9, poisson_ratio=0.33, density=2700.0, thickness=0.2e-3):
        super().__init__()
        self.f = PlainMLP(in_dim=3, width=160, depth=6)
        self.register_buffer("young_modulus", torch.tensor(float(young_modulus), dtype=torch.float32))
        self.register_buffer("poisson_ratio", torch.tensor(float(poisson_ratio), dtype=torch.float32))
        self.register_buffer("density", torch.tensor(float(density), dtype=torch.float32))
        self.register_buffer("thickness", torch.tensor(float(thickness), dtype=torch.float32))

    def bending_rigidity(self):
        return self.young_modulus * self.thickness ** 3 / (12.0 * (1.0 - self.poisson_ratio ** 2))

    def wave_coeff(self):
        return self.bending_rigidity() / (self.density * self.thickness)

    def u(self, xyt):
        return self.f(xyt)

    def pde_residual(self, xyt, scales):
        """Calculates the Kirchhoff-Love residual with fourth-order spatial derivatives."""
        sx, sy, st = scales['sx'], scales['sy'], scales['st']
        w = self.u(xyt)

        # First derivatives
        g1 = torch.autograd.grad(w, xyt, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
        wx, wy, wt = g1[:, 0:1], g1[:, 1:2], g1[:, 2:3]

        # Second derivatives
        g2x = torch.autograd.grad(wx, xyt, torch.ones_like(wx), create_graph=True, retain_graph=True)[0]
        g2y = torch.autograd.grad(wy, xyt, torch.ones_like(wy), create_graph=True, retain_graph=True)[0]
        g2t = torch.autograd.grad(wt, xyt, torch.ones_like(wt), create_graph=True, retain_graph=True)[0]
        wxx, wyy, wtt = g2x[:, 0:1], g2y[:, 1:2], g2t[:, 2:3]

        # Third and fourth derivatives for biharmonic plate term
        g3xx = torch.autograd.grad(wxx, xyt, torch.ones_like(wxx), create_graph=True, retain_graph=True)[0]
        g3yy = torch.autograd.grad(wyy, xyt, torch.ones_like(wyy), create_graph=True, retain_graph=True)[0]
        wxxx, wxxy, wyyy = g3xx[:, 0:1], g3xx[:, 1:2], g3yy[:, 1:2]

        g4xxxx = torch.autograd.grad(wxxx, xyt, torch.ones_like(wxxx), create_graph=True, retain_graph=True)[0]
        g4xxyy = torch.autograd.grad(wxxy, xyt, torch.ones_like(wxxy), create_graph=True, retain_graph=True)[0]
        g4yyyy = torch.autograd.grad(wyyy, xyt, torch.ones_like(wyyy), create_graph=True, retain_graph=True)[0]
        wxxxx, wxxyy, wyyyy = g4xxxx[:, 0:1], g4xxyy[:, 1:2], g4yyyy[:, 1:2]

        coeff = self.wave_coeff()
        beta_x = coeff * (sx ** 4) / (st ** 2)
        beta_xy = coeff * (sx ** 2) * (sy ** 2) / (st ** 2)
        beta_y = coeff * (sy ** 4) / (st ** 2)

        return wtt + beta_x * wxxxx + 2.0 * beta_xy * wxxyy + beta_y * wyyyy


# ===========================
# Sampling & Training
# ===========================
def make_data_sampler(bundle, train_idx, batch_spatial, batch_time=None):
    """Creates a generator for training data batches."""
    U = bundle['U']
    x, y, t = bundle['x_norm'], bundle['y_norm'], bundle['t_norm']
    Ns, Nt = U.shape
    if batch_time is None: batch_time = Nt

    train_idx = torch.tensor(train_idx, dtype=torch.long)
    p = bundle['E_t'].cpu().numpy()  # Time sampling probability based on energy

    def sample():
        si = train_idx[torch.randint(0, len(train_idx), (batch_spatial,))]
        ti = torch.tensor(np.random.choice(Nt, size=(batch_time,), p=p), dtype=torch.long)

        xs = x[si].unsqueeze(1).repeat(1, batch_time)
        ys = y[si].unsqueeze(1).repeat(1, batch_time)
        ts = t[ti].unsqueeze(0).repeat(batch_spatial, 1)

        xyt = torch.stack([xs, ys, ts], dim=-1).reshape(-1, 3)
        u_val = U[si][:, ti].reshape(-1, 1)
        return xyt, u_val

    return sample


def make_pde_sampler(bundle, roi, batch_pde=512, edge_margin=3):
    """Creates a generator for Collocation points (PDE constraint)."""
    R, C = bundle['R'], bundle['C']
    mask = np.zeros((R, C), dtype=bool)
    x0, x1, y0, y1 = roi
    mask[y0:y1, x0:x1] = True  # Only sample PDE inside ROI
    if edge_margin > 0:
        mask[:edge_margin, :] = False
        mask[-edge_margin:, :] = False
        mask[:, :edge_margin] = False
        mask[:, -edge_margin:] = False

    yy, xx = np.where(mask)
    coords = np.stack([yy, xx], axis=1)
    if coords.shape[0] == 0:
        raise ValueError("PDE sampling mask is empty. Reduce --pde_edge_margin or check --roi.")

    def sample():
        sel = coords[np.random.randint(0, coords.shape[0], size=(batch_pde,))]
        y_pix = torch.tensor(sel[:, 0:1], dtype=torch.float32)
        x_pix = torch.tensor(sel[:, 1:2], dtype=torch.float32)

        # Convert pixel to norm
        x = (x_pix / (C - 1)) * 2.0 - 1.0
        y = (y_pix / (R - 1)) * 2.0 - 1.0
        t = torch.rand(batch_pde, 1) * 2.0 - 1.0  # t is -1 to 1

        xyt = torch.cat([x, y, t], dim=1).requires_grad_(True)
        return xyt

    return sample


def train_model(args, bundle, train_idx, device):
    data_sampler = make_data_sampler(bundle, train_idx, args.batch_spatial, batch_time=bundle['Nt'])
    pde_sampler = make_pde_sampler(bundle, args.roi, batch_pde=args.batch_pde, edge_margin=args.pde_edge_margin)

    model = KirchhoffLovePINN(
        young_modulus=args.young_modulus,
        poisson_ratio=args.poisson_ratio,
        density=args.density,
        thickness=args.thickness,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    scales = {k: torch.tensor(v, device=device) for k, v in bundle.items() if k in ['sx', 'sy', 'st']}

    history = []

    print(f"Starting training for {args.epochs} epochs...")
    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        # 1. Data Loss
        xyt_d, u_d = data_sampler()
        xyt_d, u_d = xyt_d.to(device).requires_grad_(True), u_d.to(device)
        u_hat = model.u(xyt_d)
        loss_data = torch.mean((u_hat - u_d) ** 2)

        # 2. PDE Loss (with Warmup/Annealing)
        loss_pde = torch.tensor(0.0, device=device)
        w_eff = 0.0

        if ep > args.warmup:
            alpha = min(1.0, (ep - args.warmup) / float(args.anneal))
            w_eff = args.w_pde * alpha

            xyt_p = pde_sampler().to(device)
            res = model.pde_residual(xyt_p, scales)
            # Huber loss for robustness against outliers in the fourth-order residual
            delta = args.pde_delta
            loss_pde = torch.where(torch.abs(res) < delta, 0.5 * res ** 2, delta * (torch.abs(res) - 0.5 * delta)).mean()

        loss = loss_data + w_eff * loss_pde

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if ep % 100 == 0 or ep == 1:
            log = {
                'epoch': ep, 'loss': loss.item(),
                'data': loss_data.item(), 'pde': loss_pde.item(),
                'D': model.bending_rigidity().item(), 'coeff': model.wave_coeff().item(),
                'lr': scheduler.get_last_lr()[0]
            }
            history.append(log)
            print(
                f"[{ep}/{args.epochs}] Loss: {loss.item():.2e} (Data: {loss_data.item():.2e}, PDE: {loss_pde.item():.2e}) | D: {log['D']:.3e}")

    return model, pd.DataFrame(history)


# ===========================
# Evaluation & Viz
# ===========================
def save_plots(model, bundle, history, args, device, out_dir):
    # 1. Loss Curve
    plt.figure(figsize=(10, 5))
    plt.semilogy(history['epoch'], history['data'], label='Data Loss')
    plt.semilogy(history['epoch'], history['pde'], label='PDE Loss')
    plt.semilogy(history['epoch'], history['loss'], label='Total Loss', linestyle='--')
    plt.legend()
    plt.grid(True, which='both')
    plt.title("Training Dynamics")
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    # 2. Snapshot Comparison (Middle of time)
    t_idx = bundle['Nt'] // 2
    t_val = bundle['t_norm'][t_idx]

    # Grid construction for prediction
    Ns = bundle['Ns']
    x = bundle['x_norm'].unsqueeze(1)
    y = bundle['y_norm'].unsqueeze(1)
    t_tensor = t_val.view(1, 1).repeat(Ns, 1)
    xyt = torch.cat([x, y, t_tensor], dim=1).to(device)

    with torch.no_grad():
        u_pred = model.u(xyt).cpu().numpy().reshape(bundle['R'], bundle['C'])

    # Unwind serpentine for visualization if necessary
    if True:  # Assuming SERPENTINE_VIS is standard for this data format
        u_pred[1::2, :] = u_pred[1::2, ::-1]

    u_gt = bundle['U'][:, t_idx].reshape(bundle['R'], bundle['C']).numpy()
    if True:
        u_gt[1::2, :] = u_gt[1::2, ::-1]

    # Plot
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    vmin, vmax = np.percentile(u_gt, 1), np.percentile(u_gt, 99)

    ax[0].imshow(u_gt, vmin=vmin, vmax=vmax, cmap='viridis')
    ax[0].set_title("Ground Truth")
    ax[1].imshow(u_pred, vmin=vmin, vmax=vmax, cmap='viridis')
    ax[1].set_title("KL-PINN Prediction")
    diff = ax[2].imshow(u_gt - u_pred, vmin=-vmax / 2, vmax=vmax / 2, cmap='RdBu')
    ax[2].set_title("Difference")
    plt.colorbar(diff, ax=ax[2])
    plt.savefig(os.path.join(out_dir, "eval_snapshot.png"))
    plt.close()
    print(f"Evaluation plots saved to {out_dir}")


# ===========================
# Main
# ===========================
if __name__ == "__main__":
    args = get_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device} | Output: {args.output_dir}")

    # 1. Data Prep
    try:
        bundle = prepare_dataset(args.input, args.fs, args.crop, args.rows, args.cols, args.dx, args.dy)
    except Exception as e:
        print(f"Error loading data: {e}")
        exit(1)

    # 2. ROI Selection
    r = bundle['r_orig'].long().numpy()
    c = bundle['c_orig'].long().numpy()
    x0, x1, y0, y1 = args.roi
    mask = (c >= x0) & (c < x1) & (r >= y0) & (r < y1)
    valid_indices = np.where(mask)[0]

    # Split Train/Test
    np.random.shuffle(valid_indices)
    n_train = int(len(valid_indices) * args.train_ratio)
    train_idx = valid_indices[:n_train]
    print(f"Training on {n_train} spatial points within ROI {args.roi}")

    # 3. Create Output Dir
    out_dir = build_output_dir(args, args.input)

    # 4. Train
    model, history = train_model(args, bundle, train_idx, device)

    # 5. Save
    torch.save(model.state_dict(), os.path.join(out_dir, "model_final.pth"))
    history.to_csv(os.path.join(out_dir, "history.csv"), index=False)

    # 6. Eval
    save_plots(model, bundle, history, args, device, out_dir)
