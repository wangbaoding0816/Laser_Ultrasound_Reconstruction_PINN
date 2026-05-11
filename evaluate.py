import os
import re
import math
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, simpledialog
from datetime import datetime
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import signal

# Prevent OpenMP runtime error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Use TkAgg backend for file dialogs and display
matplotlib.use('TkAgg')

# --- Matplotlib Configuration ---
# Removed SimHei (Chinese font) dependency, using default or Times New Roman later
plt.rcParams['axes.unicode_minus'] = False

# ===========================
# User Configuration
# ===========================
FS = 10e6
CROP = (245, 330)
DX = 0.2e-3
DY = 0.2e-3

YOUNG_MODULUS = 70e9
POISSON_RATIO = 0.33
DENSITY = 2700.0
THICKNESS = 0.2e-3

TRAIN_RATIO = 0.25
RAND_SEED = 42
SERPENTINE_VIS = True

# ROI settings needed for mask reconstruction and plotting
ROI_X0, ROI_X1 = 0, 100
ROI_Y0, ROI_Y1 = 0, 50

# ===========================
# Basic Tools
# ===========================
def pick_pkl(title="Select Pickle File"):
    root = tk.Tk()
    root.withdraw()
    fp = filedialog.askopenfilename(title=title, filetypes=[("Pickle File", "*.pkl")])
    return fp if fp else None

def serp_idx_to_rc(i, ncols):
    r = i // ncols
    k = i % ncols
    c = k if (r % 2 == 0) else (ncols - 1 - k)
    return r, c

def rc_to_serp_idx(r, c, ncols):
    return r*ncols + (c if r%2==0 else (ncols-1-c))

def prepare_dataset_from_pkl(pkl_path, sampling_rate_hz, crop_cols=None, dx=DX, dy=DY):
    df = pd.read_pickle(pkl_path)

    if crop_cols is not None:
        s, e = crop_cols
        df = df.iloc[:, s:e].copy()
    U = torch.tensor(df.values, dtype=torch.float32)
    Ns, Nt = U.shape
    fs = float(sampling_rate_hz)
    dt = 1.0 / fs
    t_grid = torch.linspace(0.0, (Nt-1)*dt, Nt)

    m = re.search(r'_(\d+)x(\d+)\.pkl$', os.path.basename(pkl_path))
    if m:
        R, C = int(m.group(1)), int(m.group(2))
        assert R*C == Ns
    else:
        n = int(round(math.sqrt(Ns)))
        assert n*n == Ns
        R = C = n

    r_list, c_list = [], []
    for i in range(Ns):
        r,c = serp_idx_to_rc(i, C)
        r_list.append(r); c_list.append(c)
    r_orig = torch.tensor(r_list, dtype=torch.float32)
    c_orig = torch.tensor(c_list, dtype=torch.float32)

    # Normalize coordinates (-1, 1)
    x_norm = (c_orig/(C-1))*2.0 - 1.0
    y_norm = (r_orig/(R-1))*2.0 - 1.0

    # Normalize amplitude
    scale = torch.max(torch.abs(U))
    U = U/(scale + 1e-12)

    # Normalize time
    t_norm = (t_grid/(t_grid[-1] + 1e-12))*2.0 - 1.0

    with torch.no_grad():
        E = torch.mean(torch.abs(U), dim=0) + 1e-6
        E = E / torch.sum(E)

    Lx = (C-1) * dx; Ly=(R-1) * dy; T=(Nt-1)*dt
    sx = 2.0/Lx; sy=2.0/Ly; st=2.0/T
    return {
        'U': U, 'Ns': Ns, 'Nt': Nt, 'dt': dt,
        'x_norm': x_norm, 'y_norm': y_norm, 't_norm': t_norm,
        'R': R, 'C': C, 't_grid': t_grid,
        'r_orig': r_orig, 'c_orig': c_orig,
        'scale': scale, 'E_t': E,
        'dx': dx, 'dy': dy,
        'sx': sx, 'sy': sy, 'st': st
    }

def make_matrix_from_vector(vec, R, C, serpentine=SERPENTINE_VIS):
    M = vec.reshape(R, C).copy()
    if serpentine:
        M[1::2, :] = M[1::2, ::-1]
    return M

def make_roi_indices(bundle, x0, x1, y0, y1):
    r = bundle['r_orig'].long()
    c = bundle['c_orig'].long()
    mask = (c >= x0) & (c < x1) & (r >= y0) & (r < y1)
    idx = torch.where(mask)[0].cpu().numpy().tolist()
    return idx

# ===========================
# Network Definitions (Required to load model)
# ===========================
class PlainMLP(nn.Module):
    """Standard MLP without Fourier features"""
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
    def __init__(self, young_modulus=YOUNG_MODULUS, poisson_ratio=POISSON_RATIO, density=DENSITY, thickness=THICKNESS):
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
        sx = scales['sx']; sy = scales['sy']; st = scales['st']
        w = self.u(xyt)
        g1 = torch.autograd.grad(w, xyt, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
        wx, wy, wt = g1[:, 0:1], g1[:, 1:2], g1[:, 2:3]
        g2x = torch.autograd.grad(wx, xyt, torch.ones_like(wx), create_graph=True, retain_graph=True)[0]
        g2y = torch.autograd.grad(wy, xyt, torch.ones_like(wy), create_graph=True, retain_graph=True)[0]
        g2t = torch.autograd.grad(wt, xyt, torch.ones_like(wt), create_graph=True, retain_graph=True)[0]
        wxx, wyy, wtt = g2x[:, 0:1], g2y[:, 1:2], g2t[:, 2:3]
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

def predict_time_slice_on_full_grid(model, bundle, t_idx, device='cpu'):
    R, C = bundle['R'], bundle['C']
    Ns = bundle['Ns']
    assert 0 <= t_idx < bundle['Nt']
    x = bundle['x_norm'].unsqueeze(1)
    y = bundle['y_norm'].unsqueeze(1)
    t_val = bundle['t_norm'][t_idx].view(1,1).repeat(Ns,1)
    xyt = torch.cat([x, y, t_val], dim=1).to(device)
    with torch.no_grad():
        uhat = model.u(xyt).cpu().numpy().reshape(R, C)
    M = uhat.copy()
    if SERPENTINE_VIS:
        M[1::2, :] = M[1::2, ::-1]
    return M

# ===========================
# Main Function: High SNR Comparison Mode
# ===========================
def run_high_snr_comparison_mode():
    print(">>> Entering [High SNR Dual Mode Output (Absolute Time Fixed + A-line Extraction)]...")

    # ==========================================
    # 1. Global Font Settings (Times New Roman)
    # ==========================================
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 16

    # ----------- 0. Parameter Input -----------
    root = tk.Tk()
    root.withdraw()

    step_mm = simpledialog.askfloat("Parameter Settings", "Please enter grid physical step size (mm):", initialvalue=0.2)
    if step_mm is None: return
    print(f"Physical step set to: {step_mm} mm")

    # ----------- File Selection -----------
    pkl_sparse = pick_pkl("[Step 1/3] Select Raw (Sparse/Noisy) PKL File")
    if not pkl_sparse: return

    model_path = filedialog.askopenfilename(title="[Step 2/3] Select Trained .pth Model File",
                                            filetypes=[("Model", "*.pth")])
    if not model_path: return

    pkl_gt = pick_pkl("[Step 3/3] Select High SNR Ground Truth PKL File")
    if not pkl_gt: return

    # ----------- Output Directory -----------
    model_dir = os.path.dirname(model_path)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(model_dir, f"HighSNR_AbsTime_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Results will be saved to: {out_dir}")

    # Create A-line output folder
    out_dir_aline = os.path.join(out_dir, "Aline_X50")
    os.makedirs(out_dir_aline, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------- Data Loading -----------
    bundle_sparse = prepare_dataset_from_pkl(pkl_sparse, FS, crop_cols=CROP)
    sparse_scale_factor = bundle_sparse['scale'].item()

    df_gt = pd.read_pickle(pkl_gt)

    # Get CROP start position for absolute time calculation
    if CROP is not None:
        crop_start, crop_end = CROP
        df_gt = df_gt.iloc[:, crop_start:crop_end]  # Sync CROP for GT
    else:
        crop_start = 0
        # crop_end = ... (implicitly handled by logic)

    U_gt_raw_all = df_gt.values

    R, C = bundle_sparse['R'], bundle_sparse['C']
    Nt = bundle_sparse['Nt']

    # ----------- Model Loading -----------
    model = KirchhoffLovePINN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ----------- Recover Sparse Mask -----------
    rng = np.random.default_rng(RAND_SEED)
    roi_idx_all = np.array(make_roi_indices(bundle_sparse, ROI_X0, ROI_X1, ROI_Y0, ROI_Y1))
    rng.shuffle(roi_idx_all)
    n_train = int(TRAIN_RATIO * len(roi_idx_all))
    train_idx = np.sort(roi_idx_all[:n_train]).tolist()

    mask_sparse = np.full(bundle_sparse['Ns'], False)
    mask_sparse[train_idx] = True

    # ----------- Frame-by-Frame Plotting -----------
    for t_idx in range(Nt):

        # ==========================================
        # 🔥 Key Modification: Absolute Time Calculation
        # ==========================================
        # t_idx is loop index (0, 1, 2...)
        # crop_start is the start frame (e.g., 245)
        # absolute_frame = 245 + 0, 245 + 1 ...
        absolute_frame = crop_start + t_idx
        t_us = (absolute_frame / FS) * 1e6  # Convert to microseconds

        # ==========================================
        # 2. Data Preparation
        # ==========================================
        full_noisy_vec = bundle_sparse['U'][:, t_idx].cpu().numpy() * sparse_scale_factor
        M_full_noisy = make_matrix_from_vector(full_noisy_vec, R, C, serpentine=SERPENTINE_VIS)

        sparse_mask_vec = np.full_like(full_noisy_vec, np.nan)
        sparse_mask_vec[mask_sparse] = full_noisy_vec[mask_sparse]
        M_sparse = make_matrix_from_vector(sparse_mask_vec, R, C, serpentine=SERPENTINE_VIS)

        M_pred_norm = predict_time_slice_on_full_grid(model, bundle_sparse, t_idx, device)
        M_pred = M_pred_norm * sparse_scale_factor

        u_gt = U_gt_raw_all[:, t_idx]
        M_gt = make_matrix_from_vector(u_gt, R, C, serpentine=SERPENTINE_VIS)

        def crop(M):
            return M[ROI_Y0:ROI_Y1, ROI_X0:ROI_X1]

        img_full_noisy = crop(M_full_noisy)
        img_sparse = crop(M_sparse)
        img_pred = crop(M_pred)
        img_gt = crop(M_gt)
        img_diff = img_pred - img_gt
        
        # ==========================================
        # New Feature: A-line Extraction (X = 50, Y = 0 - 50)
        # ==========================================
        x_global = 50
        x_local = x_global - ROI_X0

        if 0 <= x_local < img_full_noisy.shape[1]:
            y_max = min(51, img_full_noisy.shape[0])
            y_idx = np.arange(y_max)
            y_mm = y_idx * step_mm  # Coordinates are 0~10 mm

            # Extract A-line
            sig_full = img_full_noisy[y_idx, x_local]
            sig_sparse = img_sparse[y_idx, x_local]
            sig_pred = img_pred[y_idx, x_local]
            sig_gt = img_gt[y_idx, x_local]

            # -------------------------------
            # Left-Right Flip: map y=10mm to 0mm
            # -------------------------------
            sig_full_plot = sig_full[::-1]
            sig_sparse_plot = sig_sparse[::-1]
            sig_pred_plot = sig_pred[::-1]
            sig_gt_plot = sig_gt[::-1]

            # -------------------------------
            # A-line Plotting (Dots for Sparse Input)
            # -------------------------------
            fig_line, ax_line = plt.subplots(figsize=(8, 5))

            ax_line.plot(y_mm, sig_full_plot, label="Full Raw (Noisy)", linewidth=1.0)
            ax_line.plot(y_mm, sig_pred_plot, label="KL-PINN Recon", linewidth=2.0)
            ax_line.plot(y_mm, sig_gt_plot, label="High-SNR GT", linestyle="--", linewidth=2.0
                         , color="black",)

            # Sparse Input: only dots
            ax_line.plot(
                y_mm, sig_sparse_plot,
                linestyle="none", marker="o", markersize=6,
                label="Sparse Input"
            )

            ax_line.set_xlabel("y (mm)")
            ax_line.set_ylabel("Amplitude")
            ax_line.set_title(
                r"A-line at X = 10 mm | Time = %.2f $\mu$s"
                % t_us
            )
            ax_line.grid(True, alpha=0.3)
            ax_line.legend(loc="best", fontsize=10)

            save_line = os.path.join(out_dir_aline, f"aline_x50_t{t_idx:03d}_{t_us:.1f}us.png")
            plt.tight_layout()
            plt.savefig(save_line, dpi=200, bbox_inches="tight")
            plt.close(fig_line)

        # ==========================================
        # The following keeps your original 2D plotting logic
        # ==========================================
        limit = np.max(np.abs(img_gt))
        limit = max(limit, 1e-9)
        shared_vmin, shared_vmax = -limit, limit

        cmap_sparse = plt.cm.viridis.copy()
        cmap_sparse.set_bad("white")

        # Calculate Physical Extent
        h_pix, w_pix = img_sparse.shape
        width_mm = w_pix * step_mm
        height_mm = h_pix * step_mm
        phys_extent = [0, width_mm, 0, height_mm]

        # ==========================================
        # Helper Functions
        # ==========================================
        def add_colorbar(im, ax, position="right", size="5%", pad=0.1):
            divider = make_axes_locatable(ax)
            cax = divider.append_axes(position, size=size, pad=pad)
            plt.colorbar(im, cax=cax)

        def add_phys_grid(ax, w_mm, h_mm, step):
            xticks = np.arange(0, w_mm + step / 1000, step)
            yticks = np.arange(0, h_mm + step / 1000, step)
            ax.set_xticks(xticks, minor=True)
            ax.set_yticks(yticks, minor=True)
            ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
            ax.tick_params(which="minor", bottom=False, left=False)

        titles = ["1. Full Raw (Noisy)", "2. Sparse Input (Raw)", "3. KL-PINN Recon", "4. High-SNR GT", "5. Diff"]
        imgs = [img_full_noisy, img_sparse, img_pred, img_gt, img_diff]
        cmaps = ['viridis', cmap_sparse, 'viridis', 'viridis', 'viridis']
        interps = ['nearest', 'nearest', 'bicubic', 'bicubic', 'nearest']

        # ==========================================
        # 3. Layout A: Horizontal (Row)
        # ==========================================
        fig_row, axs_row = plt.subplots(1, 5, figsize=(28, 5.5))
        # Title uses modified t_us
        fig_row.suptitle(r"Time: %.2f $\mu$s (Frame %d)" % (t_us, absolute_frame), fontsize=18)

        for i, ax in enumerate(axs_row):
            im = ax.imshow(imgs[i], origin='lower', cmap=cmaps[i],
                           vmin=shared_vmin, vmax=shared_vmax,
                           interpolation=interps[i], extent=phys_extent)

            t_str = titles[i]
            if i == 4:
                mae_val = np.nanmean(np.abs(img_diff))
                t_str += f"\nMAE={mae_val:.2e}"
            ax.set_title(t_str, fontsize=16)

            ax.set_xlabel("x (mm)", fontsize=16)
            ax.set_ylabel("y (mm)", fontsize=16)
            add_colorbar(im, ax)

            if i == 1:
                add_phys_grid(ax, width_mm, height_mm, step_mm)

        plt.tight_layout()
        save_path_row = os.path.join(out_dir, f"compare_row_t{t_idx:03d}.png")
        plt.savefig(save_path_row, dpi=150, bbox_inches='tight')
        plt.close(fig_row)

        # ==========================================
        # 4. Layout B: Vertical (Column)
        # ==========================================
        fig_col, axs_col = plt.subplots(5, 1, figsize=(6, 16.5))
        # Title uses modified t_us
        fig_col.suptitle(r"Time: %.2f $\mu$s (Frame %d)" % (t_us, absolute_frame), fontsize=20, y=0.995)

        for i, ax in enumerate(axs_col):
            im = ax.imshow(imgs[i], origin='lower', cmap=cmaps[i],
                           vmin=shared_vmin, vmax=shared_vmax,
                           interpolation=interps[i], extent=phys_extent)

            t_str = titles[i]
            if i == 4:
                mae_val = np.nanmean(np.abs(img_diff))
                t_str += f" | MAE={mae_val:.2e}"
            ax.set_title(t_str, fontsize=23)

            ax.set_ylabel("y (mm)", fontsize=23)
            ax.set_xlabel("x (mm)", fontsize=23)
            add_colorbar(im, ax, size="3%")

            if i == 1:
                add_phys_grid(ax, width_mm, height_mm, step_mm)

        plt.tight_layout()
        save_path_col = os.path.join(out_dir, f"compare_col_t{t_idx:03d}.png")
        plt.savefig(save_path_col, dpi=300, bbox_inches='tight')
        plt.close(fig_col)

        if t_idx % 10 == 0 or t_idx == Nt - 1:
            print(f"Processing frame {t_idx + 1}/{Nt} (Abs: {absolute_frame}) -> Saved Phys: Row & Col")

    print(f"\nAll completed -> {out_dir}")

if __name__ == "__main__":
    run_high_snr_comparison_mode()
