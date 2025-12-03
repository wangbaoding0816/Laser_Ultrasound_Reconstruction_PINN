# Laser_Ultrasound_Reconstruction_PINN
This repository contains the PyTorch implementation and datasets for the paper: **"[Robust Sparse Wavefield Reconstruction and Defect Localization in Low-SNR Laser Ultrasonics Using Physics-Informed Neural Networks]"**.

We propose a Physics-Informed Neural Network (PINN) framework to reconstruct high-fidelity laser ultrasound signals from low-SNR measurements. The method is validated on both defect-free and defective samples.

## 📂 Repository Structure

```text
.
├── data/
│   ├── defect_free/
│   │   ├── low_snr/       # Input: Noisy signals (Defect-free)
│   │   └── high_snr_gt/   # Ground Truth: Clean signals (Defect-free)
│   ├── defective/
│   │   ├── low_snr/       # Input: Noisy signals (Defective)
│   │   └── high_snr_gt/   # Ground Truth: Clean signals (Defective)
├── models/                # Saved checkpoints and pre-trained models
├── src/                   # Source code for PINN, loss functions, etc.
├── train.py               # Script to train the PINN
├── evaluate.py            # Script to test and visualize results
├── requirements.txt       # Python dependencies
└── README.md
