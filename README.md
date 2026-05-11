# Laser Ultrasound Reconstruction KL-PINN

This repository contains the PyTorch implementation and datasets for the paper:
**"Sparse Wavefield Reconstruction and Defect Indication in Low-SNR Laser Ultrasonics Using Physics-Informed Neural Networks"**.

The current implementation uses a Kirchhoff-Love thin-plate physics-informed neural network (KL-PINN) to reconstruct dense laser ultrasonic wavefields from sparse, low-SNR measurements. The method is intended for both defect-free and defective samples and supports high-SNR ground-truth comparison during evaluation.

## Repository Structure

```text
.
├── data/
│   ├── intact/
│   │   ├── low_snr/             # Sparse/noisy intact-sample inputs
│   │   └── high_snr_gt/         # High-SNR intact-sample ground truth
│   └── damaged/
│       ├── low_snr/             # Sparse/noisy damaged-sample inputs
│       └── high_snr_gt/         # High-SNR damaged-sample ground truth
├── models/                      # Saved checkpoints and pre-trained models
├── src/                         # Reserved for reusable source modules
├── train.py                     # KL-PINN training script
├── evaluate.py                  # Reconstruction and visualization script
├── requirements.txt             # Python dependencies
└── README.md
```

## Training

```bash
python train.py --input data/intact/low_snr/intact_low_snr_50x100.pkl
```

The KL-PINN physics loss uses:

```text
rho*h*w_tt + D*(w_xxxx + 2*w_xxyy + w_yyyy) = 0
D = E*h^3 / [12*(1 - nu^2)]
```

Important physical parameters can be adjusted from the command line:

```bash
python train.py ^
  --young_modulus 70e9 ^
  --poisson_ratio 0.33 ^
  --density 2700 ^
  --thickness 0.2e-3 ^
  --dx 0.2e-3 ^
  --dy 0.2e-3
```

Models trained with the earlier second-order wave-equation PINN are not compatible with the current KL-PINN model class and should be retrained.
