# Volterra Neural Networks (VNNs) with RKHS Projections

**Academic Research Project — CentraleSupélec (SDI Track, 2024–2025)**

This repository contains a 200-hour academic research project conducted at **CentraleSupélec / Inria (CVN)**, supervised by **J.-C. Pesquet** and **H. Krim**. The project reproduces and extends [Volterra Neural Networks (VNNs) (Roheda et al., JMLR 2024)](https://www.jmlr.org/papers/v25/21-1130.html) by introducing **Reproducing Kernel Hilbert Space (RKHS) projections** on a one-stream (RGB) VNN architecture for video action recognition.

## Objectives
1. **Reproduce baseline VNNs** on video action recognition benchmarks (HMDB-51).
2. **Formulate RKHS projections** for a second-order one-stream (RGB) Volterra layer to model nonlinear interactions with reduced parameter complexity.
3. **Evaluate and compare** baseline VNNs vs RKHS-enhanced VNNs on accuracy and computational efficiency.

## Mathematical Intuition
Following Franz & Schölkopf (2006), an order-$n$ Volterra series expansion can be connected to an inhomogeneous polynomial kernel:

$$k(x, y) = (\langle x, y \rangle + 1)^n$$

For our one-stream RGB VNN, we approximate second-order Volterra interactions via an RKHS projection:

<div align="center">
  <img src="figures/rkhs_formule.png" alt="RKHS Formula">
</div>div>

## Repository Structure
```text
Volterra-RKHS/
├── config/                        # Dataset and path configuration
├── network/                       # VNN and RKHS-VNN model architectures
├── train/                         # Training utilities
├── jobs/                          # SLURM batch scripts for cluster runs
├── figures/                       # Architecture diagrams and plots
├── results/                       # Saved experiment outputs
├── train_VNN_RKHS_RGB.py          # Main one-stream RGB RKHS-VNN training script
├── simple_training.py             # Simplified VNN training script
├── train_basic_VNN_toy_dataset.py # Toy dataset VNN baseline
├── train_RKHS_toy_dataset.py      # Toy dataset RKHS-VNN experiment
├── Inference.py                   # Model inference script
├── simple_vnn_hmdb51_metrics.csv  # Logged HMDB-51 metrics
├── requirements.txt
└── LICENSE
```

## Getting Started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure dataset paths in `config/`.
3. Run training on the one-stream RGB RKHS-VNN:
   ```bash
   python3 train_VNN_RKHS_RGB.py
   ```
   Or run the simplified baseline / toy-dataset scripts (`simple_training.py`, `train_RKHS_toy_dataset.py`).

## Citation
```bibtex
@article{roheda2024volterra,
  title={Volterra Neural Networks (VNNs)},
  author={Roheda, Siddharth and Krim, Hamid and Jiang, Bo},
  journal={Journal of Machine Learning Research},
  volume={25},
  pages={1--29},
  year={2024},
  url={https://www.jmlr.org/papers/v25/21-1130.html}
}
```

## Authors & Acknowledgments
- **Authors**: Clément Leprêtre ([LinkedIn](https://www.linkedin.com/in/clement-lepretre)) & Salim Gazzeh
- **Institution**: CentraleSupélec (SDI) / Inria (CVN)
- **Supervisors**: J.-C. Pesquet, H. Krim — Tutor: A. Minasyan



























































