<div align="center">

<!-- Replace the path below with your AETHER-BH mission patch image -->
<img src="assets/aether_bh_patch.png" alt="AETHER-BH Mission Patch" width="230"/>

# AETHER-BH

**Accretion, Entropy, Topology & High-Energy Radiation around Black Holes**

*GPU-Accelerated Multi-Messenger EM–GW & Wada Chaos Simulator for Coalescing Supermassive Black Hole Binaries*

[![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)](https://julialang.org/)
[![CUDA](https://img.shields.io/badge/GPU-CUDA.jl-76B900?logo=nvidia&logoColor=white)](https://cuda.juliagpu.org/)
[![Python](https://img.shields.io/badge/Plotting-Python%203.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Lab](https://img.shields.io/badge/Lab-NDC%20Lab-1f5a99)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-goldenrod.svg)](LICENSE)

</div>

---

## Overview

**AETHER-BH** is a high-performance scientific computing suite developed by the **Nonlinear Dynamics & Computing Lab (NDC Lab)**. It investigates how non-autonomous chaotic scattering, fractal **Wada basin boundaries**, and topological emptying govern the electromagnetic (EM) counterparts of coalescing supermassive black hole binaries (SMBHBs) embedded in magnetized dark-matter halos.

By integrating ensembles of $10^6$ test particles on NVIDIA GPUs via `CUDA.jl`, AETHER-BH bridges **nonlinear dynamics** and **multi-messenger astrophysics**, directly linking chaotic saddle dynamics to synthetic synchrotron light curves, broadband flickering spectra, charge segregation, and EM–GW precursor lags.

---

## Physical Model & Key Features (v2.1)

* **Autonomous IMR Binary Driver:** Effective $1\text{PN} + 2.5\text{PN}$ radiation-reaction inspiral $\rightarrow$ $C^1$-smooth merger transition $\rightarrow$ quadrupolar quasi-normal mode (QNM) ringdown, generating synchronized gravitational waveforms $h_+(t)$, $h_\times(t)$, and $|h(t)|$.
* **Magnetized Astrophysical Environment:** Plummer dark-matter halo potential coupled to planar Lorentz-MHD fields (poloidal + toroidal) and synchrotron radiation-reaction drag across multiple plasma species (Base Ions, Protons, Neutrons, and Electrons).
* **2-Pass Wada Boundary vs. Regular Bulk Decomposition:** Separates the total synthetic synchrotron luminosity $L_{\mathrm{sync}}(t)$ into particles trapped on the fractal Wada saddle versus regular basin interiors, isolating the chaotic origin of post-merger emission.
* **Post-Burn-In Spectral & Time-Series Diagnostics:**
  * Automatic initial grid-relaxation discard (*burn-in* window $\Delta t_{\mathrm{burn}} = 6.0\,M$).
  * Moving-average detrending, raw & detrended Power Spectral Density $\mathrm{PSD}(f)$, and sliding-window STFT spectral slope evolution $\alpha_{\mathrm{PSD}}(t)$.
  * Multi-messenger EM–GW cross-correlation $\mathcal{C}_{\mathrm{EM\text{-}GW}}(\Delta t)$ measuring precursor time lags ($\Delta t_{\mathrm{lag}} < 0$).
* **Species-Scaled Synchrotron Hardness:** Dynamic spectral hardness ratio $\mathrm{HR}(t) = L_{\mathrm{hard}}/L_{\mathrm{sync}}$ calibrated by each species' cyclotron scale ($\omega_{\mathrm{hard}, s} = \kappa\, |q/m|_s B_{\mathrm{pol}}$).
* **High-Resolution 2D Spacetime Electrodynamics:** 120-bin radial spacetime matrices of effective charge density $\rho_q(R, t) = n_p - n_e$ and Gauss-induced radial electric field $E_R(R, t)$.
* **GPU-Native $1\sigma$ Uncertainty Bands:** Spatially interleaved $K$-fold sub-ensemble reductions ($K = 10$) computed directly on GPU with zero atomic contention, providing $\pm 1\sigma$ confidence bands and error bars across all observables.
* **Launch-Epoch Robustness Sweep:** Automated multi-epoch validation ($t_{\mathrm{launch}} \in \{20M, 40M, 55M\}$) confirming physical invariance of precursor lags and broadband flickering slopes.

---

## Repository Structure

```text
aether-bh/
├── assets/
│   ├── aether_bh_patch.png          # AETHER-BH mission patch
│   └── ndc_lab_patch.png            # NDC Lab emblem
├── aether_bh_v2_1_cuda.jl           # Main GPU simulator (Julia + CUDA.jl)
├── plot_aether_bh_v2_1.py           # 600 DPI + Vector PDF publication plotting suite
├── results_aether_bh_v2_1/          # Generated simulation outputs & figures
└── README.md
```

---

## Requirements & Installation

### 1. Julia + CUDA (GPU Simulation)
Requires **Julia 1.10+** and an **NVIDIA GPU** with compatible CUDA drivers. Install the required packages from the Julia REPL:

```julia
using Pkg
Pkg.add(["CUDA", "FFTW", "Plots"])
```

### 2. Python (Publication-Grade Plotting)
Requires **Python 3.9+**, `numpy`, and `matplotlib` (with a local LaTeX installation recommended for `usetex=True` typography):

```bash
pip install numpy matplotlib
```

---

## Quick Start

### Step 1: Run the GPU Simulation
```bash
julia aether_bh_v2_1_cuda.jl
```
This integrates $10^6$ particles per species across the launch-epoch sweep and writes all structured `.txt` datasets into `results_aether_bh_v2_1/`.

### Step 2: Generate Publication Figures (600 DPI PNG + PDF)
```bash
python3 plot_aether_bh_v2_1.py
```

### Output Organization
```text
results_aether_bh_v2_1/
├── 01_binary_gw/                    # IMR binary trajectory & GW strain waveforms
├── 02_lightcurves_psd/              # L_sync (±1σ), detrended PSD, EM–GW cross-correlation
├── 03_spectrogram_stft/             # Sliding-window STFT matrices & alpha_PSD(t)
├── 04_wada_vs_bulk_emission/        # 2-pass Wada Boundary vs. Regular Bulk emission
├── 05_spectral_hardness/            # Species-scaled Hardness Ratio HR(t) & <omega_sync>
├── 06_charge_segregation_spacetime/ # 120-bin 2D matrices for rho_q(R,t) & E_R(R,t)
├── 07_accretion_escape_energy/      # Capture/escape fluxes & EM/GW energy budget
├── 08_basins_topology/              # Basin entropy (S_b, S_bb) & Wada fractions (f_W3)
├── 09_launch_epoch_sweep/           # Multi-epoch robustness table (t_launch = 20M, 40M, 55M)
└── 10_figures/                      # 600 DPI PNG + Vector PDF publication panels
```

---

## Citation

If you use **AETHER-BH** or its methodology in your research, please cite:

```bibtex
@software{ribeiro_aether_bh_2026,
  author       = {Ribeiro, Mauricio A.},
  title        = {{AETHER-BH}: GPU-Accelerated Multi-Messenger EM--GW and Wada Chaos Simulator for Coalescing SMBHBs},
  year         = {2026},
  publisher    = {Nonlinear Dynamics \& Computing Lab (NDC Lab)},
  version      = {v2.1},
  url          = {https://github.com/<your-org>/aether-bh}
}
```

---

## License & Contact

Distributed under the **MIT License**. See `LICENSE` for more information.

Developed by **Mauricio A. Ribeiro** — **Nonlinear Dynamics & Computing Lab (NDC Lab)**.