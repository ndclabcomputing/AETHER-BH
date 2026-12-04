#!/usr/bin/env python3
# ==============================================================================
# AETHER-BH v2.1 | Nonlinear Dynamics & Computing Lab (NDC Lab)
# Publication-Grade Multi-Panel Plotting Suite (Nature / PRD / ApJ Style)
#
# Reads .TXT outputs from aether_bh_v2_1_cuda.jl (results_aether_bh_v2_1/)
# Upgrades in v2.1:
#   - Shaded 1-sigma confidence bands (K_FOLDS = 10) on light curves, Wada vs.
#     Bulk emission, STFT spectral slope, and scaled spectral hardness HR(t).
#   - 1-sigma error bars on launch-epoch robustness sweep (lag & alpha_PSD).
#   - Shaded burn-in discard window (t < t_burn_end) on time-series panels.
#   - Gouraud-interpolated high-resolution (120 radial bins) spacetime maps
#     for rho_q(R, t) and E_R(R, t).
#   - Full LaTeX typography (600 DPI PNG + Vector PDF), non-overlapping legends.
# ==============================================================================

import os
import re
import shutil
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator, LogLocator
from matplotlib.colors import TwoSlopeNorm

# ==============================================================================
# 1. GLOBAL PUBLICATION STYLING (LaTeX + Serif + 600 DPI)
# ==============================================================================
ROOT_DIR = "results_aether_bh_v2_1"
FIG_DIR = os.path.join(ROOT_DIR, "10_figures")
os.makedirs(FIG_DIR, exist_ok=True)

USE_TEX = shutil.which("latex") is not None

plt.rcParams.update({
    "text.usetex": USE_TEX,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.minor.size": 2.3,
    "ytick.minor.size": 2.3,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

if USE_TEX:
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{amssymb}"

SPECIES_META = {
    "base_ion": {
        "label": r"Base Ion ($q/m = +0.10$)",
        "short": r"Base Ion",
        "color": "#1f5a99",
        "ls": "-",
        "lw": 1.65,
    },
    "proton": {
        "label": r"Proton ($q/m = +0.25$)",
        "short": r"Proton",
        "color": "#c0392b",
        "ls": "-",
        "lw": 1.80,
    },
    "neutron": {
        "label": r"Neutron ($q/m = 0.00$)",
        "short": r"Neutron",
        "color": "#27824a",
        "ls": "--",
        "lw": 1.55,
    },
    "electron": {
        "label": r"Electron ($q/m = -0.80$)",
        "short": r"Electron",
        "color": "#7d3c98",
        "ls": "-",
        "lw": 1.80,
    },
}

SPECIES_ORDER = ["base_ion", "proton", "neutron", "electron"]
CHARGED_SPECIES = ["base_ion", "proton", "electron"]

FOOTER_TEXT = (
    r"AETHER-BH v2.1 $\cdot$ Nonlinear Dynamics \& Computing Lab (NDC Lab)"
    if USE_TEX else
    "AETHER-BH v2.1 | Nonlinear Dynamics & Computing Lab (NDC Lab)"
)


# ==============================================================================
# 2. DATA LOADING UTILITIES
# ==============================================================================
def load_txt_table(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required data file not found: {path}")
    arr = np.loadtxt(path, comments="#")
    return arr if arr.ndim > 1 else arr.reshape(1, -1)


def parse_header_float(path, pattern, default=np.nan):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    m = re.search(pattern, header)
    return float(m.group(1)) if m else default


def parse_header_val_err(path, key, default=(np.nan, 0.0)):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    pattern = rf"{key}\s*=\s*([+-]?\d*\.?\d+|NaN)\s*\+/-\s*([+-]?\d*\.?\d+|NaN)"
    m = re.search(pattern, header)
    if m:
        return float(m.group(1)), float(m.group(2))
    return default


def load_sweep_table(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            rows.append({
                "t_launch": float(p[0]),
                "species": p[1],
                "qm": float(p[2]),
                "alpha_raw": float(p[3]),
                "sig_araw": float(p[4]),
                "alpha_det": float(p[5]),
                "sig_adet": float(p[6]),
                "t_lag_raw": float(p[7]),
                "sig_lraw": float(p[8]),
                "t_lag_det": float(p[9]),
                "sig_ldet": float(p[10]),
                "c_max_raw": float(p[11]),
                "Sb": float(p[12]),
                "f_W3_phys": float(p[13]),
                "E_EM": float(p[14]),
            })
    return rows


def load_all_datasets(root):
    data = {}

    # 1. Binary & GW waveform
    b_arr = load_txt_table(os.path.join(root, "01_binary_gw", "binary_imr_gw.txt"))
    data["binary"] = {
        "t": b_arr[:, 0],
        "r_bin": b_arr[:, 1],
        "E_1pn": b_arr[:, 2],
        "h_plus": b_arr[:, 3],
        "h_cross": b_arr[:, 4],
        "h_mod": b_arr[:, 5],
        "omega_gw": b_arr[:, 6],
        "phase": b_arr[:, 7].astype(int),
    }
    mr_idx = np.where(data["binary"]["phase"] == 1)[0]
    data["t_m"] = float(data["binary"]["t"][mr_idx[0]]) if len(mr_idx) > 0 else 64.92

    # 2. Per-species datasets
    data["species"] = {}
    t_burn_end = np.nan
    for sp in SPECIES_ORDER:
        lc_path = os.path.join(root, "02_lightcurves_psd", f"lightcurve_{sp}.txt")
        lc = load_txt_table(lc_path)
        if np.isnan(t_burn_end):
            t_burn_end = parse_header_float(lc_path, r"t_burn_end\s*=\s*([+-]?\d*\.?\d+)", 46.0)

        psd_path = os.path.join(root, "02_lightcurves_psd", f"psd_{sp}.txt")
        psd = load_txt_table(psd_path)
        alpha_raw, alpha_raw_std = parse_header_val_err(psd_path, "alpha_raw")
        alpha_det, alpha_det_std = parse_header_val_err(psd_path, "alpha_det")

        cc_path = os.path.join(root, "02_lightcurves_psd", f"em_gw_crosscorr_{sp}.txt")
        cc = load_txt_table(cc_path)
        t_lag_raw, t_lag_raw_std = parse_header_val_err(cc_path, "t_lag_raw")
        t_lag_det, t_lag_det_std = parse_header_val_err(cc_path, "t_lag_det")
        c_max_raw = parse_header_float(cc_path, r"C_max_raw\s*=\s*([+-]?\d*\.?\d+)")

        stft = load_txt_table(os.path.join(root, "03_spectrogram_stft", f"stft_evolution_{sp}.txt"))
        dec = load_txt_table(os.path.join(root, "04_wada_vs_bulk_emission", f"wada_vs_bulk_{sp}.txt"))

        hrd_path = os.path.join(root, "05_spectral_hardness", f"spectral_hardness_{sp}.txt")
        hrd = load_txt_table(hrd_path)
        omega_hard = parse_header_float(hrd_path, r"omega_hard\s*=\s*([+-]?\d*\.?\d+)")

        fl = load_txt_table(os.path.join(root, "07_accretion_escape_energy", f"flux_rates_{sp}.txt"))

        data["species"][sp] = {
            "t": lc[:, 0],
            "L_sync": lc[:, 1],
            "L_std": lc[:, 2],
            "P_avg": lc[:, 3],
            "dL_det": lc[:, 4],
            "h_mod": lc[:, 5],
            "freq": psd[:, 0],
            "psd_raw": psd[:, 1],
            "psd_det": psd[:, 2],
            "alpha_raw": alpha_raw,
            "alpha_raw_std": alpha_raw_std,
            "alpha_det": alpha_det,
            "alpha_det_std": alpha_det_std,
            "lags": cc[:, 0],
            "cc_raw": cc[:, 1],
            "cc_det": cc[:, 2],
            "t_lag_raw": t_lag_raw,
            "t_lag_raw_std": t_lag_raw_std,
            "c_max_raw": c_max_raw,
            "t_lag_det": t_lag_det,
            "t_lag_det_std": t_lag_det_std,
            "stft_t": stft[:, 0],
            "stft_alpha": stft[:, 1],
            "stft_alpha_std": stft[:, 2],
            "stft_fpeak": stft[:, 3],
            "L_bound": dec[:, 1],
            "L_bound_std": dec[:, 2],
            "L_bulk": dec[:, 3],
            "L_bulk_std": dec[:, 4],
            "ratio_bk": dec[:, 5],
            "L_soft": hrd[:, 1],
            "L_hard": hrd[:, 2],
            "HR": hrd[:, 3],
            "HR_std": hrd[:, 4],
            "om_avg": hrd[:, 5],
            "omega_hard": omega_hard,
            "Gamma_acc": fl[:, 6],
            "Gamma_esc": fl[:, 7],
        }

    data["t_burn_end"] = t_burn_end

    # 3. High-resolution spacetime charge segregation & electric field (120 bins)
    cdir = os.path.join(root, "06_charge_segregation_spacetime")
    cs = load_txt_table(os.path.join(cdir, "charge_segregation_index.txt"))
    data["charge_ts"] = {"t": cs[:, 0], "Q_seg": cs[:, 1], "max_ER": cs[:, 2]}
    data["spacetime"] = {
        "R": np.loadtxt(os.path.join(cdir, "R_grid.txt")),
        "t": np.loadtxt(os.path.join(cdir, "t_grid.txt")),
        "rho_q": np.loadtxt(os.path.join(cdir, "rho_q_spacetime.txt")),
        "ER": np.loadtxt(os.path.join(cdir, "ER_spacetime.txt")),
    }

    # 4. Launch epoch sensitivity sweep
    data["sweep"] = load_sweep_table(
        os.path.join(root, "09_launch_epoch_sweep", "launch_epoch_sensitivity.txt")
    )

    return data


def style_axes(ax, minor_x=True, minor_y=True):
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, color="#cccccc", alpha=0.8)
    if minor_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if minor_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def add_merger_marker(ax, t_m, color="#444444", label_text=False):
    ax.axvline(t_m, color=color, linestyle="--", linewidth=1.05, zorder=5)
    if label_text:
        ymin, ymax = ax.get_ylim()
        ax.text(t_m + 0.5, ymax - 0.08 * (ymax - ymin), r"$t_m$",
                fontsize=8.5, color=color, va="top", ha="left")


def add_burnin_shade(ax, t_start, t_burn_end, label_text=False):
    ax.axvspan(t_start, t_burn_end, color="#d5dbdb", alpha=0.35, zorder=1)
    ax.axvline(t_burn_end, color="#808b96", linestyle=":", linewidth=0.9, zorder=2)
    if label_text:
        ymin, ymax = ax.get_ylim()
        ax.text(0.5 * (t_start + t_burn_end), ymax - 0.06 * (ymax - ymin),
                r"Burn-in", fontsize=7.2, color="#566573", ha="center", va="top", rotation=90)


def title_fmt(letter, text):
    return rf"\textbf{{({letter})}} {text}" if USE_TEX else f"({letter}) {text}"


# ==============================================================================
# 3. FIGURE 1: MASTER 6-PANEL MULTI-MESSENGER OVERVIEW (WITH 1-SIGMA & BURN-IN)
# ==============================================================================
def plot_fig1_master(data):
    t_m = data["t_m"]
    t_burn = data["t_burn_end"]
    t_obs = data["species"]["proton"]["t"]
    t_min, t_max = t_obs[0], t_obs[-1]

    b = data["binary"]
    mask_b = (b["t"] >= t_min) & (b["t"] <= t_max)

    fig = plt.figure(figsize=(13.4, 11.6))
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.26, top=0.90, bottom=0.07)

    # (a) GW Strain
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(b["t"][mask_b], b["h_plus"][mask_b], color="#111111", lw=1.35, label=r"$h_+(t)$")
    ax_a.plot(b["t"][mask_b], b["h_cross"][mask_b], color="#7f8c8d", lw=1.15, ls="--", label=r"$h_\times(t)$")
    ax_a.plot(b["t"][mask_b], b["h_mod"][mask_b], color="#e67e22", lw=2.0, label=r"$|h(t)|$")
    add_merger_marker(ax_a, t_m, label_text=True)
    ax_a.set_xlim(t_min, t_max)
    ax_a.set_xlabel(r"Time $t/M$")
    ax_a.set_ylabel(r"Dimensionless Strain")
    ax_a.set_title(title_fmt("a", "Gravitational-Wave Chirp and QNM Ringdown"), loc="left")
    style_axes(ax_a)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#cccccc", ncol=3, handlelength=1.7, columnspacing=0.8)

    # (b) Synthetic Synchrotron Light Curves (+/- 1-sigma bands)
    ax_b = fig.add_subplot(gs[0, 1])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        s = data["species"][sp]
        y = np.maximum(s["L_sync"], 1e-12)
        ylo = np.maximum(s["L_sync"] - s["L_std"], 1e-12)
        yhi = np.maximum(s["L_sync"] + s["L_std"], 1e-12)
        ax_b.plot(t_obs, y, color=m["color"], ls=m["ls"], lw=m["lw"])
        ax_b.fill_between(t_obs, ylo, yhi, color=m["color"], alpha=0.22, linewidth=0)
    ax_b.set_yscale("log")
    add_burnin_shade(ax_b, t_min, t_burn)
    add_merger_marker(ax_b, t_m)
    ax_b.set_xlim(t_min, t_max)
    ax_b.set_xlabel(r"Time $t/M$")
    ax_b.set_ylabel(r"Synthetic Luminosity $L_{\mathrm{sync}}(t)$")
    ax_b.set_title(title_fmt("b", r"Synthetic Synchrotron Light Curves ($\pm 1\sigma$)"), loc="left")
    style_axes(ax_b, minor_y=False)
    ax_b.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))

    # (c) Post-Burn-In Detrended PSD (Flickering)
    ax_c = fig.add_subplot(gs[1, 0])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        s = data["species"][sp]
        lbl = rf"{m['short']} ($\alpha_{{\mathrm{{det}}}} = {s['alpha_det']:.2f} \pm {s['alpha_det_std']:.2f}$)"
        ax_c.loglog(s["freq"], np.maximum(s["psd_det"], 1e-26), color=m["color"], lw=m["lw"], label=lbl)
    ax_c.set_xlabel(r"Frequency $f\,[M^{-1}]$")
    ax_c.set_ylabel(r"Detrended $\mathrm{PSD}(f)$")
    ax_c.set_title(title_fmt("c", "Post-Burn-In Broadband Synchrotron Flickering"), loc="left")
    style_axes(ax_c, minor_x=False, minor_y=False)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # (d) Post-Burn-In Multi-Messenger EM-GW Cross-Correlation
    ax_d = fig.add_subplot(gs[1, 1])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        s = data["species"][sp]
        lbl = rf"{m['short']} ($\Delta t_{{\mathrm{{lag}}}} = {s['t_lag_raw']:+.2f} \pm {s['t_lag_raw_std']:.2f}M$)"
        ax_d.plot(s["lags"], s["cc_raw"], color=m["color"], lw=m["lw"], label=lbl)
        ax_d.scatter([s["t_lag_raw"]], [s["c_max_raw"]], color=m["color"], s=28, zorder=6, edgecolor="white", lw=0.6)
    ax_d.axvline(0.0, color="#333333", ls=":", lw=1.1)
    ax_d.axhline(0.0, color="#aaaaaa", ls="-", lw=0.7)
    ax_d.set_xlabel(r"Time Lag $\Delta t/M$ ($\Delta t < 0$: EM Precursor)")
    ax_d.set_ylabel(r"Correlation $\mathcal{C}_{\mathrm{EM\text{-}GW}}(\Delta t)$"
                    if USE_TEX else r"Correlation $\mathcal{C}_{\mathrm{EM-GW}}(\Delta t)$")
    ax_d.set_title(title_fmt("d", "Post-Burn-In EM--GW Cross-Correlation" if USE_TEX
                             else "Post-Burn-In EM-GW Cross-Correlation"), loc="left")
    style_axes(ax_d)
    ax_d.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # (e) Charge Segregation & Peak Induced Field
    ax_e = fig.add_subplot(gs[2, 0])
    cts = data["charge_ts"]
    l1 = ax_e.plot(cts["t"], cts["Q_seg"], color="#0e6655", lw=2.0, label=r"$\mathcal{Q}_{\mathrm{seg}}(t)$")
    ax_e.set_xlim(t_min, t_max)
    ax_e.set_xlabel(r"Time $t/M$")
    ax_e.set_ylabel(r"Charge Segregation Index $\mathcal{Q}_{\mathrm{seg}}(t)$", color="#0e6655")
    ax_e.tick_params(axis="y", colors="#0e6655")
    add_burnin_shade(ax_e, t_min, t_burn)
    add_merger_marker(ax_e, t_m)
    style_axes(ax_e)

    ax_e2 = ax_e.twinx()
    l2 = ax_e2.plot(cts["t"], cts["max_ER"], color="#9b2226", lw=1.7, ls="--", label=r"$\max_R |E_R(R,t)|$")
    ax_e2.set_ylabel(r"Peak Induced Field $\max_R |E_R|$", color="#9b2226")
    ax_e2.tick_params(axis="y", colors="#9b2226")
    ax_e2.yaxis.set_minor_locator(AutoMinorLocator())
    ax_e.legend(l1 + l2, [l.get_label() for l in (l1 + l2)], loc="upper right",
                frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
    ax_e.set_title(title_fmt("e", "Charge Segregation and Induced Radial Field"), loc="left")

    # (f) Topological Emptying (Capture Fluxes)
    ax_f = fig.add_subplot(gs[2, 1])
    for sp in SPECIES_ORDER:
        m = SPECIES_META[sp]
        ax_f.plot(t_obs, data["species"][sp]["Gamma_acc"], color=m["color"], ls=m["ls"], lw=m["lw"])
    add_burnin_shade(ax_f, t_min, t_burn, label_text=True)
    add_merger_marker(ax_f, t_m)
    ax_f.set_xlim(t_min, t_max)
    ax_f.set_xlabel(r"Time $t/M$")
    ax_f.set_ylabel(r"Accretion Capture Rate $\Gamma_{\mathrm{acc}}(t)\,[M^{-1}]$")
    ax_f.set_title(title_fmt("f", "Topological Emptying: Capture Accretion Fluxes"), loc="left")
    style_axes(ax_f)

    # Shared top legend outside data regions
    handles = [
        mpl.lines.Line2D([0], [0], color=SPECIES_META[sp]["color"], ls=SPECIES_META[sp]["ls"],
                         lw=2.0, label=SPECIES_META[sp]["label"])
        for sp in SPECIES_ORDER
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=4, frameon=True, facecolor="#f8f9fa", edgecolor="#cccccc", fontsize=9.3)
    fig.text(0.5, 0.015, FOOTER_TEXT, ha="center", va="center", fontsize=8.5, color="#555555")

    out_base = os.path.join(FIG_DIR, "fig1_aether_bh_v2_1_multimessenger_master")
    fig.savefig(out_base + ".png", dpi=600)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved: {out_base}.png / .pdf")


# ==============================================================================
# 4. FIGURE 2: WADA CHAOS EMISSION, STFT HARDENING & SCALED HARDNESS (+/- 1-SIGMA)
# ==============================================================================
def plot_fig2_wada_chaos(data):
    t_m = data["t_m"]
    t_burn = data["t_burn_end"]
    t_obs = data["species"]["electron"]["t"]
    t_min, t_max = t_obs[0], t_obs[-1]

    fig = plt.figure(figsize=(13.2, 9.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.26, top=0.92, bottom=0.08)

    # (a) Electron Emission: Wada Boundary vs Regular Bulk (+/- 1-sigma)
    ax_a = fig.add_subplot(gs[0, 0])
    re_d = data["species"]["electron"]
    yb = np.maximum(re_d["L_bound"], 1e-11)
    yk = np.maximum(re_d["L_bulk"], 1e-11)
    ax_a.plot(t_obs, yb, color="#c0392b", lw=2.1, label=r"Wada / Fractal Boundary ($\pm 1\sigma$)")
    ax_a.fill_between(t_obs, np.maximum(re_d["L_bound"] - re_d["L_bound_std"], 1e-11),
                      np.maximum(re_d["L_bound"] + re_d["L_bound_std"], 1e-11),
                      color="#c0392b", alpha=0.22, linewidth=0)
    ax_a.plot(t_obs, yk, color="#1f4e78", lw=2.0, ls="--", label=r"Regular Basin Bulk ($\pm 1\sigma$)")
    ax_a.fill_between(t_obs, np.maximum(re_d["L_bulk"] - re_d["L_bulk_std"], 1e-11),
                      np.maximum(re_d["L_bulk"] + re_d["L_bulk_std"], 1e-11),
                      color="#1f4e78", alpha=0.20, linewidth=0)
    ax_a.set_yscale("log")
    add_burnin_shade(ax_a, t_min, t_burn)
    add_merger_marker(ax_a, t_m, label_text=True)
    ax_a.set_xlim(t_min, t_max)
    ax_a.set_xlabel(r"Time $t/M$")
    ax_a.set_ylabel(r"Mean Power per Particle $\langle P_{\mathrm{sync}}\rangle$")
    ax_a.set_title(title_fmt("a", "Electron Emission: Wada Boundary vs. Regular Bulk"), loc="left")
    style_axes(ax_a, minor_y=False)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # (b) Boundary-to-Bulk Enhancement Ratio
    ax_b = fig.add_subplot(gs[0, 1])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        rat = np.maximum(data["species"][sp]["ratio_bk"], 1e-3)
        ax_b.plot(t_obs, rat, color=m["color"], lw=m["lw"], label=m["label"])
    ax_b.axhline(1.0, color="#666666", ls=":", lw=1.0)
    ax_b.set_yscale("log")
    add_burnin_shade(ax_b, t_min, t_burn)
    add_merger_marker(ax_b, t_m)
    ax_b.set_xlim(t_min, t_max)
    ax_b.set_xlabel(r"Time $t/M$")
    ax_b.set_ylabel(r"Enhancement Ratio $L_{\mathrm{bound}} / L_{\mathrm{bulk}}$")
    ax_b.set_title(title_fmt("b", "Chaotic Saddle Radiative Enhancement Factor"), loc="left")
    style_axes(ax_b, minor_y=False)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # (c) STFT Spectral Slope Evolution alpha_PSD(t) (+/- 1-sigma)
    ax_c = fig.add_subplot(gs[1, 0])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        s = data["species"][sp]
        ax_c.plot(s["stft_t"], s["stft_alpha"], color=m["color"], lw=m["lw"], marker="o",
                  ms=3.0, label=rf"{m['short']} ($\pm 1\sigma$)")
        ax_c.fill_between(s["stft_t"], s["stft_alpha"] - s["stft_alpha_std"],
                          s["stft_alpha"] + s["stft_alpha_std"],
                          color=m["color"], alpha=0.18, linewidth=0)
    add_merger_marker(ax_c, t_m, label_text=True)
    ax_c.set_xlim(t_burn, t_max)
    ax_c.set_xlabel(r"Sliding-Window Center $t/M$ (Post-Burn-In)")
    ax_c.set_ylabel(r"Local Spectral Slope $\alpha_{\mathrm{PSD}}(t)$")
    ax_c.set_title(title_fmt("c", "STFT Noise-Spectrum Hardening Across Coalescence"), loc="left")
    style_axes(ax_c)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # (d) Scaled Synchrotron Spectral Hardness Ratio HR(t) (+/- 1-sigma)
    ax_d = fig.add_subplot(gs[1, 1])
    for sp in CHARGED_SPECIES:
        m = SPECIES_META[sp]
        s = data["species"][sp]
        lbl = rf"{m['short']} ($\omega_{{\mathrm{{th}}}} = {s['omega_hard']:.2f}$)"
        ax_d.plot(t_obs, s["HR"], color=m["color"], lw=m["lw"], label=lbl)
        ax_d.fill_between(t_obs, np.clip(s["HR"] - s["HR_std"], 0.0, 1.0),
                          np.clip(s["HR"] + s["HR_std"], 0.0, 1.0),
                          color=m["color"], alpha=0.20, linewidth=0)
    add_burnin_shade(ax_d, t_min, t_burn)
    add_merger_marker(ax_d, t_m)
    ax_d.set_xlim(t_min, t_max)
    ax_d.set_ylim(-0.04, 1.06)
    ax_d.set_xlabel(r"Time $t/M$")
    ax_d.set_ylabel(r"Scaled Hardness $\mathrm{HR}(t) = L_{\mathrm{hard}} / L_{\mathrm{sync}}$")
    ax_d.set_title(title_fmt("d", r"Species-Scaled Synchrotron Spectral Hardness ($\pm 1\sigma$)"), loc="left")
    style_axes(ax_d)
    ax_d.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    fig.text(0.5, 0.018, FOOTER_TEXT, ha="center", va="center", fontsize=8.5, color="#555555")

    out_base = os.path.join(FIG_DIR, "fig2_aether_bh_v2_1_wada_chaos_emission")
    fig.savefig(out_base + ".png", dpi=600)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved: {out_base}.png / .pdf")


# ==============================================================================
# 5. FIGURE 3: HIGH-RES 2D SPACETIME ELECTRODYNAMICS (120 BINS, GOURAUD)
# ==============================================================================
def plot_fig3_spacetime(data):
    t_m = data["t_m"]
    st = data["spacetime"]
    t_grid, R_grid = st["t"], st["R"]
    rho_q, ER = st["rho_q"], st["ER"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.18, top=0.88, bottom=0.16)

    vabs_rho = max(abs(np.nanmin(rho_q)), abs(np.nanmax(rho_q)), 1e-6)
    norm_rho = TwoSlopeNorm(vmin=-vabs_rho, vcenter=0.0, vmax=vabs_rho)

    im1 = ax1.pcolormesh(t_grid, R_grid, rho_q, cmap="RdBu_r", norm=norm_rho, shading="gouraud")
    ax1.axvline(t_m, color="#111111", ls="--", lw=1.25)
    ax1.set_xlabel(r"Time $t/M$")
    ax1.set_ylabel(r"Cylindrical Radius $R/M$")
    ax1.set_title(title_fmt("a", r"Spacetime Charge Density $\rho_q(R,t) = n_p - n_e$"), loc="left")
    cb1 = fig.colorbar(im1, ax=ax1, pad=0.02, aspect=24)
    cb1.set_label(r"$\rho_q(R,t)$")

    im2 = ax2.pcolormesh(t_grid, R_grid, ER, cmap="inferno", shading="gouraud")
    ax2.axvline(t_m, color="white", ls="--", lw=1.25)
    ax2.set_xlabel(r"Time $t/M$")
    ax2.set_title(title_fmt("b", r"Induced Radial Electric Field $E_R(R,t)$"), loc="left")
    cb2 = fig.colorbar(im2, ax=ax2, pad=0.02, aspect=24)
    cb2.set_label(r"$E_R(R,t)$")

    fig.text(0.5, 0.02, FOOTER_TEXT, ha="center", va="center", fontsize=8.5, color="#555555")

    out_base = os.path.join(FIG_DIR, "fig3_aether_bh_v2_1_spacetime_electrodynamics")
    fig.savefig(out_base + ".png", dpi=600)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved: {out_base}.png / .pdf")


# ==============================================================================
# 6. FIGURE 4: LAUNCH-EPOCH ROBUSTNESS SWEEP (WITH 1-SIGMA ERROR BARS)
# ==============================================================================
def plot_fig4_launch_sweep(data):
    sweep = data["sweep"]
    t_launches = sorted(list(set(r["t_launch"] for r in sweep)))
    x = np.arange(len(t_launches))
    width = 0.24

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.16)

    for idx, sp in enumerate(CHARGED_SPECIES):
        m = SPECIES_META[sp]
        offset = (idx - 1) * width
        lags = [next(r["t_lag_raw"] for r in sweep if r["t_launch"] == tl and r["species"] == sp)
                for tl in t_launches]
        lags_err = [next(r["sig_lraw"] for r in sweep if r["t_launch"] == tl and r["species"] == sp)
                    for tl in t_launches]
        alphas = [next(r["alpha_det"] for r in sweep if r["t_launch"] == tl and r["species"] == sp)
                  for tl in t_launches]
        alphas_err = [next(r["sig_adet"] for r in sweep if r["t_launch"] == tl and r["species"] == sp)
                      for tl in t_launches]

        ax1.bar(x + offset, lags, width, yerr=lags_err, capsize=3.0,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
                color=m["color"], alpha=0.9, label=m["label"])
        ax2.bar(x + offset, alphas, width, yerr=alphas_err, capsize=3.0,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
                color=m["color"], alpha=0.9, label=m["label"])

    ax1.axhline(0.0, color="#333333", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([rf"$t_{{\mathrm{{launch}}}} = {tl:.0f}M$" for tl in t_launches])
    ax1.set_ylabel(r"EM--GW Time Lag $\Delta t_{\mathrm{lag}}\,[M]$" if USE_TEX
                   else r"EM-GW Time Lag $\Delta t_{\mathrm{lag}}\,[M]$")
    ax1.set_title(title_fmt("a", r"Precursor Lag Robustness ($\pm 1\sigma$, Post-Burn-In)"), loc="left")
    style_axes(ax1, minor_x=False)

    ax2.set_xticks(x)
    ax2.set_xticklabels([rf"$t_{{\mathrm{{launch}}}} = {tl:.0f}M$" for tl in t_launches])
    ax2.set_ylabel(r"Detrended Spectral Slope $\alpha_{\mathrm{PSD}}^{\mathrm{det}}$")
    ax2.set_title(title_fmt("b", r"Broadband Flickering Slope Robustness ($\pm 1\sigma$)"), loc="left")
    style_axes(ax2, minor_x=False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               ncol=3, frameon=True, facecolor="#f8f9fa", edgecolor="#cccccc", fontsize=9.0)
    fig.text(0.5, 0.02, FOOTER_TEXT, ha="center", va="center", fontsize=8.5, color="#555555")

    out_base = os.path.join(FIG_DIR, "fig4_aether_bh_v2_1_launch_sweep_robustness")
    fig.savefig(out_base + ".png", dpi=600)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved: {out_base}.png / .pdf")


# ==============================================================================
# 7. MAIN EXECUTION
# ==============================================================================
def main():
    print("==========================================================================")
    print("  AETHER-BH v2.1 | NDC Lab — Publication Plotting Suite (600 DPI + PDF)")
    print(f"  LaTeX Rendering Enabled: {USE_TEX}")
    print("==========================================================================")
    data = load_all_datasets(ROOT_DIR)
    plot_fig1_master(data)
    plot_fig2_wada_chaos(data)
    plot_fig3_spacetime(data)
    plot_fig4_launch_sweep(data)
    print("All v2.1 figures generated successfully in:", FIG_DIR)


if __name__ == "__main__":
    main()
