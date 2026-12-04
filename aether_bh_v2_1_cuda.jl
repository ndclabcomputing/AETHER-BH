#!/usr/bin/env julia
# ==============================================================================
# AETHER-BH v2.1 | Nonlinear Dynamics & Computing Lab (NDC Lab)
# Author: Mauricio A. Ribeiro
#
# Non-Autonomous Coalescing SMBHB: Full Multi-Messenger EM-GW Suite (CUDA.jl)
#
# Upgrades in v2.1:
#   1. Burn-in Discard (DT_BURN = 6.0 M): removes initial grid-relaxation
#      transient before computing PSD, STFT, and EM-GW cross-correlation.
#   2. Species-Scaled Hardness Threshold: omega_hard = KAPPA_HARD * |q/m| * B_pol
#      (unlocks full dynamic range for electrons, protons, and base ions).
#   3. High-Resolution Radial Grid: N_RBINS = 120 for sharp 2D spacetime maps
#      of rho_q(R, t) and E_R(R, t).
#   4. 1-Sigma Uncertainty Bands (K_FOLDS = 10 spatially interleaved sub-ensembles)
#      computed directly on GPU with zero atomic contention for:
#      L_sync(t), HR(t), L_bound(t), L_bulk(t), alpha_PSD, t_lag, and STFT alpha(t).
# ==============================================================================

using CUDA
using Printf
using Statistics
using LinearAlgebra
using FFTW
using DelimitedFiles
using Plots

ENV["GKSwstype"] = "100"
gr()

# ==============================================================================
# 1. PARAMETROS GLOBAIS (Unidades Geometricas G = c = M = 1)
# ==============================================================================
struct BinaryParams
    nu::Float64
    f1::Float64
    f2::Float64
    r0::Float64
    r_merge::Float64
    tau_merge::Float64
    tau_qnm::Float64
    omega_qnm::Float64
    eps_rad::Float64
    M_rem::Float64
    A0::Float64
    r_reg2::Float64
    eps_soft2::Float64
    iota::Float64
end

struct EnvParams
    M_halo::Float64
    a_halo::Float64
    a_halo2::Float64
    B_pol::Float64
    B_tor0::Float64
    delta0::Float64
    gamma_rad::Float64
    alpha_v::Float64
    r_escape::Float64
    r_capture::Float64
    r_cap_rem::Float64
    kappa_hard::Float64     # Fator de escala: omega_hard_s = kappa_hard * |q/m| * B_pol
end

# Configuracao principal da simulacao
const N_GRID          = 1000                 # Grade 1000x1000 = 10^6 particulas
const K_FOLDS         = 10                   # Sub-ensembles espaciais para bandas de erro 1-sigma
const DOMAIN_HALF     = 3.0                  # Dominio [-3M, 3M]^2
const T_LAUNCH_LIST   = [20.0, 40.0, 55.0]   # Varredura de epocas de lancamento
const T_PRIMARY       = 40.0                 # Epoca principal (matrizes completas + 2-pass Wada vs Bulk)
const T_POST_MERGER   = 20.0                 # Integracao pos-merger
const DT_OUT          = 0.10                 # Passo de saida dos observaveis
const DT_BURN         = 6.0                  # Janela de descarte inicial (burn-in) para PSD/STFT/Lag
const N_RBINS         = 120                  # Alta resolucao radial para rho_q(R,t) e E_R(R,t)
const EPS_SOFT        = 0.05                 # Suavizacao de Plummer
const DETREND_WIN_M   = 6.0                  # Janela da media movel para detrending (M)
const STFT_WIN_M      = 10.0                 # Janela do espectrograma STFT (M)
const STFT_STEP_M     = 1.0                  # Passo do espectrograma STFT (M)
const OUT_ROOT        = "results_aether_bh_v2_1"

function default_binary_params()
    nu = 0.25
    Delta = sqrt(max(0.0, 1.0 - 4.0 * nu))
    f1 = 0.5 * (1.0 + Delta)
    f2 = 0.5 * (1.0 - Delta)
    eps_rad = 0.045
    return BinaryParams(
        nu, f1, f2,
        7.5, 2.2, 2.5, 6.0, 0.55,
        eps_rad, 1.0 - eps_rad,
        0.15, 0.25, EPS_SOFT^2, 0.0
    )
end

function default_env_params()
    a_halo = 4.0
    return EnvParams(
        0.50, a_halo, a_halo^2,
        0.20, 0.05, 1.0e-2,
        0.025, 0.25,
        9.0, 0.12, 0.22,
        2.0   # kappa_hard = 2.0 -> proton: 0.10, base_ion: 0.04, electron: 0.32
    )
end

const SPECIES_LIST = [
    (name="base_ion", label="Base Ion (q/m=+0.10)", qm=0.10,  dt=0.0050),
    (name="proton",   label="Proton (q/m=+0.25)",   qm=0.25,  dt=0.0050),
    (name="neutron",  label="Neutron (q/m=0.00)",   qm=0.00,  dt=0.0050),
    (name="electron", label="Electron (q/m=-0.80)", qm=-0.80, dt=0.0025),
]

# ==============================================================================
# 2. ESTRUTURA DE DIRETORIOS
# ==============================================================================
function setup_directories(root::String)
    dirs = Dict(
        :root        => root,
        :binary      => joinpath(root, "01_binary_gw"),
        :lc_psd      => joinpath(root, "02_lightcurves_psd"),
        :stft        => joinpath(root, "03_spectrogram_stft"),
        :decomp      => joinpath(root, "04_wada_vs_bulk_emission"),
        :hardness    => joinpath(root, "05_spectral_hardness"),
        :charge      => joinpath(root, "06_charge_segregation_spacetime"),
        :flux        => joinpath(root, "07_accretion_escape_energy"),
        :basins      => joinpath(root, "08_basins_topology"),
        :sweep       => joinpath(root, "09_launch_epoch_sweep"),
        :figures     => joinpath(root, "10_figures")
    )
    for d in values(dirs)
        mkpath(d)
    end
    return dirs
end

# ==============================================================================
# 3. DRIVER BINARIO AUTONOMO (1PN + 2.5PN -> MERGER -> QNM RINGDOWN)
# ==============================================================================
@inline function binary_rhs(x::Float64, y::Float64, px::Float64, py::Float64, nu::Float64)
    r2 = x*x + y*y
    r  = sqrt(r2)
    inv_r = 1.0 / r
    rhat_x = x * inv_r
    rhat_y = y * inv_r

    p2 = px*px + py*py
    gamma_eff = 1.0 - 0.5*(3.0 + nu)*inv_r - 0.5*(3.0*nu - 1.0)*p2

    vx = gamma_eff * px
    vy = gamma_eff * py
    v2 = vx*vx + vy*vy
    rdot = vx*rhat_x + vy*rhat_y
    p_dot_rhat = px*rhat_x + py*rhat_y

    g_1pn = (inv_r * inv_r) * (1.0 - (3.0 + nu)*p2 - nu*(p_dot_rhat*p_dot_rhat) + 2.0*inv_r)
    ax_1pn = -g_1pn * rhat_x
    ay_1pn = -g_1pn * rhat_y

    pref = -(8.0 * nu) / (5.0 * r2 * r)
    c_v = 3.0*rdot*rdot + (17.0/3.0)*inv_r + (4.0/3.0)*v2
    c_r = rdot * (3.0*rdot*rdot + 9.0*inv_r + (20.0/3.0)*v2)

    return vx, vy, ax_1pn + pref*(c_v*vx + c_r*rhat_x), ay_1pn + pref*(c_v*vy + c_r*rhat_y)
end

@inline function adm_energy_1pn(r::Float64, p2::Float64, p_dot_rhat::Float64, nu::Float64)
    inv_r = 1.0 / r
    return 0.5*p2 - inv_r + 0.125*(3.0*nu - 1.0)*p2*p2 -
           0.5*inv_r*((3.0 + nu)*p2 + nu*p_dot_rhat*p_dot_rhat) + 0.5*inv_r*inv_r
end

function integrate_binary_driver(bp::BinaryParams; dt_base::Float64=0.0025)
    x = bp.r0; y = 0.0
    v_circ = sqrt((1.0 / bp.r0) * (1.0 - (3.0 - bp.nu) / bp.r0))
    px = 0.0; py = v_circ

    t = 0.0; merged = false
    t_m = 0.0; phi_m = 0.0; omega_m = 0.0; A_m = 0.0

    ts = Float64[]; r1x = Float64[]; r1y = Float64[]; r2x = Float64[]; r2y = Float64[]
    rbin = Float64[]; wrem = Float64[]; Aqnm = Float64[]; psi = Float64[]
    E1pn = Float64[]; hp = Float64[]; hx = Float64[]; hmod = Float64[]; omgw = Float64[]
    phase = Int8[]

    cos_i = cos(bp.iota)
    c_plus = 1.0 + cos_i^2
    c_cross = 2.0 * cos_i

    for _ in 1:200_000
        if !merged
            r = sqrt(x*x + y*y)
            phi = atan(y, x)
            p2 = px*px + py*py
            rhat_x = x / r; rhat_y = y / r
            p_dot_rhat = px*rhat_x + py*rhat_y
            vx, vy, _, _ = binary_rhs(x, y, px, py, bp.nu)
            rdot = vx*rhat_x + vy*rhat_y
            om_orb = (x*vy - y*vx) / (r*r)

            A_env = bp.nu * (1.0/r + p2 - rdot*rdot)
            hp_v = A_env * c_plus * cos(2.0 * phi)
            hx_v = A_env * c_cross * sin(2.0 * phi)

            push!(ts, t); push!(r1x, -bp.f2*x); push!(r1y, -bp.f2*y)
            push!(r2x, bp.f1*x); push!(r2y, bp.f1*y); push!(rbin, r)
            push!(wrem, 0.0); push!(Aqnm, 0.0); push!(psi, 2.0*phi)
            push!(E1pn, adm_energy_1pn(r, p2, p_dot_rhat, bp.nu))
            push!(hp, hp_v); push!(hx, hx_v); push!(hmod, sqrt(hp_v^2 + hx_v^2))
            push!(omgw, 2.0*abs(om_orb)); push!(phase, Int8(0))

            if r <= bp.r_merge
                merged = true; t_m = t; phi_m = phi
                omega_m = (x*py - y*px) / (bp.r_merge^2)
                A_m = A_env
            else
                k1x, k1y, k1px, k1py = binary_rhs(x, y, px, py, bp.nu)
                k2x, k2y, k2px, k2py = binary_rhs(x + 0.5*dt_base*k1x, y + 0.5*dt_base*k1y,
                                                  px + 0.5*dt_base*k1px, py + 0.5*dt_base*k1py, bp.nu)
                k3x, k3y, k3px, k3py = binary_rhs(x + 0.5*dt_base*k2x, y + 0.5*dt_base*k2y,
                                                  px + 0.5*dt_base*k2px, py + 0.5*dt_base*k2py, bp.nu)
                k4x, k4y, k4px, k4py = binary_rhs(x + dt_base*k3x, y + dt_base*k3y,
                                                  px + dt_base*k3px, py + dt_base*k3py, bp.nu)
                x  += (dt_base/6.0)*(k1x  + 2.0*k2x  + 2.0*k3x  + k4x)
                y  += (dt_base/6.0)*(k1y  + 2.0*k2y  + 2.0*k3y  + k4y)
                px += (dt_base/6.0)*(k1px + 2.0*k2px + 2.0*k3px + k4px)
                py += (dt_base/6.0)*(k1py + 2.0*k2py + 2.0*k3py + k4py)
            end
        else
            tau = t - t_m
            tau > T_POST_MERGER && break
            r_eff = bp.r_merge / cosh(tau / bp.tau_merge)
            phi_eff = phi_m + omega_m * tau
            w_r = tanh(tau / bp.tau_merge)^2
            aq = bp.A0 * w_r * exp(-tau / bp.tau_qnm)
            ps = 2.0 * phi_m + bp.omega_qnm * tau

            A_env = A_m * exp(-tau / bp.tau_qnm)
            hp_v = A_env * c_plus * cos(ps)
            hx_v = A_env * c_cross * sin(ps)
            cx = r_eff * cos(phi_eff); cy = r_eff * sin(phi_eff)

            push!(ts, t); push!(r1x, -bp.f2*cx); push!(r1y, -bp.f2*cy)
            push!(r2x, bp.f1*cx); push!(r2y, bp.f1*cy); push!(rbin, r_eff)
            push!(wrem, w_r); push!(Aqnm, aq); push!(psi, ps)
            push!(E1pn, E1pn[end])
            push!(hp, hp_v); push!(hx, hx_v); push!(hmod, sqrt(hp_v^2 + hx_v^2))
            push!(omgw, bp.omega_qnm); push!(phase, Int8(1))
        end
        t += dt_base
    end

    return (
        t=ts, t_m=t_m, dt_base=dt_base,
        r1x=r1x, r1y=r1y, r2x=r2x, r2y=r2y, rbin=rbin,
        wrem=wrem, Aqnm=Aqnm, psi=psi, E1pn=E1pn,
        hp=hp, hx=hx, hmod=hmod, omgw=omgw, phase=phase
    )
end

# ==============================================================================
# 4. KERNELS CUDA: ACELERACAO, POTENCIA E FREQUENCIA SINCROTRON ESCALADA
# ==============================================================================
@inline function particle_accel_and_rad(
    x::Float64, y::Float64, vx::Float64, vy::Float64,
    r1x::Float64, r1y::Float64, r2x::Float64, r2y::Float64,
    w_rem::Float64, A_qnm::Float64, psi::Float64,
    qm::Float64, bp::BinaryParams, ep::EnvParams
)
    dx1 = x - r1x; dy1 = y - r1y
    d1_inv3 = (dx1*dx1 + dy1*dy1 + bp.eps_soft2)^(-1.5)
    dx2 = x - r2x; dy2 = y - r2y
    d2_inv3 = (dx2*dx2 + dy2*dy2 + bp.eps_soft2)^(-1.5)

    a2b_x = -bp.f1 * dx1 * d1_inv3 - bp.f2 * dx2 * d2_inv3
    a2b_y = -bp.f1 * dy1 * d1_inv3 - bp.f2 * dy2 * d2_inv3

    R2 = x*x + y*y
    if w_rem > 0.0
        drem_inv3 = (R2 + bp.eps_soft2)^(-1.5)
        arem_x = -bp.M_rem * x * drem_inv3
        arem_y = -bp.M_rem * y * drem_inv3

        D = R2 + bp.r_reg2
        D_m52 = D^(-2.5)
        D_m72 = D_m52 / D
        cpsi = cos(psi); spsi = sin(psi)
        Nq = (x*x - y*y)*cpsi + 2.0*x*y*spsi
        dNq_dx = 2.0*x*cpsi + 2.0*y*spsi
        dNq_dy = -2.0*y*cpsi + 2.0*x*spsi

        aqnm_x = A_qnm * (dNq_dx * D_m52 - 5.0 * x * Nq * D_m72)
        aqnm_y = A_qnm * (dNq_dy * D_m52 - 5.0 * y * Nq * D_m72)

        agrav_x = (1.0 - w_rem) * a2b_x + w_rem * arem_x + aqnm_x
        agrav_y = (1.0 - w_rem) * a2b_y + w_rem * arem_y + aqnm_y
    else
        agrav_x = a2b_x
        agrav_y = a2b_y
    end

    dhalo_inv3 = (R2 + ep.a_halo2)^(-1.5)
    ahalo_x = -ep.M_halo * x * dhalo_inv3
    ahalo_y = -ep.M_halo * y * dhalo_inv3

    amag_x = 0.0; amag_y = 0.0
    arad_x = 0.0; arad_y = 0.0
    P_sync = 0.0; om_sync = 0.0

    if qm != 0.0
        Bz = ep.B_pol / (1.0 + R2 / ep.a_halo2)
        Lz = x * vy - y * vx
        Om_tor = (ep.B_tor0 * Lz) / (R2 + ep.delta0)

        amag_x = qm * (vy * Bz - Om_tor * y)
        amag_y = qm * (-vx * Bz + Om_tor * x)

        Beff2 = Bz*Bz + Om_tor*Om_tor
        v2 = vx*vx + vy*vy
        drag_coeff = ep.gamma_rad * (qm * qm) * Beff2
        arad_x = -drag_coeff * vx
        arad_y = -drag_coeff * vy

        P_sync = drag_coeff * v2
        om_sync = abs(qm) * sqrt(Beff2) * (1.0 + v2)
    end

    return agrav_x + ahalo_x + amag_x + arad_x,
           agrav_y + ahalo_y + amag_y + arad_y,
           P_sync, om_sync
end

function init_particles_kernel!(
    x_arr, y_arr, vx_arr, vy_arr, state_arr, P_arr, P_hard_arr, om_arr,
    n_grid::Int32, domain_half::Float64, ep::EnvParams
)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    total = n_grid * n_grid
    if idx > total
        return
    end

    i = (idx - Int32(1)) % n_grid
    j = (idx - Int32(1)) ÷ n_grid
    step = (2.0 * domain_half) / Float64(n_grid - Int32(1))

    x0 = -domain_half + Float64(i) * step
    y0 = -domain_half + Float64(j) * step
    R0 = sqrt(x0*x0 + y0*y0) + 1.0e-6
    v_mag = ep.alpha_v * sqrt((1.0 + ep.M_halo) / (R0 + 0.5))

    @inbounds begin
        x_arr[idx] = x0
        y_arr[idx] = y0
        vx_arr[idx] = -v_mag * (y0 / R0)
        vy_arr[idx] =  v_mag * (x0 / R0)
        state_arr[idx] = Int8(0)
        P_arr[idx] = 0.0
        P_hard_arr[idx] = 0.0
        om_arr[idx] = 0.0
    end
    return
end

function advance_particles_kernel!(
    x_arr, y_arr, vx_arr, vy_arr, state_arr, P_arr, P_hard_arr, om_arr,
    r1x_tab, r1y_tab, r2x_tab, r2y_tab, rbin_tab, wrem_tab, Aqnm_tab, psi_tab, phase_tab,
    idx_start::Int32, n_substeps::Int32, stride_base::Int32,
    dt::Float64, qm::Float64, omega_hard_sp::Float64, bp::BinaryParams, ep::EnvParams,
    hist_radial, r_min_hist::Float64, dr_hist::Float64, n_rbins::Int32,
    state_counts
)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx > length(x_arr)
        return
    end

    @inbounds st = state_arr[idx]
    if st != Int8(0)
        @inbounds begin
            P_arr[idx] = 0.0
            P_hard_arr[idx] = 0.0
            om_arr[idx] = 0.0
        end
        CUDA.@atomic state_counts[Int32(st) + Int32(1)] += Int32(1)
        return
    end

    @inbounds begin
        x  = x_arr[idx];  y  = y_arr[idx]
        vx = vx_arr[idx]; vy = vy_arr[idx]
    end

    P_last = 0.0; om_last = 0.0
    r_esc2 = ep.r_escape^2
    r_cap2 = ep.r_capture^2
    r_cap_rem2 = ep.r_cap_rem^2

    for s = Int32(0):(n_substeps - Int32(1))
        k0 = idx_start + s * stride_base
        k1 = k0 + stride_base

        @inbounds begin
            r1x0 = r1x_tab[k0]; r1y0 = r1y_tab[k0]
            r2x0 = r2x_tab[k0]; r2y0 = r2y_tab[k0]
            wr0  = wrem_tab[k0]; aq0 = Aqnm_tab[k0]; ps0 = psi_tab[k0]

            r1x1 = r1x_tab[k1]; r1y1 = r1y_tab[k1]
            r2x1 = r2x_tab[k1]; r2y1 = r2y_tab[k1]
            wr1  = wrem_tab[k1]; aq1 = Aqnm_tab[k1]; ps1 = psi_tab[k1]
        end

        r1xm = 0.5*(r1x0 + r1x1); r1ym = 0.5*(r1y0 + r1y1)
        r2xm = 0.5*(r2x0 + r2x1); r2ym = 0.5*(r2y0 + r2y1)
        wrm  = 0.5*(wr0 + wr1);   aqm  = 0.5*(aq0 + aq1); psm = 0.5*(ps0 + ps1)

        ax1, ay1, _, _ = particle_accel_and_rad(x, y, vx, vy, r1x0, r1y0, r2x0, r2y0, wr0, aq0, ps0, qm, bp, ep)

        x2 = x + 0.5*dt*vx; y2 = y + 0.5*dt*vy
        vx2 = vx + 0.5*dt*ax1; vy2 = vy + 0.5*dt*ay1
        ax2, ay2, _, _ = particle_accel_and_rad(x2, y2, vx2, vy2, r1xm, r1ym, r2xm, r2ym, wrm, aqm, psm, qm, bp, ep)

        x3 = x + 0.5*dt*vx2; y3 = y + 0.5*dt*vy2
        vx3 = vx + 0.5*dt*ax2; vy3 = vy + 0.5*dt*ay2
        ax3, ay3, _, _ = particle_accel_and_rad(x3, y3, vx3, vy3, r1xm, r1ym, r2xm, r2ym, wrm, aqm, psm, qm, bp, ep)

        x4 = x + dt*vx3; y4 = y + dt*vy3
        vx4 = vx + dt*ax3; vy4 = vy + dt*ay3
        ax4, ay4, _, _ = particle_accel_and_rad(x4, y4, vx4, vy4, r1x1, r1y1, r2x1, r2y1, wr1, aq1, ps1, qm, bp, ep)

        x  += (dt / 6.0) * (vx  + 2.0*vx2 + 2.0*vx3 + vx4)
        y  += (dt / 6.0) * (vy  + 2.0*vy2 + 2.0*vy3 + vy4)
        vx += (dt / 6.0) * (ax1 + 2.0*ax2 + 2.0*ax3 + ax4)
        vy += (dt / 6.0) * (ay1 + 2.0*ay2 + 2.0*ay3 + ay4)

        R2 = x*x + y*y
        if R2 > r_esc2
            st = Int8(3); break
        end

        d1_2 = (x - r1x1)^2 + (y - r1y1)^2
        d2_2 = (x - r2x1)^2 + (y - r2y1)^2
        @inbounds ph = phase_tab[k1]

        if ph == Int8(0)
            if d1_2 < r_cap2
                st = Int8(1); break
            elseif d2_2 < r_cap2
                st = Int8(2); break
            end
        else
            @inbounds reff = rbin_tab[k1]
            if reff > 2.5 * ep.r_cap_rem
                if R2 < (ep.r_cap_rem * wr1)^2
                    st = Int8(4); break
                elseif d1_2 < r_cap2
                    st = Int8(1); break
                elseif d2_2 < r_cap2
                    st = Int8(2); break
                end
            else
                if (R2 < r_cap_rem2) || (d1_2 < r_cap2) || (d2_2 < r_cap2)
                    st = Int8(4); break
                end
            end
        end

        if s == (n_substeps - Int32(1))
            _, _, P_last, om_last = particle_accel_and_rad(x, y, vx, vy, r1x1, r1y1, r2x1, r2y1, wr1, aq1, ps1, qm, bp, ep)
        end
    end

    @inbounds begin
        x_arr[idx] = x; y_arr[idx] = y
        vx_arr[idx] = vx; vy_arr[idx] = vy
        state_arr[idx] = st
        if st == Int8(0)
            P_arr[idx] = P_last
            P_hard_arr[idx] = (om_last >= omega_hard_sp) ? P_last : 0.0
            om_arr[idx] = om_last
        else
            P_arr[idx] = 0.0
            P_hard_arr[idx] = 0.0
            om_arr[idx] = 0.0
        end
    end

    CUDA.@atomic state_counts[Int32(st) + Int32(1)] += Int32(1)

    if st == Int8(0)
        R = sqrt(x*x + y*y)
        b = Int32(floor((R - r_min_hist) / dr_hist)) + Int32(1)
        if b >= Int32(1) && b <= n_rbins
            CUDA.@atomic hist_radial[b] += Int32(1)
        end
    end
    return
end

# Reducao rapida na GPU por K_FOLDS sub-ensembles intercalados (zero contencao atomica)
@inline function fold_sums_gpu(d_vec::CuVector{Float64}, k_folds::Int)
    n_per = length(d_vec) ÷ k_folds
    mat = reshape(@view(d_vec[1:(k_folds * n_per)]), k_folds, n_per)
    return vec(Array(sum(mat; dims=2)))
end

# ==============================================================================
# 5. ANALISE ESPECTRAL COM BURN-IN, DETRENDING, STFT E ERROS 1-SIGMA
# ==============================================================================
function moving_average_detrend(y::Vector{Float64}, win_pts::Int)
    N = length(y)
    w = max(3, iseven(win_pts) ? win_pts + 1 : win_pts)
    half_w = w ÷ 2
    trend = zeros(Float64, N)
    for i in 1:N
        i1 = max(1, i - half_w)
        i2 = min(N, i + half_w)
        trend[i] = mean(@view y[i1:i2])
    end
    return y .- trend, trend
end

function compute_psd_and_slope(signal::Vector{Float64}, dt_out::Float64)
    N = length(signal)
    dL = signal .- mean(signal)
    win = [0.5 * (1.0 - cos(2.0 * pi * (k - 1) / max(1, N - 1))) for k in 1:N]
    dL_w = dL .* win

    F = rfft(dL_w)
    freqs = collect(rfftfreq(N, 1.0 / dt_out))
    psd = (abs2.(F)) ./ (N * sum(abs2, win))

    freqs = freqs[2:end]
    psd   = psd[2:end]

    valid = (freqs .> 0.0) .& (psd .> 1.0e-30)
    alpha = NaN
    if count(valid) >= 5
        xf = log10.(freqs[valid])
        yf = log10.(psd[valid])
        n_v = length(xf)
        i1 = max(1, round(Int, 0.10 * n_v))
        i2 = min(n_v, round(Int, 0.80 * n_v))
        if i2 > i1 + 2
            xsub = xf[i1:i2]; ysub = yf[i1:i2]
            xm = mean(xsub); ym = mean(ysub)
            slope = sum((xsub .- xm) .* (ysub .- ym)) / max(1.0e-30, sum((xsub .- xm).^2))
            alpha = -slope
        end
    end
    return freqs, psd, alpha
end

function compute_stft_spectrogram(t_obs::Vector{Float64}, signal::Vector{Float64},
                                  dt_out::Float64, win_M::Float64, step_M::Float64)
    N = length(signal)
    n_win = max(16, round(Int, win_M / dt_out))
    n_step = max(1, round(Int, step_M / dt_out))

    t_centers = Float64[]
    alphas = Float64[]
    f_peaks = Float64[]
    psd_cols = Vector{Vector{Float64}}()
    freqs_ref = Float64[]

    i = 1
    while i + n_win - 1 <= N
        seg = signal[i:(i + n_win - 1)]
        fr, ps, al = compute_psd_and_slope(seg, dt_out)
        if isempty(freqs_ref)
            freqs_ref = fr
        end
        push!(t_centers, 0.5 * (t_obs[i] + t_obs[i + n_win - 1]))
        push!(alphas, al)
        push!(f_peaks, fr[argmax(ps)])
        push!(psd_cols, ps)
        i += n_step
    end

    psd_mat = isempty(psd_cols) ? zeros(0, 0) : hcat(psd_cols...)
    return t_centers, freqs_ref, psd_mat, alphas, f_peaks
end

function compute_em_gw_crosscorr(sig_em::Vector{Float64}, h_mod::Vector{Float64},
                                 dt_out::Float64; max_lag_M::Float64=15.0)
    N = length(sig_em)
    dL = sig_em .- mean(sig_em)
    dh = h_mod .- mean(h_mod)
    denom = sqrt(sum(abs2, dL) * sum(abs2, dh))

    max_k = min(N - 2, round(Int, max_lag_M / dt_out))
    lags = collect(-max_k:max_k) .* dt_out
    cc = zeros(Float64, length(lags))

    if denom > 1.0e-30
        for (idx, k) in enumerate(-max_k:max_k)
            s = 0.0
            if k >= 0
                for i in (k+1):N
                    s += dL[i] * dh[i - k]
                end
            else
                for i in 1:(N+k)
                    s += dL[i] * dh[i - k]
                end
            end
            cc[idx] = s / denom
        end
    end

    imax = argmax(cc)
    return lags, cc, lags[imax], cc[imax]
end

function compute_basin_diagnostics_and_mask(state_mat::Matrix{Int8})
    ny, nx = size(state_mat)
    N_total = nx * ny
    bound_mask = falses(ny, nx)

    counts = zeros(Int, 5)
    for st in state_mat
        counts[st + 1] += 1
    end
    Sb = 0.0
    for c in counts
        c > 0 && (p = c / N_total; Sb -= p * log(p))
    end

    n_interior = (nx - 2) * (ny - 2)
    n_unc = 0
    b_counts = zeros(Int, 5)
    n_wada_all = 0
    n_wada_phys = 0

    for j in 2:(nx-1), i in 2:(ny-1)
        c0 = state_mat[i, j]
        is_b = false
        for dj in -1:1, di in -1:1
            if state_mat[i + di, j + dj] != c0
                is_b = true
                break
            end
        end
        if is_b
            bound_mask[i, j] = true
            n_unc += 1
            b_counts[c0 + 1] += 1

            if i >= 3 && i <= ny-2 && j >= 3 && j <= nx-2
                mask_all = 0
                for dj in -2:2, di in -2:2
                    mask_all |= (1 << state_mat[i + di, j + dj])
                end
                count_ones(mask_all) >= 3 && (n_wada_all += 1)
                count_ones(mask_all & 0b11110) >= 3 && (n_wada_phys += 1)
            end
        end
    end

    f_unc = n_unc / n_interior
    Sbb = 0.0
    if n_unc > 0
        for c in b_counts
            c > 0 && (p = c / n_unc; Sbb -= p * log(p))
        end
    end
    f_W3 = n_unc > 0 ? (n_wada_all / n_unc) : 0.0
    f_W3_phys = n_unc > 0 ? (n_wada_phys / n_unc) : 0.0

    return (Sb=Sb, Sbb=Sbb, f_unc=f_unc, f_W3=f_W3, f_W3_phys=f_W3_phys), bound_mask
end

@inline function nanstd(v::AbstractVector{Float64})
    good = filter(isfinite, v)
    return length(good) >= 2 ? std(good) : 0.0
end

# ==============================================================================
# 6. EXECUTOR DE EPOCA (BURN-IN + LIMIAR ESCALADO + BANDAS 1-SIGMA)
# ==============================================================================
function run_epoch_ensemble(
    t_launch::Float64, bin, d_bin, bp::BinaryParams, ep::EnvParams,
    gpu_bufs, R_centers::Vector{Float64}, dr_hist::Float64;
    do_2pass_decomp::Bool=false
)
    idx_launch = findfirst(>=(t_launch), bin.t)
    @assert !isnothing(idx_launch) "t_launch=$t_launch fora da janela do binario."
    steps_per_out = round(Int, DT_OUT / bin.dt_base)
    n_out = (length(bin.t) - idx_launch) ÷ steps_per_out

    t_obs    = [bin.t[idx_launch + k * steps_per_out] for k in 1:n_out]
    hmod_obs = [bin.hmod[idx_launch + k * steps_per_out] for k in 1:n_out]
    hp_obs   = [bin.hp[idx_launch + k * steps_per_out] for k in 1:n_out]
    dE_gw    = abs(bin.E1pn[idx_launch + n_out * steps_per_out] - bin.E1pn[idx_launch])

    # Indice apos descarte do burn-in (DT_BURN)
    burn_idx = something(findfirst(>=(t_launch + DT_BURN), t_obs), 1)
    t_post   = t_obs[burn_idx:end]
    h_post   = hmod_obs[burn_idx:end]

    N_total = N_GRID * N_GRID
    n_per_fold = N_total ÷ K_FOLDS
    threads = 256
    blocks  = cld(N_total, threads)
    win_pts = round(Int, DETREND_WIN_M / DT_OUT)

    results = Dict{String, NamedTuple}()

    for sp in SPECIES_LIST
        omega_hard_sp = ep.kappa_hard * abs(sp.qm) * ep.B_pol
        @printf("   -> [t_launch=%.1fM] %-22s | q/m=%+.2f | omega_hard=%.4f\n",
                t_launch, sp.label, sp.qm, omega_hard_sp)
        stride_base = round(Int32, sp.dt / bin.dt_base)
        n_substeps  = Int32(steps_per_out ÷ stride_base)

        # PASSO 1: Integracao principal
        @cuda threads=threads blocks=blocks init_particles_kernel!(
            gpu_bufs.x, gpu_bufs.y, gpu_bufs.vx, gpu_bufs.vy,
            gpu_bufs.state, gpu_bufs.P, gpu_bufs.P_hard, gpu_bufs.om,
            Int32(N_GRID), DOMAIN_HALF, ep
        )
        CUDA.synchronize()

        L_folds      = zeros(Float64, K_FOLDS, n_out)
        L_hard_folds = zeros(Float64, K_FOLDS, n_out)
        HR_folds     = zeros(Float64, K_FOLDS, n_out)

        L_t      = zeros(Float64, n_out)
        L_std    = zeros(Float64, n_out)
        L_hard_t = zeros(Float64, n_out)
        L_soft_t = zeros(Float64, n_out)
        P_avg_t  = zeros(Float64, n_out)
        HR_t     = zeros(Float64, n_out)
        HR_std   = zeros(Float64, n_out)
        om_avg_t = zeros(Float64, n_out)
        n_R_t    = zeros(Float64, N_RBINS, n_out)
        counts_t = zeros(Int, 5, n_out)

        for k in 1:n_out
            k_base = Int32(idx_launch + (k - 1) * steps_per_out)
            fill!(gpu_bufs.hist, Int32(0))
            fill!(gpu_bufs.scnt, Int32(0))

            @cuda threads=threads blocks=blocks advance_particles_kernel!(
                gpu_bufs.x, gpu_bufs.y, gpu_bufs.vx, gpu_bufs.vy,
                gpu_bufs.state, gpu_bufs.P, gpu_bufs.P_hard, gpu_bufs.om,
                d_bin.r1x, d_bin.r1y, d_bin.r2x, d_bin.r2y,
                d_bin.rbin, d_bin.wrem, d_bin.Aqnm, d_bin.psi, d_bin.phase,
                k_base, n_substeps, stride_base, sp.dt, sp.qm, omega_hard_sp, bp, ep,
                gpu_bufs.hist, ep.r_cap_rem, dr_hist, Int32(N_RBINS), gpu_bufs.scnt
            )

            pf_tot = fold_sums_gpu(gpu_bufs.P, K_FOLDS) ./ n_per_fold
            pf_hrd = fold_sums_gpu(gpu_bufs.P_hard, K_FOLDS) ./ n_per_fold
            om_sum = sum(gpu_bufs.om)
            h_hist = Array(gpu_bufs.hist)
            h_scnt = Array(gpu_bufs.scnt)

            L_folds[:, k]      .= pf_tot
            L_hard_folds[:, k] .= pf_hrd
            for f in 1:K_FOLDS
                HR_folds[f, k] = pf_tot[f] > 1.0e-30 ? (pf_hrd[f] / pf_tot[f]) : 0.0
            end

            n_active = h_scnt[1]
            L_tot = mean(pf_tot)
            L_hrd = mean(pf_hrd)
            L_t[k]      = L_tot
            L_std[k]    = std(pf_tot)
            L_hard_t[k] = L_hrd
            L_soft_t[k] = max(0.0, L_tot - L_hrd)
            P_avg_t[k]  = n_active > 0 ? (L_tot * N_total / n_active) : 0.0
            HR_t[k]     = mean(@view HR_folds[:, k])
            HR_std[k]   = std(@view HR_folds[:, k])
            om_avg_t[k] = n_active > 0 ? (om_sum / n_active) : 0.0

            for b in 1:N_RBINS
                area = 2.0 * pi * R_centers[b] * dr_hist
                n_R_t[b, k] = h_hist[b] / (area * N_total)
            end
            counts_t[:, k] .= h_scnt
        end

        state_mat = reshape(Array(gpu_bufs.state), (N_GRID, N_GRID))
        diag, bound_mask = compute_basin_diagnostics_and_mask(state_mat)

        # PASSO 2 (Opcional): Decomposicao Fronteira de Wada vs. Interior + 1-sigma
        L_bound_t   = zeros(Float64, n_out)
        L_bound_std = zeros(Float64, n_out)
        L_bulk_t    = zeros(Float64, n_out)
        L_bulk_std  = zeros(Float64, n_out)

        if do_2pass_decomp && sp.qm != 0.0
            bvec = vec(Float64.(bound_mask))
            d_bmask = CuArray(bvec)
            d_kmask = CuArray(1.0 .- bvec)

            nb_folds = max.(1.0, vec(sum(reshape(@view(bvec[1:(K_FOLDS * n_per_fold)]), K_FOLDS, n_per_fold); dims=2)))
            nk_folds = max.(1.0, n_per_fold .- nb_folds)

            @cuda threads=threads blocks=blocks init_particles_kernel!(
                gpu_bufs.x, gpu_bufs.y, gpu_bufs.vx, gpu_bufs.vy,
                gpu_bufs.state, gpu_bufs.P, gpu_bufs.P_hard, gpu_bufs.om,
                Int32(N_GRID), DOMAIN_HALF, ep
            )
            CUDA.synchronize()

            for k in 1:n_out
                k_base = Int32(idx_launch + (k - 1) * steps_per_out)
                @cuda threads=threads blocks=blocks advance_particles_kernel!(
                    gpu_bufs.x, gpu_bufs.y, gpu_bufs.vx, gpu_bufs.vy,
                    gpu_bufs.state, gpu_bufs.P, gpu_bufs.P_hard, gpu_bufs.om,
                    d_bin.r1x, d_bin.r1y, d_bin.r2x, d_bin.r2y,
                    d_bin.rbin, d_bin.wrem, d_bin.Aqnm, d_bin.psi, d_bin.phase,
                    k_base, n_substeps, stride_base, sp.dt, sp.qm, omega_hard_sp, bp, ep,
                    gpu_bufs.hist, ep.r_cap_rem, dr_hist, Int32(N_RBINS), gpu_bufs.scnt
                )
                pb_f = fold_sums_gpu(gpu_bufs.P .* d_bmask, K_FOLDS) ./ nb_folds
                pk_f = fold_sums_gpu(gpu_bufs.P .* d_kmask, K_FOLDS) ./ nk_folds
                L_bound_t[k]   = mean(pb_f); L_bound_std[k] = std(pb_f)
                L_bulk_t[k]    = mean(pk_f); L_bulk_std[k]  = std(pk_f)
            end
        end

        # Analise espectral e correlacao APOS descarte do burn-in (t >= t_launch + DT_BURN)
        dL_det_full, _ = moving_average_detrend(L_t, win_pts)
        L_post  = L_t[burn_idx:end]
        dL_post = dL_det_full[burn_idx:end]

        freqs, psd_raw, alpha_raw = compute_psd_and_slope(L_post, DT_OUT)
        _,     psd_det, alpha_det = compute_psd_and_slope(dL_post, DT_OUT)

        stft_t, stft_f, stft_mat, stft_alpha, stft_fpeak =
            compute_stft_spectrogram(t_post, dL_post, DT_OUT, STFT_WIN_M, STFT_STEP_M)

        lags, cc_raw, t_lag_raw, cc_max_raw = compute_em_gw_crosscorr(L_post, h_post, DT_OUT)
        _,    cc_det, t_lag_det, cc_max_det = compute_em_gw_crosscorr(dL_post, h_post, DT_OUT)

        # Incertezas 1-sigma nos escalares e no STFT via K_FOLDS
        araw_f = zeros(Float64, K_FOLDS)
        adet_f = zeros(Float64, K_FOLDS)
        lraw_f = zeros(Float64, K_FOLDS)
        ldet_f = zeros(Float64, K_FOLDS)
        stft_alpha_folds = zeros(Float64, K_FOLDS, length(stft_t))

        for f in 1:K_FOLDS
            lf_full = vec(L_folds[f, :])
            dlf_full, _ = moving_average_detrend(lf_full, win_pts)
            lf_post  = lf_full[burn_idx:end]
            dlf_post = dlf_full[burn_idx:end]

            _, _, a_r = compute_psd_and_slope(lf_post, DT_OUT)
            _, _, a_d = compute_psd_and_slope(dlf_post, DT_OUT)
            _, _, tl_r, _ = compute_em_gw_crosscorr(lf_post, h_post, DT_OUT)
            _, _, tl_d, _ = compute_em_gw_crosscorr(dlf_post, h_post, DT_OUT)
            _, _, _, sa_f, _ = compute_stft_spectrogram(t_post, dlf_post, DT_OUT, STFT_WIN_M, STFT_STEP_M)

            araw_f[f] = a_r; adet_f[f] = a_d
            lraw_f[f] = tl_r; ldet_f[f] = tl_d
            if length(sa_f) == length(stft_t)
                stft_alpha_folds[f, :] .= sa_f
            end
        end

        alpha_raw_std = nanstd(araw_f)
        alpha_det_std = nanstd(adet_f)
        t_lag_raw_std = nanstd(lraw_f)
        t_lag_det_std = nanstd(ldet_f)
        stft_alpha_std = [nanstd(@view stft_alpha_folds[:, j]) for j in 1:length(stft_t)]

        N_acc = vec(counts_t[2, :] .+ counts_t[3, :] .+ counts_t[5, :]) ./ N_total
        N_esc = vec(counts_t[4, :]) ./ N_total
        Gamma_acc = vcat(0.0, diff(N_acc) ./ DT_OUT)
        Gamma_esc = vcat(0.0, diff(N_esc) ./ DT_OUT)
        E_em = sum(L_t) * DT_OUT
        em_gw_ratio = dE_gw > 1.0e-30 ? (E_em / dE_gw) : 0.0

        results[sp.name] = (
            sp=sp, omega_hard_sp=omega_hard_sp,
            L_t=L_t, L_std=L_std, P_avg_t=P_avg_t, dL_det=dL_det_full,
            L_hard_t=L_hard_t, L_soft_t=L_soft_t, HR_t=HR_t, HR_std=HR_std, om_avg_t=om_avg_t,
            L_bound_t=L_bound_t, L_bound_std=L_bound_std,
            L_bulk_t=L_bulk_t, L_bulk_std=L_bulk_std,
            n_R_t=n_R_t, counts_t=counts_t, Gamma_acc=Gamma_acc, Gamma_esc=Gamma_esc,
            freqs=freqs, psd_raw=psd_raw, psd_det=psd_det,
            alpha_raw=alpha_raw, alpha_raw_std=alpha_raw_std,
            alpha_det=alpha_det, alpha_det_std=alpha_det_std,
            stft_t=stft_t, stft_f=stft_f, stft_mat=stft_mat,
            stft_alpha=stft_alpha, stft_alpha_std=stft_alpha_std, stft_fpeak=stft_fpeak,
            lags=lags, cc_raw=cc_raw, cc_det=cc_det,
            t_lag_raw=t_lag_raw, t_lag_raw_std=t_lag_raw_std, cc_max_raw=cc_max_raw,
            t_lag_det=t_lag_det, t_lag_det_std=t_lag_det_std, cc_max_det=cc_max_det,
            E_em=E_em, dE_gw=dE_gw, em_gw_ratio=em_gw_ratio,
            diag=diag
        )
    end

    return (t_obs=t_obs, t_burn_end=t_launch + DT_BURN, hmod_obs=hmod_obs, hp_obs=hp_obs, results=results)
end

# ==============================================================================
# 7. PIPELINE PRINCIPAL
# ==============================================================================
function main()
    println("==========================================================================")
    println("  AETHER-BH v2.1 | Nonlinear Dynamics & Computing Lab (NDC Lab)")
    println("  Burn-in=$(DT_BURN)M | Scaled HR | N_RBINS=$(N_RBINS) | K_FOLDS=$(K_FOLDS) (1-sigma)")
    println("==========================================================================")
    @assert CUDA.functional() "CUDA nao disponivel! Verifique drivers NVIDIA e CUDA.jl."
    println("GPU detectada: ", CUDA.name(CUDA.device()))

    dirs = setup_directories(OUT_ROOT)
    bp = default_binary_params()
    ep = default_env_params()

    println("\n[1/5] Integrando driver binario 1PN+2.5PN -> Merger -> QNM Ringdown...")
    bin = integrate_binary_driver(bp; dt_base=0.0025)
    @printf("      Merger onset: t_m = %.4f M | Passos base: %d\n", bin.t_m, length(bin.t))

    open(joinpath(dirs[:binary], "binary_imr_gw.txt"), "w") do io
        println(io, "# t/M  r_bin/M  E_1PN  h_plus  h_cross  |h(t)|  Omega_GW  phase")
        for i in 1:40:length(bin.t)
            @printf(io, "%.4f %.6f %.6f %.6e %.6e %.6e %.6f %d\n",
                    bin.t[i], bin.rbin[i], bin.E1pn[i], bin.hp[i], bin.hx[i],
                    bin.hmod[i], bin.omgw[i], bin.phase[i])
        end
    end

    d_bin = (
        r1x=CuArray(bin.r1x), r1y=CuArray(bin.r1y),
        r2x=CuArray(bin.r2x), r2y=CuArray(bin.r2y),
        rbin=CuArray(bin.rbin), wrem=CuArray(bin.wrem),
        Aqnm=CuArray(bin.Aqnm), psi=CuArray(bin.psi),
        phase=CuArray(bin.phase)
    )

    N_total = N_GRID * N_GRID
    gpu_bufs = (
        x=CUDA.zeros(Float64, N_total), y=CUDA.zeros(Float64, N_total),
        vx=CUDA.zeros(Float64, N_total), vy=CUDA.zeros(Float64, N_total),
        state=CUDA.zeros(Int8, N_total), P=CUDA.zeros(Float64, N_total),
        P_hard=CUDA.zeros(Float64, N_total), om=CUDA.zeros(Float64, N_total),
        hist=CUDA.zeros(Int32, N_RBINS), scnt=CUDA.zeros(Int32, 5)
    )

    dr_hist = (ep.r_escape - ep.r_cap_rem) / N_RBINS
    R_centers = [ep.r_cap_rem + (b - 0.5) * dr_hist for b in 1:N_RBINS]

    println("\n[2/5] Executando varredura de epocas de lancamento: ", T_LAUNCH_LIST)
    sweep_rows = String[]
    primary_run = nothing

    for t_launch in T_LAUNCH_LIST
        is_primary = (t_launch == T_PRIMARY)
        run = run_epoch_ensemble(
            t_launch, bin, d_bin, bp, ep, gpu_bufs, R_centers, dr_hist;
            do_2pass_decomp=is_primary
        )
        is_primary && (primary_run = run)

        for sp in SPECIES_LIST
            r = run.results[sp.name]
            push!(sweep_rows, @sprintf(
                "%.2f %-10s %+.2f %.4f %.4f %.4f %.4f %+.4f %.4f %+.4f %.4f %.4f %.5f %.5f %.6e",
                t_launch, sp.name, sp.qm,
                r.alpha_raw, r.alpha_raw_std, r.alpha_det, r.alpha_det_std,
                r.t_lag_raw, r.t_lag_raw_std, r.t_lag_det, r.t_lag_det_std,
                r.cc_max_raw, r.diag.Sb, r.diag.f_W3_phys, r.E_em
            ))
        end
    end

    open(joinpath(dirs[:sweep], "launch_epoch_sensitivity.txt"), "w") do io
        println(io, "# t_launch species q/m alpha_raw sig_araw alpha_det sig_adet t_lag_raw sig_lraw t_lag_det sig_ldet C_max_raw S_b f_W3_phys E_EM")
        for row in sweep_rows
            println(io, row)
        end
    end

    println("\n[3/5] Salvando arquivos detalhados .TXT da epoca principal (t_launch=$(T_PRIMARY)M, burn-in=$(DT_BURN)M)...")
    t_obs = primary_run.t_obs
    hmod_obs = primary_run.hmod_obs
    res = primary_run.results
    n_out = length(t_obs)

    for sp in SPECIES_LIST
        r = res[sp.name]

        open(joinpath(dirs[:lc_psd], "lightcurve_$(sp.name).txt"), "w") do io
            @printf(io, "# t/M  L_sync(t)  L_std(t)  P_avg_active(t)  dL_detrend(t)  |h(t)|  | t_burn_end=%.2f\n",
                    primary_run.t_burn_end)
            for k in 1:n_out
                @printf(io, "%.4f %.8e %.8e %.8e %.8e %.8e\n",
                        t_obs[k], r.L_t[k], r.L_std[k], r.P_avg_t[k], r.dL_det[k], hmod_obs[k])
            end
        end

        open(joinpath(dirs[:lc_psd], "psd_$(sp.name).txt"), "w") do io
            @printf(io, "# freq(M^-1)  PSD_raw(f)  PSD_detrend(f)  | alpha_raw=%.4f+/-%.4f alpha_det=%.4f+/-%.4f (post-burn-in)\n",
                    r.alpha_raw, r.alpha_raw_std, r.alpha_det, r.alpha_det_std)
            for i in eachindex(r.freqs)
                @printf(io, "%.8e %.8e %.8e\n", r.freqs[i], r.psd_raw[i], r.psd_det[i])
            end
        end

        open(joinpath(dirs[:lc_psd], "em_gw_crosscorr_$(sp.name).txt"), "w") do io
            @printf(io, "# delta_t/M  C_raw  C_detrend  | t_lag_raw=%+.4f+/-%.4f C_max_raw=%.4f t_lag_det=%+.4f+/-%.4f\n",
                    r.t_lag_raw, r.t_lag_raw_std, r.cc_max_raw, r.t_lag_det, r.t_lag_det_std)
            for i in eachindex(r.lags)
                @printf(io, "%.4f %.8e %.8e\n", r.lags[i], r.cc_raw[i], r.cc_det[i])
            end
        end

        open(joinpath(dirs[:stft], "stft_evolution_$(sp.name).txt"), "w") do io
            println(io, "# t_center/M  alpha_PSD(t)  alpha_std(t)  f_peak(M^-1)")
            for i in eachindex(r.stft_t)
                @printf(io, "%.4f %.4f %.4f %.6e\n", r.stft_t[i], r.stft_alpha[i], r.stft_alpha_std[i], r.stft_fpeak[i])
            end
        end
        if !isempty(r.stft_mat)
            writedlm(joinpath(dirs[:stft], "stft_matrix_$(sp.name).txt"), r.stft_mat)
        end

        open(joinpath(dirs[:decomp], "wada_vs_bulk_$(sp.name).txt"), "w") do io
            println(io, "# t/M  L_bound(t)  L_bound_std(t)  L_bulk(t)  L_bulk_std(t)  ratio_B_over_K")
            for k in 1:n_out
                rat = r.L_bulk_t[k] > 1.0e-30 ? (r.L_bound_t[k] / r.L_bulk_t[k]) : 0.0
                @printf(io, "%.4f %.8e %.8e %.8e %.8e %.6f\n",
                        t_obs[k], r.L_bound_t[k], r.L_bound_std[k], r.L_bulk_t[k], r.L_bulk_std[k], rat)
            end
        end

        open(joinpath(dirs[:hardness], "spectral_hardness_$(sp.name).txt"), "w") do io
            @printf(io, "# t/M  L_soft(t)  L_hard(t)  HR(t)  HR_std(t)  mean_omega_sync(t)  | omega_hard=%.4f\n",
                    r.omega_hard_sp)
            for k in 1:n_out
                @printf(io, "%.4f %.8e %.8e %.6f %.6f %.6e\n",
                        t_obs[k], r.L_soft_t[k], r.L_hard_t[k], r.HR_t[k], r.HR_std[k], r.om_avg_t[k])
            end
        end

        open(joinpath(dirs[:flux], "flux_rates_$(sp.name).txt"), "w") do io
            println(io, "# t/M  N0  N1  N2  N3  N4  Gamma_acc  Gamma_esc")
            for k in 1:n_out
                @printf(io, "%.4f %d %d %d %d %d %.8e %.8e\n",
                        t_obs[k], r.counts_t[1,k], r.counts_t[2,k], r.counts_t[3,k],
                        r.counts_t[4,k], r.counts_t[5,k], r.Gamma_acc[k], r.Gamma_esc[k])
            end
        end
    end

    open(joinpath(dirs[:flux], "energy_budget_em_gw.txt"), "w") do io
        println(io, "# species  q/m  E_EM_integrated  Delta_E_GW  Ratio_E_EM_over_GW")
        for sp in SPECIES_LIST
            r = res[sp.name]
            @printf(io, "%-10s %+.2f  %.8e  %.8e  %.8e\n",
                    sp.name, sp.qm, r.E_em, r.dE_gw, r.em_gw_ratio)
        end
    end

    open(joinpath(dirs[:basins], "basin_diagnostics_summary.txt"), "w") do io
        println(io, "# species  q/m  S_b  S_bb  f_unc  f_W3  f_W3_phys")
        for sp in SPECIES_LIST
            d = res[sp.name].diag
            @printf(io, "%-10s %+.2f  %.5f  %.5f  %.5f  %.5f  %.5f\n",
                    sp.name, sp.qm, d.Sb, d.Sbb, d.f_unc, d.f_W3, d.f_W3_phys)
        end
    end

    println("\n[4/5] Salvando matrizes espaco-tempo de alta resolucao (N_RBINS=$(N_RBINS))...")
    rho_q = res["proton"].n_R_t .- res["electron"].n_R_t
    E_R = zeros(Float64, N_RBINS, n_out)
    Q_seg = zeros(Float64, n_out)
    max_ER = zeros(Float64, n_out)

    for k in 1:n_out
        acc_g = 0.0; q_int = 0.0
        for b in 1:N_RBINS
            R = R_centers[b]
            acc_g += rho_q[b, k] * R * dr_hist
            E_R[b, k] = acc_g / R
            q_int += abs(rho_q[b, k]) * 2.0 * pi * R * dr_hist
        end
        Q_seg[k] = q_int
        max_ER[k] = maximum(abs.(E_R[:, k]))
    end

    writedlm(joinpath(dirs[:charge], "R_grid.txt"), R_centers)
    writedlm(joinpath(dirs[:charge], "t_grid.txt"), t_obs)
    writedlm(joinpath(dirs[:charge], "rho_q_spacetime.txt"), rho_q)
    writedlm(joinpath(dirs[:charge], "ER_spacetime.txt"), E_R)

    open(joinpath(dirs[:charge], "charge_segregation_index.txt"), "w") do io
        println(io, "# t/M  Q_seg(t)  max_abs_ER(t)")
        for k in 1:n_out
            @printf(io, "%.4f %.8e %.8e\n", t_obs[k], Q_seg[k], max_ER[k])
        end
    end

    println("\n[5/5] Gerando painel de diagnostico rapido (AETHER-BH v2.1)...")
    p1 = heatmap(t_obs, R_centers, rho_q, c=:RdBu, xlabel="Time t/M", ylabel="Radius R/M",
                 title="(a) Charge Density rho_q(R,t) [120 bins]")
    vline!(p1, [bin.t_m], color=:black, ls=:dash, label="")

    p2 = heatmap(t_obs, R_centers, E_R, c=:inferno, xlabel="Time t/M", ylabel="Radius R/M",
                 title="(b) Induced Radial Field E_R(R,t) [120 bins]")
    vline!(p2, [bin.t_m], color=:white, ls=:dash, label="")

    r_e = res["electron"]
    p3 = plot(t_obs, max.(r_e.L_bound_t, 1e-12), ribbon=r_e.L_bound_std, fillalpha=0.25,
              label="Wada Boundary (±1σ)", color=:crimson, lw=2, yscale=:log10,
              xlabel="Time t/M", ylabel="Power/Particle", title="(c) Electron: Boundary vs. Bulk")
    plot!(p3, t_obs, max.(r_e.L_bulk_t, 1e-12), ribbon=r_e.L_bulk_std, fillalpha=0.25,
          label="Regular Bulk (±1σ)", color=:navy, lw=2, ls=:dash)
    vline!(p3, [bin.t_m], color=:gray, ls=:dash, label="")

    p4 = plot(t_obs, res["proton"].HR_t, ribbon=res["proton"].HR_std, fillalpha=0.25,
              label="Proton (±1σ)", color=:crimson, lw=2,
              xlabel="Time t/M", ylabel="Scaled Hardness HR(t)", title="(d) Scaled Synchrotron Hardness")
    plot!(p4, t_obs, r_e.HR_t, ribbon=r_e.HR_std, fillalpha=0.25,
          label="Electron (±1σ)", color=:purple, lw=2)
    plot!(p4, t_obs, res["base_ion"].HR_t, ribbon=res["base_ion"].HR_std, fillalpha=0.20,
          label="Base Ion (±1σ)", color=:royalblue, lw=1.6)
    vline!(p4, [bin.t_m], color=:gray, ls=:dash, label="")

    p5 = plot(r_e.freqs, max.(r_e.psd_raw, 1e-26),
              label=@sprintf("Raw (α=%.2f±%.2f)", r_e.alpha_raw, r_e.alpha_raw_std),
              xscale=:log10, yscale=:log10, color=:gray, lw=1.5,
              xlabel="Freq f [M^-1]", ylabel="PSD(f)", title="(e) Electron PSD [Post Burn-in]")
    plot!(p5, r_e.freqs, max.(r_e.psd_det, 1e-26),
          label=@sprintf("Detrend (α=%.2f±%.2f)", r_e.alpha_det, r_e.alpha_det_std),
          color=:purple, lw=2.0)

    p6 = plot(r_e.stft_t, r_e.stft_alpha, ribbon=r_e.stft_alpha_std, fillalpha=0.25,
              label="Electron (±1σ)", color=:purple, lw=2,
              xlabel="Window Center t/M", ylabel="alpha_PSD(t)", title="(f) STFT Slope [Post Burn-in]")
    plot!(p6, res["proton"].stft_t, res["proton"].stft_alpha, ribbon=res["proton"].stft_alpha_std,
          fillalpha=0.25, label="Proton (±1σ)", color=:crimson, lw=2)
    vline!(p6, [bin.t_m], color=:gray, ls=:dash, label="")

    panel = plot(p1, p2, p3, p4, p5, p6, layout=(3, 2), size=(1500, 1250), dpi=300, margin=5Plots.mm)
    savefig(panel, joinpath(dirs[:figures], "aether_bh_v2_1_diagnostic_panel.png"))

    println("\n==========================================================================")
    println("  AETHER-BH v2.1 CONCLUIDO! Resultados salvos em: $(OUT_ROOT)/")
    println("==========================================================================")
end

main()
