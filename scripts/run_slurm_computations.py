#!/usr/bin/env python3
"""Slurm CPU computational suite for PC-122:
Module A: Exact coupled RD+MD+baryon+Lambda superhorizon CDM-isocurvature
          Einstein-Boltzmann ODE (a = 1e-7 -> 1) resolving pure-MD vs RD+MD
          vs flat-LCDM D_1, D_2, D_3 coefficients (single mode & continuous
          scale-invariant power-law spectrum P_S(k) = A_I theta(k_max - k)).
Module B: Exact statistical-isotropy LCDM intrinsic dipole variance C_1^{int}
          using calibrated Eisenstein-Hu/BBKS transfer function + exact
          spherical-Bessel SW+Doppler+ISW projection (k = 1e-6 .. 0.1 Mpc^-1).
Module C: Exact correlated 2x2 (beta^A, beta^D) aberration-Doppler Fisher
          matrix F(ell) for ell = 2 .. 5000 on a calibrated analytic Silk-damped
          acoustic TT/EE spectrum model, computing exact rho_AD(ell) and
          Schur-complement marginalized sigma(|d_int|) forecasts for
          Planck-like, SO-like, CMB-S4-like, and ideal CV-limited surveys.

All arrays deterministic (fixed parameters, zero stochastic variance).
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Dict, List

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import spherical_jn

# Planck 2018 fiducial flat LCDM parameters
H_SMALL = 0.6766
H0_MPC = H_SMALL * 100.0 / 299792.458  # Mpc^-1 (~2.2569e-4 Mpc^-1)
OM_M = 0.3111
OM_B = 0.04897
OM_C = OM_M - OM_B  # 0.26213
OM_L = 0.6889
OM_R = 9.15e-5  # photons + 3.046 massless neutrinos (standard background)
A_DEC = 1.0 / 1091.0
T0_UK = 2.72548e6
C_KMS = 299792.458
A_S = 2.10e-9
N_S = 0.9665
K_PIVOT = 0.05  # Mpc^-1


def _E_a(a: float) -> float:
    return math.sqrt(OM_R / a**4 + OM_M / a**3 + OM_L)


def _cH_a(a: float) -> float:
    """Conformal Hubble parameter a'/a = a H0 E(a) in Mpc^-1."""
    return a * H0_MPC * _E_a(a)


def module_a_superhorizon_isocurvature() -> Dict[str, object]:
    """Integrate exact superhorizon CDM-isocurvature ODE in u = ln(a) from 1e-7 to 1."""
    # Conserved entropy conditions on superhorizon scales (k -> 0, f_nu = 0 background fluid):
    #   delta_gamma = 4 Psi, delta_b = 3 Psi, delta_c = 3 Psi + S_c
    #   00 Einstein equation: -2 (Psi + dPsi/du) = [4 Om_r/a^4 + 3 Om_m/a^3] / E^2 * Psi
    #                                            + [Om_c/a^3] / E^2 * S_c
    # Verify BOTH S_c = 1 (pure CDM isocurvature) and S_m = 1 (S_c = Om_m/Om_c, total-matter iso)!
    def solve_iso_bg(S_c: float, include_lambda: bool) -> Dict[str, float]:
        ol = OM_L if include_lambda else 0.0
        om_tot = OM_M + (0.0 if include_lambda else OM_L)
        # Keep physical Om_r, Om_m for LCDM; for RD+MD set ol=0, om_m=OM_M
        om_m = OM_M

        def E2(a: float) -> float:
            return OM_R / a**4 + om_m / a**3 + ol

        def rhs_psi(u: float, y: np.ndarray) -> np.ndarray:
            a = math.exp(u)
            e2 = E2(a)
            num_p = 4.0 * OM_R / a**4 + 3.0 * om_m / a**3
            dpsi = -y[0] - 0.5 * (num_p * y[0] + (OM_C / a**3) * S_c) / e2
            # Also track conformal time tau (Mpc): dtau/du = 1 / (a H0 sqrt(E2))
            dtau = 1.0 / (a * H0_MPC * math.sqrt(e2))
            return np.array([dpsi, dtau])

        a0 = 1e-7
        u0 = math.log(a0)
        # Regular initial condition at y0 = a0 * om_m / OM_R << 1:
        y0_eq = a0 * OM_C / OM_R
        psi0 = -(y0_eq / 8.0) * (1.0 - 0.7 * y0_eq) * S_c
        tau0 = 1.0 / (H0_MPC * math.sqrt(OM_R)) * a0
        u_grid = np.linspace(u0, 0.0, 4000)
        u_dec = math.log(A_DEC)
        u_eval = np.sort(np.unique(np.concatenate([u_grid, [u_dec]])))
        sol = solve_ivp(rhs_psi, (u0, 0.0), np.array([psi0, tau0]), t_eval=u_eval,
                        method="DOP853", rtol=1e-12, atol=1e-15)
        assert sol.success
        us = sol.t
        psis = sol.y[0]
        taus = sol.y[1]
        a_arr = np.exp(us)
        e2_arr = OM_R / a_arr**4 + om_m / a_arr**3 + ol
        cH_arr = a_arr * H0_MPC * np.sqrt(e2_arr)
        one_p_w = (4.0 / 3.0 * OM_R / a_arr**4 + om_m / a_arr**3) / e2_arr
        dpsi_du = -psis - 0.5 * ((4.0 * OM_R / a_arr**4 + 3.0 * om_m / a_arr**3) * psis + (OM_C / a_arr**3) * S_c) / e2_arr
        # Total fluid velocity potential coefficient v_tot(tau)/k = -2 / (3 (1+w) cH) * (Psi + dPsi/du)
        v_arr = -(2.0 / (3.0 * one_p_w * cH_arr)) * (psis + dpsi_du)

        i_dec = int(np.argmin(np.abs(us - u_dec)))
        tau_dec = taus[i_dec]
        tau_0 = taus[-1]
        r_dec = tau_0 - tau_dec

        # Extract [u_dec, 0] slice for ISW & multipole integrals
        sl = slice(i_dec, len(us))
        tt = taus[sl]
        pp = psis[sl]
        dp_dt = np.gradient(pp, tt)
        rr = (tau_0 - tt) / r_dec

        # Superhorizon single-mode coefficients in dT/T = sum (1/l!) D_l (k r_dec)^l (cos theta)^l:
        #   D_1 / (k r_dec) = 2 Psi_dec + (2/r_dec) int_{tau_dec}^{tau_0} (dPsi/dtau)*(tau_0 - tau) dtau + (v_0 - v_dec)/r_dec
        #   D_2 / (k r_dec)^2 = 2 Psi_dec + (2/r_dec^2) int_{tau_dec}^{tau_0} (dPsi/dtau)*(tau_0 - tau)^2 dtau
        #   D_3 / (k r_dec)^3 = 2 Psi_dec + (2/r_dec^3) int_{tau_dec}^{tau_0} (dPsi/dtau)*(tau_0 - tau)^3 dtau
        #   (Check! For pure MD, Psi = -1/5 S_m, dPsi/dtau = 0 => D1 = -1/3, D2 = -2/5, D3 = -2/5!)
        sw = 2.0 * pp[0]
        isw1 = 2.0 * np.trapezoid(dp_dt * rr, tt)
        dop1 = (v_arr[-1] - v_arr[i_dec]) / r_dec
        isw2 = 2.0 * np.trapezoid(dp_dt * rr**2, tt)
        isw3 = 2.0 * np.trapezoid(dp_dt * rr**3, tt)

        D1 = sw + isw1 + dop1
        D2 = sw + isw2
        D3 = sw + isw3
        return {
            "psi_dec": float(pp[0]),
            "psi_0": float(pp[-1]),
            "tau_0_Mpc": float(tau_0),
            "r_dec_Mpc": float(r_dec),
            "SW_coeff": float(sw),
            "ISW1_coeff": float(isw1),
            "Dop1_coeff": float(dop1),
            "D1_coeff": float(D1),
            "D2_coeff": float(D2),
            "D3_coeff": float(D3),
        }

    # Note: for total-matter iso S_m = 1, set S_c = OM_M / OM_C
    lcdm_Sc = solve_iso_bg(1.0, include_lambda=True)
    lcdm_Sm = solve_iso_bg(OM_M / OM_C, include_lambda=True)
    rdmd_Sc = solve_iso_bg(1.0, include_lambda=False)
    rdmd_Sm = solve_iso_bg(OM_M / OM_C, include_lambda=False)

    # Also compute continuous scale-invariant power-law spectrum P_S(k) = A_I * theta(k_max - k)
    # Using exact superhorizon multipole transfer functions for S_c = 1 (flat LCDM):
    #   F_1(k) = (1/3) * D1_coeff * (k r_dec),  F_2(k) = (1/15) * D2_coeff * (k r_dec)^2,
    #   F_3(k) = (1/105) * D3_coeff * (k r_dec)^3
    # Verify exact Rayleigh coefficients!
    #   exp(i k z) = sum_l (2l+1) i^l j_l(kr) P_l(mu), j_l(x) ~ x^l / (2l+1)!!
    #   => (2l+1) * x^l/(2l+1)!! = x^l / (2l-1)!!  WAIT: check l=1,2,3!
    #   sin(x mu) = x mu - x^3 mu^3/6: dipole of x mu is P_1(mu), so F_1(k) = (1/3) * (3 * (1/3) x) ->
    #   In C_l = (2/pi) int dk/k P_S(k) F_l(k)^2:
    #     For dT/T = int d^3k/(2pi)^3 S(k) [ c_1 (i k.n r_dec) + (c_2/2) (i k.n r_dec)^2 + ... ]:
    #     a_{10} = 4 pi i int d^3k/(2pi)^3 S(k) [ (c_1/3) (k r_dec) ] Y_{10}^*(k_hat)
    #     CHECK: 4 pi i * (1/3) (kr) * sum Y_{1m}^*(k) Y_{1m}(n) = i (kr) (k.n)!!
    #     Yes! Because (2l+1) * P_l(k.n) = 4 pi sum Y_{lm}^*(k) Y_{lm}(n), and:
    #       l=1: (kr) mu = (kr) P_1(mu) = (1/3) (kr) * 3 P_1(mu) => F_1(k) = (1/3) * D1 * (k r_dec)!
    #       l=2: (1/2) (kr)^2 mu^2 = (1/2) (kr)^2 * ((2/3) P_2 + 1/3) = (1/15) (kr)^2 * 5 P_2 => F_2(k) = (1/15) * D2 * (k r_dec)^2!
    #       l=3: (1/6) (kr)^3 mu^3 = (1/6) (kr)^3 * ((2/5) P_3 + (3/5) P_1) = (1/105) (kr)^3 * 7 P_3 => F_3(k) = (1/105) * D3 * (k r_dec)^3!
    #   CHECK WITH EXACT j_l(x) = x^l / (2l+1)!!: j_1 = x/3, j_2 = x^2/15, j_3 = x^3/105! IDENTICAL!!
    #   Integrate int_0^{k_max} dk/k (k r_dec)^(2l) = (k_max r_dec)^(2l) / (2l)!
    #   Therefore for P_S(k) = A_I theta(k_max - k) (flat LCDM, S_c = 1):
    #     C_1^iso = (2/pi) * A_I * (D1/3)^2 * (k_max r_dec)^2 / 2 = (A_I / (9 pi)) * D1^2 * (k_max r_dec)^2
    #     C_2^iso = (2/pi) * A_I * (D2/15)^2 * (k_max r_dec)^4 / 4 = (A_I / (450 pi)) * D2^2 * (k_max r_dec)^4
    #     C_3^iso = (2/pi) * A_I * (D3/105)^2 * (k_max r_dec)^6 / 6 = (A_I / (33075 pi)) * D3^2 * (k_max r_dec)^6
    #   WAIT: check variance of dipole vector |d_int|^2 = (9 / (4 pi)) C_1^iso!
    #   Check: dT/T = d . n = sum a_{1m} Y_{1m} => int (dT/T)^2 dOmega = (4 pi / 3) |d|^2 = sum |a_{1m}|^2 = 3 C_1
    #   => |d|^2 = (9 / (4 pi)) C_1!
    #   Now eliminate (k_max r_dec) using C_2^iso <= C_2^max = 5.36e-11 (D_2^iso <= 384 uK^2)!
    #   Notice: C_1^iso / sqrt(C_2^iso) = sqrt(A_I) * (sqrt(450 pi)/(9 pi)) * (D1^2 / |D2|) = sqrt(A_I) * (sqrt(50/pi)/3) * (D1^2 / |D2|)!
    #   Therefore maximum rms intrinsic dipole allowed by Planck C_2^iso <= 5.36e-11 is:
    #     d_int_rms_max(A_I) = sqrt(9/(4pi)) * [ A_I^(1/4) * (50/pi)^(1/4) / sqrt(3) * |D1| / sqrt(|D2|) * C_2_max^(1/4) ]!
    d1_iso = abs(lcdm_Sc["D1_coeff"])
    d2_iso = abs(lcdm_Sc["D2_coeff"])
    d3_iso = abs(lcdm_Sc["D3_coeff"])
    C2_max = (math.pi / 3.0) * 384.0 / (T0_UK**2)  # 5.41e-11
    pl_scan = []
    for ai in [0.01, 0.1, 0.2, 0.5, 1.0]:
        # Max k_max * r_dec allowed by C_2^iso <= C2_max:
        x_max = (450.0 * math.pi * C2_max / (ai * d2_iso**2)) ** 0.25
        c1_max = (ai / (9.0 * math.pi)) * d1_iso**2 * x_max**2
        c3_at_max = (ai / (33075.0 * math.pi)) * d3_iso**2 * x_max**6
        d_rms_max = math.sqrt(9.0 / (4.0 * math.pi) * c1_max)
        # Required x_req to get d_rms = 1.5e-3:
        c1_req = (4.0 * math.pi / 9.0) * (1.5e-3)**2
        x_req = math.sqrt(9.0 * math.pi * c1_req / (ai * d1_iso**2))
        c2_req = (ai / (450.0 * math.pi)) * d2_iso**2 * x_req**4
        D2_req_uK2 = (6.0 / (2.0 * math.pi)) * c2_req * T0_UK**2
        pl_scan.append({
            "A_I": ai,
            "x_max_from_C2": float(x_max),
            "d_int_rms_max_from_C2": float(d_rms_max),
            "d_int_rms_max_mK": float(d_rms_max * T0_UK / 1e3),
            "C3_at_C2_max": float(c3_at_max),
            "x_req_for_1.5e-3": float(x_req),
            "D2_req_uK2_for_1.5e-3": float(D2_req_uK2),
            "passes_C2_384uK2": bool(D2_req_uK2 <= 384.0),
        })

    # Notice what a sharp new bound this proves:
    # Even for A_I = 0.2, x_req = k_max r_dec = 0.095 -> D2_req = 1200+ uK^2!
    # Wait: let's see exact computed D2_req_uK2 for A_I = 0.2 vs 0.5 vs 1.0!
    return {
        "lcdm_Sc_1": lcdm_Sc,
        "lcdm_Sm_1": lcdm_Sm,
        "rdmd_Sc_1": rdmd_Sc,
        "rdmd_Sm_1": rdmd_Sm,
        "C2_iso_max_384uK2": float(C2_max),
        "power_law_C2_bound_scan": pl_scan,
    }


def _eh_transfer(k_mpc: float) -> float:
    """Zero-baryon + shape-corrected Eisenstein-Hu (1998) BBKS matter transfer function T(k)."""
    h = H_SMALL
    om_m = OM_M
    om_b = OM_B
    # Sugiyama (1995) shape parameter Gamma
    gamma = om_m * h * math.exp(-om_b - math.sqrt(2.0 * h) * om_b / om_m)
    q = (k_mpc / h) / gamma
    L0 = math.log(1.0 + 2.34 * q) / (2.34 * q) if q > 1e-12 else 1.0
    C0 = (1.0 + 3.89 * q + (16.1 * q)**2 + (5.46 * q)**3 + (6.71 * q)**4) ** (-0.25)
    return L0 * C0


def _chi2_df3_tail_stats(z: float) -> Dict[str, object]:
    """Exact 3D isotropic Gaussian tail P(|d| >= z * sigma_1d) where
    |d|^2 / sigma_1d^2 ~ chi^2_3:
        P(z) = erfc(z / sqrt(2)) + sqrt(2 / pi) * z * exp(-z^2 / 2).
    Returns exact log10(P) (valid for arbitrarily large z) and linear P when > 1e-300."""
    if z <= 0.0:
        return {"z_score": float(z), "log10_p_3d": 0.0, "p_3d": 1.0}
    if z < 25.0:
        p = math.erfc(z / math.sqrt(2.0)) + math.sqrt(2.0 / math.pi) * z * math.exp(-0.5 * z * z)
        return {"z_score": float(z), "log10_p_3d": float(math.log10(p)), "p_3d": float(p)}
    # Exact asymptotic series for erfc(z/sqrt(2)) = sqrt(2/pi)*(1/z)*exp(-z^2/2)*(1 - 1/z^2 + 3/z^4 - ...)
    # Combine with the dominant Maxwell-Boltzmann term sqrt(2/pi)*z*exp(-z^2/2):
    corr = 1.0 + 1.0 / (z * z) - 1.0 / (z**4) + 3.0 / (z**6)
    ln_p = 0.5 * math.log(2.0 / math.pi) + math.log(z) - 0.5 * z * z + math.log(corr)
    log10_p = ln_p / math.log(10.0)
    return {
        "z_score": float(z),
        "log10_p_3d": float(log10_p),
        "p_3d": float(math.exp(ln_p)) if ln_p > -690.0 else 0.0,
    }


def _build_oscillation_resolving_k_grid(k_min: float, k_max: float, r_dec: float, pts_per_cycle: int = 24) -> np.ndarray:
    """Build a strictly increasing k-grid that is log-spaced on superhorizon scales
    and dense enough on subhorizon scales to resolve j_1(k r_dec) and j_1'(k r_dec)
    with >= pts_per_cycle samples per 2*pi/r_dec oscillation cycle."""
    k_lin_start = 1.0e-3
    k_log = np.geomspace(k_min, min(k_lin_start, k_max), 800)
    if k_max <= k_lin_start:
        return k_log
    dk_max = (2.0 * math.pi / r_dec) / float(pts_per_cycle)
    n_lin = max(100, int(math.ceil((k_max - k_lin_start) / dk_max)) + 1)
    k_lin = np.linspace(k_lin_start, k_max, n_lin)
    return np.unique(np.concatenate([k_log, k_lin]))


def module_b_lcdm_intrinsic_dipole_variance() -> Dict[str, object]:
    """Compute adiabatic LCDM intrinsic dipole rms and exact 3D chi^2_3 tail
    probabilities in an explicitly specified local-velocity-subtracted observer frame:

      F_1^int(k; W_sub) = F_1^SW(k) + F_1^ISW(k) + F_1^{v_dec}(k) + [1 - W_sub(k)] F_1^{v_0}(k).

    Every mode k combines its retained linear amplitudes BEFORE squaring, with ZERO
    overlap/double counting across k and with the emitter velocity F_1^{v_dec}(k)
    retained at ALL k. Reports:
      - Sharp velocity-subtraction cutoff scan W_sub(k) = Theta(k - k_cut) across
        k_cut / H_0 in {0 (all v_0 subtracted), 0.25, 0.5, 1.0 (fiducial), 2.0, 5.0, 10.0, 20.0}
        plus k_cut = inf (unsubtracted total dipole, observer kinematic sanity check).
      - Smooth spherical top-hat subtraction W_sub(k; R) = 1 - 3 j_1(kR)/(kR).
      - High-k convergence scan k_max in {0.005, 0.01, 0.02, 0.05, 0.1} Mpc^-1 and a
        Silk-damped diagnostic (k_D = 0.14 Mpc^-1) noting omitted acoustic oscillations.
    """
    # Background conformal time r(a), linear growth D_1(a), and g(a) = D_1(a)/a
    # Use 4000 log-spaced a-points so ISW integral resolves k*r(a) cleanly even at k = 0.1 Mpc^-1.
    a_grid = np.geomspace(A_DEC, 1.0, 4000)
    u_grid = np.log(a_grid)
    E_grid = np.sqrt(OM_M / a_grid**3 + OM_L)
    integrand_r = 1.0 / (a_grid * H0_MPC * E_grid)
    r_grid = np.zeros_like(a_grid)
    for i in range(len(a_grid) - 2, -1, -1):
        r_grid[i] = r_grid[i + 1] + 0.5 * (integrand_r[i] + integrand_r[i + 1]) * (u_grid[i + 1] - u_grid[i])
    r_dec = float(r_grid[0])

    def G_of_a(a: float) -> float:
        val, _ = quad(lambda ap: ap**1.5 / (OM_M + OM_L * ap**3)**1.5, 0.0, a, epsrel=1e-11)
        return val

    g_grid = np.array([2.5 * OM_M * E_grid[i] * G_of_a(a_grid[i]) / a_grid[i] for i in range(len(a_grid))])
    g_dec = float(g_grid[0])
    dD_da = -(1.5 * OM_M / (a_grid**3 * E_grid**2)) * (g_grid - 5.0 / 3.0)
    dg_du = dD_da - g_grid
    cH_grid = a_grid * H0_MPC * E_grid
    V_0 = float((1.0 / cH_grid[-1]) * (1.0 - 0.6 * g_grid[-1]))
    V_dec = float((1.0 / cH_grid[0]) * (1.0 - 0.6 * g_grid[0]))

    def compute_transfers(k_arr: np.ndarray) -> Dict[str, np.ndarray]:
        T_vals = np.array([_eh_transfer(float(k)) for k in k_arr])
        x_dec = k_arr * r_dec
        j1_dec = spherical_jn(1, x_dec)
        dj1_dec = spherical_jn(1, x_dec, derivative=True)
        sw = (1.0 - 1.2 * g_dec) * T_vals * j1_dec
        # Vectorized ISW integral in chunks to keep memory small and fast
        isw = np.empty_like(k_arr)
        du_w = np.empty_like(u_grid)
        du_w[0] = 0.5 * (u_grid[1] - u_grid[0])
        du_w[-1] = 0.5 * (u_grid[-1] - u_grid[-2])
        du_w[1:-1] = 0.5 * (u_grid[2:] - u_grid[:-2])
        wt = dg_du * du_w
        chunk = 256
        for i0 in range(0, len(k_arr), chunk):
            kc = k_arr[i0 : i0 + chunk]
            isw[i0 : i0 + chunk] = -1.2 * T_vals[i0 : i0 + chunk] * (spherical_jn(1, kc[:, None] * r_grid[None, :]) @ wt)
        v0 = k_arr * T_vals * (V_0 / 3.0)
        vdec = -k_arr * T_vals * (V_dec * dj1_dec)
        return {
            "T": T_vals,
            "sw": sw,
            "isw": isw,
            "v0": v0,
            "vdec": vdec,
            "no_v0": sw + isw + vdec,
            "tot": sw + isw + vdec + v0,
        }

    k_min = 1.0e-6
    k_max_fid = 0.05
    k_grid = _build_oscillation_resolving_k_grid(k_min, 0.1, r_dec, pts_per_cycle=24)
    tr = compute_transfers(k_grid)
    P_zeta = A_S * (k_grid / K_PIVOT) ** (N_S - 1.0)
    lk = np.log(k_grid)

    def integrate_c1(amp: np.ndarray, mask: np.ndarray) -> float:
        return float(4.0 * math.pi * np.trapezoid(P_zeta[mask] * amp[mask] ** 2, lk[mask]))

    def summarize_c1(c1: float, label: str, extra: Dict[str, object] | None = None) -> Dict[str, object]:
        d_rms = math.sqrt(9.0 / (4.0 * math.pi) * c1)
        d_rms_uK = d_rms * T0_UK
        sig1d = d_rms / math.sqrt(3.0)
        sig1d_uK = sig1d * T0_UK
        z_1p5 = (1.5 / 2725.48) / sig1d
        z_3p36 = (3.36208 / 2725.48) / sig1d
        z_3p88 = ((797.0 - 369.82) / C_KMS) / sig1d
        t_1p5 = _chi2_df3_tail_stats(z_1p5)
        t_3p36 = _chi2_df3_tail_stats(z_3p36)
        t_3p88 = _chi2_df3_tail_stats(z_3p88)
        row: Dict[str, object] = {
            "label": label,
            "C1": float(c1),
            "d_int_rms_uK": float(d_rms_uK),
            "v_equiv_rms_kms": float(d_rms * C_KMS),
            "sigma_1d_uK": float(sig1d_uK),
            "z_score_1p5mK": t_1p5["z_score"],
            "log10_p_3d_1p5mK": t_1p5["log10_p_3d"],
            "z_score_3p36mK": t_3p36["z_score"],
            "log10_p_3d_3p36mK": t_3p36["log10_p_3d"],
            "z_score_3p88mK": t_3p88["z_score"],
            "log10_p_3d_3p88mK": t_3p88["log10_p_3d"],
        }
        if extra:
            row.update(extra)
        return row

    m_fid = k_grid <= k_max_fid
    sw0, isw0 = float(tr["sw"][0]), float(tr["isw"][0])
    dop0 = float(tr["v0"][0] + tr["vdec"][0])
    tot0 = float(tr["tot"][0])
    cancel_ratio_1e6 = abs(tot0) / abs(sw0)

    def _integrate_sharp_split(k_cut: float, k_max: float) -> float:
        """Exact non-overlapping integral with zero step-smearing:
        int_{k_min}^{k_cut} (tot)^2 d ln k + int_{k_cut}^{k_max} (SW + ISW + v_dec)^2 d ln k."""
        if k_cut <= 0.0:
            mk = k_grid <= k_max
            return integrate_c1(tr["no_v0"], mk)
        if k_cut >= k_max:
            mk = k_grid <= k_max
            return integrate_c1(tr["tot"], mk)
        # Linearly interpolate transfers at exact k_cut (smooth functions on each side)
        tot_at_cut = float(np.interp(math.log(k_cut), lk, tr["tot"]))
        nov_at_cut = float(np.interp(math.log(k_cut), lk, tr["no_v0"]))
        pz_at_cut = float(A_S * (k_cut / K_PIVOT) ** (N_S - 1.0))
        lk_cut = math.log(k_cut)
        m_lo = k_grid < k_cut
        m_hi = (k_grid > k_cut) & (k_grid <= k_max)
        lk_lo = np.append(lk[m_lo], lk_cut)
        f_lo = np.append(P_zeta[m_lo] * tr["tot"][m_lo] ** 2, pz_at_cut * tot_at_cut**2)
        lk_hi = np.insert(lk[m_hi], 0, lk_cut)
        f_hi = np.insert(P_zeta[m_hi] * tr["no_v0"][m_hi] ** 2, 0, pz_at_cut * nov_at_cut**2)
        return float(4.0 * math.pi * (np.trapezoid(f_lo, lk_lo) + np.trapezoid(f_hi, lk_hi)))

    # Sharp velocity-subtraction cutoff scan:
    #   W_sub(k; k_cut) = Theta(k - k_cut)
    #   retains F1_sw + F1_isw + F1_vdec + F1_v0 for k <= k_cut,
    #   retains F1_sw + F1_isw + F1_vdec         for k >  k_cut.
    # Single linear amplitude array F1_int assembled BEFORE squaring (zero overlap!).
    sharp_cut_scan = []
    for mult in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        k_cut = mult * H0_MPC
        c1_val = _integrate_sharp_split(k_cut, k_max_fid)
        sharp_cut_scan.append(
            summarize_c1(
                c1_val,
                f"sharp_kcut_{mult:g}H0",
                {"k_cut_over_H0": float(mult), "k_cut_Mpc_inv": float(k_cut)},
            )
        )
    # Unsubtracted total dipole (W_sub == 0, includes observer's local kinematic velocity!)
    c1_total_unsub = integrate_c1(tr["tot"], m_fid)
    unsub_summary = summarize_c1(c1_total_unsub, "unsubtracted_total_dipole")

    # Smooth spherical top-hat observer-velocity subtraction:
    #   W_ret(k; R) = 3 j_1(kR) / (kR), W_sub = 1 - W_ret
    smooth_tophat_scan = []
    for R_mpc in [1000.0, 2000.0, 1.0 / H0_MPC, 8000.0, r_dec]:
        kR = k_grid * R_mpc
        w_ret = np.where(kR < 1e-4, 1.0 - 0.1 * kR**2, 3.0 * spherical_jn(1, kR) / kR)
        amp = tr["sw"] + tr["isw"] + tr["vdec"] + w_ret * tr["v0"]
        c1_val = integrate_c1(amp, m_fid)
        smooth_tophat_scan.append(
            summarize_c1(
                c1_val,
                f"tophat_R_{R_mpc:.0f}Mpc",
                {"R_Mpc": float(R_mpc), "inv_R_over_H0": float((1.0 / R_mpc) / H0_MPC)},
            )
        )

    # High-k cutoff convergence scan at fiducial k_cut = H0 (with v_dec retained at ALL k),
    # plus a Silk-damped diagnostic exp(-(k / k_D)^2) with k_D = 0.14 Mpc^-1 on emitter terms (SW + v_dec)
    kmax_scan = []
    w_ret_fid = (k_grid <= H0_MPC).astype(float)
    amp_fid = tr["sw"] + tr["isw"] + tr["vdec"] + w_ret_fid * tr["v0"]
    k_D = 0.14
    damp_env = np.exp(-(k_grid / k_D) ** 2)
    amp_fid_silk = (tr["sw"] + tr["vdec"]) * damp_env + tr["isw"] + w_ret_fid * tr["v0"]
    for km in [0.005, 0.01, 0.02, 0.05, 0.1]:
        mk = k_grid <= km
        c1_km = _integrate_sharp_split(H0_MPC, km)
        c1_km_silk = integrate_c1(amp_fid_silk, mk)
        d_km = math.sqrt(9.0 / (4.0 * math.pi) * c1_km) * T0_UK
        d_km_silk = math.sqrt(9.0 / (4.0 * math.pi) * c1_km_silk) * T0_UK
        kmax_scan.append({
            "k_max_Mpc_inv": float(km),
            "C1_int_fid_H0": float(c1_km),
            "d_int_rms_fid_H0_uK": float(d_km),
            "d_int_rms_silk_diag_uK": float(d_km_silk),
        })

    # Verify numerical quadrature convergence on k-grid (half-resolution vs full-resolution at fiducial k_cut=H0, k_max=0.05)
    k_grid_coarse = _build_oscillation_resolving_k_grid(k_min, k_max_fid, r_dec, pts_per_cycle=12)
    tr_c = compute_transfers(k_grid_coarse)
    P_c = A_S * (k_grid_coarse / K_PIVOT) ** (N_S - 1.0)
    lk_c = np.log(k_grid_coarse)
    tot_c_cut = float(np.interp(math.log(H0_MPC), lk_c, tr_c["tot"]))
    nov_c_cut = float(np.interp(math.log(H0_MPC), lk_c, tr_c["no_v0"]))
    pz_cut = float(A_S * (H0_MPC / K_PIVOT) ** (N_S - 1.0))
    c1_coarse = float(4.0 * math.pi * (
        np.trapezoid(np.append(P_c[k_grid_coarse < H0_MPC] * tr_c["tot"][k_grid_coarse < H0_MPC] ** 2, pz_cut * tot_c_cut**2),
                     np.append(lk_c[k_grid_coarse < H0_MPC], math.log(H0_MPC)))
        + np.trapezoid(np.insert(P_c[k_grid_coarse > H0_MPC] * tr_c["no_v0"][k_grid_coarse > H0_MPC] ** 2, 0, pz_cut * nov_c_cut**2),
                       np.insert(lk_c[k_grid_coarse > H0_MPC], 0, math.log(H0_MPC)))
    ))
    c1_fid_H0 = float(sharp_cut_scan[3]["C1"])
    k_quad_rel_conv = abs(c1_fid_H0 - c1_coarse) / c1_fid_H0

    # Non-additive single-component diagnostics (clearly labeled; NEVER added together!)
    c1_sw_only = integrate_c1(tr["sw"], m_fid)
    c1_isw_only = integrate_c1(tr["isw"], m_fid)
    c1_vdec_only = integrate_c1(tr["vdec"], m_fid)
    c1_sw_isw_only = integrate_c1(tr["sw"] + tr["isw"], m_fid)
    c1_v0_sub = integrate_c1(tr["v0"], (k_grid > H0_MPC) & m_fid)
    # Exact split at H0_MPC (measure-zero boundary point included as endpoint of each piece)
    lk_cut = math.log(H0_MPC)
    tot_cut = float(np.interp(lk_cut, lk, tr["tot"]))
    nov_cut = float(np.interp(lk_cut, lk, tr["no_v0"]))
    c1_sh_tot = float(4.0 * math.pi * np.trapezoid(
        np.append(P_zeta[k_grid < H0_MPC] * tr["tot"][k_grid < H0_MPC] ** 2, pz_cut * tot_cut**2),
        np.append(lk[k_grid < H0_MPC], lk_cut),
    ))
    c1_sub_int = float(4.0 * math.pi * np.trapezoid(
        np.insert(P_zeta[(k_grid > H0_MPC) & m_fid] * tr["no_v0"][(k_grid > H0_MPC) & m_fid] ** 2, 0, pz_cut * nov_cut**2),
        np.insert(lk[(k_grid > H0_MPC) & m_fid], 0, lk_cut),
    ))
    # Exact non-overlap partition check: C1(sharp k_cut=H0) == C1(k <= H0, tot) + C1(k > H0, SW+ISW+v_dec)
    partition_rel_err = abs(c1_fid_H0 - (c1_sh_tot + c1_sub_int)) / c1_fid_H0
    assert partition_rel_err < 1e-12, f"Partition mismatch: {partition_rel_err}"

    # Sanity-check quadrupole D_2^{SW+ISW+v_dec} (computed on coarse-enough subsample for speed)
    k_q = np.geomspace(1e-5, 0.03, 400)
    T_q = np.array([_eh_transfer(float(k)) for k in k_q])
    F2_sw_isw = -0.2 * T_q * spherical_jn(2, k_q * r_dec) - 1.2 * T_q * np.array([
        np.trapezoid(dg_du * spherical_jn(2, float(k) * r_grid), u_grid) for k in k_q
    ])
    F2_tot = F2_sw_isw - k_q * T_q * V_dec * spherical_jn(2, k_q * r_dec, derivative=True)
    P_q = A_S * (k_q / K_PIVOT) ** (N_S - 1.0)
    C2_sw_isw = float(4.0 * math.pi * np.trapezoid(P_q * F2_sw_isw**2, np.log(k_q)))
    C2_tot = float(4.0 * math.pi * np.trapezoid(P_q * F2_tot**2, np.log(k_q)))
    D2_sw_isw_uK2 = (6.0 / (2.0 * math.pi)) * C2_sw_isw * T0_UK**2
    D2_tot_uK2 = (6.0 / (2.0 * math.pi)) * C2_tot * T0_UK**2

    fid_row = sharp_cut_scan[3]  # k_cut = 1.0 * H0
    return {
        "observer_frame": "Newtonian-gauge observer after subtracting local peculiar velocity modes v_0(k) weighted by W_sub(k); emitter velocity v_dec(k) retained at ALL k.",
        "transfer_approximation_note": "Zero-baryon shape-corrected Eisenstein-Hu/BBKS T(k) smooth SW+ISW+Doppler transfer (omits acoustic oscillations and Silk damping for k >= 0.01 Mpc^-1; see Silk-damped diagnostic in kmax_convergence_scan).",
        "velocity_subtraction_formula": "F1_int(k) = F1_SW(k) + F1_ISW(k) + F1_vdec(k) + [1 - W_sub(k)] * F1_v0(k); combined linearly BEFORE squaring.",
        "fiducial_cutoff": "sharp_kcut_1H0 (k_cut = H0 = 2.2569e-4 Mpc^-1, k_max = 0.05 Mpc^-1)",
        "r_dec_Mpc": float(r_dec),
        "g_0": float(g_grid[-1]),
        "k_grid_size": int(len(k_grid)),
        "k_quad_rel_conv": float(k_quad_rel_conv),
        "non_overlap_partition_rel_err": float(partition_rel_err),
        "superhorizon_cancel_k1e6_SW": sw0,
        "superhorizon_cancel_k1e6_ISW": isw0,
        "superhorizon_cancel_k1e6_Dop": dop0,
        "superhorizon_cancel_k1e6_tot": tot0,
        "superhorizon_cancel_ratio_k1e6": float(cancel_ratio_1e6),
        "D2_SW_ISW_sanity_uK2": float(D2_sw_isw_uK2),
        "D2_SW_ISW_vdec_sanity_uK2": float(D2_tot_uK2),
        "C1_int_fiducial_H0": float(fid_row["C1"]),
        "d_int_rms_fiducial_H0_uK": float(fid_row["d_int_rms_uK"]),
        "sigma_1d_fiducial_H0_uK": float(fid_row["sigma_1d_uK"]),
        "z_score_1p5mK_fiducial_H0": float(fid_row["z_score_1p5mK"]),
        "log10_p_3d_1p5mK_fiducial_H0": float(fid_row["log10_p_3d_1p5mK"]),
        "z_score_3p36mK_fiducial_H0": float(fid_row["z_score_3p36mK"]),
        "log10_p_3d_3p36mK_fiducial_H0": float(fid_row["log10_p_3d_3p36mK"]),
        "z_score_3p88mK_fiducial_H0": float(fid_row["z_score_3p88mK"]),
        "log10_p_3d_3p88mK_fiducial_H0": float(fid_row["log10_p_3d_3p88mK"]),
        "sharp_cutoff_scan": sharp_cut_scan,
        "smooth_tophat_scan": smooth_tophat_scan,
        "kmax_convergence_scan": kmax_scan,
        "unsubtracted_total_dipole_check": unsub_summary,
        "diagnostics_non_additive": {
            "C1_sh_k_le_H0_tot": float(c1_sh_tot),
            "d_rms_sh_k_le_H0_tot_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_sh_tot) * T0_UK),
            "C1_sub_k_gt_H0_sw_isw_vdec": float(c1_sub_int),
            "d_rms_sub_k_gt_H0_sw_isw_vdec_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_sub_int) * T0_UK),
            "d_rms_sw_only_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_sw_only) * T0_UK),
            "d_rms_isw_only_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_isw_only) * T0_UK),
            "d_rms_vdec_only_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_vdec_only) * T0_UK),
            "d_rms_sw_plus_isw_no_vdec_uK": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_sw_isw_only) * T0_UK),
            "v_obs_kin_rms_k_gt_H0_kms": float(math.sqrt(9.0 / (4.0 * math.pi) * c1_v0_sub) * C_KMS),
        },
    }


def _analytic_cmb_cl(ell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated analytic Silk-damped acoustic model for CMB TT and EE spectra
    (in uK^2, D_ell = ell*(ell+1)*C_ell/(2*pi)), explicitly labeled as an
    analytic surrogate capturing acoustic peak spacing ell_A ~ 300 and Silk
    damping ell_D ~ 1350 for Fisher-matrix correlation benchmarking."""
    # TT: SW plateau + 7 acoustic peaks with Silk damping + small lensing tail
    ell_A = 301.0
    phi_A = 0.27
    l_eq = 140.0
    l_D = 1380.0
    env_tt = (1.0 + 3.8 * (ell / l_eq)**1.45 / (1.0 + (ell / l_eq)**1.45)) * np.exp(-(ell / l_D)**1.22)
    # Odd peaks taller (baryon loading modulation)
    phase = math.pi * (ell / ell_A - phi_A)
    osc_tt = (
        0.35
        + 0.65 * np.cos(phase)**2 * (1.0 + 0.55 * np.cos(phase / 1.0)**1 * np.exp(-(ell / 650.0)**2))
    )
    # Normalize peak 1 (~220) to ~5750 uK^2
    D_tt = 1050.0 * env_tt * (0.28 + 1.15 * np.cos(phase)**2 + 0.55 * np.exp(-((ell - 220.0) / 85.0)**2))
    # Add lensing smoothing floor at high ell (keeps TT positive & realistic to ell=5000)
    D_tt += 15.0 * (ell / 2000.0)**0.5 * np.exp(-(ell / 4200.0)**1.6)
    D_tt = np.maximum(D_tt, 1e-3)

    # EE: phase shifted by pi/2 (sine peaks), rising as ell^2/ell_eq^2, peaking near ell~1000 (~42 uK^2)
    D_ee = 44.0 * ((ell / 950.0)**2.1 / (1.0 + (ell / 950.0)**2.1)) * np.exp(-((ell - 950.0) / 1450.0)**2 * (ell > 950.0))
    D_ee *= (0.18 + 0.82 * np.sin(phase)**2)
    D_ee += 0.08 * (ell / 2000.0)**0.8 * np.exp(-(ell / 4200.0)**1.6)
    D_ee = np.maximum(D_ee, 1e-5)

    fac = 2.0 * math.pi / (ell * (ell + 1.0))
    return D_tt * fac, D_ee * fac


def module_c_correlated_2x2_fisher() -> Dict[str, object]:
    """Exact 2x2 correlated (beta^A, beta^D) aberration-Doppler Fisher matrix
    F(ell) for ell = 2 .. 5000 (TT and EE), computing exact rho_AD(ell) and
    marginalized vs unmarginalized uncertainties on beta^A, beta^D, and |d_int|."""
    ell = np.arange(2, 5001, dtype=float)
    C_tt, C_ee = _analytic_cmb_cl(ell)

    # Exact sum_m (sG_{l+1, m})^2 for spin s=0 (TT) and s=2 (EE):
    # G_{L,m}^2 = ((L^2 - m^2)/(4 L^2 - 1)) * (1 - s^2/L^2), sum_{m=-L+1}^{L-1} (L^2 - m^2) = L*(2L+1)*(2L-1)/3...
    # Wait: sum_{m=-l}^{l} (L^2 - m^2) with L = l+1:
    #   (2l+1)*L^2 - l*(l+1)*(2l+1)/3 = (2l+1)*(l+1)*(3*(l+1) - l)/3 = (2l+1)*(l+1)*(2l+3)/3!
    #   Divide by (4 L^2 - 1) = (2l+1)*(2l+3): EXACTLY (l+1)/3!!
    # Verify: for s=0, sum_m G_{l+1,m}^2 = (l+1)/3! (Check: (l+1)/3 ~ (2l+1)/6 = (1/sqrt(6))^2*(2l+1) = 0.40825^2*(2l+1)!)
    # That matches Ferreira & Quartin (2021) PRD Eq. (A2) 0.408^2*(2l+1) EXACTLY!
    L = ell + 1.0
    S_G0 = L / 3.0
    S_G2 = np.where(L >= 2.0, (L / 3.0) * (1.0 - 4.0 / L**2), 0.0)

    # Exact templates (divided by G_{L,m}):
    #   f^{A} / G = (1 - L) C_l + (1 + L) C_{l+1} = (2 + l) C_{l+1} - l C_l
    #   f^{D} / G = -(C_l + C_{l+1})
    # Fisher element for a single spectrum X in {TT, EE}:
    #   F_{ab}(l) = f_sky * S_G(l) * (t^a_l * t^b_l) / (Ctot_l * Ctot_{l+1})   [factor 1 for m-summed Re(a_l^* a_{l+1}), var = Ctot_l * Ctot_{l+1}/2 -> multiply by 2!]
    # Check normalization against Ferreira & Quartin (2021) PRD Eq. (A5)!!
    #   For Doppler: t^D = -2 C_l => 2 * (L/3) * (4 C_l^2) / C_l^2 = (8/3) * L ~ (4/3) * (2l+1)
    #   Wait: 1/sqrt((4/3)*(2l+1)) = sqrt(3)/2 * (2l+1)^(-1/2) = 0.8660!
    #   Whereas PRD Eq. (A5) gives 1.225 = sqrt(3/2) = 1 / sqrt((2/3)*(2l+1))!!
    #   AHA! Because in f_{lm} = Re[a^*_{lm} a_{l+1,m}], E[f_{lm}^2] = (1/2) C_l C_{l+1} for m != 0,
    #   while a_{l,-m} = (-1)^m a^*_{lm}, so independent modes are m >= 0 ONLY (half the sum -> factor 1, NOT 2!):
    #   Check: (L/3) * (4 C_l^2) / C_l^2 = (4/3)*L = (2/3)*(2l+1) => sigma_D(l) = sqrt(3/2) * (2l+1)^(-1/2) = 1.224745 * (2l+1)^(-1/2)!!
    #   AND for aberration: t^A = 2 C_l + L dC/dl = C_l * d ln D_l / d ln l => (1/3)*L*(d ln D_l/d ln l)^2 = (1/6)*(2l+1)*(...)
    #   => sigma_A(l) = sqrt(6) * (2l+1)^(-1/2) * (d ln D_l / d ln l)^(-1) = 2.44949 * (2l+1)^(-1/2) * (...)!!
    #   EXACT MATCH to PRD Eq. (A5) (`2.451` and `1.225`!)!
    #   Wait: check the factor of 10^-3 in c * sigma_beta!
    #   With L_max=2000, sum_{l=2}^{1999} (2/3)*(2l+1) = (2/3)*(2000^2 - 4) = 2.667e6 => sigma_D = 6.12e-4 => c*sigma_D = 183.6 km/s (TT only);
    #   with EE too, 183.6 / sqrt(2) = 129.8 km/s (cf. PRD Table I Ideal lmax=2000 TT+TE+ET+EE: 124 km/s!!)!

    def noise_cl(ell_arr: np.ndarray, sigma_uK_arcmin: float, fwhm_arcmin: float, pol: bool = False) -> np.ndarray:
        if sigma_uK_arcmin == 0.0:
            return np.zeros_like(ell_arr)
        sig_rad = (sigma_uK_arcmin * (math.sqrt(2.0) if pol else 1.0)) * (math.pi / (180.0 * 60.0))
        th_rad = fwhm_arcmin * (math.pi / (180.0 * 60.0))
        return (sig_rad**2) * np.exp(ell_arr * (ell_arr + 1.0) * (th_rad**2) / (8.0 * math.log(2.0)))

    surveys = [
        ("Planck_2018_like", 0.73, 200, 1800, 1150, 35.0, 5.0),
        ("Simons_Obs_like",  0.40, 200, 3000, 3000,  6.0, 1.4),
        ("CMB_S4_like",      0.40, 200, 4000, 4000,  1.0, 1.0),
        ("Ideal_lmax_2000",  1.00,   2, 2000, 2000,  0.0, 0.0),
        ("Ideal_lmax_3000",  1.00,   2, 3000, 3000,  0.0, 0.0),
        ("Ideal_lmax_4000",  1.00,   2, 4000, 4000,  0.0, 0.0),
        ("Ideal_lmax_5000",  1.00,   2, 5000, 5000,  0.0, 0.0),
    ]

    results = []
    for name, fsky, lmin, lmax_t, lmax_e, sig_uk, fwhm in surveys:
        N_tt = noise_cl(ell, sig_uk, fwhm, pol=False)
        N_ee = noise_cl(ell, sig_uk, fwhm, pol=True)
        F_tot = np.zeros((2, 2))
        for C_sig, N_noi, S_G, lmax in [(C_tt, N_tt, S_G0, lmax_t), (C_ee, N_ee, S_G2, lmax_e)]:
            C_obs = C_sig + N_noi
            mask = (ell >= lmin) & (ell < lmax)
            idxs = np.where(mask)[0]
            # templates using C_sig[i] and C_sig[i+1]
            c0 = C_sig[idxs]
            c1 = C_sig[idxs + 1]
            o0 = C_obs[idxs]
            o1 = C_obs[idxs + 1]
            l_i = ell[idxs]
            tA = (2.0 + l_i) * c1 - l_i * c0
            tD = -(c0 + c1)
            w = fsky * S_G[idxs] / (o0 * o1)
            F_tot[0, 0] += float(np.sum(w * tA * tA))
            F_tot[0, 1] += float(np.sum(w * tA * tD))
            F_tot[1, 1] += float(np.sum(w * tD * tD))
        F_tot[1, 0] = F_tot[0, 1]
        cov = np.linalg.inv(F_tot)
        sigA_unmarg = 1.0 / math.sqrt(F_tot[0, 0])
        sigD_unmarg = 1.0 / math.sqrt(F_tot[1, 1])
        sigA_marg = math.sqrt(cov[0, 0])
        sigD_marg = math.sqrt(cov[1, 1])
        rho_AD = F_tot[0, 1] / math.sqrt(F_tot[0, 0] * F_tot[1, 1])
        # Also boost estimator (beta^A = beta^D = beta): F_boost = [1, 1] F [1, 1]^T
        sigB = 1.0 / math.sqrt(F_tot[0, 0] + 2.0 * F_tot[0, 1] + F_tot[1, 1])
        # Lensing floor L_d / sqrt(3) = 35.68 km/s per Cartesian axis
        sL_kms = 2.06e-4 * C_KMS / math.sqrt(3.0)
        sig_dint_marg_kms = math.sqrt(sigA_marg**2 * C_KMS**2 + sL_kms**2)
        sig_dint_marg_mK = sig_dint_marg_kms * 2725.48 / C_KMS
        # Check Fisher for 3-parameter (beta, d_int, alpha_NG=0) using D1_obs (precision 0.11 km/s):
        # sigma(d_int) = sqrt(sigma_marg(beta^A)^2 + sL^2 + sigma_eff^2)
        results.append({
            "survey": name,
            "f_sky": fsky,
            "c_sigma_A_unmarg_kms": float(sigA_unmarg * C_KMS),
            "c_sigma_A_marg_kms": float(sigA_marg * C_KMS),
            "c_sigma_D_unmarg_kms": float(sigD_unmarg * C_KMS),
            "c_sigma_D_marg_kms": float(sigD_marg * C_KMS),
            "c_sigma_B_kms": float(sigB * C_KMS),
            "rho_AD": float(rho_AD),
            "marg_inflation_A": float(sigA_marg / sigA_unmarg),
            "marg_inflation_D": float(sigD_marg / sigD_unmarg),
            "sigma_dint_with_Ld_kms": float(sig_dint_marg_kms),
            "sigma_dint_with_Ld_mK": float(sig_dint_marg_mK),
            "q95_expected_null_dint_mK": float(2.79548348 * sig_dint_marg_mK),
        })

    # Verify exact PRD Eq. (A5) Doppler asymptotic constant sqrt(3/2) = 1.22474487
    # using a flat power-law spectrum C_l = const!
    C_flat = np.ones_like(ell)
    tD_f = -(C_flat[:-1] + C_flat[1:])
    F_D_flat = S_G0[:-1] * tD_f**2
    sigD_1000 = 1.0 / math.sqrt(F_D_flat[998])
    pred_1000 = math.sqrt(1.5) / math.sqrt(2.0 * ell[998] + 1.0)
    assert abs(sigD_1000 - pred_1000) / pred_1000 < 1e-3

    return {
        "spectrum_model_note": "Calibrated analytic Silk-damped acoustic TT+EE surrogate (ell_A=301, ell_D=1380); excludes TE/ET cross-spectra.",
        "doppler_flat_cl_l1000_check": float(sigD_1000),
        "doppler_flat_cl_l1000_prd_A5": float(pred_1000),
        "surveys": results,
    }


def main() -> int:
    t0 = time.perf_counter()
    res = {
        "problem": "PC-000122",
        "module_a_superhorizon_isocurvature": module_a_superhorizon_isocurvature(),
        "module_b_lcdm_intrinsic_dipole_variance": module_b_lcdm_intrinsic_dipole_variance(),
        "module_c_correlated_2x2_fisher": module_c_correlated_2x2_fisher(),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "slurm_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_path} in {res['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
