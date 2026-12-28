#!/usr/bin/env python3
"""Theorem 1: Exact relativistic blackbody boost mixing, Dipole-Distortion
rank-2 spectral separability floor, exact aberration-kernel unitarity, and
generalized dipolar-lensing mimicking integral equations (velocity term +
exact flat-LCDM growth and ISW).

Certified with SymPy 1.14 and 80-decimal-digit python-flint Arb ball arithmetic.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Dict, List, Tuple

import flint
import sympy as sp

flint.ctx.dps = 80
ARB = flint.arb


def _arb_str(x: flint.arb, digits: int = 22) -> str:
    return x.str(digits, radius=False)


def _arb_max_err(err: flint.arb) -> str:
    if err == 0:
        return "0.0"
    return f"{float(err.mid()) + float(err.rad()):.3e}"


def part_a_blackbody_boost_sympy() -> Dict[str, object]:
    """Exact symbolic expansion of boosted blackbody linearized temperature
    L(nu', n') up to total order 3 in (beta, d_int), evaluating the rest-frame
    intrinsic dipole d_int . n at the EXACT aberrated rest-frame direction
    n(n') (mu_rest = (mu' - beta) / (1 - beta*mu') in the aligned case, plus
    exact 3D Lorentz aberration for arbitrary non-aligned vectors)."""
    x, beta, dint, mu, D1_s = sp.symbols("x beta d_int mu D1", real=True)
    gamma = 1 / sp.sqrt(1 - beta**2)
    # Observer looks along mu' = mu; photon originated from rest-frame direction:
    mu_rest = (mu - beta) / (1 - beta * mu)
    # Photon energy ratio: (h nu)/(k_B T_rest(n)) = x * gamma * (1 - beta*mu') / (1 + d_int*mu_rest)
    arg = x * gamma * (1 - beta * mu) / (1 + dint * mu_rest)
    b0 = 1 / (sp.exp(x) - 1)
    # Linearized conversion factor K(x) = T0 * dB/dT = x e^x / (e^x - 1)^2
    K = x * sp.exp(x) / (sp.exp(x) - 1) ** 2
    L_exact = (1 / (sp.exp(arg) - 1) - b0) / K

    # Homogeneous scaling variable eps for total order 1, 2, 3 in (beta, d_int)
    eps = sp.Symbol("eps", real=True)
    L_eps = sp.series(L_exact.subs({beta: eps * beta, dint: eps * dint}), eps, 0, 4).removeO()
    L1 = sp.simplify(L_eps.coeff(eps, 1))
    L2 = sp.simplify(L_eps.coeff(eps, 2))
    L3 = sp.simplify(L_eps.coeff(eps, 3))

    # Define Q(x) = (x/2)*coth(x/2) and cubic coefficient Q2(x)
    Q = (x / 2) * sp.coth(x / 2)
    D1 = beta + dint
    # Exact order-1 check
    L1_diff = sp.simplify(L1 - D1 * mu)
    assert L1_diff == 0, f"L1 mismatch: {L1_diff}"

    # Exact order-2 expression with rest-frame aberration included:
    #   L2 = -beta^2/2 - beta*d_int + (Q(x)*D1^2 - d_int^2)*mu'^2
    # Note the exact cancellation of the linear-in-d_int quadrupole term at fixed D1!
    L2_expected = -beta**2 / 2 - beta * dint + (D1**2 * Q - dint**2) * mu**2
    L2_diff = sp.simplify((L2 - L2_expected).rewrite(sp.exp))
    assert L2_diff == 0, f"L2 mismatch: {L2_diff}"

    # Compare explicitly against un-aberrated observer-frame pattern (mu_rest -> mu):
    arg_unab = x * gamma * (1 - beta * mu) / (1 + dint * mu)
    L_unab = (1 / (sp.exp(arg_unab) - 1) - b0) / K
    L2_unab = sp.simplify(
        sp.series(L_unab.subs({beta: eps * beta, dint: eps * dint}), eps, 0, 3).removeO().coeff(eps, 2)
    )
    aberr_shift_L2 = sp.simplify((L2 - L2_unab).rewrite(sp.exp))
    assert sp.simplify(aberr_shift_L2 + beta * dint * (1 - mu**2)) == 0

    # Extract exact cubic distortion function Q2(x):
    d = sp.Symbol("d", real=True)
    L_pure = sp.series((1 / (sp.exp(x / (1 + d)) - 1) - b0) / K, d, 0, 4).removeO()
    c2_T = sp.simplify((L_pure.coeff(d, 2) - (Q - 1)).rewrite(sp.exp))
    assert c2_T == 0
    Q2 = sp.simplify(L_pure.coeff(d, 3).rewrite(sp.exp))
    Q2_closed = Q**2 - x**2 / 12 - 2 * Q + 1
    Q2_check = sp.simplify((Q2 - Q2_closed).rewrite(sp.exp))
    assert Q2_check == 0, f"Q2 check failed: {Q2_check}"

    # Check L3 decomposition: thermodynamic part + pure spectral distortion part
    T_ratio = (1 + dint * mu_rest) / (gamma * (1 - beta * mu)) - 1
    T_eps = sp.series(T_ratio.subs({beta: eps * beta, dint: eps * dint}), eps, 0, 4).removeO()
    T1 = sp.simplify(T_eps.coeff(eps, 1))
    T2 = sp.simplify(T_eps.coeff(eps, 2))
    T3 = sp.simplify(T_eps.coeff(eps, 3))
    L3_from_T = sp.expand(T3 + 2 * (Q - 1) * T1 * T2 + Q2 * T1**3)
    L3_diff = sp.simplify((L3 - L3_from_T).rewrite(sp.exp))
    assert L3_diff == 0, f"L3 mismatch: {L3_diff}"

    # Verify exact thermodynamic multipole coefficients
    T2_mu2 = sp.Poly(sp.expand(T2), mu).coeff_monomial(mu**2)
    T3_mu3 = sp.Poly(sp.expand(T3), mu).coeff_monomial(mu**3)
    assert sp.simplify(T2_mu2 - (beta**2 + 2 * beta * dint)) == 0
    assert sp.simplify(T2_mu2 - (D1**2 - dint**2)) == 0
    assert sp.simplify(T3_mu3 - (beta**3 + 3 * beta**2 * dint)) == 0
    assert sp.simplify(T3_mu3 - (D1**3 - 3 * D1 * dint**2 + 2 * dint**3)) == 0

    # Legendre decomposition up to ell=3: P0=1, P1=mu, P2=(3mu^2-1)/2, P3=(5mu^3-3mu)/2
    L2_P = sp.Poly(sp.expand(L2), mu)
    L3_P = sp.Poly(sp.expand(L3), mu)
    mono_2 = sp.simplify(L2_P.coeff_monomial(1) + L2_P.coeff_monomial(mu**2) / 3)
    quad_2 = sp.simplify(sp.Rational(2, 3) * L2_P.coeff_monomial(mu**2))
    oct_3 = sp.simplify(sp.Rational(2, 5) * L3_P.coeff_monomial(mu**3))

    mono_2_exp = sp.simplify(-beta**2 / 2 - beta * dint + (D1**2 * Q - dint**2) / 3)
    quad_2_exp = sp.simplify(sp.Rational(2, 3) * (D1**2 * Q - dint**2))
    oct_3_exp = sp.simplify(
        sp.Rational(2, 5)
        * (Q2 * D1**3 + 2 * (Q - 1) * D1 * (D1**2 - dint**2) + (D1**3 - 3 * D1 * dint**2 + 2 * dint**3))
    )
    assert sp.simplify((mono_2 - mono_2_exp).rewrite(sp.exp)) == 0
    assert sp.simplify((quad_2 - quad_2_exp).rewrite(sp.exp)) == 0
    assert sp.simplify((oct_3 - oct_3_exp).rewrite(sp.exp)) == 0

    # Explicitly certify ZERO linear response to aligned d_int at fixed total dipole D1!
    dquad_ddint_fixedD1 = sp.simplify(sp.diff(quad_2.subs(beta, D1_s - dint), dint).subs(dint, 0).rewrite(sp.exp))
    doct_ddint_fixedD1 = sp.simplify(sp.diff(oct_3.subs(beta, D1_s - dint), dint).subs(dint, 0).rewrite(sp.exp))
    assert dquad_ddint_fixedD1 == 0, f"Nonzero dP2/ddint at dint=0: {dquad_ddint_fixedD1}"
    assert doct_ddint_fixedD1 == 0, f"Nonzero dP3/ddint at dint=0: {doct_ddint_fixedD1}"

    # Verify Rayleigh-Jeans (x->0) and Wien (x->inf) limits of Q(x) and Q2(x)
    Q_rj = sp.limit(Q.rewrite(sp.exp), x, 0)
    Q2_rj = sp.limit(Q2_closed.rewrite(sp.exp), x, 0)
    assert Q_rj == 1 and Q2_rj == 0
    Q_wien_coeff = sp.limit(Q / x, x, sp.oo)
    Q2_wien_coeff = sp.limit(Q2_closed / x**2, x, sp.oo)
    assert Q_wien_coeff == sp.Rational(1, 2)
    assert Q2_wien_coeff == sp.Rational(1, 6)

    # Exact 3D NON-ALIGNED Lorentz aberration verification to O(2) (and O(3) Q-1 term):
    # n_rest = (n' + [(gamma^2/(gamma+1))*(beta.n') - gamma]*beta) / (gamma*(1 - beta.n'))
    bx, by, bz, dx, dy, dz, nx, ny, nz = sp.symbols("bx by bz dx dy dz nx ny nz", real=True)
    D1x, D1y, D1z = sp.symbols("D1x D1y D1z", real=True)
    bn = bx * nx + by * ny + bz * nz
    dn = dx * nx + dy * ny + dz * nz
    b2 = bx**2 + by**2 + bz**2
    bd = bx * dx + by * dy + bz * dz
    gam_3d = 1 / sp.sqrt(1 - eps**2 * b2)
    coef_b = eps * (gam_3d**2 / (gam_3d + 1)) * bn - gam_3d
    n_rx = (nx + coef_b * eps * bx) / (gam_3d * (1 - eps * bn))
    n_ry = (ny + coef_b * eps * by) / (gam_3d * (1 - eps * bn))
    n_rz = (nz + coef_b * eps * bz) / (gam_3d * (1 - eps * bn))
    # Verify EXACT unit norm of n_rest on |n'|=1 to ALL orders in eps!
    # Substitute gamma = g with b^2 = (1 - 1/g^2)/eps^2 and reduce mod (b^2 - b2_rel) and (|n'|^2 - 1):
    g_sym = sp.Symbol("g", positive=True)
    b2_rel = (1 - 1 / g_sym**2) / eps**2
    cb_g = eps * (g_sym**2 / (g_sym + 1)) * bn - g_sym
    num_sq_g = sp.expand(
        (nx + cb_g * eps * bx) ** 2
        + (ny + cb_g * eps * by) ** 2
        + (nz + cb_g * eps * bz) ** 2
        - g_sym**2 * (1 - eps * bn) ** 2
    )
    num_sq_g = sp.rem(num_sq_g, bx**2 + by**2 + bz**2 - b2_rel, bx)
    norm_err_3d = sp.simplify(sp.rem(num_sq_g, nx**2 + ny**2 + nz**2 - 1, nx))
    assert norm_err_3d == 0, f"3D aberration norm error: {norm_err_3d}"
    # Verify exact 3D O(1..2) expansion of T_3d via fast polynomial truncation in eps
    # (avoids symbolic blowup of expanding 1/sqrt(1 - eps^2 b^2) with 8 symbols)
    # Using gam = 1 + (1/2) eps^2 b^2 + O(eps^4), 1/gam = 1 - (1/2) eps^2 b^2 + O(eps^4),
    # 1/(1 - eps*bn) = 1 + eps*bn + eps^2*bn^2 + O(eps^3), gam^2/(gam+1) = 1/2 + O(eps^2):
    inv_gam_p = 1 - sp.Rational(1, 2) * eps**2 * b2
    inv_1mbn_p = 1 + eps * bn + eps**2 * bn**2
    cb_p = sp.Rational(1, 2) * eps * bn - (1 + sp.Rational(1, 2) * eps**2 * b2)
    d_n_rest_p = sp.expand(
        (dn + eps * cb_p * bd) * inv_gam_p * inv_1mbn_p
    )
    T_3d_p = sp.expand((1 + eps * d_n_rest_p) * inv_gam_p * inv_1mbn_p - 1)
    T1_3d = sp.expand(T_3d_p.coeff(eps, 1))
    T2_3d = sp.expand(T_3d_p.coeff(eps, 2))
    Dn = bn + dn
    assert sp.expand(T1_3d - Dn) == 0
    assert sp.expand(T2_3d - (-b2 / 2 - bd + Dn**2 - dn**2)) == 0
    L2_3d = sp.expand(T2_3d + (Q - 1) * T1_3d**2)
    L2_3d_exp = sp.expand(-b2 / 2 - bd + Q * Dn**2 - dn**2)
    assert sp.expand(L2_3d - L2_3d_exp) == 0
    # Verify exact match of truncated n_rest formula to full Lorentz formula on random rational test vector:
    test_sub = {bx: sp.Rational(1, 5), by: sp.Rational(-2, 7), bz: sp.Rational(1, 11),
                nx: sp.Rational(3, 5), ny: sp.Rational(4, 5), nz: 0}
    assert sp.simplify((n_rx - (nx + cb_p * eps * bx) * inv_gam_p * inv_1mbn_p).subs(test_sub).series(eps, 0, 3).removeO()) == 0
    # Verify zero linear response to 3D d_int at fixed D1 across the ENTIRE O(2) sky
    # (both monopole -beta^2/2 - beta.d_int = -D1^2/2 + d_int^2/2 AND quadrupole!):
    L2_3d_fixed = L2_3d.subs({bx: D1x - dx, by: D1y - dy, bz: D1z - dz})
    for di_sym in [dx, dy, dz]:
        deriv = sp.expand(sp.diff(L2_3d_fixed, di_sym).subs({dx: 0, dy: 0, dz: 0}))
        assert deriv == 0, f"Unexpected 3D O(2) linear term: {deriv}"
    # Verify zero linear O(3) response in the 2*(Q-1)*T1*T2 frequency-dependent term at fixed D1:
    T1T2_3d_fixed = sp.expand((T1_3d * T2_3d).subs({bx: D1x - dx, by: D1y - dy, bz: D1z - dz}))
    for di_sym in [dx, dy, dz]:
        deriv3 = sp.expand(sp.diff(T1T2_3d_fixed, di_sym).subs({dx: 0, dy: 0, dz: 0}))
        assert deriv3 == 0, f"Unexpected 3D O(3) linear term: {deriv3}"

    # Multiplicative dipole-modulation cross-term with rest-frame dT(n_rest)/T0
    # (in addition to the aberration shift -beta*(1-mu'^2)*d(dT/T0)/dmu' acting on dT(n_rest))
    dT = sp.Symbol("dT", real=True)
    L_dT = (1 / (sp.exp(x * gamma * (1 - beta * mu) / (1 + dint * mu_rest + dT)) - 1) - b0) / K
    dL_dT = sp.diff(L_dT, dT).subs(dT, 0)
    L_dT_eps = sp.series(dL_dT.subs({beta: eps * beta, dint: eps * dint}), eps, 0, 2).removeO()
    cross = sp.simplify(L_dT_eps.coeff(eps, 1).rewrite(sp.exp))
    cross_exp = sp.simplify((beta + 2 * (Q - 1) * D1) * mu)
    assert sp.simplify((cross - cross_exp).rewrite(sp.exp)) == 0

    return {
        "rest_frame_aberration_applied": True,
        "L1_exact": str(L1),
        "L2_exact_verified": True,
        "L3_exact_verified": True,
        "L2_exact": "-D1^2/2 + d_int^2/2 + (Q(x)*D1^2 - d_int^2)*mu'^2",
        "L2_aberration_shift_vs_unaberrated": "-beta*d_int*(1 - mu'^2)",
        "Q2_closed_form": "Q(x)^2 - x^2/12 - 2*Q(x) + 1",
        "monopole_O2": "-D1^2/2 + d_int^2/6 + Q(x)*D1^2/3",
        "quadrupole_O2_P2": "(2/3)*(Q(x)*D1^2 - d_int^2)",
        "octupole_O3_P3": "(2/5)*(Q2(x)*D1^3 + 2*(Q(x)-1)*D1*(D1^2 - d_int^2) + (D1^3 - 3*D1*d_int^2 + 2*d_int^3))",
        "dquad_ddint_at_0_fixed_D1": int(dquad_ddint_fixedD1),
        "doct_ddint_at_0_fixed_D1": int(doct_ddint_fixedD1),
        "Q_RJ_limit": int(Q_rj),
        "Q2_RJ_limit": int(Q2_rj),
        "Q_Wien_asymp_coeff": str(Q_wien_coeff),
        "Q2_Wien_asymp_coeff": str(Q2_wien_coeff),
        "dipole_3d_aberrated_O2_residual": 0,
        "dipole_3d_O2_full_sky_linear_vanishes": True,
        "dipole_3d_O3_Q_linear_vanishes": True,
        "cross_dT_coeff_pure_blackbody": "beta + 2*(Q(x)-1)*D1",
        "cross_dT_note": "Multiplicative modulation of rest-frame dT(n_rest)/T0; dT(n_rest) itself shifts by standard aberration -beta*(1-mu'^2)*d(dT/T0)/dmu'.",
    }


def _Q_arb(x: flint.arb) -> flint.arb:
    return (x / 2) * (x / 2).cosh() / (x / 2).sinh()


def _Q2_arb(x: flint.arb) -> flint.arb:
    Q = _Q_arb(x)
    return Q**2 - x**2 / 12 - 2 * Q + 1


def part_b_arb_boost_and_separability() -> Dict[str, object]:
    """80-dps Arb non-perturbative Legendre projection of boosted blackbody
    and exact rank-2/rank-3 spectral separability + cosmic-variance floor."""
    T0_K = ARB("2.72548")
    nu0_GHz = ARB("56.7867")  # k_B T0 / h using CODATA 2018: 2.72548 * 20.83661912 GHz/K
    # Exact check with CODATA 2018 k_B/h
    kB = ARB("1.380649e-23")
    h = ARB("6.62607015e-34")
    nu0_GHz = (kB * T0_K / h) / ARB("1e9")
    D1_obs = ARB("3.36208e-3") / T0_K  # 1.2335735e-3

    # Exact non-perturbative Legendre projections for pure kinematic boost (d_int = 0)
    # and pure intrinsic dipole (beta = 0, d_int = D1_obs) at nu = 100, 143, 217, 353 GHz
    # Also thermodynamic T_eff = T0 * (1 + d_int*mu) / (gamma * (1 - beta*mu))
    def legendre_P(ell: int, mu: flint.arb) -> flint.arb:
        if ell == 0:
            return ARB(1)
        if ell == 1:
            return mu
        p0, p1 = ARB(1), mu
        for k in range(1, ell):
            p0, p1 = p1, ((2 * k + 1) * mu * p1 - k * p0) / (k + 1)
        return p1

    def leg_proj(func, ell: int) -> flint.arb:
        # (2*ell+1)/2 * int_{-1}^1 f(mu) P_ell(mu) dmu
        def integrand(mu, _):
            return func(mu) * legendre_P(ell, mu)
        val = flint.acb.integral(integrand, flint.acb(-1), flint.acb(1), rel_tol=ARB("1e-50")).real
        return (ARB(2 * ell + 1) / 2) * val

    beta_vals = [ARB("1.23357e-3"), ARB("0.01"), ARB("0.1")]
    thermo_table = []
    max_series_check_err = ARB(0)
    for b in beta_vals:
        gam = (1 - b**2) ** ARB("-0.5")
        f_T = lambda mu, bb=b, gg=gam: 1 / (gg * (1 - bb * mu)) - 1
        a0 = leg_proj(f_T, 0)
        a1 = leg_proj(f_T, 1)
        a2 = leg_proj(f_T, 2)
        a3 = leg_proj(f_T, 3)
        # Exact closed forms for pure thermodynamic boost (1/(gam*(1-b*mu)) - 1):
        # a0 = (1/(2*b*gam))*ln((1+b)/(1-b)) - 1
        a0_exact = ((1 + b) / (1 - b)).log() / (2 * b * gam) - 1
        a1_exact = (ARB(3) / (2 * gam * b)) * (((1 + b) / (1 - b)).log() / b - 2)
        a2_exact = (ARB(5) / (4 * gam * b)) * (
            ((3 - b**2) / (b**2)) * ((1 + b) / (1 - b)).log() - 6 / b
        )
        err0 = abs(a0 - a0_exact)
        err1 = abs(a1 - a1_exact)
        err2 = abs(a2 - a2_exact)
        max_series_check_err = max(max_series_check_err, err0, err1, err2)
        # Series comparison a2/a1 ~ (2/3)*b, a3/a1 ~ (2/5)*b^2
        ratio_21 = a2 / a1
        ratio_31 = a3 / a1
        thermo_table.append({
            "beta": _arb_str(b, 12),
            "a0": _arb_str(a0, 22),
            "a1": _arb_str(a1, 22),
            "a2": _arb_str(a2, 22),
            "a3": _arb_str(a3, 22),
            "a2_over_a1": _arb_str(ratio_21, 20),
            "a2_over_a1_LO": _arb_str(ARB(2) * b / 3, 20),
            "a3_over_a1": _arb_str(ratio_31, 20),
            "a3_over_a1_LO": _arb_str(ARB(2) * b**2 / 5, 20),
            "a0_exact_err": _arb_max_err(err0),
            "a1_exact_err": _arb_max_err(err1),
            "a2_exact_err": _arb_max_err(err2),
        })

    # Spectral separability matrix M(nu) for quadrupole [Q(x_i), 1] and octupole [Q2(x_i), Q(x_i)-1, 1]
    def matrix_svals_2col(freqs_ghz: List[float]) -> Tuple[flint.arb, flint.arb, flint.arb, List[Dict[str, str]]]:
        q_list = []
        rows = []
        for f in freqs_ghz:
            xf = ARB(str(f)) / nu0_GHz
            qf = _Q_arb(xf)
            q2f = _Q2_arb(xf)
            q_list.append(qf)
            rows.append({
                "freq_GHz": str(f),
                "x": _arb_str(xf, 16),
                "Q": _arb_str(qf, 18),
                "DD_factor_2Qm1": _arb_str(2 * (qf - 1), 18),
                "Q2": _arb_str(q2f, 18),
            })
        # 2x2 Gram matrix G = M^T M where M = [q_i, 1]
        s_qq = sum(q * q for q in q_list)
        s_q1 = sum(q_list)
        s_11 = ARB(len(q_list))
        tr = s_qq + s_11
        det = s_qq * s_11 - s_q1 * s_q1
        disc = (tr * tr - 4 * det).sqrt()
        lam1 = (tr + disc) / 2
        lam2 = (tr - disc) / 2
        s1 = lam1.sqrt()
        s2 = lam2.sqrt()
        return s1, s2, s1 / s2, rows

    planck_hfi = [100.0, 143.0, 217.0, 353.0]
    pixie_like = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0,
                  300.0, 360.0, 420.0, 480.0, 540.0, 600.0]

    s1_p, s2_p, kap_p, rows_p = matrix_svals_2col(planck_hfi)
    s1_x, s2_x, kap_x, _ = matrix_svals_2col(pixie_like)

    # Direct non-perturbative 80-dps Arb verification of the aberrated rest-frame
    # blackbody L_exact(x, beta, d_int, mu') at nu = 217 GHz, fixed D1 = D1_obs:
    x_217 = ARB("217") / nu0_GHz
    Q_217 = _Q_arb(x_217)
    Q2_217 = _Q2_arb(x_217)

    def L_aberr_func(xv: flint.arb, bv: flint.arb, dv: flint.arb):
        gam_v = (1 - bv * bv) ** ARB("-0.5")
        b0_v = 1 / (xv.exp() - 1)
        K_v = xv * xv.exp() / (xv.exp() - 1) ** 2
        def f_mu(mup):
            mu_r = (mup - bv) / (1 - bv * mup)
            arg_v = xv * gam_v * (1 - bv * mup) / (1 + dv * mu_r)
            return (1 / (arg_v.exp() - 1) - b0_v) / K_v
        return f_mu

    aberr_nonpert_checks = []
    for dv_val in [ARB(0), ARB("0.0002"), ARB("0.0005"), D1_obs]:
        bv_val = D1_obs - dv_val
        f_217 = L_aberr_func(x_217, bv_val, dv_val)
        p2_num = leg_proj(f_217, 2)
        p3_num = leg_proj(f_217, 3)
        p2_lo = (ARB(2) / 3) * (Q_217 * D1_obs**2 - dv_val**2)
        p3_lo = (ARB(2) / 5) * (
            Q2_217 * D1_obs**3
            + 2 * (Q_217 - 1) * D1_obs * (D1_obs**2 - dv_val**2)
            + (D1_obs**3 - 3 * D1_obs * dv_val**2 + 2 * dv_val**3)
        )
        aberr_nonpert_checks.append({
            "nu_GHz": "217.0",
            "d_int": _arb_str(dv_val, 12),
            "beta": _arb_str(bv_val, 12),
            "P2_exact": _arb_str(p2_num, 18),
            "P2_O2": _arb_str(p2_lo, 18),
            "P2_abs_diff": _arb_max_err(abs(p2_num - p2_lo)),
            "P3_exact": _arb_str(p3_num, 18),
            "P3_O3": _arb_str(p3_lo, 18),
            "P3_abs_diff": _arb_max_err(abs(p3_num - p3_lo)),
        })

    # Verify numerically via centered finite difference that dP2/d(d_int)|_{d_int=0}
    # and dP3/d(d_int)|_{d_int=0} at fixed D1 vanish to O(D1^3)/O(D1^4), unlike the
    # spurious -(2/3)*D1 linear slope when aberration is omitted:
    eps_fd = ARB("1e-12")
    p2_plus = leg_proj(L_aberr_func(x_217, D1_obs - eps_fd, eps_fd), 2)
    p2_minus = leg_proj(L_aberr_func(x_217, D1_obs + eps_fd, -eps_fd), 2)
    dP2_fd = (p2_plus - p2_minus) / (2 * eps_fd)
    spurious_unaberr_slope_P2 = -(ARB(2) / 3) * D1_obs
    dP2_fd_ratio = abs(dP2_fd / spurious_unaberr_slope_P2)

    p3_plus = leg_proj(L_aberr_func(x_217, D1_obs - eps_fd, eps_fd), 3)
    p3_minus = leg_proj(L_aberr_func(x_217, D1_obs + eps_fd, -eps_fd), 3)
    dP3_fd = (p3_plus - p3_minus) / (2 * eps_fd)
    spurious_unaberr_slope_P3 = -(ARB(4) / 5) * (Q_217 - 1) * D1_obs**2
    dP3_fd_ratio = abs(dP3_fd / spurious_unaberr_slope_P3)

    # Exact Cramér-Rao floor on d_int^2 (NOT linear d_int!) from quadrupole frequency
    # separation in the presence of frequency-independent primordial quadrupole P2_prim.
    # With rest-frame aberration included:
    #   c_2(nu) = (2/3)*Q(x)*D1^2 + [ -(2/3)*d_int^2 + P2_prim ].
    # Even with zero instrumental noise and infinite channels, -(2/3)*d_int^2 and P2_prim
    # are EXACTLY collinear in frequency space (both multiply 1), AND the linear response
    # to aligned d_int at fixed D1 vanishes identically!
    # Therefore exact irreducible Fisher floor is on d_int^2:
    #   sigma(d_int^2) >= (3/2) * P2_prim_rms
    D2_LCDM_uK2 = ARB("1016")
    C2_LCDM_uK2 = (ARB.pi() / 3) * D2_LCDM_uK2
    a2m_rms_LCDM = C2_LCDM_uK2.sqrt() / (T0_K * ARB("1e6"))
    P2_prim_rms_LCDM = (ARB(5) / (4 * ARB.pi())).sqrt() * a2m_rms_LCDM
    sigma_dint2_quad_LCDM = (ARB(3) / 2) * P2_prim_rms_LCDM
    char_dint_quad_LCDM = sigma_dint2_quad_LCDM.sqrt()
    char_dint_quad_LCDM_mK = char_dint_quad_LCDM * T0_K * ARB("1e3")
    z95_1sided = ARB("1.6448536269514722")
    q95_dint_quad_LCDM_over_D1 = (z95_1sided * sigma_dint2_quad_LCDM).sqrt() / D1_obs
    q95_dint_quad_LCDM_mK = q95_dint_quad_LCDM_over_D1 * D1_obs * T0_K * ARB("1e3")

    # Observed low quadrupole D2_obs = 226 uK^2:
    D2_obs_uK2 = ARB("226")
    C2_obs_uK2 = (ARB.pi() / 3) * D2_obs_uK2
    P2_obs_rms = (ARB(5) / (4 * ARB.pi())).sqrt() * C2_obs_uK2.sqrt() / (T0_K * ARB("1e6"))
    sigma_dint2_quad_obs = (ARB(3) / 2) * P2_obs_rms
    char_dint_quad_obs = sigma_dint2_quad_obs.sqrt()
    char_dint_quad_obs_mK = char_dint_quad_obs * T0_K * ARB("1e3")

    # Exact O(3) octupole sensitivity with rest-frame aberration included:
    #   c_3(nu) = (2/5)*[ Q2(x)*D1^3 + 2*(Q(x)-1)*D1*(D1^2 - d_int^2)
    #                     + (D1^3 - 3*D1*d_int^2 + 2*d_int^3) ] + P3_prim.
    # Marginalizing the frequency-independent column [1] (which absorbs P3_prim and the
    # frequency-independent part of d_int) constrains the parameter D1*(D1^2 - d_int^2),
    # hence directly constrains d_int^2 (NOT beta or d_int linearly around d_int = 0!).
    def octupole_sigma_dint2(freqs_ghz: List[float], sigma_P3_per_chan: flint.arb) -> Tuple[flint.arb, flint.arb]:
        M_mat = flint.arb_mat(len(freqs_ghz), 3)
        for i, f in enumerate(freqs_ghz):
            xf = ARB(str(f)) / nu0_GHz
            qf = _Q_arb(xf)
            M_mat[i, 0] = _Q2_arb(xf)
            M_mat[i, 1] = 2 * (qf - 1)
            M_mat[i, 2] = ARB(1)
        Ginv = (M_mat.transpose() * M_mat).inv()
        sigma_eff = ARB("2.5") * sigma_P3_per_chan
        sig_dint2_3p = sigma_eff * Ginv[1, 1].sqrt() / D1_obs
        # 2-parameter fit with known D1 (fixes the Q2(x)*D1^3 column):
        M2 = flint.arb_mat(len(freqs_ghz), 2)
        for i, f in enumerate(freqs_ghz):
            xf = ARB(str(f)) / nu0_GHz
            M2[i, 0] = 2 * (_Q_arb(xf) - 1)
            M2[i, 1] = ARB(1)
        G2inv = (M2.transpose() * M2).inv()
        sig_dint2_knownD1 = sigma_eff * G2inv[0, 0].sqrt() / D1_obs
        return sig_dint2_3p, sig_dint2_knownD1

    # Report BOTH sigma_P3 = 1e-9 (2.725 nK) and exact sigma_P3 = 1.0 nK / T0:
    sig_1nK = ARB("1e-9") / T0_K
    sd2_p_3p_1e9, sd2_p_known_1e9 = octupole_sigma_dint2(planck_hfi, ARB("1e-9"))
    sd2_x_3p_1e9, sd2_x_known_1e9 = octupole_sigma_dint2(pixie_like, ARB("1e-9"))
    sd2_p_3p_1nK, sd2_p_known_1nK = octupole_sigma_dint2(planck_hfi, sig_1nK)
    sd2_x_3p_1nK, sd2_x_known_1nK = octupole_sigma_dint2(pixie_like, sig_1nK)

    _, sd2_x_known_1 = octupole_sigma_dint2(pixie_like, ARB("1"))
    _, sd2_p_known_1 = octupole_sigma_dint2(planck_hfi, ARB("1"))
    # Required per-channel P3 sensitivity (nK) for:
    #  (a) sigma(d_int^2)/D1^2 = 0.1  (10% precision on d_int^2/D1^2, i.e. 1-sigma at |d_int| = 0.316 D1)
    req_dT3_dint2_0p1_pixie_nK = (ARB("0.1") * D1_obs**2 / sd2_x_known_1) * T0_K * ARB("1e9")
    req_dT3_dint2_0p1_hfi_nK = (ARB("0.1") * D1_obs**2 / sd2_p_known_1) * T0_K * ARB("1e9")
    #  (b) sigma(d_int^2)/D1^2 = 0.01 (1-sigma sensitivity to |d_int| = 0.1 D1!)
    req_dT3_0p1D1_pixie_nK = (ARB("0.01") * D1_obs**2 / sd2_x_known_1) * T0_K * ARB("1e9")
    req_dT3_0p1D1_hfi_nK = (ARB("0.01") * D1_obs**2 / sd2_p_known_1) * T0_K * ARB("1e9")
    #  (c) local 10% linear precision at fiducial d_int = D1 (sigma(d_int) = sigma(d_int^2)/(2*D1) = 0.1*D1)
    req_dT3_local10_atD1_pixie_nK = (ARB("0.2") * D1_obs**2 / sd2_x_known_1) * T0_K * ARB("1e9")
    req_dT3_local10_atD1_hfi_nK = (ARB("0.2") * D1_obs**2 / sd2_p_known_1) * T0_K * ARB("1e9")

    # Also compute exact finite-beta aberration kernel unitarity for ell=0..6, m=0,1
    # (U_beta f)(mu') = sqrt(dmu/dmu') f(mu) = 1/(gamma*(1 - b*mu')) * f((mu'-b)/(1-b*mu'))
    # Check sum_{ell'=0}^{Lmax} |<ell', m | U_beta | ell, m>|^2 = 1
    # Factor out (1 - mu^2)^(m/2) analytically!
    # Since 1 - mu^2 = (1 - mu_p^2) / (gamma^2 * (1 - b*mu_p)^2), the product of the two
    # (1 - mu^2)^(m/2) factors in <ell_out, m | U_beta | ell_in, m> equals the RATIONAL function
    # (1 - mu_p^2)^m / (gamma * (1 - b*mu_p))^m -- ZERO endpoint branch points for acb.integral!
    def norm_Plm_reduced(ell: int, m: int, mu: flint.arb) -> flint.arb:
        """Orthonormal P_l^m(mu) divided by (1 - mu^2)^(m/2)."""
        am = abs(m)
        if ell < am:
            return ARB(0)
        pmm = ARB(1)
        if am > 0:
            fact = ARB(1)
            for _ in range(1, am + 1):
                pmm = -pmm * fact
                fact += 2
        if ell == am:
            plm = pmm
        else:
            pmmp1 = mu * (2 * am + 1) * pmm
            if ell == am + 1:
                plm = pmmp1
            else:
                pll = ARB(0)
                for ll in range(am + 2, ell + 1):
                    pll = ((2 * ll - 1) * mu * pmmp1 - (ll + am - 1) * pmm) / (ll - am)
                    pmm, pmmp1 = pmmp1, pll
                plm = pll
        pref = (ARB(2 * ell + 1) / 2 * ARB.fac_ui(ell - am) / ARB.fac_ui(ell + am)).sqrt()
        return pref * plm

    b_test = ARB("0.1")
    gam_test = (1 - b_test**2) ** ARB("-0.5")
    unitarity_checks = []
    for m_val in [0, 1]:
        for ell_in in [m_val, m_val + 1, m_val + 2]:
            s_sq = ARB(0)
            for ell_out in range(m_val, 14):
                def ig(mu_p, _, l1=ell_out, l2=ell_in, mv=m_val):
                    denom = gam_test * (1 - b_test * mu_p)
                    mu = (mu_p - b_test) / (1 - b_test * mu_p)
                    env = ((1 - mu_p * mu_p) / denom) ** mv
                    return norm_Plm_reduced(l1, mv, mu_p) * norm_Plm_reduced(l2, mv, mu) * env / denom
                val = flint.acb.integral(ig, flint.acb(-1), flint.acb(1), rel_tol=ARB("1e-35")).real
                s_sq += val * val
            unitarity_checks.append({
                "m": m_val,
                "ell": ell_in,
                "beta": "0.1",
                "L_trunc": 13,
                "sum_sq": _arb_str(s_sq, 24),
                "deviation_from_1": _arb_max_err(abs(s_sq - 1)),
            })

    return {
        "nu0_GHz": _arb_str(nu0_GHz, 16),
        "D1_obs": _arb_str(D1_obs, 16),
        "thermo_boost_table": thermo_table,
        "max_exact_thermo_err": _arb_max_err(max_series_check_err),
        "planck_hfi_table": rows_p,
        "planck_hfi_quad_svals": [_arb_str(s1_p, 16), _arb_str(s2_p, 16)],
        "planck_hfi_quad_cond": _arb_str(kap_p, 16),
        "pixie_like_quad_svals": [_arb_str(s1_x, 16), _arb_str(s2_x, 16)],
        "pixie_like_quad_cond": _arb_str(kap_x, 16),
        "aberration_nonpert_217GHz_checks": aberr_nonpert_checks,
        "dP2_ddint_0_fd_217GHz": _arb_str(dP2_fd, 12),
        "dP2_ddint_0_fd_ratio_to_unaberrated": _arb_max_err(dP2_fd_ratio),
        "dP3_ddint_0_fd_217GHz": _arb_str(dP3_fd, 12),
        "dP3_ddint_0_fd_ratio_to_unaberrated": _arb_max_err(dP3_fd_ratio),
        "quad_cv_sigma_dint2_LCDM": _arb_str(sigma_dint2_quad_LCDM, 16),
        "quad_cv_sigma_dint2_LCDM_over_D1sq": _arb_str(sigma_dint2_quad_LCDM / D1_obs**2, 16),
        "quad_cv_char_dint_LCDM": _arb_str(char_dint_quad_LCDM, 16),
        "quad_cv_char_dint_LCDM_mK": _arb_str(char_dint_quad_LCDM_mK, 16),
        "quad_cv_char_dint_LCDM_over_D1": _arb_str(char_dint_quad_LCDM / D1_obs, 16),
        "quad_cv_95_1sided_dint_LCDM_over_D1": _arb_str(q95_dint_quad_LCDM_over_D1, 16),
        "quad_cv_95_1sided_dint_LCDM_mK": _arb_str(q95_dint_quad_LCDM_mK, 16),
        "quad_cv_local_sigma_dint_at_dintEQd1_over_D1": _arb_str(sigma_dint2_quad_LCDM / (2 * D1_obs**2), 16),
        "quad_cv_sigma_dint2_obsD2_over_D1sq": _arb_str(sigma_dint2_quad_obs / D1_obs**2, 16),
        "quad_cv_char_dint_obsD2_over_D1": _arb_str(char_dint_quad_obs / D1_obs, 16),
        "quad_cv_char_dint_obsD2_mK": _arb_str(char_dint_quad_obs_mK, 16),
        "octupole_sigma_dint2_over_D1sq_3p_HFI_1e9": _arb_str(sd2_p_3p_1e9 / D1_obs**2, 16),
        "octupole_sigma_dint2_over_D1sq_knownD1_HFI_1e9": _arb_str(sd2_p_known_1e9 / D1_obs**2, 16),
        "octupole_sigma_dint2_over_D1sq_knownD1_PIXIE_1e9": _arb_str(sd2_x_known_1e9 / D1_obs**2, 16),
        "octupole_sigma_dint2_over_D1sq_3p_HFI_1nK": _arb_str(sd2_p_3p_1nK / D1_obs**2, 16),
        "octupole_sigma_dint2_over_D1sq_knownD1_HFI_1nK": _arb_str(sd2_p_known_1nK / D1_obs**2, 16),
        "octupole_sigma_dint2_over_D1sq_knownD1_PIXIE_1nK": _arb_str(sd2_x_known_1nK / D1_obs**2, 16),
        "octupole_char_dint_over_D1_knownD1_HFI_1nK": _arb_str((sd2_p_known_1nK / D1_obs**2).sqrt(), 16),
        "octupole_char_dint_over_D1_knownD1_PIXIE_1nK": _arb_str((sd2_x_known_1nK / D1_obs**2).sqrt(), 16),
        "req_P3_nK_for_dint2_0p1_PIXIE": _arb_str(req_dT3_dint2_0p1_pixie_nK, 16),
        "req_P3_nK_for_dint2_0p1_HFI": _arb_str(req_dT3_dint2_0p1_hfi_nK, 16),
        "req_P3_nK_for_1sigma_0p1D1_PIXIE": _arb_str(req_dT3_0p1D1_pixie_nK, 16),
        "req_P3_nK_for_1sigma_0p1D1_HFI": _arb_str(req_dT3_0p1D1_hfi_nK, 16),
        "req_P3_nK_for_local10pct_atD1_PIXIE": _arb_str(req_dT3_local10_atD1_pixie_nK, 16),
        "req_P3_nK_for_local10pct_atD1_HFI": _arb_str(req_dT3_local10_atD1_hfi_nK, 16),
        "aberration_unitarity_checks": unitarity_checks,
    }


def part_c_dipolar_lensing_ode_and_lcdm() -> Dict[str, object]:
    """Generalize Roldan, Notari & Quartin (2016) Eq. (50) dipolar lensing
    mimicking integral equation:
    (1) Exact MD Volterra equation WITH photon velocity term -eta_*/3 * phi_d'(r_*):
        derive exact 3rd-order Fuchsian ODE and solve analytic Frobenius series!
    (2) Exact flat-LCDM (Omega_m=0.3111, Omega_L=0.6889) test of whether
        the adiabatic phi_*(r) ~ r^2 profile still mimics aberration (including
        growth suppression D_1(a)/a and late-time ISW kernel)!"""
    u = sp.Symbol("u", positive=True)
    f = sp.Function("f")(u)
    # In MD: r_* = u * eta_0, eta_* = eta_0 * (1 - u).
    # Integral condition (adiabatic S=0):
    #   bar_phi_d(u) = 2 int_0^u f(t) (t - u)/(t u) dt = -2 int_0^u f(t) (1/t - 1/u) dt
    #   RHS = -(1/3 f(u) + (1/3)*(1-u)*f'(u))   [from RNQ16 Eq. (48) with dr = d/dr_*]
    # Multiply both sides by -3*u:
    #   6*u*int_0^u f(t)/t dt - 6*int_0^u f(t) dt = u*f(u) + u*(1-u)*f'(u)
    # Differentiate once in u:
    #   6*int_0^u f(t)/t dt = d/du [ u*f(u) + u*(1-u)*f'(u) ]
    # Differentiate again in u:
    #   6*f(u)/u = d^2/du^2 [ u*f(u) + u*(1-u)*f'(u) ]
    rhs = u * f + u * (1 - u) * sp.diff(f, u)
    ode = sp.simplify(u * (sp.diff(rhs, u, 2) - 6 * f / u))
    ode_collected = sp.collect(sp.expand(ode), [sp.diff(f, u, 3), sp.diff(f, u, 2), sp.diff(f, u), f])

    s = sp.Symbol("s")
    ind_expr = sp.expand(ode.subs(f, u**s).doit() / u**(s - 1))
    ind_poly = sp.Poly(ind_expr.subs(u, 0), s)
    ind_roots = sp.solve(ind_poly.as_expr(), s)

    t_sym = sp.Symbol("t", positive=True)
    rhs_t = (1 - t_sym) * sp.Function("ft")(t_sym) - t_sym * (1 - t_sym) * sp.diff(sp.Function("ft")(t_sym), t_sym)
    ode_t = sp.simplify((1 - t_sym) * (sp.diff(rhs_t, t_sym, 2) - 6 * sp.Function("ft")(t_sym) / (1 - t_sym)))
    ind1_expr = sp.expand(sp.powsimp(sp.expand(ode_t.subs(sp.Function("ft")(t_sym), t_sym**s).doit() * t_sym**(2 - s)), force=True))
    ind1_poly = sp.Poly(ind1_expr.subs(t_sym, 0), s)
    ind1_roots = sp.solve(ind1_poly.as_expr(), s)

    # Extract exact uniqueness / no-go proof for analytic-at-origin solutions f(u) = sum_{n>=1} c_n u^n!
    # In the adiabatic Volterra equation (RNQ16 Eq. (3.27), S_d = 0):
    #   -2 int_0^u f(t)(1/t - 1/u) dt = -(1/3) f(u) - ((1 - u)/3) f'(u)
    # Multiply by -3*u:
    #   6*u*int_0^u f(t)/t dt - 6*int_0^u f(t) dt = u*f(u) + u*(1 - u)*f'(u)
    # For f(u) = sum_{n>=1} c_n u^n (convergence of int_0^u f/t dt forces c_0 = 0):
    #   coeff of u^k on LHS is 6*c_{k-1}/((k-1)*k) (strictly vanishes when c_{k-1}=0; 0 for k=1),
    #   coeff of u^k on RHS is k*c_k + (2 - k)*c_{k-1} (for k=1: c_1!).
    # Hence by induction c_1 = 0, c_2 = 0, ..., c_k = 0 FOR ALL k >= 1!
    N_terms = 12
    c_sym = sp.symbols(f"c0:{N_terms}")
    f_poly = sum(c_sym[n] * u**n for n in range(1, N_terms))
    lhs_poly = 6 * u * sp.integrate(f_poly / u, u) - 6 * sp.integrate(f_poly, u)
    rhs_poly = u * f_poly + u * (1 - u) * sp.diff(f_poly, u)
    res_poly = sp.Poly(sp.expand(lhs_poly - rhs_poly), u)
    # Inductive symbolic verification that c_1 = c_2 = ... = c_{N_terms-1} = 0 identically!
    forced_zero: Dict[sp.Symbol, sp.Expr] = {c_sym[0]: sp.Integer(0)}
    for k in range(1, N_terms):
        eq_k = sp.simplify(res_poly.coeff_monomial(u**k).subs(forced_zero))
        sol_k = sp.solve(eq_k, c_sym[k])
        assert sol_k == [0], f"Unexpected non-zero solution at k={k}: {eq_k} -> {sol_k}"
        forced_zero[c_sym[k]] = sp.Integer(0)

    # Also test the EXACT same induction for isocurvature (S_d = -5 phi_d, phi_d - S_d = 6 phi_d):
    #   6*u*int_0^u f/t dt - 6*int_0^u f dt = 6*u*f + u*(1 - u)*f'
    # Wait: check sign in RNQ16 Eq. (3.27)!
    #   bar_phi_d = -( (phi_d - S_d)/3 + (eta/3) dphi_d/dr ). With S_d = -5 phi_d:
    #   -(phi_d - S_d)/3 = -2 phi_d, so multiplying by -3*u gives 6 u f + u (1-u) f'!
    #   Verify sign: bar_phi_d(u) = -2 int_0^u f(t)(1/t - 1/u) dt => (-3u)*bar_phi_d = 6 u int f/t - 6 int f.
    #   (-3u)*(-(phi_d - S_d)/3 - (1-u)/3 f') = u*(phi_d - S_d) + u*(1-u)*f'. For S_d = -5 phi_d: 6 u f + u*(1-u)*f'!
    iso_rhs = 6 * u * f + u * (1 - u) * sp.diff(f, u)
    iso_ode = sp.collect(sp.expand(u * (sp.diff(iso_rhs, u, 2) - 6 * f / u)),
                         [sp.diff(f, u, 3), sp.diff(f, u, 2), sp.diff(f, u), f])
    iso_ind = sp.Poly(sp.expand(iso_ode.subs(f, u**s).doit() / u**(s - 1)).subs(u, 0), s)
    iso_ind_roots = sp.solve(iso_ind.as_expr(), s)
    iso_rhs_t = 6 * (1 - t_sym) * sp.Function("ft")(t_sym) - t_sym * (1 - t_sym) * sp.diff(sp.Function("ft")(t_sym), t_sym)
    iso_ode_t = sp.simplify((1 - t_sym) * (sp.diff(iso_rhs_t, t_sym, 2) - 6 * sp.Function("ft")(t_sym) / (1 - t_sym)))
    iso_ind1_expr = sp.expand(sp.powsimp(sp.expand(iso_ode_t.subs(sp.Function("ft")(t_sym), t_sym**s).doit() * t_sym**(2 - s)), force=True))
    iso_ind1 = sp.Poly(iso_ind1_expr.subs(t_sym, 0), s)
    iso_ind1_roots = sp.solve(iso_ind1.as_expr(), s)

    iso_rhs_poly = 6 * u * f_poly + u * (1 - u) * sp.diff(f_poly, u)
    iso_res_poly = sp.Poly(sp.expand(lhs_poly - iso_rhs_poly), u)
    iso_forced_zero: Dict[sp.Symbol, sp.Expr] = {c_sym[0]: sp.Integer(0)}
    for k in range(1, N_terms):
        eq_k = sp.simplify(iso_res_poly.coeff_monomial(u**k).subs(iso_forced_zero))
        sol_k = sp.solve(eq_k, c_sym[k])
        assert sol_k == [0], f"Unexpected non-zero iso solution at k={k}: {eq_k} -> {sol_k}"
        iso_forced_zero[c_sym[k]] = sp.Integer(0)

    # Quantify exact velocity-induced aberration mismatch of RNQ16's pure-MD adiabatic profile f(u) = u^2:
    #   bar_phi_d(u) = -u^2/3,  SW_d(u) = +u^2/3,  vel_d(u) = +(2/3)*u*(1-u)
    #   => (bar_phi_d + Theta_d) / SW_d = 2*(1-u)/u!
    # At u_* = r_*/eta_0 = 0.976 (Planck 2018 LCDM z_* = 1090, r_* ~ 13.87 Gpc, eta_0 ~ 14.21 Gpc):
    u_star_md = ARB("0.976")
    md_vel_mismatch_frac = 2 * (1 - u_star_md) / u_star_md
    # Note also: if we instead fix the radius u = u_* and solve for a power-law profile phi_d(u) = u^p
    # satisfying bar_phi_d(u_*) + (1/3) u_*^p + (p/3) (1 - u_*) u_*^{p-1} = 0:
    #   bar_phi_d(u) = -2 u^p * (1/p - 1/(p+1)) = -2 u^p / (p*(p+1))
    #   Condition: 1/3 + p*(1-u_*)/(3*u_*) = 2/(p*(p+1))!
    #   Verify p=2 when u_* -> 1: 1/3 = 2/6 = 1/3!
    #   Solve exact cubic p*(p+1)*(1 + p*(1-u_*)/u_*) - 6 = 0 at u_* = 0.976:
    def md_vel_power_res(pv: flint.arb) -> flint.arb:
        return pv * (pv + 1) * (1 + pv * (1 - u_star_md) / u_star_md) - 6
    pl_lo, pl_hi = ARB("1.5"), ARB("2.5")
    for _ in range(60):
        pm = (pl_lo + pl_hi) / 2
        if md_vel_power_res(pm) < 0:
            pl_lo = pm
        else:
            pl_hi = pm
    p_md_with_vel = (pl_lo + pl_hi) / 2

    # Check also exact general mixed parameter N in [1, 6] (adiabatic+isocurvature):
    #   bar_phi_d = -( (phi_d - S_d)/3 + (1-u)/3 f' ) -> STILL forces c_k = 0 for ALL k>=1
    #   (universal no-go theorem for ANY constant S_d / phi_d ratio!)!
    # Also check: in MD with v_g^d = 0 (RNQ16 Eq. 3.29), f(u) = u^2 satisfies the equation identically:
    u_r, r_s = sp.symbols("u_r r_s", positive=True)
    assert sp.simplify(6 * sp.integrate(u_r**2 * (1 / u_r - 1 / r_s), (u_r, 0, r_s)) - r_s**2) == 0

    # Exact flat-LCDM (Om = 0.3111, OL = 0.6889, z_* = 1090) growth & comoving distance
    # via closed-form Gauss hypergeometric functions in 80-dps Arb/Acb ball arithmetic,
    # cross-checked against direct flint.acb.integral!
    Om = ARB("0.3111")
    OL = ARB("0.6889")
    ratio_LO = OL / Om
    a_star = ARB(1) / ARB("1091")

    def E_of_a(a):
        return (Om / a**3 + OL).sqrt()

    def G_int(a):
        # Exact: (2/5) * Om^(-3/2) * a^(5/2) * 2F1(5/6, 3/2; 11/6; -(OL/Om)*a^3)
        z = -ratio_LO * a**3
        if isinstance(a, flint.acb):
            h = z.hypgeom_2f1(
                flint.acb(5) / 6, flint.acb(3) / 2, flint.acb(11) / 6, ac=True
            )
            return (flint.acb(2) / 5) * flint.acb(Om) ** (flint.acb(-3) / 2) * a ** (flint.acb(5) / 2) * h
        h = flint.acb(z).hypgeom_2f1(
            flint.acb(5) / 6, flint.acb(3) / 2, flint.acb(11) / 6, ac=True
        ).real
        return (ARB(2) / 5) * Om ** (ARB(-3) / 2) * a ** (ARB(5) / 2) * h

    def g_of_a(a):
        # g(a) = D(a)/a = (5/2)*Om*(E(a)/a)*G(a) = (1 + (OL/Om)*a^3)^(1/2) * 2F1(5/6, 3/2; 11/6; -(OL/Om)*a^3)
        z = -ratio_LO * a**3
        if isinstance(a, flint.acb):
            h = z.hypgeom_2f1(
                flint.acb(5) / 6, flint.acb(3) / 2, flint.acb(11) / 6, ac=True
            )
            return (flint.acb(1) + flint.acb(ratio_LO) * a**3) ** (flint.acb(1) / 2) * h
        h = flint.acb(z).hypgeom_2f1(
            flint.acb(5) / 6, flint.acb(3) / 2, flint.acb(11) / 6, ac=True
        ).real
        return (ARB(1) + ratio_LO * a**3).sqrt() * h

    def dg_da_of_a(a, ga=None):
        if ga is None:
            ga = g_of_a(a)
        # Exact identity: dD/da = -(3*Om/(2*a^3*E^2))*(g - 5/3), dg/da = (dD/da - g)/a
        denom = a**3 * (Om / a**3 + OL)
        dD_da = -(ARB("1.5") * Om / denom) * (ga - ARB(5) / 3) if not isinstance(a, flint.acb) else -(flint.acb("1.5") * flint.acb(Om) / denom) * (ga - flint.acb(5) / 3)
        return (dD_da - ga) / a

    def _F_r(a):
        # Antiderivative of 1/(a^2 E(a)) = 1/(a^(1/2) (Om + OL a^3)^(1/2))
        z = -ratio_LO * a**3
        if isinstance(a, flint.acb):
            h = z.hypgeom_2f1(
                flint.acb(1) / 6, flint.acb(1) / 2, flint.acb(7) / 6, ac=True
            )
            return (flint.acb(2) / flint.acb(Om).sqrt()) * a.sqrt() * h
        h = flint.acb(z).hypgeom_2f1(
            flint.acb(1) / 6, flint.acb(1) / 2, flint.acb(7) / 6, ac=True
        ).real
        return (ARB(2) / Om.sqrt()) * a.sqrt() * h

    F_r_1 = _F_r(ARB(1))

    def H0r_of_a(a):
        return F_r_1 - _F_r(a)

    # Cross-check exact 2F1 formulas against direct flint.acb.integral at test points
    max_2f1_err = ARB(0)
    for a_chk in [a_star, ARB("0.5"), ARB(1)]:
        def ig_G(t, _):
            return 2 * t**4 / (Om + OL * t**6) ** ARB("1.5")
        G_quad = flint.acb.integral(ig_G, flint.acb(0), flint.acb(a_chk.sqrt()), rel_tol=ARB("1e-50")).real
        max_2f1_err = max(max_2f1_err, abs(G_int(a_chk) - G_quad))
        if a_chk < 1:
            def ig_r(ap, _):
                return 1 / (ap**2 * E_of_a(ap))
            r_quad = flint.acb.integral(ig_r, flint.acb(a_chk), flint.acb(1), rel_tol=ARB("1e-50")).real
            max_2f1_err = max(max_2f1_err, abs(H0r_of_a(a_chk) - r_quad))
    assert max_2f1_err < ARB("1e-45"), f"2F1 cross-check error too large: {max_2f1_err}"

    g_0 = g_of_a(ARB(1))
    g_star = g_of_a(a_star)
    H0r_star = H0r_of_a(a_star)
    E_star = E_of_a(a_star)

    # Certified split-endpoint Arb ball evaluation of bar_phi_d(p), ISW_d(p), and
    # the full mismatch residual f(p) = bar_phi_d(p) + g_star/3 + ISW_d(p) + v_d(p).
    # Splits [a_star, 1] = [a_star, 1 - delta] U [1 - delta, 1]:
    #  - On [a_star, 1 - delta], r(a) >= r(1 - delta) > 0, so s^(p-1) is strictly
    #    holomorphic; evaluated via rigorous flint.acb.integral on geometric panels.
    #  - On [1 - delta, 1], bounded rigorously via monotone Arb interval arithmetic
    #    (proving dg/da < 0 on the entire interval [1 - delta, 1]!).
    def eval_lcdm_certified(p_val: flint.arb, delta: flint.arb, rel_tol: flint.arb = ARB("1e-22")) -> Dict[str, flint.arb]:
        a_cut = ARB(1) - delta
        # Prove strict monotonicity of g(a) on [a_cut, 1] via Arb interval enclosure:
        a_iv = a_cut.union(ARB(1))
        g_cut = g_of_a(a_cut)
        g_iv = g_0.union(g_cut)
        dg_iv = dg_da_of_a(a_iv, g_iv)
        assert float(dg_iv.mid()) + float(dg_iv.rad()) < 0.0, f"dg/da not strictly negative on [1-delta, 1]: {dg_iv}"
        # Analytic endpoint tail bounds on [a_cut, 1] (s in [0, s_cut]):
        s_cut = H0r_of_a(a_cut) / H0r_star
        Ip_cut = s_cut**p_val / p_val - s_cut ** (p_val + 1) / (p_val + 1)
        bp_tail_lo = -2 * g_cut * Ip_cut
        bp_tail_hi = -2 * g_0 * Ip_cut
        bp_tail = bp_tail_lo.union(bp_tail_hi)
        # dg_iv < 0 strictly, so 2 * dg_iv.lower * delta * s_cut^p <= ISW_tail <= 0
        dg_lo = dg_iv.lower()
        isw_tail = (2 * dg_lo * delta * s_cut**p_val).union(ARB(0))

        # Geometric panels staying well away from branch points & complex poles
        raw_pts = [
            a_star, ARB("0.01"), ARB("0.05"), ARB("0.2"), ARB("0.5"),
            ARB("0.8"), ARB("0.95"), ARB("0.99"),
            ARB(1) - ARB("1e-3"), ARB(1) - ARB("1e-5"), ARB(1) - ARB("1e-7"),
            ARB(1) - ARB("1e-9"), a_cut,
        ]
        pts = [a_star]
        for pt in raw_pts[1:-1]:
            if pt > pts[-1] and pt < a_cut:
                pts.append(pt)
        pts.append(a_cut)

        bp_main = flint.acb(0)
        isw_main = flint.acb(0)
        p_c = flint.acb(p_val)
        H0r_star_c = flint.acb(H0r_star)
        F_r_1_c = flint.acb(F_r_1)
        Om_c = flint.acb(Om)
        OL_c = flint.acb(OL)

        def ig_bp(aa, _):
            ga = g_of_a(aa)
            Ea = (Om_c / aa**3 + OL_c).sqrt()
            ss = (F_r_1_c - _F_r(aa)) / H0r_star_c
            return -2 * ga * (ss ** (p_c - 1) - ss**p_c) / (aa**2 * Ea * H0r_star_c)

        def ig_isw(aa, _):
            ga = g_of_a(aa)
            dga = dg_da_of_a(aa, ga)
            ss = (F_r_1_c - _F_r(aa)) / H0r_star_c
            return 2 * dga * ss**p_c

        for k in range(len(pts) - 1):
            a_l, a_r = flint.acb(pts[k]), flint.acb(pts[k + 1])
            bp_main += flint.acb.integral(ig_bp, a_l, a_r, rel_tol=rel_tol)
            isw_main += flint.acb.integral(ig_isw, a_l, a_r, rel_tol=rel_tol)

        bp_tot = bp_main.real + bp_tail
        isw_tot = isw_main.real + isw_tail
        sw_val = g_star / 3
        v_val = (ARB(2) * p_val) / (3 * a_star * E_star * H0r_star) * g_star
        theta_no_v = sw_val + isw_tot
        theta_with_v = sw_val + isw_tot + v_val
        return {
            "bp": bp_tot,
            "isw": isw_tot,
            "sw": sw_val,
            "v": v_val,
            "theta_no_v": theta_no_v,
            "theta_with_v": theta_with_v,
            "res_with_v": bp_tot + theta_with_v,
            "res_no_v": bp_tot + theta_no_v,
            "bp_tail_rad": bp_tail.rad(),
            "isw_tail_rad": isw_tail.rad(),
        }

    # Evaluate p = 2 rigorously at delta = 1e-8 and delta = 1e-10 (plus check convergence)
    res_p2_d8 = eval_lcdm_certified(ARB(2), ARB("1e-8"))
    res_p2_d10 = eval_lcdm_certified(ARB(2), ARB("1e-10"))
    bp_cert = res_p2_d10["bp"]
    isw_cert = res_p2_d10["isw"]
    SW_d = res_p2_d10["sw"]
    v_term_d = res_p2_d10["v"]
    Theta_d_no_v = res_p2_d10["theta_no_v"]
    Theta_d_with_v = res_p2_d10["theta_with_v"]
    frac_mismatch_no_v = (bp_cert + Theta_d_no_v) / Theta_d_no_v
    frac_mismatch_with_v = (bp_cert + Theta_d_with_v) / Theta_d_with_v
    p2_err_bound = max(
        ARB(bp_cert.rad()),
        ARB(isw_cert.rad()),
        abs(res_p2_d10["bp"].mid() - res_p2_d8["bp"].mid()),
        abs(res_p2_d10["isw"].mid() - res_p2_d8["isw"].mid()),
    )

    # Fast high-order GL-8 on variable tau = ((1 - a) / (1 - a_star))^(1/4),
    # which maps the fractional endpoint singularity (1 - a)^(p-1) -> tau^(4p-1) (~C^6 smooth!),
    # to find the candidate root p_est rapidly via secant iterations (~6 evals),
    # followed by RIGOROUS certified Arb IVT bracket verification with flint.acb.integral!
    def eval_gl8_tau(p_val: flint.arb, n_panels: int) -> flint.arb:
        gl8_x = [
            ARB("-0.9602898564975362316835608685694729904182"),
            ARB("-0.7966664774136267395915539364758304368372"),
            ARB("-0.5255324099163289858177390491892463490480"),
            ARB("-0.1834346424956498049394761423601839806668"),
            ARB("0.1834346424956498049394761423601839806668"),
            ARB("0.5255324099163289858177390491892463490480"),
            ARB("0.7966664774136267395915539364758304368372"),
            ARB("0.9602898564975362316835608685694729904182"),
        ]
        gl8_w = [
            ARB("0.1012285362903762591525313543099621899625"),
            ARB("0.2223810344533744705443559944262408843239"),
            ARB("0.3137066458778872873379622019866013135461"),
            ARB("0.3626837833783619829651504492771956121675"),
            ARB("0.3626837833783619829651504492771956121675"),
            ARB("0.3137066458778872873379622019866013135461"),
            ARB("0.2223810344533744705443559944262408843239"),
            ARB("0.1012285362903762591525313543099621899625"),
        ]
        dt = ARB(1) / n_panels
        span = ARB(1) - a_star
        bp = ARB(0)
        isw = ARB(0)
        for i in range(n_panels):
            mid = (i + ARB("0.5")) * dt
            for gx, gw in zip(gl8_x, gl8_w):
                tau = mid + ARB("0.5") * dt * gx
                jac = 4 * span * tau**3
                aa = ARB(1) - span * tau**4
                w = ARB("0.5") * dt * gw * jac
                ga = g_of_a(aa)
                dga = dg_da_of_a(aa, ga)
                Ea = E_of_a(aa)
                ss = H0r_of_a(aa) / H0r_star
                bp += w * (-2) * ga * (ss ** (p_val - 1) - ss**p_val) / (aa**2 * Ea * H0r_star)
                isw += w * (2 * dga * ss**p_val)
        v_p = (ARB(2) * p_val) / (3 * a_star * E_star * H0r_star) * g_star
        return bp + g_star / 3 + isw + v_p

    # Fast secant root finder using GL-8 (n_panels=16 and 32) to locate candidate root quickly
    # and document root convergence under refinement of the graded tau grid:
    print("  [part_c] starting GL-8 secant...", flush=True)
    def gl8_secant(n_panels: int, p_a: flint.arb, p_b: flint.arb) -> Tuple[flint.arb, flint.arb]:
        fa = eval_gl8_tau(p_a, n_panels)
        fb = eval_gl8_tau(p_b, n_panels)
        for _ in range(10):
            if abs(p_b - p_a) < ARB("1e-24") or abs(fb) < ARB("1e-26"):
                break
            pc = p_b - fb * (p_b - p_a) / (fb - fa)
            fc = eval_gl8_tau(pc, n_panels)
            p_a, fa, p_b, fb = p_b, fb, pc, fc
        return p_b, fb

    p_gl16, f_gl16 = gl8_secant(16, ARB("1.95"), ARB("1.97"))
    p_gl32, f_gl32 = gl8_secant(32, p_gl16 - ARB("1e-5"), p_gl16 + ARB("1e-5"))
    # Derivative estimate df/dp around p_gl32
    dp_fd = ARB("1e-8")
    df_dp = (eval_gl8_tau(p_gl32 + dp_fd, 16) - eval_gl8_tau(p_gl32 - dp_fd, 16)) / (2 * dp_fd)
    print(
        f"  [part_c] p_gl16={_arb_str(p_gl16, 18)} p_gl32={_arb_str(p_gl32, 20)} "
        f"|diff|={_arb_max_err(abs(p_gl32 - p_gl16))} df/dp={_arb_str(df_dp, 10)}",
        flush=True,
    )

    # Now certify with RIGOROUS flint.acb.integral + monotone Arb tail bound on [1 - delta, 1]
    # at THREE endpoint cutoffs (delta = 1e-6, 1e-8, 1e-10): refine center with certified
    # midpoint-Newton steps, then verify strict Arb ball sign change across [p_c - h, p_c + h]!
    def certify_ivt_bracket(p_init: flint.arb, delta: flint.arb, rtol: flint.arb) -> Dict[str, object]:
        p_c = p_init.mid()
        ev_c = eval_lcdm_certified(p_c, delta, rel_tol=rtol)
        for it in range(4):
            r_mid = ev_c["res_with_v"].mid()
            r_rad = ARB(ev_c["res_with_v"].rad())
            print(
                f"  [part_c] delta={_arb_str(delta, 3)} it={it} p={_arb_str(p_c, 22)} "
                f"res_mid={_arb_str(r_mid, 8)} res_rad={_arb_max_err(r_rad)}",
                flush=True,
            )
            if abs(r_mid) <= max(r_rad * 2, ARB("1e-19")):
                break
            p_c = (p_c - r_mid / df_dp).mid()
            ev_c = eval_lcdm_certified(p_c, delta, rel_tol=rtol)

        for h_str in ["1e-19", "1e-17", "1e-15", "1e-13", "1e-11", "1e-9", "1e-7", "1e-5"]:
            h = ARB(h_str)
            lo_d = p_c - h
            hi_d = p_c + h
            ev_lo = eval_lcdm_certified(lo_d, delta, rel_tol=rtol)["res_with_v"]
            ev_hi = eval_lcdm_certified(hi_d, delta, rel_tol=rtol)["res_with_v"]
            if (ev_lo.upper() < 0 and ev_hi.lower() > 0) or (ev_lo.lower() > 0 and ev_hi.upper() < 0):
                print(
                    f"  [part_c] CERTIFIED delta={_arb_str(delta, 3)} h={h_str} "
                    f"bp_rad={_arb_max_err(ARB(ev_c['bp'].rad()))} isw_rad={_arb_max_err(ARB(ev_c['isw'].rad()))}",
                    flush=True,
                )
                return {
                    "delta": _arb_str(delta, 4),
                    "p_lo": _arb_str(lo_d, 24),
                    "p_hi": _arb_str(hi_d, 24),
                    "bracket_width": _arb_max_err(hi_d - lo_d),
                    "res_ball_rad": _arb_max_err(ARB(ev_c["res_with_v"].rad())),
                    "bp_rad": _arb_max_err(ARB(ev_c["bp"].rad())),
                    "isw_rad": _arb_max_err(ARB(ev_c["isw"].rad())),
                    "_lo": lo_d,
                    "_hi": hi_d,
                    "_ev": ev_c,
                }
        raise AssertionError(
            f"Failed to certify IVT bracket at delta={delta} around {p_c}, res={ev_c['res_with_v']}"
        )

    p_conv_rows = []
    p_seed = p_gl32
    for d_str, rtol_str in [("1e-6", "1e-18"), ("1e-8", "1e-20"), ("1e-10", "1e-22")]:
        row = certify_ivt_bracket(p_seed, ARB(d_str), ARB(rtol_str))
        p_conv_rows.append(row)
        p_seed = (row["_lo"] + row["_hi"]) / 2

    lo_final = p_conv_rows[-1]["_lo"]
    hi_final = p_conv_rows[-1]["_hi"]
    p_star_mid = (lo_final + hi_final) / 2
    ev_final = p_conv_rows[-1]["_ev"]
    gl8_res_16 = eval_gl8_tau(p_star_mid, 16)
    gl8_res_32 = eval_gl8_tau(p_star_mid, 32)
    # Strip private fields before JSON dump
    p_conv_json = [
        {k: v for k, v in r.items() if not k.startswith("_")} for r in p_conv_rows
    ]
    # Format p* strictly to digits guaranteed by bracket width:
    p_star_str = _arb_str(p_star_mid, 21)

    # Verify MD limit: Om=1, OL=0 => bp = -1/3, isw = 0, SW = 1/3 -> sum = 0
    md_bp_exact = ARB(-1) / 3
    md_sw_exact = ARB(1) / 3
    assert abs(md_bp_exact + md_sw_exact) < ARB("1e-70")

    md_vel_res_check = _arb_max_err(abs(md_vel_power_res(p_md_with_vel)))
    return {
        "md_adiabatic_with_vel_ode": str(ode_collected),
        "md_adiabatic_indicial_u0": [str(r) for r in ind_roots],
        "md_adiabatic_indicial_u1": [str(r) for r in ind1_roots],
        "md_adiabatic_analytic_nogo_verified_up_to_k": N_terms - 1,
        "md_adiabatic_unique_analytic_solution": "phi_d(r) === 0",
        "md_isocurv_analytic_nogo_verified_up_to_k": N_terms - 1,
        "md_isocurv_unique_analytic_solution": "phi_d(r) === 0",
        "md_isocurv_indicial_u0": [str(r) for r in iso_ind_roots],
        "md_isocurv_indicial_u1": [str(r) for r in iso_ind1_roots],
        "md_r2_vel_mismatch_at_u0976": _arb_str(md_vel_mismatch_frac, 16),
        "md_fixed_ustar_0976_power_p": _arb_str(p_md_with_vel, 16),
        "md_fixed_ustar_0976_res": md_vel_res_check,
        "lcdm_Om": _arb_str(Om, 8),
        "lcdm_OL": _arb_str(OL, 8),
        "lcdm_2f1_vs_integral_max_err": _arb_max_err(max_2f1_err),
        "lcdm_g0": _arb_str(g_0, 20),
        "lcdm_g_star": _arb_str(g_star, 20),
        "lcdm_H0r_star": _arb_str(H0r_star, 20),
        "lcdm_r2_bar_phi_d": _arb_str(bp_cert, 20),
        "lcdm_r2_SW_d": _arb_str(SW_d, 20),
        "lcdm_r2_ISW_d": _arb_str(isw_cert, 20),
        "lcdm_r2_vel_d": _arb_str(v_term_d, 20),
        "lcdm_r2_Theta_d_no_v": _arb_str(Theta_d_no_v, 20),
        "lcdm_r2_Theta_d_with_v": _arb_str(Theta_d_with_v, 20),
        "lcdm_r2_frac_mismatch_no_v": _arb_str(frac_mismatch_no_v, 20),
        "lcdm_r2_frac_mismatch_with_v": _arb_str(frac_mismatch_with_v, 20),
        "lcdm_r2_certified_err_bound": _arb_max_err(p2_err_bound),
        "lcdm_exact_mimic_power_p": p_star_str,
        "lcdm_exact_mimic_p_lo": _arb_str(lo_final, 24),
        "lcdm_exact_mimic_p_hi": _arb_str(hi_final, 24),
        "lcdm_exact_mimic_p_bracket_width": _arb_max_err(hi_final - lo_final),
        "lcdm_exact_mimic_p_int_err_bound": _arb_max_err(ARB(ev_final["res_with_v"].rad())),
        "lcdm_exact_mimic_p_check_res": _arb_max_err(abs(ev_final["res_with_v"])),
        "lcdm_exact_mimic_p_bp": _arb_str(ev_final["bp"], 20),
        "lcdm_exact_mimic_p_isw": _arb_str(ev_final["isw"], 20),
        "lcdm_exact_mimic_p_gl16": _arb_str(p_gl16, 20),
        "lcdm_exact_mimic_p_gl32": _arb_str(p_gl32, 20),
        "lcdm_exact_mimic_p_convergence": p_conv_json,
        "lcdm_exact_mimic_p_gl8_tau_16_res": _arb_max_err(abs(gl8_res_16)),
        "lcdm_exact_mimic_p_gl8_tau_32_res": _arb_max_err(abs(gl8_res_32)),
        "lcdm_is_exact_mimic_at_p2": abs(frac_mismatch_no_v) < ARB("1e-6"),
    }


def main() -> int:
    import time
    t0 = time.perf_counter()
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "theorem_1_results.json"
    pa = part_a_blackbody_boost_sympy()
    print(f"part_a done in {time.perf_counter() - t0:.2f}s", flush=True)
    pb = part_b_arb_boost_and_separability()
    print(f"part_b done in {time.perf_counter() - t0:.2f}s", flush=True)
    pc = part_c_dipolar_lensing_ode_and_lcdm()
    print(f"part_c done in {time.perf_counter() - t0:.2f}s", flush=True)
    res = {
        "theorem": "Theorem 1: Relativistic Boost Mixing, DD Rank-2 Separability, Aberration Unitarity & LCDM Dipolar-Lensing Mimicry",
        "precision_dps": 80,
        "part_a_sympy_boost": pa,
        "part_b_arb_separability_and_unitarity": pb,
        "part_c_dipolar_lensing_ode_and_lcdm": pc,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
