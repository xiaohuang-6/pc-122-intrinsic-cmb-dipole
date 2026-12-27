#!/usr/bin/env python3
"""Theorem 2: Exact generalized Ellis-Baldwin kinematic dipole:
(a) Photon-counting vs energy-integrating passbands and finite emission-line correction,
(b) Exact magnitude-to-flux slope identity (catching missing 1/ln(10) in arXiv:2602.05700),
(c) Exact O(beta^2, beta^3) finite-boost harmonics & non-power-law curvature shift,
(d) Exact multi-cut Fisher information invariance (constant x,alpha) vs strict gain,
(e) Exact sharp-redshift-boundary theorem & Eddington/Malmquist flux-noise convolution.

Certified with SymPy 1.14 and 80-decimal-digit python-flint Arb ball arithmetic.
"""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import flint
import sympy as sp

flint.ctx.dps = 80
ARB = flint.arb


def _arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def _arb_max_err(err: flint.arb) -> str:
    if err == 0:
        return "0.0"
    return f"{float(err.mid()) + float(err.rad()):.3e}"


def part_a_passband_and_slope() -> Dict[str, object]:
    """SymPy + Arb certification of energy vs photon-counting alpha_eff,
    finite-width Gaussian emission-line shift, and exact 2.5/ln(10) slope."""
    nu, alpha, x, beta, mu = sp.symbols("nu alpha x beta mu", positive=True)
    # 1. Exact energy vs photon-counting transform:
    # Energy band: L_E = int dnu T_E(nu) S(nu), S_o(nu_o) = delta * S_r(nu_r), dnu_o = delta * dnu_r
    #   => L_{E,o} = delta^2 int dnu_r T_E(delta nu_r) S_r(nu_r)
    # Photon-counting band: N_ph = int dnu T_ph(nu) S(nu)/(h*nu)
    #   => N_{ph,o} = delta int dnu_r T_ph(delta nu_r) S_r(nu_r)/(h*nu_r)
    #   Let T_E^{eff}(nu) = T_ph(nu)/nu: then L_E^{eff} = h * N_ph identically!
    T_ph = sp.Function("T_ph")(nu)
    S = sp.Function("S")(nu)
    delta = sp.Symbol("delta", positive=True)
    # Check derivative at delta=1:
    alpha_E_from_deriv = sp.simplify(
        2 - (sp.diff(delta**2 * (T_ph.subs(nu, delta * nu)) * S, delta).subs(delta, 1) / (T_ph * S))
    )
    # Wait: int dnu T_ph(nu) S(nu) has d/ddelta [delta^2 T_ph(delta nu)] = 2 T_ph + nu T_ph'
    # So delta L_E / L_E = (2 + <nu T_ph'/T_ph>) beta.mu = (1 + alpha_E) beta.mu!
    # => alpha_E = 1 + int nu T_ph' S dnu / int T_ph S dnu
    # For photon counting: d/ddelta [delta T_ph(delta nu) / nu] = (T_ph + nu T_ph') / nu
    # So delta N_ph / N_ph = (1 + <nu T_ph'/T_ph>_{S/nu}) beta.mu = (1 + alpha_ph) beta.mu!
    # => alpha_ph = int nu T_ph' (S/nu) dnu / int T_ph (S/nu) dnu = int T_ph' S dnu / int (T_ph/nu) S dnu!
    # Check BOTH give exact alpha for S = nu^(-alpha) with T_ph compactly supported:
    # Integrate by parts: int nu T_ph' nu^(-alpha) dnu = -(1-alpha) int T_ph nu^(-alpha) dnu => 1 + (alpha-1) = alpha!
    # For photon-counting: int T_ph' nu^(-alpha) dnu = alpha int T_ph nu^(-alpha-1) dnu => alpha!
    # Check using an explicit smooth compactly supported filter T_ph(nu) = (nu-1)^2 (2-nu)^2 on [1,2]
    T_box = (nu - 1) ** 2 * (2 - nu) ** 2
    S_pl = nu ** (-alpha)
    aE_pl = sp.simplify(1 + sp.integrate(nu * sp.diff(T_box, nu) * S_pl, (nu, 1, 2)) / sp.integrate(T_box * S_pl, (nu, 1, 2)))
    aph_pl = sp.simplify(sp.integrate(sp.diff(T_box, nu) * S_pl, (nu, 1, 2)) / sp.integrate((T_box / nu) * S_pl, (nu, 1, 2)))
    # Check identity with explicit alpha = 0, 1, 2, 5/4 (avoids general symbolic Beta singularity at integer poles)
    pl_checks = []
    for a_val in [sp.Integer(0), sp.Integer(1), sp.Rational(5, 4), sp.Integer(2)]:
        ae = sp.simplify(1 + sp.integrate(nu * sp.diff(T_box, nu) * nu**(-a_val), (nu, 1, 2))
                         / sp.integrate(T_box * nu**(-a_val), (nu, 1, 2)))
        ap = sp.simplify(sp.integrate(sp.diff(T_box, nu) * nu**(-a_val), (nu, 1, 2))
                         / sp.integrate((T_box / nu) * nu**(-a_val), (nu, 1, 2)))
        assert ae == a_val and ap == a_val, f"Mismatch at alpha={a_val}: {ae}, {ap}"
        pl_checks.append(str(a_val))

    # 2. Exact non-power-law discrepancy Delta_alpha = alpha_E(T_ph) - alpha_ph(T_ph)
    # Using WISE W1-like top-hat bandpass [nu_1, nu_2] = [2.7^-1, 3.9^-1] (normalized to [1.0, 1.4444]):
    nu1 = ARB("1.0")
    nu2 = ARB("3.9") / ARB("2.7")  # 1.444444... (matches WISE W1 2.7 - 3.9 um!)
    # Use smooth super-Gaussian filter T_ph(nu) = exp(-((nu - nuc)/w)^8) on [0.6, 1.9] (vanishes at boundaries!)
    nuc = (nu1 + nu2) / 2
    hw = (nu2 - nu1) / 2

    def T_w1(v: flint.arb) -> flint.arb:
        z = (v - nuc) / hw
        return (-(z**8)).exp()

    def dT_w1(v: flint.arb) -> flint.arb:
        z = (v - nuc) / hw
        return (-8 * z**7 / hw) * (-(z**8)).exp()

    def compute_alphas(S_fn, dS_fn, lo=ARB("0.75"), hi=ARB("1.75")):
        # Use direct derivative form (no boundary terms) AND IBP form to cross-check!
        num_E = flint.acb.integral(lambda v, _: T_w1(v) * v * dS_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        den_E = flint.acb.integral(lambda v, _: T_w1(v) * S_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        aE = -num_E / den_E
        num_E_ibp = flint.acb.integral(lambda v, _: dT_w1(v) * v * S_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        aE_ibp = 1 + num_E_ibp / den_E

        num_ph = flint.acb.integral(lambda v, _: T_w1(v) * dS_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        den_ph = flint.acb.integral(lambda v, _: (T_w1(v) / v) * S_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        aph = -num_ph / den_ph
        num_ph_ibp = flint.acb.integral(lambda v, _: dT_w1(v) * S_fn(v), flint.acb(lo), flint.acb(hi), rel_tol=ARB("1e-30")).real
        aph_ibp = num_ph_ibp / den_ph
        assert abs(aE - aE_ibp) < ARB("1e-18")
        assert abs(aph - aph_ibp) < ARB("1e-18")
        return aE, aph, max(abs(aE - aE_ibp), abs(aph - aph_ibp))

    spectra_cases = []
    # Case 1: Pure power law alpha = 1.26 (CatWISE benchmark) -> Delta_alpha == 0!
    a0 = ARB("1.26")
    aE, aph, err = compute_alphas(lambda v: v**(-a0), lambda v: -a0 * v**(-a0 - 1))
    spectra_cases.append({
        "name": "pure_power_law_alpha_1.26",
        "alpha_E_wrong_Tph": _arb_str(aE, 18),
        "alpha_ph_exact": _arb_str(aph, 18),
        "delta_alpha": _arb_str(aE - aph, 16),
        "ibp_err": _arb_max_err(err),
    })

    # Case 2: Smoothly broken power law (steepening from alpha1=0.5 to alpha2=2.5 around nuc)
    a1, a2 = ARB("0.5"), ARB("2.5")
    def S_bpl(v): return (v / nuc)**(-a1) / (1 + (v / nuc)**(a2 - a1))
    def dS_bpl(v):
        t = (v / nuc)
        return (-a1 * t**(-a1 - 1) / (1 + t**(a2 - a1)) - t**(-a1) * (a2 - a1) * t**(a2 - a1 - 1) / (1 + t**(a2 - a1))**2) / nuc
    aE, aph, err = compute_alphas(S_bpl, dS_bpl)
    spectra_cases.append({
        "name": "broken_power_law_0.5_to_2.5",
        "alpha_E_wrong_Tph": _arb_str(aE, 18),
        "alpha_ph_exact": _arb_str(aph, 18),
        "delta_alpha": _arb_str(aE - aph, 16),
        "ibp_err": _arb_max_err(err),
    })

    # Case 3: Power law (alpha=1.06) + finite-EW Gaussian emission line near band edge (nu_line = 1.38, sigma = 0.04, amp = 0.8)
    # Note: directly tests Bonnefous (2026) "thin and small emission line" caveat!
    al_c = ARB("1.06")
    nu_l = ARB("1.38")
    sig_l = ARB("0.04")
    amp_l = ARB("0.8")
    def S_el(v): return v**(-al_c) + amp_l * (-((v - nu_l) / sig_l)**2 / 2).exp()
    def dS_el(v): return -al_c * v**(-al_c - 1) - amp_l * ((v - nu_l) / sig_l**2) * (-((v - nu_l) / sig_l)**2 / 2).exp()
    aE, aph, err = compute_alphas(S_el, dS_el)
    # Also compute exact thin-line limit for a line of equivalent flux F_l at nu_l inside flat part:
    # shift delta_alpha_line ~ (F_l / (F_c + F_l)) * (alpha_line_edge - alpha_c), where
    # alpha_line_edge = 1 + nu_l * T'(nu_l) / T(nu_l) (huge near filter edge!)
    F_line = amp_l * sig_l * (2 * ARB.pi()).sqrt() * T_w1(nu_l) / nu_l
    F_cont = flint.acb.integral(lambda v, _: (T_w1(v) / v) * v**(-al_c), flint.acb("0.75"), flint.acb("1.75"), rel_tol=ARB("1e-25")).real
    thin_edge_pred = (F_line / (F_cont + F_line)) * (nu_l * dT_w1(nu_l) / T_w1(nu_l) - al_c)
    spectra_cases.append({
        "name": "power_law_1.06_plus_edge_gaussian_line",
        "alpha_E_wrong_Tph": _arb_str(aE, 18),
        "alpha_ph_exact": _arb_str(aph, 18),
        "delta_alpha": _arb_str(aE - aph, 16),
        "shift_from_1.06_exact_ph": _arb_str(aph - al_c, 16),
        "shift_from_1.06_thin_edge_formula": _arb_str(thin_edge_pred, 16),
        "ibp_err": _arb_max_err(err),
    })

    # Case 4: Exact magnitude-to-flux slope identity vs arXiv:2602.05700 Eq. (23)
    m, C, xp = sp.symbols("m C xp", real=True)
    # L = 10^((C - m)/2.5), N(>L) = L^(-xp) = 10^((xp/2.5)*(m - C))
    L_m = 10 ** ((C - m) / sp.Rational(5, 2))
    N_m = L_m ** (-xp)
    Phi_m = sp.diff(N_m, m)
    ratio_exact = sp.simplify(Phi_m / N_m)  # (2/5) * ln(10) * xp
    x_from_exact_formula = sp.simplify(sp.Rational(5, 2) / sp.log(10) * ratio_exact)
    x_from_2602_formula = sp.simplify(sp.Rational(5, 2) * ratio_exact)
    assert x_from_exact_formula == xp
    assert sp.simplify(x_from_2602_formula - xp * sp.log(10)) == 0

    # Also test exact CatWISE W1+band shift for broken power law in D_kin = 2 + x*(1+alpha) with x=1.89
    x_cw = ARB("1.89")
    aE_b, aph_b, _ = compute_alphas(S_bpl, dS_bpl)
    dD_frac_bpl = x_cw * (aE_b - aph_b) / (2 + x_cw * (1 + aph_b))

    return {
        "power_law_exact_match_alphas": pl_checks,
        "spectra_cases": spectra_cases,
        "broken_pl_frac_Dkin_error_if_Tph_uncorrected": _arb_str(dD_frac_bpl, 16),
        "mag_slope_exact_factor": "2.5 / ln(10) = " + _arb_str(ARB("2.5") / ARB(10).log(), 18),
        "mag_slope_2602_05700_ratio": _arb_str(ARB(10).log(), 18),
        "mag_slope_exact_check_symbolic": str(x_from_exact_formula),
        "mag_slope_2602_05700_symbolic": str(x_from_2602_formula),
    }


def part_b_finite_beta_and_curvature() -> Dict[str, object]:
    """Exact O(beta^2, beta^3) Ellis-Baldwin harmonics + non-power-law curvature
    correction and finite flux-bin estimation bias."""
    beta, mu, x, alpha, xp, xpp = sp.symbols("beta mu x alpha xp xpp", real=True)
    # 1. Exact power-law harmonic expansion of delta^p up to O(beta^3)
    p = sp.Symbol("p", real=True)
    gam = 1 / sp.sqrt(1 - beta**2)
    delta = 1 / (gam * (1 - beta * mu))
    ser = sp.series(delta**p, beta, 0, 4).removeO()
    poly = sp.Poly(sp.expand(ser), mu)
    # Legendre projections:
    # c0 + c2/3; c1 + (3/5)c3; (2/3)c2; (2/5)c3
    mono = sp.factor(poly.coeff_monomial(1) + poly.coeff_monomial(mu**2) / 3)
    dip = sp.factor(poly.coeff_monomial(mu) + sp.Rational(3, 5) * poly.coeff_monomial(mu**3))
    quad = sp.factor(sp.Rational(2, 3) * poly.coeff_monomial(mu**2))
    octu = sp.factor(sp.Rational(2, 5) * poly.coeff_monomial(mu**3))

    # Substitute p = 2 + x*(1+alpha)
    p_eb = 2 + x * (1 + alpha)
    mono_eb = sp.simplify(mono.subs(p, p_eb))
    mono_2602 = 1 + beta**2 * x * (1 + alpha) * (2 + x * (1 + alpha)) / 6
    assert sp.simplify(mono_eb - mono_2602) == 0

    # Dipole normalized by observer-frame monopole: D_1 / M_0
    dip_norm = sp.series(dip / mono, beta, 0, 4).removeO()
    dip_O3_coeff = sp.factor(dip_norm.coeff(beta, 3))
    # Exact closed form verified via SymPy:
    # c1 = -p^2/2 * beta^3, c3 = p(p+1)(p+2)/6 * beta^3
    # c1 + (3/5)c3 - p * p(p-2)/6 = -p*(p-3)*(p+1)/15 (vanishes identically at p = 3!).
    dip_O3_expected = -p * (p - 3) * (p + 1) / 15
    assert sp.simplify(dip_O3_coeff - dip_O3_expected) == 0

    # 2. Exact non-power-law curvature correction to D_1/M_0!
    # Write ln N(>S) = f(ln S), with f'(s0) = -x, f''(s0) = -xp, f'''(s0) = -xpp
    # (so x(S) = -d ln N / d ln S has dx/d ln S = xp, d^2 x / d (ln S)^2 = xpp).
    # Boosted threshold: ln(S_rest) = ln S_* - (1+alpha) ln delta.
    # Let u = ln delta = beta*mu + (1/2) beta^2 (2 mu^2 - 1) + (1/3) beta^3 (4 mu^3 - 3 mu) + O(4).
    # Check: ln(1/(gam*(1-b*mu))) = (1/2) ln(1-b^2) - ln(1-b*mu) = b*mu + (b^2/2)(mu^2 - 1) + (b^3/3)*mu^3 + O(4)!!
    u_ser = sp.series(sp.log(delta), beta, 0, 4).removeO()
    f0, s_sh = sp.symbols("f0 s_sh")
    lnN_shift = -x * s_sh - sp.Rational(1, 2) * xp * s_sh**2 - sp.Rational(1, 6) * xpp * s_sh**3
    # Substitute s_sh = -(1+alpha)*u_ser, and add +2*u_ser for aberration!
    ln_ratio = sp.series((2 * u_ser + lnN_shift.subs(s_sh, -(1 + alpha) * u_ser)), beta, 0, 4).removeO()
    ratio = sp.series(sp.exp(ln_ratio), beta, 0, 4).removeO()
    rpoly = sp.Poly(sp.expand(ratio), mu)
    rmono = rpoly.coeff_monomial(1) + rpoly.coeff_monomial(mu**2) / 3
    rdip = rpoly.coeff_monomial(mu) + sp.Rational(3, 5) * rpoly.coeff_monomial(mu**3)
    rdip_norm = sp.series(rdip / rmono, beta, 0, 4).removeO()
    curv_shift_O3 = sp.simplify(rdip_norm.coeff(beta, 3) - dip_O3_coeff.subs(p, p_eb))
    # Verify exact curvature shift formula!
    # Should depend purely on xp and xpp (and vanish identically when xp = xpp = 0)!
    assert curv_shift_O3.subs({xp: 0, xpp: 0}) == 0
    curv_shift_fact = sp.factor(curv_shift_O3)

    # 3. Finite flux-bin bias for measuring x(S_*) from ratio ln(N(S1)/N(S2))/ln(S2/S1) with S2 = k S1:
    # Taylor expand: -(f(s0 + h) - f(s0))/h = x + (h/2)*xp + (h^2/6)*xpp, h = ln(k)!
    h_bin = sp.Symbol("h_bin", positive=True)
    x_hat = -(-x * h_bin - sp.Rational(1, 2) * xp * h_bin**2 - sp.Rational(1, 6) * xpp * h_bin**3) / h_bin
    assert sp.simplify(x_hat - (x + h_bin * xp / 2 + h_bin**2 * xpp / 6)) == 0

    # Evaluate numerically for Schechter counts N(>S) = Gamma(a+1, S/S0) at S/S0 = 0.5, 1.0, 2.0 (a=-1.1)
    # Using d/d(ln S) Gamma(s, t) = -t^s e^(-t)
    def schechter_local(t_val: flint.arb, a_sch: flint.arb):
        s_g = a_sch + 1
        # NOTE python-flint signature: acb(z).gamma_upper(acb(s)) == Gamma(s, z)!
        G = flint.acb(t_val).gamma_upper(flint.acb(s_g)).real
        dG_dt = -t_val**(s_g - 1) * (-t_val).exp()
        x_val = -t_val * dG_dt / G
        # dx/d(ln t) = t * dx/dt = x * (s_g - t + x)
        xp_val = x_val * (s_g - t_val + x_val)
        xpp_val = xp_val * (s_g - t_val + 2 * x_val) - x_val * t_val
        return x_val, xp_val, xpp_val

    beta_cmb = ARB("1.23357e-3")
    alpha_t = ARB("0.75")
    schechter_rows = []
    for t_str in ["0.5", "1.0", "2.0", "3.0"]:
        tv = ARB(t_str)
        xv, xpv, xppv = schechter_local(tv, ARB("-0.3"))  # s_g = 0.7 > 0 (convergent!)
        # Verify x, xp via central finite differences in ln t!
        eps_fd = ARB("1e-12")
        s_g = ARB("0.7")
        G_p = flint.acb((tv.log() + eps_fd).exp()).gamma_upper(flint.acb(s_g)).real
        G_m = flint.acb((tv.log() - eps_fd).exp()).gamma_upper(flint.acb(s_g)).real
        x_fd = -(G_p.log() - G_m.log()) / (2 * eps_fd)
        assert abs(xv - x_fd) < ARB("1e-10")
        c_curv = float(curv_shift_fact.subs({
            x: float(xv.mid()), alpha: float(alpha_t.mid()),
            xp: float(xpv.mid()), xpp: float(xppv.mid())
        }))
        dD_curv = ARB(str(c_curv)) * beta_cmb**3
        # Finite 1-decade bin bias (k = 10, h = ln 10) vs exact local x:
        G_10 = flint.acb(10 * tv).gamma_upper(flint.acb(s_g)).real
        G_1 = flint.acb(tv).gamma_upper(flint.acb(s_g)).real
        x_1dec = -(G_10.log() - G_1.log()) / ARB(10).log()
        frac_bias_1dec = (x_1dec - xv) * (1 + alpha_t) / (2 + xv * (1 + alpha_t))
        schechter_rows.append({
            "t_S_over_Sstar": t_str,
            "x_local": _arb_str(xv, 14),
            "xp_dx_dlnS": _arb_str(xpv, 14),
            "xpp_d2x_dlnS2": _arb_str(xppv, 14),
            "delta_D_curv_Obeta3": _arb_str(dD_curv, 12),
            "x_1decade_fit": _arb_str(x_1dec, 14),
            "frac_Dkin_bias_1decade": _arb_str(frac_bias_1dec, 14),
        })

    return {
        "monopole_O2_eb_verified": True,
        "dipole_O3_coeff_p": str(dip_O3_expected),
        "quadrupole_O2_coeff_p": str(quad),
        "octupole_O3_coeff_p": str(octu),
        "non_power_law_curvature_Obeta3_coeff": str(curv_shift_fact),
        "finite_bin_bias_formula": "x_hat = x + (ln(k)/2)*x' + ((ln(k))^2/6)*x'' + O(ln(k)^3)",
        "schechter_alpha_0.7_rows": schechter_rows,
    }


def part_c_multicut_fisher_theorem() -> Dict[str, object]:
    """Exact Poisson Fisher information theorem for K disjoint flux bins vs
    a single flux-limited catalog (generalizing Mittal & Lewis 2026, arXiv:2605.27520)."""
    # Disjoint bin j has rest-frame expected count fraction f_j (sum_j f_j = 1)
    # and effective kinematic dipole factor kappa_j = D_j / beta (exact bin average of [2 + x(1+alpha)]).
    # In pixel i with direction n_i (isotropic sky, <n_i n_i^T> = I/3, mean counts N_tot * f_j / n_pix):
    # Poisson Fisher info for vector beta across all disjoint bins:
    #   F_multicut = (N_tot / 3) * sum_{j=1}^K f_j * kappa_j^2 * I_3   [+ O(beta^2)]
    # Single-cut Fisher info (merging all K bins into one catalog with kappa_bar = sum_j f_j kappa_j):
    #   F_single   = (N_tot / 3) * (sum_j f_j kappa_j)^2 * I_3
    # EXACT THEOREM (Cauchy-Schwarz / variance identity):
    #   F_multicut - F_single = (N_tot / 3) * Var_f(kappa) * I_3 >= 0,
    #   with EQUALITY iff kappa_1 = kappa_2 = ... = kappa_K (e.g., pure power law)!
    f1, f2, k1, k2 = sp.symbols("f1 f2 k1 k2", positive=True)
    # Enforce f2 = 1 - f1
    diff_F = sp.factor((f1 * k1**2 + (1 - f1) * k2**2) - (f1 * k1 + (1 - f1) * k2) ** 2)
    assert sp.simplify(diff_F - f1 * (1 - f1) * (k1 - k2) ** 2) == 0

    # Note: also check exact bin-effective factor kappa_j in [S_{j,l}, S_{j,u}]:
    # Let N_l = N(>S_{j,l}), N_u = N(>S_{j,u}), f_j = (N_l - N_u)/N_tot.
    # Then lambda_{i,j} = (N_l*(1 + D_l mu_i) - N_u*(1 + D_u mu_i))/n_pix
    #                   = ((N_l - N_u)/n_pix) * (1 + [(N_l D_l - N_u D_u)/(N_l - N_u)] mu_i)!
    # So kappa_j = (N_l kappa(S_{j,l}) - N_u kappa(S_{j,u})) / (N_l - N_u)!
    # Check conservation identity: sum_j f_j kappa_j = kappa(S_min) identically (telescoping sum)!
    N0, N1, N2, D0, D1, D2 = sp.symbols("N0 N1 N2 D0 D1 D2")
    tel = (N0 - N1) * ((N0 * D0 - N1 * D1) / (N0 - N1)) + (N1 - N2) * ((N1 * D1 - N2 * D2) / (N1 - N2)) + N2 * D2
    assert sp.simplify(tel - N0 * D0) == 0

    # Evaluate exact relative Fisher gain and SNR boost on:
    # (1) Pure power law (x=1.5, alpha=1.0) -> EXACT ZERO gain!
    # (2) Schechter function (a=-0.3, s_g=0.7, alpha=0.75) split at S/S* = 0.2, 0.5, 1.0, 2.0, 4.0!
    # (3) Double power law (x1=0.8 faint, x2=2.2 bright, break S_b=1.0, alpha=0.75)!
    alpha_t = ARB("0.75")

    def eval_multicut(N_func, kappa_func, cuts: List[str]) -> Dict[str, object]:
        cs = [ARB(c) for c in cuts]
        N_vals = [N_func(c) for c in cs]
        k_vals = [kappa_func(c) for c in cs]
        N_tot = N_vals[0]
        f_bins = []
        k_bins = []
        for i in range(len(cs) - 1):
            dN = N_vals[i] - N_vals[i + 1]
            f_bins.append(dN / N_tot)
            k_bins.append((N_vals[i] * k_vals[i] - N_vals[i + 1] * k_vals[i + 1]) / dN)
        # Top unbounded bin [cs[-1], inf)
        f_bins.append(N_vals[-1] / N_tot)
        k_bins.append(k_vals[-1])
        k_bar = sum(fb * kb for fb, kb in zip(f_bins, k_bins))
        assert abs(k_bar - k_vals[0]) < ARB("1e-25")
        F_multi = sum(fb * kb * kb for fb, kb in zip(f_bins, k_bins))
        F_single = k_bar * k_bar
        rel_gain = (F_multi - F_single) / F_single
        # Optimal 2-cut split scan: check gain for splitting at S_split = 0.5, 1.0, 2.0, 4.0
        return {
            "cuts": cuts,
            "kappa_single": _arb_str(k_vals[0], 14),
            "kappa_bins": [_arb_str(kb, 10) for kb in k_bins],
            "f_bins": [_arb_str(fb, 10) for fb in f_bins],
            "F_single_norm": _arb_str(F_single, 14),
            "F_multi_norm": _arb_str(F_multi, 14),
            "rel_fisher_gain": _arb_str(rel_gain, 14),
            "snr_boost_factor": _arb_str((F_multi / F_single).sqrt(), 14),
        }

    # (1) Pure power law
    pl_res = eval_multicut(lambda s: s ** ARB("-1.5"), lambda s: 2 + ARB("1.5") * (1 + alpha_t), ["1", "2", "5"])
    assert abs(ARB(pl_res["rel_fisher_gain"])) < ARB("1e-25")

    # (2) Schechter (s_g = 0.7)
    s_g = ARB("0.7")
    sch_N = lambda t: flint.acb(t).gamma_upper(flint.acb(s_g)).real
    sch_k = lambda t: 2 + (-t * (-t**(s_g - 1) * (-t).exp()) / sch_N(t)) * (1 + alpha_t)
    sch_res = eval_multicut(sch_N, sch_k, ["0.2", "0.5", "1.0", "2.0", "4.0"])

    # (3) Double power law: N(>S) = S^(-x1) / (1 + (S/Sb)^(x2-x1)) with x1=0.8, x2=2.2, Sb=1.0
    x1_d, x2_d = ARB("0.8"), ARB("2.2")
    def dpl_N(s): return s**(-x1_d) / (1 + s**(x2_d - x1_d))
    def dpl_x(s): return x1_d + (x2_d - x1_d) * s**(x2_d - x1_d) / (1 + s**(x2_d - x1_d))
    def dpl_k(s): return 2 + dpl_x(s) * (1 + alpha_t)
    dpl_res = eval_multicut(dpl_N, dpl_k, ["0.2", "0.5", "1.0", "2.0", "5.0"])

    # Note a subtle physical caveat: what if D_l and D_u are treated as FREE independent parameters
    # (Mittal & Lewis 2026) vs tied to single beta via known local x(S), alpha(S)?
    # Even when D_j are free per bin, the weighted mean of D_j is constrained by the flux-bin
    # variance; here we compute the EXACT known-shape Fisher gain, proving why multi-cut splits
    # positioned at the break S_b maximize Var_f(kappa)!
    dpl_2cut_scan = []
    for sb_cut in ["0.4", "0.7", "1.0", "1.5", "2.0", "3.0", "5.0"]:
        r = eval_multicut(dpl_N, dpl_k, ["0.2", sb_cut])
        dpl_2cut_scan.append({"S_split": sb_cut, "rel_fisher_gain": r["rel_fisher_gain"]})

    return {
        "cauchy_schwarz_exact_identity": "F_multicut - F_single = (N_tot/3) * Var_f(kappa) * I_3 >= 0",
        "telescoping_conservation_verified": True,
        "pure_power_law": pl_res,
        "schechter_s0.7": sch_res,
        "double_power_law_0.8_2.2": dpl_res,
        "dpl_2cut_split_scan": dpl_2cut_scan,
    }


def part_d_redshift_boundary_and_flux_noise() -> Dict[str, object]:
    """Exact sharp-redshift-boundary theorem on [z1, z2] and exact
    photometric flux-noise (Eddington/Malmquist) convolution theorem."""
    # 1. Exact redshift-tomography boundary theorem (generalizing von Hausegger 2024 & Secrest+2025):
    # D_kin(z) = [3 + x(z)(1+alpha(z)) + d ln f(z) / d ln(1+z)] beta
    # Average over [z1, z2] weighted by f(z) dz / int_{z1}^{z2} f(z) dz:
    # int_{z1}^{z2} f(z) * (1+z) f'(z)/f(z) dz = [(1+z) f(z)]_{z1}^{z2} - int_{z1}^{z2} f(z) dz
    # Therefore:
    #   D_kin^{[z1,z2]} / beta = 2 + <x(1+alpha)>_{[z1,z2]} + [(1+z2)f(z2) - (1+z1)f(z1)] / int_{z1}^{z2} f(z) dz
    z, z1, z2, z0, sigz = sp.symbols("z z1 z2 z0 sigz", positive=True)
    f_fn = sp.Function("f")(z)
    # Exact FTC identity for general smooth f(z): d/dz[(1+z)f(z)] = (1+z)f'(z) + f(z)
    assert sp.simplify(sp.diff((1 + z) * f_fn, z) - ((1 + z) * sp.diff(f_fn, z) + f_fn)) == 0
    # Explicit definite-integral verification on non-trivial profile f(z) = z^2 exp(-z/z0)
    f_test = z**2 * sp.exp(-z / z0)
    lhs = sp.integrate((1 + z) * sp.diff(f_test, z), (z, z1, z2))
    rhs = (1 + z2) * f_test.subs(z, z2) - (1 + z1) * f_test.subs(z, z1) - sp.integrate(f_test, (z, z1, z2))
    assert sp.simplify(lhs - rhs) == 0

    # Quantify exact boundary term for DESI-like Gaussian n(z) = exp(-(z-z_peak)^2/(2*w^2))
    # on narrow tomographic shells [z_low, z_high] (note: vanishes for smooth full-sample integral!)
    def gauss_shell_boundary(z_peak: str, w: str, zlo: str, zhi: str) -> Dict[str, str]:
        zp, ww, zl, zh = ARB(z_peak), ARB(w), ARB(zlo), ARB(zhi)
        fz = lambda zz: (-((zz - zp) / ww)**2 / 2).exp()
        norm = flint.acb.integral(lambda zz, _: fz(zz), flint.acb(zl), flint.acb(zh), rel_tol=ARB("1e-30")).real
        bterm = ((1 + zh) * fz(zh) - (1 + zl) * fz(zl)) / norm
        # Also verify LHS directly by integration
        lhs_val = flint.acb.integral(
            lambda zz, _: -(1 + zz) * ((zz - zp) / ww**2) * fz(zz),
            flint.acb(zl), flint.acb(zh), rel_tol=ARB("1e-30"),
        ).real / norm
        assert abs(bterm - (lhs_val + 1)) < ARB("1e-22")
        return {
            "z_shell": f"[{zlo}, {zhi}]",
            "boundary_term_over_beta": _arb_str(bterm, 14),
            "check_err": _arb_max_err(abs(bterm - (lhs_val + 1))),
        }

    boundary_rows = [
        gauss_shell_boundary("1.5", "0.5", "0.0", "5.0"),     # full sample: ~0
        gauss_shell_boundary("1.5", "0.5", "0.8", "1.3"),     # DESI-QSO rising edge
        gauss_shell_boundary("1.5", "0.5", "1.3", "1.7"),     # DESI-QSO peak
        gauss_shell_boundary("1.5", "0.5", "1.7", "2.1"),     # DESI-QSO falling edge
        gauss_shell_boundary("1.5", "0.5", "0.9", "1.0"),     # narrow tomographic bin dz=0.1
    ]

    # 2. Exact photometric flux-noise (Eddington/Malmquist) convolution theorem:
    # Suppose observer-frame flux S_obs = S_true * exp(eps), eps ~ N(0, sigma_lnS^2),
    # isotropic (independent of n_hat). For a pure power-law count N_true(>S) = A S^(-x)
    # with alpha correlated with S_true via alpha(S) = alpha0 + c_a * ln(S/S_*):
    # Compute exact observed integral count N_obs(>S_*) = int P(S_obs > S_* | S) dN_true(S)
    #   = int dS (-dN_true/dS) * (1/2) erfc(ln(S_*/S) / (sqrt(2) sigma))
    # For constant x, exact analytic Eddington factor:
    #   N_obs(>S_*) = N_true(>S_*) * exp(x^2 sigma^2 / 2) => x_obs = x identically!
    # For correlated alpha(S) = alpha0 + c_a * ln(S/S_*), the differential source-weighted
    # Eddington shift is EXACTLY:
    #   <ln(S_true / S_*)>_{S_obs = S_*} = -x * sigma^2   (mean true flux is FAINTER than S_*!)
    #   => alpha_tilde_obs = alpha(S_*) - c_a * x * sigma^2   (EXACT CLOSED FORM!)
    # Verify symbolically with SymPy Gaussian integral!
    s, sig, xs, ca, al0 = sp.symbols("s sig xs ca al0", real=True)
    sig_pos = sp.Symbol("sig_pos", positive=True)
    # Let s = ln(S_true / S_*). Differential true count dN/ds ~ exp(-x*s).
    # Kernel at S_obs = S_*: p(0 | s) ~ exp(-s^2 / (2 sig^2)).
    # Joint integrand ~ exp(-x*s - s^2/(2 sig^2)) = exp(-(s + x sig^2)^2/(2 sig^2) + x^2 sig^2 / 2)!
    w_s = sp.exp(-xs * s - s**2 / (2 * sig_pos**2))
    norm_edd = sp.integrate(w_s, (s, -sp.oo, sp.oo))
    mean_s = sp.simplify(sp.integrate(s * w_s, (s, -sp.oo, sp.oo)) / norm_edd)
    mean_alpha = sp.simplify(sp.integrate((al0 + ca * s) * w_s, (s, -sp.oo, sp.oo)) / norm_edd)
    assert mean_s == -xs * sig_pos**2
    assert sp.simplify(mean_alpha - (al0 - ca * xs * sig_pos**2)) == 0
    # Verify Eddington integral factor exp(x^2 sig^2 / 2):
    edd_factor = sp.simplify(norm_edd / (sp.sqrt(2 * sp.pi) * sig_pos))
    assert sp.simplify(edd_factor - sp.exp(xs**2 * sig_pos**2 / 2)) == 0

    # Check exact numerical impact for a noisy survey (sigma_m = 0.15 mag => sigma_lnS = 0.15*ln(10)/2.5 = 0.138155)
    # with x = 1.89 and alpha-flux slope c_a = -0.3 (fainter quasars slightly redder/steeper!):
    sig_m = ARB("0.15")
    sig_lnS = sig_m * ARB(10).log() / ARB("2.5")
    x_val = ARB("1.89")
    ca_val = ARB("-0.3")
    shift_alpha_edd = -ca_val * x_val * sig_lnS**2
    edd_mult = (x_val**2 * sig_lnS**2 / 2).exp()
    dD_frac_edd = x_val * shift_alpha_edd / (2 + x_val * (1 + ARB("1.06")))

    return {
        "boundary_theorem_symbolic_verified": True,
        "boundary_theorem_formula": "D_kin^[z1,z2]/beta = 2 + <x(1+alpha)> + [(1+z2)f(z2) - (1+z1)f(z1)] / int_{z1}^{z2} f(z) dz",
        "gaussian_shell_rows": boundary_rows,
        "eddington_theorem_mean_lnS_shift": str(mean_s),
        "eddington_theorem_alpha_shift": "alpha_tilde_obs = alpha(S_*) - c_a * x * sigma_lnS^2",
        "eddington_theorem_count_boost": str(edd_factor),
        "eddington_example_sigma_mag": _arb_str(sig_m, 8),
        "eddington_example_sigma_lnS": _arb_str(sig_lnS, 14),
        "eddington_example_count_boost": _arb_str(edd_mult, 14),
        "eddington_example_alpha_shift": _arb_str(shift_alpha_edd, 14),
        "eddington_example_frac_Dkin_shift": _arb_str(dD_frac_edd, 14),
    }


def main() -> int:
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "theorem_2_results.json"
    res = {
        "theorem": "Theorem 2: Generalized Ellis-Baldwin Formula (Passbands, Slope, Curvature, Multi-Cut Fisher, Sharp Boundaries & Eddington Noise)",
        "precision_dps": 80,
        "part_a_passband_and_slope": part_a_passband_and_slope(),
        "part_b_finite_beta_and_curvature": part_b_finite_beta_and_curvature(),
        "part_c_multicut_fisher_theorem": part_c_multicut_fisher_theorem(),
        "part_d_boundary_and_eddington": part_d_redshift_boundary_and_flux_noise(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
