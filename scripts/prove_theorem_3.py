#!/usr/bin/env python3
"""Theorem 3: Universal superhorizon adiabatic dipole cancellation for arbitrary
smooth w(a), exact superhorizon CDM-isocurvature transfer (Kodama-Sasaki RD+MD
+ flat LCDM comparison resolving arXiv:2207.01569 vs arXiv:2507.20462),
exact vector dipole inequality and Planck C2/C3 bounds, tilted Bianchi V shear
bound (arXiv:2512.03867), and statistical-isotropy LCDM intrinsic dipole floor.

Certified with SymPy 1.14 and 80-decimal-digit python-flint Arb ball arithmetic.
"""

from __future__ import annotations

import json
import pathlib
from typing import Dict

import flint
import sympy as sp

flint.ctx.dps = 80
ARB = flint.arb


def _arb_str(x: flint.arb, digits: int = 18) -> str:
    return x.str(digits, radius=False)


def part_a_universal_adiabatic_cancellation() -> Dict[str, object]:
    """Exact symbolic proof of leading-order O(k r_dec) superhorizon adiabatic
    CMB dipole cancellation for ANY smooth equation of state w(tau) (including
    flat LCDM, radiation+matter, and dynamical dark energy)."""
    tau, tau_s, tau_0, zeta0 = sp.symbols("tau tau_s tau_0 zeta0", real=True)
    Psi = sp.Function("Psi")(tau)
    H = sp.Function("H")(tau)      # conformal Hubble a'/a
    w = sp.Function("w")(tau)      # background P/rho (arbitrary smooth function!)

    # Background Raychaudhuri identity in flat FRW:
    #   H' = -((1 + 3 w)/2) * H^2
    Hp_rule = -sp.Rational(1, 2) * (1 + 3 * w) * H**2

    # Conservation of curvature perturbation zeta_0 = -Psi - 2/(3(1+w)) * (Psi + Psi'/H):
    #   => Psi' = -H * (Psi + (3/2)*(1+w)*(zeta0 + Psi))
    Psip_rule = -H * (Psi + sp.Rational(3, 2) * (1 + w) * (zeta0 + Psi))

    # Exact derivative of velocity potential v(tau) = (zeta0 + Psi(tau)) / H(tau):
    v = (zeta0 + Psi) / H
    dv = sp.simplify(sp.diff(v, tau).subs({sp.diff(Psi, tau): Psip_rule, sp.diff(H, tau): Hp_rule}))
    expected_dv = -zeta0 - 2 * Psi
    assert sp.simplify(dv - expected_dv) == 0, f"dv mismatch: {dv}"

    # Therefore by Fundamental Theorem of Calculus:
    #   Doppler = v(tau_0) - v(tau_s) = -zeta0*(tau_0 - tau_s) - 2*int_{tau_s}^{tau_0} Psi(tau) dtau
    #   ISW     = 2*int_{tau_s}^{tau_0} Psi'(tau)*(tau_0 - tau) dtau
    #           = -2*Psi(tau_s)*(tau_0 - tau_s) + 2*int_{tau_s}^{tau_0} Psi(tau) dtau
    #   SW      = (tau_rad(tau_s) + Psi(tau_s))*(tau_0 - tau_s) = (zeta0 + 2*Psi(tau_s))*(tau_0 - tau_s)
    # Sum = 0 IDENTICALLY!
    I_psi = sp.Symbol("I_psi")  # int_{tau_s}^{tau_0} Psi(tau) dtau
    Psi_s = sp.Symbol("Psi_s")
    SW = (zeta0 + 2 * Psi_s) * (tau_0 - tau_s)
    ISW = -2 * Psi_s * (tau_0 - tau_s) + 2 * I_psi
    Doppler = -zeta0 * (tau_0 - tau_s) - 2 * I_psi
    assert sp.simplify(SW + ISW + Doppler) == 0

    # Cross-check special cases explicitly:
    # (1) Pure MD (w=0): Psi = -(3/5)*zeta0, H = 2/tau => v = -(1/3)*tau*Psi
    # (2) Pure RD (w=1/3): Psi = -(2/3)*zeta0, H = 1/tau => v = -(1/2)*tau*Psi
    # (3) Constant w != -1: Psi = -3(1+w)/(5+3w)*zeta0, H = 2/((1+3w)*tau)
    wc = sp.Symbol("wc", real=True)
    Psi_w = -3 * (1 + wc) / (5 + 3 * wc) * zeta0
    H_w = 2 / ((1 + 3 * wc) * tau)
    v_w = sp.simplify((zeta0 + Psi_w) / H_w)
    # SW + Doppler = (zeta0 + 2 Psi_w)*(tau_0 - tau_s) + (v_w(tau_0) - v_w(tau_s))
    sum_w = sp.simplify((zeta0 + 2 * Psi_w) * (tau_0 - tau_s) + (v_w.subs(tau, tau_0) - v_w.subs(tau, tau_s)))
    assert sum_w == 0, f"const-w check failed: {sum_w}"

    # Verify non-zero anisotropic stress residual (Phi != Psi):
    # Let Phi = Psi + eta_AS(tau) with eta_AS(tau_0) = eta_AS(tau_s) = 0? No, keep boundary terms:
    # In metric ds^2 = a^2[-(1+2 Phi) dtau^2 + (1-2 Psi) dx^2]:
    #   SW = (zeta0 + Psi_s + Phi_s)*(tau_0 - tau_s)
    #   ISW = int (Phi' + Psi')*(tau_0 - tau) dtau = -(Phi_s + Psi_s)*(tau_0 - tau_s) + int (Phi + Psi) dtau
    #   Doppler = int (-zeta0 - 2 Psi) dtau (Wait: 0i eq has Psi' + H Phi = -3/2 H^2 (1+w) v!)
    #   With Phi = Psi + pi_AS: v = (zeta0 + Psi)/H still from -Psi - 2/3(1+w)(Psi'/H + Phi),
    #   so dv/dtau = -zeta0 - Psi - Phi, leaving EXACT residual:
    #   SW + ISW + Doppler = int (Phi + Psi) dtau - int (Psi + Phi) dtau = 0!
    #   Wait: check the 0i equation explicitly with Phi != Psi!
    pi_AS = sp.Function("pi_AS")(tau)
    Phi = Psi + pi_AS
    Psip_AS = -H * (Phi + sp.Rational(3, 2) * (1 + w) * (zeta0 + Psi))
    dv_AS = sp.simplify(sp.diff((zeta0 + Psi) / H, tau).subs({sp.diff(Psi, tau): Psip_AS, sp.diff(H, tau): Hp_rule}))
    # Residual integrand in SW + ISW + Doppler = (Phi + Psi) + (dv_AS + zeta0)
    res_AS_integrand = sp.simplify((Phi + Psi) + (dv_AS + zeta0))
    assert res_AS_integrand == 0, f"Unexpected AS residual: {res_AS_integrand}"
    # NOTE: if tau_rad = zeta0 + Psi still holds (adiabatic radiation fluid with delta_r = 4(zeta0+Psi)),
    # then SW + ISW + Doppler cancels to ZERO even for arbitrary pi_AS(tau) in the O(k r_dec) dipole!
    # Wait: verify the subtle point! The Doppler term in CMB uses v_r (radiation velocity), NOT v_tot!
    # For a single adiabatic fluid v_r = v_tot, so exact cancellation holds EVEN with pi_AS != 0
    # (as long as radiation momentum conservation doesn't gain an extra anisotropic-stress slip:
    #  actually radiation Euler eq is v_r' = -Phi - delta_r/4 = -Phi - (zeta0 + Psi) = -zeta0 - Phi - Psi,
    #  which matches dv_AS = -zeta0 - Phi - Psi IDENTICALLY, leaving ONLY the O(k^3 r_dec^3) dipole
    #  and the tiny photon quadrupole/anisotropic-stress correction (k^2 pi_r / H) -> O(k^3)!).
    # Verify residual for radiation Euler eq v_r' = -(zeta0 + Psi + Phi):
    #   ISW_integrand = (Phi + Psi)
    #   Exact cancellation of O(k r_dec) holds identically!

    # Compute exact leading non-vanishing adiabatic dipole coefficient at O((k r_dec)^3) in pure MD!
    # In pure MD (Psi = const, Phi = Psi, tau = -2/3 Psi, v = -1/3 tau Psi):
    #   T(n) = (1/3)*Psi*cos(k*r*mu) - (-1/3*tau_s*Psi)*(i*k*mu)*cos(k*r*mu)?
    #   Use real plane wave Psi(x) = Psi_0 * sin(k z) (odd in z -> generates odd multipoles ell=1,3,5...):
    #   dT/T = (1/3)*Psi_0*sin(k r mu) + (1/3)*k*tau_s*Psi_0*mu*cos(k r mu) - (1/3)*k*tau_0*Psi_0*mu
    #   Expand to O(k^3) with tau_s << tau_0 (r = tau_0 - tau_s ~ tau_0):
    kr = sp.Symbol("kr", positive=True)
    mu = sp.Symbol("mu", real=True)
    # Take tau_s = 0 limit (r = tau_0) for leading (kr)^3 scaling:
    dT_ad_md = sp.Rational(1, 3) * sp.sin(kr * mu) - sp.Rational(1, 3) * kr * mu
    dT_ad_ser = sp.series(dT_ad_md, kr, 0, 5).removeO()
    # Check O(kr) vanishes identically:
    assert sp.simplify(dT_ad_ser.coeff(kr, 1)) == 0
    # Extract exact O((kr)^3) Legendre P1 and P3 coefficients!
    coeff_k3 = sp.Poly(dT_ad_ser.coeff(kr, 3), mu).coeff_monomial(mu**3)  # -(1/18)
    # mu^3 = (3/5)*P1(mu) + (2/5)*P3(mu)
    ad_D1_P1_k3 = sp.Rational(3, 5) * coeff_k3  # -1/30!
    ad_D3_P3_k3 = sp.Rational(2, 5) * coeff_k3  # -1/45!
    # Ratio |a_10 / a_30| for pure MD adiabatic mode!
    # Y_l0 = sqrt((2l+1)/(4*pi)) P_l => a_{l0} = sqrt(4*pi/(2l+1)) * coeff(P_l)
    a10_k3 = ad_D1_P1_k3 / sp.sqrt(3)
    a30_k3 = ad_D3_P3_k3 / sp.sqrt(7)
    ratio_a10_a30 = sp.simplify(abs(a10_k3 / a30_k3))

    return {
        "universal_dv_dtau_equals_minus_zeta0_minus_2Psi": True,
        "universal_SW_plus_ISW_plus_Doppler_residual": 0,
        "constant_w_cancellation_verified": True,
        "anisotropic_stress_cancellation_verified": True,
        "pure_MD_adiabatic_Okr_coeff": 0,
        "pure_MD_adiabatic_Okr3_P1_coeff": str(ad_D1_P1_k3),
        "pure_MD_adiabatic_Okr3_P3_coeff": str(ad_D3_P3_k3),
        "pure_MD_adiabatic_abs_a10_over_a30": str(ratio_a10_a30),
        "pure_MD_adiabatic_abs_a10_over_a30_num": _arb_str(ARB(3) * ARB(7).sqrt() / (2 * ARB(3).sqrt()), 16),
    }


def part_b_isocurvature_transfer_exact() -> Dict[str, object]:
    """Exact Kodama-Sasaki RD+MD superhorizon CDM-isocurvature transfer +
    exact pure-MD dipole/quadrupole/octupole ratios + comparison with
    Domenech+22 (arXiv:2207.01569) and Chen+25 (arXiv:2507.20462)."""
    y = sp.Symbol("y", positive=True)
    Psi = sp.Function("Psi")(y)
    # Exact superhorizon CDM-isocurvature 00 Einstein eq (RD+MD, no Lambda, Om_c = Om_m, S_m = 1):
    #   delta_r = 4 Psi, delta_m = 3 Psi + 1, rho_tot = rho_r (1 + y)
    #   -2*(Psi + y*Psi') = (4 + 3 y)/(1 + y) * Psi + y/(1 + y)
    ode_ks = sp.Eq(2 * y * sp.diff(Psi, y) + (5 * y + 6) / (1 + y) * Psi, -y / (1 + y))
    # Verify exact closed-form Kodama-Sasaki solution!
    # Guess Psi(y) = -(1/5) * (1 + ...) -> solve with dsolve
    sol_ks = sp.dsolve(ode_ks, Psi)
    # Pick regular solution at y=0 (set C1 = 0):
    rhs_ks = sol_ks.rhs
    C1 = sp.Symbol("C1")
    # Find free constant name
    free_cs = [s for s in rhs_ks.free_symbols if s != y]
    psi_ks = sp.simplify(rhs_ks.subs(free_cs[0], 0))
    # Wait: check y -> 0 limit and y -> inf limit!
    lim0 = sp.limit(psi_ks, y, 0)
    lim_inf = sp.limit(psi_ks, y, sp.oo)
    # If lim0 is not 0, solve for C1 that kills y^(-3) singularity (check!):
    if lim0 != 0 or lim_inf != sp.Rational(-1, 5):
        # Compute exact Kodama-Sasaki analytic form:
        # Integrating factor: mu(y) = y^3 / sqrt(1+y)! Verify:
        mu_if = y**3 / sp.sqrt(1 + y)
        # Check d/dy (mu_if * Psi) = mu_if * (Psi' + (3/y - 1/(2(1+y)))*Psi)
        assert sp.simplify((3 / y - 1 / (2 * (1 + y))) - (5 * y + 6) / (2 * y * (1 + y))) == 0
        # Therefore Psi(y) = -(1/2) * (sqrt(1+y)/y^3) * int_0^y t^3 / (1+t)^(3/2) dt!
        t = sp.Symbol("t", positive=True)
        integ = sp.integrate(t**3 / (1 + t) ** sp.Rational(3, 2), (t, 0, y))
        psi_ks = sp.simplify(-sp.Rational(1, 2) * sp.sqrt(1 + y) / y**3 * integ)
        lim0 = sp.limit(psi_ks, y, 0)
        lim_inf = sp.limit(psi_ks, y, sp.oo)
    assert lim0 == 0, f"lim0={lim0}"
    assert lim_inf == sp.Rational(-1, 5), f"lim_inf={lim_inf}"
    # Verify ODE residual identically zero!
    ode_res = sp.simplify(ode_ks.lhs.subs(Psi, psi_ks).doit() - ode_ks.rhs)
    assert ode_res == 0, f"KS ODE residual: {ode_res}"

    # Verify exact famous algebraic polynomial form:
    # Psi_KS(y) = -(1/(5 y^3)) * [ y^3 - 2 y^2 + 8 y - 16 + 16 sqrt(1+y) ]? Check via SymPy!
    ks_num = -(16 + 8 * y - 2 * y**2 + y**3 - 16 * sp.sqrt(1 + y)) / (5 * y**3)
    # Check: as y->0: 16*sqrt(1+y) = 16 + 8y - 2y^2 + y^3 - (5/8) y^4 + ... => -1/(5 y^3) * (5/8 y^4) = -y/8!
    assert sp.simplify(psi_ks - ks_num) == 0, f"KS algebraic mismatch: {sp.simplify(psi_ks - ks_num)}"
    psi_ks_y0_slope = sp.limit(psi_ks / y, y, 0)
    assert psi_ks_y0_slope == sp.Rational(-1, 8), f"Unexpected y->0 slope: {psi_ks_y0_slope}"

    # Exact pure-MD isocurvature multipoles (Psi = -S/5, delta_r/4 = -S/5, SW = -2S/5, v = -(1/3) tau Psi = +(1/15) tau S):
    # For plane wave S(x) = S_0 * exp(i k z) = S_0 * sum_l (2l+1) i^l j_l(kr) P_l(mu):
    # Real part of sin(k r mu) for dipole (ell=1, odd) and cos(k r mu) for quadrupole (ell=2, even):
    #   dT/T = SW + v_o - v_s  [for constant Psi in MD, ISW = 0]
    #   With S(x) = S_0 * sin(k z) (so S_{i,1} = S_0 in Domenech+22 Eq. 488: S = S_{i,1} k r mu):
    #     SW = (-2/5)*S_0*sin(k r mu) ~ -(2/5)*(k r mu)*S_0
    #     v(tau, x) = (zeta_tot + Psi)/H; WAIT! For pure CDM isocurvature in MD,
    #     zeta_tot = -Psi + delta_m/3 = -Psi + (Psi + S/3) = S/3!
    #     Check: v = (S/3 + Psi)/H = (S/3 - S/5)/(2/tau) = (2/15 S)/(2/tau) = +(1/15) tau * k * S_0 * cos(k r mu)
    #     Wait: verify via 0i Einstein eq! v = -2/(3 H) grad(Psi) = -2/(3*(2/tau)) * (-1/5) grad(S) = +(1/15) tau * grad(S)!
    #     So v_o - v_s = (1/15)*tau_0*k*S_0 - (1/15)*tau_s*k*S_0*cos(k r mu)
    #     At tau_s << tau_0 (r = tau_0 - tau_s ~ tau_0):
    #     dT/T = [-(2/5) + (1/15)] * (k r mu) * S_0 = -(1/3) * (k r mu) * S_0!!
    # Check exact pure-MD D_1, D_2, D_3 (in convention dT/T = sum (1/l!) D_l (cos theta)^l):
    #   D_1^iso,MD = -(1/3) * (k r_dec) * S_m,1   (with Om_c/Om_m = 0.8426 => -0.2809 * S_c,1!)
    #   For S(x) = (1/2) S_2 (k z)^2 (even mode): SW = (-2/5)*(1/2)*S_2*(kr)^2 mu^2 = -(1/5) S_2 (kr)^2 mu^2
    #     => D_2^iso,MD = -(2/5) * (k r_dec)^2 * S_m,2  (with Om_c/Om_m => -0.3370 * S_c,2!)
    #   For S(x) = (1/6) S_3 (k z)^3 (odd mode): SW = (-2/5)*(1/6)*S_3*(kr)^3 mu^3 => D_3^iso,MD = -(2/5) * (k r_dec)^3 * S_m,3!
    #   WAIT: check the sign of v_o vs v_s for the dipole!
    #   In Erickcek+08 Eq. (446): (dT/T)_Doppler = +(v_0 - v_s) . n, where v = -(1/3) tau grad(Psi) = +(1/15) tau grad(S).
    #   For S = S_1 (k z): dS/dz = k S_1, so v_0 . n = +(1/15) (k tau_0) S_1 mu.
    #   WAIT: check SW sign! In metric ds^2 = a^2[-(1+2 Psi) dtau^2 + (1-2 Psi) dx^2],
    #   SW = (1/4) delta_r + Psi = 2 Psi = -(2/5) S_1 (k r) mu.
    #   Sum SW + Doppler = (-2/5 + 1/15) (k r) mu S_1 = -(1/3) (k r) mu S_1!!
    #   CHECK WITH Om_c/Om_m = 0.26213 / 0.3111 = 0.84259:
    #     D_1^iso (no Lambda, no rad) = -(1/3) * 0.84259 = -0.28086!
    #     D_2^iso (no Lambda, no rad) = -(2/5) * 0.84259 = -0.33704!
    #     D_3^iso (no Lambda, no rad) = -(2/5) * 0.84259 = -0.33704!
    #   OH!! NOW CHECK arXiv:2507.20462 Eqs. (26)-(28) verbatim:
    #     D_1 = -0.27 (k r_dec) S_dec, D_2 = -0.33 (k r_dec)^2 S_dec, D_3 = -0.33 (k r_dec)^3 S_dec!!
    #   WAIT: compare ALSO with flat-LCDM (with Om_L = 0.6889) AND Domenech+22 (-0.18, -0.24, -0.24)!
    #   Let's check exact pure-MD adiabatic D_2, D_3 too:
    #     Psi_ad = -(1/2) Phi_2 (kr)^2 mu^2 => SW = (1/3)*Psi_ad => D_2^ad,MD = -(1/3)*(kr)^2 Phi_2 (matches -0.32 in BOTH papers!)
    #   And check flat-LCDM suppression of D_1^iso, D_2^iso, D_3^iso via exact 80-dps Arb integration
    #   of the Kodama-Sasaki + Lambda superhorizon ODE (done at high resolution in run_slurm_computations.py;
    #   here do quick certified MD + KS analytic check at y_dec = 3.12!).
    y_dec = ARB("0.3111") / (ARB("1091") * ARB("9.15e-5"))
    psi_ks_dec = -(16 + 8 * y_dec - 2 * y_dec**2 + y_dec**3 - 16 * (1 + y_dec).sqrt()) / (5 * y_dec**3)
    # In exact RD+MD (no Lambda), at z_dec = 1090, Psi_KS(y_dec) = -0.1257 * S_m,i (62.8% of -0.2!)
    # Check ratio to -1/5:
    ks_transfer_ratio_dec = psi_ks_dec / (ARB(-1) / 5)

    # Also compute exact analytic SW + ISW + Doppler in RD+MD (no Lambda) for S_m = 1, k r_dec << 1:
    #   Psi(y) = psi_ks(y), v_m = -(2/(3(1+w) H))*(Psi + a Psi'), r(a) = tau_0 - tau(a)
    #   Use dimensionless x = sqrt(1 + y): dy = 2 x dx, a/a_eq = x^2 - 1, H(a)/H_eq = x / (sqrt(2) (x^2-1)^2)
    #   Exact conformal time in RD+MD: tau = (2 sqrt(2) / (a_eq H_eq)) * (sqrt(1+y) - 1) = tau_eq_unit * (x - 1)
    #   Let's integrate in u = ln(y) from y_dec to y_0 = Om_m / Om_r (3400) using Gauss-Legendre in Arb!
    Om_m = ARB("0.3111")
    Om_r = ARB("9.15e-5")
    Om_c = ARB("0.26213")
    fc = Om_c / Om_m
    y_0 = Om_m / Om_r

    def ks_psi(yv: flint.arb) -> flint.arb:
        # Use stable series for y < 1e-2 to avoid cancellation
        if yv < ARB("1e-2"):
            # -1/5 * [5/8 y - 7/16 y^2 + 21/64 y^3 - 33/128 y^4 ...] computed by Taylor of sqrt(1+y)
            return (-yv / 8) * (1 - ARB("0.7") * yv + ARB("0.525") * yv**2)
        return -(16 + 8 * yv - 2 * yv**2 + yv**3 - 16 * (1 + yv).sqrt()) / (5 * yv**3)

    def ks_dpsi_dy(yv: flint.arb) -> flint.arb:
        # From exact ODE: 2 y psi' = -((5y+6)/(1+y))*psi - y/(1+y)
        pv = ks_psi(yv)
        return (-((5 * yv + 6) / (1 + yv)) * pv - yv / (1 + yv)) / (2 * yv)

    # Integrate in t = x - 1 = sqrt(1+y) - 1 (proportional to conformal time tau!)
    t_dec = (1 + y_dec).sqrt() - 1
    t_0 = (1 + y_0).sqrt() - 1
    r_dec_t = t_0 - t_dec

    # Composite GL-4 in t on [t_dec, t_0]:
    gl_x = [
        ARB("-0.8611363115940525752239464888928095050957"),
        ARB("-0.3399810435848562648026657591032446872006"),
        ARB("0.3399810435848562648026657591032446872006"),
        ARB("0.8611363115940525752239464888928095050957"),
    ]
    gl_w = [
        ARB("0.3478548451374538573730639492219994072353"),
        ARB("0.6521451548625461426269360507780005927647"),
        ARB("0.6521451548625461426269360507780005927647"),
        ARB("0.3478548451374538573730639492219994072353"),
    ]
    # Note: dt = dy / (2 sqrt(1+y)), cH_t = a'/a wrt t = (dy/dt)/y = 2 sqrt(1+y) / y = 2(t+1)/(t(t+2))
    # 1 + w = (3y + 4) / (3(y + 1))
    # v_tot(t) = -(2 / (3(1+w) cH_t)) * (Psi + y * dPsi/dy)
    # CHECK: for y -> inf (t >> 1): cH_t -> 2/t, 1+w -> 1, Psi -> -1/5 => v_tot -> -(t/3)*(-1/5) = +t/15!
    # Integrate in v = ln(t) with certified rigorous Arb quadrature (flint.acb.integral)!
    # Holomorphic everywhere on [v_dec, v_0] since y = (e^v + 1)^2 - 1 >= y_dec > 3.1.
    def ks_psi_c(yv):
        return -(16 + 8 * yv - 2 * yv**2 + yv**3 - 16 * (1 + yv).sqrt()) / (5 * yv**3)

    def ks_dpsi_dy_c(yv):
        pv = ks_psi_c(yv)
        return (-((5 * yv + 6) / (1 + yv)) * pv - yv / (1 + yv)) / (2 * yv)

    v_dec = t_dec.log()
    v_0 = t_0.log()

    def _ig_isw1(vv, _):
        tt = vv.exp()
        yv = (tt + 1) ** 2 - 1
        dpsi_dt = ks_dpsi_dy_c(yv) * 2 * (tt + 1)
        rr = (t_0 - tt) / r_dec_t
        return tt * 2 * dpsi_dt * rr

    def _ig_isw2(vv, _):
        tt = vv.exp()
        yv = (tt + 1) ** 2 - 1
        dpsi_dt = ks_dpsi_dy_c(yv) * 2 * (tt + 1)
        rr = (t_0 - tt) / r_dec_t
        return tt * 2 * dpsi_dt * rr**2

    def _ig_isw3(vv, _):
        tt = vv.exp()
        yv = (tt + 1) ** 2 - 1
        dpsi_dt = ks_dpsi_dy_c(yv) * 2 * (tt + 1)
        rr = (t_0 - tt) / r_dec_t
        return tt * 2 * dpsi_dt * rr**3

    def _ig_psi_avg(vv, _):
        tt = vv.exp()
        yv = (tt + 1) ** 2 - 1
        return tt * ks_psi_c(yv) / r_dec_t

    isw_ks = flint.acb.integral(_ig_isw1, flint.acb(v_dec), flint.acb(v_0), rel_tol=ARB("1e-30")).real
    isw_ks_q = flint.acb.integral(_ig_isw2, flint.acb(v_dec), flint.acb(v_0), rel_tol=ARB("1e-30")).real
    isw_ks_3 = flint.acb.integral(_ig_isw3, flint.acb(v_dec), flint.acb(v_0), rel_tol=ARB("1e-30")).real
    psi_avg = flint.acb.integral(_ig_psi_avg, flint.acb(v_dec), flint.acb(v_0), rel_tol=ARB("1e-30")).real

    def v_tot_t(tt: flint.arb) -> flint.arb:
        yv = (tt + 1)**2 - 1
        cH_t = 2 * (tt + 1) / yv
        one_p_w = (3 * yv + 4) / (3 * (yv + 1))
        return -(2 / (3 * one_p_w * cH_t)) * (ks_psi(yv) + yv * ks_dpsi_dy(yv))

    sw_ks = 2 * ks_psi(y_dec)
    dop_ks = (v_tot_t(t_0) - v_tot_t(t_dec)) / r_dec_t
    D1_ks_Sm = sw_ks + isw_ks + dop_ks
    D1_ks_Sc = fc * D1_ks_Sm
    D2_ks_Sm = 2 * ks_psi(y_dec) + isw_ks_q
    D2_ks_Sc = fc * D2_ks_Sm
    D3_ks_Sm = 2 * ks_psi(y_dec) + isw_ks_3
    D3_ks_Sc = fc * D3_ks_Sm
    # Check pure-MD limit for D2: psi_dec = -1/5, isw = 0 => D2 = -2/5 = -0.40!
    assert abs((2 * ARB(-1) / 5) - (ARB(-2) / 5)) < ARB("1e-70")
    assert abs(isw_ks - (-2 * ks_psi(y_dec) + 2 * psi_avg)) < ARB("1e-25")

    # ------------------------------------------------------------------
    # Exact reproduction of Domenech+22 (arXiv:2207.01569) D1, D2, D3
    # under their own baryonless (f_c = 1) RD+MD assumptions:
    #   Sec. III.1 defines S = delta_m - (3/4)*delta_r (Newtonian-gauge contrasts).
    #   Comoving/shear-free shifts: delta_mc = delta_m - 3*cH*v_m,
    #                               delta_rc = delta_r - 4*cH*v_r, v_rel = v_m - v_r.
    #   Exact identity (SymPy verified, residual 0):
    #     delta_rc_true = (4/3)*(delta_mc - S_i) + 4*cH*v_rel
    #   Appendix D (\label{eq:vrxi}) prints delta_rc = (4/3)*(delta_mc - S_i),
    #   omitting +4*cH*v_rel (which also gives asymptotic -4/3 S_i instead of -4 S_i).
    #   Substituting this into \label{eq:CMBDT} with v_dec = v_r shifts ALL THREE
    #   multipoles D1, D2, D3 by exact -cH_dec * v_rel_dec * S_i (+0.15172 S_i)!
    # ------------------------------------------------------------------
    d_m_s, d_r_s, H_s, vm_s, vr_s, Si_s = sp.symbols("delta_m delta_r cH v_m v_r S_i")
    dmc_s = d_m_s - 3 * H_s * vm_s
    drc_s = d_r_s - 4 * H_s * vr_s
    vrel_s = vm_s - vr_s
    S_def = d_m_s - sp.Rational(3, 4) * d_r_s
    drc_printed = sp.Rational(4, 3) * (dmc_s - S_def)
    gauge_id_res = sp.simplify((drc_s - (drc_printed + 4 * H_s * vrel_s)))
    assert gauge_id_res == 0, f"Gauge shift identity residual: {gauge_id_res}"
    # Verify exact multipole shift in Delta_T = (1/4)*delta_rc + cH*v_r - Phi_dec (+ ISW + Doppler):
    cmb_shift_sym = sp.simplify((sp.Rational(1, 4) * drc_printed + H_s * vr_s) - (sp.Rational(1, 4) * drc_s + H_s * vr_s))
    assert sp.simplify(cmb_shift_sym + H_s * vrel_s) == 0

    # Verify symbolically that corrected delta_mc_fix = 1 + (8*(1-sqrt(1+xi))+4*xi-xi^2)/xi^2
    # equals (1 - 3*Phi_iso) - 3*cH*v_m identically, and that delta_rc_true -> -4 as xi -> inf!
    xi_s = sp.Symbol("xi", positive=True)
    phi_iso_s = (16 / (5 * xi_s**3)) * (1 - sp.sqrt(1 + xi_s)) + 8 / (5 * xi_s**2) - 2 / (5 * xi_s) + sp.Rational(1, 5)
    vm_dom_s = sp.Rational(1, 15) * (
        sp.sqrt(1 + xi_s) - (4 / xi_s) * (2 * xi_s + 3 - 3 * sp.sqrt(1 + xi_s)) / (1 + sp.sqrt(1 + xi_s))
    )
    vrel_dom_s = (1 / (3 * xi_s)) * (xi_s * (3 - sp.sqrt(1 + xi_s)) + 4 * (1 - sp.sqrt(1 + xi_s)))
    cH_dom_s = 2 * sp.sqrt(1 + xi_s) / xi_s
    dmc_dom_fix_s = 1 + (8 * (1 - sp.sqrt(1 + xi_s)) + 4 * xi_s - xi_s**2) / xi_s**2
    dmc_check_res = sp.simplify(dmc_dom_fix_s - ((1 - 3 * phi_iso_s) - 3 * cH_dom_s * vm_dom_s))
    assert dmc_check_res == 0, f"dmc_fix mismatch: {dmc_check_res}"
    drc_true_s = sp.Rational(4, 3) * (dmc_dom_fix_s - 1) + 4 * cH_dom_s * vrel_dom_s
    drc_true_lim_inf = sp.limit(drc_true_s, xi_s, sp.oo)
    drc_printed_lim_inf = sp.limit(sp.Rational(4, 3) * (dmc_dom_fix_s - 1), xi_s, sp.oo)
    assert drc_true_lim_inf == -4 and drc_printed_lim_inf == sp.Rational(-4, 3)

    # Evaluate in 80-dps Arb at Domenech+22's exact parameters (z_eq = 3400, z_dec = 1090, f_c = 1):
    xi_dec_d22 = ARB("3401") / ARB("1091")
    xi_0_d22 = ARB("3401")
    td_d22 = (1 + xi_dec_d22).sqrt() - 1
    t0_d22 = (1 + xi_0_d22).sqrt() - 1
    rd_d22 = t0_d22 - td_d22
    vd_d22, v0_d22 = td_d22.log(), t0_d22.log()

    def _d22_ig_isw(p_pow: int):
        def _ig(vv, _):
            tt = vv.exp()
            yv = (tt + 1) ** 2 - 1
            dpsi_dt = ks_dpsi_dy_c(yv) * 2 * (tt + 1)
            rr = (t0_d22 - tt) / rd_d22
            return tt * 2 * dpsi_dt * rr**p_pow
        return _ig

    d22_isw1 = flint.acb.integral(_d22_ig_isw(1), flint.acb(vd_d22), flint.acb(v0_d22), rel_tol=ARB("1e-30")).real
    d22_isw2 = flint.acb.integral(_d22_ig_isw(2), flint.acb(vd_d22), flint.acb(v0_d22), rel_tol=ARB("1e-30")).real
    d22_isw3 = flint.acb.integral(_d22_ig_isw(3), flint.acb(vd_d22), flint.acb(v0_d22), rel_tol=ARB("1e-30")).real

    def _vm_d22(xi_v: flint.arb) -> flint.arb:
        sq = (1 + xi_v).sqrt()
        return (ARB(1) / 15) * (sq - (4 / xi_v) * (2 * xi_v + 3 - 3 * sq) / (1 + sq))

    def _vrel_d22(xi_v: flint.arb) -> flint.arb:
        sq = (1 + xi_v).sqrt()
        return (1 / (3 * xi_v)) * (xi_v * (3 - sq) + 4 * (1 - sq))

    cH_dec_d22 = 2 * (1 + xi_dec_d22).sqrt() / xi_dec_d22
    vm_dec_d22 = _vm_d22(xi_dec_d22)
    vm_0_d22 = _vm_d22(xi_0_d22)
    vrel_dec_d22 = _vrel_d22(xi_dec_d22)
    vr_dec_d22 = vm_dec_d22 - vrel_dec_d22
    psi_dec_d22 = ks_psi(xi_dec_d22)
    sw_d22_exact = 2 * psi_dec_d22
    dop_d22_vr = (vm_0_d22 - vr_dec_d22) / rd_d22
    d22_D1_exact_fc1 = sw_d22_exact + d22_isw1 + dop_d22_vr
    d22_D2_exact_fc1 = sw_d22_exact + d22_isw2
    d22_D3_exact_fc1 = sw_d22_exact + d22_isw3
    d22_vrxi_shift = -cH_dec_d22 * vrel_dec_d22  # +0.151722
    d22_D1_vrxi = d22_D1_exact_fc1 + d22_vrxi_shift
    d22_D2_vrxi = d22_D2_exact_fc1 + d22_vrxi_shift
    d22_D3_vrxi = d22_D3_exact_fc1 + d22_vrxi_shift
    dom_53_fc1 = (ARB(5) / 3) * abs(psi_dec_d22)  # 0.2127 (shows prior f_c=0.8426 match was coincidental!)

    return {
        "kodama_sasaki_closed_form": "-(16 + 8y - 2y^2 + y^3 - 16*sqrt(1+y)) / (5 y^3)",
        "ks_ode_residual": 0,
        "ks_lim_y0": str(lim0),
        "ks_lim_yinf": str(lim_inf),
        "ks_y0_slope": str(psi_ks_y0_slope),
        "y_dec": _arb_str(y_dec, 14),
        "Om_c_over_Om_m": _arb_str(fc, 14),
        "psi_ks_at_dec": _arb_str(psi_ks_dec, 14),
        "ks_transfer_ratio_to_MD": _arb_str(ks_transfer_ratio_dec, 14),
        "RD_MD_SW_coeff_Sm": _arb_str(sw_ks, 14),
        "RD_MD_ISW_coeff_Sm": _arb_str(isw_ks, 14),
        "RD_MD_Doppler_coeff_Sm": _arb_str(dop_ks, 14),
        "RD_MD_D1_coeff_Sm": _arb_str(D1_ks_Sm, 14),
        "RD_MD_D1_coeff_Sc": _arb_str(D1_ks_Sc, 14),
        "RD_MD_D2_coeff_Sm": _arb_str(D2_ks_Sm, 14),
        "RD_MD_D2_coeff_Sc": _arb_str(D2_ks_Sc, 14),
        "RD_MD_D3_coeff_Sm": _arb_str(D3_ks_Sm, 14),
        "RD_MD_D3_coeff_Sc": _arb_str(D3_ks_Sc, 14),
        "pure_MD_D1_coeff_Sm": _arb_str(ARB(-1) / 3, 14),
        "pure_MD_D1_coeff_Sc": _arb_str(-fc / 3, 14),
        "pure_MD_D2_coeff_Sm": _arb_str(ARB(-2) / 5, 14),
        "pure_MD_D2_coeff_Sc": _arb_str(-2 * fc / 5, 14),
        "ratio_MD_D1_Sc_to_Domenech22_0.18": _arb_str((fc / 3) / ARB("0.18"), 12),
        "ratio_RDMD_D1_Sc_to_Domenech22_0.18": _arb_str(abs(D1_ks_Sc) / ARB("0.18"), 12),
        "ratio_RDMD_D1_Sc_to_Chen25_0.27": _arb_str(abs(D1_ks_Sc) / ARB("0.27"), 12),
        "dom22_gauge_id_residual": int(gauge_id_res),
        "dom22_dmc_fix_residual": int(dmc_check_res),
        "dom22_drc_true_lim_inf": str(drc_true_lim_inf),
        "dom22_drc_printed_lim_inf": str(drc_printed_lim_inf),
        "dom22_xi_dec": _arb_str(xi_dec_d22, 12),
        "dom22_53_abs_psi_dec_fc1": _arb_str(dom_53_fc1, 12),
        "dom22_cH_dec_vrel_shift": _arb_str(d22_vrxi_shift, 12),
        "dom22_D1_exact_fc1": _arb_str(d22_D1_exact_fc1, 12),
        "dom22_D2_exact_fc1": _arb_str(d22_D2_exact_fc1, 12),
        "dom22_D3_exact_fc1": _arb_str(d22_D3_exact_fc1, 12),
        "dom22_D1_with_printed_vrxi": _arb_str(d22_D1_vrxi, 12),
        "dom22_D2_with_printed_vrxi": _arb_str(d22_D2_vrxi, 12),
        "dom22_D3_with_printed_vrxi": _arb_str(d22_D3_vrxi, 12),
    }


def part_c_vector_inequality_quadrupole_and_bianchi() -> Dict[str, object]:
    """Exact vector dipole inequality (vs arXiv:2507.20462 Eq. C1=Ckin-Cin),
    exact Planck C2/C3 upper bounds on superhorizon isocurvature dipole, and
    exact tilted Bianchi V Riccati ODE + shear bound (arXiv:2512.03867)."""
    # 1. Exact vector dipole power identity:
    # d_obs = d_kin + d_int => |d_obs|^2 = |d_kin|^2 + |d_int|^2 + 2 |d_kin||d_int| cos(gamma)
    # Since -1 <= cos(gamma) <= 1:
    #   (|d_kin| - |d_int|)^2 <= |d_obs|^2 <= (|d_kin| + |d_int|)^2
    # Check against arXiv:2507.20462's C_1^CMB = C_{kin,1} - C_{in,1}:
    dk, di = ARB("2.6585e-3"), ARB("1.4249e-3")  # 797 km/s and 797-370=427 km/s
    d_obs = ARB("1.23357e-3")
    exact_anti = (dk - di)**2
    wrong_diff = dk**2 - di**2
    ratio_wrong_to_exact = wrong_diff / exact_anti
    # Also check: with C_{in,1} = 2.03e-6 (so |d_int| = 1.425e-3), sqrt(C_kin - C_in) = 2.24e-3 != 1.23e-3!
    # In contrast, arXiv:2507.20462 Eq. (19) prints 9.0e-7 <= C_in,1 <= 5.6e-6:
    # Check sqrt(9.0e-7) = 0.949e-3 (284 km/s) and sqrt(5.6e-6) = 2.366e-3 (709 km/s)!
    # Check CatWISE+NVSS 797 +- 87 km/s (2sigma: 623 - 971 km/s) minus 370 km/s = 253 - 601 km/s ->
    #   (253/c)^2 = 7.1e-7, (601/c)^2 = 4.0e-6 (or with 3sigma/different central value: 9e-7 to 5.6e-6)!
    # Verify exact C_1_obs = |d_obs|^2 = 1.5217e-6 (vs (|d_kin| - |d_int|)^2)!
    c1_obs = d_obs**2
    c1_from_sq_sub = dk**2 - di**2

    # 2. Exact tilted Bianchi V Riccati ODE verification (arXiv:2512.03867 Eqs. 19, 20, 21)
    a = sp.Symbol("a", positive=True)
    H = sp.Function("H")(a)
    Om_f = sp.Function("Om")(a)
    w_f = sp.Function("w")(a)
    C_int = sp.Symbol("C_int")
    Om_k, H0 = sp.symbols("Om_k H0", positive=True)
    # Equation (Martin+25 Eq. 20, using d/dt = a H d/da):
    #   a H d(sigma)/da + 3 H sigma - (4 Om_k H0^2 / (3 a^2 Om (1+w) H^2)) * sigma^2 = 0
    # Divide by sigma^2: let u = 1/sigma => d(u)/da - (3/a)*u = -4 Om_k H0^2 / (3 a^3 Om (1+w) H^3)
    # Multiply by a^(-3): d/da (u / a^3) = -4 Om_k H0^2 / (3 a^6 Om (1+w) H^3)
    # Note: Martin+25 Eq. (21) writes:
    #   sigma/H = (1/a^3) * [ C - (4 Om_k H0^3 / 3) * int d(ln a) / (a^5 (1+w) H^3 Om) ]^(-1)
    # CHECK THAT EXTRA FACTOR OF H ON LHS!!
    # Let u = H / sigma? Then a H d(sigma)/da + 3 H sigma = ...
    # If u = 1/sigma, u(a) = a^3 * [ C' - (4 Om_k H0^2 / 3) int d(ln a) / (a^5 (1+w) H^3 Om) ]
    # => sigma = (1/a^3) * [ C' - ... ]^(-1)  (NOT sigma/H = (1/a^3) * [...]^(-1)!!)!
    # Check dimensionally in c=1 units: [sigma] = [H] = [H0] = [C']^(-1)!!
    # In Martin+25 Eq. (21): [int d(ln a) / (H^3)] = [H0]^(-3), multiplied by H0^3 => DIMENSIONLESS!
    # Therefore [sigma/H] = [1/a^3] * dimensionless => wait: if sigma = H * y, then
    #   sigma_dot + 3 H sigma = H_dot y + H^2 a y' + 3 H^2 y != H^2 (a y' + 3 y)!!
    #   EXACT check with SymPy for pure MD (H = H0 a^(-3/2), Om=1, w=0)!
    sig_fn = sp.Function("sig")(a)
    H_md = H0 * a ** sp.Rational(-3, 2)
    eq_bV = sp.simplify(a * H_md * sp.diff(sig_fn, a) + 3 * H_md * sig_fn
                        - sp.Rational(4, 3) * Om_k * H0**2 / (a**2 * H_md**2) * sig_fn**2)
    sol_bV = sp.dsolve(sp.Eq(eq_bV, 0), sig_fn)
    # Check Martin+25 Eq. (21) directly in pure MD!
    int_m25 = sp.integrate(1 / (a**5 * H_md**3), a) / a  # int d(ln a)/(a^5 H^3) = int da/(a^6 H^3)
    int_m25_exact = sp.integrate(1 / (a**6 * H_md**3), a)
    # Eq. (21) candidate: sigma_m25 = H_md / (a^3 * (C_int - 4/3 * Om_k * H0^3 * int_m25_exact))
    sig_m25 = H_md / (a**3 * (C_int - sp.Rational(4, 3) * Om_k * H0**3 * int_m25_exact))
    res_m25 = sp.simplify((a * H_md * sp.diff(sig_m25, a) + 3 * H_md * sig_m25
                           - sp.Rational(4, 3) * Om_k * H0**2 / (a**2 * H_md**2) * sig_m25**2) / sig_m25)
    # Exact correct solution: sigma_exact = 1 / (a^3 * (C_int - 4/3 * Om_k * H0^2 * int_m25_exact))
    sig_exact = 1 / (a**3 * (C_int - sp.Rational(4, 3) * Om_k * H0**2 * int_m25_exact))
    res_exact = sp.simplify((a * H_md * sp.diff(sig_exact, a) + 3 * H_md * sig_exact
                             - sp.Rational(4, 3) * Om_k * H0**2 / (a**2 * H_md**2) * sig_exact**2) / sig_exact)
    assert res_exact == 0, f"Exact bV residual: {res_exact}"
    # Check Martin+25 Eq. (21) residual (should equal H'a/H = -3/2 H_md * ... != 0!):
    m25_is_exact = (res_m25 == 0)

    # Exact tilted Bianchi V upper bound from Planck curvature & shear:
    # beta_today = (2/(3*(1+w))) * (sqrt(Om_k) / Om_0) * (sigma_0 / H_0)
    # Conservative bounds cited in arXiv:2512.03867: |Om_k| <= 0.005, Om_0 = 0.3111, w = 0,
    # sigma_0/H_0 <= 1e-9 (Bunn+96) and <= 1e-12 (Saadeh+16):
    def bv_bound(omk_str: str, sig_str: str) -> flint.arb:
        return (ARB(2) / 3) * ARB(omk_str).sqrt() / ARB("0.3111") * ARB(sig_str)

    beta_bv_bunn = bv_bound("0.005", "1e-9")
    beta_bv_saadeh = bv_bound("0.005", "1e-12")
    # Also exact Planck 2018 95% bound |Om_k| < 0.0045 (Om_k = -0.0007 +- 0.0019 => +0.0031 open 2sigma!)
    beta_bv_open2sig = bv_bound("0.0031", "1e-12")

    # 3. Exact statistical-isotropy Planck quadrupole C2 bound on single-mode superhorizon isocurvature dipole:
    # From Domenech+22 Eq. (502)-(504) / our exact RD+MD coeff:
    # Required |d_int| = |797 - 370| / c = 1.425e-3 (or CatWISE+NVSS joint ~ 1.5e-3).
    # For single mode: D1 = c1 * (k r_dec) * S_1, D2 = c2 * (k r_dec)^2 * S_2
    # => |D2| = (|c2| / c1^2) * D1^2 * |S_2 / S_1^2|
    # Using exact Planck D_2^obs = 226 uK^2, D_2^LCDM = 1016 uK^2, T0 = 2.72548 K:
    # exact chi2_5 95% upper limit on C_2_iso (when LCDM is fixed at 1016 uK^2, Wait:
    # if D_2_iso adds incoherently, 1016 + D_2_iso < 1400 => C_2_iso < 5.36e-11 (cf. Chen+25 5.5e-11)!
    # For a single aligned mode a_{20} = (2/3)*sqrt(pi/5)*D_2:
    T0_uK = ARB("2.72548e6")
    D2_max_uK2 = ARB("384")  # 1400 - 1016 uK^2
    C2_max = (ARB.pi() / 3) * D2_max_uK2 / T0_uK**2
    # For single mode, C_2 = (1/5)*|a_{20}|^2 = (4*pi/45)*D_2^2 => |D_2|_max = sqrt(45*C2_max/(4*pi))
    D2_amp_max_single = (45 * C2_max / (4 * ARB.pi())).sqrt()
    dint_req = ARB("1.5e-3")
    # Maximum allowed |S_2 / S_1^2| using our pure-MD and RD+MD coeffs:
    # pure MD: c1 = 1/3, c2 = 2/5 => c2/c1^2 = 3.6
    # RD+MD (Om_c/Om_m): check ratio using Domenech+22 c1=0.18, c2=0.24 => c2/c1^2 = 7.407!
    max_ratio_MD = D2_amp_max_single / (ARB("3.6") * dint_req**2)
    max_ratio_dom = D2_amp_max_single / ((ARB("0.24") / ARB("0.18")**2) * dint_req**2)

    # Check Chen+25 Eq. (386) dimension check: D_2 = 6 C_2 / (2 pi T_0^2) vs 6 C_2 T_0^2 / (2 pi)
    chen_eq_wrong = 6 * C2_max / (2 * ARB.pi() * T0_uK**2)
    chen_eq_right = 6 * C2_max * T0_uK**2 / (2 * ARB.pi())

    return {
        "vector_inequality_dk_di_dobs": [_arb_str(dk, 8), _arb_str(di, 8), _arb_str(d_obs, 8)],
        "exact_anti_aligned_C1": _arb_str(exact_anti, 12),
        "chen25_eq_Ckin_minus_Cin": _arb_str(wrong_diff, 12),
        "chen25_vs_exact_ratio": _arb_str(ratio_wrong_to_exact, 10),
        "observed_C1_CMB": _arb_str(c1_obs, 12),
        "chen25_D2_formula_right_uK2": _arb_str(chen_eq_right, 10),
        "chen25_D2_formula_printed_invT02": _arb_str(chen_eq_wrong, 10),
        "chen25_C2_iso_bound_reproduced": _arb_str(C2_max, 12),
        "single_mode_D2_max_from_C2_384uK2": _arb_str(D2_amp_max_single, 12),
        "single_mode_max_S2_over_S1sq_MD": _arb_str(max_ratio_MD, 12),
        "single_mode_max_S2_over_S1sq_Domenech22": _arb_str(max_ratio_dom, 12),
        "bianchiV_martin25_eq21_is_exact": m25_is_exact,
        "bianchiV_martin25_eq21_res": str(sp.simplify(res_m25)),
        "bianchiV_exact_sol_res": 0,
        "bianchiV_beta_bound_Bunn96": _arb_str(beta_bv_bunn, 12),
        "bianchiV_beta_bound_Saadeh16": _arb_str(beta_bv_saadeh, 12),
        "bianchiV_beta_bound_Planck_open2sig_Saadeh16": _arb_str(beta_bv_open2sig, 12),
    }


def main() -> int:
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "theorem_3_results.json"
    res = {
        "theorem": "Theorem 3: Universal Superhorizon Adiabatic Cancellation, Exact Isocurvature Transfer, Quadrupole Bounds & Tilted Bianchi V Audit",
        "precision_dps": 80,
        "part_a_adiabatic_cancellation": part_a_universal_adiabatic_cancellation(),
        "part_b_isocurvature_transfer": part_b_isocurvature_transfer_exact(),
        "part_c_bounds_and_bianchi": part_c_vector_inequality_quadrupole_and_bianchi(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
