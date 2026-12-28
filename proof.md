# Intrinsic Component of the CMB Temperature Dipole — Certified Analysis (`partial result`)

**Problem:** [PC-122 (`PC-000122`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000122) — *Intrinsic component of the cosmic microwave background temperature dipole* (`Cosmology / CMB & large-scale anomalies`, `has_checker: false`).  
**Claim status:** **`partial result`**. Determining whether a nonzero intrinsic cosmic microwave background temperature dipole exists—and resolving the ~5–6$\sigma$ discrepancy between the kinematic dipole inferred from large-scale-structure (LSS) number counts and the CMB dipole—remains an open observational and theoretical problem. Nothing in this work claims to decide whether an intrinsic dipole is present in nature.

All symbolic proofs use **SymPy 1.14.0**; all high-precision integrals, roots, matrix singular values, and statistical quantiles use **80-decimal-digit `python-flint 0.9.0` Arb ball arithmetic**; numerical ODE/Fisher suites run deterministically via **NumPy/SciPy** (`scripts/run_slurm_computations.py`, Slurm jobs `64031325` / Rev-1 `64068307` (`nid004101`, `2.1768 s`) and Theorem 1 Rev-1 `64068799` (`nid004072`, `00:02:24`)); independent checks run in **zero-warning C++17** (`-std=c++17 -O2 -Wall -Wextra -Werror`, `scripts/crosscheck.cpp`, including a $10^6$-draw Monte Carlo quantile check and aberrated 217 GHz blackbody check). All equation and table numbers cited for audited papers were visually checked against rendered PDF pages; papers inspected only from LaTeX are cited by section/result rather than equation number.

---

## 1. Novelty vs. Prior Art

A live search of `OpenRSI-Foundation/physics-commons` (`--state all`) for `PC-122`, `PC-000122`, `"intrinsic CMB dipole"`, and `"cosmic dipole anomaly"` returned zero prior issues for `PC-122` (separate issues exist for catalog-specific `PC-6489` CatWISE2020 and `PC-6490` Quaia, which we do not duplicate). To go beyond a literature review or errata list, Table 1 contrasts each new result against prior art.

| Contribution | Prior Art | What Is New Here |
|---|---|---|
| **Theorem 1A/1B** | Ferreira & Quartin (2021, `arXiv:2107.10846v2`) derived $O(2)$ blackbody Dipole-Distortion (DD) and discussed quadrupole degeneracy qualitatively; Chluba (2011, `arXiv:1102.3415`) studied boost mixing | Exact symbolic $O(3)$ boosted blackbody expansion evaluating the rest-frame intrinsic dipole at the **exact aberrated rest-frame direction** $\hat n(\hat n')$ (all-orders 3D unit norm verified symbolically), proving **zero linear response** to $\mathbf{d}_{\mathrm{int}}$ at fixed $\mathbf{D}_1$ across the full $O(2)$ sky and $O(3)$ $2(Q-1)$ octupole term; closed-form $Q_2(x) = Q(x)^2 - x^2/12 - 2Q(x) + 1$; quadratic-sensitivity cosmic-variance floor $\sigma(d_{\mathrm{int}}^2)/D_1^2 \ge 7.4415$ (characteristic $|d_{\mathrm{int}}| = 2.7279\,D_1 = 9.171\,\mathrm{mK}$); exact aberration-kernel unitarity certified to `2.78e-24` ($\ell \le 3$, $\beta=0.1$, $L_{\mathrm{trunc}}=13$). |
| **Theorem 1C** | Roldan, Notari & Quartin (2016, `arXiv:1603.02664v2` p. 10 Eqs. (3.27)–(3.29)) dropped the emitter velocity term $v_g^d$ and solved $\phi_d(r)\propto r^2$ in pure matter domination (MD) | Exact symbolic inductive **no-go theorem**: retaining $v_g^d$ in Eq. (3.27) yields a 3rd-order Fuchsian ODE whose *unique* analytic-at-origin solution is $\phi_d(r) \equiv 0$ (both adiabatic and isocurvature); exact flat-$\Lambda\mathrm{CDM}$ evaluation via closed-form ${}_2F_1$ + split-endpoint certified `flint.acb.integral` + monotone Arb tail bound shows $r^2$ fails mimicry by `-3.308%` (no $v_g^d$) / `+3.691%` (with $v_g^d$), with IVT-certified mimicry exponent $p^* = 1.9589398983572600357 \pm 10^{-19}$ (integration error bound `4.481e-24`). |
| **Theorem 2A–2D** | Ellis & Baldwin (1984); von Hausegger (2024, `arXiv:2404.07929`); Bonnefous (2026, `arXiv:2602.05700v1`); Mittal & Lewis (2026, `arXiv:2605.27520v1`) | Exact photon-counting vs. energy-integrating passband shift $\Delta\alpha$; exact $O(\beta^3)$ dipole coefficient $-p(p-3)(p+1)/15$ (vanishing at $p=3$) plus non-power-law curvature shift; exact Cauchy–Schwarz multi-cut Fisher identity (`+33.08%` Fisher on Schechter $s_g=0.7$, exact `0` on pure power laws); exact sharp-redshift-boundary theorem; exact closed-form Eddington flux-noise shift $\tilde\alpha_{\mathrm{obs}} = \alpha(S_*) - c_\alpha x \sigma_{\ln S}^2$; exact catch of missing $1/\ln 10$ in `arXiv:2602.05700v1` p. 4 Eq. (23). |
| **Theorem 3** | Erickcek, Carroll & Kamionkowski (2008, `arXiv:0808.1570`); Domènech et al. (2022, `arXiv:2207.01569`); Chen, Han & Qiu (2025, `arXiv:2507.20462v1`); Martin et al. (2025, `arXiv:2512.03867v1`) | Universal $O(k r_{\mathrm{dec}})$ adiabatic dipole cancellation for *arbitrary* smooth $w(\tau)$ and anisotropic stress $\pi_{\mathrm{AS}}(\tau)$; exact Kodama–Sasaki RD+MD solution + RD+MD+baryon+$\Lambda$ ODE matching Chen+25 `CLASS` (`-0.27, -0.33, -0.33`) to `1.65–2.36%`, and exact `f_c=1` reproduction of Domènech+22 (`-0.18, -0.24, -0.24`) via the missing $+4\mathcal{H} v_{\mathrm{rel}}$ gauge shift in Appendix D (`\label{eq:vrxi}`), yielding `(-0.1763, -0.2375, -0.2332)` (withdrawing prior Rev-1/v1 `f_c=0.8426`/omitted-ISW claim); exact vector inequality (`3.31x` vs. Eq. (2.12)) and $T_0^2$ catch (Eq. (4.9)); exact tilted Bianchi V Riccati ODE audit catching spurious $1/H$ and $H_0^3$ in `arXiv:2512.03867v1` p. 3 Eq. (21). |
| **Theorem 4** | Ferreira & Quartin (2021, `arXiv:2011.08385v2` Table III); Wu & Xia (2026, `arXiv:2608.30914v1` Table III) | Closed-form 3D vector Gaussian marginalization over $(\beta, L_d)$ and Savage–Dickey Bayes factors quantifying exact prior sensitivity (`2.95/3.03 mK` flat Cartesian, `2.09/2.16 mK` flat radial, `3.22/3.29 mK` full $L_d$ vs. `<3.6/<3.7 mK` published) and joint SMICA+LSS tension ($\chi^2_3 = 17.81$ even with free $d_{\mathrm{int}}$); full 3D vector audit of DESI DR1 Table III (`LRG/ELG/QSO` internal $\chi^2 = 129.73$ on 6 dof) and Eq. (13) $a^3/H_0^2$ catch; closed-form polar-cap Schur condition number $(3-2f_{\mathrm{sky}})/f_{\mathrm{sky}}$ and $f_{\mathrm{sky}}^{-3/2}$ error scaling. |
| **Slurm Suite** | Individual single-topic calculations in the papers above | Unified reproducible comparison of: (A) continuous scale-invariant $P_S = A_I \theta(k_{\max}-k)$ quadrupole bound failure for $A_I \le 1$; (B) zero-overlap local-velocity-subtracted $\Lambda\mathrm{CDM}$ intrinsic dipole rms `45.92 uK` at $k_{\mathrm{cut}}=H_0$ (amplitudes combined before squaring, $v_{\mathrm{dec}}$ retained at all $k$, sharp/top-hat cutoff scans and exact $\chi^2_3$ tail probabilities); (C) correlated $2\times 2$ $(\beta^A, \beta^D)$ Fisher forecasts showing `<0.9%` marginalization inflation up to $\ell_{\max}=5000$ and the irreducible $L_d/\sqrt{3}$ floor (`0.325 mK`) without external delensing. |

---

## 2. Theorem 1 — Relativistic Boost Mixing, Rank-2 DD Separability, Aberration Unitarity & Dipolar-Lensing Mimicry

Source: `scripts/prove_theorem_1.py` $\to$ `data/theorem_1_results.json` (80-dps Arb + SymPy 1.14).

### 2.1 Exact $O(3)$ Boosted Blackbody Expansion (Aberrated Rest-Frame Intrinsic Dipole)

For a blackbody with **rest-frame** intrinsic dipole $T_{\mathrm{rest}}(\hat n) = T_0(1 + \mathbf{d}_{\mathrm{int}}\cdot\hat n)$ observed by a frame moving at velocity $\boldsymbol\beta$ ($\gamma = (1-\beta^2)^{-1/2}$, observer-frame line-of-sight $\hat n'$, $\mu' = \hat n'\cdot\hat\beta$, total dipole $\mathbf{D}_1 = \boldsymbol\beta + \mathbf{d}_{\mathrm{int}}$, dimensionless frequency $x = h\nu'/(k_B T_0)$), the photon arriving along $\hat n'$ originated from the **exact aberrated rest-frame direction**

$$\hat n(\hat n') = \frac{\hat n' + \bigl[\frac{\gamma^2}{\gamma+1}(\boldsymbol\beta\cdot\hat n') - \gamma\bigr]\boldsymbol\beta}{\gamma(1 - \boldsymbol\beta\cdot\hat n')}, \qquad \mu_{\mathrm{rest}} = \frac{\mu' - \beta}{1 - \beta\mu'} \quad (\text{aligned}),$$

whose unit norm $|\hat n|^2 = 1$ on $|\hat n'| = 1$ holds identically to all orders in $\boldsymbol\beta$ (verified symbolically via polynomial remainder mod $(|\hat n'|^2 - 1)$ and $(|\boldsymbol\beta|^2 - (1 - \gamma^{-2}))$, residual `0`). The photon-energy argument is $x_{\mathrm{rest}} = x\gamma(1-\beta\mu')/(1 + \mathbf{d}_{\mathrm{int}}\cdot\hat n(\hat n'))$. Defining $K(x) = T_0\,\partial B_\nu/\partial T = x e^x/(e^x-1)^2$ and $Q(x) = (x/2)\coth(x/2)$, the linearized temperature perturbation $L(x,\mu') = (n_{\mathrm{obs}} - n_0)/K(x)$ satisfies identically in the aligned case (SymPy residual `0`):

$$L_1 = D_1 \mu', \qquad L_2 = -\frac{\beta^2}{2} - \beta d_{\mathrm{int}} + \bigl(Q(x) D_1^2 - d_{\mathrm{int}}^2\bigr)\mu'^2 = -\frac{D_1^2}{2} + \frac{d_{\mathrm{int}}^2}{2} + \bigl(Q(x) D_1^2 - d_{\mathrm{int}}^2\bigr)\mu'^2,$$

and in full non-aligned 3D (verified symbolically, residual `0`),

$$L_2(\nu', \hat n') = -\frac{D_1^2}{2} + \frac{d_{\mathrm{int}}^2}{2} + Q(x)(\mathbf{D}_1\cdot\hat n')^2 - (\mathbf{d}_{\mathrm{int}}\cdot\hat n')^2.$$

Relative to an un-aberrated observer-frame dipole pattern $\mathbf{d}_{\mathrm{int}}\cdot\hat n'$, aberration shifts $L_2$ by $-\beta d_{\mathrm{int}}(1 - \mu'^2)$ (changing the $P_2$ coefficient by $+\frac{2}{3}\beta d_{\mathrm{int}}$ and replacing $-D_1 d_{\mathrm{int}}$ with $-d_{\mathrm{int}}^2$). At third order $L_3 = T_3 + 2(Q(x)-1)T_1 T_2 + Q_2(x) T_1^3$, where the exact closed-form cubic distortion coefficient is

$$Q_2(x) = Q(x)^2 - \frac{x^2}{12} - 2Q(x) + 1,$$

with certified limits $Q(x)\to 1$, $Q_2(x)\to 0$ as $x\to 0$ (Rayleigh–Jeans) and $Q(x) \sim x/2$, $Q_2(x) \sim x^2/6$ as $x\to\infty$ (Wien). Projecting onto Legendre polynomials $P_0, P_1, P_2, P_3$ gives:

- **Monopole $O(2)$:** $-\frac{D_1^2}{2} + \frac{d_{\mathrm{int}}^2}{6} + \frac{Q(x) D_1^2}{3}$.
- **Quadrupole $O(2)$ ($P_2$):** $\frac{2}{3}\bigl(Q(x)\,D_1^2 - d_{\mathrm{int}}^2\bigr)$.
- **Octupole $O(3)$ ($P_3$):** $\frac{2}{5}\bigl[Q_2(x)\,D_1^3 + 2(Q(x)-1)\,D_1(D_1^2 - d_{\mathrm{int}}^2) + (D_1^3 - 3 D_1 d_{\mathrm{int}}^2 + 2 d_{\mathrm{int}}^3)\bigr]$.
- **Cancellation of linear response at fixed $\mathbf{D}_1$:** Because $\beta^2 + 2\beta d_{\mathrm{int}} = D_1^2 - d_{\mathrm{int}}^2$ and $-\frac{1}{2}\beta^2 - \beta d_{\mathrm{int}} = -\frac{1}{2}D_1^2 + \frac{1}{2}d_{\mathrm{int}}^2$, we obtain $\partial L_2/\partial d_{\mathrm{int},i}\big|_{d_{\mathrm{int}}=0,\mathbf{D}_1} \equiv 0$ across the entire sky (monopole and quadrupole) in full 3D, $\partial P_2/\partial d_{\mathrm{int}}\big|_{d_{\mathrm{int}}=0,D_1} \equiv 0$, $\partial P_3/\partial d_{\mathrm{int}}\big|_{d_{\mathrm{int}}=0,D_1} \equiv 0$, and zero linear derivative in the 3D $O(3)$ $2(Q-1)T_1 T_2$ term (all verified symbolically with residual `0`).
- **Cross-term with rest-frame $T$-fluctuations:** The multiplicative modulation of $\delta T(\hat n)/T_0$ at $O(1)$ is $\bigl[\beta + 2(Q(x)-1)D_1\bigr]\mu'\,\delta T(\hat n)/T_0$, while $\delta T(\hat n)$ itself shifts by the standard aberration term $-\beta(1-\mu'^2)\,\partial_{\mu'}(\delta T/T_0)$.

### 2.2 Rank-2 DD Separability, Quadratic Cosmic-Variance Floor & Aberration Unitarity

Evaluating at $T_0 = 2.72548\,\mathrm{K}$ ($\nu_0 = 56.7898\,\mathrm{GHz}$), the Planck HFI $(100, 143, 217, 353)\,\mathrm{GHz}$ distortion factors $(Q, Q_2, 2Q-1)$ are:

| $\nu$ [GHz] | $x$ | $Q(x)$ | $2Q(x)-1$ | $Q_2(x)$ |
|---|---|---|---|---|
| 100.0 | 1.7609 | 1.2460 | 0.4919 | -0.1979 |
| 143.0 | 2.5181 | 1.4798 | 0.9596 | -0.2982 |
| 217.0 | 3.8211 | 1.9961 | 1.9922 | -0.2245 |
| 353.0 | 6.2159 | 3.1204 | 4.2408 | +1.2763 |

Direct non-perturbative 80-dps `flint.acb.integral` projections of the aberrated blackbody at $217\,\mathrm{GHz}$ ($D_1 = 1.23357\times 10^{-3}$) match the $O(2)$ quadrupole and $O(3)$ octupole across $d_{\mathrm{int}} \in \{0, 2\times 10^{-4}, 5\times 10^{-4}, D_1\}$ to `7.6e-16`–`7.7e-13` ($P_2$) and `1.4e-16`–`1.6e-15` ($P_3$) (independently confirmed in C++17 at $d_{\mathrm{int}} = 5\times 10^{-4}$: `P2` err `4.971e-13`). Centered finite differences at fixed $D_1$ verify suppression of the linear slope relative to the un-aberrated value by `6.075e-6` ($P_2$; C++17 `1.077e-5`) and `6.342e-6` ($P_3$), matching residual $O(D_1^2)$ higher-order terms.

The quadrupole frequency design matrix $[Q(x_i), 1]$ has singular values $(4.5899, 0.6297)$ and condition number `7.2893` for Planck HFI (`11.6847, 1.7183`, condition number `6.8001` for PIXIE-like channels). Because the frequency-independent $P_2$ term is $-\frac{2}{3} d_{\mathrm{int}}^2 + P_2^{\mathrm{prim}}$ rather than $-\frac{2}{3} D_1 d_{\mathrm{int}} + P_2^{\mathrm{prim}}$, primordial quadrupole cosmic variance bounds **$d_{\mathrm{int}}^2$**, not $d_{\mathrm{int}}$ linearly:

- **$\Lambda\mathrm{CDM}$ $D_2 = 1016\,\mu\mathrm{K}^2$:** $\sigma(d_{\mathrm{int}}^2) \ge 1.1324\times 10^{-5}$, i.e., $\sigma(d_{\mathrm{int}}^2)/D_1^2 \ge \mathbf{7.4415}$. This corresponds to a characteristic $\mathrm{SNR}=1$ intrinsic dipole scale $|d_{\mathrm{int}}| = \mathbf{2.7279\,D_1}$ (**`9.171 mK`**; one-sided 95% null-sky aligned bound `3.4986 D_1 = 11.76 mK`). Evaluated at a fiducial $d_{\mathrm{int}} = D_1$, the local linear Cramér–Rao error is $\sigma(d_{\mathrm{int}}) = \sigma(d_{\mathrm{int}}^2)/(2 d_{\mathrm{int}}) = 3.7207\,D_1$, **diverging as $1/d_{\mathrm{int}}$ as $d_{\mathrm{int}}\to 0$**.
- **Observed $D_2 = 226\,\mu\mathrm{K}^2$:** $\sigma(d_{\mathrm{int}}^2)/D_1^2 \ge 3.5097$, characteristic $|d_{\mathrm{int}}| = \mathbf{1.8734\,D_1}$ (`6.299 mK`).

Similarly, in the $O(3)$ octupole with known $D_1$, the frequency-dependent basis $[2(Q(x)-1), 1]$ constrains $D_1(D_1^2 - d_{\mathrm{int}}^2)$ (hence **$d_{\mathrm{int}}^2$**) independently of $P_3^{\mathrm{prim}}$:

- At $\sigma_{P_3} = 10^{-9}$ (`2.725 nK` per channel; correcting an earlier prose label): $\sigma(d_{\mathrm{int}}^2)/D_1^2 = 0.4608$ (HFI, 2-param) / `1.2080` (HFI, 3-param) and `0.1285` (PIXIE, 2-param).
- At exact $\sigma_{P_3} = 1.0\,\mathrm{nK}$ per channel (`3.669e-10`): $\sigma(d_{\mathrm{int}}^2)/D_1^2 = 0.1691$ (HFI; $\mathrm{SNR}=1$ at $|d_{\mathrm{int}}| = 0.4112\,D_1$) and `0.04713` (PIXIE; $\mathrm{SNR}=1$ at $|d_{\mathrm{int}}| = 0.2171\,D_1$).
- Required per-channel $P_3$ noise (known $D_1$): achieving $\sigma(d_{\mathrm{int}}^2)/D_1^2 = 0.1$ ($\mathrm{SNR}=1$ at $|d_{\mathrm{int}}| = 0.316\,D_1$) requires `0.591 nK` (HFI) / `2.122 nK` (PIXIE); achieving **$\mathrm{SNR}=1$ at $|d_{\mathrm{int}}| = 0.1\,D_1$** ($\sigma(d_{\mathrm{int}}^2)/D_1^2 = 0.01$) requires **`0.0591 nK` (HFI)** / **`0.2122 nK` (PIXIE)** ($10\times$ tighter than a linear estimate); local 10% linear precision at fiducial $d_{\mathrm{int}} = D_1$ requires `1.183 nK` (HFI) / `4.244 nK` (PIXIE).

Exact thermodynamic boost multipoles $a_\ell$ ($\ell = 0,1,2,3$) match closed-form Arb integrals at $\beta = 0.00123357, 0.01, 0.1$ with `max_exact_thermo_err = 0.0` (verified independently in C++17 at $\beta=0.1$: $a_1 = 0.100100033844724$, residual `1.153e-14`). Exact spherical-harmonic aberration-kernel unitarity $\sum_{\ell'=|m|}^{L_{\mathrm{trunc}}} |K^m_{\ell\ell'}(\beta)|^2 = 1$ at $\beta = 0.1$, $L_{\mathrm{trunc}} = 13$ holds across all six tested $(\ell,m)$ modes: deviations are `1.466e-36` ($0,0$), `3.592e-32` ($1,0$), `5.629e-28` ($2,0$), `1.925e-32` ($1,1$), `4.023e-28` ($2,1$), and `2.783e-24` ($3,1$).

### 2.3 Generalized Dipolar-Lensing Mimicry: MD No-Go Theorem & Flat-$\Lambda\mathrm{CDM}$ Test

In Roldan, Notari & Quartin (2016, `arXiv:1603.02664v2` p. 10 Eqs. (3.27)–(3.29)), setting emitter velocity $v_g^d = 0$ in pure MD reduces the adiabatic aberration-mimicry condition to $6\int_0^{r_*} f(t)(1/t - 1/r_*)\,dt = f(r_*)$, solved identically by $f(r) = r^2$ (verified symbolically).

**Proposition (MD No-Go Theorem with Velocity Retained).** Define $u = r_*/\eta_0 \in (0,1)$, so $\eta_* = \eta_0(1-u)$. Retaining the emitter velocity term $-(\eta_*/3)\phi_d'(r_*)$ in Eq. (3.27) yields the exact Volterra equation

$$6u\int_0^u \frac{f(t)}{t}\,dt - 6\int_0^u f(t)\,dt = N u f(u) + u(1-u) f'(u),$$

where $N = 1$ (adiabatic, $S_d = 0$) or $N = 6$ (isocurvature, $S_d = -5\phi_d$). Differentiating twice yields the 3rd-order Fuchsian ODE (shown for $N=1$):

$$u^2(1-u) f'''(u) + u(2-3u) f''(u) - 6 f(u) = 0,$$

with indicial roots $\{0,1\}$ at $u=0$ and $\{0,1\}$ (double root at $1$) at $u=1$ (for $N=6$: $\{0,1\}$ at $u=0$, $\{0,1,6\}$ at $u=1$). For any power series $f(u) = \sum_{n\ge 1} c_n u^n$ analytic at the origin (convergence of $\int_0^u f/t\,dt$ enforces $c_0 = 0$), the $u^k$ coefficient on the LHS is $6 c_{k-1}/(k(k-1))$ (zero for $k=1$), while the RHS gives $N c_k + k c_k + \dots$ ($c_k$ times $N + k - 1 \ne 0$). By induction—verified symbolically through $k = 11$ for both $N=1$ and $N=6$—**$c_k = 0$ for all $k \ge 1$**, so $\phi_d(r) \equiv 0$ is the unique analytic-at-origin radius-independent mimicry solution!

For the pure-MD $f(u) = u^2$ profile evaluated at fixed $u_* = 0.976$, the neglected velocity term produces a **`+4.918%`** mismatch $2(1-u_*)/u_*$; solving at fixed $u_* = 0.976$ shifts the required power to $p = 1.944623$ (residual `1.922e-18`).

In **flat $\Lambda\mathrm{CDM}$** ($\Omega_m = 0.3111$, $\Omega_\Lambda = 0.6889$, $z_* = 1090$, $g_0 = 0.7855549045$, $g_* = 0.9999999997$, $H_0 r_* = 3.1480846109$), evaluating $G(a)$ and $H_0 r(a)$ via exact Gauss hypergeometric functions ${}_2F_1$ in 80-dps `python-flint` Arb/Acb (cross-checked against direct `flint.acb.integral`, `max_err = 0.0`) and splitting $[a_*, 1] = [a_*, 1-\delta] \cup [1-\delta, 1]$ resolves the fractional power $(r(a)/r_*)^{p-1} \propto (1-a)^{p-1}$ at the observer endpoint $a = 1$ rigorously: on $[a_*, 1-\delta]$, $s = r/r_*$ is strictly positive and holomorphic so `flint.acb.integral` returns rigorous ball enclosures across 12 geometric panels, while on $[1-\delta, 1]$ we prove $dg/da < 0$ via Arb interval arithmetic and bound both $\bar\phi_d$ and $\mathrm{ISW}_d$ tails analytically.

At $p = 2$ ($\delta = 10^{-10}$, total certified integration error bound **`3.535e-24`**):

- $\bar\phi_d = -0.32680060954574066466$, $\mathrm{SW}_d = +0.33333333322998630881$, $\mathrm{ISW}_d = -0.01699817904040335825$, $v_d = +0.02298952292201697874$.
- Without $v_d$: $\Theta_d = 0.31633515418958295056$, fractional mismatch $(\bar\phi_d + \Theta_d)/\Theta_d = \mathbf{-3.3083440830\%}$ (`is_exact_mimic_at_p2 = false`).
- With $v_d$: $\Theta_d = 0.33932467711159992930$, fractional mismatch $= \mathbf{+3.6908802721\%}$.

For the fixed-distance exact mimicry exponent $p^*$ (with $v_d$ retained), un-split fixed-panel quadrature suffers from the fractional endpoint singularity (20-panel GL-4 in $\ln a$ gave `1.9589418785`, off by `+1.98e-6`; graded GL-8 in $\tau = ((1-a)/(1-a_*))^{1/4}$ gives `1.960549` at $n=16$ and `1.959527` at $n=32$). Our split-endpoint certified Intermediate-Value-Theorem (IVT) brackets converge cleanly across three endpoint cutoffs:

| $\delta$ | Certified IVT Bracket $[p_{\mathrm{lo}}, p_{\mathrm{hi}}]$ | Width | $\bar\phi_d$ err bound | $\mathrm{ISW}_d$ err bound | Total residual ball rad |
|---|---|---|---|---|---|
| $10^{-6}$ | `[1.958939898357259114, 1.958939898357261114]` | `2.000e-15` | `1.516e-19` | `7.019e-20` | `2.218e-19` |
| $10^{-8}$ | `[1.95893989835726003558, 1.95893989835726003578]` | `2.000e-19` | `4.148e-23` | `9.326e-24` | `5.081e-23` |
| $10^{-10}$ | `[1.95893989835726003558, 1.95893989835726003578]` | `2.000e-19` | `3.945e-24` | `5.367e-25` | `4.481e-24` |

Hence the exact continuous mimicry exponent at $z_* = 1090$ is **$p^* = 1.9589398983572600357 \pm 10^{-19}$** (with $\bar\phi_d(p^*) = -0.33800809118414731785$, $\mathrm{ISW}_d(p^*) = -0.01784278889390791101$, total integration error bound `4.481e-24`).

---

## 3. Theorem 2 — Generalized Ellis–Baldwin Kinematic Dipole

Source: `scripts/prove_theorem_2.py` $\to$ `data/theorem_2_results.json` (80-dps Arb + SymPy 1.14).

### 3.1 Passbands, Emission Lines & Exact Magnitude-to-Flux Slope (`F1`)

For a photon-counting band with transmission $T_{\mathrm{ph}}(\nu)$, the observed photon count transforms as $N_{\mathrm{ph},o} = \delta \int d\nu_r\, T_{\mathrm{ph}}(\delta\nu_r) S_r(\nu_r)/(h\nu_r)$, giving $\alpha_{\mathrm{ph}} = -\int T_{\mathrm{ph}} S' d\nu / \int (T_{\mathrm{ph}}/\nu) S d\nu$, whereas treating $T_{\mathrm{ph}}$ as an energy-integrating filter gives $\alpha_E = -\int T_{\mathrm{ph}} \nu S' d\nu / \int T_{\mathrm{ph}} S d\nu$. Both agree identically on pure power laws $S\propto \nu^{-\alpha}$ (verified symbolically at $\alpha \in \{0, 1, 5/4, 2\}$, and numerically $\Delta\alpha = 0$ at $\alpha = 1.26$, IBP error `6.52e-31`). On non-power-law spectra across a smooth WISE W1-like bandpass ($[2.7, 3.9]\,\mu\mathrm{m}$):

- Broken power law ($0.5 \to 2.5$): $\alpha_E = 1.47921$, $\alpha_{\mathrm{ph}} = 1.46871$, $\Delta\alpha = +0.01051$ (`0.298%` error in $D_{\mathrm{kin}}$).
- Power law $\alpha = 1.06$ plus edge Gaussian emission line: $\alpha_E = -0.19066$, $\alpha_{\mathrm{ph}} = -0.16944$, $\Delta\alpha = -0.02122$ (total shift `-1.2294` vs. thin-edge estimate `-0.8921`).

For AB/Pogson magnitudes $m = -2.5\log_{10}(L/L_0)$, $d\ln L_{\lim}/dm_{\lim} = -\ln(10)/2.5$, so regardless of logarithm base:

$$x_{\mathrm{eff}} = -\frac{d\ln N}{d\ln L_{\lim}} = -\frac{d\log_{10} N}{d\log_{10} L_{\lim}} = \frac{2.5}{\ln 10}\,\frac{\Phi(m_{\lim})}{N} = 1.0857362048\,\frac{\Phi(m_{\lim})}{N},$$

where $\Phi(m) = dN/dm$. Equation (23) on p. 4 of `arXiv:2602.05700v1` omits $1/\ln 10$, overestimating $x_{\mathrm{eff}}$ by exactly $\ln 10 = 2.302585093$ (`F1`).

### 3.2 Finite-$\beta$ Harmonics, Curvature & Wide-Bin Bias

Expanding $\delta^p$ in Legendre modes yields the exact $O(\beta^2)$ monopole $1 + \frac{p(p-1)}{6}\beta^2$ (matching `arXiv:2602.05700v1`), quadrupole $\frac{p(p+1)}{3}\beta^2$, octupole $\frac{p(p+1)(p+2)}{15}\beta^3$, and exact $O(\beta^3)$ dipole coefficient:

$$\Delta D_1^{(3)} = -\frac{p(p-3)(p+1)}{15}\,\beta^3,$$

which **vanishes identically at $p = 3$**. For a non-power-law count curve with logarithmic derivatives $x' = dx/d\ln S$, $x'' = d^2x/d(\ln S)^2$, the exact $O(\beta^3)$ curvature correction is

$$-\frac{(\alpha+1)^2\bigl[4(\alpha+1)xx' + 2x' - 3(\alpha+1)x''\bigr]}{30}\,\beta^3.$$

For a Schechter cumulative count ($s_g = 0.7$, $\alpha = 0.75$), this $O(\beta^3)$ curvature shift is tiny (`-1.9e-10` to `-1.1e-8`), whereas estimating $x$ via a 1-decade finite-difference power-law fit biases $D_{\mathrm{kin}}$ catastrophically (`+84.3%` at $S/S_* = 0.5$, `+127.0%` at $1.0$, `+174.1%` at $2.0$, `+199.9%` at $3.0$), obeying $\hat x = x + \frac{\ln k}{2} x' + \frac{(\ln k)^2}{6} x'' + O((\ln k)^3)$.

### 3.3 Exact Multi-Cut Fisher Information Theorem

Partitioning a catalog into $K$ disjoint flux bins with rest-frame count fractions $f_j$ ($\sum_j f_j = 1$) and bin-averaged kinematic factors $\kappa_j = (N_l \kappa(S_{j,l}) - N_u \kappa(S_{j,u}))/(N_l - N_u)$ satisfies the telescoping identity $\sum_j f_j \kappa_j = \kappa(S_{\min})$ (verified symbolically) and the exact isotropic Poisson Fisher identity (known shape):

$$F_{\mathrm{multicut}} - F_{\mathrm{single}} = \frac{N_{\mathrm{tot}}}{3}\,\mathrm{Var}_f(\kappa)\,\mathbf{I}_3 \succeq 0,$$

with equality iff all $\kappa_j$ are equal:

- **Pure power law** ($x=1.5, \alpha=0.75$): relative Fisher gain `0` (`0e-79`).
- **Schechter** ($s_g = 0.7$, cuts `[0.2, 0.5, 1.0, 2.0, 4.0]`): `F_multi = 8.5402` vs. `F_single = 6.4175` (**`+33.08%` Fisher gain**, **`1.1536x` SNR boost**).
- **Double power law** ($x_1 = 0.8, x_2 = 2.2, S_b = 1.0$, cuts `[0.2, 0.5, 1.0, 2.0, 5.0]`): **`+1.678%` Fisher gain** (`1.0084x` SNR); a 2-cut split scan across $S_{\mathrm{split}} \in [0.4, 5.0]$ peaks directly at the break $S_{\mathrm{split}} = 1.0$ (`+1.342%`).

### 3.4 Sharp-Redshift-Boundary & Eddington Flux-Noise Theorems

1. **Redshift-tomography boundary theorem.** Integrating $D_{\mathrm{kin}}(z)/\beta = 3 + x(z)(1+\alpha(z)) + d\ln f/d\ln(1+z)$ over a sharp shell $[z_1, z_2]$ gives (exact FTC identity verified symbolically on general smooth $f$ and explicitly on $z^2 e^{-z/z_0}$):
   $$\frac{D_{\mathrm{kin}}^{[z_1,z_2]}}{\beta} = 2 + \langle x(1+\alpha)\rangle_{[z_1,z_2]} + \frac{(1+z_2)f(z_2) - (1+z_1)f(z_1)}{\int_{z_1}^{z_2} f(z)\,dz}.$$
   For a Gaussian $n(z) = \exp(-(z-1.5)^2/(2\cdot 0.5^2))$, the boundary term is `-0.00888` on `[0.0, 5.0]` (nonzero $3\sigma$ tail at $z=0$), **`+4.378`** on `[0.8, 1.3]`, `+0.948` on `[1.3, 1.7]`, **`-3.419`** on `[1.7, 2.1]`, and **`+5.276`** on `[0.9, 1.0]` (matching direct integration to `3e-32`–`3e-36`).
2. **Eddington/Malmquist flux-noise theorem.** For isotropic log-normal flux noise $S_{\mathrm{obs}} = S_{\mathrm{true}} e^\epsilon$, $\epsilon \sim \mathcal{N}(0, \sigma_{\ln S}^2)$, acting on a power-law count $N(>S) = A S^{-x}$ with correlated spectral index $\alpha(S) = \alpha_0 + c_\alpha \ln(S/S_*)$, the exact observed count boost is $\exp(x^2 \sigma_{\ln S}^2/2)$, the mean true log-flux at the cut is $\langle\ln(S_{\mathrm{true}}/S_*)\rangle_{S_{\mathrm{obs}}=S_*} = -x\sigma_{\ln S}^2$, and the effective threshold spectral index shifts exactly to $\tilde\alpha_{\mathrm{obs}} = \alpha(S_*) - c_\alpha x \sigma_{\ln S}^2$. At $\sigma_m = 0.15\,\mathrm{mag}$ ($\sigma_{\ln S} = 0.13816$), $x = 1.89$, $c_\alpha = -0.3$: count boost `1.03468`, $\Delta\tilde\alpha = +0.01082$, $\Delta D_{\mathrm{kin}}/D_{\mathrm{kin}} = +0.347\%$.

---

## 4. Theorem 3 — Superhorizon Adiabatic Cancellation, Exact Isocurvature Transfer, Vector Inequality & Bianchi V

Source: `scripts/prove_theorem_3.py` $\to$ `data/theorem_3_results.json` (80-dps Arb + SymPy 1.14).

### 4.1 Universal Adiabatic Dipole Cancellation

In flat FRW with *arbitrary* smooth equation of state $w(\tau)$ and conformal Hubble $\mathcal{H} = a'/a$ ($\mathcal{H}' = -\frac{1}{2}(1+3w)\mathcal{H}^2$), conservation of $\zeta_0 = -\Psi - \frac{2}{3(1+w)}(\Psi + \Psi'/\mathcal{H})$ implies that the velocity potential $v = (\zeta_0 + \Psi)/\mathcal{H}$ satisfies identically (SymPy residual `0`):

$$v'(\tau) = -\zeta_0 - 2\Psi(\tau).$$

Hence $\mathrm{SW} + \mathrm{ISW} + \mathrm{Doppler} = (\zeta_0 + 2\Psi_s)(\tau_0-\tau_s) + [-2\Psi_s(\tau_0-\tau_s) + 2\int\Psi] + [-\zeta_0(\tau_0-\tau_s) - 2\int\Psi] \equiv 0$ identically at $O(k r_{\mathrm{dec}})$. Allowing arbitrary anisotropic stress $\Phi = \Psi + \pi_{\mathrm{AS}}(\tau)$ leaves $v'(\tau) = -\zeta_0 - \Phi - \Psi$, preserving exact cancellation (`res_AS_integrand = 0`) for an adiabatic fluid. The first nonvanishing adiabatic dipole in pure MD appears at $O((k r_{\mathrm{dec}})^3)$ with $P_1$ coefficient `-1/30`, $P_3$ coefficient `-1/45`, and exact ratio $|a_{10}/a_{30}| = \sqrt{21}/2 = 2.291288$.

### 4.2 Exact Kodama–Sasaki RD+MD Isocurvature Transfer (Resolving `F5`)

For a superhorizon total-matter isocurvature mode $S_m = 1$ in RD+MD ($y = a/a_{\mathrm{eq}}$), the exact Kodama–Sasaki potential is

$$\Psi_{\mathrm{KS}}(y) = -\frac{16 + 8y - 2y^2 + y^3 - 16\sqrt{1+y}}{5y^3},$$

verified symbolically to satisfy the exact superhorizon ODE (residual `0`), with $\lim_{y\to 0}\Psi_{\mathrm{KS}} = 0$ (slope `-1/8`) and $\lim_{y\to\infty}\Psi_{\mathrm{KS}} = -1/5$. At decoupling ($y_{\mathrm{dec}} = 3.116407$, $f_c = \Omega_c/\Omega_m = 0.842591$), $\Psi_{\mathrm{KS}}(y_{\mathrm{dec}}) = -0.127610$ (`0.63805` of the pure-MD limit `-1/5`; confirmed by C++17 RK4 to `4.885e-15`). Certified `flint.acb.integral` evaluation of SW + ISW + Doppler (verified against integration by parts to `< 1e-25`) yields:

| Model | $D_1 / (k r_{\mathrm{dec}})$ | $D_2 / (k r_{\mathrm{dec}})^2$ | $D_3 / (k r_{\mathrm{dec}})^3$ |
|---|---|---|---|
| Pure MD ($S_c=1$: $-\frac{1}{3}f_c, -\frac{2}{5}f_c$) | -0.28086 | -0.33704 | -0.33704 |
| Exact Kodama–Sasaki RD+MD ($S_c=1$, Arb) | -0.27502 | -0.32792 | -0.32434 |
| RD+MD ODE ($S_c=1$, Slurm Module A, `DOP853`) | -0.27503 | -0.32792 | -0.32434 |
| **Full RD+MD+baryon+$\Lambda$ ODE ($S_c=1$, Module A)** | **-0.27445** | **-0.32419** | **-0.32222** |
| Chen+25 `CLASS` (`arXiv:2507.20462v1` Eqs. (3.7)–(3.9)) | -0.27 | -0.33 | -0.33 |
| Exact RD+MD, baryonless ($f_c=1$, `v_dec=v_r`, $z_{\mathrm{eq}}=3400, z_{\mathrm{dec}}=1090$) | -0.32798 | -0.38918 | -0.38493 |
| Exact RD+MD ($f_c=1$) + printed `\label{eq:vrxi}` shift (`+0.15172`) | **-0.17626** | **-0.23746** | **-0.23321** |
| Domènech+22 (`arXiv:2207.01569` Sec. III.3, $f_c=1$) | -0.18 | -0.24 | -0.24 |

Thus our exact RD+MD+$\Lambda$ ODE ($S_c = 1$, with baryons) **agrees with Chen+25 `CLASS` to `1.65%` ($D_1$), `1.76%` ($D_2$), and `2.36%` ($D_3$)**. For `arXiv:2207.01569` (Domènech+22), **we withdraw our earlier v1/Rev-1 claim** that `-0.18` reflected omitted post-decoupling ISW growth via $-\frac{5}{3}|\Psi_{\mathrm{KS}}(y_{\mathrm{dec}})| f_c = -0.17921$: Section III.1 of `arXiv:2207.01569` neglects baryons ($f_c = 1$, for which $-\frac{5}{3}|\Psi_{\mathrm{KS}}(y_{\mathrm{dec}})| = -0.2127$, not `-0.18`), their CMB expression in Sec. III.3 (`\label{eq:CMBDT}`) explicitly retains the line-of-sight ISW integral via $-\delta\omega_{\mathrm{dec}}$, and Sec. III.3 already discusses incomplete transfer at decoupling.

Re-deriving Domènech+22's coefficients directly under their own baryonless ($f_c = 1$, $z_{\mathrm{eq}} = 3400$, $z_{\mathrm{dec}} = 1090$, $\xi_{\mathrm{dec}} = 3401/1091$) equations instead pinpoints the exact algebraic step that accounts for the `~0.15` offset:

1. Sec. III.1 defines $S = \delta_{\mathrm{m}} - \frac{3}{4}\delta_{\mathrm{r}}$ using Newtonian-gauge density contrasts. Because $\delta_{\mathrm{mc}} = \delta_{\mathrm{m}} - 3\mathcal{H} v_{\mathrm{m}}$ and $\delta_{\mathrm{rc}} = \delta_{\mathrm{r}} - 4\mathcal{H} v_{\mathrm{r}}$, the exact identity (verified symbolically, residual `0`) is
   $$\delta_{\mathrm{rc}}^{\mathrm{true}} = \frac{4}{3}(\delta_{\mathrm{mc}} - S_i) + 4\mathcal{H}(v_{\mathrm{m}} - v_{\mathrm{r}}) = \frac{4}{3}(\delta_{\mathrm{mc}} - S_i) + 4\mathcal{H} v_{\mathrm{rel}},$$
   giving $\lim_{\xi\to\infty}\delta_{\mathrm{rc}}^{\mathrm{true}} = -4 S_i$.
2. Appendix D (`\label{eq:vrxi}`) omits $+4\mathcal{H} v_{\mathrm{rel}}$ and prints $\delta_{\mathrm{rc}}^{\mathrm{printed}} = \frac{4}{3}(\delta_{\mathrm{mc}} - S_i)$ (which also yields the asymptotic $-\frac{4}{3} S_i$ printed in Sec. III.1 `\label{eq:solutionslatetime}`). Substituting $\delta_{\mathrm{rc}}^{\mathrm{printed}}$ together with $v_{\mathrm{dec}} = v_{\mathrm{r,dec}}$ into Sec. III.3 (`\label{eq:CMBDT}`), $\Delta_T^{\mathrm{CMB}} = \frac{1}{4}\delta_{\mathrm{rc}} + \mathcal{H}_{\mathrm{dec}} v_{\mathrm{r,dec}} - \delta\omega_{\mathrm{dec}}$ (retaining the full line-of-sight ISW integral), shifts **all three** multipoles by identically $-\mathcal{H}_{\mathrm{dec}} v_{\mathrm{rel,dec}}\,S_i = +0.15172\,S_i$ (SymPy residual `0`).
3. Adding `+0.15172` to the exact baryonless RD+MD coefficients `(-0.32798, -0.38918, -0.38493)` yields **`(-0.17626, -0.23746, -0.23321)`**, reproducing Domènech+22's published `(-0.18, -0.24, -0.24)` to `2.08%`, `1.06%`, and `2.83%` respectively (residuals `0.0037`, `0.0025`, `0.0068`; note `-0.2332` rounds to `-0.23` rather than `-0.24`). Note also that Appendix D's printed $\delta_{\mathrm{mc}}(\xi)$ omits parentheses around $8(1 - \sqrt{1+\xi})$; with parentheses restored it matches $(1 - 3\Phi_{\mathrm{iso}}) - 3\mathcal{H} v_{\mathrm{m}}$ identically (SymPy residual `0`).

### 4.3 Vector Dipole Inequality (`F3`), $T_0^2$ Placement (`F4`), Quadrupole Bounds & Tilted Bianchi V (`F2`)

- **Vector inequality (`F3`):** $\bigl(|d_{\mathrm{kin}}| - |d_{\mathrm{int}}|\bigr)^2 \le C_1^{\mathrm{CMB}} \le \bigl(|d_{\mathrm{kin}}| + |d_{\mathrm{int}}|\bigr)^2$. For $|d_{\mathrm{kin}}| = 2.6585\times 10^{-3}$ (`797 km/s`), $|d_{\mathrm{int}}| = 1.4249\times 10^{-3}$, the anti-aligned minimum is `1.52177e-6` (matching observed $C_1^{\mathrm{CMB}} = 1.52169\times 10^{-6}$), whereas `arXiv:2507.20462v1` p. 4 Eq. (2.12) prints $C_{\mathrm{kin},1} - C_{\mathrm{in},1} = 5.03728\times 10^{-6}$ (`3.310x` larger).
- **Quadrupole conversion (`F4`):** $D_2 = \frac{2(2+1)}{2\pi} C_2 T_0^2$. Printing $T_0^2$ in the denominator (`arXiv:2507.20462v1` p. 10 Eq. (4.9)) gives `6.96e-24` instead of `384.0 uK^2`; their quoted numeric bound $C_2^{\mathrm{iso}} < 5.5\times 10^{-11}$ (reproduced here as `5.4134e-11` for $\Delta D_2 = 1400 - 1016 = 384\,\mu\mathrm{K}^2$) used the correct numerator placement.
- **Single-mode $S_2/S_1^2$ bound:** For $d_{\mathrm{int}} = 1.5\times 10^{-3}$ and $C_2^{\mathrm{iso}} \le 5.4134\times 10^{-11}$, $|D_2|_{\max} = 1.3923\times 10^{-5}$, giving $|S_2/S_1^2| \le 1.719$ (pure MD) and `0.835` (Domènech+22 coeffs). (For our exact RD+MD coeffs $|c_2|/c_1^2 = 0.32792/0.27502^2 = 4.3353$, the bound is `1.427`.)
- **Tilted Bianchi V (`F2`):** Exact integration of `arXiv:2512.03867v1` p. 3 Eq. (20) yields $\sigma = a^{-3}[C - \frac{4\Omega_k H_0^2}{3}\int \frac{d\ln a}{a^5(1+w)H^3\Omega}]^{-1}$ (SymPy residual `0`). Equation (21) prints $\sigma/H$ on the LHS and $H_0^3$ inside the integral (nonzero residual in pure MD). With $|\Omega_k| \le 0.005$ and $\Omega_m = 0.3111$, the induced dipole is bounded by $\beta_{\mathrm{BV}} \le 1.515\times 10^{-10}$ (Bunn+96, $\sigma_0/H_0 \le 10^{-9}$), $\le 1.515\times 10^{-13}$ (Saadeh+16, $\sigma_0/H_0 \le 10^{-12}$), and $\le 1.193\times 10^{-13}$ (open $2\sigma$ $\Omega_k \le 0.0031$).

---

## 5. Theorem 4 — 3D Vector Bayesian Inference, DESI DR1 Audit & Partial-Sky Schur Conditioning

Source: `scripts/prove_theorem_4.py` $\to$ `data/theorem_4_results.json` (80-dps Arb + SymPy 1.14).

### 5.1 Analytic Marginalization, Prior Sensitivity (`F7`) & Joint CMB+LSS Tension

For $\mathbf{d}_1 = \boldsymbol\beta + \mathbf{d}_{\mathrm{int}}$, $\mathbf{b}_A = \boldsymbol\beta + \mathbf{L}_d$, $\mathbf{b}_D = \boldsymbol\beta + \mathbf{d}_{\mathrm{int}}$ ($\alpha=0$), with isotropic Gaussian variances and $\mathbf{L}_d \sim \mathcal{N}(0, \sigma_L^2\mathbf{I}_3)$ ($\sigma_L = 35.656\text{ km/s}$ per axis), exact SymPy marginalization over $(\boldsymbol\beta, \mathbf{L}_d)$ yields $\mathbf{d}_{\mathrm{int}} \mid \mathrm{data} \sim \mathcal{N}\bigl(\mathbf{d}_{\mathrm{eff}} - \mathbf{b}_A, (\sigma_{\mathrm{eff}}^2 + \sigma_A^2 + \sigma_L^2)\mathbf{I}_3\bigr)$ and the closed-form 3D Savage–Dickey Bayes factor (verified symbolically). Under the isotropic 3D Gaussian model:

| Map | $|\boldsymbol\mu|$ [mK] | $\sigma_{\mathrm{axis}}$ [mK] | 95% Flat Cart. | 95% Flat Radial | 95% Full $L_d$ 3D | Published (`arXiv:2011.08385v2`) | $\chi^2_3(0)$ | $\ln B(\text{free }1.5\text{ mK vs }0)$ |
|---|---|---|---|---|---|---|---|---|
| SMICA | 0.7690 | 0.9639 | **2.9521 mK** | 2.0911 mK | 3.2205 mK | `<3.6 mK` | 0.636 | -1.620 |
| NILC | 0.8707 | 0.9695 | **3.0303 mK** | 2.1575 mK | 3.2935 mK | `<3.7 mK` | 0.807 | -1.549 |

C++17 $10^6$-draw Monte Carlo confirms SMICA flat Cartesian 95% = `2.9537 mK` (`0.05%` match to Arb `2.9521 mK`). The published `<3.6 / <3.7 mK` bounds reflect full directional/asymmetric-error and non-Gaussian radial posterior tails beyond an isotropic Cartesian Gaussian (`F7`). Combining SMICA aberration with LSS (`797 ± 87 km/s` at $(233^\circ, 34^\circ)$) gives $|\mathbf{v}_{\mathrm{LSS}} - \mathbf{v}_{\mathrm{CMB}}| = 497.16\text{ km/s}$ (`27.09°`, $\chi^2_3 \approx 32.66$), a joint posterior $d_{\mathrm{int}} = 264.67 \pm 67.26\text{ km/s}$ ($\ln B_{20} = +3.717$), **yet internal tension $\chi^2_3 = 17.81$ even with free $\mathbf{d}_{\mathrm{int}}$** (Planck aberration and $v_{\mathrm{LSS}}$ disagree under a common intrinsic-dipole shift!).

### 5.2 DESI DR1 3D Vector Audit (`F6`), Eq. (13) Catch (`F8`) & Schur Conditioning

Auditing all four tracers in `arXiv:2608.30914v1` p. 8 **Table III** against the CMB dipole $(369.82\text{ km/s}, 264.021^\circ, 48.253^\circ)$:

| Tracer | $v$ [km/s] | $(l, b)$ [deg] | $\Delta\theta_{\mathrm{CMB}}$ [deg] | $|\Delta\mathbf{v}|$ [km/s] | $\chi^2_{\mathrm{amp}}$ (1 dof) | $\chi^2_{\mathrm{3D,Rayleigh}}$ (3 dof) | Dir. $\sigma$ (Rayleigh) |
|---|---|---|---|---|---|---|---|
| BGS | 118.41 | (335.37, 20.57) | 62.52 | 332.22 | 10.93 | 15.97 | 1.55 |
| LRG | 262.61 | (158.21, 52.79) | **61.02** | 334.10 | 10.81 | 39.58 | **4.97** |
| ELG | 220.05 | (337.03, -73.09) | **131.09** | **540.52** | 23.71 | 254.93 | **9.60** |
| QSO | 357.95 | (203.19, 17.03) | **58.08** | **353.40** | 0.053 | **15.42** | **2.73** |

A common-vector fit to `(LRG, ELG, QSO)` gives `183.60 km/s` with internal $\chi^2 = \mathbf{129.73}$ (6 dof), demonstrating that tracer directions strongly disfavor a single universal dipole shift (`F6`). On p. 5 Eq. (13) of `arXiv:2608.30914v1`, the printed growth factor $D_1(a) = a^3 H(a)\frac{5\Omega_m}{2}\int_0^a da'/(a'^3 H(a')^3)$ contains a spurious $a^3$ and omits $H_0^2$: in pure MD it yields $a^4/H_0^2$ instead of $a$ (`F8`).

For a symmetric polar-cap mask of sky fraction $f_{\mathrm{sky}}$, eliminating the monopole yields the exact Schur-complement condition number $\kappa(S) = (3 - 2 f_{\mathrm{sky}})/f_{\mathrm{sky}}$ (`6.8235` at $f_{\mathrm{sky}} = 0.34$, confirmed in C++17) and polar-axis error inflation $\sigma_z/\sigma_z^{\mathrm{full}} = f_{\mathrm{sky}}^{-3/2}$ (`5.044x` at $f_{\mathrm{sky}}=0.34$). Uniform weights $w \sim U[1, 2.5]$ inflate estimator variance by `1.2201x`.

---

## 6. Slurm CPU Numerical Suite (Rev-1 Jobs `64068307`, `64068799`; Baseline `64031325`)

Source: `scripts/run_slurm_computations.py` $\to$ `data/slurm_results.json` (`2.1768 s` on `nid004101`).

- **Module A (Continuous superhorizon isocurvature power-law scan):** For $P_S(k) = A_I \theta(k_{\max}-k)$ with $\Delta D_2^{\mathrm{iso}} \le 384\,\mu\mathrm{K}^2$ ($C_2^{\mathrm{iso}} \le 5.413\times 10^{-11}$), requiring $d_{\mathrm{int,rms}} = 1.5\times 10^{-3}$ (`4.09 mK`) **fails for every $A_I \le 1.0$** (`A_I = 0.01` requires `73,338 uK^2`; `A_I = 0.2` requires `3,667 uK^2`; `A_I = 1.0` requires `733.4 uK^2`). The maximum allowed rms dipole at $A_I = 1.0$ is `3.478 mK` (`1.276e-3`).
- **Module B (Statistical-isotropy $\Lambda\mathrm{CDM}$ intrinsic dipole in an explicitly subtracted observer frame):** We work in Newtonian gauge using the zero-baryon shape-corrected Eisenstein–Hu/BBKS transfer function $T(k)$ (noting explicitly that acoustic oscillations and Silk damping for $k \gtrsim 0.01\,\mathrm{Mpc}^{-1}$ are omitted) on a `6075`-point oscillation-resolving $k$-grid ($800$ log points on $[10^{-6}, 10^{-3}]\,\mathrm{Mpc}^{-1}$ plus $\ge 24$ points per $2\pi/r_{\mathrm{dec}}$ cycle up to $0.1\,\mathrm{Mpc}^{-1}$; half-resolution convergence `1.457e-4`) and `4000`-point $a$-grid. Subtracting the observer's local peculiar velocity modes $\mathbf{v}_0(\mathbf{k})$ weighted by $W_{\mathrm{sub}}(k)$ while **retaining the emitter velocity $F_1^{v_{\mathrm{dec}}}(k)$ at all $k$** and **combining all retained amplitudes linearly before squaring** (zero overlap; exact split partition check `rel_err = 1.304e-16`):

  $$F_1^{\mathrm{int}}(k) = F_1^{\mathrm{SW}}(k) + F_1^{\mathrm{ISW}}(k) + F_1^{v_{\mathrm{dec}}}(k) + \bigl[1 - W_{\mathrm{sub}}(k)\bigr] F_1^{v_0}(k).$$

  Exact superhorizon cancellation ratio at $k = 10^{-6}\,\mathrm{Mpc}^{-1}$ is `2.057e-5`. Sanity checks give $D_2^{\mathrm{SW+ISW+v_{dec}}} = 988.34\,\mu\mathrm{K}^2$ ($962.53\,\mu\mathrm{K}^2$ without $v_{\mathrm{dec}}$, vs. Planck `1016 uK^2`) and unsubtracted total dipole rms `3742.1 uK` (`411.6 km/s`; subhorizon $v_0(k > H_0)$ alone `410.8 km/s`). Exact 3D isotropic Gaussian ($\chi^2_3$) tail probabilities $P(|\mathbf{d}| \ge z\sigma_{1d}) = \operatorname{erfc}(z/\sqrt{2}) + \sqrt{2/\pi}\,z\,e^{-z^2/2}$ across sharp cutoffs $W_{\mathrm{sub}} = \Theta(k - k_{\mathrm{cut}})$ ($k_{\max} = 0.05\,\mathrm{Mpc}^{-1}$) are:

  | Cutoff $k_{\mathrm{cut}}/H_0$ | $d_{\mathrm{int,rms}}$ [$\mu$K] | $\sigma_{1d}$ [$\mu$K] | $z$ (`1.5 mK`) | $\log_{10} P_{3D}$ (`1.5 mK`) | $z$ (`3.36 mK`) | $\log_{10} P_{3D}$ (`3.36 mK`) | $z$ (`3.88 mK`) | $\log_{10} P_{3D}$ (`3.88 mK`) |
  |---|---|---|---|---|---|---|---|---|
  | `0` (all $v_0$ sub.) | 46.19 | 26.67 | 56.25 | -685.32 | 126.07 | -3449.20 | 145.62 | -4602.84 |
  | `0.25` | 44.43 | 25.65 | 58.48 | -741.01 | 131.08 | -3729.08 | 151.41 | -4976.28 |
  | `0.5` | 40.72 | 23.51 | 63.81 | -882.37 | 143.02 | -4439.38 | 165.20 | -5924.05 |
  | **`1.0` (fiducial)** | **45.92** | **26.51** | **56.58** | **-693.48** | **126.82** | **-3490.20** | **146.49** | **-4657.55** |
  | `2.0` | 113.35 | 65.44 | 22.92 | -112.83 | 51.38 | -571.55 | 59.35 | -763.09 |
  | `5.0` | 270.69 | 156.28 | 9.60 | -19.12 | 21.51 | -99.26 | 24.85 | -132.80 |
  | `10.0` | 501.41 | 289.49 | 5.18 | -5.20 | 11.61 | -28.32 | 13.42 | -38.05 |
  | `20.0` | 911.58 | 526.30 | 2.85 | -1.36 | 6.39 | -8.14 | 7.38 | -11.05 |

  Smooth spherical top-hat subtraction $W_{\mathrm{ret}}(k; R) = 3 j_1(kR)/(kR)$ yields `465.28 uK` ($R=1\,\mathrm{Gpc}$, `5.58 sigma` at `1.5 mK`), `255.81 uK` ($2\,\mathrm{Gpc}$, `10.16 sigma`), `123.91 uK` ($H_0^{-1} = 4.43\,\mathrm{Gpc}$, `20.97 sigma`), `65.78 uK` ($8\,\mathrm{Gpc}$, `39.50 sigma`), and `34.63 uK` ($r_{\mathrm{dec}} = 13.95\,\mathrm{Gpc}$, `75.02 sigma`). High-$k$ convergence at fiducial $k_{\mathrm{cut}} = H_0$ stabilizes to `0.001 uK`: `45.744 -> 45.887 -> 45.914 -> 45.919 -> 45.920 uK` for $k_{\max} = 0.005, 0.01, 0.02, 0.05, 0.1\,\mathrm{Mpc}^{-1}$ (Silk-damped diagnostic at $k_D = 0.14\,\mathrm{Mpc}^{-1}$: `45.800 uK`). Non-additive single-component diagnostics at $k_{\max}=0.05\,\mathrm{Mpc}^{-1}$: SW `41.36 uK`, ISW `35.39 uK`, $v_{\mathrm{dec}}$ `3.87 uK`, superhorizon $k\le H_0$ total `28.60 uK`, subhorizon $k>H_0$ (`SW+ISW+v_dec`) `35.92 uK`.

- **Module C (Correlated $2\times 2$ $(\beta^A, \beta^D)$ Fisher forecasts):** *Explicit surrogate caveat:* uses a calibrated **analytic Silk-damped acoustic TT+EE surrogate** ($\ell_A = 301$, $\ell_D = 1380$), **excluding TE/ET cross-spectra** (validated against PRD Eq. (A5) at $\ell = 1000$: `0.027372` vs. `0.027379`, `0.025%`).

| Survey | $f_{\mathrm{sky}}$ | $\sigma_A^{\mathrm{marg}}$ [km/s] | $\sigma_D^{\mathrm{marg}}$ [km/s] | $\rho_{AD}$ | Marg. Inflation | $\sigma(d_{\mathrm{int}})$ w/ $L_d$ [mK] | Expected Null 95% [mK] |
|---|---|---|---|---|---|---|---|
| Planck 2018-like | 0.73 | 32.88 | 250.68 | 0.0663 | 1.0022 | 0.4410 | 1.2327 |
| Simons Obs.-like | 0.40 | 13.32 | 161.85 | 0.0674 | 1.0023 | 0.3460 | 0.9673 |
| CMB-S4-like | 0.40 | 6.90 | 110.36 | 0.0754 | 1.0029 | 0.3302 | 0.9230 |
| Ideal ($\ell_{\max}=2000$) | 1.00 | 14.35 | 129.83 | 0.0274 | 1.0004 | 0.3494 | 0.9768 |
| Ideal ($\ell_{\max}=3000$) | 1.00 | 6.60 | 86.71 | 0.0644 | 1.0021 | 0.3297 | 0.9215 |
| Ideal ($\ell_{\max}=4000$) | 1.00 | 3.87 | 65.30 | 0.1112 | 1.0062 | 0.3261 | 0.9115 |
| Ideal ($\ell_{\max}=5000$) | 1.00 | 2.93 | 52.38 | 0.1325 | 1.0089 | 0.3252 | 0.9092 |

Correlated $(\beta^A, \beta^D)$ marginalization inflates errors by `<0.9%` even at $\ell_{\max}=5000$, while stochastic lensing $L_d/\sqrt{3} = 35.66\text{ km/s}$ sets an irreducible ceiling $\sigma(d_{\mathrm{int}}) \approx 0.325\text{ mK}$ (`q95 ~ 0.91 mK`) without external delensing.

---

## 7. Primary-Source Audit (`data/audit_results.json`)

Strictly partitioned into `checked_by_calculation` (every boolean computed dynamically from SymPy/Arb; zero hardcoded `verified`/`confirmed` flags) and `manual_reading_only` across **`19` opened sources** (`5` card sources + `14` additional primary papers).

### 7.1 `checked_by_calculation` (`9/9` reproduced)

| ID | Source & PDF Location | Discrepancy / Check | Key Computed Metric |
|---|---|---|---|
| `F1` | `arXiv:2602.05700v1`, p. 4 Eq. (23) | Missing $1/\ln 10$ in $x_{\mathrm{eff}} = 2.5\Phi/N$ | Ratio `2.30258509299` |
| `F2` | `arXiv:2512.03867v1`, p. 3 Eq. (21) | Spurious $1/H$ on LHS and $H_0^3$ in Bianchi V integral | Nonzero MD residual; exact residual `0` |
| `F3` | `arXiv:2507.20462v1`, p. 4 Eq. (2.12) | Prints $C_{\mathrm{kin},1} - C_{\mathrm{in},1}$ instead of vector inequality | `3.31015x` vs. exact anti-aligned |
| `F4` | `arXiv:2507.20462v1`, p. 10 Eq. (4.9) | Prints $T_0^2$ in denominator (numeric bound uses numerator) | Right `384.0 uK^2` vs. printed `6.96e-24` |
| `F5` | `arXiv:2207.01569` Sec. III.1/III.3 & App. D (`eq:solutionslatetime`, `eq:CMBDT`, `eq:vrxi`) vs. `arXiv:2507.20462v1` Eqs. (3.7)–(3.9) | `(-0.18, -0.24, -0.24)` ($f_c=1$) vs. `(-0.27, -0.33, -0.33)` (baryons); missing $+4\mathcal{H} v_{\mathrm{rel}}$ in `eq:vrxi` | `LCDM` `-0.27445` (`1.65%` vs. Chen+25); `f_c=1` `5/3|\psi_{\mathrm{dec}}|=0.2127`; `eq:vrxi` shift `+0.15172` gives `(-0.1763, -0.2375, -0.2332)` |
| `F6` | `arXiv:2608.30914v1`, p. 8 Table III | 3D spherical vector check of DESI DR1 tracers | QSO `58.08°`, LRG `61.02°`, ELG `131.09°`, `|Δv_QSO| = 353.4 km/s` |
| `F7` | `arXiv:2011.08385v2`, p. 3–4 Table III | Isotropic 3D Gaussian vs. published 95% upper bounds | `2.952 / 3.030 mK` vs. `<3.6 / <3.7 mK` |
| `F8` | `arXiv:2608.30914v1`, p. 5 Eq. (13) | Spurious $a^3$ and missing $H_0^2$ in $D_1(a)$ | Printed MD `a^4/H_0^2` vs. exact `a` |
| `C1_RNQ16_LCDM` | `arXiv:1603.02664v2`, p. 10 Eq. (3.29) | MD $r^2$ mimicry tested in flat $\Lambda\mathrm{CDM}$ | `|mismatch| = 3.308%` (no $v_d$) |

### 7.2 `manual_reading_only` (`5` items)

- `M1` (`arXiv:2505.23526v2`): Colloquium synthesis of NVSS, TGSS, SUMSS, WENSS, RACS-low, VLASS, and CatWISE2020 dipoles (`~5.1 sigma` Secrest+22; `~6.4 sigma` combined Z-score with Wagenveld+23; TGSS flux calibration explanation).
- `M2` (`arXiv:2404.07929`): Redshift-integrated kinematic dipole equivalence to observed local $(\tilde x, \tilde\alpha)$ with vanishing boundary terms.
- `M3` (`arXiv:2605.27520v1`): Disjoint multi-cut flux-bin Poisson likelihood with UltraNest nested sampling.
- `M4` (`arXiv:1303.5087`): Planck 2013 XXVII first detection of CMB Doppler/aberration modulation ($v = 384 \pm 78 \pm 115\,\mathrm{km/s}$, without DD removal).
- `M5` (`arXiv:2107.10846v2`): Companion PRD paper detailing DD removal, 48-direction simulation calibration, and Planck/SO/CMB-S4 forecasts.

---

## 8. Limitations and Open Questions

1. **Observational resolution remains open:** Neither our analytic bounds nor existing Planck/LSS analyses establish whether $d_{\mathrm{int}}$ is nonzero or consistent with the `45.92 uK` ($k_{\mathrm{cut}}=H_0$) $\Lambda\mathrm{CDM}$ expectation; external delensing, full multi-frequency DD foreground separation (e.g., LiteBIRD/PIXIE-class spectra), and systematics-hardened LSS/Euclid/Roman/LSST tomography are required.
2. **Module B smooth transfer caveat:** Module B uses the zero-baryon shape-corrected Eisenstein–Hu/BBKS transfer function $T(k)$ without acoustic oscillations (Silk damping tested diagnostically via $k_D = 0.14\,\mathrm{Mpc}^{-1}$, shifting fiducial rms only `-0.26%` from `45.92` to `45.80 uK`).
3. **Module C surrogate model:** The $2\times 2$ Fisher forecast uses a calibrated analytic Silk-damped TT+EE spectrum excluding TE/ET cross-spectra; exact Boltzmann spectra with realistic beams/foreground residuals will shift absolute $\sigma_A, \sigma_D$ modestly without changing the qualitative $L_d/\sqrt{3}$ floor.
4. **Isotropic Gaussian approximation in Theorem 4A:** Our `2.95/3.03 mK` comparison reproduces an idealized isotropic 3D Gaussian; full non-Gaussian directional covariances and residual systematics explain why Ferreira & Quartin (2021) quote `<3.6/<3.7 mK`.
5. **Pure-MD no-go scope in Theorem 1C:** The $\phi_d(r) \equiv 0$ uniqueness theorem applies to radius-independent adiabatic/isocurvature potentials analytic at $r = 0$ in pure MD with $v_g^d$ retained; time-varying or non-analytic dipolar modes remain unrestricted by this theorem alone.
