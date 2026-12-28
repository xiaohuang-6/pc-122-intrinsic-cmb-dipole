# PC-122 — Intrinsic Component of the Cosmic Microwave Background Temperature Dipole (`partial result`)

Repository accompanying Physics Commons submission **PC-122 (`PC-000122`)**: *"Intrinsic component of the cosmic microwave background temperature dipole"* (`Cosmology / CMB & large-scale anomalies`, `has_checker: false`).

## Scope and Claim Type

This submission is strictly a **partial result**. It does **not** claim to resolve whether a nonzero intrinsic CMB temperature dipole exists or to solve the cosmic dipole anomaly (radio/quasar vs. CMB kinematic dipole tension). Instead, it provides four **SymPy 1.14 + 80-digit `python-flint` Arb** certified theorems, a **zero-warning C++17 cross-check** (including a `10^6`-draw Monte Carlo check), a deterministic **Slurm CPU numerical suite**, and a **programmatic primary-source audit** (`9` `checked_by_calculation` items and `5` `manual_reading_only` items across `19` opened sources, zero hardcoded `verified`/`confirmed` booleans).

Full derivations, novelty-vs-prior-art comparisons, caveats, and primary-source audit tables are in [proof.md](proof.md).

## Key Results at a Glance

| Module | Certified Result |
|---|---|
| **Theorem 1** (`scripts/prove_theorem_1.py`) | Exact order-3 boosted blackbody expansion evaluating the rest-frame intrinsic dipole at the **exact aberrated rest-frame direction** $\hat n(\hat n')$ (all-orders 3D unit norm verified symbolically), proving zero linear response to $\mathbf{d}_{\mathrm{int}}$ at fixed $\mathbf{D}_1$ across the full $O(2)$ sky and $O(3)$ $2(Q-1)$ octupole term; closed-form $Q_2(x) = Q(x)^2 - x^2/12 - 2Q(x) + 1$. Quadrupole cosmic-variance floor on $d_{\mathrm{int}}^2$: $\sigma(d_{\mathrm{int}}^2)/D_1^2 = 7.4415$ (characteristic $|d_{\mathrm{int}}| = 2.7279\,D_1 = 9.171\,\mathrm{mK}$); octupole $\mathrm{SNR}=1$ at $|d_{\mathrm{int}}| = 0.1\,D_1$ requires `0.0591 nK` (HFI) / `0.2122 nK` (PIXIE). Exact aberration-kernel unitarity to `2.78e-24` ($\ell \le 3$, $\beta = 0.1$, $L_{\mathrm{trunc}} = 13$). Exact inductive **no-go theorem** for Roldan–Notari–Quartin (2016) Eq. (3.27) with emitter velocity retained ($\phi_d(r) \equiv 0$); in flat $\Lambda\mathrm{CDM}$, $r^2$ misses mimicry by `-3.308%` / `+3.691%`, with certified split-endpoint ${}_2F_1$ + `flint.acb.integral` IVT-bracketed mimicry exponent $p^* = 1.9589398983572600357 \pm 10^{-19}$ (error bound `4.481e-24`). |
| **Theorem 2** (`scripts/prove_theorem_2.py`) | Exact photon-counting vs. energy-integrating passband $\alpha_{\mathrm{eff}}$ (vanishes on pure power laws; $\Delta\alpha = +0.01051$ on broken power law and $-0.02122$ with an edge Gaussian emission line). Exact magnitude-to-flux slope identity $x = (2.5/\ln 10)\,\Phi(m_{\lim})/N$ (`2.302585x` catch in `arXiv:2602.05700v1` p. 4 Eq. (23)). Exact $O(\beta^3)$ dipole shift $-p(p-3)(p+1)/15$ (vanishes identically at $p=3$) and non-power-law curvature shift. Exact Cauchy–Schwarz multi-cut Fisher theorem (`+33.08%` Fisher / `+15.36%` SNR on Schechter $s_g = 0.7$; exact `0` on pure power laws). Exact sharp-redshift-boundary theorem (`+5.28\beta` on $[0.9, 1.0]$) and Eddington flux-noise theorem ($\tilde\alpha_{\mathrm{obs}} = \alpha(S_*) - c_\alpha x \sigma_{\ln S}^2$). |
| **Theorem 3** (`scripts/prove_theorem_3.py`) | Universal leading-$O(k r_{\mathrm{dec}})$ superhorizon adiabatic dipole cancellation for arbitrary smooth $w(\tau)$ and arbitrary anisotropic stress $\pi_{\mathrm{AS}}(\tau)$, plus pure-MD $O((kr)^3)$ ratio $|a_{10}/a_{30}| = \sqrt{21}/2 = 2.2913$. Exact Kodama–Sasaki RD+MD isocurvature ODE solution yielding $D_1 = -0.27502\,S_c k r_{\mathrm{dec}}$, $D_2 = -0.32792\,S_c (k r_{\mathrm{dec}})^2$, $D_3 = -0.32434\,S_c (k r_{\mathrm{dec}})^3$ (matching `arXiv:2507.20462v1` Eqs. (3.7)–(3.9) `-0.27, -0.33, -0.33` to `1.6–2.4%` in full $\Lambda\mathrm{CDM}$). Exact `f_c=1` reproduction of `arXiv:2207.01569` (`-0.18, -0.24, -0.24`): withdrawing prior Rev-1/v1 `f_c=0.8426`/omitted-ISW claim and identifying the missing $+4\mathcal{H} v_{\mathrm{rel}}$ gauge shift in Appendix D (`\label{eq:vrxi}`), which shifts exact `f_c=1` `(-0.3280, -0.3892, -0.3849)` by `+0.15172` to `(-0.1763, -0.2375, -0.2332)`. Exact vector dipole inequality (`3.31x` catch vs. Eq. (2.12) of `arXiv:2507.20462v1`), $T_0^2$ placement catch in Eq. (4.9), and exact tilted Bianchi V Riccati ODE (`arXiv:2512.03867v1` p. 3 Eq. (21) spurious $1/H$ and $H_0^3$ catch; Saadeh+16 bound $\beta_{\mathrm{BV}} < 1.52\times 10^{-13}$). |
| **Theorem 4** (`scripts/prove_theorem_4.py`) | Analytic 3D vector Gaussian marginalization over $(\beta, L_d)$ and Savage–Dickey Bayes factors. SMICA/NILC isotropic 3D Gaussian 95% upper bounds: `2.9521 / 3.0303 mK` (flat 3D Cartesian), `2.0911 / 2.1575 mK` (flat radial), `3.2205 / 3.2935 mK` (full $L_d$ 3D) vs. published `<3.6 / <3.7 mK` (`arXiv:2011.08385v2` Table III). Joint SMICA+LSS (`797 ± 87 km/s`): internal tension $\chi^2_3 = 17.81$ even with free $d_{\mathrm{int}}$. DESI DR1 (`arXiv:2608.30914v1` p. 8 Table III) 3D vector audit: QSO `58.08°` (`|Δv| = 353.4 km/s`), LRG `61.02°`, ELG `131.09°`, common-fit internal $\chi^2 = 129.73$ (6 dof). Polar-cap Schur condition number $(3 - 2 f_{\mathrm{sky}})/f_{\mathrm{sky}}$ (`6.82` at $f_{\mathrm{sky}} = 0.34$) and polar-axis error inflation $f_{\mathrm{sky}}^{-3/2}$ (`5.04x`). |
| **Slurm Numerical Suite** (`scripts/run_slurm_computations.py`, Rev-1 `64068307`) | **Module A:** Full RD+MD+baryon+$\Lambda$ ODE gives $D_1 = -0.27445$, $D_2 = -0.32419$, $D_3 = -0.32222$ ($S_c = 1$), confirming `arXiv:2507.20462v1` to `1.6–2.4%`; scale-invariant $P_S = A_I \theta(k_{\max}-k)$ with $d_{\mathrm{int,rms}} = 1.5\times 10^{-3}$ violates $\Delta D_2^{\mathrm{iso}} \le 384\,\mu\mathrm{K}^2$ for all $A_I \le 1$. **Module B:** Zero-overlap local-velocity-subtracted Newtonian-gauge frame ($v_{\mathrm{dec}}$ retained at all $k$, amplitudes combined before squaring, `6075`-point oscillation-resolving $k$-grid, `partition_rel_err = 1.30e-16`): fiducial $k_{\mathrm{cut}}=H_0$ gives `45.92 uK` rms (`56.58 sigma`, $\log_{10} P_{3D} = -693.48$ at `1.5 mK`), with sharp ($k_{\mathrm{cut}}/H_0 \in [0, 20]$: `46.19 -> 40.72 -> 911.58 uK`), top-hat ($R \in [1, 13.95]\,\mathrm{Gpc}$), and $k_{\max} \in [0.005, 0.1]\,\mathrm{Mpc}^{-1}$ convergence scans. **Module C:** Correlated $2\times 2$ $(\beta^A, \beta^D)$ Fisher forecasts on a calibrated **analytic Silk-damped TT+EE surrogate** (explicitly excluding TE/ET cross-spectra): $\rho_{AD}$ rises `0.027 -> 0.133` ($\ell_{\max} = 2000 \to 5000$), `<0.9%` marginalization inflation, while stochastic $L_d/\sqrt{3} = 35.66\text{ km/s}$ sets an irreducible floor $\sigma(d_{\mathrm{int}}) \approx 0.325\text{ mK}$ without external delensing. |
| **Literature Audit** (`scripts/audit_literature.py`) | `19` opened sources (`5` card sources including Wikipedia HTTP 200 + `14` additional primary arXiv papers); `9` `checked_by_calculation` items (`F1`–`F8` + `C1_RNQ16_LCDM`), `5` `manual_reading_only` items (`M1`–`M5`). Zero hardcoded `verified`/`confirmed` booleans. |

## Repository Layout

- `proof.md` — Complete mathematical proofs, numerical tables, novelty-vs-prior-art comparison, caveats, and primary-source audit.
- `scripts/prove_theorem_1.py` .. `scripts/prove_theorem_4.py` — Symbolic SymPy + 80-dps `python-flint` Arb proof scripts.
- `scripts/run_slurm_computations.py` — Deterministic Slurm CPU numerical suite (`Module A/B/C`).
- `scripts/audit_literature.py` — Programmatic primary-source audit.
- `scripts/crosscheck.cpp` — Standalone zero-warning C++17 cross-check (`boost`, RK4 Kodama–Sasaki, Ellis–Baldwin, `10^6`-draw SMICA MC, DESI angles, Schur condition number).
- `scripts/check_all.py` — Manifest SHA-256 verification, physics/audit invariant checks, C++17 cross-check comparison, hygiene checks (`PYC_COUNT=0`, `LEAK_HITS=0`, `pc-trace/1`), and `27` isolated adversarial tamper tests (refuses `python3 -O` and `PYTHONOPTIMIZE=1`).
- `scripts/slurm_job.sbatch` — Slurm batch script used to generate all `data/*.json` outputs.
- `data/*.json` — Verified machine-readable outputs and primary-source extract metadata (no redistributed third-party PDFs or `.tex`).
- `trace/events.jsonl` — Redacted `pc-trace/1` chronological milestone log.
- `manifest.json` — SHA-256 manifest of all tracked repository files except `manifest.json` and `check_output.txt`.
- `check_output.txt` — Recorded output of `PYTHONDONTWRITEBYTECODE=1 bash verify.sh`.
- `verify.sh` — Single-command deterministic verifier (compiles `crosscheck.cpp` with `-std=c++17 -O2 -Wall -Wextra -Werror` and runs `check_all.py`).

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

Dependencies: `bash`, `g++` (C++17), Python 3.13 with `sympy 1.14.0`, `python-flint 0.9.0`, `numpy`, `scipy`. Pass `--regenerate` to `scripts/check_all.py` to re-run Theorems 1–4 and `audit_literature.py` in place (about ~1 minute on 1 CPU core).

## License & Attribution

Code is licensed under **Apache-2.0** (`LICENSE`); text and generated data are published under **CC BY 4.0**. No third-party PDFs, `.tex` sources, or checkers are redistributed.
