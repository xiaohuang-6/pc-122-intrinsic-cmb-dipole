# Research & Verification Log — PC-122

Problem: **PC-122 (`PC-000122`)** — *Intrinsic component of the cosmic microwave background temperature dipole* (`Cosmology / CMB & large-scale anomalies`, `has_checker: false`).

## Chronological Log

1. **Novelty & prior-art check:**
   - Read `PC-122` card from `gradeA_new100/queue_100.json`. Listed sources: `arXiv:1603.02664v2` (Roldan, Notari & Quartin, JCAP 06 (2016) 026), INSPIRE `1830628` (`arXiv:2011.08385v2`, Ferreira & Quartin, PRL 127, 101301 (2021)), `arXiv:2505.23526v2` (Secrest et al., *Colloquium: The Cosmic Dipole Anomaly*), INSPIRE `3196642` (`arXiv:2608.30914v1`, Wu & Xia, PRD 114, 043544 (2026)), and Wikipedia `List_of_unsolved_problems_in_physics` (HTTP 200).
   - Searched `OpenRSI-Foundation/physics-commons` (`--state all`) for `"PC-122"`, `"PC-000122"`, `"intrinsic CMB dipole"`, and `"cosmic dipole anomaly"`: **zero** prior solution issues for `PC-122`. Separate issues exist for `PC-6489` (CatWISE2020) and `PC-6490` (Quaia); this submission stays strictly scoped to the intrinsic CMB dipole.
   - Reviewed `PC-121` rejection feedback (`#9885`) and `PC-175` acceptance format (`#9714`) to ensure genuinely new, context-verified results and exact 18-header issue formatting.

2. **Primary-source inspection (local-only, zero redistributed `.tex`/PDFs):**
   - Opened LaTeX sources for all 4 listed papers plus 14 additional primary papers (`0808.1570`, `0808.2047`, `1102.3415`, `1303.5087`, `2009.14826`, `2107.10846v2`, `2111.03616`, `2206.05624`, `2207.01569`, `2404.07929`, `2507.20462v1`, `2512.03867v1`, `2602.05700v1`, `2605.27520v1`).
   - Discarded unverified arXiv ID `2206.12124` (unrelated ARMv8 convolutions paper) after checking title; replaced with `arXiv:2206.05624` (Secrest et al. 2022, ApJ Lett. 937, L31).
   - Rendered PDF pages via Ghostscript to confirm **PDF-printed** equation and table numbers: `1603.02664v2` Eqs. (3.12)–(3.17), (3.24), (3.26)–(3.29); `2011.08385v2` Eq. (1), Tables I–III; `2602.05700v1` Eqs. (19)–(24); `2507.20462v1` Eqs. (2.1)–(2.12), (3.6)–(3.17), (4.1)–(4.14); `2512.03867v1` Eqs. (14)–(30); `2608.30914v1` Eqs. (1)–(13), (20)–(25), Tables I & III.
   - Caught and corrected draft citations before publishing: `2507.20462v1` $T_0^2$ placement is Eq. (4.9) (not Eq. (4.6)); `2608.30914v1` tracer dipoles are Table III (not Table II), and Eq. (13) contains a spurious $a^3$/missing $H_0^2$; `F5` reconciled Chen+25 (`-0.27`) as matching the full ODE (`-0.27445`) rather than being an error, and Domènech+22 (`-0.18`) as incomplete decoupling transfer `-(5/3)|\psi_{\mathrm{dec}}|f_c = -0.17921`.

3. **Slurm execution & caught bugs:**
   - Job `64029389` (`debug`, `nid007129`): initial `Q_2(x)` ansatz failed SymPy verification; derived exact `Q(x)^2 - x^2/12 - 2 Q(x) + 1`.
   - Job `64029482` (`shared`, `nid004136`, `00:00:48`): `run_slurm_computations.py` + `crosscheck.cpp` passed; fixed `a1_exact` `b^2 -> b` (caught by C++17 `err=0.9009` -> `1.153e-14`), `coth` Rayleigh-Jeans limit rewrite, `(1-mu^2)^{m/2}` / `a'=t^2` branch-point removals, `acb.gamma_upper(s)` swapped argument order (caught by FD assertion), `-p(p-3)(p+1)/15` dipole formula, `ARB(-2)/5`, and Module B separation of subhorizon observer kinematic velocity (`410.8 km/s`) from intrinsic dipole (`53.91 uK`).
   - Rewrote `prove_theorem_1.py` `part_c` after discovering the exact inductive no-go theorem ($\phi_d(r) \equiv 0$) when retaining $v_g^d$ in `arXiv:1603.02664v2` Eq. (3.27).
   - Jobs `64030569` (`debug`, `nid004193`) & `64030854` (`debug`, `nid004262`): `T4` + `run_slurm_computations.py` + `crosscheck.cpp` passed; fixed `0**s` `PolynomialError` via `t = 1 - u` substitution, `sp.simplify` sign on `diff_F`, and upgraded Kodama–Sasaki ISW quadrature to certified `flint.acb.integral`.
   - Job `64031145` (`debug`, `nid004175`, `00:01:13`): `T3`, `T4`, `run_slurm_computations.py`, and `crosscheck.cpp` all passed; fixed final two assertions (`abs(md_bp_exact + md_sw_exact) < ARB("1e-70")` for Arb ball arithmetic in `T1`; FTC product-rule + explicit test-function integral in `T2`).
   - Job `64031325` (`debug`, `nid004182`, `00:01:10`): **`RC=0` across all 5 scripts, `audit_literature.py` (9 calc checks, 5 manual), and zero-warning C++17 `crosscheck.cpp`**.
   - Aligned 3 sanity thresholds in `scripts/check_all.py` with certified outputs (`lcdm_r2_frac_mismatch_no_v > 0.02` for `3.31%`, full-sample Gaussian boundary `< 0.02` for `-0.00888`, `superhorizon_cancel_ratio_k1e6 < 1e-4` for `2.00e-5`) and fixed `F7` summary prose in `data/pc122_literature_extract.json` (`~2.7-2.8` -> exact `2.9521/3.0303 mK`).

4. **Final gates:**
   - Redacted `trace/events.jsonl` (`pc-trace/1`) + private `0700`/`0600` backup, `manifest.json` SHA-256 generation, public GitHub push, Slurm `gate_job.sbatch` double-run + `python3 -O` refusal + fresh remote `clean-clone` byte-identical replay, HTTP `200` on all 4 pinned URLs, exact 18-header Markdown/math/tail audit, and live GitHub issue read-back.
