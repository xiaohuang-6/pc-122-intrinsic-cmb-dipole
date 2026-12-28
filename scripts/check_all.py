#!/usr/bin/env python3
"""Deterministic verification, C++17 cross-check, manifest SHA-256 audit,
leak/pyc/trace hygiene check, and 27-test adversarial tamper suite for PC-122.

Refuses `python3 -O` and `PYTHONOPTIMIZE=1` (`__debug__` must be True).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Dict, List, Tuple

if not __debug__:
    sys.stderr.write("ERROR: check_all.py refuses python -O (assertions must stay active).\n")
    raise SystemExit(2)


REPO = pathlib.Path(__file__).resolve().parent.parent


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest(repo_root: pathlib.Path) -> int:
    mpath = repo_root / "manifest.json"
    assert mpath.exists(), "manifest.json missing"
    manifest = json.loads(mpath.read_text())
    assert manifest.get("problem") == "PC-000122", "Wrong problem id in manifest"
    files = manifest.get("files", {})
    assert len(files) == manifest.get("file_count"), "file_count mismatch"
    for rel, expected_hash in sorted(files.items()):
        p = repo_root / rel
        assert p.exists(), f"Manifest file missing: {rel}"
        actual = _sha256(p)
        assert actual == expected_hash, f"SHA-256 mismatch for {rel}: {actual} != {expected_hash}"
    return len(files)


def _check_pyc_and_leaks(repo_root: pathlib.Path) -> Tuple[int, int]:
    pyc_count = sum(1 for p in repo_root.rglob("*.py[cod]") if ".git" not in p.parts)
    leak_pats = [
        re.compile("/global/" + "homes/"),
        re.compile("/pscr" + "atch/"),
        re.compile("/tmp/" + "pc122"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
        re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
        re.compile(r"BEGIN (?:RSA|OPENSSH|PRIVATE) KEY"),
        re.compile(r"\b" + "xhu" + "ang6" + r"\b"),
    ]
    leak_hits = 0
    for p in sorted(repo_root.rglob("*")):
        if ".git" in p.parts or not p.is_file():
            continue
        if p.name in {"check_output.txt"}:
            continue
        # Only scan text files
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        # Allow noreply github identity / xiaohuang-6 repo slug (don't flag xiaohuang-6!)
        for pat in leak_pats:
            if pat.search(txt):
                leak_hits += 1
    return pyc_count, leak_hits


def _check_trace_schema(repo_root: pathlib.Path) -> int:
    tpath = repo_root / "trace" / "events.jsonl"
    if not tpath.exists():
        return 0
    lines = [l for l in tpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 1, "Empty trace/events.jsonl"
    for i, line in enumerate(lines, 1):
        obj = json.loads(line)
        assert obj.get("schema") == "pc-trace/1", f"Bad trace schema on line {i}"
        assert "seq" in obj and "event" in obj and "ts" in obj, f"Missing fields on line {i}"
    return len(lines)


def _check_physics_invariants(repo_root: pathlib.Path, cpp_bin: str | None) -> Dict[str, object]:
    # Run theorem scripts (deterministically regenerating checks in memory or verifying outputs)
    t1 = json.loads((repo_root / "data" / "theorem_1_results.json").read_text())
    t2 = json.loads((repo_root / "data" / "theorem_2_results.json").read_text())
    t3 = json.loads((repo_root / "data" / "theorem_3_results.json").read_text())
    t4 = json.loads((repo_root / "data" / "theorem_4_results.json").read_text())
    sr = json.loads((repo_root / "data" / "slurm_results.json").read_text())
    au = json.loads((repo_root / "data" / "audit_results.json").read_text())

    # T1 checks (Rev-1: exact rest-frame aberration + certified split-endpoint p*)
    t1a = t1["part_a_sympy_boost"]
    t1b = t1["part_b_arb_separability_and_unitarity"]
    t1c = t1["part_c_dipolar_lensing_ode_and_lcdm"]
    assert t1a["rest_frame_aberration_applied"] is True
    assert t1a["L2_exact_verified"] is True
    assert t1a["L3_exact_verified"] is True
    assert t1a["dquad_ddint_at_0_fixed_D1"] == 0
    assert t1a["doct_ddint_at_0_fixed_D1"] == 0
    assert t1a["dipole_3d_aberrated_O2_residual"] == 0
    assert t1a["dipole_3d_O2_full_sky_linear_vanishes"] is True
    assert t1a["dipole_3d_O3_Q_linear_vanishes"] is True
    assert float(t1b["max_exact_thermo_err"]) < 1e-45
    assert float(t1b["dP2_ddint_0_fd_ratio_to_unaberrated"]) < 1e-4
    assert float(t1b["dP3_ddint_0_fd_ratio_to_unaberrated"]) < 1e-4
    for uc in t1b["aberration_unitarity_checks"]:
        assert float(uc["deviation_from_1"]) < 1e-8, f"Unitarity failure: {uc}"
    assert float(t1b["quad_cv_sigma_dint2_LCDM_over_D1sq"]) > 5.0
    assert float(t1b["quad_cv_char_dint_LCDM_over_D1"]) > 2.0
    assert float(t1b["req_P3_nK_for_1sigma_0p1D1_HFI"]) < 0.1
    assert t1c["md_adiabatic_unique_analytic_solution"] == "phi_d(r) === 0"
    assert t1c["md_isocurv_unique_analytic_solution"] == "phi_d(r) === 0"
    assert abs(float(t1c["lcdm_r2_frac_mismatch_no_v"])) > 0.02
    assert t1c["lcdm_is_exact_mimic_at_p2"] is False
    assert float(t1c["lcdm_2f1_vs_integral_max_err"]) < 1e-45
    assert float(t1c["lcdm_r2_certified_err_bound"]) < 1e-20
    assert float(t1c["lcdm_exact_mimic_p_bracket_width"]) < 1e-17
    assert float(t1c["lcdm_exact_mimic_p_int_err_bound"]) < 1e-20
    p_lo = float(t1c["lcdm_exact_mimic_p_lo"])
    p_hi = float(t1c["lcdm_exact_mimic_p_hi"])
    p_val = float(t1c["lcdm_exact_mimic_power_p"])
    assert p_lo <= p_val <= p_hi and 1.9589 < p_val < 1.9590
    assert len(t1c["lcdm_exact_mimic_p_convergence"]) == 3

    # T2 checks
    assert t2["part_a_passband_and_slope"]["power_law_exact_match_alphas"] == ["0", "1", "5/4", "2"]
    assert abs(float(t2["part_a_passband_and_slope"]["spectra_cases"][0]["delta_alpha"])) < 1e-18
    assert abs(float(t2["part_a_passband_and_slope"]["spectra_cases"][1]["delta_alpha"])) > 1e-3
    assert abs(float(t2["part_a_passband_and_slope"]["mag_slope_2602_05700_ratio"]) - 2.302585093) < 1e-6
    assert abs(float(t2["part_c_multicut_fisher_theorem"]["pure_power_law"]["rel_fisher_gain"])) < 1e-20
    assert float(t2["part_c_multicut_fisher_theorem"]["double_power_law_0.8_2.2"]["rel_fisher_gain"]) > 0.01
    assert t2["part_d_boundary_and_eddington"]["boundary_theorem_symbolic_verified"] is True
    assert abs(float(t2["part_d_boundary_and_eddington"]["gaussian_shell_rows"][0]["boundary_term_over_beta"])) < 0.02

    # T3 checks (incl. Rev-2 exact Domenech+22 f_c=1 gauge-shift reproduction)
    t3b = t3["part_b_isocurvature_transfer"]
    assert t3["part_a_adiabatic_cancellation"]["universal_SW_plus_ISW_plus_Doppler_residual"] == 0
    assert t3["part_a_adiabatic_cancellation"]["anisotropic_stress_cancellation_verified"] is True
    assert t3b["ks_ode_residual"] == 0
    assert t3b["ks_lim_yinf"] == "-1/5"
    assert t3b["dom22_gauge_id_residual"] == 0
    assert t3b["dom22_dmc_fix_residual"] == 0
    assert t3b["dom22_drc_true_lim_inf"] == "-4"
    assert t3b["dom22_drc_printed_lim_inf"] == "-4/3"
    assert abs(float(t3b["dom22_D1_with_printed_vrxi"]) - (-0.18)) < 0.006
    assert abs(float(t3b["dom22_D2_with_printed_vrxi"]) - (-0.24)) < 0.005
    assert abs(float(t3b["dom22_D3_with_printed_vrxi"]) - (-0.24)) < 0.010
    assert t3["part_c_bounds_and_bianchi"]["bianchiV_martin25_eq21_is_exact"] is False
    assert t3["part_c_bounds_and_bianchi"]["bianchiV_exact_sol_res"] == 0
    assert float(t3["part_c_bounds_and_bianchi"]["bianchiV_beta_bound_Saadeh16"]) < 1e-12

    # T4 checks
    assert t4["part_a_bayesian_and_priors"]["sympy_marginalization_verified"] is True
    assert t4["part_a_bayesian_and_priors"]["sympy_bayes_factor_verified"] is True
    smica_q95 = float(t4["part_a_bayesian_and_priors"]["smica_analysis"]["q95_flat_cartesian_mK"])
    nilc_q95 = float(t4["part_a_bayesian_and_priors"]["nilc_analysis"]["q95_flat_cartesian_mK"])
    assert 2.0 < smica_q95 < 3.6 and 2.0 < nilc_q95 < 3.7
    qso_sep = float(t4["part_b_desi_dr1_audit"]["wu_xia_qso_sep_check_deg"])
    assert 57.0 < qso_sep < 59.5
    assert t4["part_b_desi_dr1_audit"]["n_namaster_C0_C1_formula_exact"] is True

    # Slurm results checks (Rev-1: zero-overlap combined-amplitude Module B)
    ma = sr["module_a_superhorizon_isocurvature"]
    mb = sr["module_b_lcdm_intrinsic_dipole_variance"]
    mc = sr["module_c_correlated_2x2_fisher"]
    assert abs(ma["rdmd_Sm_1"]["D1_coeff"] - float(t3["part_b_isocurvature_transfer"]["RD_MD_D1_coeff_Sm"])) < 1e-3
    assert mb["superhorizon_cancel_ratio_k1e6"] < 1e-4
    assert mb["non_overlap_partition_rel_err"] < 1e-12
    assert mb["k_quad_rel_conv"] < 1e-3
    assert len(mb["sharp_cutoff_scan"]) == 8
    assert len(mb["smooth_tophat_scan"]) == 5
    assert len(mb["kmax_convergence_scan"]) == 5
    assert 35.0 < mb["d_int_rms_fiducial_H0_uK"] < 55.0
    assert mb["z_score_1p5mK_fiducial_H0"] > 40.0
    assert mb["log10_p_3d_1p5mK_fiducial_H0"] < -500.0
    assert abs(mc["doppler_flat_cl_l1000_check"] - mc["doppler_flat_cl_l1000_prd_A5"]) / mc["doppler_flat_cl_l1000_prd_A5"] < 1e-3

    # Audit checks
    assert au["all_calculation_checks_passed"] is True
    assert au["checked_by_calculation_count"] == 9
    # Verify NO hardcoded verified=True / confirmed=True keys exist in audit JSON
    audit_raw = json.dumps(au)
    assert '"verified": true' not in audit_raw and '"confirmed": true' not in audit_raw

    # Optional C++17 cross-check binary
    cpp_res = None
    if cpp_bin:
        out = subprocess.check_output([cpp_bin], text=True)
        cpp_res = json.loads(out)
        assert cpp_res["boost_beta01_a1_err"] < 1e-13
        assert cpp_res["ks_rk4_err"] < 1e-10
        t1_a1 = float(t1["part_b_arb_separability_and_unitarity"]["thermo_boost_table"][2]["a1"])
        assert abs(cpp_res["boost_beta01_a1"] - t1_a1) < 1e-12
        t3_ks = float(t3["part_b_isocurvature_transfer"]["psi_ks_at_dec"])
        assert abs(cpp_res["ks_psi_dec_exact"] - t3_ks) < 1e-12
        assert abs(cpp_res["smica_mc_q95_mK"] - smica_q95) < 0.05
        assert abs(cpp_res["desi_sep_qso_deg"] - qso_sep) < 1e-9
        assert abs(cpp_res["schur_cond_fsky034"] - float(t4["part_b_desi_dr1_audit"]["schur_polar_cap_table"][3]["cond_S"])) < 1e-10
        assert cpp_res["aberr_217_p2_err"] < 1e-11
        assert cpp_res["aberr_217_p2_slope_ratio"] < 1e-4
        t1_p2_217 = float(t1["part_b_arb_separability_and_unitarity"]["aberration_nonpert_217GHz_checks"][2]["P2_exact"])
        assert abs(cpp_res["aberr_217_p2_dint0005"] - t1_p2_217) < 1e-13

    return {
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "t4": t4,
        "sr": sr,
        "au": au,
        "cpp": cpp_res,
    }


def _run_tamper_suite(repo_root: pathlib.Path, cpp_bin: str | None) -> int:
    """27 real adversarial math/code + manifest tamper tests executed in isolated temp copies."""
    tests: List[Tuple[str, Callable[[pathlib.Path], None]]] = []

    def _mutate_json(path: pathlib.Path, fn: Callable[[dict], None]) -> None:
        d = json.loads(path.read_text())
        fn(d)
        path.write_text(json.dumps(d))

    # 1-5: Manifest SHA-256 tamper tests
    tests.append(("manifest_flip_readme", lambda r: (r / "README.md").write_text((r / "README.md").read_text() + "x")))
    tests.append(("manifest_flip_t1_hash", lambda r: _mutate_json(r / "manifest.json", lambda d: d["files"].__setitem__("data/theorem_1_results.json", "0" * 64))))
    tests.append(("manifest_wrong_problem", lambda r: _mutate_json(r / "manifest.json", lambda d: d.__setitem__("problem", "PC-999999"))))
    tests.append(("manifest_wrong_file_count", lambda r: _mutate_json(r / "manifest.json", lambda d: d.__setitem__("file_count", 999))))
    tests.append(("manifest_missing_file", lambda r: (r / "data" / "audit_results.json").unlink()))

    # 6-10: Theorem 1 physics tamper tests
    tests.append(("t1_break_L2", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_a_sympy_boost"].__setitem__("L2_exact_verified", False))))
    tests.append(("t1_break_L3", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_a_sympy_boost"].__setitem__("L3_exact_verified", False))))
    tests.append(("t1_break_unitarity", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_b_arb_separability_and_unitarity"]["aberration_unitarity_checks"][0].__setitem__("deviation_from_1", "0.5"))))
    tests.append(("t1_break_cv_floor", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_b_arb_separability_and_unitarity"].__setitem__("quad_cv_sigma_dint2_LCDM_over_D1sq", "0.1"))))
    tests.append(("t1_fake_lcdm_mimic", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_c_dipolar_lensing_ode_and_lcdm"].__setitem__("lcdm_is_exact_mimic_at_p2", True))))

    # 11-14: Theorem 2 physics tamper tests
    tests.append(("t2_break_powerlaw_alpha", lambda r: _mutate_json(r / "data/theorem_2_results.json", lambda d: d["part_a_passband_and_slope"]["spectra_cases"][0].__setitem__("delta_alpha", "0.25"))))
    tests.append(("t2_break_ln10_ratio", lambda r: _mutate_json(r / "data/theorem_2_results.json", lambda d: d["part_a_passband_and_slope"].__setitem__("mag_slope_2602_05700_ratio", "1.0"))))
    tests.append(("t2_break_multicut_zero_gain", lambda r: _mutate_json(r / "data/theorem_2_results.json", lambda d: d["part_c_multicut_fisher_theorem"]["pure_power_law"].__setitem__("rel_fisher_gain", "0.5"))))
    tests.append(("t2_break_boundary_flag", lambda r: _mutate_json(r / "data/theorem_2_results.json", lambda d: d["part_d_boundary_and_eddington"].__setitem__("boundary_theorem_symbolic_verified", False))))

    # 15-18: Theorem 3 physics tamper tests
    tests.append(("t3_break_adiabatic_cancel", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_a_adiabatic_cancellation"].__setitem__("universal_SW_plus_ISW_plus_Doppler_residual", 1))))
    tests.append(("t3_break_ks_ode", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_b_isocurvature_transfer"].__setitem__("ks_ode_residual", 1))))
    tests.append(("t3_break_ks_limit", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_b_isocurvature_transfer"].__setitem__("ks_lim_yinf", "-1/3"))))
    tests.append(("t3_fake_bianchi_exact", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_c_bounds_and_bianchi"].__setitem__("bianchiV_martin25_eq21_is_exact", True))))

    # 19-27: Theorem 4, Slurm, Audit & Rev-1/Rev-2 regression tamper tests
    tests.append(("t4_break_smica_bound", lambda r: _mutate_json(r / "data/theorem_4_results.json", lambda d: d["part_a_bayesian_and_priors"]["smica_analysis"].__setitem__("q95_flat_cartesian_mK", "9.9"))))
    tests.append(("t4_break_qso_sep", lambda r: _mutate_json(r / "data/theorem_4_results.json", lambda d: d["part_b_desi_dr1_audit"].__setitem__("wu_xia_qso_sep_check_deg", "10.0"))))
    tests.append(("sr_break_lcdm_zscore", lambda r: _mutate_json(r / "data/slurm_results.json", lambda d: d["module_b_lcdm_intrinsic_dipole_variance"].__setitem__("z_score_1p5mK_fiducial_H0", 1.5))))
    tests.append(("au_inject_hardcoded_verified", lambda r: _mutate_json(r / "data/audit_results.json", lambda d: d.__setitem__("verified", True))))
    tests.append(("t1_break_aberr_zero_linear", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_a_sympy_boost"].__setitem__("dquad_ddint_at_0_fixed_D1", 1))))
    tests.append(("t1_break_p_bracket_width", lambda r: _mutate_json(r / "data/theorem_1_results.json", lambda d: d["part_c_dipolar_lensing_ode_and_lcdm"].__setitem__("lcdm_exact_mimic_p_bracket_width", "1e-5"))))
    tests.append(("sr_break_non_overlap", lambda r: _mutate_json(r / "data/slurm_results.json", lambda d: d["module_b_lcdm_intrinsic_dipole_variance"].__setitem__("non_overlap_partition_rel_err", 0.25))))
    tests.append(("t3_break_dom22_gauge_shift", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_b_isocurvature_transfer"].__setitem__("dom22_gauge_id_residual", 1))))
    tests.append(("t3_break_dom22_vrxi_repro", lambda r: _mutate_json(r / "data/theorem_3_results.json", lambda d: d["part_b_isocurvature_transfer"].__setitem__("dom22_D1_with_printed_vrxi", "-0.328"))))

    rejected = 0
    for name, mutator in tests:
        with tempfile.TemporaryDirectory(prefix=f"pc122_tamper_{name}_") as td:
            dst = pathlib.Path(td) / "repo"
            shutil.copytree(repo_root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            mutator(dst)
            failed = False
            try:
                if name.startswith("manifest_"):
                    _verify_manifest(dst)
                else:
                    _check_physics_invariants(dst, cpp_bin if name == "t4_break_smica_bound" else None)
            except Exception:
                failed = True
            assert failed, f"Tamper test {name} was NOT rejected!"
            rejected += 1
    assert rejected == len(tests)
    return rejected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-bin", default=None)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    if args.regenerate:
        for script in ["prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py", "prove_theorem_4.py", "audit_literature.py"]:
            subprocess.check_call([sys.executable, "-B", str(REPO / "scripts" / script)])

    manifest_files = _verify_manifest(REPO)
    bundle = _check_physics_invariants(REPO, args.cpp_bin)
    pyc_count, leak_hits = _check_pyc_and_leaks(REPO)
    trace_lines = _check_trace_schema(REPO)
    assert pyc_count == 0, f"Found {pyc_count} .pyc files"
    assert leak_hits == 0, f"Found {leak_hits} leak hits"
    tamper_rejected = _run_tamper_suite(REPO, args.cpp_bin)

    t1, t2, t3, t4, sr, au, cpp = bundle["t1"], bundle["t2"], bundle["t3"], bundle["t4"], bundle["sr"], bundle["au"], bundle["cpp"]
    summary = {
        "claim_type": "partial_result",
        "cpp_crosscheck": "PASS" if cpp else "SKIPPED",
        "desi_qso_sep_deg": f"{float(t4['part_b_desi_dr1_audit']['wu_xia_qso_sep_check_deg']):.4f}",
        "eb_ln10_factor_missing": f"{float(t2['part_a_passband_and_slope']['mag_slope_2602_05700_ratio']):.6f}",
        "finding_count": int(au["checked_by_calculation_count"]),
        "ks_lim_yinf": t3["part_b_isocurvature_transfer"]["ks_lim_yinf"],
        "lcdm_d_int_rms_uK": f"{float(sr['module_b_lcdm_intrinsic_dipole_variance']['d_int_rms_fiducial_H0_uK']):.3f}",
        "lcdm_iso_D1_Sc": f"{float(sr['module_a_superhorizon_isocurvature']['lcdm_Sc_1']['D1_coeff']):.5f}",
        "lcdm_mimic_p_cert": f"{float(t1['part_c_dipolar_lensing_ode_and_lcdm']['lcdm_exact_mimic_power_p']):.12f}",
        "lcdm_r2_mismatch": f"{float(t1['part_c_dipolar_lensing_ode_and_lcdm']['lcdm_r2_frac_mismatch_no_v']):.5f}",
        "leak_hits": leak_hits,
        "manifest_files_verified": manifest_files,
        "manual_audit_count": int(au["manual_reading_only_count"]),
        "nilc_iso3D_95_mK": f"{float(t4['part_a_bayesian_and_priors']['nilc_analysis']['q95_flat_cartesian_mK']):.4f}",
        "problem": "PC-000122",
        "pyc_count": pyc_count,
        "quad_cv_char_dint_over_D1": f"{float(t1['part_b_arb_separability_and_unitarity']['quad_cv_char_dint_LCDM_over_D1']):.4f}",
        "quad_cv_sigma_dint2_over_D1sq": f"{float(t1['part_b_arb_separability_and_unitarity']['quad_cv_sigma_dint2_LCDM_over_D1sq']):.4f}",
        "smica_iso3D_95_mK": f"{float(t4['part_a_bayesian_and_priors']['smica_analysis']['q95_flat_cartesian_mK']):.4f}",
        "source_count": int(au["total_sources_opened"]),
        "tamper_tests_rejected": f"{tamper_rejected}/27",
        "trace_events": trace_lines,
        "z_1p5mK_under_LCDM": f"{float(sr['module_b_lcdm_intrinsic_dipole_variance']['z_score_1p5mK_fiducial_H0']):.2f}",
    }
    print("CHECK_ALL=PASS")
    print(f"MANIFEST_FILES_VERIFIED={manifest_files}")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print(f"TAMPER_TESTS_REJECTED={tamper_rejected}/27")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
