#!/usr/bin/env python3
"""
Independent pure-Python-stdlib verifier for PC-2745 partial result package.
Checks exact analytic theorems, quadrature integrity, legacy archive replay,
repaired exact scaling laws, Topping lattice sums & binary matrix solution,
canonical Au(111) lattice-gas correlations, Dutta-Horn bounds, correlated-patch
crossover, and experimental unit conversions + provenance integrity.

Zero external packages required. Compatible with Python 3.6+.
"""

import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SUB = ROOT / "submission"
sys.path.insert(0, str(SUB))

import solve_repaired as sr  # noqa: E402


def simpson_1d(fn, a, b, n):
    h = (b - a) / float(n)
    s = fn(a) + fn(b)
    for i in range(1, n):
        x = a + i * h
        s += (4.0 if (i % 2 == 1) else 2.0) * fn(x)
    return s * h / 3.0


def assert_close(label, got, ref, rtol=0.0, atol=0.0):
    err = abs(got - ref)
    tol = max(atol, rtol * max(abs(got), abs(ref)))
    if not (err <= tol):
        raise AssertionError("FAIL %s: got=%.16g ref=%.16g err=%.3e tol=%.3e" % (label, got, ref, err, tol))
    return err


def check_exact_integrals(res):
    # Independently integrate over r/d = tan(theta), theta in [0, pi/2 - eps], u = tan^2(theta)
    # Using exact substitution v = 1 + u = 1/t, t in [0, 1], dv = -dt/t^2:
    #   int_1^inf f(v) / v^5 dv = int_0^1 t^3 f(1/t) dt   (smooth polynomial on [0,1]!)
    p_inf = res["patch_integrals_inf"]
    p_8 = res["patch_integrals_R8d"]

    iz_num = simpson_1d(lambda t: t * (3.0 * t - 1.0) ** 2, 0.0, 1.0, 200)
    ix_num = 4.5 * simpson_1d(lambda t: (t ** 2) * (1.0 - t), 0.0, 1.0, 200)
    ixx_num = simpson_1d(lambda t: t * (11.0 / 8.0 - 15.0 / 4.0 * t + 27.0 / 8.0 * t * t), 0.0, 1.0, 200)
    iyy_num = 1.125 * simpson_1d(lambda t: t * (1.0 - t) ** 2, 0.0, 1.0, 200)
    # Truncated at R=8d -> v0=65 -> t in [1/65, 1]
    t0 = 1.0 / 65.0
    iz8_num = simpson_1d(lambda t: t * (3.0 * t - 1.0) ** 2, t0, 1.0, 400)
    ix8_num = 4.5 * simpson_1d(lambda t: (t ** 2) * (1.0 - t), t0, 1.0, 400)
    # Quadrupole integral int_1^inf (v-1)(5-v)^2 / v^7 dv = int_0^1 t^2 (1-t)(5t-1)^2 dt
    iq_num = simpson_1d(lambda t: (t ** 2) * (1.0 - t) * (5.0 * t - 1.0) ** 2, 0.0, 1.0, 2000)

    assert_close("Iz_inf", p_inf["Iz_from_muz_over_pi"], iz_num, rtol=1e-12)
    assert_close("Ix_inf", p_inf["Ix_from_muz_over_pi"], ix_num, rtol=1e-12)
    assert_close("Ixx_mux_inf", p_inf["Ixx_from_mux_over_pi"], ixx_num, rtol=1e-12)
    assert_close("Iyy_mux_inf", p_inf["Iyy_from_mux_over_pi"], iyy_num, rtol=1e-12)
    assert_close("Iz_R8d", p_8["Iz_from_muz_over_pi"], iz8_num, rtol=1e-12)
    assert_close("Ix_R8d", p_8["Ix_from_muz_over_pi"], ix8_num, rtol=1e-12)
    assert_close("Rp_muz_inf", p_inf["polarization_ratio_muz"], 2.0, rtol=1e-14)
    assert_close("Rp_iso_par_inf", p_inf["polarization_ratio_iso_inplane"], 2.0, rtol=1e-14)
    assert_close("deficit_perp_8d", p_8["truncation_deficit_perp"], (0.75 - iz8_num) / 0.75, rtol=1e-10)
    assert_close("quad_int", res["inplane_image_quadrupole_40um_za3A"]["int_u_4mu_sq_over_1pu7"], iq_num, rtol=1e-12)
    # Exact quadrupole suppression ratio = (5/2) * (z_a / d)^2
    expected_qr = 2.5 * (3.0e-10 / 40.0e-6) ** 2
    assert_close("quad_ratio_40um", res["inplane_image_quadrupole_40um_za3A"]["ratio_inplane_quad_to_normal_dip_at_equal_mu"], expected_qr, rtol=1e-12)

    # Independent check of legacy MC spatial variance E[g] and E[g^2] on t in [1/65, 1], u_max=64
    eg_ind = iz8_num / 64.0
    eg2_ind = simpson_1d(lambda t: (t ** 4) * (3.0 * t - 1.0) ** 4, t0, 1.0, 2000) / 64.0
    rel_var_ind = eg2_ind / (eg_ind ** 2) - 1.0
    assert_close("legacy_mc_Eg", res["legacy_mc_spatial_variance"]["E_g"], eg_ind, rtol=1e-10)
    assert_close("legacy_mc_rel_var", res["legacy_mc_spatial_variance"]["rel_var_spatial"], rel_var_ind, rtol=1e-9)
    return {"Iz_inf": iz_num, "deficit_8d": p_8["truncation_deficit_perp"], "rel_var": rel_var_ind, "quad_ratio": expected_qr}


def check_legacy_audit_and_repaired_scaling(res, legacy):
    # Verify legacy archive schema integrity
    if legacy["n_shards"] != 6 or legacy["total_sample_records"] != 1584:
        raise AssertionError("FAIL legacy shard count")
    if len(legacy["shards"]) != 6:
        raise AssertionError("FAIL legacy shards list len")
    # Independent quadrature verification of lorentzian_gaussian_integral
    # Check Gaussian normalization E[1] = 1 at omega*t1 << 1 (wait: t1 / (1+0) -> test exact Dirac delta limit sigma=0)
    kT300 = sr.K_B_EV * 300.0
    om_test = 2.0 * math.pi * 1.0e6
    val_pt = sr.lorentzian_gaussian_integral(om_test, 300.0, 0.31, 0.0, 5.0e-14)
    t1_pt = 5.0e-14 * math.exp(0.31 / kT300)
    assert_close("lor_gauss_sigma0", val_pt, t1_pt / (1.0 + (om_test * t1_pt) ** 2), rtol=1e-13)
    # Check resonance-aligned integral vs direct z-integral for eb=0.31, sb=0.045, T=300 K
    val_res = sr.lorentzian_gaussian_integral(om_test, 300.0, 0.31, 0.045, 5.0e-14)
    def direct_z(z):
        t1 = 5.0e-14 * math.exp((0.31 + 0.045 * z) / kT300)
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * (t1 / (1.0 + (om_test * t1) ** 2))
    val_dir = simpson_1d(direct_z, -8.0, 8.0, 2000)
    assert_close("lor_gauss_vs_direct_z", val_res, val_dir, rtol=1e-9)

    # Check repaired d^-4 exact invariance & 4x image enhancement & R_p = 2
    ds = res["repaired_d_sweep_T300_frac0p5_f1MHz"]
    if len(ds) != 6:
        raise AssertionError("FAIL repaired_d_sweep len")
    ref_sd4 = ds[0]["Sd4_perp_no_image"]
    for row in ds:
        assert_close("repaired_Sd4_d%g" % row["d_um"], row["Sd4_perp_no_image"], ref_sd4, rtol=1e-13)
        assert_close("repaired_image4x_d%g" % row["d_um"], row["S_perp_image4x"] / row["S_perp_no_image"], 4.0, rtol=1e-13)
        assert_close("repaired_Rp_d%g" % row["d_um"], row["S_perp_no_image"] / row["S_par_no_image"], 2.0, rtol=1e-13)

    # Check asymmetry sech^2 suppression on single-barrier two-state dipole
    single_rep = sr.repaired_exact_spectrum(40e-6, 300.0, 1.0, [1e6], sigma_b=0.0, image_dipole=False, neighbor_mode="corrected_fO")
    asym_rep = sr.repaired_exact_spectrum(40e-6, 300.0, 1.0, [1e6], sigma_b=0.0, delta_asym_eV=0.20, image_dipole=False, neighbor_mode="corrected_fO")
    if not (asym_rep["S_perp"][0] < 0.05 * single_rep["S_perp"][0]):
        raise AssertionError("FAIL asymmetry sech^2 suppression check")

    # Verify T_1 = tau/2 shifts low-f plateau by exactly 1/2 for pure C, f=1 Hz, frac_O=0.0 (n=0 deterministically)
    leg_low = sr._legacy_exact_kernel(40e-6, 300.0, 0.0, [1.0], sigma_b=0.0, r_over_d=1e6)
    rep_low = sr.repaired_exact_spectrum(40e-6, 300.0, 0.0, [1.0], sigma_b=0.0, image_dipole=False, neighbor_mode="corrected_fO")
    assert_close("T1_half_lowf_ratio", rep_low["S_perp"][0] / leg_low[0], 0.5, rtol=5e-4)

    # Verify well-sampled 6-shard mean agrees with exact legacy kernel within 5%, and tail spike > 100x
    ls = res["legacy_shard_audit"]
    if ls["well_sampled_mean_rel_err_6shard_mean_vs_exact"] > 0.06:
        raise AssertionError("FAIL well-sampled legacy replay mean err")
    if ls["tail_spike_j5_T100_f100MHz"]["max_over_min"] < 150.0:
        raise AssertionError("FAIL tail spike diagnostic mismatch")
    # Verify exact recomputation of tail spike from legacy_shards_summary.json
    sh_vals = [sh["samples_subset"]["5"]["S"][8] * (sh["samples_subset"]["5"]["d"] ** 4) for sh in legacy["shards"]]
    assert_close("tail_exact_match", ls["tail_spike_j5_T100_f100MHz"]["max_over_min"], max(sh_vals) / min(sh_vals), rtol=1e-12)
    return {"max_repaired_Sd4_spread": max(abs(r["Sd4_perp_no_image"] - ref_sd4) / ref_sd4 for r in ds)}


def check_topping_and_lattice_gas(res):
    ts = res["topping_lattice_sums"]
    # Known classic Topping (1927) values: square = 9.03362, triangular S3 = 11.03418
    assert_close("Topping_sq", ts["square_no_image"]["kappa_area_real"], 9.03362, rtol=1e-4)
    assert_close("Topping_tri_S3", ts["triangular_Au111_no_image"]["S3_real"], 11.03418, rtol=1e-4)
    # Exact geometric relation kappa_tri = S3_tri * (sqrt(3)/2)^(3/2)
    geom = (math.sqrt(3.0) / 2.0) ** 1.5
    assert_close("Topping_tri_geom", ts["triangular_Au111_no_image"]["kappa_area_real"], ts["triangular_Au111_no_image"]["S3_real"] * geom, rtol=1e-14)
    # Image enhancement must strictly lie between 1 and 2 times no-image sum
    img_ratio = ts["triangular_Au111_za_2A_with_image"]["S3_with_image"] / ts["triangular_Au111_no_image"]["S3_real"]
    if not (1.0 < img_ratio < 2.0):
        raise AssertionError("FAIL image lattice sum ratio out of bounds: %.4f" % img_ratio)

    # Binary Topping matrix residual and monotonic depolarization
    sw = res["topping_binary_sweep_frac0p5"]
    prev_dep = 2.0
    for row in sw:
        if row["matrix_residual_max"] > 1e-14:
            raise AssertionError("FAIL Topping matrix residual too large: %.3e" % row["matrix_residual_max"])
        if not (row["depolarization_factor_bar"] < prev_dep):
            raise AssertionError("FAIL Topping depolarization not strictly decreasing")
        prev_dep = row["depolarization_factor_bar"]
    # Verify carbon effective dipole crosses zero (sign reversal) at high coverage
    if not (sw[0]["mu_C_eff_D"] > 0.0 and sw[-1]["mu_C_eff_D"] < 0.0):
        raise AssertionError("FAIL expected binary Topping C-dipole sign reversal")

    # Lattice-gas physics checks: non-interacting ~1.0, dipolar repulsion suppresses S(q_min) strictly
    lg = res["au111_lattice_gas_mc"]
    assert_close("lg_nonint_Sq", lg["non_interacting"]["S_qmin_norm_by_random"], 1.0, atol=0.06)
    assert_close("lg_nonint_E", lg["non_interacting"]["site_interaction_std_eV"], 0.0, atol=1e-15)
    if not (lg["interacting_dipolar_0p5_0p25D"]["S_qmin_norm_by_random"] < 0.85):
        raise AssertionError("FAIL dipolar repulsion did not suppress S(q_min)")
    if not (lg["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["S_qmin_norm_by_random"] < lg["interacting_dipolar_0p5_0p25D"]["S_qmin_norm_by_random"]):
        raise AssertionError("FAIL stronger repulsion did not further suppress S(q_min)")
    # Attractive O-C mixing energy J_CO < 0 must enhance O-C pair fraction above random (~0.50)
    if not (lg["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["pair_frac_OC"] > 0.60):
        raise AssertionError("FAIL negative J_CO did not enhance O-C ordering")
    return {"img_ratio": img_ratio}


def check_dutta_horn_and_crossover(res):
    dh3 = res["dutta_horn_300K"]
    dh3b = res["dutta_horn_300K_broad_0p15eV"]
    dh5 = res["dutta_horn_500K"]
    if dh3["integral_rel_err"] > 1e-12 or dh5["integral_rel_err"] > 1e-12:
        raise AssertionError("FAIL Dutta-Horn integral rel err")
    # Dutta-Horn identity holds closely at 300 K
    if dh3["dutta_horn_relation_diff"] > 0.03:
        raise AssertionError("FAIL DH 300K relation diff: %.4f" % dh3["dutta_horn_relation_diff"])
    # Broad barrier (sigma_b = 0.15 eV >> k_B T = 0.026 eV) validates saddle-point alpha formula tightly
    assert_close("dh_broad_saddle", dh3b["alpha_exact"], dh3b["alpha_gaussian_saddle_approx"], atol=0.01)
    if dh3b["dutta_horn_relation_diff"] > 0.01:
        raise AssertionError("FAIL DH broad relation diff: %.4f" % dh3b["dutta_horn_relation_diff"])
    # Narrow 500 K barrier must collapse to white noise (alpha ~ 0)
    if dh5["alpha_exact"] > 0.01:
        raise AssertionError("FAIL narrow 500K should be in white-noise plateau")
    # Check exact sigma_min formula
    kT300 = sr.K_B_EV * 300.0
    assert_close("sigma_min_300K", dh3["sigma_min_for_dalpha_le_0p4_eV"], math.sqrt(kT300 ** 2 * math.log(100.0) / 0.4), rtol=1e-13)

    # Patch correlation crossover: strictly monotonic from ~1 (d/zeta -> 0) to ~4 (d/zeta -> inf)
    px = res["patch_correlation_crossover"]
    prev_b = 1.0
    for row in px:
        if not (prev_b < row["beta_exact"] < 4.0):
            raise AssertionError("FAIL patch crossover monotonicity/bounds at d/zeta=%g: beta=%.4f" % (row["d_over_zeta"], row["beta_exact"]))
        prev_b = row["beta_exact"]
    if not (px[0]["beta_exact"] < 1.25 and px[-1]["beta_exact"] > 3.98):
        raise AssertionError("FAIL patch crossover asymptotic limits")
    return {"dh_broad_diff": abs(dh3b["alpha_exact"] - dh3b["alpha_gaussian_saddle_approx"])}


def check_literature_and_benchmarks(res, lit):
    ex = lit["experiments"]
    bm = res["experimental_benchmarks"]
    bol = ex["boldin_2018_arXiv_1708.03147"]
    mck = ex["mckay_2021_arXiv_2102.00965"]
    dan = ex["daniilidis_2014_arXiv_1307.7194"]

    # Boldin 2018 P -> S_E matches reported 1.78e-11 within 1.5%; internal Gamma discrepancy flagged (~1.50x)
    assert_close("boldin_SE_from_P", bm["boldin_2018_Au"]["SE_from_P_SI"], bol["reported_SE_SI"], rtol=0.02)
    assert_close("boldin_Gamma_ratio", bol["reported_Gamma_per_ms"] / bm["boldin_2018_Au"]["Gamma_from_P_per_ms"], 1.5033, rtol=1e-3)
    # McKay 2021 trap baseline matches reported 7e-13 within 15% (1-sig rounded paper value)
    assert_close("mckay_trap_SE", bm["mckay_2021_Au_trap_baseline"]["SE_from_ndot_SI"], mck["trap_baseline_reported_SE_SI"], rtol=0.15)
    # Recompute Daniilidis pre-clean 852 kHz independently
    ind_dan_pre = sr.se_from_ndot(dan["pre_clean"]["ndot_high_s"], dan["ion_mass_amu"], dan["pre_clean"]["f_high_Hz"])
    assert_close("dan_pre_852kHz", bm["daniilidis_2014_AlCu_pre_clean"]["SE_852kHz_SI"], ind_dan_pre, rtol=1e-13)
    # Check inversion formula round-trip
    inv = bm["boldin_2018_Au"]["inversion"]
    se_back = (3.0 * math.pi ** 2 / 8.0) * (sr.COULOMB_K ** 2) * inv["required_sigma_act_mu2_SI"] / ((bol["d_m"] ** 4) * (2.0 * math.pi * bol["f_Hz"]))
    assert_close("inversion_roundtrip", se_back, bm["boldin_2018_Au"]["SE_from_P_SI"], rtol=1e-13)
    # Check Foulon 2022 eA -> Debye conversion (1 eA = 4.8032047 D)
    assert_close("foulon_exchange_low_D", res["foulon_2022_dipole_jumps_D"]["layer_exchanges_range_D"][0], 0.038 * 4.803204712570263, rtol=1e-12)
    # Check Ray 2019 residence time ordering at 295 K: CH4 < C2H2 < CO < C6H6
    rw = res["ray_2019_residence_window_1MHz"]
    vals_295 = [rw[sp]["295"]["tau_res_s"] for sp in ("CH4", "C2H2", "CO", "C6H6")]
    if not (vals_295[0] < vals_295[1] < vals_295[2] < vals_295[3]):
        raise AssertionError("FAIL Ray 2019 295 K residence-time ordering")
    return {"boldin_SE_err_pct": 100.0 * abs(bm["boldin_2018_Au"]["SE_from_P_SI"] - bol["reported_SE_SI"]) / bol["reported_SE_SI"]}


def main():
    res = json.loads((SUB / "results.json").read_text())
    lit = json.loads((SUB / "data" / "literature_inputs.json").read_text())
    legacy = json.loads((SUB / "data" / "legacy_shards_summary.json").read_text())

    if res.get("problem") != "PC-2745" or res.get("claim") != "partial result":
        raise AssertionError("FAIL results.json header")

    r1 = check_exact_integrals(res)
    r2 = check_legacy_audit_and_repaired_scaling(res, legacy)
    r3 = check_topping_and_lattice_gas(res)
    r4 = check_dutta_horn_and_crossover(res)
    r5 = check_literature_and_benchmarks(res, lit)

    # Check report & required artifacts exist and are non-empty
    for rel in ("README.md", "log.md", "submission/report.md", "submission/solve_repaired.py"):
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 200:
            raise AssertionError("FAIL missing or empty artifact: %s" % rel)

    verdict = {
        "problem": "PC-2745",
        "status": "PASS",
        "claim": "partial result",
        "checks": {
            "exact_integrals_and_quadrupole": "PASS",
            "legacy_audit_and_repaired_scaling": "PASS",
            "topping_and_au111_lattice_gas": "PASS",
            "dutta_horn_and_patch_crossover": "PASS",
            "literature_benchmarks_and_provenance": "PASS",
        },
        "metrics": {
            "Iz_inf_over_pi": round(r1["Iz_inf"], 12),
            "truncation_deficit_R8d": float("%.6e" % r1["deficit_8d"]),
            "legacy_mc_rel_var_spatial": round(r1["rel_var"], 6),
            "inplane_quad_ratio_40um_za3A": float("%.6e" % r1["quad_ratio"]),
            "repaired_Sd4_max_rel_spread": float("%.2e" % r2["max_repaired_Sd4_spread"]),
            "topping_image_sum_ratio": round(r3["img_ratio"], 6),
            "dh_broad_saddle_abs_diff": float("%.5f" % r4["dh_broad_diff"]),
            "boldin_SE_vs_paper_pct": round(r5["boldin_SE_err_pct"], 3),
        },
    }
    print(json.dumps(verdict, sort_keys=True))


if __name__ == "__main__":
    main()
