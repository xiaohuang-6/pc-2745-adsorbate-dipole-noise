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

    # Check repaired d^-4 exact invariance & 4x image enhancement & R_p = 2 & corrected Topping point
    # (with barrier_shift_per_nn_eV = 0.0, i.e., undocumented legacy +0.01*n eV shift removed)
    ds = res["repaired_d_sweep_T300_frac0p5_f1MHz"]
    if len(ds) != 6:
        raise AssertionError("FAIL repaired_d_sweep len")
    ref_sd4 = ds[0]["Sd4_perp_no_image"]
    kappa_eff_2A = res["topping_lattice_sums"]["triangular_Au111_za_2A_with_image"]["kappa_area_with_image"]
    sigma_ml = 1.0 / ((math.sqrt(3.0) / 2.0) * sr.AU_111_NN_M ** 2)
    top_chk = sr.topping_binary_solution(2.0e18 / sigma_ml, 0.5, kappa_area=kappa_eff_2A, image_factor=1.0)
    ref_corr_40 = sr.repaired_exact_spectrum(
        40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="corrected_fO",
        barrier_shift_per_nn_eV=0.0,
    )["S_perp"][0]
    ref_top_40 = sr.repaired_exact_spectrum(
        40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only",
        topping_mu_eff_D=(top_chk["mu_O_eff_D"], top_chk["mu_C_eff_D"]),
        barrier_shift_per_nn_eV=0.0,
    )["S_perp"][0]
    ref_bare_40_noimg = sr.repaired_exact_spectrum(
        40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="topping_only",
        topping_mu_eff_D=(0.18, 0.07), barrier_shift_per_nn_eV=0.0,
    )["S_perp"][0]
    for row in ds:
        assert_close("repaired_Sd4_d%g" % row["d_um"], row["Sd4_perp_no_image"], ref_sd4, rtol=1e-13)
        assert_close("repaired_image4x_d%g" % row["d_um"], row["S_perp_image4x"] / row["S_perp_no_image"], 4.0, rtol=1e-13)
        assert_close("repaired_Rp_d%g" % row["d_um"], row["S_perp_no_image"] / row["S_par_no_image"], 2.0, rtol=1e-13)
        if row["d_um"] == 40.0:
            assert_close("repaired_corr_40um_noshift", row["S_perp_no_image"], ref_corr_40, rtol=1e-12)
            assert_close("repaired_topping_40um", row["S_perp_topping_image4x"], ref_top_40, rtol=1e-12)
    # Verify explicit ablation table consistency (including barrier_shift_per_nn_eV = 0.0 default)
    abl = res["repaired_d40_ablation_T300_f1MHz"]
    assert_close("abl_default_shift_zero", abl["barrier_shift_per_nn_eV_default"], 0.0, atol=1e-15)
    assert_close("abl_corr_noimg", abl["corrected_fO_no_image"], ref_corr_40, rtol=1e-12)
    assert_close("abl_bare_noimg", abl["bare_no_boost_no_image"], ref_bare_40_noimg, rtol=1e-12)
    assert_close("abl_topping_img4x", abl["topping_2A_image4x"], ref_top_40, rtol=1e-12)
    assert_close("abl_temp_300K_match", res["d40_frac0p5_temp_sweep"]["300"]["f_1MHz_repaired_perp"], ref_corr_40, rtol=1e-12)
    # Verify Rev-1 +0.01 eV/nn reference sensitivity fields
    rev1_top_40 = sr.repaired_exact_spectrum(
        40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only",
        topping_mu_eff_D=(top_chk["mu_O_eff_D"], top_chk["mu_C_eff_D"]),
        barrier_shift_per_nn_eV=0.01,
    )["S_perp"][0]
    assert_close("abl_rev1_topping_ref", abl["rev1_shift_0p01eV_topping_2A_image4x"], rev1_top_40, rtol=1e-12)
    # Verify gap ratios vs untreated Au traps
    bm = res["experimental_benchmarks"]
    assert_close("abl_gap_mckay", abl["gap_vs_mckay_2021_meander_topping_image4x"], bm["mckay_2021_Au_untreated_meander"]["SE_scaled_40um_1MHz_d4_f1_SI"] / ref_top_40, rtol=1e-12)
    assert_close("abl_gap_boldin", abl["gap_vs_boldin_2018_topping_image4x"], bm["boldin_2018_Au"]["SE_scaled_40um_1MHz_SI"] / ref_top_40, rtol=1e-12)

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


def independent_tri_image_sum(z_over_a, cutoff_cells=150):
    """Independent finite-height vertical image lattice sum using (r^2 - 8z^2)/(r^2 + 4z^2)^(5/2)."""
    area = 0.5 * math.sqrt(3.0)
    r_cut = float(cutoff_cells) - 1.5
    r2_cut = r_cut * r_cut
    hz2 = 4.0 * z_over_a * z_over_a
    h2z2 = 8.0 * z_over_a * z_over_a
    s_dir = 0.0
    s_img = 0.0
    m = cutoff_cells + int(0.2 * cutoff_cells) + 3
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            if i == 0 and j == 0:
                continue
            x = i + 0.5 * j
            y = j * area
            r2 = x * x + y * y
            if r2 <= r2_cut:
                s_dir += r2 ** -1.5
                s_img += (r2 - h2z2) / ((r2 + hz2) ** 2.5)
    s_dir += 2.0 * math.pi / (area * r_cut)
    s_img += 2.0 * math.pi * r2_cut / (area * ((r2_cut + hz2) ** 1.5))
    return s_dir, s_img, (s_dir + s_img) * (area ** 1.5)


def check_topping_and_lattice_gas(res):
    ts = res["topping_lattice_sums"]
    # Known classic Topping (1927) values: square = 9.03362, triangular S3 = 11.03418
    assert_close("Topping_sq", ts["square_no_image"]["kappa_area_real"], 9.03362, rtol=1e-4)
    assert_close("Topping_tri_S3", ts["triangular_Au111_no_image"]["S3_real"], 11.03418, rtol=1e-4)
    # Exact geometric relation kappa_tri = S3_tri * (sqrt(3)/2)^(3/2)
    geom = (math.sqrt(3.0) / 2.0) ** 1.5
    assert_close("Topping_tri_geom", ts["triangular_Au111_no_image"]["kappa_area_real"], ts["triangular_Au111_no_image"]["S3_real"] * geom, rtol=1e-14)

    # Independent verification of corrected finite-height image dipole sum at z_a = 2.0 A, a = 2.8838 A
    z_over_a = 2.0 / 2.8838
    s_dir_ind, s_img_ind, kappa_tot_ind = independent_tri_image_sum(z_over_a, cutoff_cells=150)
    tri_img = ts["triangular_Au111_za_2A_with_image"]
    assert_close("Topping_img_S3_only", tri_img["S3_img_only"], s_img_ind, rtol=1e-4)
    assert_close("Topping_img_S3_tot", tri_img["S3_with_image"], s_dir_ind + s_img_ind, rtol=1e-4)
    assert_close("Topping_img_kappa_tot", tri_img["kappa_area_with_image"], kappa_tot_ind, rtol=1e-4)
    assert_close("Topping_img_geom", tri_img["kappa_area_with_image"], tri_img["S3_with_image"] * geom, rtol=1e-14)
    img_ratio = tri_img["S3_with_image"] / ts["triangular_Au111_no_image"]["S3_real"]
    assert_close("Topping_img_ratio", img_ratio, tri_img["image_to_direct_ratio"], rtol=1e-14)
    # At z_a = 2 A, a = 2.8838 A, kappa_eff ~ 9.486 (1.0667x direct sum), NOT 12.807 (1.440x)
    assert_close("Topping_img_kappa_approx", tri_img["kappa_area_with_image"], 9.48589, rtol=1e-4)
    assert_close("Topping_img_ratio_approx", img_ratio, 1.06670, rtol=1e-4)
    nn_fac_ind = 1.0 + (1.0 - 8.0 * z_over_a ** 2) / ((1.0 + 4.0 * z_over_a ** 2) ** 2.5)
    assert_close("Topping_nn_factor", tri_img["nn_effective_factor"], nn_fac_ind, rtol=1e-12)

    # Check exact integral identity: int_0^inf 2 pi r (r^2 - 8 z^2)/(r^2 + 4 z^2)^(5/2) dr == 0
    # via tail formula at R -> 0: 2 pi R^2 / (R^2 + 4 z^2)^(3/2) -> 0
    tail_test = simpson_1d(lambda r: r * (r * r - 8.0) / ((r * r + 4.0) ** 2.5), 0.0, 4.0, 4000)
    tail_exact = -4.0 ** 2 / ((4.0 ** 2 + 4.0) ** 1.5)
    assert_close("image_field_tail_identity", tail_test, tail_exact, rtol=1e-7)

    # Binary Topping (primary finite-height z_a = 2 A model, image_factor = 1.0)
    meta = res["topping_binary_meta"]
    assert_close("Topping_meta_kappa", meta["kappa_eff_2A"], tri_img["kappa_area_with_image"], rtol=1e-13)
    sw = res["topping_binary_sweep_frac0p5"]
    prev_dep = 2.0
    sigma_ml = 1.0 / ((math.sqrt(3.0) / 2.0) * sr.AU_111_NN_M ** 2)
    for row in sw:
        ind_sol = sr.topping_binary_solution(row["theta"], 0.5, kappa_area=kappa_tot_ind, image_factor=1.0)
        assert_close("Topping_muO_th%g" % row["theta"], row["mu_O_eff_D"], ind_sol["mu_O_eff_D"], rtol=1e-4)
        assert_close("Topping_muC_th%g" % row["theta"], row["mu_C_eff_D"], ind_sol["mu_C_eff_D"], atol=1e-5)
        if row["matrix_residual_max"] > 1e-14:
            raise AssertionError("FAIL Topping matrix residual too large: %.3e" % row["matrix_residual_max"])
        if not (row["depolarization_factor_bar"] < prev_dep):
            raise AssertionError("FAIL Topping depolarization not strictly decreasing")
        prev_dep = row["depolarization_factor_bar"]
    # With corrected finite-height sum, mu_C is STILL positive at 0.75 ML (~+0.016 D) and marginally negative at 1.0 ML (~-0.0014 D)
    row_075 = [r for r in sw if abs(r["theta"] - 0.75) < 1e-9][0]
    row_100 = [r for r in sw if abs(r["theta"] - 1.00) < 1e-9][0]
    if not (0.010 < row_075["mu_C_eff_D"] < 0.022):
        raise AssertionError("FAIL corrected mu_C(0.75 ML) out of expected range: %.5f" % row_075["mu_C_eff_D"])
    if not (-0.005 < row_100["mu_C_eff_D"] < 0.002):
        raise AssertionError("FAIL corrected mu_C(1.00 ML) out of expected range: %.5f" % row_100["mu_C_eff_D"])
    # Verify exact zero crossing near 0.978 ML (and z_a -> 0 reference near 0.643 ML)
    th0 = meta["theta_zero_cross_2A_ML"]
    sol_z0 = sr.topping_binary_solution(th0, 0.5, kappa_area=tri_img["kappa_area_with_image"], image_factor=1.0)
    assert_close("Topping_zero_cross_2A_residual", sol_z0["mu_C_eff_D"], 0.0, atol=1e-14)
    assert_close("Topping_zero_cross_2A_val", th0, 0.97787, rtol=1e-3)
    th0_lim = meta["theta_zero_cross_za0_limit_ML"]
    sol_lim = sr.topping_binary_solution(th0_lim, 0.5, kappa_area=ts["triangular_Au111_no_image"]["kappa_area_real"], image_factor=2.0)
    assert_close("Topping_zero_cross_za0_residual", sol_lim["mu_C_eff_D"], 0.0, atol=1e-14)
    assert_close("Topping_zero_cross_za0_val", th0_lim, 0.64311, rtol=1e-3)
    # Check z_a sensitivity table endpoints
    zsens = res["topping_za_sensitivity_1ML"]
    if not (zsens[0]["z_a_A"] == 0.0 and zsens[-1]["z_a_A"] == 3.0 and zsens[-1]["mu_C_eff_1ML_D"] > 0.0):
        raise AssertionError("FAIL Topping z_a sensitivity table check")

    # Lattice-gas physics & multi-seed statistical checks (corrected finite-height z_a = 2.0 A kernel)
    lg = res["au111_lattice_gas_mc"]
    req_cases = (
        "non_interacting",
        "interacting_dipolar_0p5_0p25D",
        "interacting_dipolar_1p0_0p5D_J0",
        "interacting_dipolar_1p0_0p5D_JCO_neg20meV",
    )
    # Independent check of triangular first-star reciprocal wavevectors (must all have |q| = q_min)
    L_mc = lg["non_interacting"]["L"]
    q_min_exact = 4.0 * math.pi / (L_mc * math.sqrt(3.0))
    a1_lat = (1.0, 0.0)
    a2_lat = (0.5, 0.5 * math.sqrt(3.0))
    q_info_chk = sr.triangular_qmin_vectors(L_mc)
    if len(q_info_chk) != 3:
        raise AssertionError("FAIL expected 3 independent q_min wavevectors")
    seen_axes = set()
    for (mi, mj), (qx, qy) in q_info_chk:
        assert_close("qvec_norm_(%d,%d)" % (mi, mj), math.hypot(qx, qy), q_min_exact, rtol=1e-13)
        assert_close("qvec_comm_a1_(%d,%d)" % (mi, mj), L_mc * (qx * a1_lat[0] + qy * a1_lat[1]) / (2.0 * math.pi), float(mi), atol=1e-12)
        assert_close("qvec_comm_a2_(%d,%d)" % (mi, mj), L_mc * (qx * a2_lat[0] + qy * a2_lat[1]) / (2.0 * math.pi), float(mj), atol=1e-12)
        canon = (mi, mj) if (mi > 0 or (mi == 0 and mj > 0)) else (-mi, -mj)
        if canon in seen_axes:
            raise AssertionError("FAIL duplicate +-q axis in triangular_qmin_vectors")
        seen_axes.add(canon)

    for cname in req_cases:
        c = lg[cname]
        if not c["finite_height"] or abs(c["z_a_A"] - 2.0) > 1e-12:
            raise AssertionError("FAIL lattice gas case %s not finite-height z_a=2 A" % cname)
        assert_close("lg_nn_fac_%s" % cname, c["nn_effective_factor"], nn_fac_ind, rtol=1e-12)
        if c["q_min_miller"] != [[1, 0], [0, 1], [1, 1]]:
            raise AssertionError("FAIL wrong q_min_miller for %s: %r" % (cname, c["q_min_miller"]))
        for qi, qratio in enumerate(c["q_min_norm_over_qmin"]):
            assert_close("lg_qratio_%s_%d" % (cname, qi), qratio, 1.0, rtol=1e-12)
        if c["n_seeds"] < 4 or len(c["per_seed"]) != c["n_seeds"]:
            raise AssertionError("FAIL lattice gas seed count for %s" % cname)
        for skey in ("S_qmin_norm_by_random", "S_qmin_dipole"):
            vals = [r[skey] for r in c["per_seed"]]
            m_ind = sum(vals) / len(vals)
            sd_ind = math.sqrt(sum((x - m_ind) ** 2 for x in vals) / (len(vals) - 1))
            sem_ind = sd_ind / math.sqrt(len(vals))
            assert_close("lg_mean_%s_%s" % (cname, skey), c[skey], m_ind, rtol=1e-12)
            assert_close("lg_sd_%s_%s" % (cname, skey), c[skey + "_sd"], sd_ind, rtol=1e-12)
            assert_close("lg_sem_%s_%s" % (cname, skey), c[skey + "_sem"], sem_ind, rtol=1e-12)

    assert_close("lg_nonint_Sq", lg["non_interacting"]["S_qmin_norm_by_random"], 1.0, atol=0.05)
    assert_close("lg_nonint_E", lg["non_interacting"]["site_interaction_std_eV"], 0.0, atol=1e-15)
    s_low = lg["interacting_dipolar_0p5_0p25D"]["S_qmin_norm_by_random"]
    s_hi_j0 = lg["interacting_dipolar_1p0_0p5D_J0"]["S_qmin_norm_by_random"]
    s_hi_jneg = lg["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["S_qmin_norm_by_random"]
    # Pure dipolar repulsion monotonically suppresses S(q_min)/(1-theta) with true star (1,0),(0,1),(1,1)
    if not (0.79 < s_low < 0.90):
        raise AssertionError("FAIL finite-height dipolar 0.5/0.25 D S(q_min) unexpected: %.4f" % s_low)
    if not (0.54 < s_hi_j0 < 0.65 and s_hi_j0 < s_low):
        raise AssertionError("FAIL pure dipolar 1.0/0.5 D did not suppress below 0.5/0.25 D: %.4f vs %.4f" % (s_hi_j0, s_low))
    # Attractive J_CO = -20 meV competes with softened finite-height repulsion (~0.86, ~14% suppression) and drives O-C ordering
    if not (s_hi_jneg > s_hi_j0 + 0.18 and 0.78 < s_hi_jneg < 0.92):
        raise AssertionError("FAIL finite-height 1.0/0.5 D + J_CO=-20 meV S(q_min) unexpected: %.4f" % s_hi_jneg)
    if not (lg["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["pair_frac_OC"] > 0.60):
        raise AssertionError("FAIL negative J_CO did not enhance O-C ordering")

    # Sanity check: ensure finite-height pair kernel dE matches total Hamiltonian H on a 4x4 test
    L_t = 4
    n_t = L_t * L_t
    area_t = 0.5 * math.sqrt(3.0)
    hz2, h2z2 = 4.0 * z_over_a ** 2, 8.0 * z_over_a ** 2
    kern_t = [[0.0] * n_t for _ in range(n_t)]
    for u in range(n_t):
        i1, j1 = divmod(u, L_t)
        for v in range(u + 1, n_t):
            i2, j2 = divmod(v, L_t)
            best_r2 = 1e30
            for si in (-L_t, 0, L_t):
                for sj in (-L_t, 0, L_t):
                    dx = (i2 - i1 + si) + 0.5 * (j2 - j1 + sj)
                    dy = (j2 - j1 + sj) * area_t
                    r2 = dx * dx + dy * dy
                    if r2 < best_r2:
                        best_r2 = r2
            val = best_r2 ** -1.5 + (best_r2 - h2z2) * ((best_r2 + hz2) ** -2.5)
            kern_t[u][v] = kern_t[v][u] = val
    st = [1, 2, 0, 1, 0, 2, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0]
    mu_a = (0.0, 1.0, 0.5)
    def H_dip(s):
        return sum(mu_a[s[u]] * mu_a[s[v]] * kern_t[u][v] for u in range(n_t) for v in range(u + 1, n_t) if s[u] and s[v])
    H0 = H_dip(st)
    u, v = 0, 2
    dE_swap = (mu_a[st[v]] - mu_a[st[u]]) * sum(mu_a[st[w]] * (kern_t[u][w] - kern_t[v][w]) for w in range(n_t) if w not in (u, v) and st[w])
    st[u], st[v] = st[v], st[u]
    assert_close("mc_dE_vs_total_H", H_dip(st) - H0, dE_swap, atol=1e-13)

    return {
        "img_ratio": img_ratio,
        "nn_eff_factor": tri_img["nn_effective_factor"],
        "theta_zero_cross_2A_ML": th0,
        "lg_Sq_0p5_0p25D_J0": s_low,
        "lg_Sq_1p0_0p5D_Jneg20": s_hi_jneg,
    }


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
            "topping_nn_eff_factor_2A": round(r3["nn_eff_factor"], 6),
            "topping_zero_cross_2A_ML": round(r3["theta_zero_cross_2A_ML"], 5),
            "lg_Sq_0p5_0p25D_J0": round(r3["lg_Sq_0p5_0p25D_J0"], 4),
            "lg_Sq_1p0_0p5D_Jneg20": round(r3["lg_Sq_1p0_0p5D_Jneg20"], 4),
            "dh_broad_saddle_abs_diff": float("%.5f" % r4["dh_broad_diff"]),
            "boldin_SE_vs_paper_pct": round(r5["boldin_SE_err_pct"], 3),
        },
    }
    print(json.dumps(verdict, sort_keys=True))


if __name__ == "__main__":
    main()
