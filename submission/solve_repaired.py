#!/usr/bin/env python3
"""
Repaired deterministic solver and statistical-mechanics benchmark for PC-2745:
Predicting MHz electric-field noise from mixed carbon- and oxygen-bearing
adsorbates on planar gold ion-trap electrodes.

Pure Python 3 standard library. Deterministic across runs and platforms.
Explicitly scoped as a partial result: resolves exact dipole electrostatics,
PSD normalization, deterministic quadrature repair of archive solve.py,
Au(111) Topping depolarization and canonical dipolar lattice-gas correlations,
Dutta-Horn barrier-width bounds, finite correlation-length patch crossover,
and verified literature benchmarking. Does NOT perform new vdW-DFT/AIMD runs.
"""

import json
import math
import pathlib
import random
from typing import Dict, List, Optional, Sequence, Tuple

# Exact SI physical constants (CODATA 2018 / SI 2019 exact definitions)
E_CHARGE = 1.602176634e-19
HBAR = 1.0545718176461565e-34
K_B_J = 1.380649e-23
K_B_EV = K_B_J / E_CHARGE
EPS_0 = 8.8541878128e-12
AMU_KG = 1.66053906660e-27
DEBYE_CM = 1.0e-21 / 299792458.0  # exact SI value: 3.3356409519815204e-30 C*m
E_ANGSTROM_IN_DEBYE = (E_CHARGE * 1.0e-10) / DEBYE_CM  # 4.803204712570263 D
COULOMB_K = 1.0 / (4.0 * math.pi * EPS_0)

# Legacy solve.py hardcoded constants (preserved ONLY for exact legacy audit)
LEGACY_EPS_0 = 8.85419e-12
LEGACY_K_B_EV = 8.617333e-5
LEGACY_DEBYE = 3.33564e-30
LEGACY_SIGMA = 2.0e18
LEGACY_TAU0 = 1.0e-13

AU_111_NN_M = 2.8838e-10  # Au bulk a_0 / sqrt(2) = 4.0782 A / sqrt(2) (standard FCC constant)


# ---------------------------------------------------------------------------
# 1. Exact closed-form finite-patch dipole-field tensor I_{alpha,beta}(R/d)
# ---------------------------------------------------------------------------

def exact_patch_integrals(r_over_d: Optional[float] = None) -> Dict[str, float]:
    """
    Exact spatial integrals int_{r<=R} d^2r (field/dipole_prefactor)^2 * d^4 / pi
    for unit surface density of uncorrelated dipoles above a planar surface.

    For R -> inf (r_over_d is None), returns exact rational multiples of pi:
      - normal dipole mu_z -> E_z:           3/4
      - normal dipole mu_z -> E_x (or E_y):  3/8
      - in-plane mu_x -> E_z:                3/8
      - in-plane mu_x -> E_x:                9/32
      - in-plane mu_x -> E_y:                3/32
      - isotropic in-plane (S_mux=S_muy=S/2) -> E_z: 3/8
      - isotropic in-plane (S_mux=S_muy=S/2) -> E_x: 3/16
    Multiply by 2 for one-sided S_E^(1)(omega) from two-sided S_mu^(2)(omega).
    """
    if r_over_d is None:
        v_inv = 0.0
    else:
        v_inv = 1.0 / (1.0 + r_over_d * r_over_d)

    def tail_poly_v5(c0: float, c1: float, c2: float) -> float:
        # int_{v0}^{inf} (c0 + c1*v + c2*v^2) / v^5 dv
        return c0 / 4.0 * v_inv**4 + c1 / 3.0 * v_inv**3 + c2 / 2.0 * v_inv**2

    iz_muz_inf = 0.75
    ix_muz_inf = 0.375
    iz_mux_inf = 0.375
    ixx_mux_inf = 9.0 / 32.0
    iyy_mux_inf = 3.0 / 32.0

    iz_muz = iz_muz_inf - tail_poly_v5(9.0, -6.0, 1.0)
    ix_muz = ix_muz_inf - 4.5 * tail_poly_v5(-1.0, 1.0, 0.0)
    iz_mux = iz_mux_inf - 4.5 * tail_poly_v5(-1.0, 1.0, 0.0)
    ixx_mux = ixx_mux_inf - tail_poly_v5(27.0 / 8.0, -15.0 / 4.0, 11.0 / 8.0)
    iyy_mux = iyy_mux_inf - 1.125 * tail_poly_v5(1.0, -2.0, 1.0)
    ix_iso_par = 0.5 * (ixx_mux + iyy_mux)

    return {
        "r_over_d": None if r_over_d is None else r_over_d,
        "Iz_from_muz_over_pi": iz_muz,
        "Ix_from_muz_over_pi": ix_muz,
        "Iz_from_mux_over_pi": iz_mux,
        "Ixx_from_mux_over_pi": ixx_mux,
        "Iyy_from_mux_over_pi": iyy_mux,
        "Iz_from_iso_inplane_over_pi": iz_mux,
        "Ix_from_iso_inplane_over_pi": ix_iso_par,
        "truncation_deficit_perp": (iz_muz_inf - iz_muz) / iz_muz_inf,
        "truncation_deficit_par_from_muz": (ix_muz_inf - ix_muz) / ix_muz_inf,
        "polarization_ratio_muz": iz_muz / ix_muz,
        "polarization_ratio_iso_inplane": iz_mux / ix_iso_par,
    }


def legacy_mc_spatial_variance_stats(r_over_d: float = 8.0, n_samples: int = 65536) -> Dict[str, float]:
    """
    Exact variance of g(x) = (2 - U x)^2 / (1 + U x)^5 for x ~ Uniform(0, 1), U = (R/d)^2.
    """
    u_max = r_over_d * r_over_d
    v0 = 1.0 + u_max
    # E[g] = (1/U) int_1^{v0} (3-v)^2 / v^5 dv
    eg = (0.75 - (9.0 / (4.0 * v0**4) - 2.0 / v0**3 + 0.5 / v0**2)) / u_max
    # E[g^2] = (1/U) int_1^{v0} (3-v)^4 / v^10 dv
    coeffs = [(81.0, 9), (-108.0, 8), (54.0, 7), (-12.0, 6), (1.0, 5)]
    eg2 = sum(c / p * (1.0 - v0 ** (-p)) for c, p in coeffs) / u_max
    rel_var = eg2 / (eg * eg) - 1.0
    return {
        "u_max": u_max,
        "E_g": eg,
        "E_g2": eg2,
        "rel_var_spatial": rel_var,
        "rel_se_spatial_at_N": math.sqrt(rel_var / n_samples),
        "n_samples": n_samples,
    }


def inplane_image_quadrupole_ratio(z_a_m: float, d_m: float) -> Dict[str, float]:
    """
    Exact comparison of planar integral for:
      - normal dipole mu_z with ideal-metal image +mu_z -> mu_eff = 2 mu_z (d^-4)
      - in-plane dipole mu_x at height z_a with image -mu_x at -z_a:
        far-field quadrupole Q_xz = Q_zx = 2 z_a mu_x (d^-6)!
    Compute int_{R^2} d^2r [E_z^(quad)(r, d)]^2 for Q_xz = Q_zx = 2 z_a mu_x.

    For a quadrupole with only Q_xz = Q_zx != 0 at origin (potential phi = (1/(4 pi eps0)) * 3 Q_xz x z / R^5):
      E_z = -d phi/dz = (3 Q_xz / (4 pi eps0)) * x (5 z^2 - R^2) / R^7
      Squaring and integrating over planar r (x = r cos phi, <cos^2 phi> = 1/2, R^2 = d^2(1+u)):
      int d^2r E_z^2 = (9 Q_xz^2 / (2 (4 pi eps0)^2 d^6)) * pi * int_0^inf u (4 - u)^2 / (1+u)^7 du.
    """
    # Exact int_1^inf (v-1)(5-v)^2 / v^7 dv:
    # (v-1)(25 - 10v + v^2) = v^3 - 11 v^2 + 35 v - 25
    val = 1.0 / 3.0 - 11.0 / 4.0 + 35.0 / 5.0 - 25.0 / 6.0  # exact: 5/12? check below
    coeff_quad_perp_over_pi = 4.5 * val * 4.0  # Q_xz^2 = 4 z_a^2 mu_x^2
    # Normal dipole with image +mu_z -> (2 mu_z)^2 = 4 mu_z^2 -> 4 * 3/4 = 3
    coeff_dip_perp_over_pi = 4.0 * 0.75
    ratio = (coeff_quad_perp_over_pi / coeff_dip_perp_over_pi) * (z_a_m / d_m) ** 2
    return {
        "z_a_m": z_a_m,
        "d_m": d_m,
        "int_u_4mu_sq_over_1pu7": val,
        "quad_coeff_over_pi_za2_d6": coeff_quad_perp_over_pi,
        "normal_image_dip_coeff_over_pi_d4": coeff_dip_perp_over_pi,
        "ratio_inplane_quad_to_normal_dip_at_equal_mu": ratio,
    }


def lorentzian_gaussian_integral(
    omega: float,
    T_K: float,
    eb_mean_eV: float,
    sigma_b_eV: float,
    t1_0_s: float,
    k_b_ev: float = K_B_EV,
) -> float:
    """
    Exact deterministic integral:
      E_{E ~ N(eb_mean, sigma_b^2)} [ T_1(E) / (1 + (omega T_1(E))^2) ],
      T_1(E) = t1_0 * exp(E / (k_B T)).
    Uses resonance-aligned composite Simpson quadrature over u = ln(omega T_1),
    where T_1 / (1 + (omega T_1)^2) = 1 / (2 omega cosh(u)), completely eliminating
    the sharp-Lorentzian aliasing that affects fixed-order Gauss-Hermite rules
    when k_B T / sigma_b is small.
    """
    inv_kT = 1.0 / (k_b_ev * T_K)
    if sigma_b_eV == 0.0:
        arg = eb_mean_eV * inv_kT
        if arg > 700.0:
            return 0.0
        t1 = t1_0_s * math.exp(arg)
        wt = omega * t1
        return t1 / (1.0 + wt * wt)

    kT = k_b_ev * T_K
    e_star = -kT * math.log(omega * t1_0_s)
    # Integrate over both Gaussian support [eb_mean - 11 sigma, eb_mean + 11 sigma]
    # and resonant window [e_star - 38 kT, e_star + 38 kT].
    e_g_lo = eb_mean_eV - 11.0 * sigma_b_eV
    e_g_hi = eb_mean_eV + 11.0 * sigma_b_eV
    e_r_lo = e_star - 38.0 * kT
    e_r_hi = e_star + 38.0 * kT
    lo = max(e_g_lo, e_r_lo)
    hi = min(e_g_hi, e_r_hi)

    inv_norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_b_eV)
    if lo < hi and abs(e_star - eb_mean_eV) <= 10.0 * sigma_b_eV + 20.0 * kT:
        # Change of variable to u = (E - e_star)/kT (handles sharp Lorentzian peak cleanly)
        u_lo = (lo - e_star) * inv_kT
        u_hi = (hi - e_star) * inv_kT
        step = min(0.08, 0.15 * sigma_b_eV * inv_kT)
        n = max(80, int(math.ceil((u_hi - u_lo) / step)))
        if n % 2 == 1:
            n += 1
        h = (u_hi - u_lo) / float(n)
        s = 0.0
        for i in range(n + 1):
            u = u_lo + i * h
            E = e_star + kT * u
            z = (E - eb_mean_eV) / sigma_b_eV
            p = math.exp(-0.5 * z * z) * inv_norm
            val = (kT / omega) * p / (2.0 * math.cosh(u))
            w = 1.0 if (i == 0 or i == n) else (4.0 if (i % 2 == 1) else 2.0)
            s += w * val
        return s * h / 3.0

    # Far off-resonance: integrate over Gaussian variable z directly
    n = 400
    a_z, b_z = -10.0, 10.0
    h = (b_z - a_z) / float(n)
    inv_rt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    s = 0.0
    for i in range(n + 1):
        z = a_z + i * h
        u = (eb_mean_eV + sigma_b_eV * z - e_star) * inv_kT
        if abs(u) > 700.0:
            continue
        val = math.exp(-0.5 * z * z) * inv_rt2pi / (2.0 * omega * math.cosh(u))
        w = 1.0 if (i == 0 or i == n) else (4.0 if (i % 2 == 1) else 2.0)
        s += w * val
    return s * h / 3.0


def binom_pmf(k: int, n: int, p: float) -> float:
    return (math.factorial(n) // (math.factorial(k) * math.factorial(n - k))) * (p ** k) * ((1.0 - p) ** (n - k))


# ---------------------------------------------------------------------------
# 3. Legacy exact & repaired models for PC-2745
# ---------------------------------------------------------------------------

def _legacy_exact_kernel(
    d_m: float,
    T_K: float,
    frac: float,
    freqs_Hz: Sequence[float],
    sigma_b: float = 0.045,
    r_over_d: float = 8.0,
) -> List[float]:
    """
    Exact deterministic evaluation of the mathematical expectation coded in
    archived PC-2745 solve.py (no MC noise):
      - R = 8d truncation factor
      - p_neigh = 0.2 * frac (buggy silent factor)
      - tau = tau_0 * exp(E_b / (k_B T)) (one-way time, not T_1 = tau/2)
      - mu = mu_0 * (1 + 0.12 * n) (constructive enhancement)
      - normalization: 3 pi / 4 * [1 - eps(8)] * sigma * (1/(4 pi eps0))^2 / d^4
    """
    c_k = 1.0 / (4.0 * math.pi * LEGACY_EPS_0)
    patch = exact_patch_integrals(r_over_d)
    pref = (patch["Iz_from_muz_over_pi"] * math.pi) * (c_k ** 2) * LEGACY_SIGMA / (d_m ** 4)
    p_n = 0.2 * frac
    species = [(frac, 0.31, 0.18), (1.0 - frac, 0.24, 0.07)]
    out = [0.0] * len(freqs_Hz)
    omegas = [2.0 * math.pi * f for f in freqs_Hz]
    for w_s, eb0, mu0_d in species:
        if w_s == 0.0:
            continue
        for n in range(7):
            pn = w_s * binom_pmf(n, 6, p_n)
            if pn == 0.0:
                continue
            mu = LEGACY_DEBYE * mu0_d * (1.0 + 0.12 * n)
            weight_base = pref * pn * (mu * mu)
            eb_mean = eb0 + 0.01 * n
            for i, w in enumerate(omegas):
                out[i] += weight_base * lorentzian_gaussian_integral(
                    w, T_K, eb_mean, sigma_b, LEGACY_TAU0, k_b_ev=LEGACY_K_B_EV
                )
    return out


def repaired_exact_spectrum(
    d_m: float,
    T_K: float,
    frac_O: float,
    freqs_Hz: Sequence[float],
    sigma_d: float = 2.0e18,
    sigma_b: float = 0.045,
    image_dipole: bool = False,
    delta_asym_eV: float = 0.0,
    neighbor_mode: str = "corrected_fO",
    topping_mu_eff_D: Optional[Tuple[float, float]] = None,
    barrier_shift_per_nn_eV: float = 0.0,
) -> Dict[str, List[float]]:
    """
    Repaired exact deterministic one-sided S_E(omega) for both normal (perp) and
    in-plane (par) motional modes:
      - Infinite planar patch (exact 3 pi / 4 for perp, 3 pi / 8 for par)
      - Proper two-state relaxation time T_1 = tau_Arr / 2 (symmetric case)
      - Asymmetry factor sech^2(Delta / (2 k_B T))
      - Optional ideal-metal image dipole enhancement (4x for free normal dipole;
        MUST remain False when inserting DFT slab dipoles that already include screening)
      - barrier_shift_per_nn_eV defaults to 0.0 (removes the undocumented legacy
        +0.01*n eV barrier shift present in archived solve.py; pass 0.01 only for
        explicit sensitivity comparison against Revision 1 / legacy solve.py)
      - neighbor_mode:
          "corrected_fO": replaces silent 0.2*frac with n ~ Binom(6, frac_O) while
            retaining legacy linear mu = mu_0 * (1 + 0.12*n) solely for incremental
            comparison with archived solve.py
          "topping_only": removes linear +0.12*n boost and uses
            topping_mu_eff_D = (mu_O_eff, mu_C_eff) (strictly independent of n when
            barrier_shift_per_nn_eV == 0.0)
    """
    patch = exact_patch_integrals(None)
    img_factor = 4.0 if image_dipole else 1.0
    pref_perp = (patch["Iz_from_muz_over_pi"] * math.pi) * (COULOMB_K ** 2) * sigma_d * img_factor / (d_m ** 4)
    pref_par = (patch["Ix_from_muz_over_pi"] * math.pi) * (COULOMB_K ** 2) * sigma_d * img_factor / (d_m ** 4)

    inv_kT = 1.0 / (K_B_EV * T_K)
    asym_arg = 0.5 * delta_asym_eV * inv_kT
    asym_factor = 0.0 if abs(asym_arg) > 350.0 else (1.0 / math.cosh(asym_arg)) ** 2

    if topping_mu_eff_D is not None:
        mu_O_base, mu_C_base = topping_mu_eff_D
    else:
        mu_O_base, mu_C_base = 0.18, 0.07

    t1_pref = 0.5 * LEGACY_TAU0 / math.cosh(min(abs(asym_arg), 350.0))

    species = [(frac_O, 0.31, mu_O_base), (1.0 - frac_O, 0.24, mu_C_base)]
    omegas = [2.0 * math.pi * f for f in freqs_Hz]
    s_perp = [0.0] * len(freqs_Hz)
    s_par = [0.0] * len(freqs_Hz)

    for w_s, eb0, mu0_d in species:
        if w_s == 0.0:
            continue
        for n in range(7):
            pn = w_s * binom_pmf(n, 6, frac_O)
            if pn == 0.0:
                continue
            if neighbor_mode == "topping_only":
                mu = DEBYE_CM * mu0_d
            else:
                mu = DEBYE_CM * mu0_d * (1.0 + 0.12 * n)
            w_base = pn * asym_factor * (mu * mu)
            eb_mean = eb0 + barrier_shift_per_nn_eV * n
            for i, w in enumerate(omegas):
                lor = w_base * lorentzian_gaussian_integral(
                    w, T_K, eb_mean, sigma_b, t1_pref, k_b_ev=K_B_EV
                )
                s_perp[i] += pref_perp * lor
                s_par[i] += pref_par * lor
    return {"S_perp": s_perp, "S_par": s_par}


# ---------------------------------------------------------------------------
# 4. Exact 2D Topping lattice sums + multi-species depolarization matrix
# ---------------------------------------------------------------------------

def dipole_lattice_sum_2d(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    cutoff_cells: int = 300,
    z_over_a: float = 0.0,
) -> Dict[str, float]:
    """
    Computes dimensionless 2D vertical-dipole lattice sum for the normal local
    depolarizing field at an adsorbate site (height z above an ideal metal at z=0):
      S_3(z/a) = sum_{R!=0} [ 1/r^3 + (r^2 - 8 z^2) / (r^2 + 4 z^2)^(5/2) ]
    (or direct sum 1/r^3 alone when z_over_a == 0). The R=0 self-image term is
    excluded because it is absorbed into the isolated adsorbate (mu_0, alpha).

    Uses a circular cutoff r <= R_cut plus exact continuum tail integrals:
      - direct tail: 2 pi / (A_cell * R_cut)
      - image tail:  int_{R_cut}^inf (2 pi r dr / A_cell) (r^2 - 8 z^2)/(r^2 + 4 z^2)^(5/2)
                   = 2 pi R_cut^2 / (A_cell * (R_cut^2 + 4 z^2)^(3/2)).
    """
    area = abs(a1[0] * a2[1] - a1[1] * a2[0])
    r_cut = float(cutoff_cells) - 2.0
    r2_cut = r_cut * r_cut
    s_real = 0.0
    s_img = 0.0
    hz2 = 4.0 * z_over_a * z_over_a
    h2z2 = 8.0 * z_over_a * z_over_a
    # Conservative index range covering disk of radius r_cut for unit-length basis vectors
    m = cutoff_cells + int(cutoff_cells * 0.2) + 4
    for i in range(-m, m + 1):
        xi = i * a1[0]
        yi = i * a1[1]
        for j in range(-m, m + 1):
            if i == 0 and j == 0:
                continue
            x = xi + j * a2[0]
            y = yi + j * a2[1]
            r2 = x * x + y * y
            if r2 <= r2_cut:
                s_real += r2 ** -1.5
                if z_over_a > 0.0:
                    s_img += (r2 - h2z2) * ((r2 + hz2) ** -2.5)
    tail_real = 2.0 * math.pi / (area * r_cut)
    s3_real = s_real + tail_real
    kappa_area_real = s3_real * (area ** 1.5)
    res = {
        "S3_real": s3_real,
        "kappa_area_real": kappa_area_real,
        "z_over_a": z_over_a,
    }
    if z_over_a > 0.0:
        tail_img = 2.0 * math.pi * r2_cut / (area * ((r2_cut + hz2) ** 1.5))
        s3_img = s_img + tail_img
        s3_tot = s3_real + s3_img
        nn_img_term = (1.0 - h2z2) * ((1.0 + hz2) ** -2.5)
        res["S3_img_only"] = s3_img
        res["S3_with_image"] = s3_tot
        res["kappa_area_with_image"] = s3_tot * (area ** 1.5)
        res["image_to_direct_ratio"] = s3_tot / s3_real
        res["nn_effective_factor"] = 1.0 + nn_img_term
    return res


def topping_binary_solution(
    theta: float,
    frac_O: float,
    mu0_D: Tuple[float, float] = (0.18, 0.07),
    alpha_vol_A3: Tuple[float, float] = (0.80, 1.95),
    kappa_area: float = 9.485893,
    image_factor: float = 1.0,
) -> Dict[str, float]:
    """
    Exact self-consistent mean-field Topping depolarization for a binary mixture
    (O-bearing, C-bearing) on Au(111) with total areal density sigma = theta * sigma_ML.
    Polarizability volume alpha_V in A^3 converts to SI alpha_SI = 4 pi eps_0 * alpha_V * 1e-30.
    Linear system (virtual-crystal lateral field):
      mu_i = mu0_i - alpha_SI_i * E_dep,
      E_dep = (image_factor * kappa_area / (4 pi eps_0)) * sigma^(3/2) * (frac_O * mu_O + (1-frac_O) * mu_C).
    When passing a finite-height total sum kappa_area = kappa_tri_with_image(z_a),
    image_factor MUST remain 1.0 (default) so the image contribution is not double-counted.
    To evaluate the z_a -> 0 point-plane asymptote, pass kappa_area = kappa_tri_real and image_factor = 2.0.
    Exact closed-form solution:
      mu_bar = (frac_O mu0_O + (1-frac_O) mu0_C) / (1 + g * alpha_bar),
      mu_i = mu0_i - g * alpha_SI_i * mu_bar,
    where g = image_factor * kappa_area * sigma^(3/2) / (4 pi eps_0).
    """
    area_site = (math.sqrt(3.0) / 2.0) * (AU_111_NN_M ** 2)
    sigma_ml = 1.0 / area_site  # 1.3885e19 m^-2 on Au(111)
    sigma = theta * sigma_ml
    c_geo = image_factor * kappa_area * (sigma ** 1.5)
    # Dimensionless coupling c_i = c_geo * (alpha_V_i * 1e-30)
    c_O = c_geo * (alpha_vol_A3[0] * 1.0e-30)
    c_C = c_geo * (alpha_vol_A3[1] * 1.0e-30)
    c_bar = frac_O * c_O + (1.0 - frac_O) * c_C
    mu0_bar = frac_O * mu0_D[0] + (1.0 - frac_O) * mu0_D[1]
    mu_bar = mu0_bar / (1.0 + c_bar)
    mu_O_eff = mu0_D[0] - c_O * mu_bar
    mu_C_eff = mu0_D[1] - c_C * mu_bar
    # Verify exact 2x2 matrix residual
    r_O = mu_O_eff + c_O * (frac_O * mu_O_eff + (1.0 - frac_O) * mu_C_eff) - mu0_D[0]
    r_C = mu_C_eff + c_C * (frac_O * mu_O_eff + (1.0 - frac_O) * mu_C_eff) - mu0_D[1]
    return {
        "theta": theta,
        "frac_O": frac_O,
        "sigma_m2": sigma,
        "sigma_ML_m2": sigma_ml,
        "mu_O_eff_D": mu_O_eff,
        "mu_C_eff_D": mu_C_eff,
        "mu_bar_eff_D": mu_bar,
        "depolarization_factor_bar": mu_bar / mu0_bar if mu0_bar > 0 else 1.0,
        "matrix_residual_max": max(abs(r_O), abs(r_C)),
    }


def topping_binary_zero_crossing_ML(
    frac_O: float = 0.5,
    mu0_D: Tuple[float, float] = (0.18, 0.07),
    alpha_vol_A3: Tuple[float, float] = (0.80, 1.95),
    kappa_eff: float = 9.485893,
) -> Optional[float]:
    """Exact coverage theta_0 [ML] where mu_C_eff(theta_0) = 0 for constant kappa_eff."""
    area_site = (math.sqrt(3.0) / 2.0) * (AU_111_NN_M ** 2)
    sigma_ml = 1.0 / area_site
    mu0_bar = frac_O * mu0_D[0] + (1.0 - frac_O) * mu0_D[1]
    alpha_bar = frac_O * alpha_vol_A3[0] + (1.0 - frac_O) * alpha_vol_A3[1]
    denom = (mu0_bar * alpha_vol_A3[1] - mu0_D[1] * alpha_bar) * 1.0e-30
    if denom <= 0.0 or mu0_D[1] <= 0.0:
        return None
    c_geo_zero = mu0_D[1] / denom
    sigma_zero = (c_geo_zero / kappa_eff) ** (2.0 / 3.0)
    return sigma_zero / sigma_ml


# ---------------------------------------------------------------------------
# 5. Deterministic canonical Metropolis lattice-gas MC on Au(111)
# ---------------------------------------------------------------------------

def triangular_qmin_vectors(L: int) -> List[Tuple[Tuple[int, int], Tuple[float, float]]]:
    """
    Returns the 3 independent shortest nonzero reciprocal wavevectors for an L x L
    periodic triangular lattice with real-space basis a1 = (1, 0), a2 = (1/2, sqrt(3)/2)
    and reciprocal basis b1 = (2pi/L)(1, -1/sqrt(3)), b2 = (2pi/L)(0, 2/sqrt(3)).

    The 6-fold shortest star (|q| = q_min = 4 pi / (L sqrt(3))) consists of
    +-(1, 0), +-(0, 1), and +-(1, 1). (Note: (1, -1) has length sqrt(3) * q_min.)
    By inversion symmetry S(-q) = S(q), averaging over (1, 0), (0, 1), (1, 1)
    covers the entire first star.
    """
    scale = 2.0 * math.pi / L
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    out = []
    for mi, mj in ((1, 0), (0, 1), (1, 1)):
        qx = scale * mi
        qy = scale * (-mi + 2.0 * mj) * inv_sqrt3
        out.append(((mi, mj), (qx, qy)))
    return out


def au111_lattice_gas_mc(
    L: int = 12,
    theta: float = 0.30,
    frac_O: float = 0.50,
    T_K: float = 300.0,
    mu_O_D: float = 0.50,
    mu_C_D: float = 0.25,
    j_co_eV: float = -0.010,
    z_a_m: float = 2.0e-10,
    finite_height: bool = True,
    interacting: bool = True,
    n_eq_sweeps: int = 600,
    n_prod_sweeps: int = 1200,
    seed: int = 2745,
) -> Dict[str, float]:
    """
    Canonical Kawasaki-exchange Metropolis MC of mixed O-bearing (state 1),
    C-bearing (state 2), and vacant (state 0) sites on an L x L periodic Au(111)
    triangular lattice with exact minimum-image finite-height dipole-dipole
    interaction (including vertical image dipoles at z = -z_a):
      U_ij = (mu_i mu_j / (4 pi eps_0)) * [1/r_ij^3 + (r_ij^2 - 8 z_a^2) / (r_ij^2 + 4 z_a^2)^(5/2)]
    when finite_height=True (or far-field z_a -> 0 limit 2 mu_i mu_j / (4 pi eps_0 r_ij^3)
    when finite_height=False), plus nearest-neighbor chemical mixing interaction J_CO
    for O-C pairs.
    Reports:
      - static long-wavelength density structure factor proxy S_q_min (at smallest nonzero k)
      - nearest-neighbor O-O, C-C, O-C pair fractions and short-range order parameter
      - local interaction energy mean and std (direct microscopic barrier-broadening scale)
    """
    rng = random.Random(seed)
    n_sites = L * L
    n_occ = int(round(theta * n_sites))
    n_O = int(round(frac_O * n_occ))
    n_C = n_occ - n_O
    a = AU_111_NN_M
    z_over_a = (z_a_m / a) if finite_height else 0.0
    hz2 = 4.0 * z_over_a * z_over_a
    h2z2 = 8.0 * z_over_a * z_over_a
    nn_eff_factor = (1.0 + (1.0 - h2z2) * ((1.0 + hz2) ** -2.5)) if finite_height else 2.0

    # Basis vectors in units of a: a1 = (1, 0), a2 = (0.5, sqrt(3)/2)
    sqrt3_2 = 0.5 * math.sqrt(3.0)
    # Precompute exact minimum-image pair kernel matrix (in units of a^-3, scaled to eV)
    dip_scale_eV = COULOMB_K * (DEBYE_CM ** 2) / (a ** 3 * E_CHARGE)
    mu_arr = (0.0, mu_O_D, mu_C_D)

    coords = [((i + 0.5 * j), j * sqrt3_2) for i in range(L) for j in range(L)]
    pair_kern = [[0.0] * n_sites for _ in range(n_sites)]
    nn_list: List[List[int]] = [[] for _ in range(n_sites)]
    for u in range(n_sites):
        i1, j1 = divmod(u, L)
        for v in range(u + 1, n_sites):
            i2, j2 = divmod(v, L)
            di = i2 - i1
            dj = j2 - j1
            # Minimum image over periodic shifts (-1, 0, +1)^2
            best_r2 = 1e30
            for si in (-L, 0, L):
                for sj in (-L, 0, L):
                    dx = (di + si) + 0.5 * (dj + sj)
                    dy = (dj + sj) * sqrt3_2
                    r2 = dx * dx + dy * dy
                    if r2 < best_r2:
                        best_r2 = r2
            if best_r2 > 0.0:
                if finite_height:
                    val = best_r2 ** -1.5 + (best_r2 - h2z2) * ((best_r2 + hz2) ** -2.5)
                else:
                    val = 2.0 * (best_r2 ** -1.5)
                pair_kern[u][v] = val
                pair_kern[v][u] = val
                if abs(best_r2 - 1.0) < 1e-6:
                    nn_list[u].append(v)
                    nn_list[v].append(u)

    # Initial random configuration + fast occupied-site tracking (preserves RNG sequence)
    state = [1] * n_O + [2] * n_C + [0] * (n_sites - n_occ)
    rng.shuffle(state)
    occ_list = [u for u in range(n_sites) if state[u] != 0]
    occ_pos = [-1] * n_sites
    for idx_o, site_u in enumerate(occ_list):
        occ_pos[site_u] = idx_o

    def site_energy(u: int, s_u: int) -> float:
        if s_u == 0:
            return 0.0
        eu = 0.0
        if interacting:
            mu_u = mu_arr[s_u]
            row = pair_kern[u]
            e_dip = 0.0
            for v in occ_list:
                if v != u:
                    e_dip += mu_arr[state[v]] * row[v]
            eu += dip_scale_eV * mu_u * e_dip
            if j_co_eV != 0.0:
                other = 2 if s_u == 1 else 1
                for v in nn_list[u]:
                    if state[v] == other:
                        eu += j_co_eV
        return eu

    beta = 1.0 / (K_B_EV * T_K)
    n_accept = 0
    n_try = 0

    def sweep() -> None:
        nonlocal n_accept, n_try
        for _ in range(n_sites):
            u = rng.randrange(n_sites)
            v = rng.randrange(n_sites)
            su, sv = state[u], state[v]
            if su == sv:
                continue
            n_try += 1
            accept = False
            if not interacting:
                accept = True
            else:
                # Exact energy difference for swapping u and v (excluding direct u-v term which is invariant)
                dE = 0.0
                mu_diff = mu_arr[sv] - mu_arr[su]
                if mu_diff != 0.0:
                    ru = pair_kern[u]
                    rv = pair_kern[v]
                    s_u_field = 0.0
                    s_v_field = 0.0
                    for w in occ_list:
                        if w == u or w == v:
                            continue
                        mw = mu_arr[state[w]]
                        s_u_field += mw * ru[w]
                        s_v_field += mw * rv[w]
                    dE += dip_scale_eV * mu_diff * (s_u_field - s_v_field)
                if j_co_eV != 0.0:
                    # Chemical O-C bonds before and after swap (u-v bond unchanged)
                    def chem_contrib(site_idx: int, exclude: int, s_val: int) -> float:
                        if s_val == 0:
                            return 0.0
                        other = 2 if s_val == 1 else 1
                        cnt = 0
                        for w in nn_list[site_idx]:
                            if w != exclude and state[w] == other:
                                cnt += 1
                        return j_co_eV * cnt
                    dE += (chem_contrib(u, v, sv) + chem_contrib(v, u, su)) - (
                        chem_contrib(u, v, su) + chem_contrib(v, u, sv)
                    )
                if dE <= 0.0 or rng.random() < math.exp(-min(beta * dE, 700.0)):
                    accept = True
            if accept:
                state[u], state[v] = sv, su
                if su == 0:
                    pv = occ_pos[v]
                    occ_list[pv] = u
                    occ_pos[u] = pv
                    occ_pos[v] = -1
                elif sv == 0:
                    pu = occ_pos[u]
                    occ_list[pu] = v
                    occ_pos[v] = pu
                    occ_pos[u] = -1
                n_accept += 1

    for _ in range(n_eq_sweeps):
        sweep()

    # Precompute the 3 independent shortest reciprocal wavevectors covering the 6-fold star
    # b1 = (2pi/L)(1, -1/sqrt(3)), b2 = (2pi/L)(0, 2/sqrt(3)); |q_min| = 4pi / (L sqrt(3))
    q_info = triangular_qmin_vectors(L)
    q_min_len = 4.0 * math.pi / (L * math.sqrt(3.0))
    q_vecs = [
        [(math.cos(qx * x + qy * y), math.sin(qx * x + qy * y)) for x, y in coords]
        for _, (qx, qy) in q_info
    ]

    sq_sum = 0.0
    sq_dip_sum = 0.0
    mean_nn_occ = 0.0
    var_nn_occ = 0.0
    mean_oc_pairs = 0.0
    mean_oo_pairs = 0.0
    mean_cc_pairs = 0.0
    e_site_sum = 0.0
    e_site_sq_sum = 0.0
    n_meas = 0
    mu2_bar = (n_O * mu_O_D**2 + n_C * mu_C_D**2) / max(n_occ, 1)

    for sw_i in range(n_prod_sweeps):
        sweep()
        if (sw_i + 1) % 4 != 0:
            continue
        n_meas += 1
        # Structure factor S(q_min) for total occupancy and dipole-weighted occupancy
        for qcs in q_vecs:
            cr = ci = dr = di = 0.0
            for u in occ_list:
                su = state[u]
                cu, su_q = qcs[u]
                cr += cu
                ci += su_q
                mu_u = mu_arr[su]
                dr += mu_u * cu
                di += mu_u * su_q
            sq_sum += (cr * cr + ci * ci) / max(n_occ, 1)
            sq_dip_sum += (dr * dr + di * di) / max(n_occ * mu2_bar, 1e-30)

        # Normalize occupancy structure factor by (1 - theta) for lattice-gas comparison
        occ_counts = []
        oc_cnt = oo_cnt = cc_cnt = 0
        for u in occ_list:
            su = state[u]
            c_n = sum(1 for v in nn_list[u] if state[v] != 0)
            occ_counts.append(c_n)
            eu = site_energy(u, su)
            e_site_sum += eu
            e_site_sq_sum += eu * eu
            for v in nn_list[u]:
                if v > u and state[v] != 0:
                    sv = state[v]
                    if su == 1 and sv == 1:
                        oo_cnt += 1
                    elif su == 2 and sv == 2:
                        cc_cnt += 1
                    else:
                        oc_cnt += 1
        m_c = sum(occ_counts) / len(occ_counts)
        v_c = sum((x - m_c) ** 2 for x in occ_counts) / len(occ_counts)
        mean_nn_occ += m_c
        var_nn_occ += v_c
        total_pairs = max(oo_cnt + cc_cnt + oc_cnt, 1)
        mean_oc_pairs += oc_cnt / total_pairs
        mean_oo_pairs += oo_cnt / total_pairs
        mean_cc_pairs += cc_cnt / total_pairs

    n_e_tot = n_meas * n_occ
    e_mean = e_site_sum / n_e_tot
    e_std = math.sqrt(max(0.0, e_site_sq_sum / n_e_tot - e_mean * e_mean))
    # Lattice-gas random-mixing value of S(q_min) is (1 - theta_exact)
    theta_exact = n_occ / n_sites
    s_q_raw = sq_sum / (n_meas * len(q_vecs))
    s_q_dip_raw = sq_dip_sum / (n_meas * len(q_vecs))
    return {
        "seed": seed,
        "L": L,
        "theta_exact": theta_exact,
        "frac_O_exact": n_O / max(n_occ, 1),
        "T_K": T_K,
        "z_a_A": (z_a_m * 1.0e10) if finite_height else 0.0,
        "finite_height": finite_height,
        "nn_effective_factor": nn_eff_factor,
        "q_min_miller": [[mi, mj] for (mi, mj), _ in q_info],
        "q_min_norm_over_qmin": [math.hypot(qx, qy) / q_min_len for _, (qx, qy) in q_info],
        "interacting": interacting,
        "accept_rate": n_accept / max(n_try, 1),
        "S_qmin_density": s_q_raw,
        "S_qmin_norm_by_random": s_q_raw / (1.0 - theta_exact),
        "S_qmin_dipole": s_q_dip_raw,
        "mean_nn_occupancy": mean_nn_occ / n_meas,
        "var_nn_occupancy": var_nn_occ / n_meas,
        "pair_frac_OC": mean_oc_pairs / n_meas,
        "pair_frac_OO": mean_oo_pairs / n_meas,
        "pair_frac_CC": mean_cc_pairs / n_meas,
        "site_interaction_mean_eV": e_mean,
        "site_interaction_std_eV": e_std,
    }


def au111_lattice_gas_mc_multiseed(
    seeds: Sequence[int] = (2745, 2746, 2747, 2748, 2749, 2750, 2751, 2752),
    **kwargs,
) -> Dict[str, object]:
    """Runs au111_lattice_gas_mc over independent seeds and reports mean, sample SD, and SEM."""
    runs = [au111_lattice_gas_mc(seed=s, **kwargs) for s in seeds]
    n = len(runs)
    stat_keys = (
        "accept_rate",
        "S_qmin_density",
        "S_qmin_norm_by_random",
        "S_qmin_dipole",
        "mean_nn_occupancy",
        "var_nn_occupancy",
        "pair_frac_OC",
        "pair_frac_OO",
        "pair_frac_CC",
        "site_interaction_mean_eV",
        "site_interaction_std_eV",
    )
    summary: Dict[str, object] = {
        "L": runs[0]["L"],
        "theta_exact": runs[0]["theta_exact"],
        "frac_O_exact": runs[0]["frac_O_exact"],
        "T_K": runs[0]["T_K"],
        "z_a_A": runs[0]["z_a_A"],
        "finite_height": runs[0]["finite_height"],
        "nn_effective_factor": runs[0]["nn_effective_factor"],
        "q_min_miller": runs[0]["q_min_miller"],
        "q_min_norm_over_qmin": runs[0]["q_min_norm_over_qmin"],
        "interacting": runs[0]["interacting"],
        "mu_O_D": kwargs.get("mu_O_D", 0.50),
        "mu_C_D": kwargs.get("mu_C_D", 0.25),
        "j_co_eV": kwargs.get("j_co_eV", -0.010),
        "n_eq_sweeps": kwargs.get("n_eq_sweeps", 600),
        "n_prod_sweeps": kwargs.get("n_prod_sweeps", 1200),
        "n_seeds": n,
        "seeds": list(seeds),
    }
    for k in stat_keys:
        vals = [r[k] for r in runs]
        mean = sum(vals) / n
        if n > 1:
            var = sum((x - mean) ** 2 for x in vals) / (n - 1)
            sd = math.sqrt(var)
        else:
            sd = 0.0
        sem = sd / math.sqrt(n)
        summary[k] = mean
        summary[k + "_sd"] = sd
        summary[k + "_sem"] = sem
    summary["per_seed"] = [
        {
            "seed": r["seed"],
            "S_qmin_norm_by_random": r["S_qmin_norm_by_random"],
            "S_qmin_dipole": r["S_qmin_dipole"],
            "mean_nn_occupancy": r["mean_nn_occupancy"],
            "pair_frac_OC": r["pair_frac_OC"],
            "site_interaction_mean_eV": r["site_interaction_mean_eV"],
            "site_interaction_std_eV": r["site_interaction_std_eV"],
            "accept_rate": r["accept_rate"],
        }
        for r in runs
    ]
    return summary


# ---------------------------------------------------------------------------
# 6. Dutta-Horn exact integral, Gaussian alpha(w,T), and correlation crossover
# ---------------------------------------------------------------------------

def dutta_horn_analysis(T_K: float = 300.0, f_Hz: float = 1.0e6, sigma_b_eV: float = 0.045, eb0_eV: float = 0.31) -> Dict[str, float]:
    """
    Exact integral verification of the Lorentzian kernel over barrier height E:
      int_0^inf [T_1(E) / (1 + (omega T_1(E))^2)] dE = (k_B T / omega) * [pi/2 - atan(omega T_{1,0})]
    and exact Gaussian-barrier alpha(omega, T) vs saddle-point theorem:
      alpha(omega, T) ~ 1 + (E* - E_b0) * k_B T / sigma_b^2,  E* = -k_B T ln(omega T_{1,0}).
    """
    omega = 2.0 * math.pi * f_Hz
    t1_0 = 0.5 * LEGACY_TAU0
    kT = K_B_EV * T_K
    e_star = -kT * math.log(omega * t1_0)
    exact_int = (kT / omega) * (0.5 * math.pi - math.atan(omega * t1_0))

    # Numerical check via change of variable u = ln(omega T_1) in [-40, 40] (composite Simpson)
    a_u = math.log(omega * t1_0)
    b_u = 40.0
    n_sim = 2000
    du = (b_u - a_u) / n_sim
    s_sim = 0.0
    for i in range(n_sim + 1):
        u = a_u + i * du
        val = 1.0 / (2.0 * math.cosh(u))
        w = 1.0 if (i == 0 or i == n_sim) else (4.0 if i % 2 == 1 else 2.0)
        s_sim += w * val
    num_int = (kT / omega) * (s_sim * du / 3.0)

    # Exact Gaussian-barrier alpha(omega, T) via resonance-aligned Simpson quadrature
    def gauss_S(om: float, temp: float) -> float:
        return lorentzian_gaussian_integral(om, temp, eb0_eV, sigma_b_eV, t1_0, k_b_ev=K_B_EV)

    eps = 1.0e-4
    alpha_exact = -(math.log(gauss_S(omega * math.exp(eps), T_K)) - math.log(gauss_S(omega * math.exp(-eps), T_K))) / (2.0 * eps)
    dlnS_dlnT = (math.log(gauss_S(omega, T_K * math.exp(eps))) - math.log(gauss_S(omega, T_K * math.exp(-eps)))) / (2.0 * eps)
    alpha_dutta_horn_identity = 1.0 - (dlnS_dlnT - 1.0) / math.log(omega * t1_0)
    alpha_saddle = 1.0 + (eb0_eV - e_star) * kT / (sigma_b_eV ** 2)

    # Minimum Gaussian width to keep |alpha - 1| <= 0.2 across 0.1 - 10 MHz (two decades)
    ln_ratio = math.log(100.0)
    sigma_min_dalpha_0p4 = math.sqrt((kT ** 2) * ln_ratio / 0.4)

    return {
        "T_K": T_K,
        "f_Hz": f_Hz,
        "T1_0_s": t1_0,
        "E_star_eV": e_star,
        "exact_flat_integral_s_eV": exact_int,
        "simpson_flat_integral_s_eV": num_int,
        "integral_rel_err": abs(num_int - exact_int) / exact_int,
        "alpha_exact": alpha_exact,
        "alpha_dutta_horn_relation": alpha_dutta_horn_identity,
        "alpha_gaussian_saddle_approx": alpha_saddle,
        "dlnS_dlnT_exact": dlnS_dlnT,
        "dutta_horn_relation_diff": abs(alpha_exact - alpha_dutta_horn_identity),
        "sigma_b_sweep_0p1_to_10MHz": (kT ** 2) * ln_ratio / (sigma_b_eV ** 2),
        "sigma_min_for_dalpha_le_0p4_eV": sigma_min_dalpha_0p4,
    }


def correlated_patch_crossover(d_over_zeta_list: Sequence[float]) -> List[Dict[str, float]]:
    """
    Exact exponential-correlation patch-potential crossover (Dubessy 2009 / An 2019):
      F(xi) = (1/6) int_0^inf t^3 e^-t / (1 + xi^2 t^2)^(3/2) dt,  xi = zeta / (2 d)
      beta(d/zeta) = 4 - (3 xi^2 / F(xi)) * (1/6) int_0^inf t^5 e^-t / (1 + xi^2 t^2)^(5/2) dt.
    Uses composite Simpson integration on [0, 45] (exp(-45) ~ 3e-20).
    """
    t_max = 45.0
    n_sim = 2400
    dt = t_max / n_sim
    out = []
    for dz in d_over_zeta_list:
        xi = 0.5 / dz
        xi2 = xi * xi
        sf = sg = 0.0
        for i in range(n_sim + 1):
            t = i * dt
            et = math.exp(-t)
            denom = 1.0 + xi2 * t * t
            w = 1.0 if (i == 0 or i == n_sim) else (4.0 if i % 2 == 1 else 2.0)
            sf += w * (t**3 * et) / (denom ** 1.5)
            sg += w * (t**5 * et) / (denom ** 2.5)
        F_val = (sf * dt / 3.0) / 6.0
        G_val = (sg * dt / 3.0) / 6.0
        beta = 4.0 - 3.0 * xi2 * G_val / F_val
        out.append({
            "d_over_zeta": dz,
            "xi_zeta_over_2d": xi,
            "F_xi": F_val,
            "beta_exact": beta,
        })
    return out


# ---------------------------------------------------------------------------
# 7. Experimental conversion & Dutta-Horn active-fluctuator inversion
# ---------------------------------------------------------------------------

def se_from_ndot(ndot_s: float, mass_amu: float, f_Hz: float) -> float:
    return 4.0 * (mass_amu * AMU_KG) * HBAR * (2.0 * math.pi * f_Hz) * ndot_s / (E_CHARGE ** 2)


def se_from_P(P_K_per_s: float, mass_amu: float) -> float:
    return 4.0 * (mass_amu * AMU_KG) * K_B_J * P_K_per_s / (E_CHARGE ** 2)


def invert_active_fluctuator_product(SE_SI: float, d_m: float, f_Hz: float) -> Dict[str, float]:
    """
    From exact flat-barrier Dutta-Horn formula (one-sided S_{E,perp}^(1)):
      S_E = (3 pi^2 / 8) * [sigma_act_eff * (Delta_mu_eff)^2] / [(4 pi eps_0)^2 d^4 omega],
    where sigma_act_eff = sigma_d * k_B T * P(E*) is the density of active fluctuators
    in a k_B T window around E*.
    Returns required sigma_act_eff * (Delta_mu_eff)^2 and required sigma_act_eff
    for benchmark dipole jumps Delta_mu_eff = 0.18 D (O-like / CH4 exchange) and 0.36 D (image-doubled).
    """
    omega = 2.0 * math.pi * f_Hz
    prod_SI = SE_SI * (d_m ** 4) * omega / ((3.0 * math.pi * math.pi / 8.0) * (COULOMB_K ** 2))
    prod_m2_D2 = prod_SI / (DEBYE_CM ** 2)
    return {
        "required_sigma_act_mu2_SI": prod_SI,
        "required_sigma_act_mu2_m2_D2": prod_m2_D2,
        "sigma_act_if_dmu_0p18D_m2": prod_m2_D2 / (0.18 ** 2),
        "sigma_act_if_dmu_0p36D_m2": prod_m2_D2 / (0.36 ** 2),
        "frac_of_Au111_ML_if_dmu_0p18D": (prod_m2_D2 / (0.18 ** 2)) / (1.0 / ((math.sqrt(3.0) / 2.0) * AU_111_NN_M**2)),
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent
    lit = json.loads((root / "data" / "literature_inputs.json").read_text())
    legacy = json.loads((root / "data" / "legacy_shards_summary.json").read_text())

    # 1. Exact patch integrals & MC variance audit
    patch_inf = exact_patch_integrals(None)
    patch_8d = exact_patch_integrals(8.0)
    mc_var = legacy_mc_spatial_variance_stats(8.0, 65536)
    quad_ratio_40um = inplane_image_quadrupole_ratio(3.0e-10, 40.0e-6)

    # 2. Exact legacy comparison against representative slice of all 6 archived shards
    freqs_rep = legacy["shards"][0]["samples_subset"]["0"]["Hz"]
    legacy_exact_by_j: Dict[str, List[float]] = {}
    shard_rel_errs_well_sampled = []
    for j in (0, 5, 10, 55, 60, 65, 110, 115, 120, 165, 170, 175, 220, 225, 230, 253, 258, 263):
        sample0 = legacy["shards"][0]["samples_subset"][str(j)]
        T_K = sample0["T"]
        frac = sample0["fraction"]
        ex_sd4 = _legacy_exact_kernel(1.0, T_K, frac, freqs_rep)
        legacy_exact_by_j[str(j)] = ex_sd4
        if T_K >= 200:
            for k, f_val in enumerate(freqs_rep):
                if ex_sd4[k] > 1.0e-33:
                    mc_mean = sum(sh["samples_subset"][str(j)]["S"][k] * (sh["samples_subset"][str(j)]["d"] ** 4) for sh in legacy["shards"]) / 6.0
                    shard_rel_errs_well_sampled.append(abs(mc_mean - ex_sd4[k]) / ex_sd4[k])

    # Specific tail-spike check at j=5, T=100K, frac=0.5, f=100 MHz (k=8 in rep freqs)
    tail_exact = legacy_exact_by_j["5"][8]
    tail_vals = [sh["samples_subset"]["5"]["S"][8] * (sh["samples_subset"]["5"]["d"] ** 4) for sh in legacy["shards"]]

    # 3. Topping lattice sums first (square + Au(111) triangular, with corrected finite-z_a image)
    lat_sq = dipole_lattice_sum_2d((1.0, 0.0), (0.0, 1.0), cutoff_cells=220, z_over_a=0.0)
    lat_tri = dipole_lattice_sum_2d((1.0, 0.0), (0.5, 0.5 * math.sqrt(3.0)), cutoff_cells=220, z_over_a=0.0)
    lat_tri_img = dipole_lattice_sum_2d((1.0, 0.0), (0.5, 0.5 * math.sqrt(3.0)), cutoff_cells=220, z_over_a=2.0 / 2.8838)
    kappa_eff_2A = lat_tri_img["kappa_area_with_image"]
    sigma_ml_au111 = 1.0 / ((math.sqrt(3.0) / 2.0) * AU_111_NN_M ** 2)

    topping_sweep = [
        topping_binary_solution(th, 0.5, kappa_area=kappa_eff_2A, image_factor=1.0)
        for th in (0.05, 0.144, 0.25, 0.50, 0.75, 1.0)
    ]
    topping_zero_cross_2A = topping_binary_zero_crossing_ML(0.5, (0.18, 0.07), (0.80, 1.95), kappa_eff_2A)

    topping_sweep_za0 = [
        topping_binary_solution(th, 0.5, kappa_area=lat_tri["kappa_area_real"], image_factor=2.0)
        for th in (0.05, 0.144, 0.25, 0.50, 0.75, 1.0)
    ]
    topping_zero_cross_za0 = topping_binary_zero_crossing_ML(0.5, (0.18, 0.07), (0.80, 1.95), 2.0 * lat_tri["kappa_area_real"])

    # Height sensitivity at theta = 1.0 ML and expanded-lattice sensitivity check at fixed z_a = 2 A
    topping_za_sens = []
    for z_A in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        if z_A == 0.0:
            keff = 2.0 * lat_tri["kappa_area_real"]
        else:
            keff = dipole_lattice_sum_2d((1.0, 0.0), (0.5, 0.5 * math.sqrt(3.0)), cutoff_cells=180, z_over_a=z_A / 2.8838)["kappa_area_with_image"]
        sol1 = topping_binary_solution(1.0, 0.5, kappa_area=keff, image_factor=1.0)
        topping_za_sens.append({
            "z_a_A": z_A,
            "kappa_eff": keff,
            "ratio_to_direct": keff / lat_tri["kappa_area_real"],
            "mu_O_eff_1ML_D": sol1["mu_O_eff_D"],
            "mu_C_eff_1ML_D": sol1["mu_C_eff_D"],
            "theta_zero_cross_ML": topping_binary_zero_crossing_ML(0.5, (0.18, 0.07), (0.80, 1.95), keff),
        })

    # 4. Repaired deterministic spectra across d = [10, 20, 40, 80, 160, 320] um at T=300 K, frac_O=0.5, f=1 MHz
    d_grid = [10e-6, 20e-6, 40e-6, 80e-6, 160e-6, 320e-6]
    f_grid = [10.0 ** (4.0 + 0.125 * k) for k in range(33)]
    repaired_d_sweep = []
    top_2e18 = topping_binary_solution(theta=2.0e18 / sigma_ml_au111, frac_O=0.5, kappa_area=kappa_eff_2A, image_factor=1.0)
    for d_m in d_grid:
        res_corr = repaired_exact_spectrum(d_m, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="corrected_fO")
        res_img = repaired_exact_spectrum(d_m, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="corrected_fO")
        res_top = repaired_exact_spectrum(d_m, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only", topping_mu_eff_D=(top_2e18["mu_O_eff_D"], top_2e18["mu_C_eff_D"]))
        repaired_d_sweep.append({
            "d_um": d_m * 1e6,
            "S_perp_no_image": res_corr["S_perp"][0],
            "S_par_no_image": res_corr["S_par"][0],
            "S_perp_image4x": res_img["S_perp"][0],
            "S_perp_topping_image4x": res_top["S_perp"][0],
            "Sd4_perp_no_image": res_corr["S_perp"][0] * d_m**4,
        })

    # Full frequency/temperature curves at d = 40 um, frac_O = 0.5 (repaired vs legacy)
    d40_curves = {}
    for T_K in (100.0, 200.0, 300.0, 400.0, 500.0):
        leg_vals = _legacy_exact_kernel(40.0e-6, T_K, 0.5, f_grid)
        rep_corr = repaired_exact_spectrum(40.0e-6, T_K, 0.5, f_grid, image_dipole=False, neighbor_mode="corrected_fO")
        d40_curves[str(int(T_K))] = {
            "f_1MHz_legacy": leg_vals[16],
            "f_1MHz_repaired_perp": rep_corr["S_perp"][16],
            "f_1MHz_repaired_par": rep_corr["S_par"][16],
            "ratio_repaired_to_legacy_1MHz": rep_corr["S_perp"][16] / leg_vals[16],
        }

    # Explicit d=40 um, T=300 K, frac_O=0.5, f=1 MHz ablation (including Revision-1 +0.01 eV/nn reference)
    rep_d40_corr_noimg = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="corrected_fO")
    rep_d40_corr_img4x = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="corrected_fO")
    rep_d40_bare_noimg = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="topping_only", topping_mu_eff_D=(0.18, 0.07))
    rep_d40_bare_img4x = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only", topping_mu_eff_D=(0.18, 0.07))
    rep_d40_top_noimg = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="topping_only", topping_mu_eff_D=(top_2e18["mu_O_eff_D"], top_2e18["mu_C_eff_D"]))
    rep_d40_top_img4x = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only", topping_mu_eff_D=(top_2e18["mu_O_eff_D"], top_2e18["mu_C_eff_D"]))
    rev1_d40_corr_noimg = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=False, neighbor_mode="corrected_fO", barrier_shift_per_nn_eV=0.01)
    rev1_d40_top_img4x = repaired_exact_spectrum(40.0e-6, 300.0, 0.5, [1.0e6], image_dipole=True, neighbor_mode="topping_only", topping_mu_eff_D=(top_2e18["mu_O_eff_D"], top_2e18["mu_C_eff_D"]), barrier_shift_per_nn_eV=0.01)

    # 5. Canonical Metropolis lattice-gas MC on Au(111) (8 independent seeds, corrected finite-height z_a=2 A)
    mc_seeds = (2745, 2746, 2747, 2748, 2749, 2750, 2751, 2752)
    mc_common = dict(L=12, theta=0.30, frac_O=0.50, T_K=300.0, z_a_m=2.0e-10, finite_height=True, n_eq_sweeps=600, n_prod_sweeps=1200)
    mc_nonint = au111_lattice_gas_mc_multiseed(seeds=mc_seeds, interacting=False, mu_O_D=0.50, mu_C_D=0.25, j_co_eV=0.0, **mc_common)
    mc_int_low = au111_lattice_gas_mc_multiseed(seeds=mc_seeds, interacting=True, mu_O_D=0.50, mu_C_D=0.25, j_co_eV=0.0, **mc_common)
    mc_int_strong_dip = au111_lattice_gas_mc_multiseed(seeds=mc_seeds, interacting=True, mu_O_D=1.00, mu_C_D=0.50, j_co_eV=0.0, **mc_common)
    mc_int_strong = au111_lattice_gas_mc_multiseed(seeds=mc_seeds, interacting=True, mu_O_D=1.00, mu_C_D=0.50, j_co_eV=-0.02, **mc_common)

    # 6. Dutta-Horn & Gaussian-width bound + patch correlation crossover
    dh_300 = dutta_horn_analysis(300.0, 1.0e6, 0.045, 0.31)
    dh_300_broad = dutta_horn_analysis(300.0, 1.0e6, 0.150, 0.42)
    dh_500 = dutta_horn_analysis(500.0, 1.0e6, 0.045, 0.31)
    patch_xover = correlated_patch_crossover([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0])

    # 7. Experimental benchmark & active-fluctuator inversion
    ex = lit["experiments"]
    dan = ex["daniilidis_2014_arXiv_1307.7194"]
    bol = ex["boldin_2018_arXiv_1708.03147"]
    mck = ex["mckay_2021_arXiv_2102.00965"]

    boldin_SE_from_P = se_from_P(bol["P_K_per_s"], bol["ion_mass_amu"])
    boldin_Gamma_from_P_ms = (bol["P_K_per_s"] * K_B_J / (HBAR * 2.0 * math.pi * bol["f_Hz"])) * 1e-3
    mckay_trap_SE = se_from_ndot(mck["trap_baseline_ndot_s"], mck["ion_mass_amu"], mck["f_Hz"])
    mckay_meander_SE = se_from_ndot(mck["untreated_Au_meander_ndot_s"], mck["ion_mass_amu"], mck["f_Hz"])
    dan_pre_low_SE = se_from_ndot(dan["pre_clean"]["ndot_low_s"], dan["ion_mass_amu"], dan["pre_clean"]["f_low_Hz"])
    dan_pre_high_SE = se_from_ndot(dan["pre_clean"]["ndot_high_s"], dan["ion_mass_amu"], dan["pre_clean"]["f_high_Hz"])
    dan_post_low_SE = se_from_ndot(dan["post_clean"]["ndot_low_s"], dan["ion_mass_amu"], dan["post_clean"]["f_low_Hz"])
    dan_post_high_SE = se_from_ndot(dan["post_clean"]["ndot_high_s"], dan["ion_mass_amu"], dan["post_clean"]["f_high_Hz"])

    benchmarks = {
        "boldin_2018_Au": {
            "SE_from_P_SI": boldin_SE_from_P,
            "SE_reported_SI": bol["reported_SE_SI"],
            "Gamma_from_P_per_ms": boldin_Gamma_from_P_ms,
            "Gamma_reported_per_ms": bol["reported_Gamma_per_ms"],
            "SE_scaled_40um_1MHz_SI": boldin_SE_from_P * (bol["d_m"] / 40e-6)**bol["beta"] * (bol["f_Hz"] / 1e6)**bol["alpha"],
            "inversion": invert_active_fluctuator_product(boldin_SE_from_P, bol["d_m"], bol["f_Hz"]),
        },
        "mckay_2021_Au_trap_baseline": {
            "SE_from_ndot_SI": mckay_trap_SE,
            "SE_reported_SI": mck["trap_baseline_reported_SE_SI"],
            "SE_scaled_40um_1MHz_d4_f1_SI": mckay_trap_SE * (mck["d_m"] / 40e-6)**4 * (mck["f_Hz"] / 1e6),
            "inversion": invert_active_fluctuator_product(mckay_trap_SE, mck["d_m"], mck["f_Hz"]),
        },
        "mckay_2021_Au_untreated_meander": {
            "SE_from_ndot_SI": mckay_meander_SE,
            "SE_scaled_40um_1MHz_d4_f1_SI": mckay_meander_SE * (mck["d_m"] / 40e-6)**4 * (mck["f_Hz"] / 1e6),
            "inversion": invert_active_fluctuator_product(mckay_meander_SE, mck["d_m"], mck["f_Hz"]),
        },
        "daniilidis_2014_AlCu_pre_clean": {
            "SE_246kHz_SI": dan_pre_low_SE,
            "SE_852kHz_SI": dan_pre_high_SE,
            "SE_scaled_40um_1MHz_d4_SI": dan_pre_high_SE * (dan["d_m"] / 40e-6)**4 * (dan["pre_clean"]["f_high_Hz"] / 1e6)**dan["pre_clean"]["alpha"],
            "inversion_at_852kHz": invert_active_fluctuator_product(dan_pre_high_SE, dan["d_m"], dan["pre_clean"]["f_high_Hz"]),
        },
        "daniilidis_2014_AlCu_post_clean": {
            "SE_200kHz_SI": dan_post_low_SE,
            "SE_580kHz_SI": dan_post_high_SE,
            "SE_scaled_40um_1MHz_d4_SI": dan_post_high_SE * (dan["d_m"] / 40e-6)**4 * (dan["post_clean"]["f_high_Hz"] / 1e6)**dan["post_clean"]["alpha"],
            "inversion_at_580kHz": invert_active_fluctuator_product(dan_post_high_SE, dan["d_m"], dan["post_clean"]["f_high_Hz"]),
        },
    }

    # 8. Ray 2019 residence-time filter at omega = 2 pi * 1 MHz
    ray_rt = lit["ray_2019_arXiv_1810.10199"]["supplement_table9_residence_time_s"]
    omega_1MHz = 2.0 * math.pi * 1.0e6
    ray_window = {}
    for sp in ("CH4", "C2H2", "CO", "C6H6"):
        ray_window[sp] = {
            str(T): {"tau_res_s": tau, "omega_1MHz_tau_res": omega_1MHz * tau}
            for T, tau in zip(ray_rt["temperatures_K"], ray_rt[sp])
        }

    # Foulon 2022 dipole jump conversions (meA -> Debye)
    fd = lit["foulon_2022_arXiv_2107.01177"]["dipole_changes_meA"]
    foulon_debye = {
        "collective_surface_max_D": fd["collective_surface_motions_subML_max"] * 1e-3 * E_ANGSTROM_IN_DEBYE,
        "layer2_pushing_range_D": [v * 1e-3 * E_ANGSTROM_IN_DEBYE for v in fd["layer2_pushing_superML_range"]],
        "surface_shifts_max_D": fd["surface_shifts_superML_max"] * 1e-3 * E_ANGSTROM_IN_DEBYE,
        "layer_exchanges_range_D": [v * 1e-3 * E_ANGSTROM_IN_DEBYE for v in fd["layer_exchanges_superML_range"]],
    }

    out = {
        "problem": "PC-2745",
        "claim": "partial result",
        "quadrature_method": "resonance-aligned composite Simpson over u = ln(omega T_1)",
        "patch_integrals_inf": patch_inf,
        "patch_integrals_R8d": patch_8d,
        "legacy_mc_spatial_variance": mc_var,
        "inplane_image_quadrupole_40um_za3A": quad_ratio_40um,
        "legacy_shard_audit": {
            "well_sampled_mean_rel_err_6shard_mean_vs_exact": sum(shard_rel_errs_well_sampled) / len(shard_rel_errs_well_sampled),
            "well_sampled_max_rel_err_6shard_mean_vs_exact": max(shard_rel_errs_well_sampled),
            "n_well_sampled_points": len(shard_rel_errs_well_sampled),
            "tail_spike_j5_T100_f100MHz": {
                "exact_Sd4": tail_exact,
                "shard_Sd4_values": tail_vals,
                "max_over_min": max(tail_vals) / min(tail_vals),
                "max_over_exact": max(tail_vals) / tail_exact,
                "min_over_exact": min(tail_vals) / tail_exact,
            },
            "archive_full_grid_stats": legacy["scatter_stats_all_264x33_Sd4"],
        },
        "repaired_d_sweep_T300_frac0p5_f1MHz": repaired_d_sweep,
        "repaired_d40_ablation_T300_f1MHz": {
            "barrier_shift_per_nn_eV_default": 0.0,
            "legacy_exact": d40_curves["300"]["f_1MHz_legacy"],
            "corrected_fO_no_image": rep_d40_corr_noimg["S_perp"][0],
            "corrected_fO_image4x": rep_d40_corr_img4x["S_perp"][0],
            "bare_no_boost_no_image": rep_d40_bare_noimg["S_perp"][0],
            "bare_no_boost_image4x": rep_d40_bare_img4x["S_perp"][0],
            "topping_2A_no_image": rep_d40_top_noimg["S_perp"][0],
            "topping_2A_image4x": rep_d40_top_img4x["S_perp"][0],
            "rev1_shift_0p01eV_corrected_fO_no_image": rev1_d40_corr_noimg["S_perp"][0],
            "rev1_shift_0p01eV_topping_2A_image4x": rev1_d40_top_img4x["S_perp"][0],
            "gap_vs_mckay_2021_meander_topping_image4x": benchmarks["mckay_2021_Au_untreated_meander"]["SE_scaled_40um_1MHz_d4_f1_SI"] / rep_d40_top_img4x["S_perp"][0],
            "gap_vs_boldin_2018_topping_image4x": benchmarks["boldin_2018_Au"]["SE_scaled_40um_1MHz_SI"] / rep_d40_top_img4x["S_perp"][0],
        },
        "d40_frac0p5_temp_sweep": d40_curves,
        "topping_lattice_sums": {
            "square_no_image": lat_sq,
            "triangular_Au111_no_image": lat_tri,
            "triangular_Au111_za_2A_with_image": lat_tri_img,
        },
        "topping_binary_sweep_frac0p5": topping_sweep,
        "topping_binary_meta": {
            "primary_model": "finite-height z_a = 2.0 A mutual dipole sum on Au(111) (image_factor = 1.0, self-image excluded)",
            "kappa_eff_2A": kappa_eff_2A,
            "theta_zero_cross_2A_ML": topping_zero_cross_2A,
            "za0_limit_kappa_eff": 2.0 * lat_tri["kappa_area_real"],
            "theta_zero_cross_za0_limit_ML": topping_zero_cross_za0,
            "top_at_2e18_m2": top_2e18,
        },
        "topping_binary_sweep_za0_limit_frac0p5": topping_sweep_za0,
        "topping_za_sensitivity_1ML": topping_za_sens,
        "au111_lattice_gas_mc": {
            "non_interacting": mc_nonint,
            "interacting_dipolar_0p5_0p25D": mc_int_low,
            "interacting_dipolar_1p0_0p5D_J0": mc_int_strong_dip,
            "interacting_dipolar_1p0_0p5D_JCO_neg20meV": mc_int_strong,
        },
        "dutta_horn_300K": dh_300,
        "dutta_horn_300K_broad_0p15eV": dh_300_broad,
        "dutta_horn_500K": dh_500,
        "patch_correlation_crossover": patch_xover,
        "experimental_benchmarks": benchmarks,
        "ray_2019_residence_window_1MHz": ray_window,
        "foulon_2022_dipole_jumps_D": foulon_debye,
    }

    out_path = root / "results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("Wrote", out_path.name, f"({out_path.stat().st_size} bytes)")
    print("  Tail j=5,T=100K,f=100MHz: exact=%.4e, shard_ratio=%.2f, max/exact=%.2f" % (
        tail_exact, max(tail_vals) / min(tail_vals), max(tail_vals) / tail_exact))
    print("  Topping: kappa_sq=%.5f, kappa_tri=%.5f, S3_tri=%.5f, kappa_tri_img2A=%.5f (%.4fx), nn_fac=%.5f" % (
        lat_sq["kappa_area_real"], lat_tri["kappa_area_real"], lat_tri["S3_real"],
        lat_tri_img["kappa_area_with_image"], lat_tri_img["image_to_direct_ratio"],
        lat_tri_img["nn_effective_factor"]))
    print("  Topping zero-cross: z_a=2A -> %.4f ML (mu_C@1ML=%+.5f D); z_a->0 -> %.4f ML" % (
        topping_zero_cross_2A, topping_sweep[-1]["mu_C_eff_D"], topping_zero_cross_za0))
    print("  Repaired @40um,300K,1MHz (no +0.01*n eV shift): corr_noimg=%.3e, corr_img4x=%.3e, top_img4x=%.3e (gap %.1fx-%.1fx)" % (
        rep_d40_corr_noimg["S_perp"][0], rep_d40_corr_img4x["S_perp"][0], rep_d40_top_img4x["S_perp"][0],
        benchmarks["mckay_2021_Au_untreated_meander"]["SE_scaled_40um_1MHz_d4_f1_SI"] / rep_d40_top_img4x["S_perp"][0],
        benchmarks["boldin_2018_Au"]["SE_scaled_40um_1MHz_SI"] / rep_d40_top_img4x["S_perp"][0]))
    print("  Lattice gas S(q_min)/random (8 seeds, z_a=2A, q=(1,0),(0,1),(1,1)): nonint=%.3f+-%.3f, dip(0.5/0.25D,J=0)=%.3f+-%.3f, dip(1.0/0.5D,J=0)=%.3f+-%.3f, dip(1.0/0.5D,J=-20meV)=%.3f+-%.3f" % (
        mc_nonint["S_qmin_norm_by_random"], mc_nonint["S_qmin_norm_by_random_sd"],
        mc_int_low["S_qmin_norm_by_random"], mc_int_low["S_qmin_norm_by_random_sd"],
        mc_int_strong_dip["S_qmin_norm_by_random"], mc_int_strong_dip["S_qmin_norm_by_random_sd"],
        mc_int_strong["S_qmin_norm_by_random"], mc_int_strong["S_qmin_norm_by_random_sd"]))
    print("  Dutta-Horn 300K (sb=0.045): int_err=%.2e, alpha=%.4f, alpha_DH=%.4f, alpha_saddle=%.4f, sigma_min=%.4f eV" % (
        dh_300["integral_rel_err"], dh_300["alpha_exact"], dh_300["alpha_dutta_horn_relation"],
        dh_300["alpha_gaussian_saddle_approx"], dh_300["sigma_min_for_dalpha_le_0p4_eV"]))
    print("  Dutta-Horn 300K (sb=0.150): alpha=%.4f, alpha_DH=%.4f, alpha_saddle=%.4f" % (
        dh_300_broad["alpha_exact"], dh_300_broad["alpha_dutta_horn_relation"], dh_300_broad["alpha_gaussian_saddle_approx"]))
    print("  Boldin 2018: SE_from_P=%.3e (paper %.3e), Gamma_from_P=%.3f/ms (paper %.2f/ms)" % (
        boldin_SE_from_P, bol["reported_SE_SI"], boldin_Gamma_from_P_ms, bol["reported_Gamma_per_ms"]))
    print("  McKay 2021 Au meander @40um,1MHz (d^-4,f^-1): %.3e V^2 m^-2 Hz^-1" % (
        benchmarks["mckay_2021_Au_untreated_meander"]["SE_scaled_40um_1MHz_d4_f1_SI"]))


if __name__ == "__main__":
    main()
