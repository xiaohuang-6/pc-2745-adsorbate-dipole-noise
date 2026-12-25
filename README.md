# PC-2745 (Partial Result): Dipole-Fluctuation Electrostatics, Solver Repair, Au(111) Lattice-Gas Correlations, and Literature Benchmark

**Problem:** `PC-002745` — *Predicting MHz electric-field noise from mixed carbon- and oxygen-bearing adsorbates on gold*  
**Claim:** **Partial result** (strictly scoped: exact analytic electrostatics and PSD normalization, forensic audit and deterministic repair of the archived `solve.py` Monte Carlo model, Au(111) binary Topping depolarization and canonical dipolar lattice-gas MC, exact Dutta–Horn bounds and finite-correlation crossover, and quantitative benchmarking against opened published vdW-DFT and trapped-ion experimental papers. Does **not** perform new vdW-DFT / AIMD simulations or new XPS/AES surface measurements.)

## Key Findings

1. **Exact Finite-Patch Dipole Field Tensor & Image-Charge Scaling (`submission/report.md` §2):**
   - Exact closed-form $3\times 3$ planar integrals mapping uncorrelated normal ($\mu_z$) and in-plane ($\mu_x, \mu_y$) dipole spectra to $(S_{E,x}, S_{E,y}, S_{E,z})$, giving exact truncation deficits at $R = 8d$ of $\varepsilon_\perp(8) = 1.482488\times 10^{-4}$ and $\varepsilon_\parallel(8) = 1.439725\times 10^{-5}$, and exact polarization ratio $R_p = S_{E,\perp}/S_{E,\parallel} = 2$.
   - Ideal-metal image-dipole scaling enhances free normal dipoles by $4\times$ at $d^{-4}$ while canceling in-plane dipoles to quadrupoles ($Q_{xz} = 2 z_a \mu_x$), suppressing equal-magnitude in-plane free-dipole noise by $(5/2)(z_a/d)^2 = 1.40625\times 10^{-10}$ at $z_a = 3\,\text{\AA}, d = 40\,\mu\text{m}$.
   - Reconciles PSD normalization conventions across Brownnutt et al. (2015), Ray et al. (2019), and Foulon et al. (2022), flagging the factor-of-2 mismatch between Ray et al. Eqs. (1)–(2) (fixed back to $4 m_I$ in Foulon et al. Eq. (1)) and the $\pi$ vs. $3\pi/4$ isotropic in-plane coefficient in Ray et al. Eq. (3).

2. **Forensic Audit & Exact Deterministic Repair of `solve.py` (§3):**
   - Diagnoses 6 concrete bugs/omissions in the archived 42-line `solve.py` (unfactorized 2D disk MC with spatial relative variance $\mathrm{Var}(g)/\mathbb{E}[g]^2 = 159.962$ and SE $4.94\%$ at $N=65{,}536$; one-way Arrhenius time $\tau_{\text{Arr}}$ conflated with two-state relaxation time $T_1 = \tau_{\text{Arr}}/2$; undocumented `0.2 * frac` neighbor factor and `+0.01 * n` eV barrier shift; constructive `1 + 0.12*n` dipole scaling opposite to classical Topping depolarization; missing $E_x, E_y$ modes; absent experimental calibration and narrow $\sigma_b = 0.045\,\text{eV}$ barrier).
   - Across all `6 × 264 × 33 = 8,712` grid points in the 6 archived shards, unfactorized MC produces mean relative SD `0.1610` (RMS `0.2380`) in $S_E d^4$ and a **`212.07×` spurious peak-to-trough spike** at $(T=100\,\text{K}, f_O=0.5, f=100\,\text{MHz})$ (`max/exact = 10.47×`, `min/exact = 0.049×`).
   - Replacing MC (and avoiding fixed-order Gauss–Hermite aliasing at small $k_B T/\sigma_b$) with **resonance-aligned composite Simpson quadrature** over $u = \ln(\omega T_1)$ and removing the undocumented `+0.01 * n` eV shift restores exact $d^{-4}$ invariance to machine precision (`< 1e-13`), giving `9.192e-13` (no image, `corrected_fO`) and `1.904e-12` (finite-height Topping + $4\times$ image, no `+0.12*n`, no `+0.01*n`) $\text{V}^2\text{m}^{-2}\text{Hz}^{-1}$ at $40\,\mu\text{m}, 300\,\text{K}, 1\,\text{MHz}$ (`118–223×` below untreated Au traps).

3. **Au(111) Multi-Species Topping Depolarization & Canonical Lattice Gas (§4):**
   - Exact 2D dipole lattice sums: $\kappa_{\text{sq}} = 9.03362$, $S_3^{\text{tri}} = 11.03418$, and area-normalized $\kappa_{\text{tri}} = S_3^{\text{tri}}(\sqrt{3}/2)^{3/2} = 8.89275$. Using the corrected finite-height vertical image-dipole field $(r^2 - 8 z_a^2)/(r^2 + 4 z_a^2)^{5/2}$ at $z_a = 2.0\,\text{\AA}$ gives $\kappa_{\text{tri}}^{\text{eff}} = 9.48589$ (`1.0667×` the direct sum, nearest-neighbor factor `0.80519`).
   - Coupled binary Topping matrix with the corrected finite-height sum (`image_factor = 1.0`, illustrative $(\mu_O,\alpha_O) = (0.18\,\text{D}, 0.80\,\text{\AA}^3)$ and $(\mu_C,\alpha_C) = (0.07\,\text{D}, 1.95\,\text{\AA}^3)$ at $f_O=0.5$) suppresses $\mu_{C,\text{eff}}$ from `+0.0687 D` (`0.05 ML`) to `+0.0160 D` (`0.75 ML`) and `-0.0014 D` (`1.00 ML`), crossing zero at `0.9779 ML` (withdrawing the earlier submonolayer `0.643 ML` reversal claim, which arose from the $z_a \to 0$ factor of `2`).
   - 8-seed canonical Kawasaki-exchange Metropolis MC on a periodic $12\times 12$ Au(111) lattice with the corrected finite-height $z_a = 2.0\,\text{\AA}$ pair interaction and exact first-star wavevectors `(1, 0), (0, 1), (1, 1)` gives $S(q_{\min})/(1-\theta)$: `0.997 ± 0.035` (non-interacting), `0.843 ± 0.027` (`0.5/0.25 D, J_CO=0`, `15.4%` suppression), `0.596 ± 0.015` (`1.0/0.5 D, J_CO=0` pure-dipolar control, `40.2%`), and `0.856 ± 0.033` (`1.0/0.5 D, J_CO=-20 meV`, `14.2%`, $f_{OC} = 0.672 \pm 0.003$, $S_{\text{dip}} = 0.532 \pm 0.021$).

4. **Dutta–Horn Bounds, Patch Crossover, and Literature Benchmark (§5–§6):**
   - Proves exact flat-barrier integral (`4.10e-15` agreement), validates the Dutta–Horn relation and Gaussian saddle-point formula ($\alpha = 1.0354$ exact vs `1.0313` DH vs `1.0378` saddle at $\sigma_b = 0.15\,\text{eV}$), shows `solve.py`'s $\sigma_b = 0.045\,\text{eV}$ collapses to white noise ($\alpha = 2.75\times 10^{-5}$) at $500\,\text{K}$, and derives $\sigma_b^{\min} = 0.0877\,\text{eV}$ ($300\,\text{K}$) / $0.1462\,\text{eV}$ ($500\,\text{K}$) for $\Delta\alpha \le 0.4$ over $[0.1, 10]\,\text{MHz}$.
   - Benchmarks exact conversions and Dutta–Horn active-fluctuator inversions against Boldin et al. (2018, Au — flagging an internal $1.50\times$ mismatch between reported $P = 0.0287\,\text{K/s}$ and $\Gamma = 3.1\,\text{quanta/ms}$), McKay et al. (2021, Au), Daniilidis et al. (2014, Al/Cu with in-situ Auger C/O), Sedlacek et al. (2018, Nb), An et al. (2019, Ti/Al/Cu), Noel et al. (2019, Ti/Al/Cu), Ray et al. (2019, vdW-DFT residence-time filter), and Foulon et al. (2022, collective CH$_4$/Au(111) dipole jumps).

## Repository Layout

- `submission/report.md` — full technical report, proofs, audit tables, and verified bibliography.
- `submission/solve_repaired.py` — pure Python 3 standard library deterministic solver (Python 3.6+ compatible).
- `submission/data/legacy_shards_summary.json` — compact verifiable slice and SHA-256 hashes of all 6 archived `PC-2745` output shards.
- `submission/data/literature_inputs.json` — verified numerical inputs extracted verbatim from opened arXiv TeX sources.
- `submission/results.json` — deterministic solver output.
- `verify.py` — independent pure-stdlib verifier.
- `verify.sh` — runs double-run byte-identity checks, 15 adversarial tamper tests, bytecode check, and solver rerun check.
- `check_output.txt` — exact stdout of `bash verify.sh`.
- `log.md` — concise chronological work log.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

Pure Python 3 standard library; no external packages or network access required.

## License

Code is provided under Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`); text and data under CC BY 4.0.
