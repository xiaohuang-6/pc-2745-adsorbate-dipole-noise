# PC-2745 (Partial Result): Exact Dipole-Fluctuation Electrostatics, Solver Repair, Au(111) Mixed-Adsorbate Correlations, and Literature Benchmark

## 1. Scope and Claim

This submission is a **partial result** for **PC-002745** (*"Predicting MHz electric-field noise from mixed carbon- and oxygen-bearing adsorbates on gold"*).

**What is established here (rigorously and reproducibly in pure Python 3 stdlib):**
1. Exact closed-form $3\times 3$ finite- and infinite-patch dipole-field fluctuation tensor $I_{\alpha\beta}(R/d)$, polarization ratio $R_p = S_{E,\perp}/S_{E,\parallel} = 2$, ideal-metal image-dipole vs. in-plane image-quadrupole scaling, and full reconciliation of PSD normalization conventions across Brownnutt et al. (2015), Ray et al. (2019), and Foulon et al. (2022).
2. Complete forensic audit of the archived 42-line `PC-2745` script `solve.py` (`1576` bytes, SHA-256 recorded in `submission/data/legacy_shards_summary.json`) and all 6 archived output shards (`6 × 264` records), identifying 6 concrete bugs/omissions and replacing unfactorized Monte Carlo with exact resonance-aligned composite Simpson quadrature.
3. Exact 2D square and Au(111) triangular Topping dipole lattice sums (with finite-$z_a$ image-dipole correction), closed-form coupled binary Topping depolarization matrix solution, and deterministic canonical Kawasaki-exchange Metropolis Monte Carlo on a periodic $12\times 12$ Au(111) lattice quantifying compressibility suppression and O–C pair ordering.
4. Exact Dutta–Horn integral identity, Gaussian-barrier exponent $\alpha(\omega, T)$ validation (including discovery and elimination of fixed-order Gauss–Hermite aliasing), minimum barrier-width criterion for broadband $1/\omega$ noise, and exact finite-correlation-length crossover $\beta(d/\zeta) \in (1, 4)$.
5. Quantitative benchmarking, residence-time filtering, and active-fluctuator inversion against verified numbers from opened arXiv TeX sources (Ray et al. 2019; Foulon et al. 2022; Daniilidis et al. 2014; Boldin et al. 2018; Sedlacek et al. 2018; Noel et al. 2019; An et al. 2019; McKay et al. 2021).

**What remains open (NOT claimed here):**
- No new first-principles vdW-DFT, ab initio MD, or climbing-image NEB calculations are performed for chemisorbed mixed C/O species (e.g., C, O, CO, CO$_2$, H$_2$O, hydrocarbons, oxidized fragments) on defective polycrystalline Au(111)/(110).
- No new XPS/AES surface-characterized trapped-ion heating measurements are presented.
- Polarizabilities $(\alpha_O, \alpha_C)$, isolated dipole jumps $(\mu_O, \mu_C)$, and mixing energy $J_{CO}$ used in the Au(111) illustrative sweeps require species-specific ab initio calibration.

---

## 2. Theorem 1: Exact Finite-Patch Dipole Field Tensor, Image-Charge Scaling, and PSD Conventions

### 2.1 Closed-form spatial integrals

Consider a planar electrode at $z = 0$ holding uncorrelated point dipoles $\boldsymbol{\mu}_i$ with uniform areal density $\sigma_d$ inside a disk $r \le R$, and an ion at $(0, 0, d)$. Writing $u = (r/d)^2$, $v = 1 + u$, and $v_0 = 1 + (R/d)^2$:

- **Normal dipole $\mu_z$:**
  $$E_z = \frac{\mu_z}{4\pi\varepsilon_0 d^3} \frac{2 - u}{(1 + u)^{5/2}}, \qquad E_x = \frac{\mu_z}{4\pi\varepsilon_0 d^3} \frac{3\sqrt{u}\cos\phi}{(1 + u)^{5/2}}.$$
  Integrating $\int_0^R 2\pi r\,dr\,(\cdot)$ yields exact rational multiples of $\pi$:
  $$\frac{I_{z,\mu_z}(R/d)}{\pi} = \frac{3}{4} - \left(\frac{1}{2 v_0^2} - \frac{2}{v_0^3} + \frac{9}{4 v_0^4}\right),$$
  $$\frac{I_{x,\mu_z}(R/d)}{\pi} = \frac{I_{y,\mu_z}(R/d)}{\pi} = \frac{3}{8} - \frac{9}{2}\left(\frac{1}{3 v_0^3} - \frac{1}{4 v_0^4}\right).$$
  As $R/d \to \infty$, $I_{z,\mu_z} = \frac{3\pi}{4}$ and $I_{x,\mu_z} = I_{y,\mu_z} = \frac{3\pi}{8}$, giving the exact polarization ratio $R_p = S_{E,\perp}/S_{E,\parallel} = 2$. At `solve.py`'s cutoff $R = 8d$ ($v_0 = 65$), the exact truncation deficits are:
  $$\varepsilon_\perp(8) = 1.482488\times 10^{-4}, \qquad \varepsilon_\parallel(8) = 1.439725\times 10^{-5}.$$

- **In-plane dipole $\mu_x$ (and isotropic in-plane average $S_{\mu_x} = S_{\mu_y} = \frac{1}{2} S_{\mu,\parallel}$):**
  $$\frac{I_{z,\mu_x}(\infty)}{\pi} = \frac{3}{8}, \qquad \frac{I_{xx,\mu_x}(\infty)}{\pi} = \frac{9}{32}, \qquad \frac{I_{yy,\mu_x}(\infty)}{\pi} = \frac{3}{32}.$$
  For an isotropic in-plane dipole with total variance $S_{\mu,\parallel} = S_{\mu_x} + S_{\mu_y}$, $I_{z,\text{iso}\parallel}(\infty)/\pi = \frac{3}{8}$ and $I_{x,\text{iso}\parallel}(\infty)/\pi = \frac{1}{2}(\frac{9}{32}+\frac{3}{32}) = \frac{3}{16}$, again giving $R_p = 2$.

### 2.2 Ideal-metal image dipole vs. image quadrupole

For a free-space dipole located at height $z_a \ll d$ above an ideal planar conductor:
- A **surface-normal** dipole $\mu_z$ induces an image $+\mu_z$ at $-z_a$, giving $\mu_{\text{eff}} = 2\mu_z$ ($4\times$ enhancement in $S_E$, coefficient $3\pi$ for one-sided $S_{E,\perp}$ from two-sided $S_\mu$ with $d^{-4}$ scaling). *Important caveat:* DFT slab calculations (e.g., Ray et al. 2019) compute $\vec\mu(z) = \int \rho(\vec r, z)\vec r\,d^3r$ including substrate screening charge, so the image factor must **not** be applied twice.
- An **in-plane** dipole $\mu_x$ induces an antiparallel image $-\mu_x$ at $-z_a$, forming a far-field quadrupole $Q_{xz} = Q_{zx} = 2 z_a \mu_x$ with field $E_z = \frac{3 Q_{xz}}{4\pi\varepsilon_0} \frac{x(5 d^2 - R^2)}{R^7}$ and planar integral:
  $$\int_{\mathbb{R}^2} d^2\mathbf{r}\,E_z^2 = \frac{9\pi Q_{xz}^2}{2(4\pi\varepsilon_0)^2 d^6}\int_0^\infty \frac{u(4-u)^2}{(1+u)^7}\,du = \frac{15\pi z_a^2 \mu_x^2}{2(4\pi\varepsilon_0)^2 d^6},$$
  since $\int_0^\infty \frac{u(4-u)^2}{(1+u)^7}\,du = \frac{5}{12}$. Comparing to the image-doubled normal dipole integral ($3\pi \mu_z^2 / d^4$) gives the exact suppression ratio:
  $$\frac{S_{E,\perp}^{(\text{in-plane image quad})}}{S_{E,\perp}^{(\text{normal image dip})}} = \frac{5}{2}\left(\frac{z_a}{d}\right)^2 = 1.40625\times 10^{-10} \quad (z_a = 3\,\text{\AA},\ d = 40\,\mu\text{m}).$$

### 2.3 Reconciliation of PSD conventions in the literature

Following Brownnutt et al. (2015, arXiv:1409.6572):
- Heating rate: $\dot{\bar{n}} = \frac{e^2}{4 m_I \hbar \omega_t} S_E^{(1)}(\omega_t)$, with **one-sided** $S_E^{(1)}(\omega) = 2\int_{-\infty}^\infty \langle \delta E(\tau)\delta E(0)\rangle e^{-i\omega\tau}\,d\tau$.
- Single-dipole **two-sided** spectrum: $S_\mu^{(2)}(\omega) = \int_{-\infty}^\infty \langle \delta\mu(\tau)\delta\mu(0)\rangle e^{-i\omega\tau}\,d\tau$.
- Exact relation for normal dipoles:
  $$S_{E,\perp}^{(1)}(\omega) = 2 \cdot \frac{3\pi}{4}\frac{\sigma_d \bar{S}_\mu^{(2)}(\omega)}{(4\pi\varepsilon_0)^2 d^4} = \frac{3\pi}{2}\frac{\sigma_d \bar{S}_\mu^{(2)}(\omega)}{(4\pi\varepsilon_0)^2 d^4}.$$
- For a two-state fluctuator jumping between $\mu_0$ and $\mu_0 + \Delta\mu$ with energy asymmetry $\Delta$ and total relaxation rate $T_1^{-1} = k_+ + k_-$:
  $$S_\mu^{(2)}(\omega) = \frac{(\Delta\mu)^2}{2}\operatorname{sech}^2\!\left(\frac{\Delta}{2 k_B T}\right)\frac{T_1}{1 + (\omega T_1)^2} \implies S_{E,\perp}^{(1)}(\omega) = \frac{3\pi}{4}\frac{\sigma_d}{(4\pi\varepsilon_0)^2 d^4}\left\langle (\Delta\mu_{\text{eff}})^2 \operatorname{sech}^2\!\left(\frac{\Delta}{2 k_B T}\right)\frac{T_1}{1+(\omega T_1)^2}\right\rangle.$$
  (For a symmetric bipolar dipole $-\mu \leftrightarrow +\mu$ with $\Delta\mu = 2\mu$, the coefficient multiplies by $4$ to $3\pi$.)
- **Literature convention audit (verified verbatim from opened TeX sources):**
  - Ray et al. (2019, arXiv:1810.10199) Eq. (1) writes $\dot{\hat{n}} = \frac{q^2}{2 m_I \hbar \omega_t} S_E(\omega_t)$ (the two-sided prefactor), while Eq. (2) writes the **one-sided** prefactor $\frac{3\pi}{2}$ paired with two-sided $S_\mu(\omega)$—a factor-of-2 discrepancy subsequently restored to $4 m_I$ in Foulon et al. (2022, arXiv:2107.01177) Eq. (1).
  - Ray et al. (2019) Eq. (3) and Foulon et al. (2022) Eq. (3) write $\frac{\pi \sigma S_\mu}{(4\pi\varepsilon_0)^2 d^4}$ for in-plane fluctuations, whereas our exact tensor gives $\frac{3\pi}{4}$ for $S_{E,\perp}^{(1)}$ from isotropic in-plane total $S_{\mu,\parallel}^{(2)}$ (or $\frac{3\pi}{4}$ for $S_{E,\parallel}^{(1)}$ from normal $S_{\mu_z}^{(2)}$, and $\frac{3\pi}{2}$ if $S_{\mu_x} = S_{\mu_y} = S_\mu$ are summed without the $1/2$).

---

## 3. Forensic Audit and Exact Deterministic Repair of `PC-2745/solve.py`

### 3.1 Six identified bugs and modeling omissions

| # | Location | Issue | Quantitative Impact |
|---|----------|-------|---------------------|
| 1 | Lines 30, 35, 40 | Unfactorized 2D disk MC (`N=65536`, `r_max=8d`) coupling spatial kernel $g(x) = (2-64x)^2/(1+64x)^5$ with sharp Lorentzian barrier draw | Exact spatial relative variance $\mathrm{Var}(g)/\mathbb{E}[g]^2 = 159.962$ ($\mathrm{SE}=4.94\%$); across all `264×33 = 8,712` shard points, $S_E d^4$ has mean rel. SD `0.1610` (RMS `0.2380`) and a **`212.07×` peak-to-trough spike** at $(T=100\,\text{K}, f_O=0.5, f=100\,\text{MHz})$. |
| 2 | Lines 37, 40 | One-way Arrhenius hopping time $\tau_{\text{Arr}} = \nu_0^{-1} e^{E_b/k_B T}$ used in place of two-state relaxation time $T_1 = (k_+ + k_-)^{-1} = \tau_{\text{Arr}}/2$; no $\operatorname{sech}^2(\Delta/2k_B T)$ asymmetry; image-dipole convention unstated | Low-frequency plateau inflated $2\times$, corner frequency halved ($2\times$); image-dipole factor is $4\times$ for free normal dipoles (must remain $1\times$ for DFT slab dipoles). |
| 3 | Line 31–32 | Silent undocumented `0.2 * frac` in `rng.binomial(6, 0.2*(j%11)*0.1, N)` and undocumented `+0.01 * n` eV barrier shift (`eb_mean = eb0 + 0.01*n`) | Under-samples oxygen neighbors by $5\times$ even at $f_O = 1$; uncalibrated `+0.01 eV` per neighbor moves barriers closer to $E^*(300\,\text{K}, 1\,\text{MHz}) = 0.3871\,\text{eV}$ and nearly doubles $S_E$ at $300\,\text{K}$. |
| 4 | Line 33 | Constructive scaling `mu = mu_0 * (1 + 0.12*n)` | Opposite in sign to classical Topping electrostatic depolarization of parallel normal dipoles on Au(111). |
| 5 | Lines 35, 40 | Only vertical component $E_z$ computed | Omits $E_x, E_y$ parallel components (exact ratio $S_{E,\parallel} = \frac{1}{2} S_{E,\perp}$). |
| 6 | Lines 32–33 | Narrow Gaussian barrier ($\sigma_b = 0.045\,\text{eV}$, uncalibrated $\bar{E}_b = 0.24, 0.31\,\text{eV}$), no experimental comparison | Collapses to white noise ($\alpha = 2.75\times 10^{-5}$) at $500\,\text{K}$ and $1\,\text{MHz}$, missing broadband $1/\omega$ behavior. |

*(Note: Fixed-order Gauss–Hermite quadrature with $n=96$ nodes was also tested during this repair and caught to suffer `5.8%` aliasing at $T=300\,\text{K}, \sigma_b=0.15\,\text{eV}$ because node spacing $\sim \pi/\sqrt{2n}$ approaches $k_B T/\sigma_b$; replacing it with resonance-aligned composite Simpson quadrature over $u = \ln(\omega T_1)$ eliminates aliasing completely.)*

### 3.2 Legacy archive verification and repaired scaling

- Across `116` well-sampled points ($T \ge 200\,\text{K}, S d^4 > 10^{-33}$), the 6-shard MC mean matches our exact deterministic legacy kernel to mean relative error **`3.12%`** (max `16.56%`).
- At the worst spike (`j=5, T=100 K, f_O=0.5, f=100 MHz`), exact $S d^4 = 6.0730\times 10^{-36}\,\text{V}^2\text{m}^2\text{Hz}^{-1}$, while the 6 shards range from `2.9971e-37` (`0.049×` exact) to `6.3560e-35` (`10.47×` exact) — a **`212.07×`** artifact from rare-event tail sampling.
- In our repaired deterministic solver (`submission/solve_repaired.py`, with the undocumented legacy `+0.01 * n` eV barrier shift **removed** by defaulting `barrier_shift_per_nn_eV = 0.0`, retained only in `_legacy_exact_kernel` for exact archive replay), $S_E d^4$ at $(T=300\,\text{K}, f_O=0.5, f=1\,\text{MHz})$ is constant at `2.353214190578135e-30` across $d \in \{10, 20, 40, 80, 160, 320\}\,\mu\text{m}$ (max spread `< 1e-13`), with exact $R_p = 2.00000000000000$.
- Comparing `corrected_fO` ($T_1 = \tau_{\text{Arr}}/2$, $p_n = f_O$ replacing `0.2*frac`, `+0.01*n` eV barrier shift removed, no image; retaining legacy `1 + 0.12*n` dipole scaling solely for incremental comparison with archived `solve.py`) to exact legacy at $d = 40\,\mu\text{m}, f_O = 0.5, f = 1\,\text{MHz}$: ratios are `3.071` ($100\,\text{K}$), `2.225` ($200\,\text{K}$), `0.990` ($300\,\text{K}$), `0.647` ($400\,\text{K}$), and `0.671` ($500\,\text{K}$). (At $100\,\text{K}$, $E^* = 0.129\,\text{eV} < 0.24\,\text{eV}$, so removing `+0.01*n` moves barriers closer to resonance and raises $S_E$; at $300\text{–}500\,\text{K}$, $E^* > 0.31\,\text{eV}$, so removing it lowers $S_E$.)
- Explicit ablation at $d = 40\,\mu\text{m}, T = 300\,\text{K}, f_O = 0.5, f = 1\,\text{MHz}$ (`repaired_d40_ablation_T300_f1MHz` in `submission/results.json`; all repaired rows use `barrier_shift_per_nn_eV = 0.0`):
  - Legacy exact (with `0.2*frac`, `+0.12*n`, `+0.01*n`, $\tau_{\text{Arr}}$): `9.283e-13` $\text{V}^2\text{m}^{-2}\text{Hz}^{-1}$.
  - `corrected_fO` (retains `+0.12*n`, no `+0.01*n`): `9.192e-13` (no image), `3.677e-12` ($4\times$ ion-height image).
  - Bare `(0.18, 0.07) D` (`topping_only`, no `+0.12*n`, no `+0.01*n`): `4.912e-13` (no image), `1.965e-12` ($4\times$ ion-height image).
  - Finite-height $z_a = 2.0\,\text{\AA}$ Topping at $\sigma = 2\times 10^{18}\,\text{m}^{-2}$ (`topping_only`, no `+0.12*n`, no `+0.01*n`, strictly independent of $n$): `4.759e-13` (no image), **`1.904e-12`** ($4\times$ ion-height image, valid since $d \gg z_a$).
- *(Revision 2 note: Revision 1 inadvertently retained legacy `eb_mean = eb0 + 0.01 * n` inside `repaired_exact_spectrum`, yielding `1.673e-12` (no image) and `3.334e-12` (Topping + $4\times$ image) and ratios `0.596, 1.246, 1.802, 1.736, 1.488`. Those values are superseded here and recorded only as `rev1_shift_0p01eV_*` sensitivity fields in `submission/results.json`. Also note that in a submonolayer ($\theta < 1$), `6 * f_O` in `corrected_fO` overcounts occupied O neighbors relative to `6 * theta * f_O`, whereas `topping_only` with `barrier_shift_per_nn_eV = 0.0` is completely independent of $n$.)*

---

## 4. Theorem 2: Au(111) Multi-Species Topping Depolarization and Canonical Lattice-Gas MC

### 4.1 Exact 2D dipole lattice sums (corrected finite-height image field)

For a vertical dipole $+\mu_j \hat{\mathbf{z}}$ at height $z_a$ above an ideal conductor at $z = 0$, its image $+\mu_j \hat{\mathbf{z}}$ sits at $-z_a$ (vertical displacement $\Delta z = 2 z_a$ relative to another adsorbate at $(r, z_a)$). Its normal electric field is:
$$E_z^{\text{img}}(r, z_a) = -\frac{\mu_j}{4\pi\varepsilon_0} \frac{r^2 - 8 z_a^2}{(r^2 + 4 z_a^2)^{5/2}},$$
which approaches the direct field $-\mu_j/(4\pi\varepsilon_0 r^3)$ for $r \gg 2 z_a$ but **reverses sign** (enhancing rather than depolarizing) for $r < 2\sqrt{2}\, z_a$. Excluding the $\mathbf{R} = 0$ self-image term (absorbed into isolated $\mu_0, \alpha$), the total mutual lattice sum is $S_3^{\text{eff}}(z_a/a) = \sum_{\mathbf{R}\neq 0}\left[r^{-3} + (r^2 - 8 z_a^2)(r^2 + 4 z_a^2)^{-5/2}\right]$. Using a circular cutoff ($R_{\text{cut}} = 218a$) plus exact continuum tails $2\pi/(A_{\text{cell}} R_{\text{cut}})$ (direct) and $2\pi R_{\text{cut}}^2 / [A_{\text{cell}}(R_{\text{cut}}^2 + 4 z_a^2)^{3/2}]$ (image; note $\int_0^\infty r(r^2 - 8 z_a^2)(r^2 + 4 z_a^2)^{-5/2}\,dr = 0$ identically):
- **Square lattice (no image):** $S_3^{\text{sq}} = \kappa_{\text{sq}} = 9.03362$ (Topping 1927 classic value: `9.0336`).
- **Triangular Au(111) lattice ($a = 2.8838\,\text{\AA}$, $\sigma_{\text{ML}} = 1.3885\times 10^{19}\,\text{m}^{-2}$):** $S_3^{\text{tri}} = \sum_{\mathbf{R}\neq 0} (a/|\mathbf{R}|)^3 = 11.03418$, and area-normalized constant $\kappa_{\text{tri}} = S_3^{\text{tri}}(\sqrt{3}/2)^{3/2} = 8.89275$.
- **Finite-height image correction ($z_a = 2.0\,\text{\AA}$, $z_a/a = 0.6935$):** The image sum alone is $S_3^{\text{img}} = +0.73598$, giving $S_3^{\text{eff}} = 11.77016$ and $\kappa_{\text{tri}}^{\text{eff}}(2\,\text{\AA}) = 9.48589$ (**`1.0667×`** the direct sum, rather than the $z_a \to 0$ asymptotic factor $2\times$). At the nearest-neighbor distance $r = a$, the effective pair factor $1 + (1 - 8(z_a/a)^2)/(1 + 4(z_a/a)^2)^{5/2}$ is **`0.80519`** (softened below the direct value `1.0` because $a < 2\sqrt{2}\,z_a = 5.66\,\text{\AA}$).

*(Revision note: The initial version of this section erroneously used the scalar $(r^2 + 4 z_a^2)^{-3/2}$ kernel instead of $(r^2 - 8 z_a^2)(r^2 + 4 z_a^2)^{-5/2}$, overstating $\kappa_{\text{tri}}^{\text{eff}}$ as `12.80733` (`1.440×`). All downstream values below have been recomputed with the corrected kernel.)*

### 4.2 Coupled binary Topping matrix and revised high-coverage behavior

For a binary mixture with fractions $(f_O, 1-f_O)$, bare normal dipoles $(\mu_{0,O}, \mu_{0,C})$, and polarizability volumes $(\alpha_{V,O}, \alpha_{V,C})$ (in $\text{\AA}^3$), the virtual-crystal self-consistent equations $(I + K(\sigma) A)\boldsymbol{\mu}_{\text{eff}} = \boldsymbol{\mu}_0$ admit the exact closed-form solution:
$$\bar{\mu}_{\text{eff}} = \frac{f_O \mu_{0,O} + (1-f_O)\mu_{0,C}}{1 + g \bar{\alpha}_V}, \qquad \mu_{i,\text{eff}} = \mu_{0,i} - g \alpha_{V,i} \bar{\mu}_{\text{eff}}, \qquad g = \kappa_{\text{tri}}^{\text{eff}}(z_a)\,\sigma^{3/2}\times 10^{-30}.$$
Using the **corrected finite-height sum** $\kappa_{\text{tri}}^{\text{eff}}(2.0\,\text{\AA}) = 9.48589$ (with `image_factor = 1.0`, avoiding double-counting and avoiding the inconsistent $z_a \to 0$ factor of `2`) for illustrative parameters $(\mu_{0,O}, \alpha_{V,O}) = (0.18\,\text{D}, 0.80\,\text{\AA}^3)$ and $(\mu_{0,C}, \alpha_{V,C}) = (0.07\,\text{D}, 1.95\,\text{\AA}^3)$ at $f_O = 0.5$:

| $\theta$ [ML] | $\mu_{O,\text{eff}}$ [D] | $\mu_{C,\text{eff}}$ [D] | $\bar{\mu}_{\text{eff}}$ [D] | $\bar{\mu}_{\text{eff}}/\bar{\mu}_0$ |
|---------------|--------------------------|--------------------------|------------------------------|----------------------------------------|
| `0.050` | `0.1795` | `+0.0687` | `0.1241` | `0.993` |
| `0.144` ($\sigma = 2\times 10^{18}\,\text{m}^{-2}$) | `0.1774` | `+0.0637` | `0.1206` | `0.964` |
| `0.250` | `0.1743` | `+0.0562` | `0.1153` | `0.922` |
| `0.500` | `0.1660` | `+0.0359` | `0.1009` | `0.807` |
| `0.750` | `0.1578` | `+0.0160` | `0.0869` | `0.695` |
| `1.000` | `0.1507` | `-0.0014` | `0.0746` | `0.597` |

Matrix residuals are $\le 1.4\times 10^{-17}$. The exact zero crossing shifts from $\theta_0 = 0.6431\,\text{ML}$ (unphysical $z_a \to 0$ point-plane asymptote, $\kappa_{\text{eff}} = 2\kappa_{\text{tri}} = 17.7855$, $\mu_{C,\text{eff}}(1\,\text{ML}) = -0.0290\,\text{D}$) to **$\theta_0 = 0.9779\,\text{ML}$** (where $\mu_{C,\text{eff}}(0.75\,\text{ML}) = +0.0160\,\text{D}$ and $\mu_{C,\text{eff}}(1.00\,\text{ML}) = -0.0014\,\text{D}$).

**Withdrawal/revision of sign-reversal claim:** The earlier claim of a pronounced submonolayer sign reversal at $0.75\,\text{ML}$ (`-0.0100 D` to `-0.0290 D`) is **withdrawn**, as it resulted from using the $z_a \to 0$ factor of `2`. At realistic height $z_a = 2.0\,\text{\AA}$, mutual depolarization strongly suppresses $\mu_{C,\text{eff}}$ (by `98%` at `1.0 ML`), but the marginal crossing at `0.978 ML` lies within height and point-dipole uncertainty: varying $z_a$ from `0.0` to `3.0 Å` at `1.0 ML` gives $\mu_{C,\text{eff}}(1\,\text{ML}) = -0.0290$ ($0.0\,\text{\AA}$), $-0.0227$ ($0.5\,\text{\AA}$), $-0.0115$ ($1.0\,\text{\AA}$), $-0.0045$ ($1.5\,\text{\AA}$), $-0.0014$ ($2.0\,\text{\AA}$), $-0.00013$ ($2.5\,\text{\AA}$), and $+0.00047\,\text{D}$ ($3.0\,\text{\AA}$, no crossing below `1.0 ML`). Note also that at the *ion* position ($d = 40\,\mu\text{m} \gg z_a$), the $4\times$ image enhancement still holds strictly even though lateral depolarization at $r \sim a$ uses the finite-height factor `1.067×`.

### 4.3 Canonical Kawasaki-exchange Metropolis MC on Au(111) (finite-height interaction, 8 seeds)

On a periodic $12\times 12$ triangular lattice ($N_{\text{occ}} = 43$, $\theta = 0.2986$, $f_O = 0.5116$, $T = 300\,\text{K}$, `600` eq. + `1200` prod. sweeps across **8 independent seeds** `2745–2752`), we replace the far-field $2\mu_i\mu_j/r^3$ interaction with the exact minimum-image finite-height interaction at $z_a = 2.0\,\text{\AA}$:
$$U_{ij}(r_{ij}) = \frac{\mu_i\mu_j}{4\pi\varepsilon_0}\left[\frac{1}{r_{ij}^3} + \frac{r_{ij}^2 - 8 z_a^2}{(r_{ij}^2 + 4 z_a^2)^{5/2}}\right] + J_{CO}\,\delta_{\langle ij\rangle}\delta_{s_i\neq s_j}.$$
At $r = a = 2.8838\,\text{\AA}$, the unit-dipole scale $\frac{\text{D}^2}{4\pi\varepsilon_0 a^3} = 26.025\,\text{meV}$ multiplies the finite-height nearest-neighbor factor **`0.80519`** (giving `20.955 meV` for `1 D–1 D`, vs. `52.050 meV` erroneously obtained from $2/r^3$). Periodic $3\times 3$-supercell vs. minimum-image spreads at $L=12$ are at most `0.185 meV` for `1 D–1 D` (`0.7%` of $k_B T = 25.85\,\text{meV}$). With reciprocal basis $\mathbf{b}_1 = \frac{2\pi}{L}(1, -1/\sqrt{3})$ and $\mathbf{b}_2 = \frac{2\pi}{L}(0, 2/\sqrt{3})$, $S(q_{\min})$ and $S_{\text{dip}}(q_{\min})$ are averaged over the 3 independent shortest wavevectors **`(1, 0)`, `(0, 1)`, and `(1, 1)`** (all with exact norm $q_{\min} = \frac{4\pi}{L\sqrt{3}}$, covering the full 6-vector star by $S(-\mathbf{q}) = S(\mathbf{q})$). Uncertainties below are sample SD across the 8 seeds (`SEM = SD / sqrt(8)` in `submission/results.json`).

| Case | $S(q_{\min})/(1-\theta)$ | $S_{\text{dip}}(q_{\min})$ | $\langle n_{\text{nn}}\rangle$ | $f_{OC}$ | $\sigma(E_{\text{site}})$ [meV] | Accept |
|------|--------------------------|----------------------------|--------------------------------|----------|----------------------------------|--------|
| Non-interacting | `0.997 ± 0.035` | `0.733 ± 0.021` | `1.760 ± 0.012` | `0.510 ± 0.003` | `0.000` | `1.000` |
| Dipolar (`0.5/0.25 D`, $J_{CO}=0$) | `0.843 ± 0.027` | `0.598 ± 0.015` | `1.672 ± 0.012` | `0.515 ± 0.006` | `4.62 ± 0.06` | `0.931` |
| Dipolar (`1.0/0.5 D`, $J_{CO}=0$, control) | `0.596 ± 0.015` | `0.399 ± 0.010` | `1.484 ± 0.007` | `0.532 ± 0.006` | `15.72 ± 0.14` | `0.761` |
| Dipolar (`1.0/0.5 D`, $J_{CO}=-20\,\text{meV}$) | `0.856 ± 0.033` | `0.532 ± 0.021` | `1.785 ± 0.013` | `0.672 ± 0.003` | `17.23 ± 0.17` | `0.688` |

*(Revision notes: The initial single-seed $2\mu_i\mu_j/r^3$ values `0.738` and `0.529` and quoted `26–47%` suppression were withdrawn in Revision 1. Revision 2 corrects the third wavevector in the $S(q_{\min})$ average from `(1, -1)`—which had length $\sqrt{3}\,q_{\min}$—to `(1, 1)`, replacing Revision 1's `0.869 / 0.639 / 0.908` density and `0.619 / 0.433 / 0.576` dipole-weighted values; real-space observables $\langle n_{\text{nn}}\rangle$, $f_{OC}$, $\sigma(E_{\text{site}})$, and acceptance rates are bit-for-bit unchanged.)* With the corrected finite-height interaction and exact first-star wavevectors:
- **Pure dipolar repulsion** ($J_{CO} = 0$) suppresses long-wavelength density fluctuations monotonically: **`15.4%`** (`0.843 ± 0.027`, SEM `0.009`; $S_{\text{dip}} = 0.598 \pm 0.015$, `18.3%` below `0.733`) at `0.5/0.25 D` and **`40.2%`** (`0.596 ± 0.015`, SEM `0.005`; $S_{\text{dip}} = 0.399 \pm 0.010$, `45.5%` below `0.733`) at `1.0/0.5 D` relative to the non-interacting mean `0.997 ± 0.035` (SEM `0.012`).
- **Competing chemical attraction** ($1.0/0.5\,\text{D}, J_{CO}=-20\,\text{meV}$): because softening the nearest-neighbor repulsion from `52.1` to `21.0 meV` (`1 D–1 D`; `10.5 meV` for `1 D–0.5 D`) makes $J_{CO}=-20\,\text{meV}$ strong enough to compete with and locally overcome dipolar repulsion, $\langle n_{\text{nn}}\rangle$ rises slightly *above* random (`1.785 ± 0.013` vs. `1.760 ± 0.012`), heteropair ordering reaches `f_OC = 0.672 ± 0.003`, and long-wavelength density suppression drops to **`14.2%`** (`0.856 ± 0.033`, SEM `0.012`). Meanwhile, dipole-weighted fluctuations remain suppressed ($S_{\text{dip}} = 0.532 \pm 0.021$, SEM `0.007`, **`27.3%`** below `0.733 ± 0.021`) because local O–C pairing reduces dipole contrast. Local-environment interaction spreads are `4.62–15.72 meV` (pure dipolar) and `17.23 meV` (with $J_{CO}=-20\,\text{meV}$).

---

## 5. Theorems 3 & 4: Dutta–Horn Bounds and Finite-Correlation Patch Crossover

### 5.1 Dutta–Horn integral and Gaussian-barrier width bound

For thermally activated relaxation times $T_1(E) = T_{1,0} e^{E/(k_B T)}$ with $T_{1,0} = \tau_0/2 = 5\times 10^{-14}\,\text{s}$:
$$\int_0^\infty \frac{T_1(E)}{1+(\omega T_1(E))^2}\,dE = \frac{k_B T}{\omega}\left[\frac{\pi}{2} - \arctan(\omega T_{1,0})\right]$$
(verified to relative error `4.10e-15`), yielding the Dutta–Horn one-sided spectrum for a slowly varying barrier density $P(E)$:
$$S_{E,\perp}^{(1)}(\omega, T) \simeq \frac{3\pi^2}{8}\frac{\sigma_d k_B T}{(4\pi\varepsilon_0)^2 d^4 \omega}\langle(\Delta\mu_{\text{eff}})^2\rangle_{E^*} P(E^*), \qquad E^*(\omega, T) = -k_B T \ln(\omega T_{1,0}).$$
At $f = 1\,\text{MHz}$, $E^* = 0.3871\,\text{eV}$ ($300\,\text{K}$) and $0.6452\,\text{eV}$ ($500\,\text{K}$)—matching the $0.35\text{–}0.65\,\text{eV}$ energy band inferred by Noel et al. (2019, arXiv:1809.05624).

For a Gaussian barrier distribution $N(\bar{E}_b, \sigma_b^2)$ with $\sigma_b \gg k_B T$, the frequency exponent satisfies $\alpha(\omega, T) \simeq 1 + \frac{\bar{E}_b - E^*}{\sigma_b^2} k_B T$, so across $[f_1, f_2]$ the sweep is $\Delta\alpha \simeq \frac{(k_B T)^2}{\sigma_b^2}\ln(f_2/f_1)$, giving the minimum-width criterion:
$$\sigma_b^{\min} = k_B T \sqrt{\frac{\ln(f_2/f_1)}{\Delta\alpha}}.$$
Over $[0.1, 10]\,\text{MHz}$ with $\Delta\alpha \le 0.4$: $\sigma_b^{\min} = 0.0877\,\text{eV}$ ($300\,\text{K}$) and $0.1462\,\text{eV}$ ($500\,\text{K}$).
- With `solve.py`'s $\sigma_b = 0.045\,\text{eV}$, $\bar{E}_b = 0.31\,\text{eV}$: at $300\,\text{K}$, $\alpha = 0.4170$ (DH relation `0.4316`); at $500\,\text{K}$, $\alpha = 2.75\times 10^{-5}$ (complete white-noise collapse; linear saddle approximation breaks down because $|E^* - \bar{E}_b| = 7.45\sigma_b$).
- In the asymptotic broad regime ($\sigma_b = 0.150\,\text{eV}, \bar{E}_b = 0.42\,\text{eV}, T = 300\,\text{K}$): $\alpha_{\text{exact}} = 1.0354$, $\alpha_{\text{DH}} = 1.0313$, $\alpha_{\text{saddle}} = 1.0378$ (agreement within `0.004`).

### 5.2 Exponential-correlation crossover from dipoles ($\beta=4$) to patches ($\beta=1$)

For isotropic exponentially correlated surface potential fluctuations $C(r) = V_0^2 e^{-r/\zeta}$ (Dubessy 2009; An et al. 2019), setting $\xi = \zeta/(2d)$:
$$S_{E,\perp}(d,\zeta) = \frac{3 V_0^2 \zeta^2}{8 d^4} F(\xi), \qquad F(\xi) = \frac{1}{6}\int_0^\infty \frac{t^3 e^{-t}}{(1 + \xi^2 t^2)^{3/2}}\,dt, \qquad \beta(d/\zeta) = 4 - \frac{3\xi^2 G(\xi)}{F(\xi)},$$
with $S_{E,\parallel} = \frac{1}{2} S_{E,\perp}$ for **all** $d/\zeta$. Evaluated values: $\beta(0.05) = 1.159$, $\beta(0.25) = 1.580$, $\beta(0.5) = 1.937$, $\beta(1.0) = 2.422$, $\beta(2.0) = 2.986$, $\beta(5.0) = 3.622$, $\beta(10.0) = 3.872$, $\beta(50.0) = 3.994$. This smoothly connects microscopic dipole traps ($\beta \approx 4$: Sedlacek 2018, Boldin 2018, McKay 2021) to An et al. (2019)'s $\beta = 2.6$ ($\zeta \approx 106\,\mu\text{m}$ over $d = 50\text{–}300\,\mu\text{m}$).

---

## 6. Literature Comparison, Residence-Time Filter, and Active-Fluctuator Inversion

All numbers below come verbatim from public arXiv TeX sources opened during this audit (`submission/data/literature_inputs.json`).

### 6.1 vdW-DFT residence-time window (Ray et al. 2019, arXiv:1810.10199) and dipole jumps (Foulon et al. 2022, arXiv:2107.01177)

| Species on Au(111) | $\tau_{\text{res}}$ (100 K) | $\tau_{\text{res}}$ (200 K) | $\tau_{\text{res}}$ (295 K) | $\omega_{1\text{MHz}}\tau_{\text{res}}$ (295 K) | $\tau_{\text{res}}$ (400 K) | $\tau_{\text{res}}$ (500 K) |
|--------------------|-----------------------------|-----------------------------|-----------------------------|---------------------------------------------------|-----------------------------|-----------------------------|
| CH$_4$ | `1.1e-4 s` | `7.5e-9 s` | `3.4e-10 s` | `2.14e-3` (desorbs) | `6.2e-11 s` | `2.4e-11 s` |
| C$_2$H$_2$ | `5.3e4 s` | `1.8e-4 s` | `3.4e-7 s` | `2.14` (edge of MHz) | `1.1e-8 s` | `1.5e-9 s` |
| CO | `4.5e9 s` | `2.9e-2 s` | `7.2e-6 s` | `45.2` (intermediate) | `7.4e-8 s` | `5.6e-9 s` |
| C$_6$H$_6$ | `7.0e27 s` | `5.8e7 s` | `2.0e1 s` | `1.26e8` (persistent) | `5.3e-3 s` | `5.2e-5 s` |

From Foulon et al. (2022, Table `tab:tlf_transition_magnitudes`, $1\,e\text{\AA} = 4.803205\,\text{D}$): collective CH$_4$/Au(111) surface motions give `< 0.024 D`, layer-2 pushing gives `0.014–0.048 D`, surface shifts `< 0.014 D`, and supermonolayer layer exchanges give **`0.183–0.231 D`**—right in the magnitude scale of `solve.py`'s `0.18 D` oxygen dipole jump.

### 6.2 Trapped-ion experimental benchmarks and active-fluctuator inversion

| Experiment (Electrode, Ion) | Raw Measurement | $S_E$ Raw [$\text{V}^2\text{m}^{-2}\text{Hz}^{-1}$] | $S_E$ @ $40\,\mu\text{m}, 1\,\text{MHz}$ | Req. $\sigma_{\text{act}}(\Delta\mu_{\text{eff}})^2$ [$\text{m}^{-2}\text{D}^2$] | Au(111) ML @ `0.18 D` |
|-----------------------------|-----------------|-------------------------------------------------------|-------------------------------------------|--------------------------------------------------------------------------------|-----------------------|
| Boldin 2018 (Au, $^{172}$Yb$^+$) | $P=0.0287\,\text{K/s}$, $134\,\mu\text{m}$, $290\,\text{kHz}$, $\beta=3.79, \alpha=1.13$ | `1.763e-11` (paper: `1.78e-11`) | `4.253e-10` | `3.113e18` | `6.92 ML` |
| McKay 2021 Au meander (Au, $^{25}$Mg$^+$) | $\dot{\bar{n}}=500\,\text{s}^{-1}$, $59\,\mu\text{m}$, $4.7\,\text{MHz}$ | `1.007e-11` | `2.240e-10` ($d^{-4}, f^{-1}$) | `1.083e18` | `2.41 ML` |
| McKay 2021 trap baseline (Au, $^{25}$Mg$^+$) | $\dot{\bar{n}}=39\,\text{s}^{-1}$, $59\,\mu\text{m}$, $4.7\,\text{MHz}$ | `7.852e-13` (paper: `7e-13`) | `1.747e-11` ($d^{-4}, f^{-1}$) | `8.447e16` | `0.19 ML` |
| Daniilidis 2014 pre-clean (Al/Cu, $^{40}$Ca$^+$) | $\dot{\bar{n}}=200\,\text{s}^{-1}$, $100\,\mu\text{m}$, $852\,\text{kHz}$, $\alpha=1.27$ | `1.168e-12` | `3.721e-11` ($d^{-4}$) | `1.879e17` | `0.42 ML` |
| Daniilidis 2014 post-clean (Al/Cu, $^{40}$Ca$^+$) | $\dot{\bar{n}}=3.8\,\text{s}^{-1}$, $100\,\mu\text{m}$, $580\,\text{kHz}$, $\alpha=0.95$ | `1.510e-14` | `3.516e-13` ($d^{-4}$) | `1.654e15` | `0.0037 ML` |

*Forensic literature notes:*
1. **Boldin et al. (2018) internal conversion note:** $P = 0.0287\,\text{K/s}$ converts to $S_E = 4 m k_B P/e^2 = 1.763\times 10^{-11}\,\text{V}^2\text{m}^{-2}\text{Hz}^{-1}$ (matching their reported `1.78e-11` within `1.0%`), whereas $\Gamma = P k_B / (h f) = 2.062\,\text{quanta/ms}$, a **`1.503×` discrepancy** relative to their text value `3.1 quanta/ms`.
2. **Non-monotonicity with elemental C/O coverage (Daniilidis et al. 2014):** Between post-cleaning stage B (2 days) and stage C (40 days), Auger carbon rose `2–3×` and oxygen rose `4–10×` on both calibration scales (`C: 0.01→0.03` or `0.1→0.3 ML`; `O: 0.002→0.02` or `0.3→1.1 ML`) while $S_E$ remained unchanged within error—directly showing that elemental coverage alone does not uniquely predict $S_E$ without chemical state and barrier-distribution information.
3. **Physical implication of the inversion:** Untreated electroplated Au noise (Boldin 2018, McKay 2021) requires `2.4–6.9 ML` of active `0.18 D` dipole jumps per $k_B T$ window (equivalently `0.08–0.22 ML` of `1.0 D` jumps, or `0.60–1.73 ML` of `0.36 D` image-doubled jumps), explaining why `solve.py`'s toy parameters (`1.904e-12` $\text{V}^2\text{m}^{-2}\text{Hz}^{-1}$ at $40\,\mu\text{m}, 1\,\text{MHz}$ with finite-height Topping + $4\times$ ion-height image and neither `+0.12*n` nor `+0.01*n` legacy shifts) lie **`118–223×` below** untreated Au traps (`117.6×` below McKay 2021 meander, `223.4×` below Boldin 2018) yet sit near cleaned/low-noise traps.
4. **Additional verified literature constraints:** Sedlacek et al. (2018, Nb, $^{88}$Sr$^+$, $29\text{–}83\,\mu\text{m}$) confirms $\beta = 3.9(2)$ ($295\,\text{K}$) and $4.0(2)$ ($5\,\text{K}$) with $\sim 100\times$ cryogenic suppression; An et al. (2019, Ti/Al/Cu, $50\text{–}300\,\mu\text{m}$) confirms $S_{E,\perp}/S_{E,\parallel} \approx 2$ and $\beta = 2.6$ ($\zeta = 106\,\mu\text{m}$); Noel et al. (2019, Ti/Al/Cu, $300\text{–}530\,\text{K}$) observes $S \propto T^{1.8(1)}$ ($300\text{–}400\,\text{K}$) saturating near $500\,\text{K}$, matching $E_a \in [0.35, 0.65]\,\text{eV}$ and $\tau_0 \sim 10^{-13}\,\text{s}$.

---

## 7. Verified Bibliography

1. M. Brownnutt, M. Kumph, P. Rabl, and R. Blatt, *Ion-trap measurements of electric-field noise near surfaces*, Rev. Mod. Phys. **87**, 1419 (2015), DOI: `10.1103/RevModPhys.87.1419`, https://arxiv.org/abs/1409.6572
2. K. G. Ray, B. M. Rubenstein, W. Gu, and V. Lordi, *vdW-corrected density functional study of electric field noise heating in ion traps caused by electrode surface adsorbates*, New J. Phys. (2019), DOI: `10.1088/1367-2630/ab1875`, https://arxiv.org/abs/1810.10199
3. K. R. Brown, J. Chiaverini, J. Sage, and H. Häffner, *Materials Challenges for Trapped-Ion Quantum Computers*, Nat. Rev. Mater. (2021), https://arxiv.org/abs/2009.00568
4. B. L. Foulon, K. G. Ray, C.-E. Kim, Y. Liu, B. M. Rubenstein, and V. Lordi, *$1/\omega$ electric-field noise in surface ion traps from correlated adsorbate dynamics*, Phys. Rev. A **105**, 013107 (2022), DOI: `10.1103/physreva.105.013107`, https://arxiv.org/abs/2107.01177
5. A. Safavi-Naini, P. Rabl, P. F. Weck, and H. R. Sadeghpour, *Microscopic model of electric-field-noise heating in ion traps*, Phys. Rev. A **84**, 023412 (2011), DOI: `10.1103/PhysRevA.84.023412`
6. N. Daniilidis et al., *Probing surface electric field noise with a single ion*, https://arxiv.org/abs/1307.7194
7. D. A. Hite et al., *100-Fold Reduction of Electric-Field Noise in an Ion Trap Cleaned with In Situ Argon-Ion-Beam Bombardment*, Phys. Rev. Lett. **109**, 103001 (2012), DOI: `10.1103/PhysRevLett.109.103001`
8. J. A. Sedlacek et al., *Distance scaling of electric-field noise in a surface-electrode ion trap*, Phys. Rev. A **97**, 020302 (2018), DOI: `10.1103/PhysRevA.97.020302`, https://arxiv.org/abs/1712.00188
9. I. A. Boldin, A. Kraft, and C. Wunderlich, *Measuring anomalous heating in a planar ion trap with variable ion-surface separation*, Phys. Rev. Lett. **120**, 023201 (2018), DOI: `10.1103/PhysRevLett.120.023201`, https://arxiv.org/abs/1708.03147
10. C. Noel et al., *Electric-field noise from thermally-activated fluctuators in a surface ion trap*, Phys. Rev. A **99**, 063427 (2019), DOI: `10.1103/PhysRevA.99.063427`, https://arxiv.org/abs/1809.05624
11. D. An et al., *Distance scaling and polarization of electric-field noise in a surface ion trap*, Phys. Rev. A **100**, 063405 (2019), DOI: `10.1103/PhysRevA.100.063405`, https://arxiv.org/abs/1906.06489
12. K. S. McKay et al., *Measurement of electric-field noise from interchangeable samples with a trapped-ion sensor*, Phys. Rev. A **104**, 052610 (2021), DOI: `10.1103/PhysRevA.104.052610`, https://arxiv.org/abs/2102.00965
13. J. Topping, *On the mutual potential energy of a plane network of doublets*, Proc. R. Soc. A **114**, 67–72 (1927), DOI: `10.1098/rspa.1927.0025`
14. P. Dutta and P. M. Horn, *Low-frequency fluctuations in solids: $1/f$ noise*, Rev. Mod. Phys. **53**, 497–516 (1981), DOI: `10.1103/RevModPhys.53.497`
