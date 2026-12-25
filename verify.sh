#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

echo "=== [1/4] Deterministic solver + double-run byte-identical verify.py ==="
TMP1="$(mktemp)"
TMP2="$(mktemp)"
TMPDIR_T="$(mktemp -d)"
trap 'rm -f "$TMP1" "$TMP2"; rm -rf "$TMPDIR_T"' EXIT

python3 -B verify.py > "$TMP1"
python3 -B verify.py > "$TMP2"
cmp -s "$TMP1" "$TMP2"
cat "$TMP1"
echo "BYTE_IDENTICAL=PASS"

echo "=== [2/4] Adversarial tamper tests (15/15 must FAIL) ==="
run_tamper() {
  local name="$1"
  local pycode="$2"
  rm -rf "$TMPDIR_T/case"
  mkdir -p "$TMPDIR_T/case"
  cp -a README.md log.md verify.py submission "$TMPDIR_T/case/"
  python3 -B -c "$pycode" "$TMPDIR_T/case"
  if (cd "$TMPDIR_T/case" && python3 -B verify.py >/dev/null 2>&1); then
    echo "TAMPER_FAIL_UNCAUGHT=$name"
    exit 1
  else
    echo "TAMPER_CAUGHT=$name"
  fi
}

run_tamper "1_corrupt_Iz_inf" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["patch_integrals_inf"]["Iz_from_muz_over_pi"] *= 1.001; p.write_text(json.dumps(d))
'

run_tamper "2_corrupt_truncation_deficit" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["patch_integrals_R8d"]["truncation_deficit_perp"] = 0.0; p.write_text(json.dumps(d))
'

run_tamper "3_break_d4_scaling" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["repaired_d_sweep_T300_frac0p5_f1MHz"][3]["Sd4_perp_no_image"] *= 1.01; p.write_text(json.dumps(d))
'

run_tamper "4_corrupt_polarization_ratio" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["repaired_d_sweep_T300_frac0p5_f1MHz"][2]["S_par_no_image"] *= 1.05; p.write_text(json.dumps(d))
'

run_tamper "5_corrupt_topping_sum" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["topping_lattice_sums"]["triangular_Au111_no_image"]["S3_real"] = 9.03362; p.write_text(json.dumps(d))
'

run_tamper "6_fake_noninteracting_Sq" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["au111_lattice_gas_mc"]["interacting_dipolar_0p5_0p25D"]["S_qmin_norm_by_random"] = 1.05; p.write_text(json.dumps(d))
'

run_tamper "7_corrupt_dutta_horn_sigma_min" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["dutta_horn_300K"]["sigma_min_for_dalpha_le_0p4_eV"] *= 1.2; p.write_text(json.dumps(d))
'

run_tamper "8_corrupt_boldin_SE" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text()); d["experimental_benchmarks"]["boldin_2018_Au"]["SE_from_P_SI"] *= 1.5; p.write_text(json.dumps(d))
'

run_tamper "9_old_wrong_image_kernel_sum" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
d["topping_lattice_sums"]["triangular_Au111_za_2A_with_image"]["S3_with_image"] = 15.891421363037143
d["topping_lattice_sums"]["triangular_Au111_za_2A_with_image"]["kappa_area_with_image"] = 12.807332677993498
p.write_text(json.dumps(d))
'

run_tamper "10_old_za0_topping_at_0p75ML" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
for r in d["topping_binary_sweep_frac0p5"]:
    if abs(r["theta"] - 0.75) < 1e-9:
        r["mu_C_eff_D"] = -0.009966664057217842
p.write_text(json.dumps(d))
'

run_tamper "11_corrupt_mc_per_seed_mean" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
d["au111_lattice_gas_mc"]["interacting_dipolar_0p5_0p25D"]["S_qmin_norm_by_random"] -= 0.02
p.write_text(json.dumps(d))
'

run_tamper "12_old_nn_factor_2_in_mc" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
d["au111_lattice_gas_mc"]["interacting_dipolar_0p5_0p25D"]["nn_effective_factor"] = 2.0
p.write_text(json.dumps(d))
'

run_tamper "13_old_barrier_shift_0p01eV_repaired" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
for r in d["repaired_d_sweep_T300_frac0p5_f1MHz"]:
    if r["d_um"] == 40.0:
        r["S_perp_topping_image4x"] = 3.334234418739243e-12
p.write_text(json.dumps(d))
'

run_tamper "14_old_wrong_qvec_1_neg1" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
d["au111_lattice_gas_mc"]["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["q_min_miller"][2] = [1, -1]
p.write_text(json.dumps(d))
'

run_tamper "15_old_rev1_mc_Sq_jneg20" '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "submission/results.json"
d = json.loads(p.read_text())
d["au111_lattice_gas_mc"]["interacting_dipolar_1p0_0p5D_JCO_neg20meV"]["S_qmin_norm_by_random"] = 0.9084
p.write_text(json.dumps(d))
'

echo "=== [3/4] Bytecode hygiene ==="
PYC_COUNT="$(find . -name '*.pyc' -o -name '__pycache__' | wc -l | tr -d ' ')"
echo "PYC_COUNT=$PYC_COUNT"
test "$PYC_COUNT" -eq 0

echo "=== [4/4] Solver rerun byte-identity check ==="
cp submission/results.json "$TMPDIR_T/results_orig.json"
python3 -B submission/solve_repaired.py >/dev/null
cmp -s "$TMPDIR_T/results_orig.json" submission/results.json
echo "SOLVER_BYTE_IDENTICAL=PASS"
