# Goldens: the recorded answers of a released version

`goldens.npz` holds the output of 62 public functions of ppm_library on fixed inputs,
recorded from main at v1.5.0-4-gca8dae1 (commit ca8dae1) with the verify-by-oracle skill's `oracle.py capture`;
`manifest.json` records the commit, the library versions, the seed, the sha256 of every
output and the comparison rule each one is judged by. `tests/test_goldens.py` replays the
current code against them on every test run, so a change that moves a number users rely
on fails there with the first differing element located, whether or not any other test
noticed.

## Files

| File | What it is |
|---|---|
| `cases.py` | the inputs (built from `SEED` or from the two small committed files `testimages/synthetic_calibration_phantom.png` and `testimages/calibration.npz`) and one `case_<name>()` per output; `RULES` holds the comparison rule and its reason, `LABELS` names the elements of the short vectors |
| `compare.py` | the three comparison rules (exact, tolerance, angle on the circle); identical in ppm_library, polscope_library and microscope_imageprocessing, kept in sync by hand |
| `refresh.py` | the only way `goldens.npz` and `manifest.json` change; see below |
| `goldens.npz`, `manifest.json` | the recorded outputs and their record |

## Rules

Every output starts at `exact`. Integer, boolean and label outputs, masks, histogram counts
and I/O round trips stay exact: the same code on the same input gives the same bits, and a
difference is a change. A tolerance or an angle rule is a claim that the two versions may
differ by that much for a named cause, and `RULES` in `cases.py` carries the cause beside the
number. The causes used here, and how the bands were chosen:

| Functions | Rule | Cause |
|---|---|---|
| `TifWriterUtils.ppm_angle_difference`, `ppm_normalized_difference`, `ppm_normalized_difference_abs` (uint8 and 12-bit uint16), `ppm_angle_sum`, `subtraction_image`, `apply_brightness_correction`, the birefringence and sum tile round trips, `hue_shift` (with and without the median filter), `compute_hue_histogram`, `HistogramCalibration` peaks and `correct_hue_image`, every mask and count (`valid_mask`, `compute_ppm_positive_mask`, `combined_mask`, `filter_angles_by_range`, `rasterize_geojson_to_mask`, border zones and their distance map, TACS classes, `mask_diagnostics`), histogram counts, `compute_boundary_contour`, window centers and counts, `downsample_half`, `pyramid_downsamples`, `analyze_ppm` histogram and RGB rendering | exact | integer, boolean or label outputs, or float results of a fixed sequence of elementwise operations |
| every angle in degrees: `hue_to_angle` of the saved calibration, `compute_angles_from_rgb`, the circular mean of `analyze_region` and `analyze_ppm`, `analyze_perpendicularity`'s fiber angles, `compute_window_alignment`'s mean angle | angle, `period 180, atol 1e-9` | arctan2 and the trigonometric circular mean differ by a few ulps between libm builds; 0 and 180 are the same fiber |
| circular statistics and perpendicularity summaries (`compute_circular_statistics`, `compute_hue_shift_from_reference`, `compute_simple_perpendicularity`, `compute_tacs_scores` raw and smoothed scores, `compute_window_alignment` order parameter, `analyze_perpendicularity` summary) | tolerance `atol 1e-9, rtol 1e-12` (order parameter `1e-12, 1e-12`) | sin, cos, arctan2, sqrt, exp (Gaussian distance weights) and sums over the valid pixels |
| `HistogramCalibration.correction_curve` and `correct_histogram` | tolerance `atol 1e-15, rtol 1e-14` | `np.interp` between the detected peaks: numpy 2.2.6 (the Python 3.10 CI job) and numpy 2.3.5 differ by one ulp in 36 of 256 bins, 3.3e-16 at most; found by the first CI run (2026-11-26), where these were compared exactly and failed |
| `compute_contour_normals` | tolerance `atol 1e-12, rtol 1e-12` | unit normals: `np.gradient`, sqrt and one division |
| the radial calibration of the phantom (`RadialCalibrator.calibrate`: scalars, spoke hues, `lut_angle`, `angle_to_hue`) | tolerance `atol 1e-6 (deg) / 1e-9 (hue), rtol 1e-9`; spoke angles and `hue_to_angle` on the circle at `1e-6` deg | PCHIP, a least-squares line (LAPACK) and sub-pixel edge finding; the fit's own leave-one-spoke-out error on this phantom is 0.13 deg, so 1e-6 deg is far inside the method's precision and far outside any real change |

Measured on 2026-11-26 (WSL2, x86_64, Python 3.12.3, numpy 2.3.5, scipy 1.17.0): a second
run and a run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` reproduced every golden to the
bit, so the bands above allow for other machines and library versions. GitHub Actions on Python
3.10 to 3.12 (numpy 2.2.6 to 2.5.5, scipy 1.15.3 to 1.18.1) reproduced every golden except
the two `np.interp` outputs above, whose rule is the one measured band in this table; every
uint8 and uint16 image, including `hue_shift` and the normalized differences, came back bit
for bit. Run `pytest -s tests/test_goldens.py` to
print the largest difference every tolerance and angle case actually saw.

## When the replay fails

The current code gives a different answer than main at v1.5.0-4-gca8dae1 (commit ca8dae1) did. Decide which it is:

- **A bug.** Fix the code. The golden stays.
- **An intended change** (a new algorithm, a corrected formula, a changed default). Record it
  in the changelog or the issue that describes the new behavior, then refresh (below) with
  that entry as the reason.

Never widen a rule, drop a case or refresh the goldens to make the replay pass. A widened
tolerance needs a measured cause written into `RULES`; the skill's `weakened_asserts.py`
reports every widening in a push range, and the reason beside it is what makes it fine.

## Refreshing

```bash
python3 tests/goldens/refresh.py --reason "<version>: <what changed and where it is documented>"
```

`refresh.py` runs every case with `oracle.py capture` from
`~/.claude/skills/verify-by-oracle/scripts/oracle.py` (pass `--oracle` or set `ORACLE_PY`
for another location), packs the results and writes the reason, commit and versions into
`manifest.json`. It refuses a tree with uncommitted changes to tracked files, because a
golden has to name the commit it came from: commit the code change first, refresh, then
commit the goldens with the same reason in the commit message. A commit that touches
`goldens.npz` without saying why in its message is a finding, not a refresh.

`--rules-only` rewrites the rules in `manifest.json` from `cases.RULES` without touching
the arrays, for a change to a rule that is not a change to the code; it still takes a
`--reason`.

Adding a case: write `case_<name>()` and its rule, commit, run `refresh.py` with the reason
"new case <name>", and check in the diff that only the new array was added (the sha256 of
every other case in `manifest.json` is unchanged).
