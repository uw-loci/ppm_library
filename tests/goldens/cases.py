"""Golden cases for ppm_library (README.md in this folder).

Every ``case_<name>()`` builds its input from SEED or from the small committed files in
``testimages/`` (the sunburst phantom and the saved calibration), calls one public function
and returns one numpy array. RULES says how tests/test_goldens.py compares it with the
recorded golden and, when the rule is not exact, why. LABELS names the elements of the
short vectors.
"""

import functools
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage import color

import ppm_library
from ppm_library.analysis import region_analysis, surface_analysis, workflow
from ppm_library.calibration.histogram_correction import HistogramCalibration, compute_hue_histogram
from ppm_library.calibration.radial import RadialCalibrationResult, RadialCalibrator
from ppm_library.imaging.hue_correction import compute_hue_shift_from_reference, hue_shift
from ppm_library.imaging.writer import TifWriterUtils
from ppm_library.tools import recompute_biref

SEED = 20261126
LIBRARY_VERSION = ppm_library.__version__
RECORD_VERSIONS = ["numpy", "scipy", "skimage", "cv2", "tifffile", "PIL"]
REPO = Path(__file__).resolve().parents[2]
CALIBRATION_NPZ = REPO / "testimages" / "calibration.npz"
PHANTOM_PNG = REPO / "testimages" / "synthetic_calibration_phantom.png"
H, W = 48, 64

# --------------------------------------------------------------------------- inputs


def _rng(offset=0):
    return np.random.default_rng(SEED + offset)


def _texture(shape, offset=0, sigma=1.0):
    """Smooth random texture scaled to [0, 1]."""
    t = ndimage.gaussian_filter(_rng(offset).random(shape), sigma)
    return (t - t.min()) / (t.max() - t.min())


@functools.lru_cache(maxsize=None)
def calibration():
    return RadialCalibrationResult.load(CALIBRATION_NPZ)


@functools.lru_cache(maxsize=None)
def phantom_calibration():
    return RadialCalibrator(n_spokes=16).calibrate(PHANTOM_PNG)


def ppm_rgb_u8():
    """A PPM-like sum image: hue sweeps with x, with dark, clipped and gray patches planted."""
    yy, xx = np.mgrid[:H, :W]
    hue = (xx / W * 0.9 + 0.05 * np.sin(2 * np.pi * yy / H)) % 1.0
    sat = 0.55 + 0.35 * _texture((H, W), 1, 2.0)
    val = 0.5 + 0.45 * _texture((H, W), 2, 2.0)
    rgb = color.hsv2rgb(np.stack([hue, sat, val], axis=-1)) * 255 + _rng(3).normal(0, 2, (H, W, 3))
    rgb = np.clip(rgb, 0, 254)
    rgb[10:18, 5:13] *= 0.2  # dark, below min_rgb_intensity
    rgb[20:28, 30:38, 0] = 255  # clipped red channel
    rgb[40:44, :] = 150  # gray, below the saturation threshold
    return rgb.astype(np.uint8)


def biref_u16():
    return (_texture((H, W), 4, 2.5) * 500).astype(np.uint16)


def pos_neg_u8():
    pos = np.clip(
        np.stack([_texture((H, W), 10 + c, 1.5) for c in range(3)], -1) * 200 + 30, 0, 255
    )
    neg = np.clip(
        np.stack([_texture((H, W), 20 + c, 1.5) for c in range(3)], -1) * 180 + 40, 0, 255
    )
    return pos.astype(np.uint8), neg.astype(np.uint8)


def pos_neg_u16():
    pos, neg = pos_neg_u8()
    return (pos.astype(np.uint16) * 16 + 7), (neg.astype(np.uint16) * 16 + 3)


def boundary_mask():
    yy, xx = np.mgrid[:H, :W]
    return ((yy - 24.0) / 10.0) ** 2 + ((xx - 32.0) / 15.0) ** 2 <= 1.0


def fiber_field():
    """Fibers radial to the ellipse on the left half, tangential on the right; some pixels invalid."""
    yy, xx = np.mgrid[:H, :W]
    radial = np.degrees(np.arctan2(-(yy - 24.0), xx - 32.0)) % 180.0
    angles = np.where(xx < 32, radial, (radial + 90.0) % 180.0)
    angles = np.where(_texture((H, W), 5, 1.0) < 0.25, np.nan, angles)
    mask = ~np.isnan(angles) & (_texture((H, W), 6, 1.0) > 0.2)
    return angles, mask


def circular_histogram():
    """A 256-bin hue histogram with sixteen unequal peaks, as a sunburst produces."""
    bins = np.arange(256)
    hist = np.full(256, 20.0)
    for k in range(16):
        center = 8 + 16 * k
        hist += (300 + 150 * np.sin(k)) * np.exp(-0.5 * ((bins - center) / 3.0) ** 2)
    return hist


def histogram_calibration():
    return HistogramCalibration.from_circular_histogram(circular_histogram(), n_peaks=16)


# --------------------------------------------------------------------------- writer: birefringence and sum


def case_ppm_angle_difference_u8():
    return TifWriterUtils.ppm_angle_difference(*pos_neg_u8())


def case_ppm_angle_difference_u8_min_intensity():
    return TifWriterUtils.ppm_angle_difference(*pos_neg_u8(), min_intensity=200)


def case_ppm_normalized_difference_u8():
    return TifWriterUtils.ppm_normalized_difference(*pos_neg_u8())


def case_ppm_normalized_difference_abs_u8():
    return TifWriterUtils.ppm_normalized_difference_abs(*pos_neg_u8(), min_intensity=120)


def case_ppm_normalized_difference_abs_u16():
    return TifWriterUtils.ppm_normalized_difference_abs(
        *pos_neg_u16(), min_intensity=120, input_max=4095
    )


def case_ppm_angle_sum_u8():
    return TifWriterUtils.ppm_angle_sum(*pos_neg_u8())


def case_ppm_angle_sum_u16():
    return TifWriterUtils.ppm_angle_sum(*pos_neg_u16(), input_max=4095)


def case_subtraction_image_u8():
    return TifWriterUtils.subtraction_image(*pos_neg_u8())


def case_brightness_correction_u8():
    return TifWriterUtils.apply_brightness_correction(pos_neg_u8()[0], 1.3)


def case_birefringence_tile_roundtrip():
    pos, neg = pos_neg_u8()
    with tempfile.TemporaryDirectory() as folder:
        TifWriterUtils.create_birefringence_tile(
            pos, neg, Path(folder), "biref.tif", 0.5, min_intensity=120
        )
        return tifffile.imread(Path(folder) / "biref.tif")


def case_sum_tile_roundtrip():
    pos, neg = pos_neg_u8()
    with tempfile.TemporaryDirectory() as folder:
        TifWriterUtils.create_sum_tile(pos, neg, Path(folder), "sum.tif", 0.5)
        return tifffile.imread(Path(folder) / "sum.tif")


# --------------------------------------------------------------------------- hue correction


def case_hue_shift_u8():
    return hue_shift(ppm_rgb_u8(), 15.0)


def case_hue_shift_u8_no_median():
    return hue_shift(ppm_rgb_u8(), -40.0, apply_median_filter=False)


def case_hue_shift_from_reference():
    roi = np.zeros((H, W), dtype=bool)
    roi[4:12, 40:56] = True
    return np.asarray(
        compute_hue_shift_from_reference(ppm_rgb_u8(), 45.0, roi_mask=roi), dtype=np.float64
    )


def case_hue_histogram():
    return compute_hue_histogram(ppm_rgb_u8())


# --------------------------------------------------------------------------- histogram anisotropy calibration


def case_histogram_calibration_curve():
    return histogram_calibration().correction_curve


def case_histogram_calibration_peaks():
    cal = histogram_calibration()
    return np.concatenate(
        [[cal.phase_shift, cal.phase_direction], np.asarray(cal.peak_locations)]
    ).astype(np.int64)


def case_histogram_calibration_correct_histogram():
    measured = circular_histogram() * (1.0 + 0.3 * np.cos(np.arange(256) / 256 * 2 * np.pi))
    return histogram_calibration().correct_histogram(measured)


def case_histogram_calibration_correct_hue_image():
    hue_u8 = (_texture((H, W), 7, 1.0) * 255).astype(np.uint8)
    return histogram_calibration().correct_hue_image(hue_u8)


# --------------------------------------------------------------------------- radial calibration on the phantom


def case_radial_calibration_scalars():
    r = phantom_calibration()
    values = [
        r.slope,
        r.intercept,
        r.inv_slope,
        r.inv_intercept,
        r.r_squared,
        r.hue_offset,
        r.center[0],
        r.center[1],
        r.linear_rms_deg,
        r.lut_rms_deg,
        r.radius_inner_px,
        r.radius_outer_px,
    ]
    return np.asarray(values, dtype=np.float64)


def case_radial_calibration_spoke_angles():
    return np.asarray(phantom_calibration().angles, dtype=np.float64)


def case_radial_calibration_spoke_hues():
    return np.asarray(phantom_calibration().hue_values, dtype=np.float64)


def case_radial_calibration_lut_angle():
    return np.asarray(phantom_calibration().lut_angle, dtype=np.float64)


def case_radial_calibration_hue_to_angle():
    return np.asarray(
        phantom_calibration().hue_to_angle(np.linspace(0.0, 1.0, 181)), dtype=np.float64
    )


def case_radial_calibration_angle_to_hue():
    return np.asarray(
        phantom_calibration().angle_to_hue(np.linspace(0.0, 180.0, 37)), dtype=np.float64
    )


def case_saved_calibration_hue_to_angle():
    return np.asarray(calibration().hue_to_angle(np.linspace(0.0, 1.0, 181)), dtype=np.float64)


# --------------------------------------------------------------------------- region analysis


def case_angles_from_rgb():
    return region_analysis.compute_angles_from_rgb(ppm_rgb_u8(), calibration())["angles"]


def case_angles_from_rgb_valid_mask():
    return region_analysis.compute_angles_from_rgb(ppm_rgb_u8(), calibration())["valid_mask"]


def case_angles_from_rgb_counts():
    r = region_analysis.compute_angles_from_rgb(ppm_rgb_u8(), calibration())
    return np.asarray([r["n_valid"], r["n_clipped"], r["n_dark_excluded"]], dtype=np.int64)


def case_ppm_positive_mask():
    return region_analysis.compute_ppm_positive_mask(biref_u16(), 100)


def case_masked_angles_combined_mask():
    return region_analysis.compute_masked_angles(ppm_rgb_u8(), biref_u16(), calibration(), 100)[
        "combined_mask"
    ]


def _region():
    return region_analysis.analyze_region(
        ppm_rgb_u8(), calibration(), biref_array=biref_u16(), biref_threshold=100
    )


def case_region_histogram_counts():
    return np.asarray(_region()["histogram"]["counts"], dtype=np.int64)


def case_region_circular_mean():
    return np.asarray(_region()["stats"]["circular_mean"], dtype=np.float64)


def case_region_stats():
    s = _region()["stats"]
    values = [
        s["circular_std"],
        s["resultant_length"],
        s["n_pixels"],
        s["arithmetic_mean"],
        s["arithmetic_std"],
    ]
    return np.asarray(values, dtype=np.float64)


def _filtered():
    r = region_analysis.compute_angles_from_rgb(ppm_rgb_u8(), calibration())
    return region_analysis.filter_angles_by_range(r["angles"], r["valid_mask"], 30.0, 75.0)


def case_filter_angles_by_range():
    return _filtered()["range_mask"]


def case_filter_angles_by_range_counts():
    f = _filtered()
    return np.asarray([f["n_in_range"], f["n_valid"], f["fraction_in_range"]], dtype=np.float64)


# --------------------------------------------------------------------------- surface perpendicularity


def case_rasterize_geojson():
    outer = [[8, 6], [56, 6], [56, 40], [8, 40], [8, 6]]
    hole = [[20, 14], [40, 14], [40, 30], [20, 30], [20, 14]]
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [outer, hole]},
                "properties": {},
            }
        ],
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "region.geojson"
        path.write_text(json.dumps(geojson))
        return surface_analysis.rasterize_geojson_to_mask(path, W, H, fill_holes=False)


def _main_contour():
    contours = surface_analysis.compute_boundary_contour(boundary_mask())
    return max(contours, key=len)


def case_boundary_contour():
    return np.asarray(_main_contour(), dtype=np.float64)


def case_contour_normals():
    return np.asarray(
        surface_analysis.compute_contour_normals(_main_contour(), boundary_mask=boundary_mask()),
        dtype=np.float64,
    )


def _zone(mode="outside"):
    return surface_analysis.compute_border_zone_mask(boundary_mask(), 6, mode=mode)


def case_border_zone_outside():
    return _zone("outside")["zone_mask"]


def case_border_zone_inside():
    return _zone("inside")["zone_mask"]


def case_border_zone_distance():
    return _zone("outside")["dist_from_boundary"]


def _simple():
    angles, mask = fiber_field()
    zone = _zone()["zone_mask"]
    return surface_analysis.compute_simple_perpendicularity(angles, mask, boundary_mask(), zone)


def case_simple_perpendicularity_deviation():
    return _simple()["deviation_angles"]


def case_simple_perpendicularity_summary():
    s = _simple()
    three = s["histogram_3way"]
    values = [s["mean_deviation_deg"], s["std_deviation_deg"], s["n_valid_pixels"]] + [
        three[k] for k in sorted(three)
    ]
    return np.asarray(values, dtype=np.float64)


def _tacs():
    angles, mask = fiber_field()
    zone = _zone()["zone_mask"]
    contour = _main_contour()
    normals = surface_analysis.compute_contour_normals(contour, boundary_mask=boundary_mask())
    distance = ndimage.distance_transform_edt(~boundary_mask())
    return surface_analysis.compute_tacs_scores(
        angles, mask, boundary_mask(), contour, normals, zone, distance
    )


def case_tacs_scores_raw():
    return _tacs()["contour_scores_raw"]


def case_tacs_scores_smoothed():
    return _tacs()["contour_scores_smoothed"]


def case_tacs_class():
    return np.asarray(_tacs()["contour_tacs_class"], dtype=np.int64)


def case_tacs_summary():
    t = _tacs()
    return np.asarray(
        [t["pct_tacs2"], t["pct_tacs3"], t["n_tacs3_clusters"], t["contour_length_px"]],
        dtype=np.float64,
    )


def case_extended_tacs_class():
    return np.asarray(
        surface_analysis.compute_extended_tacs(_tacs())["extended_tacs_class"], dtype=np.int64
    )


def _perpendicularity():
    return surface_analysis.analyze_perpendicularity(
        ppm_rgb_u8(),
        calibration(),
        boundary_mask(),
        dilation_um=3.0,
        pixel_size_um=0.5,
        biref_array=biref_u16(),
        biref_threshold=100,
        extended_tacs=True,
    )


def case_analyze_perpendicularity_diagnostics():
    r = _perpendicularity()
    d = r["mask_diagnostics"]
    values = [d[k] for k in sorted(d)] + [r["n_contours"], r["dilation_px"], r["n_clipped_pixels"]]
    return np.asarray(values, dtype=np.int64)


def case_analyze_perpendicularity_summary():
    r = _perpendicularity()
    values = [r["contour_length_um"], r["simple"]["mean_deviation_deg"], r["pstacs"]["pct_tacs3"]]
    return np.asarray(values, dtype=np.float64)


def case_analyze_perpendicularity_fiber_angles():
    return _perpendicularity()["fiber_angles"]


def _windows():
    angles, mask = fiber_field()
    return surface_analysis.compute_window_alignment(angles, mask, window_px=8, stride_px=4)


def case_window_alignment_mean_angle():
    return _windows()["mean_angle_deg"]


def case_window_alignment_order_parameter():
    return _windows()["order_parameter"]


def case_window_alignment_counts():
    return np.asarray(_windows()["n_pixels"], dtype=np.int64)


def case_window_alignment_centers():
    return _windows()["centers_px"]


# --------------------------------------------------------------------------- recompute_biref helpers


def case_downsample_half():
    return recompute_biref.downsample_half(biref_u16() * 60, strip=16)


def case_pyramid_downsamples():
    return np.asarray(recompute_biref.pyramid_downsamples(9000, 7000, 512), dtype=np.int64)


# --------------------------------------------------------------------------- analyze_ppm end to end


def _analyze_ppm():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        tifffile.imwrite(folder / "ppm.tif", ppm_rgb_u8())
        mask = np.where(_texture((H, W), 8, 2.0) > 0.4, 255, 0).astype(np.uint8)
        tifffile.imwrite(folder / "mask.tif", mask)
        return workflow.analyze_ppm(
            CALIBRATION_NPZ, folder / "ppm.tif", folder / "mask.tif", threshold=128
        )


def case_analyze_ppm_histogram():
    return np.asarray(_analyze_ppm().histogram_counts, dtype=np.int64)


def case_analyze_ppm_mean_angle():
    return np.asarray(_analyze_ppm().mean_angle, dtype=np.float64)


def case_analyze_ppm_std_and_count():
    r = _analyze_ppm()
    return np.asarray([r.std_angle, r.n_valid_pixels], dtype=np.float64)


def case_analyze_ppm_angle_rgb():
    return _analyze_ppm().angle_rgb


# --------------------------------------------------------------------------- rules

_TRIG = "arctan2/sin/cos and sqrt in the circular statistics: transcendental functions differ by a few ulps between libm builds"
_DEG = {"kind": "angle", "period": 180.0, "atol": 1e-9, "reason": _TRIG}
_INTERP = (
    "np.interp between the detected peaks: numpy 2.2.6 (Python 3.10 CI, 2026-11-26) and numpy 2.3.5 differ by one "
    "ulp in 36 of 256 bins, 3.3e-16 at most; the band is ten times that"
)
_FIT = "hue-to-angle table and linear fit: PCHIP, lstsq (LAPACK) and sub-pixel edge finding on the phantom; the fit's own leave-one-out error is 0.13 degrees, so 1e-6 of a degree is far inside the method's precision and far outside a real change"

RULES = {
    "ppm_angle_difference_u8": {"kind": "exact"},
    "ppm_angle_difference_u8_min_intensity": {"kind": "exact"},
    "ppm_normalized_difference_u8": {"kind": "exact"},
    "ppm_normalized_difference_abs_u8": {"kind": "exact"},
    "ppm_normalized_difference_abs_u16": {"kind": "exact"},
    "ppm_angle_sum_u8": {"kind": "exact"},
    "ppm_angle_sum_u16": {"kind": "exact"},
    "subtraction_image_u8": {"kind": "exact"},
    "brightness_correction_u8": {"kind": "exact"},
    "birefringence_tile_roundtrip": {"kind": "exact"},
    "sum_tile_roundtrip": {"kind": "exact"},
    "hue_shift_u8": {"kind": "exact"},
    "hue_shift_u8_no_median": {"kind": "exact"},
    "hue_shift_from_reference": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _TRIG},
    "hue_histogram": {"kind": "exact"},
    "histogram_calibration_curve": {
        "kind": "tolerance",
        "atol": 1e-15,
        "rtol": 1e-14,
        "reason": _INTERP,
    },
    "histogram_calibration_peaks": {"kind": "exact"},
    "histogram_calibration_correct_histogram": {
        "kind": "tolerance",
        "atol": 1e-15,
        "rtol": 1e-14,
        "reason": _INTERP,
    },
    "histogram_calibration_correct_hue_image": {"kind": "exact"},
    "radial_calibration_scalars": {"kind": "tolerance", "atol": 1e-6, "rtol": 1e-9, "reason": _FIT},
    "radial_calibration_spoke_angles": {
        "kind": "angle",
        "period": 180.0,
        "atol": 1e-6,
        "reason": _FIT,
    },
    "radial_calibration_spoke_hues": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-9,
        "reason": _FIT,
    },
    "radial_calibration_lut_angle": {
        "kind": "tolerance",
        "atol": 1e-6,
        "rtol": 1e-9,
        "reason": _FIT,
    },
    "radial_calibration_hue_to_angle": {
        "kind": "angle",
        "period": 180.0,
        "atol": 1e-6,
        "reason": _FIT,
    },
    "radial_calibration_angle_to_hue": {
        "kind": "angle",
        "period": 1.0,
        "atol": 1e-9,
        "reason": _FIT,
    },
    "saved_calibration_hue_to_angle": _DEG,
    "angles_from_rgb": _DEG,
    "angles_from_rgb_valid_mask": {"kind": "exact"},
    "angles_from_rgb_counts": {"kind": "exact"},
    "ppm_positive_mask": {"kind": "exact"},
    "masked_angles_combined_mask": {"kind": "exact"},
    "region_histogram_counts": {"kind": "exact"},
    "region_circular_mean": _DEG,
    "region_stats": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _TRIG},
    "filter_angles_by_range": {"kind": "exact"},
    "filter_angles_by_range_counts": {"kind": "exact"},
    "rasterize_geojson": {"kind": "exact"},
    "boundary_contour": {"kind": "exact"},
    "contour_normals": {
        "kind": "tolerance",
        "atol": 1e-12,
        "rtol": 1e-12,
        "reason": "unit normals: sqrt and division after np.gradient; one or two roundings",
    },
    "border_zone_outside": {"kind": "exact"},
    "border_zone_inside": {"kind": "exact"},
    "border_zone_distance": {"kind": "exact"},
    "simple_perpendicularity_deviation": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 0.0,
        "reason": _TRIG,
    },
    "simple_perpendicularity_summary": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _TRIG,
    },
    "tacs_scores_raw": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _TRIG + "; Gaussian distance weights (exp) summed per contour point",
    },
    "tacs_scores_smoothed": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _TRIG + "; Gaussian distance weights (exp) summed per contour point",
    },
    "tacs_class": {"kind": "exact"},
    "tacs_summary": {"kind": "tolerance", "atol": 1e-9, "rtol": 1e-12, "reason": _TRIG},
    "extended_tacs_class": {"kind": "exact"},
    "analyze_perpendicularity_diagnostics": {"kind": "exact"},
    "analyze_perpendicularity_summary": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _TRIG,
    },
    "analyze_perpendicularity_fiber_angles": _DEG,
    "window_alignment_mean_angle": _DEG,
    "window_alignment_order_parameter": {
        "kind": "tolerance",
        "atol": 1e-12,
        "rtol": 1e-12,
        "reason": _TRIG,
    },
    "window_alignment_counts": {"kind": "exact"},
    "window_alignment_centers": {"kind": "exact"},
    "downsample_half": {"kind": "exact"},
    "pyramid_downsamples": {"kind": "exact"},
    "analyze_ppm_histogram": {"kind": "exact"},
    "analyze_ppm_mean_angle": _DEG,
    "analyze_ppm_std_and_count": {
        "kind": "tolerance",
        "atol": 1e-9,
        "rtol": 1e-12,
        "reason": _TRIG,
    },
    "analyze_ppm_angle_rgb": {"kind": "exact"},
}

LABELS = {
    "hue_shift_from_reference": ["shift_deg", "measured_hue"],
    "radial_calibration_scalars": [
        "slope",
        "intercept",
        "inv_slope",
        "inv_intercept",
        "r_squared",
        "hue_offset",
        "center_y",
        "center_x",
        "linear_rms_deg",
        "lut_rms_deg",
        "radius_inner_px",
        "radius_outer_px",
    ],
    "angles_from_rgb_counts": ["n_valid", "n_clipped", "n_dark_excluded"],
    "region_stats": [
        "circular_std",
        "resultant_length",
        "n_pixels",
        "arithmetic_mean",
        "arithmetic_std",
    ],
    "simple_perpendicularity_summary": [
        "mean_deviation_deg",
        "std_deviation_deg",
        "n_valid_pixels",
        "oblique_count",
        "parallel_count",
        "pct_oblique",
        "pct_parallel",
        "pct_perpendicular",
        "perpendicular_count",
    ],
    "filter_angles_by_range_counts": ["n_in_range", "n_valid", "fraction_in_range"],
    "tacs_summary": ["pct_tacs2", "pct_tacs3", "n_tacs3_clusters", "contour_length_px"],
    "analyze_perpendicularity_diagnostics": [
        "biref_valid_pixels",
        "clipped_pixels",
        "combined_valid_pixels",
        "dark_excluded_pixels",
        "hsv_valid_pixels",
        "total_pixels",
        "zone_pixels",
        "n_contours",
        "dilation_px",
        "n_clipped_pixels",
    ],
    "analyze_perpendicularity_summary": [
        "contour_length_um",
        "simple_mean_deviation_deg",
        "pstacs_pct_tacs3",
    ],
    "analyze_ppm_std_and_count": ["std_angle", "n_valid_pixels"],
}


def all_case_names():
    return sorted(name[len("case_") :] for name in globals() if name.startswith("case_"))
