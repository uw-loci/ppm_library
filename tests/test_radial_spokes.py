"""RadialCalibrator on synthetic sunbursts with a known hub, known spoke angles and a
known, deliberately nonlinear hue-to-angle relationship."""

import colorsys

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from ppm_library.calibration.radial import RadialCalibrationResult, RadialCalibrator

N_ORIENTATIONS = 16
HUB = (301.3, 352.7)  # (y, x), deliberately off the pixel grid
ROTATION_DEG = 3.7  # orientation of the first spoke
PATTERN_RADIUS = 170.0
SPOKE_HALF_WIDTH_FRACTION = 0.33  # half-width as a fraction of the spoke period


def true_hue(angle_deg):
    """Hue of a spoke at this orientation: one hue cycle per half turn, at an uneven rate."""
    a = np.asarray(angle_deg, dtype=float)
    return (a / 180.0 + 0.06 * np.sin(np.radians(2.0 * a)) + 0.1) % 1.0


def make_sunburst(path, scale=255.0, dtype=np.uint8, brightness=0.85, clip=False):
    """Write a 32-spoke sunburst with a grating beside it, blurred like a real image."""
    h, w = 600, 900
    yy, xx = np.mgrid[:h, :w].astype(float)
    dx, dy = xx - HUB[1], HUB[0] - yy  # y up
    r = np.hypot(dx, dy)
    theta = np.degrees(np.arctan2(dy, dx)) % 180.0
    period = 180.0 / N_ORIENTATIONS
    k = np.round((theta - ROTATION_DEG) / period)
    spoke_angle = ROTATION_DEG + k * period
    off = (theta - spoke_angle + 90.0) % 180.0 - 90.0
    in_spoke = (np.abs(off) <= SPOKE_HALF_WIDTH_FRACTION * period) & (r > 8) & (r < PATTERN_RADIUS)

    rgb = np.full((h, w, 3), [0.47, 0.46, 0.50])
    hues = true_hue(spoke_angle)
    lut = np.array([colorsys.hsv_to_rgb(hh, 0.85, brightness) for hh in np.linspace(0, 1, 721)])
    spoke_rgb = lut[np.round(hues * 720).astype(int)]
    rgb[in_spoke] = spoke_rgb[in_spoke]
    # Distractor: vertical grating bars to the right of the pattern
    bars = (xx > 560) & (xx < 700) & (yy > 250) & (yy < 360) & ((xx // 6) % 2 == 0)
    rgb[bars] = colorsys.hsv_to_rgb(0.8, 0.7, 0.9)
    rgb = np.stack([ndimage.gaussian_filter(rgb[..., c], 1.2) for c in range(3)], axis=-1)
    rgb += np.random.default_rng(1).normal(0.0, 0.01, rgb.shape)
    values = rgb * scale
    if clip:
        values = values * 1.6  # push the bright spokes past full scale
    values = np.clip(np.round(values), 0, scale)
    tifffile.imwrite(str(path), values.astype(dtype))
    return path


def true_orientations():
    return np.sort((ROTATION_DEG + np.arange(N_ORIENTATIONS) * 180.0 / N_ORIENTATIONS) % 180.0)


def angle_error(a, b):
    return (np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0


@pytest.fixture(scope="module")
def sunburst(tmp_path_factory):
    return make_sunburst(tmp_path_factory.mktemp("sun") / "sunburst.tif")


@pytest.fixture(scope="module")
def result(sunburst):
    return RadialCalibrator(n_spokes=N_ORIENTATIONS).calibrate(sunburst)


def test_the_hub_is_found_without_a_starting_point(result):
    assert result.center[0] == pytest.approx(HUB[0], abs=0.5)
    assert result.center[1] == pytest.approx(HUB[1], abs=0.5)


def test_a_starting_point_several_pixels_off_converges_on_the_hub(sunburst):
    start = (HUB[0] + 6.0, HUB[1] - 8.0)
    r = RadialCalibrator(n_spokes=N_ORIENTATIONS).calibrate(sunburst, center=start)
    assert np.hypot(r.center[0] - HUB[0], r.center[1] - HUB[1]) < 0.5


def test_every_spoke_orientation_is_measured_to_a_fifth_of_a_degree(result):
    measured = np.sort(np.mod(result.angles, 180.0))
    assert len(measured) == N_ORIENTATIONS
    assert np.abs(angle_error(measured, true_orientations())).max() < 0.2


def test_spoke_hues_match_the_pattern(result):
    for sample in result.samples:
        expected = true_hue(sample.angle)
        assert abs((sample.hue_mean - expected + 0.5) % 1.0 - 0.5) < 0.01


def test_hue_to_angle_is_accurate_between_spokes_where_a_straight_line_is_not(result):
    angles = np.linspace(0.0, 179.5, 360)
    hues = true_hue(angles)
    table_err = angle_error(result.hue_to_angle(hues), angles)
    hs = (hues - result.hue_offset) % 1.0
    line_err = angle_error(result.inv_slope * hs + result.inv_intercept, angles)
    assert np.abs(table_err).max() < 1.0
    assert np.abs(line_err).max() > 3.0


def test_angle_to_hue_inverts_the_table(result):
    angles = np.linspace(0.0, 179.0, 50)
    back = result.hue_to_angle(result.angle_to_hue(angles))
    assert np.abs(angle_error(back, angles)).max() < 0.01


def test_the_table_survives_save_and_load(result, tmp_path):
    path = tmp_path / "cal.npz"
    result.save(path)
    loaded = RadialCalibrationResult.load(path)
    assert loaded.lut_angle is not None
    hues = np.linspace(0, 1, 37, endpoint=False)
    np.testing.assert_allclose(loaded.hue_to_angle(hues), result.hue_to_angle(hues))
    assert loaded.center == pytest.approx(result.center)


def test_a_file_without_a_table_uses_the_straight_line(result, tmp_path):
    path = tmp_path / "linear.npz"
    np.savez(
        path,
        slope=result.slope,
        intercept=result.intercept,
        inv_slope=result.inv_slope,
        inv_intercept=result.inv_intercept,
        r_squared=result.r_squared,
        hue_offset=result.hue_offset,
        angles=result.angles,
        hue_values=result.hue_values,
        center=np.array(result.center),
    )
    loaded = RadialCalibrationResult.load(path)
    assert loaded.lut_angle is None
    expected = np.mod(result.inv_slope * 0.25 + result.inv_intercept, 180.0)
    assert loaded.hue_to_angle((0.25 + result.hue_offset) % 1.0) == pytest.approx(expected)


def test_clipped_spokes_are_reported_and_still_measured(tmp_path):
    path = make_sunburst(tmp_path / "clipped.tif", clip=True)
    r = RadialCalibrator(n_spokes=N_ORIENTATIONS).calibrate(path)
    assert any(w.startswith("SATURATION") for w in r.warnings)
    measured = np.sort(np.mod(r.angles, 180.0))
    assert np.abs(angle_error(measured, true_orientations())).max() < 0.3


def test_a_12_bit_image_is_scaled_not_wrapped(tmp_path):
    path = make_sunburst(tmp_path / "twelve_bit.tif", scale=4095.0, dtype=np.uint16)
    r = RadialCalibrator(n_spokes=N_ORIENTATIONS).calibrate(path, white_level=4095)
    measured = np.sort(np.mod(r.angles, 180.0))
    assert np.abs(angle_error(measured, true_orientations())).max() < 0.2
    for sample in r.samples:
        assert abs((sample.hue_mean - true_hue(sample.angle) + 0.5) % 1.0 - 0.5) < 0.01


def test_detection_mask_plot_scales_a_12_bit_image_instead_of_wrapping(tmp_path, monkeypatch):
    from skimage import color as skcolor

    image = np.zeros((64, 64, 3), dtype=np.uint16)
    image[16:48, 16:48] = (4000, 300, 2000)
    seen = {}
    real = skcolor.rgb2hsv

    def spy(rgb, *args, **kwargs):
        seen.setdefault("rgb", np.array(rgb))
        return real(rgb, *args, **kwargs)

    monkeypatch.setattr(skcolor, "rgb2hsv", spy)
    RadialCalibrator().save_detection_mask(image, tmp_path / "mask.png", white_level=4095)

    np.testing.assert_array_equal(seen["rgb"], RadialCalibrator._to_uint8(image, 4095))
