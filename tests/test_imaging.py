"""
Unit tests for PPM imaging modules: ppm_image, hue_correction, and writer.

Tests cover PPMImage construction, AngleMap operations, hue correction utilities,
and TifWriterUtils image arithmetic functions.
"""

import numpy as np
import pytest
import tifffile

from ppm_library.imaging.ppm_image import PPMImage, AngleMap, _load_image
from ppm_library.imaging.hue_correction import (
    hue_shift,
    compute_hue_shift_from_reference,
    apply_gaussian_smoothing,
    apply_median_filter,
    preprocess_ppm_image,
)
from ppm_library.imaging.writer import TifWriterUtils

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rgb(height=64, width=64, r=128, g=64, b=64):
    """Create a uniform RGB uint8 image with the given channel values."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = r
    img[:, :, 1] = g
    img[:, :, 2] = b
    return img


def _make_saturated_rgb(height=64, width=64):
    """Create an RGB image with high saturation and value (bright red).

    Ensures pixels pass the default PPMImage thresholds (sat > 0.2, val > 0.2).
    """
    return _make_rgb(height, width, r=220, g=30, b=30)


# ===========================================================================
# AngleMap tests
# ===========================================================================


class TestAngleMap:
    """Tests for the AngleMap dataclass."""

    def _make_angle_map(self, h=32, w=32):
        angles = np.full((h, w), 45.0)
        valid = np.ones((h, w), dtype=bool)
        hue = np.full((h, w), 0.25)
        sat = np.full((h, w), 0.8)
        val = np.full((h, w), 0.9)
        return AngleMap(angles=angles, valid_mask=valid, hue=hue, saturation=sat, value=val)

    def test_shape_property(self):
        am = self._make_angle_map(20, 30)
        assert am.shape == (20, 30)

    def test_get_angles_in_roi(self):
        am = self._make_angle_map()
        mask = np.zeros((32, 32), dtype=bool)
        mask[0:5, 0:5] = True
        result = am.get_angles_in_roi(mask)
        assert result.shape == (25,)
        assert np.allclose(result, 45.0)

    def test_get_angles_in_roi_respects_valid_mask(self):
        am = self._make_angle_map()
        # Invalidate some pixels within the ROI
        am.valid_mask[0:3, 0:3] = False
        mask = np.zeros((32, 32), dtype=bool)
        mask[0:5, 0:5] = True
        result = am.get_angles_in_roi(mask)
        # 25 ROI pixels minus 9 invalid = 16 valid
        assert result.shape == (16,)

    def test_get_mean_angle_in_roi(self):
        am = self._make_angle_map()
        mask = np.ones((32, 32), dtype=bool)
        assert am.get_mean_angle_in_roi(mask) == pytest.approx(45.0)

    def test_get_mean_angle_empty_roi_returns_nan(self):
        am = self._make_angle_map()
        mask = np.zeros((32, 32), dtype=bool)
        result = am.get_mean_angle_in_roi(mask)
        assert np.isnan(result)

    def test_get_angle_histogram(self):
        am = self._make_angle_map()
        counts, edges = am.get_angle_histogram(bins=18)
        assert len(counts) == 18
        assert len(edges) == 19
        assert edges[0] == 0.0
        assert edges[-1] == 180.0
        assert counts.sum() == 32 * 32

    def test_get_angle_histogram_with_mask(self):
        am = self._make_angle_map()
        mask = np.zeros((32, 32), dtype=bool)
        mask[0:4, 0:4] = True
        counts, _ = am.get_angle_histogram(mask=mask, bins=18)
        assert counts.sum() == 16


# ===========================================================================
# PPMImage tests
# ===========================================================================


class TestPPMImage:
    """Tests for the PPMImage class."""

    def test_constructor_rejects_2d(self):
        gray = np.zeros((64, 64), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected 3D"):
            PPMImage(gray)

    def test_constructor_rejects_wrong_channels(self):
        four_ch = np.zeros((64, 64, 4), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected 3 channels"):
            PPMImage(four_ch)

    def test_constructor_accepts_valid_rgb(self):
        img = _make_saturated_rgb()
        ppm = PPMImage(img)
        assert ppm.image is img

    def test_shape_property(self):
        img = _make_saturated_rgb(50, 80)
        ppm = PPMImage(img)
        assert ppm.shape == (50, 80, 3)

    def test_hue_property_shape(self):
        img = _make_saturated_rgb(30, 40)
        ppm = PPMImage(img)
        assert ppm.hue.shape == (30, 40)

    def test_saturation_property_range(self):
        img = _make_saturated_rgb()
        ppm = PPMImage(img)
        assert ppm.saturation.min() >= 0.0
        assert ppm.saturation.max() <= 1.0

    def test_value_property_range(self):
        img = _make_saturated_rgb()
        ppm = PPMImage(img)
        assert ppm.value.min() >= 0.0
        assert ppm.value.max() <= 1.0

    def test_valid_mask_with_saturated_image(self):
        img = _make_saturated_rgb()
        ppm = PPMImage(img)
        # Bright red should have high sat/val, all pixels valid
        assert ppm.valid_mask.all()

    def test_valid_mask_with_gray_image(self):
        # Gray pixels have zero saturation -- all should be invalid
        img = _make_rgb(r=128, g=128, b=128)
        ppm = PPMImage(img)
        assert not ppm.valid_mask.any()

    def test_load_from_tiff(self, tmp_path):
        """PPMImage.load reads a synthetic TIFF and returns a valid object."""
        img = _make_saturated_rgb()
        path = tmp_path / "sample.tif"
        tifffile.imwrite(str(path), img)

        ppm = PPMImage.load(str(path))
        assert ppm.shape == img.shape
        np.testing.assert_array_equal(ppm.image, img)


# ===========================================================================
# _load_image tests
# ===========================================================================


class TestLoadImage:
    """Tests for the _load_image helper function."""

    def test_channels_first_converted(self, tmp_path):
        """Channels-first (3, H, W) is transposed to (H, W, 3)."""
        # Create channels-first array and save via tifffile
        chw = np.random.default_rng().integers(0, 255, (3, 40, 50), dtype=np.uint8)
        path = tmp_path / "chw.tif"
        tifffile.imwrite(str(path), chw)

        loaded = _load_image(path)
        assert loaded.shape == (40, 50, 3)
        assert loaded.dtype == np.uint8

    def test_rgba_converted_to_rgb(self, tmp_path):
        rgba = np.random.default_rng().integers(0, 255, (30, 40, 4), dtype=np.uint8)
        path = tmp_path / "rgba.tif"
        tifffile.imwrite(str(path), rgba)

        loaded = _load_image(path)
        assert loaded.shape == (30, 40, 3)

    def test_grayscale_converted_to_rgb(self, tmp_path):
        gray = np.full((20, 25), 100, dtype=np.uint8)
        path = tmp_path / "gray.tif"
        tifffile.imwrite(str(path), gray)

        loaded = _load_image(path)
        assert loaded.shape == (20, 25, 3)
        # All channels should equal the original grayscale value
        np.testing.assert_array_equal(loaded[:, :, 0], 100)
        np.testing.assert_array_equal(loaded[:, :, 1], 100)
        np.testing.assert_array_equal(loaded[:, :, 2], 100)

    def test_uint8_passthrough(self, tmp_path):
        img = _make_saturated_rgb(10, 10)
        path = tmp_path / "u8.tif"
        tifffile.imwrite(str(path), img)

        loaded = _load_image(path)
        assert loaded.dtype == np.uint8
        np.testing.assert_array_equal(loaded, img)

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _load_image(tmp_path / "nonexistent.tif")

    def test_uint16_is_refused_not_wrapped(self, tmp_path):
        """A 16-bit file raises an error naming the dtype instead of wrapping to 8 bits."""
        img = np.zeros((8, 8, 3), dtype=np.uint16)
        img[..., 0] = 40000
        img[..., 1] = 256
        img[..., 2] = 511
        path = tmp_path / "u16.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        with pytest.raises(ValueError, match="uint16"):
            _load_image(path)

    def test_dark_uint16_is_not_treated_as_float(self, tmp_path):
        """An integer image whose largest value is 1 is not multiplied by 255."""
        img = np.ones((8, 8, 3), dtype=np.uint16)
        path = tmp_path / "dark16.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        with pytest.raises(ValueError, match="uint16"):
            _load_image(path)

    def test_float_unit_range_scaled(self, tmp_path):
        img = np.full((8, 8, 3), 0.5, dtype=np.float32)
        path = tmp_path / "f32.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        loaded = _load_image(path)
        assert loaded.dtype == np.uint8
        np.testing.assert_array_equal(loaded, 127)

    def test_float_outside_unit_range_refused(self, tmp_path):
        img = np.full((8, 8, 3), 300.5, dtype=np.float32)
        path = tmp_path / "f32big.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        with pytest.raises(ValueError, match="float32"):
            _load_image(path)

    def test_cli_loader_refuses_uint16(self, tmp_path):
        from ppm_library.analysis.cli import _load_image as cli_load_image

        img = np.full((8, 8, 3), 40000, dtype=np.uint16)
        path = tmp_path / "u16cli.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        with pytest.raises(ValueError, match="uint16"):
            cli_load_image(path)


# ===========================================================================
# hue_correction tests
# ===========================================================================


class TestHueShift:
    """Tests for hue_shift."""

    def test_shift_changes_hue(self):
        img = _make_saturated_rgb()
        shifted = hue_shift(img, 30.0, apply_median_filter=False)
        # The output should differ from input
        assert not np.array_equal(img, shifted)
        assert shifted.dtype == np.uint8
        assert shifted.shape == img.shape

    def test_zero_shift_preserves_image(self):
        img = _make_saturated_rgb()
        shifted = hue_shift(img, 0.0, apply_median_filter=False)
        # A 0-degree shift should leave the image essentially unchanged
        # (allow small rounding differences from float conversion)
        np.testing.assert_allclose(shifted.astype(np.float64), img.astype(np.float64), atol=2)

    def test_rejects_non_rgb_input(self):
        gray = np.zeros((32, 32), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected RGB"):
            hue_shift(gray, 10.0)

    def test_full_360_cycle_returns_original(self):
        """Shifting by 180 hue-degrees (full PPM cycle) returns near-original."""
        img = _make_saturated_rgb()
        shifted = hue_shift(img, 180.0, apply_median_filter=False)
        # 180 degrees in PPM hue space wraps hue by 1.0 (full circle)
        np.testing.assert_allclose(shifted.astype(np.float64), img.astype(np.float64), atol=2)


class TestComputeHueShiftFromReference:
    """Tests for compute_hue_shift_from_reference."""

    def test_correct_shift_calculation(self):
        # Use a known bright, saturated image so pixels pass thresholds
        img = _make_saturated_rgb(64, 64)
        ppm = PPMImage(img)
        measured_hue = np.mean(ppm.hue[ppm.valid_mask])
        # If we claim the reference angle is the *actual* measured hue * 180,
        # the shift should be ~0
        ref_angle = measured_hue * 180.0
        shift_deg, mhue = compute_hue_shift_from_reference(img, ref_angle)
        assert abs(shift_deg) < 2.0
        assert abs(mhue - measured_hue) < 0.01

    def test_raises_on_empty_valid_pixels(self):
        # A completely black image has value ~0 -> no valid pixels
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="No valid pixels"):
            compute_hue_shift_from_reference(img, 45.0)


class TestApplyGaussianSmoothing:
    """Tests for apply_gaussian_smoothing."""

    def test_output_shape_matches(self):
        img = _make_saturated_rgb(50, 60)
        out = apply_gaussian_smoothing(img, sigma=2.0)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    def test_reduces_noise(self):
        # Create noisy image
        rng = np.random.default_rng(42)
        base = _make_saturated_rgb(64, 64).astype(np.float64)
        noise = rng.normal(0, 25, base.shape)
        noisy = np.clip(base + noise, 0, 255).astype(np.uint8)

        smoothed = apply_gaussian_smoothing(noisy, sigma=3.0)

        # Standard deviation of smoothed should be less than noisy
        assert smoothed.astype(np.float64).std() < noisy.astype(np.float64).std()


class TestApplyMedianFilter:
    """Tests for apply_median_filter."""

    def test_output_shape_matches(self):
        img = _make_saturated_rgb(40, 50)
        out = apply_median_filter(img, size=3)
        assert out.shape == img.shape
        assert out.dtype == img.dtype

    def test_removes_salt_and_pepper(self):
        img = _make_rgb(64, 64, r=128, g=128, b=128)
        # Inject salt-and-pepper noise
        rng = np.random.default_rng(7)
        noisy = img.copy()
        salt = rng.random((64, 64)) < 0.05
        pepper = rng.random((64, 64)) < 0.05
        noisy[salt] = 255
        noisy[pepper] = 0

        filtered = apply_median_filter(noisy, size=3)

        # After filtering, values should be closer to original 128
        orig_diff = np.abs(noisy.astype(np.float64) - 128).mean()
        filt_diff = np.abs(filtered.astype(np.float64) - 128).mean()
        assert filt_diff < orig_diff


class TestPreprocessPpmImage:
    """Tests for preprocess_ppm_image."""

    def test_chains_gaussian_then_median(self):
        img = _make_saturated_rgb(48, 48)
        result = preprocess_ppm_image(img, gaussian_sigma=1.5, median_size=3)
        assert result.shape == img.shape
        assert result.dtype == np.uint8


# ===========================================================================
# writer / TifWriterUtils tests
# ===========================================================================


class TestPpmAngleDifference:
    """Tests for TifWriterUtils.ppm_angle_difference."""

    def test_known_values(self):
        img1 = _make_rgb(4, 4, r=200, g=100, b=50)
        img2 = _make_rgb(4, 4, r=100, g=100, b=100)
        result = TifWriterUtils.ppm_angle_difference(img1, img2)
        # |200-100| + |100-100| + |50-100| = 100 + 0 + 50 = 150
        expected = 150
        assert result.shape == (4, 4)
        assert result.dtype == np.uint16
        np.testing.assert_array_equal(result, expected)

    def test_identical_images_zero(self):
        img = _make_rgb(8, 8, r=120, g=80, b=40)
        result = TifWriterUtils.ppm_angle_difference(img, img)
        np.testing.assert_array_equal(result, 0)

    def test_max_range(self):
        white = _make_rgb(4, 4, r=255, g=255, b=255)
        black = _make_rgb(4, 4, r=0, g=0, b=0)
        result = TifWriterUtils.ppm_angle_difference(white, black)
        np.testing.assert_array_equal(result, 765)


class TestPpmNormalizedDifference:
    """Tests for TifWriterUtils.ppm_normalized_difference."""

    def test_output_dtype_uint16(self):
        img = _make_rgb(8, 8, r=100, g=100, b=100)
        result = TifWriterUtils.ppm_normalized_difference(img, img)
        assert result.dtype == np.uint16

    def test_identical_images_midpoint(self):
        img = _make_rgb(8, 8, r=100, g=100, b=100)
        result = TifWriterUtils.ppm_normalized_difference(img, img)
        # (diff=0) -> normalized=0 -> scaled ~ 32768
        mid = result[0, 0]
        assert abs(int(mid) - 32768) < 2

    def test_positive_negative_asymmetry(self):
        bright = _make_rgb(8, 8, r=200, g=200, b=200)
        dim = _make_rgb(8, 8, r=50, g=50, b=50)
        pos = TifWriterUtils.ppm_normalized_difference(bright, dim)
        neg = TifWriterUtils.ppm_normalized_difference(dim, bright)
        # Bright-dim should be above midpoint, dim-bright below
        assert pos[0, 0] > 32768
        assert neg[0, 0] < 32768


class TestPpmNormalizedDifferenceAbs:
    """Tests for TifWriterUtils.ppm_normalized_difference_abs."""

    def test_zero_for_identical_images(self):
        img = _make_rgb(8, 8, r=100, g=100, b=100)
        result = TifWriterUtils.ppm_normalized_difference_abs(img, img)
        assert result.dtype == np.uint16
        np.testing.assert_array_equal(result, 0)

    def test_symmetric(self):
        a = _make_rgb(8, 8, r=200, g=200, b=200)
        b = _make_rgb(8, 8, r=50, g=50, b=50)
        ab = TifWriterUtils.ppm_normalized_difference_abs(a, b)
        ba = TifWriterUtils.ppm_normalized_difference_abs(b, a)
        np.testing.assert_array_equal(ab, ba)

    def test_hue_rotation_not_cancelled(self):
        # Real collagen-fibre pixel that the luminance-first method cancelled:
        # the colour rotates hard between angles but the weighted luminance is
        # nearly equal (L+ ~= 138, L- ~= 130), so luminance biref read ~1900/65535
        # while the true per-channel signal is ~13-14k. Per-channel must recover it.
        pos = _make_rgb(4, 4, r=124, g=149, b=120)
        neg = _make_rgb(4, 4, r=202, g=90, b=150)
        biref = TifWriterUtils.ppm_normalized_difference_abs(pos, neg)
        # color_rms ~= 0.209 -> ~13700; assert it is well above the ~1900 a
        # luminance-first collapse would have produced.
        assert biref[0, 0] > 10000

    def test_grayscale_matches_scalar_ratio(self):
        # 2-D (already-grayscale) inputs reduce to |(I1 - I2)/(I1 + I2)|.
        a = np.full((4, 4), 120, dtype=np.uint8)
        b = np.full((4, 4), 80, dtype=np.uint8)
        result = TifWriterUtils.ppm_normalized_difference_abs(a, b)
        expected = int(round(abs(120 - 80) / (120 + 80) * 65535))
        assert abs(int(result[0, 0]) - expected) <= 2


class TestPpmAngleSum:
    """Tests for TifWriterUtils.ppm_angle_sum."""

    def test_output_shape(self):
        a = _make_rgb(16, 16, r=100, g=50, b=200)
        b = _make_rgb(16, 16, r=50, g=100, b=50)
        result = TifWriterUtils.ppm_angle_sum(a, b)
        assert result.shape == (16, 16, 3)

    def test_value_range(self):
        a = _make_rgb(8, 8, r=200, g=200, b=200)
        b = _make_rgb(8, 8, r=200, g=200, b=200)
        result = TifWriterUtils.ppm_angle_sum(a, b)
        # Average of two identical images -> same as original (in 0-1 float)
        assert result.max() <= 1.0
        assert result.min() >= 0.0


class TestSubtractionImage:
    """Tests for TifWriterUtils.subtraction_image."""

    def test_known_difference(self):
        a = _make_rgb(4, 4, r=200, g=150, b=100)
        b = _make_rgb(4, 4, r=100, g=100, b=100)
        result = TifWriterUtils.subtraction_image(a, b)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result[:, :, 0], 100.0)
        np.testing.assert_allclose(result[:, :, 1], 50.0)
        np.testing.assert_allclose(result[:, :, 2], 0.0)

    def test_negative_difference(self):
        a = _make_rgb(4, 4, r=50, g=50, b=50)
        b = _make_rgb(4, 4, r=100, g=100, b=100)
        result = TifWriterUtils.subtraction_image(a, b)
        assert (result < 0).all()


class TestApplyBrightnessCorrection:
    """Tests for TifWriterUtils.apply_brightness_correction."""

    def test_scales_correctly(self):
        img = _make_rgb(8, 8, r=100, g=100, b=100)
        result = TifWriterUtils.apply_brightness_correction(img, 2.0)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result[:, :, 0], 200)
        np.testing.assert_array_equal(result[:, :, 1], 200)
        np.testing.assert_array_equal(result[:, :, 2], 200)

    def test_clips_at_255(self):
        img = _make_rgb(8, 8, r=200, g=200, b=200)
        result = TifWriterUtils.apply_brightness_correction(img, 2.0)
        assert result.max() == 255

    def test_factor_less_than_one_dims(self):
        img = _make_rgb(8, 8, r=200, g=200, b=200)
        result = TifWriterUtils.apply_brightness_correction(img, 0.5)
        np.testing.assert_array_equal(result[:, :, 0], 100)


class TestHighBitDepthBirefringence:
    """Dtype-aware behavior added for high-bit-depth PPM capture.

    The normalized birefringence |(g1-g2)/(g1+g2)| is scale-invariant, so a
    higher-bit input pair yields the same result as the 8-bit pair -- only the
    quantization is finer. The scale-dependent knobs (the dark-pixel mask and the
    sum normalization) must track the input's full-scale.
    """

    def test_normalized_biref_is_scale_invariant(self):
        # Same relative signal at 8-bit and at "16-bit" (8-bit * 257 -> 0..65535)
        pos8 = _make_rgb(8, 8, r=100, g=120, b=80)
        neg8 = _make_rgb(8, 8, r=90, g=110, b=70)
        pos16 = pos8.astype(np.uint16) * 257
        neg16 = neg8.astype(np.uint16) * 257

        biref8 = TifWriterUtils.ppm_normalized_difference_abs(pos8, neg8)
        biref16 = TifWriterUtils.ppm_normalized_difference_abs(pos16, neg16)

        assert biref8.dtype == np.uint16
        assert biref16.dtype == np.uint16
        # Ratio is identical; only float rounding differs.
        np.testing.assert_allclose(biref8, biref16, atol=2)

    def test_min_intensity_masks_dark_pixel_only_with_input_max(self):
        # A dark 12-bit-scale pixel: gray sum = 140 (in 0..4095 units).
        pos = np.full((4, 4), 80, dtype=np.uint16)
        neg = np.full((4, 4), 60, dtype=np.uint16)

        # Without input_max, the 8-bit threshold (10) is far below 140 -> kept
        # (under-masking, but non-destructive: matches legacy behavior).
        kept = TifWriterUtils.ppm_normalized_difference_abs(pos, neg, min_intensity=10)
        assert (kept > 0).all()

        # With input_max=4095, effective threshold = 10 * 4095/255 ~ 160 > 140,
        # so the dark pixel is correctly zeroed.
        masked = TifWriterUtils.ppm_normalized_difference_abs(
            pos, neg, min_intensity=10, input_max=4095
        )
        assert (masked == 0).all()

    def test_min_intensity_backward_compatible_8bit(self):
        # 8-bit pair with total just at the threshold boundary.
        pos = np.full((4, 4), 6, dtype=np.uint8)
        neg = np.full((4, 4), 4, dtype=np.uint8)  # total = 10
        keep = TifWriterUtils.ppm_normalized_difference_abs(pos, neg, min_intensity=10)
        drop = TifWriterUtils.ppm_normalized_difference_abs(pos, neg, min_intensity=11)
        assert (keep > 0).all()
        assert (drop == 0).all()

    def test_sum_normalizes_by_input_max(self):
        pos8 = _make_rgb(8, 8, r=100, g=120, b=80)
        neg8 = _make_rgb(8, 8, r=90, g=110, b=70)
        pos16 = pos8.astype(np.uint16) * 257
        neg16 = neg8.astype(np.uint16) * 257

        sum8 = TifWriterUtils.ppm_angle_sum(pos8, neg8)
        sum16 = TifWriterUtils.ppm_angle_sum(pos16, neg16, input_max=65535)

        # Both normalized to [0, 1] and equal within rounding.
        assert sum8.max() <= 1.0
        assert sum16.max() <= 1.0
        np.testing.assert_allclose(sum8, sum16, atol=1e-3)

    def test_sum_without_input_max_saturates_on_uint16(self):
        # Demonstrates why input_max matters: a uint16 pair divided by 255
        # overflows the [0, 1] range (would clip to white in create_sum_tile).
        pos16 = _make_rgb(8, 8, r=100, g=120, b=80).astype(np.uint16) * 257
        neg16 = _make_rgb(8, 8, r=90, g=110, b=70).astype(np.uint16) * 257
        sum_bad = TifWriterUtils.ppm_angle_sum(pos16, neg16)  # default input_max=255
        assert sum_bad.max() > 1.0


# ===========================================================================
# White level for non-8-bit input
# ===========================================================================


def _white_level_calibration():
    from ppm_library.calibration.radial import RadialCalibrationResult

    return RadialCalibrationResult(
        slope=1.0 / 180.0,
        intercept=0.0,
        r_squared=1.0,
        inv_slope=180.0,
        inv_intercept=0.0,
        hue_offset=0.0,
        angles=np.linspace(0, 170, 18),
        hue_values=np.linspace(0, 170.0 / 180.0, 18),
        samples=[],
        center=(256, 256),
    )


def _white_level_source():
    """An 8-bit RGB image with every level 0..255 present in each channel."""
    rng = np.random.default_rng(20261217)
    img = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    img[0, :, 0] = np.arange(64) * 4
    img[1, :4] = (255, 0, 128)
    return img


def _scaled_from_8_bit(src, white_level):
    """The 8-bit source expressed on a 0..white_level scale in a uint16 array."""
    return np.rint(src.astype(np.float64) * (white_level / 255.0)).astype(np.uint16)


def _write_ome_rgb(path, image, significant_bits):
    tifffile.imwrite(
        str(path),
        image,
        photometric="rgb",
        ome=True,
        metadata={"axes": "YXS", "SignificantBits": significant_bits},
    )


class TestWhiteLevel:
    """A stated white level scales non-8-bit input onto the 8-bit path."""

    # The scaled images round back to the 8-bit source exactly, so the angle maps are
    # compared with a tolerance of 1e-9 degrees (floating-point noise only).
    ANGLE_TOLERANCE_DEG = 1e-9

    @pytest.mark.parametrize("white_level", [4095, 65535])
    def test_array_gives_the_8_bit_angle_map(self, white_level):
        from ppm_library.analysis.region_analysis import compute_angles_from_rgb

        src = _white_level_source()
        cal = _white_level_calibration()
        expected = compute_angles_from_rgb(src, cal)
        got = compute_angles_from_rgb(
            _scaled_from_8_bit(src, white_level), cal, white_level=white_level
        )

        np.testing.assert_array_equal(got["valid_mask"], expected["valid_mask"])
        assert got["n_clipped"] == expected["n_clipped"]
        np.testing.assert_allclose(
            got["angles"], expected["angles"], rtol=0, atol=self.ANGLE_TOLERANCE_DEG, equal_nan=True
        )

    @pytest.mark.parametrize("white_level", [4095, 65535])
    def test_file_gives_the_8_bit_angle_map(self, tmp_path, white_level):
        src = _white_level_source()
        cal = _white_level_calibration()
        path8 = tmp_path / "src8.tif"
        tifffile.imwrite(str(path8), src, photometric="rgb")
        path16 = tmp_path / "scaled.tif"
        tifffile.imwrite(str(path16), _scaled_from_8_bit(src, white_level), photometric="rgb")

        expected = PPMImage.load(path8).to_angle_map(cal)
        loaded = PPMImage.load(path16, white_level=white_level)
        got = loaded.to_angle_map(cal)

        np.testing.assert_array_equal(loaded.image, src)
        np.testing.assert_array_equal(got.valid_mask, expected.valid_mask)
        np.testing.assert_allclose(
            got.angles, expected.angles, rtol=0, atol=self.ANGLE_TOLERANCE_DEG, equal_nan=True
        )

    def test_refusal_without_a_white_level_names_the_argument(self, tmp_path):
        path = tmp_path / "u16.tif"
        tifffile.imwrite(
            str(path), _scaled_from_8_bit(_white_level_source(), 4095), photometric="rgb"
        )

        with pytest.raises(ValueError, match="white_level"):
            PPMImage.load(path)

    def test_value_above_the_white_level_is_an_error(self, tmp_path):
        img = _scaled_from_8_bit(_white_level_source(), 4095)
        img[5, 5, 1] = 5000
        path = tmp_path / "over.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        with pytest.raises(ValueError, match="above the white level"):
            PPMImage.load(path, white_level=4095)

    def test_white_level_is_never_taken_from_the_brightest_pixel(self, tmp_path):
        """A dim 16-bit image scaled by 65535 stays dim."""
        img = np.full((8, 8, 3), 2570, dtype=np.uint16)
        path = tmp_path / "dim.tif"
        tifffile.imwrite(str(path), img, photometric="rgb")

        loaded = PPMImage.load(path, white_level=65535)
        np.testing.assert_array_equal(loaded.image, 10)

    def test_8_bit_input_with_white_level_255_is_unchanged(self):
        from ppm_library.imaging.ppm_image import to_uint8_rgb

        src = _white_level_source()
        assert to_uint8_rgb(src, "src", white_level=255) is src

    def test_recorded_significant_bits_are_used(self, tmp_path, caplog):
        src = _white_level_source()
        path = tmp_path / "ome12.ome.tif"
        _write_ome_rgb(path, _scaled_from_8_bit(src, 4095), 12)

        with caplog.at_level("INFO", logger="ppm_library.imaging.ppm_image"):
            loaded = PPMImage.load(path)

        np.testing.assert_array_equal(loaded.image, src)
        assert "SignificantBits=12" in caplog.text

    def test_explicit_white_level_wins_over_the_recorded_one_with_a_warning(self, tmp_path, caplog):
        src = _white_level_source()
        path = tmp_path / "ome12_as16.ome.tif"
        _write_ome_rgb(path, _scaled_from_8_bit(src, 65535), 12)

        with caplog.at_level("WARNING", logger="ppm_library.imaging.ppm_image"):
            loaded = PPMImage.load(path, white_level=65535)

        np.testing.assert_array_equal(loaded.image, src)
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "4095" in warnings[0].getMessage() and "65535" in warnings[0].getMessage()

    def test_cli_white_level_argument(self, tmp_path, monkeypatch, capsys):
        import contextlib
        import json

        from ppm_library.analysis import cli

        src = _white_level_source()
        cal_path = tmp_path / "cal.npz"
        _white_level_calibration().save(cal_path)
        path8 = tmp_path / "src8.tif"
        tifffile.imwrite(str(path8), src, photometric="rgb")
        path12 = tmp_path / "src12.tif"
        tifffile.imwrite(str(path12), _scaled_from_8_bit(src, 4095), photometric="rgb")

        def run(*argv):
            monkeypatch.setattr("sys.argv", ["ppm-analyze", "--calibration", str(cal_path), *argv])
            with contextlib.suppress(SystemExit):
                cli.main()
            return json.loads(capsys.readouterr().out)

        expected = run("--sum", str(path8))
        assert "error" not in expected
        assert run("--sum", str(path12), "--white-level", "4095") == expected
        refused = run("--sum", str(path12))
        assert "--white-level" in refused["error"]


class TestCalibratorWhiteLevel:
    """The sunburst calibrator's clip level comes from a stated white level."""

    def test_clip_level_uses_the_stated_white_level(self):
        from ppm_library.calibration.radial import _clip_level

        dim_16_bit = np.full((4, 4, 3), 3000, dtype=np.uint16)
        assert _clip_level(dim_16_bit, white_level=65535) == 65535.0

    def test_clip_level_refuses_a_value_above_the_white_level(self):
        from ppm_library.calibration.radial import _clip_level

        image = np.full((4, 4, 3), 5000, dtype=np.uint16)
        with pytest.raises(ValueError, match="above the white level"):
            _clip_level(image, white_level=4095)

    def test_clip_level_is_never_guessed_from_the_brightest_pixel(self):
        from ppm_library.calibration.radial import _clip_level

        image = np.full((4, 4, 3), 3000, dtype=np.uint16)
        with pytest.raises(ValueError, match="white_level"):
            _clip_level(image)

    def test_clip_level_refuses_a_float_image_outside_0_to_1(self):
        from ppm_library.calibration.radial import _clip_level

        image = np.full((4, 4, 3), 300.5, dtype=np.float32)
        with pytest.raises(ValueError, match="white_level"):
            _clip_level(image)

    def test_clip_level_of_8_bit_and_unit_float_needs_no_argument(self):
        from ppm_library.calibration.radial import _clip_level

        assert _clip_level(np.full((4, 4, 3), 200, dtype=np.uint8)) == 255.0
        assert _clip_level(np.full((4, 4, 3), 0.5, dtype=np.float32)) == 1.0

    def test_calibrating_a_16_bit_file_without_a_white_level_is_refused(self, tmp_path):
        from ppm_library.calibration.radial import RadialCalibrator

        path = tmp_path / "cal16.tif"
        tifffile.imwrite(str(path), np.full((64, 64, 3), 3000, dtype=np.uint16), photometric="rgb")
        with pytest.raises(ValueError, match="white_level"):
            RadialCalibrator().calibrate(path)

    def test_detection_mask_of_a_16_bit_array_without_a_white_level_is_refused(self, tmp_path):
        from ppm_library.calibration.radial import RadialCalibrator

        image = np.full((64, 64, 3), 3000, dtype=np.uint16)
        with pytest.raises(ValueError, match="white_level"):
            RadialCalibrator().save_detection_mask(image, tmp_path / "mask.png")
