"""
Radial Calibration Module.

Builds the hue-to-angle mapping for PPM from an image of the sunburst reference slide,
whose spokes point at known, evenly spaced orientations.

Each spoke's orientation is measured from the spoke itself: the midpoints between its
two edges, at many radii and on both halves of the pattern, are fitted with a straight
line. The hub is where those lines meet. Each spoke's hue is read from its core,
leaving out clipped pixels. The result maps hue to angle with a monotone table through
the spokes (the hue does not change at a constant rate with angle), and also carries a
straight-line fit for display colormaps.

Angles are degrees counterclockwise from image +x, with y up.
"""

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Union

import numpy as np
from scipy import ndimage
from skimage import color
from skimage.io import imread
import matplotlib.colors as mcolors

from ppm_library.imaging.ppm_image import resolve_white_level

# ROYGBIV color positions in hue space (0-1)
# Red=0, Orange~0.08, Yellow~0.17, Green~0.33, Blue~0.58, Indigo~0.67, Violet~0.75, Red=1.0
ROYGBIV_COLORS = [
    (0.000, "R", "red"),
    (0.083, "O", "orange"),
    (0.167, "Y", "yellow"),
    (0.333, "G", "green"),
    (0.500, "C", "cyan"),
    (0.583, "B", "blue"),
    (0.667, "I", "indigo"),
    (0.750, "V", "violet"),
    (0.917, "M", "magenta"),
]


def add_hue_colorbar(ax, orientation="horizontal"):
    """Add a rainbow colorbar to indicate hue values.

    Args:
        ax: Matplotlib axes
        orientation: 'horizontal' or 'vertical'
    """
    # Create a gradient of hue values
    if orientation == "horizontal":
        gradient = np.linspace(0, 1, 256).reshape(1, -1)
    else:
        gradient = np.linspace(0, 1, 256).reshape(-1, 1)

    # Convert hue to RGB
    hsv = np.zeros((*gradient.shape, 3))
    hsv[:, :, 0] = gradient
    hsv[:, :, 1] = 1.0  # Full saturation
    hsv[:, :, 2] = 1.0  # Full value
    rgb = mcolors.hsv_to_rgb(hsv)

    return rgb


def add_roygbiv_labels(ax, y_position=-0.12):
    """Add ROYGBIV letter labels below the x-axis.

    Args:
        ax: Matplotlib axes (assumes x-axis is hue 0-1)
        y_position: Relative y position for labels (in axes coordinates)
    """
    for hue, letter, color_name in ROYGBIV_COLORS:
        ax.annotate(
            letter,
            xy=(hue, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -25),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=color_name,
        )


def create_hue_axis_colorbar(ax):
    """Add a thin rainbow bar below the x-axis to show hue colors.

    Args:
        ax: Matplotlib axes (assumes x-axis is hue 0-1)
    """
    # Get axis position
    pos = ax.get_position()

    # Create a new axes for the colorbar below the plot
    cbar_ax = ax.figure.add_axes([pos.x0, pos.y0 - 0.05, pos.width, 0.02])

    # Create hue gradient
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    hsv = np.zeros((1, 256, 3))
    hsv[0, :, 0] = gradient
    hsv[0, :, 1] = 1.0
    hsv[0, :, 2] = 1.0
    rgb = mcolors.hsv_to_rgb(hsv)

    cbar_ax.imshow(rgb, aspect="auto", extent=[0, 1, 0, 1])
    cbar_ax.set_xlim(0, 1)
    cbar_ax.set_xticks([])
    cbar_ax.set_yticks([])

    # Add ROYGBIV labels
    for hue, letter, color_name in ROYGBIV_COLORS:
        cbar_ax.text(
            hue, -0.5, letter, ha="center", va="top", fontsize=9, fontweight="bold", color="black"
        )

    return cbar_ax


def add_shifted_hue_colorbar(ax, hue_offset: float) -> None:
    """Add a rainbow colorbar shifted by hue_offset below the given axes.

    The colorbar shows the full hue spectrum shifted so that the x-axis
    positions correspond to the shifted hue values used in calibration
    scatter plots.

    Args:
        ax: Matplotlib axes
        hue_offset: Hue offset used when shifting hue values
    """
    pos = ax.get_position()

    # Create a new axes for the colorbar below the plot
    cbar_ax = ax.figure.add_axes([pos.x0, pos.y0 - 0.06, pos.width, 0.02])

    # Create SHIFTED hue gradient (matching the X axis which shows shifted values)
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    hsv = np.zeros((1, 256, 3))
    # Shift the hue values back by offset to show actual colors at shifted positions
    hsv[0, :, 0] = (gradient + hue_offset) % 1.0
    hsv[0, :, 1] = 1.0
    hsv[0, :, 2] = 1.0
    rgb = mcolors.hsv_to_rgb(hsv)

    cbar_ax.imshow(rgb, aspect="auto", extent=[0, 1, 0, 1])
    cbar_ax.set_xlim(0, 1)
    cbar_ax.set_xticks([])
    cbar_ax.set_yticks([])

    # Add shifted ROYGBIV labels
    for hue, letter, color_name in ROYGBIV_COLORS:
        shifted_pos = (hue - hue_offset) % 1.0
        cbar_ax.text(
            shifted_pos,
            -0.5,
            letter,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="black",
        )


def _circular_hue_mean(hue_values: np.ndarray) -> float:
    """Compute circular mean for hue values (0-1 range, wraps at 0/1).

    Hue is circular: 0.99 and 0.01 are close together (both near red).
    Regular np.mean gives incorrect results near the wrapping boundary.
    """
    theta = np.asarray(hue_values) * 2.0 * np.pi
    mean_angle = np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta)))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    return float(mean_angle / (2.0 * np.pi))


def _circular_hue_std(hue_values: np.ndarray) -> float:
    """Compute circular standard deviation for hue values (0-1 range).

    Returns a value in [0, ~0.37] where 0 = perfectly consistent and
    higher values indicate more dispersion. Completely uniform distribution
    gives ~0.37. Values above 0.15 typically indicate non-spoke pixels.
    """
    theta = np.asarray(hue_values) * 2.0 * np.pi
    sin_mean = np.mean(np.sin(theta))
    cos_mean = np.mean(np.cos(theta))
    R = np.sqrt(sin_mean**2 + cos_mean**2)
    R = min(R, 1.0)  # numerical safety
    if R < 1e-10:
        return 1.0  # completely dispersed
    return float(np.sqrt(-2.0 * np.log(R)) / (2.0 * np.pi))


# Spoke finding
_HUB_VOTE_EDGES = 10000  # edge pixels that vote for the hub position
_HUB_HINT_RADIUS_PX = 60  # how far from a supplied hint the hub may be
_ANGLE_STEP_DEG = 0.1  # angular sampling of the polar resample
_BAND_PX = 4  # radii averaged into one band when locating a spoke's edges
_INNER_FRACTION = 0.3  # inside this fraction of the pattern radius the spokes blur together
_OUTER_FRACTION = 0.9  # outside this fraction the line reaches the rim
_MAX_CENTER_ITERATIONS = 12
_CENTER_TOLERANCE_PX = 0.05
_SPACING_TOLERANCE_DEG = 1.5
_LINE_RMS_TOLERANCE_PX = 1.5

# Hue reading
_CORE_FRACTION = 0.2  # half-width of the hue core, as a fraction of the spoke period
_MIN_UNCLIPPED_PIXELS = 20

# Hue-to-angle table: angle at shifted hue i / (_LUT_SIZE - 1), i = 0.._LUT_SIZE - 1
_LUT_SIZE = 1025


def _clip_level(raw_image: np.ndarray, white_level: Optional[float] = None) -> float:
    """The value at which a channel of this image clips.

    Args:
        raw_image: Image as loaded
        white_level: Full-scale value of the image (4095 for 12-bit data in a uint16
            array, 65535 for full uint16), or None

    Returns:
        white_level when given. Otherwise 255 for uint8 and 1.0 for a float image with
        every value in 0..1.

    Raises:
        ValueError: when white_level is not a positive number or a value is above it;
            without white_level, for any other image (a wider integer type, or a float
            image with values outside 0..1). The level is never taken from the pixels.
    """
    if white_level is not None:
        white = float(white_level)
        if not np.isfinite(white) or white <= 0:
            raise ValueError(f"white_level must be a positive number, got {white_level!r}.")
        peak = float(raw_image.max())
        if peak > white:
            raise ValueError(
                f"The image has values up to {peak:g}, above the white level {white:g}. "
                "Give the white level the data was recorded with "
                "(4095 for 12-bit, 65535 for 16-bit)."
            )
        return white
    if raw_image.dtype == np.uint8:
        return 255.0
    if np.issubdtype(raw_image.dtype, np.floating):
        low, high = float(raw_image.min()), float(raw_image.max())
        if low >= 0.0 and high <= 1.0:
            return 1.0
        raise ValueError(
            f"The calibration image is {raw_image.dtype} with values {low:g} to {high:g}; "
            "a float image must be in the range 0 to 1, or its white level must be given: "
            "pass white_level."
        )
    raise ValueError(
        f"The calibration image is {raw_image.dtype}; its white level is needed to know "
        "where a channel clips: pass white_level, 4095 for 12-bit data in a 16-bit file or "
        "65535 for full 16-bit."
    )


def _polar(
    img: np.ndarray, center: Tuple[float, float], radii: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """Resample img on a polar grid: rows are radii, columns are angles.

    Angles are counterclockwise from image +x with y up (x = cx + r cos, y = cy - r sin).
    """
    cy, cx = center
    xs = cx + radii[:, None] * np.cos(theta)[None, :]
    ys = cy - radii[:, None] * np.sin(theta)[None, :]
    return ndimage.map_coordinates(img, [ys, xs], order=1, mode="nearest")


def _edge_midpoint(profile: np.ndarray, predicted: int, half_window: int) -> Optional[float]:
    """Angular position (in profile samples) of the spoke nearest `predicted`.

    `profile` wraps around the circle. Within one spoke period either side of the
    prediction, the darkest sample on each side is a gap; the spoke is the plateau
    between them, and its position is the midpoint of the two crossings of
    half-height. Returns None when there is no clear spoke there.
    """
    n = len(profile)
    idx = np.arange(predicted - half_window, predicted + half_window + 1)
    v = profile[idx % n]
    mid = len(v) // 2
    left = int(np.argmin(v[:mid]))
    right = mid + int(np.argmin(v[mid:]))
    top = left + int(np.argmax(v[left : right + 1]))
    floor = 0.5 * (v[left] + v[right])
    if v[top] - floor < 0.05:
        return None
    level = 0.5 * (v[top] + floor)
    i = top
    while i > left and v[i] >= level:
        i -= 1
    x_left = i + (level - v[i]) / (v[i + 1] - v[i])
    i = top
    while i < right and v[i] >= level:
        i += 1
    x_right = i - 1 + (level - v[i - 1]) / (v[i] - v[i - 1])
    return float(idx[0] + 0.5 * (x_left + x_right))


def _periodic_pchip(hs: np.ndarray, angles: np.ndarray, sign: float):
    """Monotone cubic through (hs, angles), extended one hue cycle each way.

    One hue cycle (shifted hue + 1) is half a turn of orientation (angle + 180 in the
    direction the hue runs), so copies of the points one cycle either side make the
    curve continuous across the hue wrap.
    """
    from scipy.interpolate import PchipInterpolator

    knots_h = np.r_[hs - 1.0, hs, hs + 1.0]
    knots_a = np.r_[angles - sign * 180.0, angles, angles + sign * 180.0]
    return PchipInterpolator(knots_h, knots_a)


def _build_angle_table(
    hs: np.ndarray, angles: np.ndarray, sign: float
) -> Tuple[Optional[np.ndarray], float]:
    """Hue-to-angle table over shifted hue [0, 1], and its leave-one-out RMS error.

    `hs` must be sorted and `angles` unwrapped in that order. The table is None when the
    angles do not move in one direction with hue. The error estimate predicts each spoke
    from the others, which doubles the gap around it, so it overstates the error of the
    full table.
    """
    if len(hs) < 3 or sign == 0 or not np.all(np.diff(angles) * sign > 0):
        return None, float("nan")
    if not np.all(np.diff(hs) > 0):
        return None, float("nan")
    grid = np.linspace(0.0, 1.0, _LUT_SIZE)
    table = _periodic_pchip(hs, angles, sign)(grid)
    errors = []
    for i in range(len(hs)):
        keep = np.arange(len(hs)) != i
        if keep.sum() >= 3:
            errors.append(float(_periodic_pchip(hs[keep], angles[keep], sign)(hs[i])) - angles[i])
    rms = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    return table, rms


def _table_hue_to_angle(hue_shifted: np.ndarray, table: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, len(table))
    return np.interp(hue_shifted, grid, table)


def _table_angle_to_hue(angle: np.ndarray, table: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, len(table))
    if table[-1] < table[0]:
        table, grid = table[::-1], grid[::-1]
    low = table[0]
    wrapped = low + np.mod(np.asarray(angle, dtype=float) - low, 180.0)
    return np.interp(wrapped, table, grid)


@dataclass
class RadialSample:
    """Data for a single radial sample."""

    angle: float  # Orientation of the spoke's fitted axis, degrees in [0, 180)
    hue_mean: float  # Circular mean hue of the spoke core
    hue_std: float  # Circular standard deviation of hue
    n_samples: int  # Number of pixels the hue was read from
    n_clipped: int = 0  # Core pixels with a channel at the clip level
    line_rms_px: float = 0.0  # RMS distance of the spoke's edge midpoints from its axis
    hue_from_clipped: bool = False  # too few unclipped pixels; hue includes clipped ones


@dataclass
class RadialCalibrationResult:
    """Result of radial calibration."""

    # Straight-line fit: angle = inv_slope * hue_shifted + inv_intercept. Display
    # colormaps use it; hue_to_angle uses lut_angle when there is one.
    slope: float  # hue_shifted = slope * angle + intercept
    intercept: float
    inv_slope: float  # angle = inv_slope * hue_shifted + inv_intercept
    inv_intercept: float
    r_squared: float

    # Hue offset for unwrapping (hue_shifted = (hue_raw - hue_offset) % 1.0)
    hue_offset: float

    # Per-spoke data in angle order (hue_values are shifted)
    angles: np.ndarray
    hue_values: np.ndarray  # Shifted hue values
    samples: List[RadialSample]

    # Hub of the pattern
    center: Tuple[float, float]  # (y, x) pixel coordinates

    # Diagnostics
    warnings: List[str] = None  # List of warning messages

    # Hue-to-angle table: lut_angle[i] is the angle (degrees, not wrapped) at shifted
    # hue i / (len(lut_angle) - 1). None for files made before the table existed.
    lut_angle: Optional[np.ndarray] = None
    linear_rms_deg: float = float("nan")  # RMS angle error of the straight line at the spokes
    lut_rms_deg: float = float("nan")  # leave-one-spoke-out RMS error of the table
    radius_inner_px: float = float("nan")  # radii the spokes were measured between
    radius_outer_px: float = float("nan")

    def hue_to_angle(self, hue: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Convert raw hue value(s) to angle(s) in degrees.

        Args:
            hue: Raw hue value(s) in range [0, 1]

        Returns:
            Angle(s) in degrees [0, 180)
        """
        hue_shifted = (np.asarray(hue) - self.hue_offset) % 1.0
        if self.lut_angle is not None:
            angle = _table_hue_to_angle(hue_shifted, self.lut_angle)
        else:
            angle = self.inv_slope * hue_shifted + self.inv_intercept
        return np.mod(angle, 180.0)

    def angle_to_hue(self, angle: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Convert angle(s) to raw hue value(s).

        Args:
            angle: Angle(s) in degrees

        Returns:
            Raw hue value(s) in range [0, 1]
        """
        if self.lut_angle is not None:
            hue_shifted = _table_angle_to_hue(angle, self.lut_angle)
        else:
            hue_shifted = self.slope * np.asarray(angle) + self.intercept
        return (hue_shifted + self.hue_offset) % 1.0

    def save(self, path: Union[str, Path]) -> None:
        """Save calibration to NPZ file."""
        np.savez(
            path,
            slope=self.slope,
            intercept=self.intercept,
            inv_slope=self.inv_slope,
            inv_intercept=self.inv_intercept,
            r_squared=self.r_squared,
            hue_offset=self.hue_offset,
            angles=self.angles,
            hue_values=self.hue_values,
            center=np.array(self.center, dtype=float),
            linear_rms_deg=self.linear_rms_deg,
            lut_rms_deg=self.lut_rms_deg,
            **({} if self.lut_angle is None else {"lut_angle": np.asarray(self.lut_angle)}),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RadialCalibrationResult":
        """Load calibration from NPZ file."""
        data = np.load(path)
        return cls(
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            inv_slope=float(data["inv_slope"]),
            inv_intercept=float(data["inv_intercept"]),
            r_squared=float(data["r_squared"]),
            hue_offset=float(data["hue_offset"]),
            angles=data["angles"],
            hue_values=data["hue_values"],
            samples=[],
            center=tuple(float(v) for v in data["center"]),
            lut_angle=data["lut_angle"] if "lut_angle" in data.files else None,
            linear_rms_deg=(
                float(data["linear_rms_deg"]) if "linear_rms_deg" in data.files else float("nan")
            ),
            lut_rms_deg=float(data["lut_rms_deg"]) if "lut_rms_deg" in data.files else float("nan"),
        )

    def check_quality(
        self,
        expected_spokes: int,
        min_r_squared: float = 0.95,
    ) -> List[str]:
        """Check calibration quality and return warning strings.

        The caller decides what to do with warnings (log them, display them,
        abort, etc.). This method only identifies issues.

        Args:
            expected_spokes: Expected number of spokes in the sunburst pattern
            min_r_squared: Minimum acceptable R-squared value (default 0.95)

        Returns:
            List of warning strings (empty if quality is acceptable)
        """
        warnings = []
        spokes_detected = len(self.samples)

        if spokes_detected < expected_spokes:
            warnings.append(
                f"Expected {expected_spokes} spokes but found {spokes_detected}. "
                "Consider repositioning slide or adjusting detection thresholds."
            )

        if self.r_squared < min_r_squared:
            warnings.append(
                f"R-squared ({self.r_squared:.4f}) is below {min_r_squared}. "
                "Calibration may be inaccurate. Check for slide positioning "
                "or detection issues."
            )

        return warnings

    def save_plot(
        self,
        output_path: Union[str, Path, None],
        image: np.ndarray,
        calibrator: "RadialCalibrator",
        extra_info: Optional[Dict[str, str]] = None,
        dpi: int = 150,
        white_level: Optional[float] = None,
    ) -> None:
        """Create and save a calibration visualization plot.

        Creates a 2x2 plot showing:
        - The pattern with the hub and each spoke's measured axis
        - Foreground mask (B&W threshold visualization)
        - Color-coded scatter plot with regression line and hue colorbar
        - Calibration info text with optional extra metadata

        When output_path is None, displays the plot interactively using
        plt.show(). When a path is given, saves to file using the Agg
        backend.

        Args:
            output_path: Path to save the plot, or None for interactive display
            image: Original calibration image (RGB, uint8 or float)
            calibrator: RadialCalibrator instance (used for threshold and
                radius parameters)
            extra_info: Optional dict of display-only metadata to show in
                the info panel (e.g. {"Exposure R": "50 ms"})
            dpi: DPI for saved images (default 150, ignored for interactive)
            white_level: Full-scale value of the image; needed unless it is uint8 or
                float 0..1 (see RadialCalibrator.calibrate)
        """
        import matplotlib

        if output_path is not None:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt_local
        import matplotlib.colors as mcolors_local
        from skimage import color as skcolor

        fig, axes = plt_local.subplots(2, 2, figsize=(14, 14))

        # Normalize image to uint8 for display and HSV conversion
        img_uint8 = RadialCalibrator._to_uint8(image, white_level)

        # --- Plot 1: the pattern, zoomed, with each spoke's measured axis ---
        ax1 = axes[0, 0]
        ax1.imshow(img_uint8)
        cy, cx = self.center
        r_in = (
            self.radius_inner_px if np.isfinite(self.radius_inner_px) else calibrator.radius_inner
        )
        r_out = (
            self.radius_outer_px if np.isfinite(self.radius_outer_px) else calibrator.radius_outer
        )
        ax1.plot(cx, cy, "w+", markersize=12, markeredgewidth=1.5)
        for sample in self.samples:
            t = np.radians(sample.angle)
            for side in (1.0, -1.0):
                xs = cx + side * np.array([r_in, r_out]) * np.cos(t)
                ys = cy - side * np.array([r_in, r_out]) * np.sin(t)
                ax1.plot(xs, ys, "-", color="white", linewidth=1.6)
                ax1.plot(xs, ys, "-", color="black", linewidth=0.6)
        span = 1.25 * r_out
        ax1.set_xlim(cx - span, cx + span)
        ax1.set_ylim(cy + span, cy - span)
        ax1.set_title(f"Spoke axes ({len(self.samples)} spokes, hub y={cy:.1f}, x={cx:.1f})")
        ax1.axis("off")

        # --- Plot 2: Foreground mask ---
        ax2 = axes[0, 1]
        hsv_img = skcolor.rgb2hsv(img_uint8)
        foreground_mask = (hsv_img[:, :, 1] > calibrator.saturation_threshold) & (
            hsv_img[:, :, 2] > calibrator.value_threshold
        )
        ax2.imshow(foreground_mask, cmap="gray")
        ax2.plot(cx, cy, "r+", markersize=15, markeredgewidth=2)
        ax2.set_title(
            f"Foreground Mask (sat>{calibrator.saturation_threshold}, "
            f"val>{calibrator.value_threshold})"
        )
        ax2.axis("off")

        # --- Plot 3: Color-coded scatter plot ---
        ax3 = axes[1, 0]
        raw_hue_values = np.array([s.hue_mean for s in self.samples])

        # Check for saturation warnings
        for i, (shifted_hue, angle) in enumerate(zip(self.hue_values, self.angles)):
            raw_hue = raw_hue_values[i]
            hsv_color = np.array([[[raw_hue, 1.0, 1.0]]])
            rgb_color = mcolors_local.hsv_to_rgb(hsv_color)[0, 0]
            # X: this spoke's hue had to include clipped pixels
            clipped = self.samples[i].hue_from_clipped
            marker = "X" if clipped else "o"
            edge_color = "red" if clipped else "black"
            ax3.scatter(
                shifted_hue,
                angle,
                s=100,
                c=[rgb_color],
                edgecolors=edge_color,
                linewidths=2,
                marker=marker,
                zorder=5,
            )

        hue_line = np.linspace(0, 1, 100)
        predicted_angles = self.inv_slope * hue_line + self.inv_intercept
        ax3.plot(
            hue_line,
            predicted_angles,
            "--",
            color="gray",
            linewidth=1.5,
            label=f"straight line (RMS {self.linear_rms_deg:.1f} deg, R^2={self.r_squared:.4f})",
        )
        curve = predicted_angles
        if self.lut_angle is not None:
            grid = np.linspace(0, 1, len(self.lut_angle))
            curve = self.lut_angle
            ax3.plot(
                grid,
                self.lut_angle,
                "r-",
                linewidth=2,
                label=f"hue-to-angle table (used; est. error {self.lut_rms_deg:.1f} deg)",
            )
        ax3.set_xlabel("Shifted Hue Value")
        ax3.set_ylabel("Angle (degrees)")
        ax3.set_title("Hue to Angle Calibration")
        ax3.legend(loc="best", fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 1)
        low = min(float(np.min(curve)), float(np.min(self.angles)))
        high = max(float(np.max(curve)), float(np.max(self.angles)))
        ax3.set_ylim(low - 5, high + 5)

        # --- Plot 4: Calibration info text ---
        ax4 = axes[1, 1]
        ax4.axis("off")
        info_text = (
            f"Radial Calibration Results\n"
            f"{'=' * 35}\n\n"
            f"Spokes measured: {len(self.samples)}\n"
            f"Hub: y={self.center[0]:.1f}, x={self.center[1]:.1f}\n"
            f"Hue offset: {self.hue_offset:.4f}\n\n"
            f"Hue -> angle: "
            f"{'table through the spokes' if self.lut_angle is not None else 'straight line'}\n"
            f"  table error estimate: {self.lut_rms_deg:.2f} deg RMS (leave one spoke out)\n"
            f"  straight line error:  {self.linear_rms_deg:.2f} deg RMS, "
            f"R-squared {self.r_squared:.6f}\n\n"
            f"Straight line (hue -> angle):\n"
            f"  angle = {self.inv_slope:.4f} * hue + "
            f"{self.inv_intercept:.4f}\n\n"
            f"Straight line (angle -> hue):\n"
            f"  hue = {self.slope:.6f} * angle + "
            f"{self.intercept:.4f}\n\n"
            f"Measured between r={r_in:.0f} and r={r_out:.0f} px\n"
        )

        if extra_info:
            info_text += "\nImaging Settings:\n"
            for key, value in extra_info.items():
                info_text += f"  {key}: {value}\n"

        if self.warnings:
            info_text += f"\nWarnings: {len(self.warnings)}\n"
            for w in self.warnings:
                info_text += textwrap.fill(
                    w, width=90, initial_indent="  - ", subsequent_indent="    "
                )
                info_text += "\n"

        info_text += "\nCalibration file saved for use in PPM analysis."

        ax4.text(
            0.1,
            0.9,
            info_text,
            transform=ax4.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
            bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
        )

        # Finalize layout BEFORE adding the colorbar so get_position()
        # returns accurate coordinates
        plt_local.tight_layout()
        plt_local.subplots_adjust(bottom=0.08)

        # Add shifted rainbow colorbar below the scatter plot
        add_shifted_hue_colorbar(ax3, self.hue_offset)

        if output_path is not None:
            plt_local.savefig(str(output_path), dpi=dpi, bbox_inches="tight")
            plt_local.close(fig)
        else:
            plt_local.show()


class RadialCalibrator:
    """Calibrator using radial sampling for connected sunburst patterns.

    This approach samples hue values along radial lines from the center of
    the sunburst pattern, which works better than region segmentation when
    spokes connect at the center.

    Example:
        >>> calibrator = RadialCalibrator(n_spokes=16)
        >>> result = calibrator.calibrate("calibration_slide.tif")
        >>> print(f"R-squared: {result.r_squared:.4f}")
        >>> result.save("calibration.npz")
    """

    def __init__(
        self,
        n_spokes: int = 16,
        radius_inner: int = 30,
        radius_outer: int = 150,
        saturation_threshold: float = 0.2,
        value_threshold: float = 0.2,
        min_samples_per_angle: int = 5,
    ):
        """Initialize the radial calibrator.

        Args:
            n_spokes: Number of unique orientations in the sunburst (default 16).
                      This gives 17 spokes from horizontal to horizontal INCLUDING
                      both endpoints. Angles sampled at 180/n_spokes = 11.25 deg intervals.
            radius_inner: Smallest radius to measure at (pixels from center). Raised to
                30% of the pattern radius if smaller.
            radius_outer: Largest radius to measure at. Lowered to 90% of the pattern
                radius if larger.
            saturation_threshold: Minimum saturation to sample a pixel
            value_threshold: Minimum value (brightness) to sample a pixel
            min_samples_per_angle: Minimum pixels needed to measure a spoke's hue
        """
        self.n_spokes = n_spokes
        self.radius_inner = radius_inner
        self.radius_outer = radius_outer
        self.saturation_threshold = saturation_threshold
        self.value_threshold = value_threshold
        self.min_samples_per_angle = min_samples_per_angle

    def save_detection_mask(
        self,
        image: np.ndarray,
        output_path: Union[str, Path],
        dpi: int = 150,
        white_level: Optional[float] = None,
    ) -> None:
        """Save a debug visualization of the foreground detection mask.

        Creates a 2x2 figure showing the original image, raw foreground mask,
        cleaned connected-component labels, and an overlay of detected regions
        on the original. Useful for troubleshooting when spoke detection fails.

        Uses the same HSV saturation and value thresholds configured on this
        calibrator instance.

        Args:
            image: Original RGB image (uint8 or float)
            output_path: Path to save the mask visualization PNG
            dpi: DPI for the saved image (default 150)
            white_level: Full-scale value of the image; needed unless it is uint8 or
                float 0..1 (see calibrate)
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_local
        from skimage import color as skcolor, morphology as skmorph, measure
        from scipy import ndimage as ndi

        # Normalize to uint8
        img_uint8 = RadialCalibrator._to_uint8(image, white_level)

        hsv = skcolor.rgb2hsv(img_uint8)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Create foreground mask using same thresholds as calibration
        foreground_mask = (sat > self.saturation_threshold) & (val > self.value_threshold)

        # Clean up mask
        try:
            foreground_clean = skmorph.remove_small_objects(foreground_mask, min_size=100)
            foreground_clean = skmorph.remove_small_holes(foreground_clean, area_threshold=500)
            foreground_clean = ndi.median_filter(foreground_clean.astype(np.uint8), size=5).astype(
                bool
            )
        except Exception:
            foreground_clean = foreground_mask

        labels = measure.label(foreground_clean)
        n_regions = labels.max()

        fig, axes = plt_local.subplots(2, 2, figsize=(14, 12))

        axes[0, 0].imshow(img_uint8)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(foreground_mask, cmap="gray")
        axes[0, 1].set_title(
            f"Foreground Mask (sat>{self.saturation_threshold}, " f"val>{self.value_threshold})"
        )
        axes[0, 1].axis("off")

        axes[1, 0].imshow(labels, cmap="nipy_spectral")
        axes[1, 0].set_title(f"Detected Regions: {n_regions} found")
        axes[1, 0].axis("off")

        overlay = img_uint8.copy()
        overlay[foreground_clean, 1] = np.minimum(255, overlay[foreground_clean, 1] + 100)
        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title("Overlay (detected regions highlighted)")
        axes[1, 1].axis("off")

        fig.suptitle(
            f"Detection Debug - Saturation threshold: "
            f"{self.saturation_threshold}, "
            f"Value threshold: {self.value_threshold}\n"
            f"Regions found: {n_regions} "
            f"(need at least 3 for calibration)",
            fontsize=12,
        )

        plt_local.tight_layout()
        plt_local.savefig(str(output_path), dpi=dpi, bbox_inches="tight")
        plt_local.close(fig)

    def calibrate(
        self,
        image_path: Union[str, Path],
        center: Optional[Tuple[float, float]] = None,
        debug_plot: bool = False,
        roi: Optional[Tuple[int, int, int, int]] = None,
        white_level: Optional[float] = None,
    ) -> RadialCalibrationResult:
        """Perform radial calibration on a sunburst slide image.

        Args:
            image_path: Path to calibration slide image
            center: Optional (y, x) starting point for the hub. It is refined from the
                spokes either way; if None, it is auto-detected.
            debug_plot: If True, show debug visualization
            roi: Optional region of interest (y1, y2, x1, x2) to restrict search
            white_level: Full-scale value of the image (4095 for 12-bit data in a
                16-bit file, 65535 for full 16-bit). When None, the significant bits an
                OME-TIFF records are used; failing that, only an 8-bit image or a float
                image in 0..1 is accepted.

        Returns:
            RadialCalibrationResult with the hue-to-angle table, the linear fit and the
            per-spoke measurements

        Raises:
            ValueError: when a pixel is above the white level, or the image is not
                8-bit or float 0..1 and no white level is given or recorded
        """
        raw_image = self._load_raw_image(image_path)
        white_level = resolve_white_level(image_path, white_level)
        clip_level = _clip_level(raw_image, white_level)
        # A float image keeps its own scaling rule unless a white level is stated.
        is_integer = np.issubdtype(raw_image.dtype, np.integer)
        image = self._to_uint8(raw_image, clip_level if is_integer else white_level)
        clipped = (raw_image >= clip_level).any(axis=2)

        hsv = color.rgb2hsv(image)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        warnings: List[str] = []
        # A supplied point (an operator's click) is only a hint: the hub is taken from
        # the spoke edges near it.
        center = self._find_center(saturation, roi, near=center)

        r_in, r_out, radius_warning = self._sampling_annulus(saturation, center)
        if radius_warning:
            warnings.append(radius_warning)

        center, lines = self._locate_spokes(saturation, center, r_in, r_out)
        samples, clip_warning = self._spoke_hues(
            hue, saturation, value, raw_image, clipped, clip_level, center, lines, r_in, r_out
        )
        if clip_warning:
            warnings.append(clip_warning)

        if len(samples) < 3:
            raise ValueError(
                f"Only {len(samples)} spokes could be measured. Need at least 3 for calibration."
            )

        warnings.extend(self._spoke_warnings(samples))
        result = self._fit_regression(samples, center, warnings)
        result.radius_inner_px = float(r_in)
        result.radius_outer_px = float(r_out)

        if debug_plot:
            self._plot_debug(image, hue, samples, result, center)

        return result

    @staticmethod
    def _to_uint8(raw_image: np.ndarray, white_level: Optional[float] = None) -> np.ndarray:
        """Scale an RGB image of any integer or float type to uint8 for HSV conversion.

        Args:
            raw_image: Image as loaded
            white_level: Full-scale value of the image, or None (see _clip_level)
        """
        if raw_image.dtype == np.uint8 and (white_level is None or float(white_level) == 255.0):
            return raw_image
        if (
            white_level is None
            and np.issubdtype(raw_image.dtype, np.floating)
            and raw_image.max() <= 1.0
        ):
            return np.clip(raw_image * 255.0, 0, 255).astype(np.uint8)
        scaled = raw_image.astype(np.float64) * (255.0 / _clip_level(raw_image, white_level))
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)

    def _load_raw_image(self, path: Union[str, Path]) -> np.ndarray:
        """Load raw image without normalization for saturation checking."""
        path = Path(path)

        try:
            import tifffile

            image = tifffile.imread(str(path))
        except Exception:
            image = imread(str(path))

        # Handle multi-channel TIFF
        if image.ndim == 3:
            if image.shape[0] == 3 and image.shape[2] != 3:
                image = np.moveaxis(image, 0, -1)
            elif image.shape[2] == 4:
                image = image[:, :, :3]
        elif image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        return image

    def _find_center(
        self,
        saturation: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        near: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """Starting estimate of the hub, from the directions of the spoke edges.

        Every spoke edge points at the hub. Each strong edge pixel casts votes along its
        edge direction, and the hub is where the votes pile up. Edges that do not point
        at a common point (the grating bars beside the sunburst, the rim) spread their
        votes and do not form a peak. This works at any magnification; _locate_spokes
        refines the result to a fraction of a pixel.

        Args:
            saturation: Saturation channel
            roi: Optional (y1, y2, x1, x2) limiting which edges vote
            near: Optional (y, x) hint; the peak is taken within _HUB_HINT_RADIUS_PX of it

        Returns:
            (y, x) hub estimate
        """
        h, w = saturation.shape
        smooth = ndimage.gaussian_filter(saturation, 1.5)
        gx = ndimage.sobel(smooth, axis=1)
        gy = ndimage.sobel(smooth, axis=0)
        magnitude = np.hypot(gx, gy)
        if roi is not None:
            y1, y2, x1, x2 = roi
            limited = np.zeros_like(magnitude)
            limited[y1:y2, x1:x2] = magnitude[y1:y2, x1:x2]
            magnitude = limited
        strong = magnitude > max(np.percentile(magnitude, 97), 1e-6)
        ys, xs = np.nonzero(strong)
        if ys.size == 0:
            return (h / 2.0, w / 2.0)
        if ys.size > _HUB_VOTE_EDGES:
            pick = np.random.default_rng(0).choice(ys.size, _HUB_VOTE_EDGES, replace=False)
            ys, xs = ys[pick], xs[pick]
        along_x = -gy[ys, xs] / magnitude[ys, xs]
        along_y = gx[ys, xs] / magnitude[ys, xs]
        reach = int(0.5 * min(h, w))
        steps = np.arange(-reach, reach + 1, 1.0)
        votes = np.zeros((h, w))
        for chunk in np.array_split(np.arange(ys.size), max(1, ys.size // 2000)):
            vx = np.rint(xs[chunk, None] + steps[None, :] * along_x[chunk, None]).astype(int)
            vy = np.rint(ys[chunk, None] + steps[None, :] * along_y[chunk, None]).astype(int)
            inside = (vx >= 0) & (vx < w) & (vy >= 0) & (vy < h)
            np.add.at(votes, (vy[inside], vx[inside]), 1.0)
        votes = ndimage.gaussian_filter(votes, 3.0)
        if near is not None:
            hy, hx = float(near[0]), float(near[1])
            yy, xx = np.ogrid[:h, :w]
            votes = np.where((yy - hy) ** 2 + (xx - hx) ** 2 <= _HUB_HINT_RADIUS_PX**2, votes, -1.0)
            if votes.max() <= 0:
                return (hy, hx)
        y, x = np.unravel_index(int(np.argmax(votes)), votes.shape)
        return (float(y), float(x))

    def _sampling_annulus(
        self,
        saturation: np.ndarray,
        center: Tuple[float, float],
    ) -> Tuple[float, float, Optional[str]]:
        """Choose the radii to measure between, from the size of the pattern.

        The configured radius_inner / radius_outer are kept as limits, but clamped to
        30-90% of the pattern radius: near the hub the spokes blur into each other, and
        past the rim the line would sample background.

        Returns:
            (inner radius px, outer radius px, warning or None)
        """
        h, w = saturation.shape
        cy, cx = center
        max_r = int(min(cy, cx, h - 1 - cy, w - 1 - cx))
        if max_r < 20:
            return float(self.radius_inner), float(self.radius_outer), None
        radii = np.arange(5, max_r, 1.0)
        theta = np.radians(np.arange(0.0, 360.0, 1.0))
        profile = _polar(saturation, center, radii, theta).mean(axis=1)
        background = float(np.median(profile[-max(5, len(profile) // 5) :]))
        foreground = float(np.percentile(profile, 90))
        if foreground - background < 0.05:
            return float(self.radius_inner), float(self.radius_outer), None
        level = background + 0.5 * (foreground - background)
        start = int(np.argmax(profile))
        outside = np.nonzero(profile[start:] < level)[0]
        if outside.size == 0:
            return float(self.radius_inner), float(self.radius_outer), None
        pattern_r = float(radii[start + outside[0]])

        r_in = max(float(self.radius_inner), _INNER_FRACTION * pattern_r)
        r_out = min(float(self.radius_outer), _OUTER_FRACTION * pattern_r)
        if r_out - r_in >= 4 * _BAND_PX:
            return r_in, r_out, None
        r_in, r_out = _INNER_FRACTION * pattern_r, _OUTER_FRACTION * pattern_r
        return (
            r_in,
            r_out,
            f"RADII: the configured sampling radii ({self.radius_inner}-{self.radius_outer} px) "
            f"do not fit the pattern (radius {pattern_r:.0f} px); measured between "
            f"{r_in:.0f} and {r_out:.0f} px instead.",
        )

    def _locate_spokes(
        self,
        saturation: np.ndarray,
        center: Tuple[float, float],
        r_in: float,
        r_out: float,
    ) -> Tuple[Tuple[float, float], List[Tuple[float, float, int]]]:
        """Find the hub and the axis of every spoke.

        Each spoke and the one opposite it lie on one line through the hub. For every
        band of radii, the spoke's angular position is the midpoint between its two
        half-height edges (a spoke is a flat-topped plateau, so its brightest point is
        not a reliable center). A straight line is fitted through those midpoints from
        both halves; its direction is the spoke's orientation, independent of where the
        hub is assumed to be. The hub is then the point closest to all of those lines,
        and the search repeats from there until the hub stops moving.

        Returns:
            (hub (y, x), list of (orientation deg in [0, 180), line fit RMS px, points))
        """
        n = self.n_spokes
        n_theta = int(round(360.0 / _ANGLE_STEP_DEG))
        theta = np.radians(np.arange(n_theta) * _ANGLE_STEP_DEG)
        period_deg = 180.0 / n
        half_window = int(round(period_deg / _ANGLE_STEP_DEG))
        start = (float(center[0]), float(center[1]))
        lines: List[Tuple[float, float, int]] = []
        # A hub error shifts a spoke's apparent angle most at small radii, so start on
        # the outer half of the ring and use all of it once the hub has settled.
        coarse = True

        for _ in range(_MAX_CENTER_ITERATIONS):
            cy, cx = center
            radii = np.arange(0.5 * (r_in + r_out) if coarse else r_in, r_out, 1.0)
            n_bands = len(radii) // _BAND_PX
            polar = _polar(saturation, center, radii, theta)
            # The spokes repeat 2n times around the circle; the phase of that harmonic
            # places every spoke to within a degree or two.
            harmonic = np.fft.rfft(polar.mean(axis=0))[2 * n]
            first_deg = np.degrees((-np.angle(harmonic) / (2 * n)) % np.radians(2 * period_deg))
            predicted = [
                int(round((first_deg + k * period_deg) / _ANGLE_STEP_DEG)) % n_theta
                for k in range(2 * n)
            ]
            bands = [
                ndimage.gaussian_filter1d(
                    polar[b * _BAND_PX : (b + 1) * _BAND_PX].mean(axis=0), 2.0, mode="wrap"
                )
                for b in range(n_bands)
            ]
            band_radii = [radii[b * _BAND_PX : (b + 1) * _BAND_PX].mean() for b in range(n_bands)]

            fitted = []
            for k in range(n):
                points = []
                for spoke in (predicted[k], predicted[k + n]):
                    for profile, r in zip(bands, band_radii):
                        pos = _edge_midpoint(profile, spoke, half_window)
                        if pos is None:
                            continue
                        a = np.radians(pos * _ANGLE_STEP_DEG)
                        points.append((cx + r * np.cos(a), cy - r * np.sin(a)))
                if len(points) < max(4, n_bands // 2):
                    continue
                pts = np.asarray(points)
                mean = pts.mean(axis=0)
                dev = pts - mean
                _, vecs = np.linalg.eigh(dev.T @ dev)
                direction = vecs[:, 1]
                normal = np.array([-direction[1], direction[0]])
                rms = float(np.sqrt(np.mean((dev @ normal) ** 2)))
                fitted.append((mean, direction, rms, len(pts)))

            if len(fitted) < 2:
                break
            a_mat = np.zeros((2, 2))
            b_vec = np.zeros(2)
            for mean, direction, _, _ in fitted:
                proj = np.eye(2) - np.outer(direction, direction)
                a_mat += proj
                b_vec += proj @ mean
            new_x, new_y = np.linalg.solve(a_mat, b_vec)
            lines = [
                (float(np.degrees(np.arctan2(-d[1], d[0])) % 180.0), rms, count)
                for _, d, rms, count in fitted
            ]
            if np.hypot(new_x - start[1], new_y - start[0]) > r_out:
                # Ran away from the pattern: keep the last hub that was inside it.
                break
            shift = float(np.hypot(new_x - cx, new_y - cy))
            center = (float(new_y), float(new_x))
            if coarse:
                coarse = shift >= 1.0
            elif shift < _CENTER_TOLERANCE_PX:
                break

        lines.sort(key=lambda line: line[0])
        return center, lines

    def _spoke_hues(
        self,
        hue: np.ndarray,
        saturation: np.ndarray,
        value: np.ndarray,
        raw_image: np.ndarray,
        clipped: np.ndarray,
        clip_level: float,
        center: Tuple[float, float],
        lines: List[Tuple[float, float, int]],
        r_in: float,
        r_out: float,
    ) -> Tuple[List[RadialSample], Optional[str]]:
        """Read each spoke's hue from the core of the spoke, both halves.

        Only pixels within +/-20% of the spoke period of the fitted axis are used, so
        the blurred edges, where the spoke color mixes with the background, are left
        out. A pixel with any channel at the clip level has a distorted hue; those are
        left out too whenever the spoke has enough unclipped pixels.
        """
        cy, cx = center
        h, w = hue.shape
        pad = int(np.ceil(r_out)) + 2
        y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
        x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - cx, yy - cy
        r = np.hypot(dx, dy)
        ring = (r >= r_in) & (r <= r_out)
        foreground = (saturation[y0:y1, x0:x1] > self.saturation_threshold) & (
            value[y0:y1, x0:x1] > self.value_threshold
        )
        hue_crop = hue[y0:y1, x0:x1]
        clip_crop = clipped[y0:y1, x0:x1]
        raw_crop = raw_image[y0:y1, x0:x1]
        half_width = np.maximum(1.0, _CORE_FRACTION * np.radians(180.0 / self.n_spokes) * r)
        min_unclipped = max(self.min_samples_per_angle, _MIN_UNCLIPPED_PIXELS)

        samples: List[RadialSample] = []
        core_total = 0
        core_clipped = 0
        by_channel = np.zeros(3, dtype=int)
        clipped_spokes = []
        for orientation, rms, _ in lines:
            t = np.radians(orientation)
            core = ring & foreground & (np.abs(dx * np.sin(t) + dy * np.cos(t)) <= half_width)
            n_core = int(core.sum())
            if n_core < self.min_samples_per_angle:
                continue
            n_clip = int((core & clip_crop).sum())
            core_total += n_core
            core_clipped += n_clip
            by_channel += (raw_crop[core] >= clip_level).sum(axis=0)
            use = core & ~clip_crop
            from_clipped = int(use.sum()) < min_unclipped and n_clip > 0
            if from_clipped:
                use = core
                clipped_spokes.append(orientation)
            values = hue_crop[use]
            samples.append(
                RadialSample(
                    angle=orientation,
                    hue_mean=_circular_hue_mean(values),
                    hue_std=_circular_hue_std(values),
                    n_samples=int(values.size),
                    n_clipped=n_clip,
                    line_rms_px=rms,
                    hue_from_clipped=from_clipped,
                )
            )

        warning = None
        if core_clipped:
            pct = 100.0 * core_clipped / max(core_total, 1)
            warning = (
                f"SATURATION: {core_clipped}/{core_total} spoke pixels ({pct:.1f}%) are clipped "
                f"(R:{by_channel[0]}, G:{by_channel[1]}, B:{by_channel[2]}). A clipped pixel "
                "has the wrong hue, so the hues come from the unclipped pixels. Lower the "
                "exposure until no channel clips."
            )
            if clipped_spokes:
                listed = ", ".join(f"{a:.1f}" for a in clipped_spokes)
                warning += (
                    f" Spokes at {listed} deg had too few unclipped pixels and used clipped ones."
                )
        return samples, warning

    def _spoke_warnings(self, samples: List[RadialSample]) -> List[str]:
        """Flag spokes whose measurement looks unreliable."""
        warnings = []
        period = 180.0 / self.n_spokes
        if len(samples) < self.n_spokes:
            warnings.append(
                f"MISSING_SPOKES: measured {len(samples)} of {self.n_spokes} spoke orientations."
            )
        angles = np.array([s.angle for s in samples])
        # Distance of each spoke from an evenly spaced grid fitted to all of them
        phase = np.angle(np.exp(1j * np.radians(angles) * (360.0 / period)).mean())
        grid_offset = np.degrees(phase) * period / 360.0
        off_grid = (angles - grid_offset + period / 2.0) % period - period / 2.0
        # Pixels in the spoke core, clipped or not: a low count means a faint spoke
        core = [s.n_samples if s.hue_from_clipped else s.n_samples + s.n_clipped for s in samples]
        median_n = float(np.median(core))
        for sample, n_core, dev in zip(samples, core, off_grid):
            if abs(dev) > _SPACING_TOLERANCE_DEG:
                warnings.append(
                    f"SPOKE_SPACING: spoke at {sample.angle:.1f} deg is {dev:+.1f} deg off the "
                    f"{period:.2f} deg spacing of the others. It may be mis-detected."
                )
            if sample.line_rms_px > _LINE_RMS_TOLERANCE_PX:
                warnings.append(
                    f"SPOKE_FIT: spoke at {sample.angle:.1f} deg is not straight "
                    f"(RMS {sample.line_rms_px:.1f} px from its fitted axis)."
                )
            if n_core < 0.5 * median_n:
                warnings.append(
                    f"LOW_SAMPLES: spoke at {sample.angle:.1f} deg has only {n_core} "
                    f"pixels (median {median_n:.0f}). Spoke may be faded/missing."
                )
            if sample.hue_std > 0.1:
                warnings.append(
                    f"HIGH_VARIANCE: spoke at {sample.angle:.1f} deg has hue std="
                    f"{sample.hue_std:.3f}. Measurement may be unreliable."
                )
        return warnings

    def _fit_regression(
        self,
        samples: List[RadialSample],
        center: Tuple[float, float],
        warnings: Optional[List[str]] = None,
    ) -> RadialCalibrationResult:
        """Build the hue-to-angle table and the linear fit from the measured spokes.

        The hue offset is placed in the widest gap between the spokes' hues, so the
        shifted hue runs continuously across all spokes. The angles are unwrapped in that
        hue order. Through those points:

        - a straight line (slope, intercept, r_squared), kept for display colormaps;
        - a monotone cubic (PCHIP) table, periodic over one hue cycle, which is what
          hue_to_angle uses. The hue does not change at a constant rate with angle, so
          the straight line alone is several degrees off between some spokes.
        """
        if warnings is None:
            warnings = []
        raw_hues = np.array([s.hue_mean for s in samples])
        angles_raw = np.array([s.angle for s in samples])

        order = np.argsort(raw_hues)
        sorted_hues = raw_hues[order]
        gaps = np.diff(np.r_[sorted_hues, sorted_hues[0] + 1.0])
        widest = int(np.argmax(gaps))
        hue_offset = float((sorted_hues[widest] + gaps[widest] / 2.0) % 1.0)

        shifted = (raw_hues - hue_offset) % 1.0
        by_hue = np.argsort(shifted)
        hs = shifted[by_hue]
        angles = np.unwrap(angles_raw[by_hue], period=180.0)
        # Unwrapping can leave the run anywhere; move it by whole half-turns to sit
        # around 90 deg. hue_to_angle wraps to [0, 180) either way.
        angles = angles + 180.0 * np.round((90.0 - angles.mean()) / 180.0)

        inv_slope, inv_intercept = np.polyfit(hs, angles, 1)
        predicted = np.polyval([inv_slope, inv_intercept], hs)
        ss_res = float(np.sum((angles - predicted) ** 2))
        ss_tot = float(np.sum((angles - angles.mean()) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        linear_rms = float(np.sqrt(ss_res / len(angles)))
        slope, intercept = np.polyfit(angles, hs, 1)

        lut, lut_rms = _build_angle_table(hs, angles, float(np.sign(inv_slope)))
        if lut is None:
            warnings.append(
                "NOT_MONOTONIC: the spoke hues do not change in one direction with angle, so "
                "no hue-to-angle table was made; angles use the straight-line fit."
            )

        # Report the spokes in angle order
        by_angle = np.argsort(angles)
        ordered_samples = [samples[by_hue[i]] for i in by_angle]

        return RadialCalibrationResult(
            slope=float(slope),
            intercept=float(intercept),
            inv_slope=float(inv_slope),
            inv_intercept=float(inv_intercept),
            r_squared=float(r_squared),
            hue_offset=hue_offset,
            angles=angles[by_angle],
            hue_values=hs[by_angle],
            samples=ordered_samples,
            center=center,
            warnings=warnings,
            lut_angle=lut,
            linear_rms_deg=linear_rms,
            lut_rms_deg=lut_rms,
        )

    def _plot_debug(
        self,
        image: np.ndarray,
        hue: np.ndarray,
        samples: List[RadialSample],
        result: RadialCalibrationResult,
        center: Tuple[float, float],
    ) -> None:
        """Create debug visualization with ROYGBIV color indicators.

        Delegates to result.save_plot() with output_path=None for
        interactive display.
        """
        result.save_plot(output_path=None, image=image, calibrator=self)

    def _add_shifted_hue_colorbar(self, ax, hue_offset: float) -> None:
        """Add a rainbow colorbar shifted by hue_offset.

        Delegates to the module-level function.

        Args:
            ax: Matplotlib axes
            hue_offset: Hue offset to shift the colorbar
        """
        add_shifted_hue_colorbar(ax, hue_offset)


def calibrate_radial(
    image_path: Union[str, Path],
    n_spokes: int = 16,
    debug: bool = False,
    white_level: Optional[float] = None,
) -> RadialCalibrationResult:
    """Convenience function for radial calibration.

    Args:
        image_path: Path to calibration slide image
        n_spokes: Number of spoke orientations in the sunburst pattern
        debug: Show debug plot
        white_level: Full-scale value of the image, or None (see RadialCalibrator.calibrate)

    Returns:
        RadialCalibrationResult
    """
    calibrator = RadialCalibrator(n_spokes=n_spokes)
    return calibrator.calibrate(image_path, debug_plot=debug, white_level=white_level)
