# Changelog

All notable changes to the PPM Library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.9.0] - 2026-12-23

### Changed

- **Signature change: the polarizer calibration has no default exposure.**
  `PolarizerCalibrationUtils.calibrate_hardware_offset_two_stage` and
  `calibrate_hardware_offset_with_stability_check` used to run at 10 ms when the caller gave
  no `exposure_ms`. The crossed-polarizer minimum they find depends on the exposure, so a
  value nobody chose is not a safe default. `exposure_ms` is now a required keyword
  argument of both; a call without it raises `TypeError` before the hardware is touched. In
  `calibrate_hardware_offset_two_stage` the arguments after `fine_step_deg` (`exposure_ms`,
  `channel`, `logger_instance`, `progress_callback`) are keyword-only. Callers that already
  pass `exposure_ms=...` (the microscope command server does) need no change.
  `find_crossed_polarizer_positions` is unchanged.

## [1.8.0] - 2026-12-17

### Changed

- **Behavior change: the sunburst calibrator no longer guesses the bit depth of a
  calibration image.** `RadialCalibrator.calibrate`, `calibrate_radial`,
  `save_detection_mask` and `RadialCalibrationResult.save_plot` used to read the clip level
  of a wider-than-8-bit image from its brightest pixel (the smallest of 8, 10, 12, 14 or 16
  bits that held it), so a dim 16-bit image was treated as 12-bit and its clipped pixels
  were looked for at the wrong value. They now follow the same rule as the analysis
  functions: an 8-bit image, or a float image with every value in 0..1, needs nothing; an
  OME-TIFF that records `SignificantBits` is read from the file; anything else raises
  `ValueError` naming `white_level` (4095 for 12-bit data in a 16-bit file, 65535 for full
  16-bit). A float image with values above 1 is refused too; it used to be scaled by its
  largest value. Callers that calibrate 16-bit images must pass `white_level`.
  `save_plot` gains the `white_level` argument, and `analyze_ppm` gains
  `calibration_white_level` for a calibration image given as an image file. Results for
  8-bit calibration images are unchanged (the recorded goldens pass untouched).

## [1.7.0] - 2026-12-17

### Added

- **A white level for images that are not 8-bit.** `PPMImage.load`, `load_ppm_image`,
  `analyze_ppm`, `compute_angles_from_rgb`, `to_uint8_rgb` and `ppm-analyze`
  (`--white-level`) take the full-scale value of the data: 4095 for 12-bit data in a 16-bit
  file, 65535 for full 16-bit. The image is multiplied by 255 / white level, rounded, and
  then analyzed exactly as an 8-bit image, so `min_rgb_intensity` and the clipped-pixel
  exclusion keep their 8-bit meaning. A pixel above the white level raises `ValueError`; it
  is not clipped. When an OME-TIFF records `SignificantBits`, that is used and logged; a
  white level you pass wins, and a disagreement with the file is logged as a warning. With
  no white level given and none recorded, a non-8-bit image is refused as before, and the
  message now names the argument. The white level is never taken from the brightest pixel.
  8-bit and float 0..1 results are unchanged (the recorded goldens pass untouched).
  Checked on synthetic 12-bit and 16-bit images built from one 8-bit source (same angle map
  within 1e-9 degrees); not yet checked on a real 16-bit PPM acquisition.
- **`RadialCalibrator.calibrate`, `calibrate_radial` and `save_detection_mask` take
  `white_level`** for the clip level of a calibration image, and `calibrate` reads an
  OME-TIFF's `SignificantBits`. Without either, a wider-than-8-bit calibration image still
  gets a bit depth guessed from its largest value, as before, but this is now logged as a
  warning that names the argument.

## [1.6.0] - 2026-12-14

### Added

- **Golden regression checks.** `tests/goldens/` records the output of 62 public functions
  (birefringence and sum tiles, hue correction, histogram and radial calibration, region
  angle statistics, surface perpendicularity and PS-TACS, window alignment, `analyze_ppm`)
  on fixed inputs from the current code, and `tests/test_goldens.py` replays every test run
  against them with a written comparison rule per output. A refresh is a manual command
  with a reason (`tests/goldens/README.md`).

### Fixed

- **16-bit and other non-8-bit images are refused instead of wrapped.** `PPMImage.load`
  (and so `analyze_ppm`), `compute_angles_from_rgb` and the `ppm-analyze` image loader cast
  any non-uint8 image to uint8 without scaling, so a 16-bit value of 40000 became 64 and the
  hue and fiber angle were computed from the wrapped values with no error. They also chose
  between "float 0..1" and "integer" by the largest pixel value, so a dark integer image was
  multiplied by 255. These now accept uint8, or a float image with every value in 0..1, and
  raise `ValueError` naming the dtype for anything else. Convert a 16-bit image to 8 bits
  with a scaling you know before analysis; the library does not pick one.
- The calibration plot and the detection-mask plot scale a 10- to 16-bit calibration image
  the way the calibration itself does, instead of wrapping it.
- **Sunburst calibration measures each spoke where it is.** `RadialCalibrator` used to
  sample lines from an assumed hub at angles chosen by the lowest hue spread within
  +/-3 deg. A spoke is a flat-topped band, so that search landed anywhere on the
  spoke or partly in the gap, and a hub a few pixels off tilted every line. On the
  PPM rig's -7 deg image (October 2026) the hub was 8 px off and the sampled lines
  missed the spoke centers. Now the hub comes from the directions of the spoke
  edges, each spoke's angle from a line fitted through the midpoints of its two
  edges on both halves of the pattern (spacing 11.1-11.5 deg against 11.25), and the
  hub is refined to where those lines cross. A clicked center is only a hint.
- Spoke hues are read from the middle of each spoke, without clipped pixels when the
  spoke has enough unclipped ones.
- 10- to 16-bit calibration images were cast to uint8 without scaling, which wraps.

### Changed

- **Hue maps to angle through a table through the spokes.** The hue does not change
  at a constant rate with angle: on the rig's +/-7 deg images a straight line is
  2.2 and 3.5 deg RMS off at the spokes, the table 0.5 and 1.4 deg (each spoke
  predicted from the others). The `.npz` gains `lut_angle` (angle at shifted hue
  i / (n - 1)), `linear_rms_deg` and `lut_rms_deg`; `hue_to_angle` and
  `angle_to_hue` use the table when it is present. The straight-line fields are
  unchanged and still used by display colormaps.
- The calibration plot draws the measured spoke axes through the hub and shows the
  table next to the straight line. New warnings: `SPOKE_SPACING`, `SPOKE_FIT`,
  `NOT_MONOTONIC`, `RADII`, `MISSING_SPOKES`.
- **BREAKING: `RadialCalibrator` no longer accepts `rotation_search_degrees`, and
  `RadialCalibrationResult` no longer has `rotation`.** Remove those arguments from
  callers. The radii are clamped to 30-90% of the measured pattern radius.
- `calibrate_radial()` defaults to `n_spokes=16` (was 17), matching `RadialCalibrator`
  and the sunburst slide.

### Removed

- **BREAKING: `ppm_library` no longer re-exports `CPUDebayer` or `BackgroundCorrectionUtils`.**
  Import them from `microscope_imageprocessing` instead
  (`from microscope_imageprocessing import CPUDebayer, BackgroundCorrectionUtils`).
  The modules behind them (`ppm_library.debayering`, `ppm_library.imaging.background`)
  and the unused `GPUDebayer` module and `verify_gpu.py` script are gone; their tests
  moved to `microscope_imageprocessing`, which has the same code.

## [1.5.0] - 2026-08-07

### Changed

- **BREAKING: `pattern` is now a required argument throughout `ppm_library.debayering.cpu`.**
  `CPUDebayer.__init__` defaulted to `'RGGB'` while `process_image`,
  `process_data` and `batch_process` in the same module defaulted to
  `'GRBG'`, so the same image debayered differently depending on which
  entry point the caller used. A sensor's mosaic order is a physical
  property of that sensor: getting it wrong silently swaps red and blue
  (or shifts the green diagonal) in every frame, with no error. There is
  no default that is right for an arbitrary camera, so there is now no
  default at all. Every existing call site in the project already passed
  `pattern` explicitly; the three module-level functions had no callers.
  Mirrored in `microscope_imageprocessing` 0.3.0, from which this module
  is re-exported.

## [1.4.1] - 2026-07-14

### Changed

- **`ppm-recompute-biref` now writes pyramidal OME-TIFFs matching the production stitched biref.** Output is a single-channel 16-bit (uint16, minisblack, big-endian) pyramidal OME-TIFF with 512-pixel tiles, LZW compression, factor-2 pyramid levels down to the tile size, BigTIFF when large, and the source physical pixel size preserved -- the same format the QPSC stitcher (`DirectTiffOutputWriter`) produces, so regenerated slides load in QuPath at full pyramid speed. Downsampled levels are generated by strip-wise 2x2 area averaging (repeated halving equals a full-block average), so arbitrarily large slides are handled; the full-resolution biref is held in RAM up to `--mem-budget-gb`, otherwise in a temporary memory-mapped file. New `--tile` and `--compression` options; the tool works on full stitched slides, not just per-tile files. See `docs/RECOMPUTE_BIREF_GUIDE.md`.

### Fixed

- Declared `zarr>=2.16` as a dependency. `recompute_biref` imports `zarr` at runtime (via `tifffile`'s zarr streaming) but it was undeclared, so a clean `pip install` crashed on the first image with `ModuleNotFoundError`.

## [1.4.0] - 2026-07-07

### Changed

- **Birefringence computation now uses per-channel color-RMS instead of luminance-first method.** The normalized difference is computed per RGB channel, then combined as a root-mean-square magnitude: `biref = sqrt(mean(nd_R^2, nd_G^2, nd_B^2))`. This preserves birefringence signal from structures whose color rotates between polarization angles while their weighted luminance stays nearly equal. With the previous luminance-first approach, such structures would cancel to near-zero and appear as discontinuous segments; the per-channel method keeps them continuous. Existing images computed with the old method will show different birefringence values if recomputed.

### Added

- `ppm-recompute-biref` command-line tool to regenerate birefringence images in a folder using the current per-channel method. Walks recursively, locates positive/negative angle source tiles for each birefringence file, and rewrites using the current algorithm. Handles arbitrarily large images via streaming and memory-mapping. Usage: `ppm-recompute-biref FOLDER [--suffix _colorrms] [--overwrite] [--dry-run]`.

## [1.3.5] - 2026-05-14

### Added

- `compute_window_alignment(fiber_angles, fiber_mask, window_px, stride_px=None, min_pixels=None)` -- aggregates per-pixel fiber orientations into a square-window grid using axial circular statistics (mean angle and order parameter `OS = sqrt(<cos 2theta>^2 + <sin 2theta>^2)`)
- `render_window_alignment_overlay()` -- viridis heatmap of per-window order parameter, transparent where no windows or below min-pixel threshold; only the actually-covered rectangle is filled
- `render_window_orientation_overlay()` -- HSV-based heatmap of per-window dominant orientation, saturation gated by order parameter so isotropic windows fade toward grey
- `save_window_metrics()` -- writes both `window_metrics.npz` (full numpy arrays) and `windows.json` (per-window records, non-empty windows only) for languages without numpy. Each JSON record carries top-left x/y, w/h, mean_angle_deg, order_parameter, n_pixels

## [1.3.4] - 2026-05-14

### Added

- `save_pixel_arrays(result, output_dir)` -- writes per-pixel arrays from `analyze_perpendicularity()` to `.npy` files (deviation_angles, fiber_angles, fiber_mask, zone_mask, dist_from_boundary, normal_angle_deg) for downstream visualization
- `render_orientation_overlay(deviation_angles, fiber_mask, output_path, cmap_name="seismic")` -- renders an RGBA PNG with a diverging blue->red colormap (parallel/TACS-2 to perpendicular/TACS-3), matching Qian et al. 2025 Fig 4 E/F
- `analyze_perpendicularity()` now returns `fiber_angles`, `dist_from_boundary`, and (inside `simple`) `normal_angle_deg` so callers can persist or render the full per-pixel field without recomputation

## [1.3.3] - 2026-05-13

### Added

- `biref_blur_sigma` parameter to `analyze_perpendicularity()` for optional Gaussian blur of biref image before threshold gating
- `hsv_blur_sigma` parameter to `analyze_perpendicularity()` for optional Gaussian blur of RGB image before HSV/value validity testing (independent of angle computation)

## [1.3.0] - 2026-03-09

### Added

- Analysis CLI for command-line access to PPM analysis tools
- Region analysis module for spatial analysis of PPM data
- Surface perpendicularity module for orientation measurements
- pandas as optional dependency under `[analysis]` extra

### Changed

- Silenced startup warning when optional dependencies are not installed

## [1.2.0] - 2026-02-27

### Added

- Per-channel white balance calibration in birefringence calibrate mode
- Intensity validation and white balance support for birefringence test
- Stage move callback for socket-based calibrate mode coordination
- Progress callback support for polarizer calibration
- Progress updates during Phase 1 background calibration
- Calibration plotting, quality checking, and mask generation moved into library
- Radial calibrator with circular hue stats, per-spoke refinement, and center refinement
- Timestamped subfolder creation for birefringence test output
- Diagnostic logging for image file loading failures
- codemap/ added to .gitignore

### Changed

- Replaced smart_wsi_scanner imports with modular packages in birefringence_test
- Updated sensitivity_test imports from smart_wsi_scanner to modular packages
- Renamed rectangle terminology to spokes in calibration code
- Adjusted background variation threshold for 2-part scan types
- Updated README to remove GPU debayering references

### Fixed

- Center detection using bounding box instead of centroid
- Center detection for high-magnification sunburst images
- Objective/detector lookup for white balance in birefringence test
- Handling of 2-part scan types in background processing

### Removed

- SunburstCalibrator (replaced by improved radial calibrator)

## [1.1.0] - 2026-01-21

### Added

- Merged PSTACS ppmlibrary into ppm_library
- Comprehensive documentation with example images
- Test images and tissue hero image
- Unit tests for image processing

### Changed

- Updated README hero image to show original + processed side-by-side

### Fixed

- Unicode characters replaced for Windows compatibility
- Hardcoded LZW compression in ome_writer now configurable
- Documentation: removed migration section, clarified phantom images

## [1.0.0] - 2026-01-08

### Added

- Initial release of PPM Library
- Core PPM image processing pipeline
- README with link to QPSC installation instructions
- Python version requirement documentation
- Installation instructions for GitHub-based install
- Troubleshooting section in README

### Changed

- Moved tissue_detection to microscope_control package

### Fixed

- Packaging structure for editable installs
- Moved Python code into ppm_library/ subdirectory for correct packaging
