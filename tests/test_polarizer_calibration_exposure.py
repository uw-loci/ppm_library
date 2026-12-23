"""The polarizer calibration has no default exposure: the caller states it.

A crossed-polarizer search at an exposure nobody chose gives a minimum that depends on that
exposure's noise floor. The two calibration entry points used to fall back to 10 ms.
"""

import contextlib
import inspect

import pytest

from ppm_library.ppm.polarizer_calibration import PolarizerCalibrationUtils as Utils


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError(f"hardware.{name} used by a call that should have been refused")


@pytest.mark.parametrize(
    "function",
    [
        Utils.calibrate_hardware_offset_two_stage,
        Utils.calibrate_hardware_offset_with_stability_check,
    ],
)
def test_exposure_ms_is_required(function):
    parameter = inspect.signature(function).parameters["exposure_ms"]
    assert parameter.default is inspect.Parameter.empty
    with pytest.raises(TypeError, match="exposure_ms"):
        function(Untouchable())


def test_the_stability_check_passes_the_exposure_on(monkeypatch):
    seen = []

    def fake_two_stage(hardware, **kwargs):
        seen.append(kwargs["exposure_ms"])
        return {"exact_position": 1000.0, "exact_intensity": 5.0, "optimal_angle": 1.0}

    monkeypatch.setattr(Utils, "calibrate_hardware_offset_two_stage", staticmethod(fake_two_stage))
    # The fake result need not satisfy the statistics that follow the runs.
    with contextlib.suppress(Exception):
        Utils.calibrate_hardware_offset_with_stability_check(object(), num_runs=2, exposure_ms=7.5)
    assert seen and set(seen) == {7.5}
