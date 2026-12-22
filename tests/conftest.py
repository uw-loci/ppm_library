"""
Shared pytest fixtures for ppm_library tests.

Provides synthetic test data for debayering, background correction, and PPM processing.
"""

import numpy as np
import pytest


@pytest.fixture
def ppm_angles_standard():
    """
    Standard PPM rotation angles for testing.

    Returns:
        list: List of rotation angles in degrees
    """
    return [0.0, 45.0, 90.0, 135.0]


@pytest.fixture
def synthetic_ppm_intensities():
    """
    Generate synthetic PPM intensity values for birefringence calculation testing.

    Simulates intensity measurements at different polarizer angles.

    Returns:
        np.ndarray: Array of intensity values
    """
    angles = np.array([0, 45, 90, 135])  # degrees
    angles_rad = np.radians(angles)

    # Simulate sinusoidal variation (characteristic of birefringence)
    # I = A + B * cos(2 * (angle - angle_offset))
    amplitude = 100.0
    offset = 150.0
    phase_shift = np.pi / 4  # 45 degrees

    intensities = offset + amplitude * np.cos(2 * (angles_rad - phase_shift))

    # Add some noise
    noise = np.random.default_rng().normal(0, 5, len(angles))
    intensities = intensities + noise

    return intensities.astype(np.float64)


@pytest.fixture
def sample_background_config():
    """
    Sample background correction configuration for testing.

    Returns:
        dict: Background correction settings
    """
    return {
        "background": {
            "method": "divide",  # or 'subtract'
            "scaling_factor": 1.0,
            "epsilon": 1.0,  # Prevents division by zero
        }
    }
