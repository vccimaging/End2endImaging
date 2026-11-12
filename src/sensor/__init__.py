"""Image sensors: exposure, color filter sampling, noise, and ADC."""

from .noise_profile import (
    FunctionProfile,
    NoiseProfile,
    PoissonGaussianProfile,
    TabulatedProfile,
    load_noise_profile,
)
from .sensor import RawFormat, Sensor
from .mono_sensor import MonoSensor
from .rgb_sensor import RGBSensor

# Sensor models by name, for configs. A new sensor model registers here.
SENSOR_TYPES = {"simple": Sensor, "rgb": RGBSensor, "mono": MonoSensor}


def load_sensor(sensor_file, sensor_type="rgb"):
    """Create a sensor from a JSON config file.

    Args:
        sensor_file (str): Path to a JSON sensor config file.
        sensor_type (str, optional): Sensor model, a key of ``SENSOR_TYPES``.
            Defaults to ``"rgb"``.

    Returns:
        Sensor: The sensor.

    Raises:
        NotImplementedError: If ``sensor_type`` is not in ``SENSOR_TYPES``.
    """
    if sensor_type not in SENSOR_TYPES:
        raise NotImplementedError(f"Unsupported sensor type: {sensor_type}; one of {sorted(SENSOR_TYPES)}")
    return SENSOR_TYPES[sensor_type].from_config(sensor_file)
