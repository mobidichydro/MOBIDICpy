"""Manage the fingerprint of the rasterized forcing cached in the PEST++ working directory.

When ``use_raster_forcing: true``, station forcing is interpolated onto the model grid and
saved to ``forcing_raster.nc``. Subsequent forward runs read this file instead of repeating
the interpolation.

The cached raster depends on the station data, simulation period, model grid and selected
simulation settings. Changes to any of these inputs make the cache outdated.

To detect such changes, a fingerprint is calculated, by storing a SHA-256 digest for each input
group in a global attribute of the NetCDF file. This allows outdated caches to be detected and the
changed inputs to be identified without regenerating the raster.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import netCDF4
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from mobidic.config.schema import MOBIDICConfig
    from mobidic.preprocessing.preprocessor import GISData

# Version tag. Should be incremented when the code that generates the raster changes,
# so that previously cached rasters are considered outdated.
FORCING_CACHE_VERSION = 1

FINGERPRINT_ATTR = "mobidic_forcing_fingerprint"

_COMPONENT_LABELS = {
    "cache_version": "cache format version",
    "station_data": "station meteorological data",
    "period": "simulation period or time step",
    "grid": "model grid or gridded inputs",
    "settings": "interpolation or energy-balance settings",
}


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file's contents, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _update_with_array(digest, array: np.ndarray) -> None:
    """Add an array's shape and values to a digest, with a canonical NaN bit pattern."""
    values = np.ascontiguousarray(array, dtype=np.float64)
    values = np.where(np.isnan(values), np.nan, values)
    digest.update(repr(values.shape).encode())
    digest.update(values.tobytes())


def compute_forcing_fingerprint(
    config: MOBIDICConfig,
    gisdata: GISData,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> dict[str, str]:
    """Compute the fingerprint for the raster forcing.

    The fingerprint calculation considers five components:

    - ``cache_version``: value of `FORCING_CACHE_VERSION` (defined at the top of this file).
    - ``station_data``: digest of the contents of ``config.paths.meteodata``. File contents
    are hashed rather than modification times, which may not be preserved when copying
    files or checking out a version-controlled project.
    - ``period``: simulation start date, end date and time step, stored as readable values.
    - ``grid``: digest of the grid geometry (shape, resolution and lower-left corner) and
    the DTM, which is used for temperature elevation correction. When the energy balance
    is active, all grids in ``gisdata`` are also included, as they determine ``pet_c``.
    - ``settings``: digest of ``precipitation_interp`` and ``energy_balance``. When the
    energy balance is active, the ``parameters`` and ``initial_conditions`` sections
    are also included.

    File paths and file metadata are excluded from the fingerprint. Consequently, moving
    the project or rewriting an unchanged GIS data file with a different creation date
    does not invalidate the cache.

    Args:
        config: MOBIDIC configuration used to generate the raster.
        gisdata: Preprocessed GIS data defining the model grid.
        start_date: Start of the simulation period covered by the raster.
        end_date: End of the simulation period covered by the raster.

    Returns:
        Mapping of component names to their values: hexadecimal digests, except for
        ``period``, which contains readable values.
    """

    energy_active = config.simulation.energy_balance != "None"

    meta = gisdata.metadata
    grid_digest = hashlib.sha256()
    geometry = {
        "shape": [int(n) for n in meta["shape"]],
        "resolution": [float(r) for r in np.atleast_1d(meta["resolution"])],
        "xllcorner": float(meta["xllcorner"]),
        "yllcorner": float(meta["yllcorner"]),
    }
    grid_digest.update(json.dumps(geometry, sort_keys=True).encode())
    grid_names = sorted(gisdata.grids) if energy_active else ["dtm"]
    for name in grid_names:
        grid_digest.update(name.encode())
        _update_with_array(grid_digest, gisdata.grids[name])

    settings = {
        "precipitation_interp": config.simulation.precipitation_interp,
        "energy_balance": config.simulation.energy_balance,
    }
    if energy_active:
        settings["parameters"] = config.parameters.model_dump(mode="json")
        if config.initial_conditions is not None:
            settings["initial_conditions"] = config.initial_conditions.model_dump(mode="json")
    settings_digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode())

    start = pd.Timestamp(start_date).isoformat()
    end = pd.Timestamp(end_date).isoformat()

    return {
        "cache_version": str(FORCING_CACHE_VERSION),
        "station_data": _sha256_file(Path(config.paths.meteodata)),
        "period": f"{start} to {end}, dt={config.simulation.timestep:g} s",
        "grid": grid_digest.hexdigest(),
        "settings": settings_digest.hexdigest(),
    }


def read_forcing_fingerprint(path: Path) -> dict[str, str] | None:
    """Read the fingerprint stored in a rasterized forcing file.

    Args:
        path: Path to the NetCDF file.

    Returns:
        The stored fingerprint, or None if the file has none or cannot be read.
    """
    try:
        with netCDF4.Dataset(path, "r") as ds:
            if FINGERPRINT_ATTR not in ds.ncattrs():
                return None
            raw = ds.getncattr(FINGERPRINT_ATTR)
    except OSError:
        return None
    try:
        fingerprint = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return fingerprint if isinstance(fingerprint, dict) else None


def write_forcing_fingerprint(path: Path, fingerprint: dict[str, str]) -> None:
    """Store a fingerprint as a global attribute of an existing NetCDF file.

    Args:
        path: Path to the NetCDF file, modified in place.
        fingerprint: Fingerprint returned by `compute_forcing_fingerprint`.
    """
    with netCDF4.Dataset(path, "a") as ds:
        ds.setncattr(FINGERPRINT_ATTR, json.dumps(fingerprint, sort_keys=True))


def describe_fingerprint_change(stored: dict[str, str] | None, current: dict[str, str]) -> list[str]:
    """List, in readable form, the inputs that differ between two fingerprints.

    Args:
        stored: Fingerprint read from the cached file, or None if it has none.
        current: Fingerprint of the current inputs.

    Returns:
        One description per changed component; empty if the fingerprints are equal.
    """
    if stored is None:
        return ["no fingerprint recorded (file created by an earlier MOBIDICpy version or outside MOBIDICpy)"]
    changes = []
    for key in sorted(set(stored) | set(current)):
        if stored.get(key) == current.get(key):
            continue
        label = _COMPONENT_LABELS.get(key, key)
        if key == "period":
            changes.append(f"{label}: {stored.get(key)} -> {current.get(key)}")
        else:
            changes.append(f"{label} changed")
    return changes
