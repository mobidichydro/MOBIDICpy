"""Tests for the fingerprinted cache of the rasterized forcing (use_raster_forcing)."""

import os
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from mobidic.calibration.config import CalibrationConfig
from mobidic.calibration.forcing_cache import FINGERPRINT_ATTR
from mobidic.calibration.forcing_cache import compute_forcing_fingerprint
from mobidic.calibration.forcing_cache import describe_fingerprint_change
from mobidic.calibration.forcing_cache import read_forcing_fingerprint
from mobidic.calibration.forcing_cache import write_forcing_fingerprint
from mobidic.calibration.pest_setup import PestSetup
from mobidic.config.schema import MOBIDICConfig

START = "2020-12-26 00:00:00"
END = "2020-12-27 23:45:00"


def _make_config(tmp_path, **simulation) -> MOBIDICConfig:
    station = tmp_path / "meteodata.nc"
    if not station.exists():
        station.write_bytes(b"station data v1")
    sim = {"timestep": 900, "decimation": 1, "soil_scheme": "Bucket", "energy_balance": "None"}
    sim.update(simulation)
    return MOBIDICConfig(
        basin={"id": "TestBasin", "paramset_id": "TestScenario", "baricenter": {"lon": 10.0, "lat": 45.0}},
        paths={
            "meteodata": str(station),
            "gisdata": str(tmp_path / "gisdata.nc"),
            "network": str(tmp_path / "network.parquet"),
            "states": str(tmp_path / "states"),
            "output": str(tmp_path / "output"),
        },
        vector_files={"river_network": {"shp": "network.shp"}},
        raster_files={
            "dtm": "dtm.tif",
            "flow_dir": "flowdir.tif",
            "flow_acc": "flowacc.tif",
            "Wc0": "wc0.tif",
            "Wg0": "wg0.tif",
            "ks": "ks.tif",
        },
        raster_settings={"flow_dir_type": "Grass"},
        parameters={
            "soil": {
                "Wc0": 100.0,
                "Wg0": 50.0,
                "ks": 1.0,
                "kf": 1e-7,
                "gamma": 2.7e-7,
                "kappa": 1.1e-7,
                "beta": 7.6e-6,
                "alpha": 2.5e-5,
            },
            "routing": {"method": "Linear", "wcel": 5.0, "Br0": 1.0, "NBr": 1.5, "n_Man": 0.03},
            "groundwater": {"model": "None"},
        },
        simulation=sim,
    )


def _make_gisdata(dtm=None, xllcorner=0.0):
    if dtm is None:
        dtm = np.array([[100.0, 110.0, np.nan], [120.0, 130.0, 140.0]])
    return SimpleNamespace(
        grids={"dtm": dtm, "ks": np.ones_like(dtm)},
        metadata={"shape": dtm.shape, "resolution": (500.0, 500.0), "xllcorner": xllcorner, "yllcorner": 0.0},
    )


def _write_netcdf(path, value=1.0):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        var = ds.createVariable("precipitation", "f4", ("time",))
        var[:] = [value, value]


# ---------------------------------------------------------------------------
# compute_forcing_fingerprint
# ---------------------------------------------------------------------------


class TestComputeFingerprint:
    def test_deterministic(self, tmp_path):
        config = _make_config(tmp_path)
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        fp2 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        assert fp1 == fp2
        assert set(fp1) == {"cache_version", "station_data", "period", "grid", "settings"}

    def test_station_data_contents(self, tmp_path):
        config = _make_config(tmp_path)
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        (tmp_path / "meteodata.nc").write_bytes(b"station data v2")
        fp2 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        assert fp1["station_data"] != fp2["station_data"]
        assert {k for k in fp1 if fp1[k] != fp2[k]} == {"station_data"}

    def test_station_data_ignores_modification_time(self, tmp_path):
        config = _make_config(tmp_path)
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        os.utime(tmp_path / "meteodata.nc", (0, 0))
        assert compute_forcing_fingerprint(config, _make_gisdata(), START, END) == fp1

    def test_period(self, tmp_path):
        config = _make_config(tmp_path)
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        fp2 = compute_forcing_fingerprint(config, _make_gisdata(), "2020-12-25 00:00:00", END)
        assert {k for k in fp1 if fp1[k] != fp2[k]} == {"period"}

    def test_equivalent_date_formats(self, tmp_path):
        config = _make_config(tmp_path)
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        fp2 = compute_forcing_fingerprint(config, _make_gisdata(), "2020-12-26", "2020-12-27T23:45")
        assert fp1 == fp2

    def test_timestep(self, tmp_path):
        fp1 = compute_forcing_fingerprint(_make_config(tmp_path), _make_gisdata(), START, END)
        fp2 = compute_forcing_fingerprint(_make_config(tmp_path, timestep=1800), _make_gisdata(), START, END)
        assert {k for k in fp1 if fp1[k] != fp2[k]} == {"period"}

    def test_grid_geometry_and_dtm(self, tmp_path):
        config = _make_config(tmp_path)
        fp = compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        moved = compute_forcing_fingerprint(config, _make_gisdata(xllcorner=250.0), START, END)
        dtm = np.array([[100.0, 110.0, np.nan], [120.0, 130.0, 141.0]])
        new_dtm = compute_forcing_fingerprint(config, _make_gisdata(dtm=dtm), START, END)
        assert moved["grid"] != fp["grid"]
        assert new_dtm["grid"] != fp["grid"]

    def test_nan_payload_does_not_matter(self, tmp_path):
        config = _make_config(tmp_path)
        dtm = np.array([[100.0, 110.0, np.nan], [120.0, 130.0, 140.0]])
        other_nan = dtm.copy()
        other_nan[0, 2] = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)[0]
        assert np.isnan(other_nan[0, 2])
        fp1 = compute_forcing_fingerprint(config, _make_gisdata(dtm=dtm), START, END)
        fp2 = compute_forcing_fingerprint(config, _make_gisdata(dtm=other_nan), START, END)
        assert fp1 == fp2

    def test_non_dtm_grids_ignored_without_energy_balance(self, tmp_path):
        config = _make_config(tmp_path)
        gis1, gis2 = _make_gisdata(), _make_gisdata()
        gis2.grids["ks"] = gis2.grids["ks"] * 2.0
        assert compute_forcing_fingerprint(config, gis1, START, END) == compute_forcing_fingerprint(
            config, gis2, START, END
        )

    def test_all_grids_and_parameters_with_energy_balance(self, tmp_path):
        config = _make_config(tmp_path, energy_balance="1L")
        gis1, gis2 = _make_gisdata(), _make_gisdata()
        gis2.grids["ks"] = gis2.grids["ks"] * 2.0
        fp1 = compute_forcing_fingerprint(config, gis1, START, END)
        assert compute_forcing_fingerprint(config, gis2, START, END)["grid"] != fp1["grid"]

        changed = config.model_copy(deep=True)
        changed.parameters.energy.CH = 2e-3
        assert compute_forcing_fingerprint(changed, gis1, START, END)["settings"] != fp1["settings"]

    def test_parameters_ignored_without_energy_balance(self, tmp_path):
        config = _make_config(tmp_path)
        changed = config.model_copy(deep=True)
        changed.parameters.multipliers.ks_factor = 10.0
        assert compute_forcing_fingerprint(config, _make_gisdata(), START, END) == compute_forcing_fingerprint(
            changed, _make_gisdata(), START, END
        )

    def test_interpolation_method(self, tmp_path):
        fp1 = compute_forcing_fingerprint(_make_config(tmp_path), _make_gisdata(), START, END)
        fp2 = compute_forcing_fingerprint(
            _make_config(tmp_path, precipitation_interp="Nearest"), _make_gisdata(), START, END
        )
        assert {k for k in fp1 if fp1[k] != fp2[k]} == {"settings"}


# ---------------------------------------------------------------------------
# read / write / describe
# ---------------------------------------------------------------------------


class TestFingerprintStorage:
    def test_roundtrip(self, tmp_path):
        path = tmp_path / "f.nc"
        _write_netcdf(path)
        fp = {"cache_version": "1", "station_data": "abc", "period": "p", "grid": "g", "settings": "s"}
        write_forcing_fingerprint(path, fp)
        assert read_forcing_fingerprint(path) == fp

    def test_missing_attribute(self, tmp_path):
        path = tmp_path / "f.nc"
        _write_netcdf(path)
        assert read_forcing_fingerprint(path) is None

    def test_unreadable_file(self, tmp_path):
        path = tmp_path / "f.nc"
        path.write_bytes(b"not a netcdf file")
        assert read_forcing_fingerprint(path) is None

    def test_malformed_attribute(self, tmp_path):
        path = tmp_path / "f.nc"
        _write_netcdf(path)
        with netCDF4.Dataset(path, "a") as ds:
            ds.setncattr(FINGERPRINT_ATTR, "not json")
        assert read_forcing_fingerprint(path) is None

    def test_describe_change(self):
        stored = {"cache_version": "1", "station_data": "a", "period": "p1", "grid": "g", "settings": "s"}
        current = {**stored, "station_data": "b", "period": "p2"}
        changes = describe_fingerprint_change(stored, current)
        assert changes == ["simulation period or time step: p1 -> p2", "station meteorological data changed"]
        assert describe_fingerprint_change(stored, stored) == []
        assert "no fingerprint recorded" in describe_fingerprint_change(None, current)[0]


# ---------------------------------------------------------------------------
# PestSetup._ensure_raster_forcing
# ---------------------------------------------------------------------------


class _FakeSimulation:
    """Stand-in for Simulation: writes meteo_forcing.nc as the real run does with meteo output on."""

    runs = 0

    def __init__(self, gisdata, forcing, config):
        assert config.output_forcing_data.meteo_data is True
        self.config = config

    def run(self, start_date, end_date):
        type(self).runs += 1
        out = Path(self.config.paths.output)
        out.mkdir(parents=True, exist_ok=True)
        _write_netcdf(out / "meteo_forcing.nc", value=float(type(self).runs))


@pytest.fixture
def pest(tmp_path, monkeypatch):
    """PestSetup with GIS loading and the forward simulation replaced by stubs."""
    from mobidic.preprocessing import io as gis_io
    from mobidic.preprocessing.meteo_preprocessing import MeteoData

    _FakeSimulation.runs = 0
    monkeypatch.setattr("mobidic.core.simulation.Simulation", _FakeSimulation)
    monkeypatch.setattr(MeteoData, "from_netcdf", classmethod(lambda cls, path: object()))
    monkeypatch.setattr(gis_io, "load_gisdata", lambda *args, **kwargs: _make_gisdata())

    calib = CalibrationConfig(
        mobidic_config="config.yaml",
        parameters=[
            {
                "name": "ks_factor",
                "parameter_key": "parameters.multipliers.ks_factor",
                "initial_value": 1.0,
                "lower_bound": 0.1,
                "upper_bound": 10.0,
            }
        ],
        observations=[{"name": "Q1", "obs_file": "obs.csv", "reach_id": 1, "value_column": "Q"}],
        use_raster_forcing=True,
    )
    return PestSetup(calib, base_path=tmp_path)


def _value(path):
    with netCDF4.Dataset(path, "r") as ds:
        return float(ds["precipitation"][0])


class TestEnsureRasterForcing:
    def test_generates_when_missing(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        assert pest._ensure_raster_forcing(config, raster, START, END) is True
        assert _FakeSimulation.runs == 1
        assert read_forcing_fingerprint(raster) == compute_forcing_fingerprint(config, _make_gisdata(), START, END)
        assert not raster.with_name(raster.name + ".tmp").exists()
        # The caller's configuration is not modified
        assert config.output_forcing_data.meteo_data is False

    def test_reuses_when_unchanged(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        pest._ensure_raster_forcing(config, raster, START, END)
        mtime = raster.stat().st_mtime_ns
        assert pest._ensure_raster_forcing(config, raster, START, END) is False
        assert _FakeSimulation.runs == 1
        assert raster.stat().st_mtime_ns == mtime

    def test_regenerates_when_station_data_changes(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        pest._ensure_raster_forcing(config, raster, START, END)
        (tmp_path / "meteodata.nc").write_bytes(b"station data v2")
        assert pest._ensure_raster_forcing(config, raster, START, END) is True
        assert _FakeSimulation.runs == 2
        assert _value(raster) == 2.0

    def test_regenerates_when_period_changes(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        pest._ensure_raster_forcing(config, raster, START, END)
        assert pest._ensure_raster_forcing(config, raster, "2020-12-25 00:00:00", END) is True
        assert _FakeSimulation.runs == 2

    def test_regenerates_file_without_fingerprint(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        _write_netcdf(raster, value=-1.0)  # e.g. created by an earlier MOBIDICpy version
        assert pest._ensure_raster_forcing(config, raster, START, END) is True
        assert _value(raster) == 1.0

    def test_force_regenerates_up_to_date_file(self, pest, tmp_path):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        pest._ensure_raster_forcing(config, raster, START, END)
        assert pest._ensure_raster_forcing(config, raster, START, END, force=True) is True
        assert _FakeSimulation.runs == 2

    def test_failed_generation_keeps_previous_file(self, pest, tmp_path, monkeypatch):
        config = _make_config(tmp_path)
        raster = tmp_path / "forcing_raster.nc"
        pest._ensure_raster_forcing(config, raster, START, END)

        def fail(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr("mobidic.calibration.pest_setup.write_forcing_fingerprint", fail)
        with pytest.raises(RuntimeError):
            pest._ensure_raster_forcing(config, raster, START, END, force=True)
        assert _value(raster) == 1.0
        assert not raster.with_name(raster.name + ".tmp").exists()

    def test_missing_station_file(self, pest, tmp_path):
        config = _make_config(tmp_path)
        (tmp_path / "meteodata.nc").unlink()
        with pytest.raises(FileNotFoundError, match="Station forcing not found"):
            pest._ensure_raster_forcing(config, tmp_path / "forcing_raster.nc", START, END)
