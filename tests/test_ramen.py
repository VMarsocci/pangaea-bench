"""RAMEN encoder (PR #165): band -> wavelength mapping (CPU, no weights)."""

import pytest

from pangaea.encoders.ramen_encoder import _band_wavelengths

TABLE = {"optical": {"B2": 490.0, "B8A": 865.0}, "sar": {"VV": "asc_vv", "VH": "asc_vh"}}


def test_bands_map_to_wavelengths_in_input_order():
    out = _band_wavelengths(TABLE, {"optical": ["B8A", "B2"], "sar": ["VH"]})
    assert out == {"optical": [865.0, 490.0], "sar": ["asc_vh"]}


def test_unknown_band_names_raise_a_clear_error():
    with pytest.raises(ValueError, match=r"B09.*wavelengths"):
        _band_wavelengths(TABLE, {"optical": ["B2", "B09"]})
    with pytest.raises(ValueError, match="dem"):
        _band_wavelengths(TABLE, {"dem": ["DEM"]})
