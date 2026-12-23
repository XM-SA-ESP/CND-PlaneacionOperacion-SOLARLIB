from  xm_solarlib.pvfactors.geometry.pvrow import PVRow, TsPVRow
from shapely.geometry import LineString
import numpy as np
import pandas as pd


def test_pvrow(pvrow_side):
    """Test that can successfully create a PVRow object from 1 PVRow side,
    with a shaded pv surface"""
    pvrow = PVRow(front_side=pvrow_side)
    assert pvrow.length == 2
    assert pvrow.front.shaded_length == 1
    assert pvrow.back.length == 0

    # Check that can find out if intersection
    line = LineString([(1, 1), (-1, -1)])
    assert pvrow.intersects(line)


def _make_ts_pvrow():
    return TsPVRow.from_raw_inputs(
        xy_center=(0., 2.), width=2., rotation_vec=pd.Series([20.]),
        cut={'front': 2, 'back': 2},
        shaded_length_front=pd.Series([0.5]),
        shaded_length_back=pd.Series([0.25]))


def test_ts_segment_delegation_and_properties(mocker):
    ts_pvrow = _make_ts_pvrow()
    ts_segment = ts_pvrow.front.list_segments[0]

    assert ts_segment.surfaces_at_idx(0)
    assert ts_segment.length > 0
    assert ts_segment.shaded_length >= 0
    assert ts_segment.centroid.x.shape == (1,)

    plot = mocker.patch(
        'xm_solarlib.pvfactors.geometry.pvrow.PVSegment.plot')
    ts_segment.plot_at_idx(0, object())
    plot.assert_called_once()


def test_pvrow_side_delegation(mocker):
    ts_pvrow = _make_ts_pvrow()
    side = ts_pvrow.front

    assert side.surfaces_at_idx(0)
    assert side.length > 0
    assert side.shaded_length >= 0

    plot = mocker.patch(
        'xm_solarlib.pvfactors.geometry.pvrow.BaseSide.plot')
    side.plot_at_idx(0, object())
    plot.assert_called_once()


def test_ts_pvrow_properties_and_surfaces():
    ts_pvrow = _make_ts_pvrow()

    assert ts_pvrow.surfaces_at_idx(0)
    assert ts_pvrow.length == ts_pvrow.front.length + ts_pvrow.back.length
    assert ts_pvrow.centroid is not None
    assert ts_pvrow.highest_point is not None


def test_pvrow_construction_properties_and_updates():
    coords = [(0., 1.), (2., 3.)]
    pvrow = PVRow.from_linestring_coords(
        coords, normal_vector=[0., 1.], cut={'front': 2, 'back': 2},
        param_names=['rho'])

    assert pvrow.highest_point.y == 3.
    assert pvrow.lowest_point.y == 1.
    assert len(pvrow.all_surfaces) == 4
    assert pvrow.all_surfaces is pvrow.all_surfaces
    assert len(pvrow.surface_indices) == 4
    pvrow.update_params({'rho': np.array([0.2])})

    centered = PVRow.from_center_tilt_width(
        (0., 2.), 20., 2., 180., 0., normal_vector=[0., 1.])
    assert centered.original_linestring.length == 2.