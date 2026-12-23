import pytest
from shapely.geometry import LineString

from xm_solarlib.pvfactors.geometry._shapely_compat import (
    ShapelyGeometryProxy,
    unwrap_geometry,
)


class GeometryProxy(ShapelyGeometryProxy):
    def __init__(self, geometry):
        self._geom = geometry


def test_proxy_delegates_and_unwraps_geometry():
    geometry = LineString([(0, 0), (1, 0)])
    proxy = GeometryProxy(geometry)

    assert proxy.geometry is geometry
    assert proxy.length == geometry.length
    assert unwrap_geometry(proxy) is geometry


def test_unwrap_geometry_returns_shapely_geometry_unchanged():
    geometry = LineString([(0, 0), (1, 0)])

    assert unwrap_geometry(geometry) is geometry


def test_proxy_without_geometry_raises_attribute_error():
    proxy = ShapelyGeometryProxy()

    with pytest.raises(AttributeError, match='missing'):
        proxy.missing