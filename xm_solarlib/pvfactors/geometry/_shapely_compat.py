"""Utilidades de compatibilidad para envolver geometrías de Shapely >= 2.0.

Shapely 2.x ya no permite subclasificar sus tipos de geometría: el método
``__new__`` de las clases de Shapely siempre construye una instancia del
tipo base (``LineString``, ``GeometryCollection``, etc.), sin importar la
subclase que se haya solicitado. Las clases de dominio de ``pvfactors``
(``PVSurface``, ``PVRow``, ``PVSegment``, ``ShadeCollection``, ``BaseSide``)
dependían de esa herencia para exponer directamente métodos y propiedades
geométricos (``length``, ``boundary``, ``distance``, etc.).

Para mantener el mismo comportamiento observable con Shapely 2.x, estas
clases componen una geometría real de Shapely (``self._geom``) en lugar de
heredar de ella, y delegan a esa geometría cualquier atributo o método que
no definan explícitamente.
"""


class ShapelyGeometryProxy:
    """Mixin que delega atributos/métodos no definidos a ``self._geom``."""

    def __getattr__(self, name):
        try:
            geom = object.__getattribute__(self, "_geom")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(geom, name)

    @property
    def geometry(self):
        """Geometría real de Shapely compuesta por este objeto."""
        return self._geom


def unwrap_geometry(obj):
    """Devuelve la geometría real de Shapely asociada a ``obj``.

    Si ``obj`` es una instancia de :class:`ShapelyGeometryProxy`, devuelve
    su geometría subyacente (``obj.geometry``); en caso contrario, asume que
    ``obj`` ya es una geometría de Shapely y la devuelve sin modificar.
    """
    if isinstance(obj, ShapelyGeometryProxy):
        return obj.geometry
    return obj
