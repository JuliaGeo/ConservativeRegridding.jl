import GeoInterface as GI
import GeometryOpsCore as GOCore
using UnitSphericalGeometryCore: UnitSphericalPoint

# `Regridder` input handling. `GridInterface.gridify` turns a grid, a field or a
# native grid object into a GridInterface grid. The bare arrays below carry no
# manifold, so they are built here, on the manifold `Regridder` computes on.

"""
    input_grid(manifold, x) -> GridInterface grid

The grid [`Regridder`](@ref) regrids for an input `x`. Private.

- A bare array becomes one of the shipped grids, built on `manifold`:
    - an `AbstractMatrix` of points is the `(n+1) × (m+1)` corners of an `n × m`
      lattice, `CellBasedGrid(manifold, points)`;
    - an `AbstractMatrix` of polygons is `ExplicitPolygonGrid(manifold, polygons)`;
    - an `(x, y)` pair of axis vectors is `RegularGrid(manifold, x, y)`;
    - an `AbstractVector` of polygons is `PolygonVectorGrid(manifold, polygons)`.
- Anything else is `GridInterface.gridify(x)`, which ignores `manifold`.

`CellBasedGrid` detects periodic and collapsed seams by tolerance. Build the
grid yourself to declare them.
"""
input_grid(::Manifold, x) = GridInterface.gridify(x)
# A matrix or vector is a bare input only when it holds polygons or corner
# points. A native array type (a `HealpixMap` is a vector) goes to `gridify`.
input_grid(m::Manifold, cells::AbstractMatrix) =
    _ispolygons(cells) ? ExplicitPolygonGrid(m, cells) :
    _ispoints(cells) ? CellBasedGrid(m, cells) : GridInterface.gridify(cells)
input_grid(m::Manifold, axes::NTuple{2,AbstractVector{<:Real}}) = RegularGrid(m, axes[1], axes[2])
input_grid(m::Manifold, polygons::AbstractVector) =
    _ispolygons(polygons) ? PolygonVectorGrid(m, polygons) : GridInterface.gridify(polygons)

_ispolygons(x) = !isempty(x) && GI.trait(first(x)) isa Union{GI.PolygonTrait,GI.MultiPolygonTrait}
_ispoints(x) = !isempty(x) && GI.trait(first(x)) isa GI.PointTrait
_isbare(x) = _ispolygons(x) || _ispoints(x)
_isunitspherical(p) = p isa UnitSphericalPoint
_isunitspherical(::Type{<:UnitSphericalPoint}) = true
_isunitspherical(::Type) = false
function _guess_manifold(x)
    _isunitspherical(eltype(x)) && return Spherical()
    isempty(x) && return Planar()
    first_cell = first(x)
    if GI.trait(first_cell) isa GI.MultiPolygonTrait
        first_cell = GI.getgeom(first_cell, 1)
    end
    if GI.trait(first_cell) isa GI.PolygonTrait
        return _isunitspherical(GI.getpoint(GI.getexterior(first_cell), 1)) ? Spherical() : Planar()
    end
    return _isunitspherical(first_cell) ? Spherical() : Planar()
end

"""
    input_manifold(x) -> Manifold

The manifold the two-argument [`Regridder`](@ref) computes on for an input `x`.
Private.

- A bare array of points or polygons: `Spherical()` when the points are
  `UnitSphericalPoint`s, `Planar()` otherwise.
- An `(x, y)` axis pair: `Planar()`.
- An object with a `best_manifold` method: `best_manifold(x)`.
- Any other object: the manifold of its grid, `best_manifold(GridInterface.gridify(x))`.
  A native grid or field therefore only has to define `gridify`.
"""
input_manifold(x) = declared_manifold(x)
input_manifold(x::AbstractMatrix) = _isbare(x) ? _guess_manifold(x) : declared_manifold(x)
input_manifold(x::AbstractVector) = _ispolygons(x) ? _guess_manifold(x) : declared_manifold(x)
input_manifold(::NTuple{2,AbstractVector{<:Real}}) = Planar()

# The object is asked first, so that its grid is not built only to read the manifold.
declared_manifold(x) =
    hasmethod(best_manifold, Tuple{typeof(x)}) ? best_manifold(x) : best_manifold(GridInterface.gridify(x))
