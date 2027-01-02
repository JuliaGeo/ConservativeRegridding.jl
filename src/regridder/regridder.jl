import GeometryOps as GO
import GeometryOpsCore as GOCore
import GeoInterface as GI
using GridInterface: cell_extent, cellshape, CellShape, GeneralCells
using GridInterface.Caches: GridAndCache, has_cell_extent_leaves

const DEFAULT_MANIFOLD = GeometryOps.Planar()
const DEFAULT_FLOATTYPE = Float64
const DEFAULT_MATRIX = SparseArrays.SparseMatrixCSC{DEFAULT_FLOATTYPE}
const DEFAULT_MATRIX_CONSTRUCTOR = SparseArrays.spzeros # SparseCSC for regridder

"""
    abstract type AbstractRegridder

Defines an interface for regridding operators.

Any subtype must implement the following methods:
- ` regrid!(dst_field::AbstractVector, regridder::AbstractRegridder, src_field::AbstractVector)`

See also: [`Regridder`](@ref).
"""
abstract type AbstractRegridder end

# Primary `Regridder` struct.
struct Regridder{W, A, V} <: AbstractRegridder
    "Matrix of area intersections between cells on the source and destination grid"
    intersections :: W
    "Vector of areas on the destination grid"
    dst_areas :: A
    "Vector of areas on the source grid"
    src_areas :: A
    "Dense vectors used as work-arrays if trying to regrid non-contiguous memory"
    dst_temp :: V
    "Dense vectors used as work-arrays if trying to regrid non-contiguous memory"
    src_temp :: V
end

function Base.show(io::IO, regridder::Regridder{W, A, V}) where {W, A, V}
    n2, n1 = size(regridder)
    println(io, "$n2×$n1 Regridder{$W, $A, $V}")
    Base.print_array(io, regridder.intersections)
    println(io, "\n\nSource areas: ", regridder.src_areas)
    print(io, "Dest.  areas: ", regridder.dst_areas)
end

"""$(TYPEDSIGNATURES)
Return a Regridder for the backwards regridding, i.e. from destination to source grid.
Does not copy any data, i.e. regridder for forward and backward share the same underlying arrays."""
LinearAlgebra.transpose(regridder::Regridder) =
    Regridder(transpose(regridder.intersections), regridder.src_areas, regridder.dst_areas, regridder.src_temp, regridder.dst_temp)

Base.size(regridder::Regridder, args...) = size(regridder.intersections, args...)

function LinearAlgebra.normalize!(regridder::Regridder)
    (; intersections) = regridder
    norm = maximum(intersections)   # TODO is this the best normalizer?
    intersections ./= norm

    regridder.src_areas ./= norm
    regridder.dst_areas ./= norm
    return regridder
end

"""
    Regridder(dst, src; normalize = false, intersection_operator, threaded = true,
              autowrap = true, kwargs...)
    Regridder(manifold, dst, src; kwargs...)

Build the conservative regridder from `src` to `dst`.  It holds the sparse matrix of
the intersection areas of every overlapping pair of cells, and the cell areas of both
grids.

`dst` and `src` are each one of:

- a GridInterface grid;
- an object with a `GridInterface.gridify` method, such as the native grids and
  fields of the package extensions;
- a bare array: a matrix of corner points, a matrix or vector of polygons, or an
  `(x, y)` pair of axis vectors.

The two-argument method computes on the grids' own manifold, which must be the same
for both.  The three-argument method computes everything on `manifold`, including the
areas.  Use it for grids of different radii.

Keywords:

- `intersection_operator`: the operator that measures each pair of cells.  The default
  is a [`DefaultIntersectionOperator`](@ref) running the algorithm that
  [`intersection_algorithm`](@ref)`(manifold, src, dst)` returns.
- `normalize`: divide the matrix and the areas by the largest matrix entry.
- `threaded`: search and assemble on several tasks.
- `autowrap`: experimental.  When `true`, what is read many times is held in a
  `GridInterface.GridAndCache` while the regridder is built: the extents of the tree's
  nodes and leaves where they are expensive, and where
  `GridInterface.has_expensive_cell_geometry` is `true` also the cells, as the
  vertices of a structured quadrilateral grid and the rings or polygons of any other.
  It costs memory in proportion to the number of cells and does not change the result.
  Pass `false` to compute everything from the grid on each read.
- `npartitions`, `progress`, `cache`: passed to [`intersection_areas`](@ref).

The regridder builds the tree of each grid with
`treeify(grid; leaf_capacity = ForSweeps())` and reads the cells with `cell_geometry`.
The cell areas are the areas of those polygons.
"""
function Regridder(dst, src; kwargs...)
    dst_manifold = input_manifold(dst)
    src_manifold = input_manifold(src)

    # Manifolds are never promoted implicitly: `best_manifold` guesses for input that
    # declares none, so a mismatch is as likely a bad guess as a deliberate mix.
    dst_manifold == src_manifold || throw(ArgumentError("""
    Destination and source manifolds must be the same.  Got $dst_manifold (destination) and $src_manifold (source).

    Pass the manifold to compute on explicitly: `Regridder(manifold, dst, src)`."""))

    return Regridder(dst_manifold, dst, src; kwargs...)
end

function Regridder(
        manifold::M, dst, src;
        normalize = false,
        intersection_operator = nothing,
        threaded = True(),
        autowrap::Bool = true,
        kwargs...
    ) where {M <: Manifold}
    # Turn the destination and source inputs into grids.
    dst_grid = input_grid(manifold, dst)
    src_grid = input_grid(manifold, src)

    # The grids choose the clipping algorithm here, and nowhere else.
    op = if intersection_operator === nothing
        DefaultIntersectionOperator(intersection_algorithm(manifold, src_grid, dst_grid))
    else
        intersection_operator
    end

    # Every cell is read once per candidate pair and once more for its area.
    dst = autowrap ? cached_grid(dst_grid) : dst_grid
    src = autowrap ? cached_grid(src_grid) : src_grid
    dst_tree = treeify(dst; leaf_capacity = ForSweeps())
    src_tree = treeify(src; leaf_capacity = ForSweeps())

    _threaded = booltype(threaded)

    # Compute the intersection areas.
    intersections = intersection_areas(
        manifold,
        _threaded,
        dst, src;
        intersection_operator = op,
        dst_tree, src_tree,
        kwargs...
    )

    # Compute the areas of each cell
    # of the destination and source grids.
    dst_areas = areas(manifold, dst)
    src_areas = areas(manifold, src)

    # TODO: make this GPU-compatible?
    # Allocate temporary arrays for the regridding operation -
    # in case the destination and source fields are not contiguous in memory.
    dst_temp = zeros(length(dst_areas))
    src_temp = zeros(length(src_areas))

    # Construct the regridder.  Normalize if requested.
    regridder = Regridder(intersections, dst_areas, src_areas, dst_temp, src_temp)
    normalize && LinearAlgebra.normalize!(regridder)

    return regridder
end

# `grid` with what is read many times held beside it: for the clipping the cells, where they
# are expensive, and for the dual walk the tree with its extents.
cached_grid(grid) = hold_tree(GridAndCache(grid, cell_geometry))

# The cell extents are held only for a tree whose leaves read them. An R-tree stores its own.
# This is a call of its own because the extents of a spherical `RegularGrid` take about 1.5
# times as long to compute when it is inlined where the vertices are stored.
@noinline hold_tree(grid) = has_cell_extent_leaves(grid) ?
    GridAndCache(grid, cell_extent, treeify => ForSweeps()) : GridAndCache(grid, treeify => ForSweeps())

"""
    intersection_algorithm(manifold, src, dst) -> GeometryOps algorithm

Return the GeometryOps clipping algorithm [`Regridder`](@ref) uses to intersect the
cells of the grids `src` and `dst` on `manifold`.  `Regridder` calls this once, when
it is constructed without an `intersection_operator`.

The choice is:

- on `Planar`: `GeometryOps.FosterHormannClipping(Planar())`;
- on `Spherical`: `GeometryOps.ConvexConvexSutherlandHodgman(manifold)`;
- on `Spherical`, when `GridInterface.cellshape` of either grid is `GeneralCells`:
  `GeometryOps.OverlayNG(manifold)`.

`OverlayNG` handles cells that are not convex, cells with holes and cells that share
an edge.  It is several hundred times slower per pair of cells than the convex
algorithm.  Grids with `SimpleCells` get the convex algorithm on the sphere, like
grids with `ConvexCells`.

This is the extension point for the choice of algorithm.  A package can add a method
for its own grid types, for example
`intersection_algorithm(manifold::Spherical, src::MyGrid, dst::MyGrid)`.
"""
intersection_algorithm(manifold, src, dst) =
    _intersection_algorithm(manifold, cellshape(src), cellshape(dst))

_intersection_algorithm(::Planar, ::CellShape, ::CellShape) = GO.FosterHormannClipping(Planar())
_intersection_algorithm(m::Spherical, ::CellShape, ::CellShape) = GO.ConvexConvexSutherlandHodgman(m)
_intersection_algorithm(m::Spherical, ::GeneralCells, ::CellShape) = GO.OverlayNG(m)
_intersection_algorithm(m::Spherical, ::CellShape, ::GeneralCells) = GO.OverlayNG(m)
_intersection_algorithm(m::Spherical, ::GeneralCells, ::GeneralCells) = GO.OverlayNG(m)

"""
    areas(manifold, grid) -> Vector{Float64}
    areas(grid)

The areas of the cells of `grid`, in index order, measured on `manifold`.
`grid` is anything [`Regridder`](@ref) accepts.

Each area is the `GeometryOps.area` of `cell_geometry(grid, i)`, the polygon the
engine clips, so the weights of a regridder sum to exactly these areas.  The
grid's own `cell_area` can differ, because it may be analytic, as a HEALPix
pixel's is.  A degenerate cell, such as a layout ghost, has area zero.
"""
function areas(manifold::GOCore.Manifold, item)
    grid = input_grid(manifold, item)
    return Float64[Float64(GO.area(manifold, cell_geometry(grid, i))) for i in 1:ncells(grid)]
end
areas(item) = areas(input_manifold(item), item)
