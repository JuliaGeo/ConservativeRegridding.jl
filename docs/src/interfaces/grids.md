# Grid Interface

```@meta
CurrentModule = ConservativeRegridding
```

ConservativeRegridding regrids [GridInterface](https://github.com/JuliaGeo/GridInterface.jl)
grids. `Regridder(dst, src)` does four things:

1. It turns each input into a grid.
2. It builds each grid's tree with
   `GridInterface.treeify(grid; leaf_capacity = ForSweeps())`.
3. It sweeps the two trees for candidate cell pairs.
4. It clips `cell_geometry(src, i)` against `cell_geometry(dst, j)` for every
   candidate.

An input becomes a grid in one of three ways:

- A GridInterface grid is used as it is.
- A bare array becomes one of the shipped grids: a matrix of corner points, a
  matrix or vector of polygons, or an `(x, y)` pair of axis vectors.
- Any other object goes through `GridInterface.gridify`. The package extensions
  define it for their native grids and fields.

To regrid your own grid type, implement GridInterface for it. To regrid an
object that carries a grid, such as a field, give it a `GridInterface.gridify`
method that returns the grid.

## The verbs the regridder uses

```julia
import GridInterface
import GeometryOpsCore as GOCore

struct MyGrid{M<:GOCore.Manifold}
    manifold::M   # GOCore.Spherical(), GOCore.Planar(), ...
    ...
end

GridInterface.isgrid(::MyGrid) = true
GridInterface.ncells(g::MyGrid) = <number of cells>
GridInterface.cell_geometry(g::MyGrid, i::Integer) = <polygon of cell i (1-based)>
GOCore.best_manifold(g::MyGrid) = g.manifold
```

| verb | what the regridder does with it |
|---|---|
| `ncells(grid)` | sizes the weight matrix, `(ncells(dst), ncells(src))`; rows and columns are the linear indices of the field data |
| `cell_geometry(grid, i)` | the polygon the clipper sees; spherical grids use `UnitSphericalPoint` vertices, e.g. `GI.Polygon(SA[GI.LinearRing(SA[p1, p2, p3, p4, p1])])` |
| `best_manifold(grid)` | the manifold the grid stores, which areas and intersections are measured on (areas in the square of its radius unit); both grids must agree, or the manifold is passed as `Regridder(manifold, dst, src)` |
| `cell_extent(grid, i)` | bounds the cell for the tree: a `SphericalCap`, or an `Extents.Extent` on the plane; default: the geometry's extent |
| `cellshape(grid)` | chooses the clipping algorithm on the sphere, through [`intersection_algorithm`](@ref): GeometryOps' `OverlayNG` when either grid has `GeneralCells()`, convex-convex Sutherland-Hodgman clipping otherwise. `OverlayNG` is much slower, so declare `ConvexCells()` or `SimpleCells()` when the cells allow it |
| `treeify(grid; leaf_capacity)` | the tree the sweep walks ([below](@ref "The tree")) |

`dst_areas`/`src_areas` are the `GeometryOps.area` of `cell_geometry` on the
regridder's manifold, so a row's weights sum to exactly its destination cell's
area. A grid's own `cell_area` may be analytic (a HEALPix pixel's) and differ
from its polygon's area; the regridder reads the polygon.

Cells partition the domain when `tessellation(grid)` is `Tessellating()`;
grids with duplicated cells (the fold row of a U-pivot tripolar grid) say
`Overlapping()` and expose their active cells as a `Subset`.

## The tree

`treeify(grid; leaf_capacity = ForSweeps())` returns a `SpatialTreeInterface`
tree whose leaves emit every cell index exactly once. The sweep asks it the
four traversal questions (`isleaf`, `getchild`, `node_extent`,
`child_indices_extents`) and `split_weight(node)`, the cells under a node,
which decides which side of a node pair opens first and sizes the threaded
frontier. Which tree a grid gets:

- a lattice grid (one that joins with `@lattice` or `@structured_quadrilateral`) gets a
  quadtree cursor over its index ranges, with
  `leaf_capacity(grid, ForSweeps())` cells per leaf (16 by default);
- a `Subset` gets its parent's tree restricted to its members
  ([below](@ref "Restricting a grid"));
- a `GridAndCache` that holds a tree answers that tree;
- any other grid gets an STR R-tree over its cell extents, built on each call.

A tree whose `node_extent` computes an extent rather than reading a stored one
declares `SpatialTreeInterface.node_extent_is_expensive(::Type{MyNode}) = true`
on its node type; GridInterface's cursors do, and its restricted cursors
forward it. CR's sweep reads each opened child's extent once per visit and
carries it down the descent; the trait serves consumers that cache child
extents, such as `SpatialTreeInterface.dual_depth_first_search`.

## Restricting a grid

Regrid part of a grid (the wet cells of an ocean grid, one region's cells) by
passing a `Subset`: `GridInterface.subset(grid, cells)` for strictly ascending
indices `cells`. A subset is a grid in its own right with indices
`1:length(cells)`, so the weight matrix is sized to the members, and its tree
is the parent's own tree restricted by `GridInterface.subtree(grid, cells)`:
the same nodes and extents, children whose `index_span` (a bound on the
parent indices under a node) misses every member dropped, leaves emitting
members only. A custom tree takes part by answering `index_span(node)`; a
tree that cannot say cheaply answers `nothing` and is filtered at its leaves,
and a grid with no tree of its own gets an R-tree over the members.

## Structured grids

For shared-vertex quadrilaterals (one or several faces), write
`GridInterface.Structured.@structured_quadrilateral MyGrid` after the struct and implement
the face geometry and seam hooks (`facesize`, `facevertex`, `facecross`, ...).
The macro defines the quadtree cursor, extents, neighbours and point location
as methods on `MyGrid`. It also makes the type a grid, so `isgrid` needs no
method. A grid that writes one of those verbs itself lists it:
`@structured_quadrilateral MyGrid except = (cellshape,)`. `nfaces`
defaults to one; `faceindex` and `facecell` default to concatenated
column-major face numbering. Override those mappings for native field
ordering, as the ClimaCore, Healpix and RingGrids providers do.
Custom numbering also declares `facecolumnmajor` false when needed.
`CellBasedGrid` (a corner matrix), `RegularGrid` (two axis vectors) and the
Oceananigans providers also implement this shared-vertex contract.

A grid that writes `GridInterface.Structured.@lattice MyGrid` instead gets
face-shaped storage and the quadtree cursor, and defines `cell_geometry` itself.
`ExplicitPolygonGrid` is such a grid. It stores a polygon matrix in column-major order;
the polygons define cell geometry and topology independently of their matrix
positions. Use it for polygon matrices whose adjacent entries may have
unrelated vertices or whose cells contain holes.

## Storing what the sweep reads

The sweep reads the same extents and polygons many times. `Regridder` holds them
beside the grid while it builds the weights, the cells for the clipping and the tree
for the sweep:

```julia
using GridInterface.Caches
using GridInterface: cell_geometry, cell_extent, treeify
cells = GridAndCache(grid, cell_geometry)
tree = treeify(GridAndCache(cells, cell_extent, treeify => GridInterface.ForSweeps()))
```

- The extent of every cell is stored where it is costly
  (`GridInterface.has_expensive_cell_extent`) and the leaves of the tree read it
  (`GridInterface.has_cell_extent_leaves`). An R-tree has extents of its own.
- A tree that computes its node extents keeps each one from its first visit.
- The cells are stored only for a grid whose polygons are costly to compute. It says
  so with `GridInterface.has_expensive_cell_geometry(::MyGrid) = true`.
- A structured quadrilateral grid then stores its vertices. Any other grid whose
  polygons GridInterface makes from `cell_boundary` stores the rings, and the rest
  store the polygons.

Say which verbs your grid leaves to GridInterface, so that they read what is held:

```julia
using GridInterface.Caches: derivedverbs_except
GridInterface.derivedverbs(::MyGrid) = derivedverbs_except(GridInterface.cell_geometry)
```

Leave out each verb that your type has a method for. Without `derivedverbs` the
weights are the same, but the tree is built from the grid and computes the
polygons and extents again.

A grid with its own `treeify` also says whether the leaves of its tree carry
`cell_extent(grid, i)`, so that they read the stored extents:

```julia
GridInterface.has_cell_extent_leaves(::MyGrid) = true
```

This is the experimental `autowrap` keyword of [`Regridder`](@ref). Pass
`autowrap = false` to switch it off. The result is the same either way.
[`intersection_areas`](@ref) never wraps a grid.

## Supplying a tree

Pair a grid with a tree you already have:

```julia
GridInterface.GridAndCache(grid, GridInterface.treeify => GridInterface.Given(tree))
```

`treeify` then answers that tree. Any `SpatialTreeInterface` tree whose leaves
emit the grid's cell indices works (an `STRtree` of the polygons, say).

## Checklist

- [ ] `ncells` matches the field's linear index domain
- [ ] `cell_geometry` winds counter-clockwise with the right vertex type
- [ ] the grid stores its manifold and `best_manifold` returns that field
- [ ] `cellshape` says `ConvexCells()` only for convex cells
- [ ] `tessellation` says `Overlapping()` when cells duplicate
- [ ] `treeify` emits every cell index once (`GridInterface.subtree_indices`)
