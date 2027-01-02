module ConservativeRegriddingRingGridsExt

import ConservativeRegridding
using ConservativeRegridding: lattice_crossing, lattice_fan

using RingGrids

import GeometryOpsCore: best_manifold, manifold, Manifold, Spherical
import GeometryOps as GO
import GeoInterface as GI
import StaticArrays: SA, SVector

import GridInterface
using GridInterface: UnitSphericalPoint
using GridInterface.Caches: DERIVED_VERBS, derivedverbs_except
using GridInterface.Structured
import GridInterface.Structured: nfaces, facesize, facevertex, faceindex, facecell, facecross, facefan,
    facecolumnmajor, has_faceaxes, faceaxes, facecoords, faceperiod, FaceSeams, seamcross


best_manifold(grid::RingGrids.AbstractGrid) = Spherical()
best_manifold(field::RingGrids.AbstractField) = best_manifold(field.grid)
ConservativeRegridding.declared_manifold(x::Union{RingGrids.AbstractGrid, RingGrids.AbstractField}) = best_manifold(x)

# OctaHEALPix closed forms: ring-order <-> (ring, quadrant, index) <-> (r, c) and cell corners.
include("octahealpix.jl")

# Standard 12-face HEALPix closed forms: `xyf2loc`, pixel polygons, ring-order <-> (face, x, y).
include("healpix.jl")

# GridInterface providers over those closed forms (see providers.jl).
include("providers.jl")

# These methods are on types and a function that ConservativeRegridding does not
# own.  They move to RingGrids with the providers once GridInterface is released.
"""
    GridInterface.gridify(grid::RingGrids.AbstractGrid)
    GridInterface.gridify(field::RingGrids.AbstractField)

Return the GridInterface grid of a RingGrids grid.  A field gives the grid of
`field.grid`.

- A full grid gives a [`FullRingGrid`](@ref).
- A `HEALPixGrid` gives a [`HEALPixRingGrid`](@ref).
- An `OctaHEALPixGrid` gives an [`OctaHEALPixRingGrid`](@ref).
- Any other grid gives a [`ReducedRingGrid`](@ref).
"""
GridInterface.gridify(grid::RingGrids.AbstractFullGrid) = FullRingGrid(grid)
GridInterface.gridify(grid::RingGrids.HEALPixGrid) = HEALPixRingGrid(grid)
GridInterface.gridify(grid::RingGrids.OctaHEALPixGrid) = OctaHEALPixRingGrid(grid)
GridInterface.gridify(grid::RingGrids.AbstractGrid) = ReducedRingGrid(grid)
GridInterface.gridify(field::RingGrids.AbstractField) = GridInterface.gridify(field.grid)

end
