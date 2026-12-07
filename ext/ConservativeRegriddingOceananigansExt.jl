module ConservativeRegriddingOceananigansExt

using Oceananigans
using Oceananigans.AbstractOperations: AbstractOperations, RegriddedOperation
using Oceananigans.Architectures: Architectures, architecture, CPU
using Oceananigans.Fields: Fields, AbstractField, Field
using Oceananigans.Grids: ξnode, ηnode, Sides, Closed, CenterFolded
using Oceananigans.Fields: AbstractField
using Oceananigans.Architectures: CPU, architecture
using Oceananigans.DistributedComputations: DistributedGrid, reconstruct_global_grid, concatenate_local_sizes, index2rank
using Oceananigans.ImmersedBoundaries: underlying_grid
using Oceananigans.Utils: launch!, KernelParameters
using KernelAbstractions: @kernel, @index

using ConservativeRegridding
using ConservativeRegridding: Regridder, ExampleFieldFunction
using ConservativeRegridding.Trees

import GeoInterface as GI
import GeometryOps as GO
import GeometryOpsCore as GOCore
import GeometryOps: SpatialTreeInterface as STI
import Oceananigans.Architectures: on_architecture

instantiate(L) = L()

function compute_cell_matrix(field::AbstractField)
    compute_cell_matrix(field.grid)
end

function compute_cell_matrix(grid::Oceananigans.Grids.AbstractGrid)
    Nx, Ny, _ = size(grid)
    ℓx, ℓy    = Center(), Center()

    if isnothing(ℓx) || isnothing(ℓy)
        error("cell_matrix can only be computed for fields with non-nothing horizontal location.")
    end

    FT = eltype(grid)

    cell_matrix = Array{Tuple{FT, FT}}(undef, Nx+1, Ny+1)

    # Not GPU compatible so we need to move the grid on the CPU
    cpu_grid = on_architecture(CPU(), grid)
    _compute_cell_matrix!(cell_matrix, Nx+1, Ny+1, ℓx, ℓy, cpu_grid)

    return cell_matrix
end

compute_cell_matrix(grid::DistributedGrid) = compute_cell_matrix(reconstruct_global_grid(grid))

# The global grid's tree, so that a folded grid keeps its fold-aware tree on every process.
Trees.treeify(manifold::GOCore.Spherical, grid::DistributedGrid) = Trees.treeify(manifold, reconstruct_global_grid(grid))

# Cells of a distributed grid are numbered in the global grid, `i` fastest.
function ConservativeRegridding.local_indices(x::Union{DistributedGrid, AbstractField{<:Any, <:Any, <:Any, <:DistributedGrid}}, n, pid)
    arch = architecture(x)
    nx, ny = size(x, 1), size(x, 2)
    nxs = concatenate_local_sizes(nx, arch, 1)
    nys = concatenate_local_sizes(ny, arch, 2)
    rx, ry, _ = arch.local_index
    i₀, j₀, Nx = sum(nxs[1:rx-1]), sum(nys[1:ry-1]), sum(nxs)
    owned = vec([i₀ + i + Nx * (j₀ + j - 1) for i in 1:nx, j in 1:ny])
    x_ends, y_ends = cumsum(nxs), cumsum(nys)
    owner(g) = index2rank(searchsortedfirst(x_ends, mod1(g, Nx)), searchsortedfirst(y_ends, cld(g, Nx)), 1, arch.ranks...) + 1
    return owned, owner
end

flip(::Face) = Center()
flip(::Center) = Face()

function _compute_cell_matrix!(cell_matrix, Fx, Fy, ℓx, ℓy, grid)
    for j in 1:Fy, i in 1:Fx
        vx = flip(ℓx)
        vy = flip(ℓy)

        xl = ξnode(i, j, 1, grid, vx, vy, nothing)
        yl = ηnode(i, j, 1, grid, vx, vy, nothing)

        @inbounds cell_matrix[i, j] = (xl, yl)
    end
end


using StaticArrays

"""
    PaddedTreeWrapper(tree, n_padding, padding_polygon, index_offset)

Wraps a spatial tree and adds `n_padding` ghost cells after the real cells.
Ghost cells return `padding_polygon` from `getcell` and have zero area.
They do NOT participate in the spatial tree traversal (dual DFS won't find them
as candidates), ensuring they don't contribute to intersection computations.

This is used for TripolarGrid fold rows where duplicate cells must be present
for dimension matching but should not contribute to intersections.
"""
struct PaddedTreeWrapper{T, P} <: Trees.AbstractTreeWrapper
    tree::T
    n_padding::Int
    padding_polygon::P
    index_offset::Int
end

Base.parent(w::PaddedTreeWrapper) = w.tree

# Override ncells to include padding
function Trees.ncells(w::PaddedTreeWrapper)
    real = Trees.ncells(parent(w))
    return (real[1] + w.n_padding, real[2])
end

function Trees.ncells(w::PaddedTreeWrapper, dim::Int)
    if dim == 1
        return Trees.ncells(parent(w), 1) + w.n_padding
    else
        return Trees.ncells(parent(w), dim)
    end
end

# Unlike transparent tree wrappers, this one extends the leaf-index domain with
# padding after an offset range, so its dense global domain ends at the last
# padded cell rather than at the wrapped cursor's last real cell.
Trees.cell_index_count(w::PaddedTreeWrapper) =
    w.index_offset + Int(prod(Trees.ncells(w)))

# Override getcell(w, i) for individual cell access
function Trees.getcell(w::PaddedTreeWrapper, i::Int)
    local_i = i - w.index_offset
    n_real = prod(Trees.ncells(parent(w)))
    if local_i <= n_real
        return Trees.getcell(parent(w), i)
    else
        return w.padding_polygon
    end
end

# Override getcell(w) for iteration over all cells (including ghost)
function Trees.getcell(w::PaddedTreeWrapper)
    real_cells = Trees.getcell(parent(w))
    ghost_cells = (w.padding_polygon for _ in 1:w.n_padding)
    return Iterators.flatten((real_cells, ghost_cells))
end

# Define the ConservativeRegridding interface for Oceananigans grids.

function Trees.treeify(
    manifold::GOCore.Spherical,
    grid::Oceananigans.Grids.ZRegOrthogonalSphericalShellGrid{<: Number, <: Any, Sides{Closed, CenterFolded}}
)
    # Compute the matrix of vertices - for an n×m grid, this is an (n+1)×(m+1) matrix of vertices.
    cells_longlat = compute_cell_matrix(grid)
    cells_unitspherical = GO.UnitSphereFromGeographic().(cells_longlat)

    Nx = size(cells_unitspherical, 1) - 1
    Ny = size(cells_unitspherical, 2) - 1
    Nhalf = Nx ÷ 2
    @assert iseven(Nx) "CenterFolded requires even number of cells in x"

    # 1. Rest of grid: all rows except the fold row → Nx × (Ny-1) cells
    rest_vertices = cells_unitspherical[:, 1:Ny]
    rest_grid = Trees.CellBasedGrid(manifold, rest_vertices)
    N_rest = Nx * (Ny - 1)

    # 2. Fold row halves.
    #    In a CenterFolded grid, fold-row cell (i, Ny) is the same physical
    #    quadrilateral as cell (Nx+1-i, Ny) — the fold reflects the row across
    #    its midpoint.  Each physical cell therefore shows up at two field slots.
    #    We treat half of each pair as a "real" polygon in the spatial tree
    #    and the other half as a degenerate ghost cell; the dual DFS only
    #    finds candidates for the real cells, so the matrix has at most one
    #    nonzero column (or row) per physical cell.
    #
    #    Partition (Nquarter = Nhalf÷2):
    #       left half:  real = 1..Nquarter,           ghost = Nquarter+1..Nhalf
    #       right half: real = Nhalf+1..Nhalf+Nquarter, ghost = ...Nx
    #    Real partner mapping is across-the-row: real i ↔ ghost (Nx+1-i).
    #
    #    Partner slots end up with zero matrix rows/columns, so after `mul!` (and
    #    normalize) they hold 0 or NaN.  `finalize_regridding!` below mirrors each
    #    primary's value into its partner so the field shows the same physical
    #    value on both copies.
    Nquarter = Nhalf ÷ 2

    # Build CellBasedGrids with only the unique cells (Nquarter per half)
    left_real_grid = Trees.CellBasedGrid(manifold, cells_unitspherical[1:Nquarter+1, Ny:Ny+1])
    right_real_grid = Trees.CellBasedGrid(manifold, cells_unitspherical[Nhalf+1:Nhalf+Nquarter+1, Ny:Ny+1])

    # Create degenerate polygon for ghost cells (all vertices at the same point)
    p = cells_unitspherical[1, Ny]
    ghost_polygon = GI.Polygon(SA[GI.LinearRing(SA[p, p, p, p, p])])

    # Build quadtree cursors over only the real cells, then wrap with
    # PaddedTreeWrapper to add ghost cells for dimension matching.
    # Ghost cells are never in the spatial tree → never intersection candidates.
    left_cursor = Trees.IndexOffsetQuadtreeCursor(left_real_grid, N_rest)
    left_padded = PaddedTreeWrapper(left_cursor, Nquarter, ghost_polygon, N_rest)

    right_cursor = Trees.IndexOffsetQuadtreeCursor(right_real_grid, N_rest + Nhalf)
    right_padded = PaddedTreeWrapper(right_cursor, Nquarter, ghost_polygon, N_rest + Nhalf)

    # Wrap all sub-trees in KnownFullSphereExtentWrapper so their top-level extents
    # don't cause the dual DFS to incorrectly prune candidate pairs.
    rest_tree = Trees.KnownFullSphereExtentWrapper(Trees.IndexOffsetQuadtreeCursor(rest_grid, 0))
    left_top_tree = Trees.KnownFullSphereExtentWrapper(left_padded)
    right_top_tree = Trees.KnownFullSphereExtentWrapper(right_padded)

    # Combine into a multi-tree; offsets are cumulative cell counts for searchsortedfirst
    tree = Trees.MultiTreeWrapper(
        [rest_tree, left_top_tree, right_top_tree],
        [N_rest, N_rest + Nhalf, N_rest + 2 * Nhalf]
    )

    return Trees.KnownFullSphereExtentWrapper(tree)
end

# Includes the north rank of a latitude-slab distributed grid, whose fold row is local.
const CenterFoldedGrid = Oceananigans.Grids.ZRegOrthogonalSphericalShellGrid{<: Number, <: Any, <: Sides{<: Any, CenterFolded}}

#####
##### `regrid!` plumbing for Oceananigans fields.
#####
##### A `Field` is a 3D AbstractArray with halos.  `interior(field)` strips the
##### halos but is non-contiguous in memory (row stride includes halo width), so
##### it cannot be a `DenseVector` and `mul!` cannot operate on it directly.
##### We route through the regridder's dense temp buffers via `copyto!`.

ConservativeRegridding.extract_source_arraylike(::Oceananigans.AbstractField, regridder; kwargs...) = regridder.src_temp
ConservativeRegridding.extract_dest_arraylike(::Oceananigans.AbstractField, regridder;   kwargs...) = regridder.dst_temp

function ConservativeRegridding.initialize_regridding!(regridder, field::Oceananigans.AbstractField, src_arraylike::AbstractVector; kwargs...)
    copyto!(src_arraylike, vec(interior(field)))
    return regridder
end

function ConservativeRegridding.finalize_regridding!(field::Oceananigans.AbstractField, regridder, dst_arraylike::AbstractVector; normalize = true, kwargs...)
    if normalize
        dst_arraylike ./= regridder.dst_areas
    end
    mirror_fold_partners!(dst_arraylike, field.grid)
    copyto!(vec(interior(field)), dst_arraylike)
    return field
end

# Partner slots in a folded grid have zero rows in the intersection matrix, so
# after mul!/normalize they hold 0 (or 0/0 = NaN).  Copy each primary's value
# into its partner so the field shows the same physical value on both copies.
# Real (primary) locals along the fold row are 1..Nquarter and Nhalf+1..Nhalf+Nquarter;
# the partner of local r is Nx+1-r.
mirror_fold_partners!(_, _) = nothing

function mirror_fold_partners!(dst, grid::CenterFoldedGrid)
    Nx = size(grid, 1)
    Ny = size(grid, 2)
    Nq = Nx ÷ 4
    Nh = Nx ÷ 2
    fold_offset = (Ny - 1) * Nx
    arch = grid.architecture
    _mirror_fold_partners!(Oceananigans.Architectures.device(arch), 16, 2Nq)(
        dst, Nx, Nh, Nq, fold_offset
    )
    return dst
end

@kernel function _mirror_fold_partners!(dst, Nx, Nh, Nq, fold_offset)
    i = @index(Global)
    r = ifelse(i ≤ Nq, i, i + Nh - Nq)
    @inbounds dst[Nx + 1 - r + fold_offset] = dst[r + fold_offset]
end

function Trees.treeify(
    manifold::GOCore.Spherical,
    grid::Oceananigans.Grids.AbstractGrid
)
    # Compute the matrix of vertices - for an n×m grid, this is an (n+1)×(m+1) matrix of vertices.
    cells_longlat = compute_cell_matrix(grid) # from oceananigans_common.jl
    # Cells come in long-lat coords - convert to unit spherical.
    # This makes things substantially more efficient at query and intersection time.
    cells_unitspherical = GO.UnitSphereFromGeographic().(cells_longlat)
    # Define the grid, which is the base of the quadtree we will construct
    # on top of it.
    grid = Trees.CellBasedGrid(
        manifold, 
        cells_unitspherical
    )
    # We choose to build a quadtree on top of this grid.
    # To do this we choose a top-down subdividing quadtree.
    tree = Trees.TopDownQuadtreeCursor(grid)
    # Finally, this is slightly unnecessary but makes me feel good,
    # we wrap the tree in a known-extent wrapper.  This should actually not be done
    # for long-lat grids that don't cover the whole sphere - TODO.
    return Trees.KnownFullSphereExtentWrapper(tree)
end

function Trees.treeify(manifold::GOCore.Planar, grid::Oceananigans.RectilinearGrid)
    # Compute the matrix of verti|ces - for an n×m grid, this is an (n+1)×(m+1) matrix of vertices.
    cells = compute_cell_matrix(grid) # from oceananigans_common.jl
    # Define the grid, which is the base of the quadtree we will construct
    # on top of it.
    grid = Trees.CellBasedGrid(manifold, cells)
    tree = Trees.TopDownQuadtreeCursor(grid)
    return tree
end

Trees.treeify(field::Oceananigans.Field) = Trees.treeify(field.grid)
Trees.treeify(field::Oceananigans.AbstractField) = Trees.treeify(field.grid)

Trees.treeify(manifold::GOCore.Manifold, field::Oceananigans.Field) = Trees.treeify(manifold, field.grid)
Trees.treeify(manifold::GOCore.Manifold, field::Oceananigans.AbstractField) = Trees.treeify(manifold, field.grid)

# Also define which manifold the grid lives on.  This gives us accurate area as well for any simulation
# (e.g. on Mars?!)
GOCore.best_manifold(grid::Oceananigans.RectilinearGrid) = GO.Planar()
GOCore.best_manifold(grid::Oceananigans.LatitudeLongitudeGrid) = GO.Spherical(; radius = grid.radius)
GOCore.best_manifold(grid::Oceananigans.OrthogonalSphericalShellGrid) = GO.Spherical(; radius = grid.radius)
GOCore.best_manifold(grid::Oceananigans.ImmersedBoundaryGrid) = GOCore.best_manifold(grid.underlying_grid)

GOCore.best_manifold(field::Oceananigans.Field) = GOCore.best_manifold(field.grid)

# Extend the `on_architecture` method for a `Regridder` object
on_architecture(arch, r::Regridder) =
    Regridder(on_architecture(arch, r.intersections),
              on_architecture(arch, r.dst_areas),
              on_architecture(arch, r.src_areas),
              on_architecture(arch, r.dst_temp),
              on_architecture(arch, r.src_temp))

# Allow to set example data on the field
Oceananigans.set!(field::Oceananigans.Field, f::ExampleFieldFunction) = Oceananigans.set!(field, (lon, lat, z) -> f(lon, lat))

# Extend the `RegriddedOperation` type designed for ConservativeRegridding.
function AbstractOperations.RegriddedOperation(source::AbstractField{LX, LY, LZ}, destination_grid) where {LX, LY, LZ}
    source_architecture = architecture(source)
    destination_grid = Architectures.on_architecture(source_architecture, destination_grid)
    destination = Field{LX, LY, LZ}(destination_grid)

    source_grid = Architectures.on_architecture(CPU(), underlying_grid(source))
    regrid_grid = Architectures.on_architecture(CPU(), underlying_grid(destination_grid))
    regridder = Regridder(regrid_grid, source_grid)
    regridder = Architectures.on_architecture(source_architecture, regridder)

    return AbstractOperations.RegriddedOperation(destination, regridder, source)
end

function Fields.compute_at!(operation::RegriddedOperation, time)
    Fields.compute_at!(operation.source, time)
    ConservativeRegridding.regrid!(operation.destination, operation.regridder, operation.source)
    return nothing
end

end
