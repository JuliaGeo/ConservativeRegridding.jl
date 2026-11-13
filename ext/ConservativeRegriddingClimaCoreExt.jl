module ConservativeRegriddingClimaCoreExt

import ConservativeRegridding
using ConservativeRegridding: Trees
import Adapt

import GeometryOpsCore as GOCore
import GeometryOps as GO
import GeoInterface as GI

using GeometryOps.UnitSpherical: UnitSphericalPoint
using LinearAlgebra: normalize
using StaticArrays: SVector, StaticArrays

using ClimaCore:
    CommonSpaces, Fields, Spaces, Meshes, Quadratures, Topologies, DataLayouts, ClimaComms
import ClimaCore

"""
    coords_for_face(mesh::CubedSphereMesh, face_idx)::Matrix{UnitSphericalPoint}

Normalized vertex coordinates for a cubed-sphere face: an `(ne+1)×(ne+1)` matrix of points.
"""
function coords_for_face(mesh::Meshes.AbstractCubedSphere, face_idx)
    ne = mesh.ne
    coords = [
        begin
            coord = Meshes._coordinates(mesh, ϕx, ϕy, face_idx)
            usp = normalize(UnitSphericalPoint(coord.x1, coord.x2, coord.x3))
            usp
        end
        for ϕx in LinRange(-1, 1, ne+1), ϕy in LinRange(-1, 1, ne+1)
    ]

    return coords
end

function Trees.treeify(manifold::GOCore.Spherical, topology::Topologies.Topology2D{<: ClimaComms.AbstractCommsContext, <: Meshes.AbstractCubedSphere})
    mesh = topology.mesh
    ne = mesh.ne
    # There are always 6 faces of a cubed sphere -
    # see the ClimaCore docs on AbstractCubedSphere
    # for an explanation on how they are connected.
    # TODO: set the border elements of each cubed sphere face
    # explicitly equal to each other, so that there are no numerical
    # inaccuracies.
    face_idxs = 1:6
    face_coords = map(i -> coords_for_face(mesh, i), face_idxs)
    # Determine whether the elements are ordered in a space-filling curve
    # or a regular grid.
    quadtrees = if topology.elemorder isa CartesianIndices # Matrix order filling
        # Create a quadtree for each face.
        map(face_idxs, face_coords) do face_idx, coords
            Trees.IndexOffsetQuadtreeCursor(
                Trees.CellBasedGrid(manifold, coords),
                (face_idx - 1) * ne^2
            )
        end
    elseif topology.elemorder isa Vector{CartesianIndex{3}} # Some sort of space filling curve
        lin2carts = map.(
            i -> CartesianIndex((i[1], i[2])),
            Iterators.partition(topology.elemorder, length(topology.elemorder) ÷ 6)
        )
        cart2lins = map(enumerate(lin2carts)) do (face_idx, face_indices)
            mat = Matrix{Int}(undef, ne, ne)
            for (i, elem) in enumerate(face_indices)
                mat[elem] = i + (face_idx - 1) * ne^2  # Global index for child_indices_extents
            end
            mat
        end

        map(face_idxs, lin2carts, cart2lins, face_coords) do face_idx, lin2cart, cart2lin, coords
            Trees.IndexLocalizerRewrapperTree(
                Trees.ReorderedTopDownQuadtreeCursor(
                    Trees.CellBasedGrid(
                        GO.Spherical(; radius = mesh.domain.radius),
                        coords
                    ),
                    Trees.Reorderer2D(cart2lin, lin2cart)
                ),
                (face_idx - 1) * ne^2
            )
        end
    else
        error("Unknown spacefillingcurve type: $(typeof(topology.spacefillingcurve))\nExpected a CartesianIndices or a Vector{CartesianIndex{3}}")
    end

    return Trees.CubedSphereToplevelTree(quadtrees)
end

Trees.treeify(manifold::GOCore.Spherical, space::ClimaCore.Spaces.AbstractSpectralElementSpace) = Trees.treeify(manifold, Spaces.topology(space))

GOCore.best_manifold(mesh::Meshes.AbstractCubedSphere) = GOCore.Spherical(; radius = mesh.domain.radius)
GOCore.best_manifold(topology::Topologies.Topology2D) = GOCore.best_manifold(topology.mesh)
GOCore.best_manifold(space::ClimaCore.Spaces.AbstractSpectralElementSpace) = GOCore.best_manifold(Spaces.topology(space))

GOCore.best_manifold(field::ClimaCore.Fields.Field) = GOCore.best_manifold(getfield(field, :space))
Trees.treeify(manifold::GOCore.Spherical, field::ClimaCore.Fields.Field) = Trees.treeify(manifold, getfield(field, :space))

## Node extraction helpers for spectral element fields
"""
    flat_nodal_data(data::DataLayouts.DataLayout) → Vector

Flatten nodal storage to a `Vector`. Parent arrays are always 5-D
`(v, i, j, f, h)` with logical DataLayout indexing `(v, i, j, h)`. For multi-level data
the first vertical level is taken. Unlike `Fields.field2array`, accepts a raw `DataLayout`
(e.g. `Fields.field_values(coords.lat)`, `Spaces.weighted_jacobian(space)`).
"""
function flat_nodal_data(data::DataLayouts.DataLayout)
    Nv = DataLayouts.nlevels(data)
    if Nv == 1
        return vec(parent(data))
    else
        return vec(view(reshape(parent(data), Nv, :), 1, :))
    end
end

"""
    se_node_positions(space) → Vector{UnitSphericalPoint}

Positions of all SE nodes as a flat vector. Ordering: all Nq² nodes of element 1
(i fastest), then element 2, etc.
"""
function se_node_positions(space)
    coords = Fields.coordinate_field(space)
    lat_flat  = flat_nodal_data(Fields.field_values(coords.lat))
    long_flat = flat_nodal_data(Fields.field_values(coords.long))
    transform = GO.UnitSphereFromGeographic()
    return [transform((long_flat[k], lat_flat[k])) for k in eachindex(lat_flat)]
end

"""
    se_node_weights(space) → Vector{Float64}

Jacobian integration weights ``W_{e,i,j}`` for all SE nodes as a flat vector.
Same ordering as [`se_node_positions`](@ref).
"""
function se_node_weights(space)
    wj = Spaces.weighted_jacobian(space)
    return flat_nodal_data(wj)
end

# ────────────────────────────────────────────────────────────────────────────
# Inverse element map for the equiangular cubed sphere
# ────────────────────────────────────────────────────────────────────────────

"""
    element_face_local_indices(topology, elem_idx) -> (face, ie, je)

Cubed-sphere face (1–6) and local 2D indices `(ie, je)` for global element `elem_idx`.
Reads `topology.elemorder` (face-major `CartesianIndices((ne, ne, 6))` or a space-filling
permutation `Vector{CartesianIndex{3}}`), so it is correct for both regular and
Gilbert-ordered topologies.
"""
function element_face_local_indices(topology::Topologies.Topology2D, elem_idx::Int)
    ci = topology.elemorder[elem_idx]
    return ci[3], ci[1], ci[2]   # (face, ie, je)
end

"""
    inverse_element_map(space, elem_idx, x) -> (ξ, η)

Element-local reference coordinates `(ξ, η) ∈ [-1, 1]²` of a 3D sphere point `x` known to
lie inside element `elem_idx`. Delegates to `ClimaCore.Meshes.reference_coordinates`, which
handles both `IntrinsicMap` (closed-form equiangular inversion) and `NormalizedBilinearMap`
(bilinear-invert against the four corners; the cubed-sphere default). The two maps agree at
corner GLL nodes but differ at interior nodes, so a hand-rolled equiangular-only inverse
fails for the default mesh.
"""
function inverse_element_map(space::ClimaCore.Spaces.AbstractSpectralElementSpace,
                             elem_idx::Int, x)
    topology = Spaces.topology(space)
    mesh = Topologies.mesh(topology)
    face, ie, je = element_face_local_indices(topology, elem_idx)
    elem = CartesianIndex(ie, je, face)

    # ClimaCore's reference_coordinates expects a Cartesian123Point at the
    # mesh's radius scale; the inverse uses ζx/ζ0 ratios + bilinear_invert,
    # both of which are scale-equivariant, so a unit-sphere `x` works too.
    coord = ClimaCore.Geometry.Cartesian123Point(x[1], x[2], x[3])
    ξ1, ξ2 = ClimaCore.Meshes.reference_coordinates(mesh, elem, coord)
    return ξ1, ξ2
end

# ────────────────────────────────────────────────────────────────────────────
# Element Jacobian interpolator
# (docs/src/extensions/climacore.md, "FV → SE")
# ────────────────────────────────────────────────────────────────────────────

"""
    element_jacobian_at(space, WJ, elem_idx, ξ, η) -> Float64

SE element Jacobian at `(ξ, η)` via Lagrange interpolation of nodal weighted-Jacobian
values on `space`:

    Jᵉ(ξ, η) ≈ Σ_{p,q} Jᵉₚᵩ ϕₚ(ξ) ϕᵩ(η)

where `Jᵉₚᵩ = WJ[1, p, q, elem_idx] / (wₚ wᵩ)` is the unweighted Jacobian recovered from
`WJ`, a host copy of `Spaces.weighted_jacobian(space)` (DataLayout indexing `(v, i, j, h)`).
Used to evaluate the `Jᵉ` factor of the FV → SE local mass matrix at off-node quadrature
points; the `B` weights themselves do not need it (see `accumulate_principled_b`). See the
"FV → SE" section of `docs/src/extensions/climacore.md`.
"""
function element_jacobian_at(space::ClimaCore.Spaces.AbstractSpectralElementSpace,
                             WJ, elem_idx::Int, ξ, η)
    qs = Spaces.quadrature_style(space)
    ξs, ws = Quadratures.quadrature_points(Float64, qs)
    Nq = length(ξs)

    # Index the DataLayout, not parent(...): parent arrays are 5-D `(v,i,j,f,h)`.
    Mξ = Quadratures.interpolation_matrix(SVector(ξ), ξs)
    Mη = Quadratures.interpolation_matrix(SVector(η), ξs)

    Jᵉ = 0.0
    @inbounds for q in 1:Nq, p in 1:Nq
        Jₚᵩ = WJ[1, p, q, elem_idx] / (ws[p] * ws[q])
        Jᵉ += Jₚᵩ * Mξ[1, p] * Mη[1, q]
    end
    return Jᵉ
end

# ────────────────────────────────────────────────────────────────────────────
# Polygon-intersection B-accumulator
# (docs/src/extensions/climacore.md, "The intersection weights B")
# ────────────────────────────────────────────────────────────────────────────

"""
    accumulate_principled_b(manifold, space, elem_idx, intersection_polygon;
                            triangle_quad_degree) -> Matrix{Float64}

Polygon-intersection `B(k, (e, i, j))` weights for one SE element `e = elem_idx` and one
physical-space intersection polygon `intersection_polygon`. Returns an `Nq × Nq` block with

    B[i, j] ≈ Σ_t Aₜ Σ_y ωᵗʸ ϕᵢ(ξ^{t,y}) ϕⱼ(η^{t,y}),    ωᵗʸ = wʸ ρᵗʸ / Σ_y' wʸ' ρᵗʸ',

where `Aₜ` is the area of fan triangle `t` on the manifold's sphere and `ρᵗʸ` is the area
density of the map from the reference triangle onto it (`triangle_area_density`). This
approximates the physical-space form of the `B` definition,

    B[i, j] = ∫_{intersection_polygon} ϕᵢ(ξ(x)) ϕⱼ(η(x)) dA_phys.

The Jacobian factor `Jᵉ` in the reference-space definition
`B = ∫ ϕᵢ ϕⱼ Jᵉ dξ dη` is absorbed by the change of variables `dA_phys = Jᵉ dξ dη`, so it
must NOT appear here — the physical triangle areas `Aₜ` already carry it. Approach:
fan-triangulate the polygon from its centroid, apply a barycentric Gauss rule per triangle,
and evaluate the Lagrange basis at each quadrature point (`inverse_element_map` gives
`(ξ, η)`). See the "The intersection weights B" section of
`docs/src/extensions/climacore.md`.
"""
function accumulate_principled_b(
    manifold::GOCore.Manifold,
    space::ClimaCore.Spaces.AbstractSpectralElementSpace,
    elem_idx::Int,
    intersection_polygon;
    triangle_quad_degree::Int,
)
    qs = Spaces.quadrature_style(space)
    ξs, _ = Quadratures.quadrature_points(Float64, qs)
    Nq = length(ξs)

    bary, w = ConservativeRegridding.TriangleQuadrature.reference_rule(triangle_quad_degree)

    B = zeros(Float64, Nq, Nq)

    ring = GI.getexterior(intersection_polygon)
    npts = GI.npoint(ring) - 1   # exclude closing point
    npts < 3 && return B
    verts = [GI.getpoint(ring, k) for k in 1:npts]

    centroid = polygon_centroid(manifold, verts)

    for k in 1:npts
        v₁ = verts[k]
        v₂ = verts[mod1(k + 1, npts)]
        Aₜ = spherical_triangle_area(manifold, centroid, v₁, v₂)
        Aₜ ≤ 0 && continue

        # Weight each quadrature point by the area density of the map onto the physical
        # triangle, which is not constant on the sphere, and normalize the weights to sum to
        # the triangle's exact area Aₜ so that constants are integrated exactly.
        Σρ = zero(Aₜ)
        for (λ, wᵧ) in zip(bary, w)
            Σρ += wᵧ * triangle_area_density(manifold, λ, centroid, v₁, v₂)
        end

        for (λ, wᵧ) in zip(bary, w)
            xᵧ = bary_to_physical(manifold, λ, centroid, v₁, v₂)

            ξ, η = inverse_element_map(space, elem_idx, xᵧ)
            Mξ = Quadratures.interpolation_matrix(SVector(ξ), ξs)
            Mη = Quadratures.interpolation_matrix(SVector(η), ξs)

            wAᵧ = Aₜ * wᵧ * triangle_area_density(manifold, λ, centroid, v₁, v₂) / Σρ

            @inbounds for j in 1:Nq, i in 1:Nq
                B[i, j] += wAᵧ * Mξ[1, i] * Mη[1, j]
            end
        end
    end
    return B
end

# Polygon centroid: arithmetic mean of vertices, projected to sphere on Spherical.
function polygon_centroid(::GOCore.Spherical, verts)
    n = length(verts)
    sx = sum(GI.x(v) for v in verts) / n
    sy = sum(GI.y(v) for v in verts) / n
    sz = sum(GI.z(v) for v in verts) / n
    norm = sqrt(sx^2 + sy^2 + sz^2)
    return (sx / norm, sy / norm, sz / norm)
end

function polygon_centroid(::GOCore.Planar, verts)
    n = length(verts)
    sx = sum(GI.x(v) for v in verts) / n
    sy = sum(GI.y(v) for v in verts) / n
    return (sx, sy)
end

# Map barycentric (λ₁, λ₂, λ₃) on triangle (c, v₁, v₂) to a physical point.
# On the sphere, project the linear combination back to the unit sphere.
function bary_to_physical(::GOCore.Spherical, λ, c, v₁, v₂)
    cx, cy, cz = c[1], c[2], c[3]
    x₁, y₁, z₁ = GI.x(v₁), GI.y(v₁), GI.z(v₁)
    x₂, y₂, z₂ = GI.x(v₂), GI.y(v₂), GI.z(v₂)
    px = λ[1] * cx + λ[2] * x₁ + λ[3] * x₂
    py = λ[1] * cy + λ[2] * y₁ + λ[3] * y₂
    pz = λ[1] * cz + λ[2] * z₁ + λ[3] * z₂
    norm = sqrt(px^2 + py^2 + pz^2)
    return (px / norm, py / norm, pz / norm)
end

function bary_to_physical(::GOCore.Planar, λ, c, v₁, v₂)
    cx, cy = c[1], c[2]
    x₁, y₁ = GI.x(v₁), GI.y(v₁)
    x₂, y₂ = GI.x(v₂), GI.y(v₂)
    return (λ[1] * cx + λ[2] * x₁ + λ[3] * x₂,
            λ[1] * cy + λ[2] * y₁ + λ[3] * y₂)
end

# Area density, up to a constant factor, of the map from barycentric coordinates onto the
# physical triangle (c, v₁, v₂) at λ. On the sphere, `bary_to_physical` is the flat triangle
# followed by the radial projection p ↦ p/|p|, whose area density is d/|p|³, where d is the
# distance from the origin to the flat triangle's plane; d cancels when the quadrature
# weights are normalized. On the plane the map is affine, so the density is constant.
function triangle_area_density(::GOCore.Spherical, λ, c, v₁, v₂)
    px = λ[1] * c[1] + λ[2] * GI.x(v₁) + λ[3] * GI.x(v₂)
    py = λ[1] * c[2] + λ[2] * GI.y(v₁) + λ[3] * GI.y(v₂)
    pz = λ[1] * c[3] + λ[2] * GI.z(v₁) + λ[3] * GI.z(v₂)
    return 1 / sqrt(px^2 + py^2 + pz^2)^3
end

triangle_area_density(::GOCore.Planar, λ, c, v₁, v₂) = 1.0

# Spherical triangle area on the manifold's sphere (spherical excess times radius²) via
# GeometryOps. Build the ring out of `UnitSphericalPoint`s so GeometryOps treats them as 3D
# unit-sphere coordinates rather than (lon, lat, _) geographic tuples.
function spherical_triangle_area(manifold::GOCore.Spherical, p₁, p₂, p₃)
    q₁ = UnitSphericalPoint(p₁[1], p₁[2], p₁[3])
    q₂ = UnitSphericalPoint(p₂[1], p₂[2], p₂[3])
    q₃ = UnitSphericalPoint(p₃[1], p₃[2], p₃[3])
    poly = GI.Polygon(StaticArrays.SA[GI.LinearRing(StaticArrays.SA[q₁, q₂, q₃, q₁])])
    # `::Float64` barrier: GO.area on a spherical polygon infers `Any`, which
    # otherwise boxes every quadrature weight downstream in accumulate_principled_b.
    return GO.area(manifold, poly)::Float64
end

function spherical_triangle_area(::GOCore.Planar, p₁, p₂, p₃)
    return ConservativeRegridding.TriangleQuadrature.planar_triangle_area(
        ((p₁[1], p₁[2]), (p₂[1], p₂[2]), (p₃[1], p₃[2]))
    )
end

"""
    se_field_to_vec(field)

Flat vector of a ClimaCore field's nodal values. Same ordering as [`se_node_positions`](@ref).
"""
function se_field_to_vec(field)
    return flat_nodal_data(Fields.field_values(field))
end

"""
    vec_to_se_field!(field, v::AbstractVector) → field

Copy values from a flat nodal vector back into a ClimaCore field.
Inverse of [`se_field_to_vec`](@ref).
"""
function vec_to_se_field!(field, v::AbstractVector)
    # Prefer field2array so we stay layout-agnostic across ClimaCore parent-shape
    # changes (4-D IJFH → 5-D VIJFH in 0.15).
    Fields.field2array(field) .= v
    return field
end

## Regridder constructors

const SESpaceOrField = Union{ClimaCore.Spaces.AbstractSpectralElementSpace, ClimaCore.Fields.Field}

se_space(space::ClimaCore.Spaces.AbstractSpectralElementSpace) = space
se_space(field::ClimaCore.Fields.Field) = axes(field)

# SE source → FV destination: area-weighted average of the source SE field over each cell,
# with the B weights evaluated by polygon intersection. See the "SE → FV" section of
# docs/src/extensions/climacore.md.
function ConservativeRegridding.Regridder(
    manifold::M, dst, src::SESpaceOrField;
    triangle_quad_degree::Union{Int, Nothing} = nothing,
    threaded = true,
    kwargs...
) where {M <: GOCore.Manifold}
    return se_to_fv_principled(manifold, dst, se_space(src); threaded, triangle_quad_degree, kwargs...)
end

# SE → FV operator (`InPlace`): per (elem, cell) pair, push an Nq² block of B-weights per
# intersection polygon. The 1/A_dst,k normalization and the sum over SE nodes are applied
# later by `regrid!` via the stored dst areas. See the "SE → FV" section of
# docs/src/extensions/climacore.md.
struct SEToFVIntersectionOperator{M <: GOCore.Manifold, SP}
    manifold::M
    src_space::SP            # SE source space
    Nq::Int
    triangle_quad_degree::Int
    N_fv::Int
    N_nodes::Int
    owned_cells::BitVector   # FV cells whose rows this process assembles
end

ConservativeRegridding.IntersectionReturnStyle(::SEToFVIntersectionOperator) = ConservativeRegridding.InPlace()
ConservativeRegridding.output_matrix_size(op::SEToFVIntersectionOperator, ::Any, ::Any) = (op.N_fv, op.N_nodes)
ConservativeRegridding.work_items(op::SEToFVIntersectionOperator, candidate_pairs) =
    filter(((elem, cell),) -> op.owned_cells[cell], candidate_pairs)

function (op::SEToFVIntersectionOperator)(rows, cols, vals, (elem, cell), src_tree, dst_tree)
    elem_poly = Trees.getcell(src_tree, elem)
    cell_poly = Trees.getcell(dst_tree, cell)

    intersection_result = if op.manifold isa GOCore.Spherical
        GO.intersection(GO.ConvexConvexSutherlandHodgman(op.manifold),
                        elem_poly, cell_poly; target = GI.PolygonTrait())
    else
        GO.intersection(GO.FosterHormannClipping(GO.Planar()),
                        elem_poly, cell_poly; target = GI.PolygonTrait())
    end

    # GO.intersection may return a single Polygon, a Vector{Polygon}, or
    # nothing for an empty intersection. Normalize to an iterable.
    intersection_polys = if isnothing(intersection_result)
        ()
    elseif intersection_result isa AbstractVector
        intersection_result
    else
        (intersection_result,)   # single Polygon
    end

    ij_linear_ind = LinearIndices((Base.OneTo(op.Nq), Base.OneTo(op.Nq)))
    for ipoly in intersection_polys
        B = accumulate_principled_b(op.manifold, op.src_space, elem, ipoly;
                                    triangle_quad_degree = op.triangle_quad_degree)
        offset = (elem - 1) * op.Nq^2
        for j in 1:op.Nq, i in 1:op.Nq
            Bᵢⱼ = B[i, j]
            Bᵢⱼ == 0 && continue
            push!(rows, cell)
            push!(cols, offset + ij_linear_ind[i, j])
            push!(vals, Bᵢⱼ)
        end
    end
    return nothing
end

function se_to_fv_principled(manifold, dst, src; threaded, triangle_quad_degree, kwargs...)
    se_tree = Trees.treeify(manifold, src)
    fv_tree = Trees.treeify(manifold, dst)

    Nq = Quadratures.degrees_of_freedom(Spaces.quadrature_style(src))
    Nh = Meshes.nelements(Topologies.mesh(Spaces.topology(src)))
    N_nodes = Nq^2 * Nh
    N_fv = prod(Trees.ncells(fv_tree))

    triangle_quad_degree = something(triangle_quad_degree, 2 * (Nq - 1))

    context = ClimaComms.context(src)
    distributed = !(context isa ClimaComms.SingletonCommsContext)
    owned_fv = distributed ? first(ConservativeRegridding.local_indices(dst, N_fv, ClimaComms.mypid(context))) : (1:N_fv)
    owned_cells = falses(N_fv)
    owned_cells[owned_fv] .= true

    # Assemble the N_fv × N_nodes matrix via the shared parallel driver: src = SE
    # elements, dst = FV cells, so candidate pairs are uniformly (elem, cell).
    op = SEToFVIntersectionOperator(manifold, src, Nq, triangle_quad_degree, N_fv, N_nodes, owned_cells)
    # Extra kwargs (e.g. `normalize`) are absorbed by the signature and not forwarded;
    # `intersection_areas` only accepts assembly kwargs.
    intersections = ConservativeRegridding.intersection_areas(
        manifold, GOCore.booltype(threaded), fv_tree, se_tree;
        intersection_operator = op,
    )

    dst_areas = ConservativeRegridding.areas(manifold, dst, fv_tree)
    src_areas = Vector{eltype(dst_areas)}(se_node_weights(src))

    if distributed
        owned_nodes, node_owner = ConservativeRegridding.local_indices(src, N_nodes, ClimaComms.mypid(context))
        return DistributedRegridder(context, intersections, dst_areas[owned_fv], src_areas, owned_fv, owned_nodes, node_owner)
    end
    regridder = ConservativeRegridding.Regridder(
        intersections, dst_areas, src_areas,
        zeros(N_fv), zeros(N_nodes),
    )
    return Adapt.adapt(ClimaComms.array_type(src), regridder)
end

# FV source → SE destination (per-element L2 projection)
function ConservativeRegridding.Regridder(
    manifold::M, dst::SESpaceOrField, src;
    triangle_quad_degree::Union{Int, Nothing} = nothing,
    threaded = true,
    kwargs...
) where {M <: GOCore.Manifold}
    return fv_to_se_l2_projection(manifold, se_space(dst), src; threaded, triangle_quad_degree, kwargs...)
end

# Disambiguate SE → SE: no longer supported on this branch.
function ConservativeRegridding.Regridder(
    manifold::M,
    dst::SESpaceOrField,
    src::SESpaceOrField;
    kwargs...
) where {M <: GOCore.Manifold}
    error("SE → SE regridding is not supported. Use SE → FV → SE via two regridders.")
end

"""
    compute_local_mass_matrix(space, WJ, elem_idx) -> Matrix{Float64}

Dense `Nq² × Nq²` FV → SE local mass matrix for SE element `elem_idx`,

    M^{e}_{(a,b),(c,d)} = ∫_{e} ϕₐ(ξ) ϕᵦ(η) ϕ_c(ξ) ϕ_d(η) Jᵉ(ξ,η) dξ dη ,

(`LinearIndices`) row/col flattening. The integrand has bidegree
`(2(Nq-1), 2(Nq-1))` (basis-function product) plus `(Nq-1, Nq-1)` (Lagrange-interpolated
`Jᵉ`), total `(3(Nq-1), 3(Nq-1))`. A GLL rule with `n` points/direction is exact to degree
`2n - 3`, so exactness needs `n ≥ 3Nq/2`; we use the minimum, `n = cld(3Nq, 2)`. See the
"FV → SE" section of `docs/src/extensions/climacore.md`.
"""
function compute_local_mass_matrix(
    space::ClimaCore.Spaces.AbstractSpectralElementSpace, WJ, elem_idx::Int,
)
    qs = Spaces.quadrature_style(space)
    ξs_se, _ = Quadratures.quadrature_points(Float64, qs)
    Nq = length(ξs_se)

    # An n-point GLL rule is exact to degree 2n - 3, so the degree-3(Nq - 1)
    # integrand needs n ≥ 3Nq/2 points.
    n = cld(3Nq, 2)
    qs_q = Quadratures.GLL{n}()
    ξs_q, ws_q = Quadratures.quadrature_points(Float64, qs_q)
    Nq_q = length(ξs_q)

    Nq² = Nq * Nq
    M = zeros(Nq², Nq²)
    ij_linear_ind = LinearIndices((Base.OneTo(Nq), Base.OneTo(Nq)))

    @inbounds for q in 1:Nq_q, p in 1:Nq_q
        ξ = ξs_q[p]
        η = ξs_q[q]
        wξ = ws_q[p]
        wη = ws_q[q]

        Mξ = Quadratures.interpolation_matrix(SVector(ξ), ξs_se)
        Mη = Quadratures.interpolation_matrix(SVector(η), ξs_se)
        Jᵉ = element_jacobian_at(space, WJ, elem_idx, ξ, η)

        wJ = wξ * wη * Jᵉ
        for jb in 1:Nq, ja in 1:Nq
            row = ij_linear_ind[ja, jb]
            ϕaξ = Mξ[1, ja]
            ϕbη = Mη[1, jb]
            for jj in 1:Nq, ii in 1:Nq
                col = ij_linear_ind[ii, jj]
                M[row, col] += wJ * ϕaξ * Mξ[1, ii] * ϕbη * Mη[1, jj]
            end
        end
    end
    return M
end

# An element counts as covered by the source when its intersections with the source cells
# account for its whole area on the manifold up to this relative tolerance.
const FULL_COVERAGE_RTOL = 1e-4

# FV → SE operator (`InPlace`, per-element L2 projection). The per-element mass-matrix solve
# needs all of an element's cells at once, so `work_items` makes the element (not the
# candidate pair) the unit of work. Assembled matrix is N_nodes × N_fv. See the "FV → SE"
# section of docs/src/extensions/climacore.md.
struct FVToSEIntersectionOperator{M <: GOCore.Manifold, SP, W}
    manifold::M
    dst_space::SP            # SE destination space
    WJ::W                    # host copy of `Spaces.weighted_jacobian(dst_space)`
    Nq::Int
    triangle_quad_degree::Int
    Nh::Int
    N_nodes::Int
    N_fv::Int
    owned_elems::UnitRange{Int}   # SE elements stored on this process, i.e. `local_elem_gidx`
end

ConservativeRegridding.IntersectionReturnStyle(::FVToSEIntersectionOperator) = ConservativeRegridding.InPlace()
ConservativeRegridding.output_matrix_size(op::FVToSEIntersectionOperator, ::Any, ::Any) = (op.N_nodes, op.N_fv)

# Group (elem, cell) pairs into one (elem, cells) item per non-empty element, preserving
# candidate-pair order so serial assembly matches the old per-element loop.
function ConservativeRegridding.work_items(op::FVToSEIntersectionOperator, candidate_pairs)
    cells_by_elem = [Int[] for _ in 1:op.Nh]
    for (elem, cell) in candidate_pairs
        push!(cells_by_elem[elem], cell)
    end
    return [(e, cells_by_elem[e]) for e in op.owned_elems if !isempty(cells_by_elem[e])]
end

function (op::FVToSEIntersectionOperator)(rows, cols, vals, (elem, cells), src_tree, dst_tree)
    Nq = op.Nq
    ij_linear_ind = LinearIndices((Base.OneTo(Nq), Base.OneTo(Nq)))
    elem_poly = Trees.getcell(src_tree, elem)

    # Phase 1: accumulate B for this element, keyed by destination cell, value = Nq² vector.
    d = Dict{Int, Vector{Float64}}()
    for cell in cells
        cell_poly = Trees.getcell(dst_tree, cell)

        intersection_result = if op.manifold isa GOCore.Spherical
            GO.intersection(GO.ConvexConvexSutherlandHodgman(op.manifold),
                            elem_poly, cell_poly; target = GI.PolygonTrait())
        else
            GO.intersection(GO.FosterHormannClipping(GO.Planar()),
                            elem_poly, cell_poly; target = GI.PolygonTrait())
        end

        intersection_polys = if isnothing(intersection_result)
            ()
        elseif intersection_result isa AbstractVector
            intersection_result
        else
            (intersection_result,)
        end

        for ipoly in intersection_polys
            B = accumulate_principled_b(op.manifold, op.dst_space, elem, ipoly;
                                        triangle_quad_degree = op.triangle_quad_degree)
            v = get!(d, cell) do
                zeros(Nq^2)
            end
            for jb in 1:Nq, ja in 1:Nq
                Bᵢⱼ = B[ja, jb]
                Bᵢⱼ == 0 && continue
                v[ij_linear_ind[ja, jb]] += Bᵢⱼ
            end
        end
    end
    isempty(d) && return nothing

    # Phase 2: solve Mᵉ f_dst = b for each cell column, push the COO block.
    Mᵉ = compute_local_mass_matrix(op.dst_space, op.WJ, elem - first(op.owned_elems) + 1)

    b_full = zeros(Nq^2)
    for b_vec in values(d)
        b_full .+= b_vec
    end

    # Quadrature-consistency rescaling, on elements the source covers (see "FV → SE" in
    # docs/src/extensions/climacore.md): Mᵉ comes from tensor-product GLL on the reference
    # square with the interpolated Jacobian, but B from fan triangulation of the physical
    # polygons, so Mᵉ·1 and the column sums of B differ slightly. Rescaling each row of Mᵉ so
    # that its row sum equals the column sum of B makes constants exact.
    #
    # On a partially covered element (for example under the edge of a tripolar grid that
    # stops short of the South Pole), the uncovered part counts as zero: b integrates only the
    # covered part, and the unscaled Mᵉ gives the L2 projection of the source extended by zero.
    row_sums = vec(sum(Mᵉ; dims = 2))
    if sum(b_full) > (1 - FULL_COVERAGE_RTOL) * GO.area(op.manifold, elem_poly)
        for r in axes(Mᵉ, 1)
            scale = b_full[r] / row_sums[r]
            @inbounds for c in axes(Mᵉ, 2)
                Mᵉ[r, c] *= scale
            end
        end
    end

    Mᵉ⁻¹ = inv(Mᵉ)

    offset = (elem - 1) * Nq^2
    for (cell, b_vec) in d
        new_col = Mᵉ⁻¹ * b_vec
        for r in eachindex(new_col)
            val = new_col[r]
            val == 0 && continue
            push!(rows, offset + r)
            push!(cols, cell)
            push!(vals, val)
        end
    end
    return nothing
end

"""
    fv_to_se_l2_projection(manifold, dst, src; ...)

Per-element L2 projection FV → SE. Same `B` accumulation as the SE → FV path, but
per-element rows are multiplied by the *full* mass-matrix inverse `(M^{e})^{-1}` rather than
divided by the lumped diagonal `Wᵉᵢⱼ`. This preserves constants exactly on nodes all of whose
elements the source covers and is higher-order accurate: `f_dst = (M^{e})^{-1} (Bᵀ f_src)|_e`
is the optimal L2 fit on the SE basis over element `e`. Where the source covers an element
only partly, its uncovered part counts as zero; elements it does not reach are set to zero.
`manifold` should have the radius of `dst`. See the "FV → SE" section of
`docs/src/extensions/climacore.md`.
"""
function fv_to_se_l2_projection(manifold, dst, src;
                                threaded, triangle_quad_degree, kwargs...)
    se_tree = Trees.treeify(manifold, dst)
    fv_tree = Trees.treeify(manifold, src)

    Nq = Quadratures.degrees_of_freedom(Spaces.quadrature_style(dst))
    Nh = Meshes.nelements(Topologies.mesh(Spaces.topology(dst)))
    N_nodes = Nq^2 * Nh
    N_fv = prod(Trees.ncells(fv_tree))

    triangle_quad_degree = something(triangle_quad_degree, 2 * (Nq - 1))

    # Assemble the N_nodes × N_fv matrix via the shared parallel driver: src = SE
    # elements, dst = FV cells, with `work_items` regrouping pairs by element so the
    # per-element mass-matrix solve sees all of an element's cells at once.
    WJ = Adapt.adapt(Array, Spaces.weighted_jacobian(dst))
    owned_elems = Spaces.topology(dst).local_elem_gidx
    op = FVToSEIntersectionOperator(manifold, dst, WJ, Nq, triangle_quad_degree, Nh, N_nodes, N_fv, owned_elems)
    # Extra kwargs (e.g. `normalize`) are absorbed by the signature and not forwarded;
    # `intersection_areas` only accepts assembly kwargs.
    intersections = ConservativeRegridding.intersection_areas(
        manifold, GOCore.booltype(threaded), fv_tree, se_tree;
        intersection_operator = op,
    )

    src_areas = ConservativeRegridding.areas(manifold, src, fv_tree)
    # inv-mass already baked into `intersections`; ones make pipeline normalize a no-op
    dst_areas = ones(N_nodes)

    context = ClimaComms.context(dst)
    if !(context isa ClimaComms.SingletonCommsContext)
        pid = ClimaComms.mypid(context)
        owned_nodes, _ = ConservativeRegridding.local_indices(dst, N_nodes, pid)
        owned_fv, fv_owner = ConservativeRegridding.local_indices(src, N_fv, pid)
        return DistributedRegridder(context, intersections, dst_areas[owned_nodes], src_areas[owned_fv],
                                    owned_nodes, owned_fv, fv_owner)
    end

    regridder = ConservativeRegridding.Regridder(
        intersections, dst_areas, src_areas,
        zeros(N_nodes), zeros(N_fv),
    )
    return Adapt.adapt(ClimaComms.array_type(dst), regridder)
end

## Pipeline overrides for ClimaCore Fields
#
# A `ClimaCore.Fields.Field` is the marker for SE-side data. Source-side: flatten
# nodal values into the regridder's work buffer during `initialize_regridding!`.
# Destination-side: copy the work buffer back into the field and apply weighted
# DSS in `finalize_regridding!`. The FV→SE matrix already has the inverse mass
# baked in, so the standard normalize step is skipped here.

ConservativeRegridding.extract_source_arraylike(src::ClimaCore.Fields.Field, regridder; kwargs...) = regridder.src_temp
ConservativeRegridding.extract_dest_arraylike(dst::ClimaCore.Fields.Field, regridder; kwargs...) = regridder.dst_temp

function ConservativeRegridding.initialize_regridding!(
    regridder, src::ClimaCore.Fields.Field, src_arraylike::AbstractVector; kwargs...,
)
    src_arraylike .= se_field_to_vec(src)
    return regridder
end

function ConservativeRegridding.finalize_regridding!(
    dst::ClimaCore.Fields.Field, regridder, dst_arraylike::AbstractVector; kwargs...,
)
    vec_to_se_field!(dst, dst_arraylike)
    Spaces.weighted_dss!(dst)
    return dst
end

## Distributed regridding
#
# Under an MPI `ClimaComms` context, each process keeps the matrix rows of the entries it
# stores and receives the source values those rows use from the processes that store them.
# SE node `k` of element `gidx` has global index `(gidx - 1) * Nq² + k`.

function ConservativeRegridding.local_indices(space::ClimaCore.Spaces.AbstractSpectralElementSpace, n, pid)
    topology = Spaces.topology(space)
    Nq² = Quadratures.degrees_of_freedom(Spaces.quadrature_style(space))^2
    owned = vec([(gidx - 1) * Nq² + k for k in 1:Nq², gidx in topology.local_elem_gidx])
    return owned, g -> topology.elempid[cld(g, Nq²)]
end

"""
    DistributedRegridder

Regridder for one process of a distributed regridding. `regridder` holds the rows of the
destination entries this process stores; its columns are the source values those rows use,
this process's own first, then those received from other processes. Returned by `Regridder`
when the ClimaCore space has an MPI context.
"""
struct DistributedRegridder{R, V, S, G, D} <: ConservativeRegridding.AbstractRegridder
    regridder::R
    src_temp::V              # source values stored on this process
    self_slots::S
    send_slots::S
    send_buffer::V
    graph_context::G
    device::D
end

function DistributedRegridder(context, A, dst_areas, src_areas, owned_dst, owned_src, src_owner)
    pid, nprocs = ClimaComms.mypid(context), ClimaComms.nprocs(context)
    A_local, needed = ConservativeRegridding.localize(A, owned_dst, src_owner, pid, nprocs)
    plan = ConservativeRegridding.exchange_plan(needed, incoming_requests(context, needed), owned_src, pid)
    nrows, ncols = size(A_local)
    device = ClimaComms.device(context)
    DA = ClimaComms.array_type(device)
    regridder = Adapt.adapt(DA, ConservativeRegridding.Regridder(A_local, dst_areas, zeros(ncols), zeros(nrows), zeros(ncols)))
    send_buffer = DA(zeros(length(plan.send_slots)))
    received = view(regridder.src_temp, (length(plan.self_slots) + 1):ncols)
    graph_context = ClimaComms.graph_context(context, send_buffer, plan.send_lengths, plan.send_pids,
                                             received, plan.recv_lengths, plan.recv_pids)
    r = DistributedRegridder(regridder, DA(zeros(length(owned_src))), DA(plan.self_slots), DA(plan.send_slots),
                             send_buffer, graph_context, device)
    copyto!(regridder.src_areas, exchange!(r, DA(src_areas)))
    return r
end

# `incoming[p]` is `needed[pid]` on process `p`: the source indices `p` takes from this process.
function incoming_requests(context, needed)
    pid, nprocs = ClimaComms.mypid(context), ClimaComms.nprocs(context)
    counts = zeros(Int, nprocs, nprocs)   # counts[p, q]: indices process q takes from process p
    counts[:, pid] .= length.(needed)
    ClimaComms.allreduce!(context, counts, +)
    owners = [p for p in 1:nprocs if p != pid && counts[p, pid] > 0]
    takers = [p for p in 1:nprocs if p != pid && counts[pid, p] > 0]
    requests = zeros(Int, sum(counts[pid, takers]; init = 0))
    graph_context = ClimaComms.graph_context(context, reduce(vcat, needed[owners]; init = Int[]), counts[owners, pid], owners,
                                             requests, counts[pid, takers], takers)
    ClimaComms.start(graph_context)
    ClimaComms.finish(graph_context)
    incoming = [Int[] for _ in 1:nprocs]
    offsets = cumsum([0; counts[pid, takers]])
    for (k, p) in enumerate(takers)
        incoming[p] = requests[(offsets[k] + 1):offsets[k + 1]]
    end
    return incoming
end

# Gather the source values the columns of `r.regridder` use: this process's own, then those
# received from the other processes.
function exchange!(r::DistributedRegridder, src_values)
    view(r.regridder.src_temp, 1:length(r.self_slots)) .= view(src_values, r.self_slots)
    r.send_buffer .= view(src_values, r.send_slots)
    Spaces.cuda_synchronize(r.device; blocking = true)
    ClimaComms.start(r.graph_context)
    ClimaComms.finish(r.graph_context)
    return r.regridder.src_temp
end

function ConservativeRegridding.regrid!(dst_field, r::DistributedRegridder, src_field; kwargs...)
    src_values = ConservativeRegridding.extract_source_arraylike(src_field, r; kwargs...)
    ConservativeRegridding.initialize_regridding!(r, src_field, src_values; kwargs...)
    return ConservativeRegridding.regrid!(dst_field, r.regridder, exchange!(r, src_values); kwargs...)
end

end
