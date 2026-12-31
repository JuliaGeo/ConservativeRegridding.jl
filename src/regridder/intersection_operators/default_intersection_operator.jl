import GeometryOps as GO
import GeoInterface as GI
import GeometryOpsCore as GOCore

"""
Error type to capture the polygons that failed to intersect, as well as the initial error thrown.
"""
struct DefaultIntersectionFailureError <: Base.Exception
    p1
    p2
    e
end

function Base.showerror(io::IO, e::DefaultIntersectionFailureError)
    print(io, "Intersection failed with the following error.  Capture this error object and access `err.p1` and `err.p2` to access the polygons that failed to intersect.")
    Base.showerror(io, e.e)
end

"""
    DefaultIntersectionOperator(manifold)
    DefaultIntersectionOperator(algorithm)

Intersection operator that returns the area of intersection of a source cell and a
destination cell.  [`Regridder`](@ref) uses it by default.  It produces the standard
first-order conservative regridding weights.

`algorithm` is the GeometryOps clipping algorithm the operator runs:

- `GeometryOps.ConvexConvexSutherlandHodgman(manifold)` clips convex polygons only.
  It is the fastest.
- `GeometryOps.FosterHormannClipping(manifold)` clips any polygons, including
  non-convex ones and ones with holes.  On `Spherical` it can return a wrong area for
  polygons that share an edge.
- `GeometryOps.OverlayNG(manifold)` clips any polygons and is exact for polygons that
  share an edge.  On `Spherical` it is much slower than the other two.

Given a `manifold`, the operator uses Foster-Hormann clipping on `Planar` and
convex-convex Sutherland-Hodgman clipping on `Spherical`.
[`intersection_algorithm`](@ref) chooses the algorithm for a pair of grids.

The operator uses the defaults of the intersection-operator interface:
[`OutOfPlaceSingleResult`](@ref) return style and `Float64` element type.

With Sutherland-Hodgman clipping on `Spherical`, [`task_local_operator`](@ref) gives
each assembly task a copy of the operator with its own cache of clipping buffers.
Repeated builds on one task reuse that cache.  Caches must not be shared across tasks.
"""
struct DefaultIntersectionOperator{A <: GOCore.Algorithm, C}
    algorithm::A
    cache::C
end
DefaultIntersectionOperator(algorithm::GOCore.Algorithm) = DefaultIntersectionOperator(algorithm, nothing)
DefaultIntersectionOperator(manifold::Planar) =
    DefaultIntersectionOperator(GO.FosterHormannClipping(manifold))
DefaultIntersectionOperator(manifold::Spherical) =
    DefaultIntersectionOperator(GO.ConvexConvexSutherlandHodgman(manifold))

function (op::DefaultIntersectionOperator{<: GO.FosterHormannClipping})(p1, p2)
    alg = op.algorithm
    intersection_polys = #=try; =#
        GeometryOps.intersection(alg, p1, p2; target = GeoInterface.PolygonTrait())
    # catch
    #     throw(DefaultIntersectionFailureError(p1, p2, e))
    # end
    return GeometryOps.area(alg.manifold, intersection_polys)
end

function (op::DefaultIntersectionOperator{<: GO.ConvexConvexSutherlandHodgman})(p1, p2)
    result = #=try; =#
        _sutherland_hodgman_intersection_area(op.algorithm, p1, p2, op.cache)
    # catch
    #     throw(DefaultIntersectionFailureError(p1, p2, e))
    # end
    return result
end

(op::DefaultIntersectionOperator{<: GO.OverlayNG})(p1, p2) =
    GeometryOps.intersection_area(op.algorithm, p1, p2)

_sutherland_hodgman_intersection_area(alg, p1, p2, ::Nothing) =
    GeometryOps.intersection_area(alg, p1, p2)
_sutherland_hodgman_intersection_area(alg, p1, p2, cache) =
    GeometryOps.intersection_area(alg, p1, p2; cache)

# `task_local_operator` may be reached through a wrapping custom operator, so the clip
# cache is kept directly on the current task rather than in assembly-specific plumbing.
# Scheduler migration is safe; distinct tasks never share a mutable cache.
struct _SphericalClipCacheKey{M} end

function _task_local_clip_cache(manifold::M) where {M}
    tls = task_local_storage()
    cache = get(tls, _SphericalClipCacheKey{M}, nothing)
    if cache === nothing
        cache = GeometryOps.SutherlandHodgmanCache(manifold)
        tls[_SphericalClipCacheKey{M}] = cache
    end
    return cache
end

function task_local_operator(
        op::DefaultIntersectionOperator{<: GO.ConvexConvexSutherlandHodgman{<: Spherical}}
    )
    cache = _task_local_clip_cache(op.algorithm.manifold)
    return DefaultIntersectionOperator(op.algorithm, cache)
end
