using ConservativeRegridding
using Test

import GeometryOps as GO, GeoInterface as GI
import GeometryOpsCore
import Extents
import GridInterface
using SparseArrays

# CR's grid for a bare input (a corner or polygon matrix, an axis pair) and the tree
# `Regridder` sweeps it with.
cr_grid(manifold, x) = ConservativeRegridding.input_grid(manifold, x)
sweep_tree(grid) = GridInterface.treeify(grid; leaf_capacity = GridInterface.ForSweeps())

@testset "Polygon matrices preserve storage order independently of topology" begin
    polygon(i, j) = GI.Polygon([GI.LinearRing([
        (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1), (i, j)])])
    cells = [polygon(i, j) for i in 0:5, j in 0:3]
    polygons = reshape(vec(cells)[mod.(7 .* (0:23), 24) .+ 1], 6, 4)
    grid = cr_grid(GO.Planar(), polygons)
    @test grid isa GridInterface.Structured.ExplicitPolygonGrid
    @test GridInterface.Structured.islattice(grid)
    @test !GridInterface.Structured.is_structured_quadrilateral_grid(grid)
    @test all(k -> GridInterface.cell_geometry(grid, k) === polygons[k], eachindex(polygons))
    @test sort(GridInterface.subtree_indices(sweep_tree(grid))) == collect(eachindex(polygons))

    destination = (range(0.0, 6.0; length=13), range(0.0, 4.0; length=9))
    reference = ConservativeRegridding.Regridder(destination, vec(polygons);
        normalize=false, threaded=false)
    for threaded in (false, true)
        r = ConservativeRegridding.Regridder(destination, polygons; normalize=false, threaded)
        @test r.intersections == reference.intersections
        @test r.src_areas ≈ ones(24)
        values = collect(1.0:24.0)
        output = zeros(96)
        ConservativeRegridding.regrid!(output, r, values)
        @test sum(output .* r.dst_areas) ≈ sum(values .* r.src_areas)
        ConservativeRegridding.regrid!(output, r, ones(24))
        @test output ≈ ones(96)
    end
end

@testset "DefaultIntersectionOperator task-local cache" begin
    op = ConservativeRegridding.DefaultIntersectionOperator(GO.Spherical())
    task_op = ConservativeRegridding.task_local_operator(op)

    @test op.cache === nothing
    @test task_op.cache isa GO.SutherlandHodgmanCache
    @test task_op.cache === ConservativeRegridding.task_local_operator(op).cache
    other_task_cache = fetch(Threads.@spawn begin
        ConservativeRegridding.task_local_operator(op).cache
    end)
    @test task_op.cache !== other_task_cache

    planar_op = ConservativeRegridding.DefaultIntersectionOperator(GO.Planar())
    @test ConservativeRegridding.task_local_operator(planar_op) === planar_op

    general_op = ConservativeRegridding.DefaultIntersectionOperator(GO.FosterHormannClipping(GO.Spherical()))
    @test ConservativeRegridding.task_local_operator(general_op) === general_op
end

# A grid type with its own `intersection_algorithm` method: general cells by declaration,
# clipped as convex cells against another grid of the same type.
struct ConvexPolygonGrid{G}
    grid::G
end
GridInterface.isgrid(::ConvexPolygonGrid) = true
ConservativeRegridding.intersection_algorithm(
    m::GO.Spherical, ::ConvexPolygonGrid, ::ConvexPolygonGrid) = GO.ConvexConvexSutherlandHodgman(m)

@testset "intersection_algorithm and the DefaultIntersectionOperator constructors" begin
    CR = ConservativeRegridding
    sphere = GO.Spherical()
    tosphere = GO.UnitSpherical.UnitSphereFromGeographic()
    corners(n, lon, lat) = [tosphere((λ, φ)) for λ in range(lon..., length = n + 1), φ in range(lat..., length = n + 1)]
    polygons(n, lon, lat) = (c = corners(n, lon, lat); vec([GI.Polygon([GI.LinearRing(
        [c[i, j], c[i+1, j], c[i+1, j+1], c[i, j+1], c[i, j]])]) for i in 1:n, j in 1:n]))
    convex = cr_grid(sphere, corners(6, (0.0, 40.0), (0.0, 30.0)))            # a structured grid: ConvexCells
    general = GridInterface.PolygonVectorGrid(sphere, polygons(4, (3.3, 37.9), (2.1, 33.7));
        cellshape = GridInterface.GeneralCells())
    @test GridInterface.cellshape(convex) isa GridInterface.ConvexCells
    @test GridInterface.cellshape(general) isa GridInterface.GeneralCells
    planar = cr_grid(GO.Planar(), (0.0:1.0:4.0, 0.0:1.0:4.0))

    # The manifold constructor never looks at a grid.
    @test CR.DefaultIntersectionOperator(GO.Planar()).algorithm == GO.FosterHormannClipping(GO.Planar())
    @test CR.DefaultIntersectionOperator(sphere).algorithm == GO.ConvexConvexSutherlandHodgman(sphere)

    # The rule `Regridder` applies.
    sutherland_hodgman = GO.ConvexConvexSutherlandHodgman(sphere)
    overlay = GO.OverlayNG(sphere)
    @test (@inferred CR.intersection_algorithm(GO.Planar(), planar, planar)) == GO.FosterHormannClipping(GO.Planar())
    @test (@inferred CR.intersection_algorithm(sphere, convex, convex)) == sutherland_hodgman
    @test (@inferred CR.intersection_algorithm(sphere, general, convex)) == overlay
    @test (@inferred CR.intersection_algorithm(sphere, convex, general)) == overlay
    @test (@inferred CR.intersection_algorithm(sphere, general, general)) == overlay

    # All three operators are inferable and agree on convex cells.
    p1 = GridInterface.cell_geometry(convex, 1)
    p2 = GridInterface.cell_geometry(general, 1)
    convex_op = @inferred CR.DefaultIntersectionOperator(sutherland_hodgman)
    general_op = @inferred CR.DefaultIntersectionOperator(overlay)
    foster_hormann_op = @inferred CR.DefaultIntersectionOperator(GO.FosterHormannClipping(sphere))
    @test (@inferred convex_op(p1, p2)) ≈ (@inferred general_op(p1, p2)) ≈ (@inferred foster_hormann_op(p1, p2))
    @test CR.task_local_operator(general_op) === general_op
    @test (@inferred CR.task_local_operator(convex_op)(p1, p2)) == convex_op(p1, p2)

    # `Regridder` chooses from the grids.  `intersection_areas` does not look at them.
    areas_with(op) = CR.intersection_areas(
        sphere, GeometryOpsCore.False(), convex, general; intersection_operator = op)
    @test CR.Regridder(sphere, convex, general).intersections == areas_with(general_op)
    @test CR.intersection_areas(sphere, GeometryOpsCore.False(), convex, general) == areas_with(convex_op)
    @test areas_with(convex_op) ≈ areas_with(general_op)
    @test CR.Regridder(sphere, convex, general; intersection_operator = convex_op).intersections ==
          areas_with(convex_op)

    # A package can add a method for its own grid type.
    own = ConvexPolygonGrid(general)
    @test GridInterface.cellshape(own) isa GridInterface.GeneralCells
    @test CR.intersection_algorithm(sphere, own, own) == sutherland_hodgman
    @test CR.intersection_algorithm(sphere, own, general) == overlay
end

@testset "General cells on the sphere" begin
    CR = ConservativeRegridding
    sphere = GO.Spherical()
    tosphere = GO.UnitSpherical.UnitSphereFromGeographic()
    polygon(lonlats) = GI.Polygon([GI.LinearRing([tosphere(p) for p in lonlats])])
    op = CR.DefaultIntersectionOperator(GO.OverlayNG(sphere))
    convex_op = CR.DefaultIntersectionOperator(sphere)
    unit_area = sphere.radius^2

    @testset "cells that share an edge do not intersect" begin
        cell = polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        east = polygon([(10, 0), (20, 0), (20, 10), (10, 10), (10, 0)])           # a whole meridian edge
        south = polygon([(0, -10), (10, -10), (10, 0), (0, 0), (0, -10)])         # a whole equator edge
        offset = polygon([(10, 3), (20, 3), (20, 17), (10, 17), (10, 3)])         # part of an edge
        corner = polygon([(10, 10), (20, 10), (20, 20), (10, 20), (10, 10)])      # one vertex
        for neighbour in (east, south, corner)
            @test op(cell, neighbour) == 0
            @test op(neighbour, cell) == 0
        end
        # The ends of the shared part lie on the other cell's edge only up to rounding.
        @test op(cell, offset) < 1e-12 * unit_area
        @test op(offset, cell) < 1e-12 * unit_area
        @test op(cell, cell) ≈ GO.area(sphere, cell)
    end

    @testset "a non-convex cell" begin
        # An L-shaped cell.  The geodesic from (0, 0) to (10, 10) cuts it into two
        # convex pieces, so the convex clipper gives its intersections independently.
        L = polygon([(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20), (0, 0)])
        piece1 = polygon([(0, 0), (20, 0), (20, 10), (10, 10), (0, 0)])
        piece2 = polygon([(0, 0), (10, 10), (10, 20), (0, 20), (0, 0)])
        others = (
            polygon([(5, 5), (25, 3), (27, 16), (4, 18), (5, 5)]),               # crosses the notch
            polygon([(8, 8), (14, 7), (15, 15), (7, 14), (8, 8)]),               # covers the inner corner
            polygon([(-5, -5), (30, -5), (30, 30), (-5, 30), (-5, -5)]),         # contains the cell
            polygon([(10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]),         # fills the notch
        )
        for other in others
            expected = convex_op(piece1, other) + convex_op(piece2, other)
            @test op(L, other) ≈ expected atol = 1e-12 * unit_area
            @test op(other, L) ≈ expected atol = 1e-12 * unit_area
        end
        @test op(L, others[1]) > 0
        @test op(L, others[3]) ≈ GO.area(sphere, L)
        @test op(L, others[4]) == 0
    end

    @testset "a constant field between two general polygon vectors is conserved" begin
        # Two global longitude-latitude grids declared as general cells.  Their cells
        # share meridian and equator edges, and the pole cells have a repeated vertex.
        function cells(nlon, nlat)
            c = [tosphere((λ, φ)) for λ in range(-180, 180; length = nlon + 1), φ in range(-90, 90; length = nlat + 1)]
            return vec([GI.Polygon([GI.LinearRing([c[i, j], c[i+1, j], c[i+1, j+1], c[i, j+1], c[i, j]])])
                for i in 1:nlon, j in 1:nlat])
        end
        general(polygons) = GridInterface.PolygonVectorGrid(sphere, polygons; cellshape = GridInterface.GeneralCells())
        src = general(cells(18, 9))
        dst = general(cells(12, 6))
        @test CR.intersection_algorithm(sphere, src, dst) == GO.OverlayNG(sphere)

        regridder = CR.Regridder(dst, src)
        convex = CR.Regridder(dst, src; intersection_operator = convex_op)
        # Edges that coincide only up to rounding can leave slivers of negligible area.
        @test maximum(abs, regridder.intersections - convex.intersections) < 1e-12 * unit_area
        @test regridder.intersections == CR.Regridder(dst, src; threaded = false).intersections

        out = zeros(GridInterface.ncells(dst))
        CR.regrid!(out, regridder, ones(GridInterface.ncells(src)))
        @test out ≈ ones(GridInterface.ncells(dst)) rtol = 1e-12
        @test sum(regridder.intersections) ≈ 4π * unit_area
    end

    @testset "a bare vector with a non-convex polygon takes the general path" begin
        L = polygon([(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20), (0, 0)])
        square = polygon([(40, 0), (50, 0), (50, 10), (40, 10), (40, 0)])
        c = [tosphere((λ, φ)) for λ in range(-20, 70; length = 10), φ in range(-20, 40; length = 7)]
        src = vec([GI.Polygon([GI.LinearRing([c[i, j], c[i+1, j], c[i+1, j+1], c[i, j+1], c[i, j]])])
            for i in 1:9, j in 1:6])
        dst = [L, square]
        @test GridInterface.cellshape(cr_grid(sphere, src)) isa GridInterface.ConvexCells
        @test GridInterface.cellshape(cr_grid(sphere, dst)) isa GridInterface.GeneralCells
        @test CR.intersection_algorithm(sphere, cr_grid(sphere, src), cr_grid(sphere, dst)) == GO.OverlayNG(sphere)

        regridder = CR.Regridder(dst, src)
        @test vec(sum(regridder.intersections; dims = 2)) ≈ [GO.area(sphere, L), GO.area(sphere, square)]
        out = zeros(2)
        CR.regrid!(out, regridder, ones(length(src)))
        @test out ≈ ones(2) rtol = 1e-12
    end
end

# A native object that carries a grid.  It defines `gridify` and nothing else.
struct NativeField{G}
    grid::G
end
GridInterface.gridify(field::NativeField) = field.grid

@testset "A native object only has to define gridify" begin
    CR = ConservativeRegridding
    mars = GO.Spherical(; radius = 3.3895e6)
    tosphere = GO.UnitSpherical.UnitSphereFromGeographic()
    corners(nx, ny, lon, lat) =
        [tosphere((λ, φ)) for λ in range(lon..., length = nx + 1), φ in range(lat..., length = ny + 1)]
    src = cr_grid(mars, corners(12, 6, (0.0, 60.0), (-20.0, 30.0)))
    dst = cr_grid(mars, corners(7, 5, (1.3, 58.1), (-18.7, 28.4)))

    # The manifold is the one its grid declares.
    @test !hasmethod(GeometryOpsCore.best_manifold, Tuple{typeof(NativeField(src))})
    @test CR.input_manifold(NativeField(src)) == mars
    @test CR.areas(NativeField(src)) == CR.areas(src)

    given = CR.Regridder(dst, src)
    for (d, s) in ((NativeField(dst), NativeField(src)), (dst, NativeField(src)), (NativeField(dst), src))
        native = CR.Regridder(d, s)
        @test native.intersections == given.intersections
        @test native.src_areas == given.src_areas && native.dst_areas == given.dst_areas
    end

    # Two different manifolds are still an error.
    flat = cr_grid(GO.Planar(), (0.0:1.0:4.0, 0.0:1.0:4.0))
    @test_throws ArgumentError CR.Regridder(NativeField(flat), NativeField(src))
end

# A grid whose polygons are expensive to read.  It counts the reads.
struct CountedGrid{G}
    grid::G
    reads::Threads.Atomic{Int}
end
CountedGrid(grid) = CountedGrid(grid, Threads.Atomic{Int}(0))
GridInterface.isgrid(::CountedGrid) = true
GridInterface.ncells(g::CountedGrid) = GridInterface.ncells(g.grid)
GeometryOpsCore.best_manifold(g::CountedGrid) = GeometryOpsCore.best_manifold(g.grid)
GridInterface.cellshape(g::CountedGrid) = GridInterface.cellshape(g.grid)
GridInterface.cell_extent(g::CountedGrid, i::Integer) = GridInterface.cell_extent(g.grid, i)
GridInterface.has_expensive_cell_geometry(::CountedGrid) = true
GridInterface.derivedverbs(::CountedGrid) =
    GridInterface.derivedverbs_except(GridInterface.cell_geometry, GridInterface.cell_extent)
function GridInterface.cell_geometry(g::CountedGrid, i::Integer)
    Threads.atomic_add!(g.reads, 1)
    return GridInterface.cell_geometry(g.grid, i)
end

@testset "autowrap stores expensive cell geometry" begin
    CR = ConservativeRegridding
    sphere = GO.Spherical()
    tosphere = GO.UnitSpherical.UnitSphereFromGeographic()
    corners(nx, ny, lon, lat) =
        [tosphere((λ, φ)) for λ in range(lon..., length = nx + 1), φ in range(lat..., length = ny + 1)]
    cheap_src = cr_grid(sphere, corners(24, 12, (0.0, 60.0), (-20.0, 30.0)))
    cheap_dst = cr_grid(sphere, corners(17, 9, (1.3, 58.1), (-18.7, 28.4)))
    same(a, b) = a.intersections == b.intersections && a.src_areas == b.src_areas && a.dst_areas == b.dst_areas

    @testset "the result is the same, bit for bit" begin
        for threaded in (false, true)
            # A source with expensive geometry, then both sides, then neither.
            for (dst, src) in ((cheap_dst, CountedGrid(cheap_src)),
                               (CountedGrid(cheap_dst), CountedGrid(cheap_src)),
                               (cheap_dst, cheap_src))
                stored = CR.Regridder(dst, src; autowrap = true, threaded)
                @test same(stored, CR.Regridder(dst, src; autowrap = false, threaded))
                @test same(stored, CR.Regridder(dst, src; threaded))
                @test same(stored, CR.Regridder(cheap_dst, cheap_src; threaded))
            end
        end
    end

    @testset "each polygon is computed once" begin
        src = CountedGrid(cheap_src)
        ncells = GridInterface.ncells(src)
        @test src.reads[] == 0

        # The tree of a grid on the sphere reads every polygon once, for its leaf boxes.
        npairs = length(CR.candidate_pairs(GeometryOpsCore.False(), sweep_tree(cheap_dst), sweep_tree(src)))
        @test src.reads[] == ncells

        # Stored, every polygon is read once.  The tree, the pairs and the areas read the stored ones.
        src.reads[] = 0
        CR.Regridder(cheap_dst, src; autowrap = true)
        @test src.reads[] == ncells

        # As given, the polygon is read for the tree, for every candidate pair and for the area.
        src.reads[] = 0
        CR.Regridder(cheap_dst, src; autowrap = false)
        @test src.reads[] == ncells + npairs + ncells

        # `intersection_areas` takes the grid it is given.  It reads for the tree and for every pair.
        src.reads[] = 0
        CR.intersection_areas(sphere, GeometryOpsCore.False(), cheap_dst, src)
        @test src.reads[] == ncells + npairs
    end

    @testset "which grids are wrapped" begin
        # An expensive grid that is not a structured quadrilateral grid gets its polygons stored.
        expensive = CountedGrid(cheap_src)
        @test !GridInterface.Structured.is_structured_quadrilateral_grid(expensive)
        wrapped = CR.cached_grid(expensive)
        @test wrapped isa GridInterface.GridAndCache && haskey(wrapped.entries, :cell_geometry)
        @test parent(wrapped) === expensive
        @test !GridInterface.has_expensive_cell_geometry(wrapped)

        # An expensive structured quadrilateral grid gets its vertices stored and not its polygons.
        regular = cr_grid(sphere, (0.0:5.0:60.0, -20.0:5.0:30.0))
        @test GridInterface.has_expensive_cell_geometry(regular)
        @test GridInterface.Structured.is_structured_quadrilateral_grid(regular)
        with_vertices = CR.cached_grid(regular)
        @test with_vertices isa GridInterface.GridAndCache && haskey(with_vertices.entries, :facevertex)
        @test !haskey(with_vertices.entries, :cell_geometry)
        @test parent(with_vertices) === regular
        @test !GridInterface.has_expensive_cell_geometry(with_vertices)
        @test CR.cached_grid(with_vertices) === with_vertices
        @test all(i -> GridInterface.cell_geometry(with_vertices, i) == GridInterface.cell_geometry(regular, i),
            1:GridInterface.ncells(regular))
        @test same(CR.Regridder(cheap_dst, regular), CR.Regridder(cheap_dst, regular; autowrap = false))

        # A grid with cheap geometry gets its tree held and no cells. The tree keeps the extents
        # that are expensive, which are those of the sphere, and emits the same pairs.
        flat = cr_grid(GO.Planar(), (0.0:5.0:60.0, -20.0:5.0:30.0))
        for (cheap, extents) in ((flat, ()), (cheap_src, (:cell_extent,)))
            held = @inferred CR.cached_grid(cheap)
            @test Set(keys(held.entries)) == Set((extents..., :treeify, :grid_extent))
            @test parent(held) === cheap
        end
        polygons = PolygonVectorGrid(sphere, [GridInterface.cell_geometry(cheap_src, i) for i in 1:GridInterface.ncells(cheap_src)])
        @test !haskey(CR.cached_grid(polygons).entries, :cell_extent)
        @test GridInterface.treeify(CR.cached_grid(flat)) == sweep_tree(flat)
        @test GridInterface.treeify(CR.cached_grid(cheap_src)) isa GridInterface.Caches.HeldExtents
        pairs_with(tree) = CR.candidate_pairs(GeometryOpsCore.False(), sweep_tree(cheap_dst), tree)
        @test pairs_with(GridInterface.treeify(CR.cached_grid(cheap_src))) == pairs_with(sweep_tree(cheap_src))

        # A grid that stores its polygons is not wrapped again, under any other wrapper.
        @test CR.cached_grid(wrapped) === wrapped
        with_tree = GridInterface.GridAndCache(wrapped, GridInterface.treeify => GridInterface.Given(sweep_tree(wrapped)))
        @test GridInterface.treeify(CR.cached_grid(with_tree)) === GridInterface.treeify(with_tree)
        given = GridInterface.GridAndCache(cheap_src, GridInterface.treeify => GridInterface.Given(sweep_tree(cheap_src)))
        @test GridInterface.treeify(CR.cached_grid(given)) === GridInterface.treeify(given)
        expensive.reads[] = 0
        CR.Regridder(cheap_dst, wrapped)
        @test expensive.reads[] == 0
    end

    @testset "the wrapped grid is concrete in the assembly kernel" begin
        wrapped = CR.cached_grid(CountedGrid(cheap_src))
        @test isconcretetype(typeof(wrapped))
        @test isconcretetype(eltype(wrapped.entries.cell_geometry))
        @test (@inferred GridInterface.cell_geometry(wrapped, 1)) === GridInterface.cell_geometry(cheap_src, 1)

        op = CR.task_local_operator(CR.DefaultIntersectionOperator(sphere))
        style = CR.IntersectionReturnStyle(op)
        chunk = @inferred CR._assemble_chunk_kernel(style, op, [(1, 1)], wrapped, cheap_dst, Float64)
        @test chunk.vals isa Vector{Float64}
    end
end

@testset "SparseMatrixAssemblyCache" begin
    cache = ConservativeRegridding.SparseMatrixAssemblyCache()
    buffers = (cache.candidate_pairs, cache.rows, cache.cols, cache.vals)
    append!(cache.candidate_pairs, [(1, 2)])
    push!(cache.rows, 1); push!(cache.cols, 2); push!(cache.vals, 3.0)

    @test empty!(cache) === cache
    @test all(isempty, buffers)
    @test buffers === (cache.candidate_pairs, cache.rows, cache.cols, cache.vals)
end

@testset "candidate_pairs and the index-pairs intersection_areas" begin
    make_grid(nx, ny; x0 = 0.0, y0 = 0.0) = [GI.Polygon([GI.LinearRing([
        (x0 + (i - 1) / nx, y0 + (j - 1) / ny), (x0 + i / nx, y0 + (j - 1) / ny),
        (x0 + i / nx, y0 + j / ny), (x0 + (i - 1) / nx, y0 + j / ny),
        (x0 + (i - 1) / nx, y0 + (j - 1) / ny)])]) for i in 1:nx, j in 1:ny]
    m = GeometryOpsCore.Planar()
    src_grid = cr_grid(m, make_grid(8, 8))
    dst_grid = cr_grid(m, make_grid(12, 6; x0 = 0.3, y0 = 0.1))
    tree = ConservativeRegridding.intersection_areas(m, GeometryOpsCore.False(), dst_grid, src_grid)
    for threaded in (GeometryOpsCore.False(), GeometryOpsCore.True())
        pairs = ConservativeRegridding.candidate_pairs(threaded,
            sweep_tree(dst_grid), sweep_tree(src_grid))
        @test pairs isa Vector{Tuple{Int,Int}}
        @test allunique(pairs)
        # every overlapping (src, dst) pair is named
        rows, cols, _ = findnz(tree)
        @test all(in(pairs), zip(cols, rows))
        # the same pairs assemble the same matrix
        A = ConservativeRegridding.intersection_areas(m, threaded, dst_grid, src_grid, pairs)
        @test A == tree
        @test size(A) == size(tree)
    end
end

@testset "Custom intersection_operator" begin
    make_square() = GI.Polygon([GI.LinearRing([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)])])

    dst_polys = [make_square() for _ in 1:2]
    src_polys = [make_square() for _ in 1:3]

    # bare polygon vectors: `PolygonVectorGrid`s under GridInterface's R-tree fallback
    dst_tree = dst_polys
    src_tree = src_polys

    @testset "explicit assembly cache" begin
        cache = ConservativeRegridding.SparseMatrixAssemblyCache()
        buffers = (cache.candidate_pairs, cache.rows, cache.cols, cache.vals)
        r = ConservativeRegridding.Regridder(
            GO.Planar(), dst_tree, src_tree; cache, normalize = false, threaded = false)
        @test size(r) == (2, 3)
        @test all(isempty, buffers)
        @test buffers === (cache.candidate_pairs, cache.rows, cache.cols, cache.vals)

        bad_cache = ConservativeRegridding.SparseMatrixAssemblyCache(Float32)
        @test_throws ArgumentError ConservativeRegridding.Regridder(
            GO.Planar(), dst_tree, src_tree; cache = bad_cache, normalize = false,
            threaded = false)
    end

    @testset "operator is called + writes positive areas" begin
        calls = Ref(0)
        op = (p1, p2) -> (calls[] += 1; 2.5)

        R = ConservativeRegridding.Regridder(GO.Planar(), dst_tree, src_tree; intersection_operator = op, normalize = false, threaded = false)
        Aop = R.intersections
        @test calls[] == length(dst_polys) * length(src_polys)
        @test size(Aop) == (length(dst_polys), length(src_polys))
        @test nnz(Aop) == length(dst_polys) * length(src_polys)
        @test all(nonzeros(Aop) .== 2.5)
    end

    @testset "non-positive areas are ignored" begin
        calls = Ref(0)
        op = (p1, p2) -> (calls[] += 1; -1.0)

        R = ConservativeRegridding.Regridder(GO.Planar(), dst_tree, src_tree; intersection_operator = op, normalize = false, threaded = false)

        Aop = R.intersections
        @test calls[] == length(dst_polys) * length(src_polys)
        @test nnz(Aop) == 0
        @test Aop == spzeros(eltype(Aop), size(Aop)...)
    end
end

@testset "IntersectionGridOperator" begin
    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end

    @testset "Planar" begin
        src, dst = make_grid(2, 2), make_grid(3, 3)
        op = ConservativeRegridding.IntersectionGridOperator(GO.Planar())
        r = ConservativeRegridding.Regridder(GO.Planar(), dst, src; intersection_operator = op, normalize = false, threaded = false)
        A = r.intersections

        @test eltype(A) <: GI.Polygon
        @test isconcretetype(eltype(A))
        @test size(A) == (9, 4)
        # Both grids tile the unit square, so the intersection polygons cover it exactly.
        @test sum(p -> GO.area(GO.Planar(), p), nonzeros(A)) ≈ 1.0

        # Areas of the stored polygons reproduce the default (area-weight) regridder.
        r_default = ConservativeRegridding.Regridder(GO.Planar(), dst, src; normalize = false, threaded = false)
        rows, cols, polys = findnz(A)
        @test all(
            GO.area(GO.Planar(), poly) ≈ r_default.intersections[i, j]
            for (i, j, poly) in zip(rows, cols, polys)
        )
    end

    @testset "Spherical" begin
        tf = GO.UnitSpherical.UnitSphereFromGeographic()
        corners(lons, lats) = [tf((lon, lat)) for lon in lons, lat in lats]
        src_pts = corners(range(-180, 180; length = 9), range(-90, 90; length = 5))
        dst_pts = corners(range(-180, 180; length = 7), range(-90, 90; length = 4))

        op = ConservativeRegridding.IntersectionGridOperator(GO.Spherical())
        r = ConservativeRegridding.Regridder(GO.Spherical(), dst_pts, src_pts; intersection_operator = op, normalize = false, threaded = false)
        A = r.intersections

        @test all(p -> GI.trait(p) isa Union{GI.MultiPolygonTrait, GI.PolygonTrait}, SparseArrays.nonzeros(A))
        @test isconcretetype(eltype(A))
        @test size(A) == (18, 32)
        # Both grids cover the full sphere, so the intersection polygons do too.
        total_area = sum(p -> GO.area(GO.Spherical(), p), nonzeros(A))
        @test total_area ≈ 4π * GO.Spherical().radius^2

        r_default = ConservativeRegridding.Regridder(GO.Spherical(), dst_pts, src_pts; normalize = false, threaded = false)
        rows, cols, polys = findnz(A)
        @test all(
            isapprox(GO.area(GO.Spherical(), poly), r_default.intersections[i, j]; rtol = 1e-10)
            for (i, j, poly) in zip(rows, cols, polys)
        )
    end
end

import GeometryOpsCore

@testset "regrid! dense vs strided dispatch" begin
    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end

    src_grid = make_grid(4, 4)
    dst_grid = make_grid(8, 8)
    r = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), dst_grid, src_grid; threaded=false)

    src = collect(1.0:16.0)

    # Reference result from the all-dense path.
    reference = zeros(64)
    ConservativeRegridding.regrid!(reference, r, src)

    # `mul!` produces non-NaN output, so a NaN-fill before each call lets us detect
    # which temp buffers were written into.

    # This should never use the regridder's temp buffers, instead performing a direct `mul!`.
    @testset "Dense -> Dense" begin
        fill!(r.src_temp, NaN)
        fill!(r.dst_temp, NaN)
        dst = zeros(64)
        ConservativeRegridding.regrid!(dst, r, src)
        @test dst == reference
        @test all(isnan, r.src_temp)
        @test all(isnan, r.dst_temp)
    end

    # This should use the regridder's destination buffer, but not its source buffer.
    @testset "Dense -> Strided" begin
        fill!(r.src_temp, NaN)
        fill!(r.dst_temp, NaN)
        big_dst = zeros(128)
        dst_view = @view big_dst[1:2:end]
        @test !(dst_view isa DenseVector)
        ConservativeRegridding.regrid!(dst_view, r, src)
        @test dst_view == reference
        @test all(isnan, r.src_temp)
        @test !any(isnan, r.dst_temp)
    end

    # This should use the regridder's source buffer, but not its destination buffer.
    @testset "Strided -> Dense" begin
        fill!(r.src_temp, NaN)
        fill!(r.dst_temp, NaN)
        big_src = zeros(32)
        big_src[1:2:end] .= src
        src_view = @view big_src[1:2:end]
        @test !(src_view isa DenseVector)
        dst = zeros(64)
        ConservativeRegridding.regrid!(dst, r, src_view)
        @test dst == reference
        @test !any(isnan, r.src_temp)
        @test all(isnan, r.dst_temp)
    end

    # This should use the regridder's source and destination buffers.
    @testset "Strided -> Strided" begin
        fill!(r.src_temp, NaN)
        fill!(r.dst_temp, NaN)
        big_src = zeros(32)
        big_src[1:2:end] .= src
        src_view = @view big_src[1:2:end]
        big_dst = zeros(128)
        dst_view = @view big_dst[1:2:end]
        @test !(src_view isa DenseVector)
        @test !(dst_view isa DenseVector)
        ConservativeRegridding.regrid!(dst_view, r, src_view)
        @test dst_view == reference
        @test !any(isnan, r.src_temp)
        @test !any(isnan, r.dst_temp)
    end
end

@testset "regrid! with n-dimensional arrays" begin
    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end

    src = make_grid(2, 2)
    dst = make_grid(3, 3)
    r = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), dst, src; threaded=false)

    @testset "Vector (existing behavior, no regression)" begin
        src_vec = ones(4)
        dst_vec = zeros(9)
        ConservativeRegridding.regrid!(dst_vec, r, src_vec)
        @test all(dst_vec .≈ 1.0)
    end

    @testset "Matrix" begin
        src_mat = ones(4, 3)
        dst_mat = zeros(9, 3)
        ConservativeRegridding.regrid!(dst_mat, r, src_mat)
        @test all(dst_mat .≈ 1.0)
    end

    @testset "3D array" begin
        src_3d = ones(4, 3, 2)
        dst_3d = zeros(9, 3, 2)
        ConservativeRegridding.regrid!(dst_3d, r, src_3d)
        @test all(dst_3d .≈ 1.0)
    end

    @testset "dims keyword" begin
        @testset "dims=1 (default)" begin
            src_mat = ones(4, 3)
            dst_mat = zeros(9, 3)
            ConservativeRegridding.regrid!(dst_mat, r, src_mat; dims=1)
            @test all(dst_mat .≈ 1.0)
        end

        @testset "dims=2 (spatial dimension last)" begin
            src_mat = ones(3, 4)
            dst_mat = zeros(3, 9)
            ConservativeRegridding.regrid!(dst_mat, r, src_mat; dims=2)
            @test all(dst_mat .≈ 1.0)
        end

        @testset "dims=2 on 3D array (spatial in the middle)" begin
            src_3d = ones(2, 4, 3)
            dst_3d = zeros(2, 9, 3)
            ConservativeRegridding.regrid!(dst_3d, r, src_3d; dims=2)
            @test all(dst_3d .≈ 1.0)
        end

        @testset "dims=3 on 3D array (spatial dimension last)" begin
            src_3d = ones(3, 2, 4)
            dst_3d = zeros(3, 2, 9)
            ConservativeRegridding.regrid!(dst_3d, r, src_3d; dims=3)
            @test all(dst_3d .≈ 1.0)
        end
    end

    @testset "dimension validation" begin
        @test_throws ArgumentError ConservativeRegridding.regrid!(zeros(9, 3), r, ones(4, 3); dims=0)
        @test_throws ArgumentError ConservativeRegridding.regrid!(zeros(9, 3), r, ones(4, 3); dims=3)

        # Non-spatial axes must match for the built-in NDSliceLoop.
        @test_throws DimensionMismatch ConservativeRegridding.regrid!(zeros(9, 3, 1), r, ones(4, 3))
        @test_throws DimensionMismatch ConservativeRegridding.regrid!(zeros(9, 4), r, ones(4, 3))
        @test_throws DimensionMismatch ConservativeRegridding.regrid!(zeros(2, 9, 3), r, ones(2, 4, 4); dims=2)
    end
end

@testset "Custom AbstractDimensionalSlicer subtype" begin
    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end

    src_grid = make_grid(2, 2)
    dst_grid = make_grid(3, 3)
    r = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), dst_grid, src_grid; threaded=false)

    # A field type whose data lives in a Matrix but is conceptually 1-D (single slice = vec).
    struct FlatMatrixField{T} <: AbstractArray{T,2}
        data::Matrix{T}
    end
    Base.size(f::FlatMatrixField) = size(f.data)
    Base.getindex(f::FlatMatrixField, I...) = getindex(f.data, I...)
    Base.setindex!(f::FlatMatrixField, v, I...) = setindex!(f.data, v, I...)

    # The custom slicer yields a single 1-D view: vec(matrix).
    struct FlatMatrixSlicer{T} <: ConservativeRegridding.AbstractDimensionalSlicer
        array::Matrix{T}
    end
    Base.parent(s::FlatMatrixSlicer) = s.array
    ConservativeRegridding.slice_views(s::FlatMatrixSlicer) = (vec(parent(s)),)

    # Wire the field into the pipeline.
    ConservativeRegridding.extract_source_arraylike(src::FlatMatrixField, r; kwargs...) =
        FlatMatrixSlicer(src.data)
    ConservativeRegridding.extract_dest_arraylike(dst::FlatMatrixField, r; kwargs...) =
        FlatMatrixSlicer(dst.data)

    src_field = FlatMatrixField(ones(2, 2))   # 4 cells
    dst_field = FlatMatrixField(zeros(3, 3))  # 9 cells
    ConservativeRegridding.regrid!(dst_field, r, src_field)
    @test all(dst_field.data .≈ 1.0)
end

@testset "Non-strided AbstractArray does not hit NDSliceLoop dispatch" begin
    # Simulates an Oceananigans.Field / ClimaCore.Fields.Field style wrapper:
    # subtypes AbstractArray but is NOT StridedArray.
    struct NotStridedField{T,N} <: AbstractArray{T,N}
        data::Array{T,N}
    end
    Base.size(f::NotStridedField) = size(f.data)
    Base.getindex(f::NotStridedField, I...) = getindex(f.data, I...)

    f = NotStridedField(ones(3, 4))
    @test !(f isa StridedArray)
    @test !(typeof(f) <: StridedArray)

    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end
    r = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), make_grid(3, 4), make_grid(2, 2); threaded=false)

    # 1. Today's behavior: no method matches a non-strided AbstractArray. Locks in the status quo;
    #    `nothing` regridder distinguishes "no such method exists at all" from "errored downstream".
    @test_throws MethodError ConservativeRegridding.extract_source_arraylike(f, nothing)
    @test_throws MethodError ConservativeRegridding.extract_source_arraylike(f, r)

    # 2. Forward-looking guard: if a future maintainer adds a fallback
    #    `extract_source_arraylike(::AbstractArray, ::Any)` that erroneously routes through the
    #    StridedArray N-D path (i.e. returns an `AbstractDimensionalSlicer`), this test must fail.
    #    Avoids `hasmethod`/`which`, which can surprise around `where` clauses and kwargs — we
    #    just assert the observable return value isn't a slicer. `try`/`catch` swallows the
    #    MethodError today; the `!isa(::AbstractDimensionalSlicer)` check fires the moment a
    #    misguided fallback gets added and starts returning successfully.
    result = try
        ConservativeRegridding.extract_source_arraylike(f, r)
    catch
        nothing
    end
    @test !(result isa ConservativeRegridding.AbstractDimensionalSlicer)
end

# Regression test for GitHub issue #66: planar grids used to ship no default
# parallelize policy, so threaded planar regridding errored. The budget-frontier
# traversal has no policy hook at all, so planar trees now thread out of the box.
@testset "Planar grid threaded regridding (#66)" begin
    function make_grid(nx, ny)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            x0, x1 = (i-1)/nx, i/nx
            y0, y1 = (j-1)/ny, j/ny
            ring = GI.LinearRing([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)])
            polys[i,j] = GI.Polygon([ring])
        end
        polys
    end

    src = make_grid(8, 8)
    dst = make_grid(16, 16)
    src_grid = cr_grid(GeometryOpsCore.Planar(), src)
    dst_grid = cr_grid(GeometryOpsCore.Planar(), dst)
    @test src_grid isa ConservativeRegridding.ExplicitPolygonGrid

    r = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), dst_grid, src_grid; threaded=true)
    @test r isa ConservativeRegridding.Regridder
    @test size(r) == (16*16, 8*8)
    @test sum(r.intersections) > 0

    serial = ConservativeRegridding.Regridder(GeometryOpsCore.Planar(), dst_grid, src_grid; threaded=false)
    @test r.intersections == serial.intersections
end

# Forwards a real tree but reports one fixed `split_weight` everywhere, the way a tree
# whose weight answers for its whole grid does at every node.
struct LyingWeightTree{T}
    tree::T
    total::Int
end
GO.SpatialTreeInterface.isspatialtree(::Type{<:LyingWeightTree}) = true
GO.SpatialTreeInterface.isleaf(w::LyingWeightTree) = GO.SpatialTreeInterface.isleaf(w.tree)
GO.SpatialTreeInterface.node_extent(w::LyingWeightTree) = GO.SpatialTreeInterface.node_extent(w.tree)
GO.SpatialTreeInterface.nchild(w::LyingWeightTree) = GO.SpatialTreeInterface.nchild(w.tree)
GO.SpatialTreeInterface.getchild(w::LyingWeightTree) =
    (LyingWeightTree(c, w.total) for c in GO.SpatialTreeInterface.getchild(w.tree))
GO.SpatialTreeInterface.getchild(w::LyingWeightTree, i::Int) =
    LyingWeightTree(GO.SpatialTreeInterface.getchild(w.tree, i), w.total)
GO.SpatialTreeInterface.child_indices_extents(w::LyingWeightTree) =
    GO.SpatialTreeInterface.child_indices_extents(w.tree)
GridInterface.split_weight(w::LyingWeightTree) = w.total

# Model the Cartesian XYZ extents stored by a packed unit-spherical tree while keeping
# exactly the same topology, leaf indices, and cell geometry as the cap cursor it wraps.
# This makes extent representation the only variable in the mixed-pairing tests below.
struct XYZExtentTree{T}
    tree::T
end
GO.SpatialTreeInterface.isspatialtree(::Type{<:XYZExtentTree}) = true
GO.SpatialTreeInterface.isleaf(w::XYZExtentTree) = GO.SpatialTreeInterface.isleaf(w.tree)
GO.SpatialTreeInterface.nchild(w::XYZExtentTree) = GO.SpatialTreeInterface.nchild(w.tree)
GO.SpatialTreeInterface.getchild(w::XYZExtentTree) =
    (XYZExtentTree(c) for c in GO.SpatialTreeInterface.getchild(w.tree))
GO.SpatialTreeInterface.getchild(w::XYZExtentTree, i::Int) =
    XYZExtentTree(GO.SpatialTreeInterface.getchild(w.tree, i))
GO.SpatialTreeInterface.node_extent(w::XYZExtentTree) =
    convert(Extents.Extent, GO.SpatialTreeInterface.node_extent(w.tree))
GO.SpatialTreeInterface.child_indices_extents(w::XYZExtentTree) =
    ((i, convert(Extents.Extent, e))
     for (i, e) in GO.SpatialTreeInterface.child_indices_extents(w.tree))
GridInterface.split_weight(w::XYZExtentTree) = GridInterface.split_weight(w.tree)

# Two trees that share no intersecting cell pair must yield an all-zero matrix, not an
# error. The threaded path used to hit `reduce` over an empty collection at two places:
# the merge of the per-task results (MultithreadedDualDepthFirstSearch), and the COO
# assembly handed zero partitions (assemble_sparse_matrix_coo). Both must agree with the
# sequential path, which has always handled this correctly. The frontier reaches the
# first at any task budget, so it is swept here.
@testset "Threaded intersection with no intersecting pairs" begin
    function make_grid(nx, ny; x0 = 0.0, y0 = 0.0)
        polys = Matrix{GI.Polygon}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            a, b = x0 + (i-1)/nx, x0 + i/nx
            c, d = y0 + (j-1)/ny, y0 + j/ny
            polys[i,j] = GI.Polygon([GI.LinearRing([(a,c),(b,c),(b,d),(a,d),(a,c)])])
        end
        polys
    end

    # Grids must be big enough that neither root cursor is a leaf, or the dual DFS
    # short-circuits into a task before it can come up empty.
    src_grid = cr_grid(GeometryOpsCore.Planar(), make_grid(8, 8))
    dst_grid = cr_grid(GeometryOpsCore.Planar(), make_grid(16, 16; x0 = 10.0, y0 = 10.0))

    expected = ConservativeRegridding.intersection_areas(
        GeometryOpsCore.Planar(), GeometryOpsCore.False(), dst_grid, src_grid)
    @test nnz(expected) == 0

    # the default (sweep) trees, and a pair of trees handed in explicitly
    for trees in ((;), (; src_tree = sweep_tree(src_grid), dst_tree = sweep_tree(dst_grid)))
        A = ConservativeRegridding.intersection_areas(
            GeometryOpsCore.Planar(), GeometryOpsCore.True(), dst_grid, src_grid; trees...)
        @test A == expected
        @test size(A) == size(expected)
        @test eltype(A) == eltype(expected)
    end
end

# The threaded candidate search must reproduce the deterministic weighted serial order
# at any task budget. Two asymmetric grid pairs (a spherical one, which weighs pairs by
# cap overlap, and a planar one, which falls back to the product of subtree sizes) also
# check that the candidate set agrees with GeometryOps' generic traversal.
@testset "Threaded dual query matches the serial traversal" begin
    MDDFS = ConservativeRegridding.MultithreadedDualDepthFirstSearch

    function serial_pairs(predicate, t1, t2)
        pairs = Tuple{Int, Int}[]
        ConservativeRegridding.weighted_dual_depth_first_search(predicate, t1, t2) do i1, i2
            push!(pairs, (i1, i2))
        end
        return pairs
    end

    function generic_pairs(predicate, t1, t2)
        pairs = Tuple{Int, Int}[]
        GO.SpatialTreeInterface.dual_depth_first_search(predicate, t1, t2) do i1, i2
            push!(pairs, (i1, i2))
        end
        return pairs
    end

    sphere_points(nx, ny) =
        [GO.UnitSpherical.UnitSphereFromGeographic()((lon, lat))
         for lon in range(-180, 180, length = nx + 1), lat in range(-80, 80, length = ny + 1)]

    grids = (
        (name = "spherical",
         manifold = GO.Spherical(),
         predicate = Extents.intersects,
         src = cr_grid(GO.Spherical(), sphere_points(60, 40)),
         dst = cr_grid(GO.Spherical(), sphere_points(48, 32))),
        (name = "planar",
         manifold = GO.Planar(),
         predicate = Extents.intersects,
         src = cr_grid(GO.Planar(), (collect(range(0.0, 1.0, length = 61)), collect(range(0.0, 1.0, length = 41)))),
         dst = cr_grid(GO.Planar(), (collect(range(0.1, 1.1, length = 49)), collect(range(0.0, 1.0, length = 33))))),
    )

    for g in grids
        case = (; g.name, g.manifold, g.predicate, src = sweep_tree(g.src), dst = sweep_tree(g.dst))
        @testset "$(case.name)" begin
            expected = serial_pairs(case.predicate, case.src, case.dst)
            @test length(expected) > 1000
            @test sort(expected) == sort(generic_pairs(case.predicate, case.src, case.dst))

            @test MDDFS.multithreaded_dual_query(case.predicate, case.src, case.dst) == expected
            result = [(-1, -1)]
            @test MDDFS.multithreaded_dual_query!(
                result, case.predicate, case.src, case.dst) === result
            @test result == expected
            for chunks_per_thread in (1, 8, 64)
                @test MDDFS.multithreaded_dual_query(
                    case.predicate, case.src, case.dst; chunks_per_thread) == expected
            end
            # The old five-argument shape still works; its closures are ignored.
            @test MDDFS.multithreaded_dual_query(
                case.predicate, (n, e) -> false, (n, e) -> false, case.src, case.dst) == expected

            threaded = ConservativeRegridding.intersection_areas(
                case.manifold, GeometryOpsCore.True(), g.dst, g.src)
            serial = ConservativeRegridding.intersection_areas(
                case.manifold, GeometryOpsCore.False(), g.dst, g.src)
            @test threaded == serial
            @test nnz(threaded) > 1000
        end
    end
end

# A spherical search is an extent-protocol operation, independent of whether either
# tree stores caps or outward-rounded Cartesian XYZ boxes.  Boxes can conservatively
# admit extra candidates, but cannot remove a cap-cap candidate; exact clipping must
# then produce the same weights for all four representation pairings.
@testset "Spherical extent-protocol tree pairings" begin
    MDDFS = ConservativeRegridding.MultithreadedDualDepthFirstSearch

    function serial_pairs(predicate, t1, t2)
        pairs = Tuple{Int, Int}[]
        ConservativeRegridding.weighted_dual_depth_first_search(predicate, t1, t2) do i1, i2
            push!(pairs, (i1, i2))
        end
        return pairs
    end

    sphere_points(nx, ny; lon, lat) =
        [GO.UnitSpherical.UnitSphereFromGeographic()((λ, φ))
         for λ in range(lon..., length = nx + 1), φ in range(lat..., length = ny + 1)]

    src_grid = cr_grid(GO.Spherical(), sphere_points(24, 16; lon = (-80.0, 60.0), lat = (-50.0, 70.0)))
    dst_grid = cr_grid(GO.Spherical(), sphere_points(16, 12; lon = (-30.0, 110.0), lat = (-20.0, 80.0)))
    src_cap, dst_cap = sweep_tree(src_grid), sweep_tree(dst_grid)
    src_box, dst_box = XYZExtentTree(src_cap), XYZExtentTree(dst_cap)

    @test GO.SpatialTreeInterface.node_extent(src_cap) isa GO.UnitSpherical.SphericalCap
    @test GO.SpatialTreeInterface.node_extent(src_box) isa Extents.Extent{(:X, :Y, :Z)}

    cap_candidates = serial_pairs(Extents.intersects, src_cap, dst_cap)
    # B1 deliberately retains the old private spelling as an alias.  This one
    # comparison proves the public cap-cap protocol preserves the pre-B2 traversal.
    @test cap_candidates == serial_pairs(GO.UnitSpherical._intersects, src_cap, dst_cap)
    cap_weights = ConservativeRegridding.intersection_areas(
        GO.Spherical(), GeometryOpsCore.False(), dst_grid, src_grid; dst_tree = dst_cap, src_tree = src_cap)

    pairings = (
        ("cap-cap", src_cap, dst_cap),
        ("cap-box", src_cap, dst_box),
        ("box-cap", src_box, dst_cap),
        ("box-box", src_box, dst_box),
    )
    for (name, src, dst) in pairings
        @testset "$name" begin
            expected = serial_pairs(Extents.intersects, src, dst)
            @test !isempty(expected)
            @test issubset(Set(cap_candidates), Set(expected))
            @test MDDFS.multithreaded_dual_query(
                Extents.intersects, src, dst; chunks_per_thread = 8) == expected

            serial = ConservativeRegridding.intersection_areas(
                GO.Spherical(), GeometryOpsCore.False(), dst_grid, src_grid; dst_tree = dst, src_tree = src)
            threaded = ConservativeRegridding.intersection_areas(
                GO.Spherical(), GeometryOpsCore.True(), dst_grid, src_grid; dst_tree = dst, src_tree = src)
            @test threaded == serial == cap_weights
        end
    end
end

# A `split_weight` that answers the whole grid at every node makes `pair_weight`
# cancel to a constant: splits then inflated the frontier's estimated total until the
# share test stalled, leaving single pairs holding up to half the traversal (measured
# 50% on a raster-to-DGG regrid). The frontier now conserves its estimate across
# splits, so even a saturated weight yields a balanced frontier. Counts are exact:
# the frontier and the per-pair searches are serial and deterministic.
@testset "Frontier stays balanced when split_weight saturates" begin
    MDDFS = ConservativeRegridding.MultithreadedDualDepthFirstSearch

    sphere_points(nx, ny) =
        [GO.UnitSpherical.UnitSphereFromGeographic()((lon, lat))
         for lon in range(-180, 180, length = nx + 1), lat in range(-80, 80, length = ny + 1)]

    for sizes in (((120, 80), (12, 8)), ((120, 80), (120, 80)))
        src = sweep_tree(cr_grid(GO.Spherical(), sphere_points(sizes[1]...)))
        dst = sweep_tree(cr_grid(GO.Spherical(), sphere_points(sizes[2]...)))
        w1 = LyingWeightTree(src, prod(sizes[1]))
        w2 = LyingWeightTree(dst, prod(sizes[2]))
        pred = Extents.intersects

        pairs = MDDFS.frontier(pred, w1, w2; nchunks = 64)
        chunks = [MDDFS._inner_dfs_f(pred, p[1], p[3]) for p in pairs]

        # Weights only order the splits: the frontier covers the serial candidates, each
        # once.  A multiset, not `==`: a saturated weight ties every node, so the split
        # side alternates and the child-index key no longer sorts into serial DFS order.
        @test sort(reduce(vcat, chunks)) == sort(MDDFS._inner_dfs_f(pred, src, dst))

        # No frontier pair keeps more than a tenth of the candidate pairs (the
        # broken estimator left 23-25% on both grid pairs; the fix leaves 5-6%).
        counts = map(length, chunks)
        @test maximum(counts) <= sum(counts) ÷ 10
    end
end

# A Cartesian box on either side selects `pair_weight`'s generic subtree-product
# fallback.  On the asymmetric global workload used by the production frontier gate,
# that estimate must still leave no task with more than 10% of the actual candidates.
@testset "Generic mixed-extent frontier stays balanced" begin
    MDDFS = ConservativeRegridding.MultithreadedDualDepthFirstSearch

    sphere_points(nx, ny) =
        [GO.UnitSpherical.UnitSphereFromGeographic()((lon, lat))
         for lon in range(-180, 180, length = nx + 1), lat in range(-80, 80, length = ny + 1)]

    src_cap = sweep_tree(cr_grid(GO.Spherical(), sphere_points(120, 80)))
    dst_cap = sweep_tree(cr_grid(GO.Spherical(), sphere_points(12, 8)))
    for (src, dst) in ((src_cap, XYZExtentTree(dst_cap)),
                       (XYZExtentTree(src_cap), dst_cap),
                       (XYZExtentTree(src_cap), XYZExtentTree(dst_cap)))
        pairs = MDDFS.frontier(Extents.intersects, src, dst; nchunks = 64)
        chunks = [MDDFS._inner_dfs_f(Extents.intersects, p[1], p[3]) for p in pairs]
        @test reduce(vcat, chunks) == MDDFS._inner_dfs_f(Extents.intersects, src, dst)
        counts = map(length, chunks)
        @test maximum(counts) <= sum(counts) ÷ 10
    end
end
