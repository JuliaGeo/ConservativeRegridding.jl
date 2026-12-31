using ConservativeRegridding
using Statistics
using Test
import GeometryOps as GO, GeoInterface as GI, LibGEOS
import GeometryOps: SpatialTreeInterface as STI
import GridInterface
using GridInterface: ncells, cell_area

using Oceananigans

const OceananigansExt = Base.get_extension(ConservativeRegridding, :ConservativeRegriddingOceananigansExt)

@testset "The U-pivot layout grid keeps the field's index domain" begin
    grid = TripolarGrid(size=(40, 20, 1), fold_topology=CenterFolded)
    g = GridInterface.gridify(grid)
    @test g isa OceananigansExt.FoldedLayoutGrid
    @test GridInterface.gridify(CenterField(grid)) isa OceananigansExt.FoldedLayoutGrid
    Nx, Ny = g.grid.Nx, g.grid.Ny
    @test ncells(g) == Nx * Ny
    @test GO.best_manifold(g) == GO.best_manifold(grid)

    # the fold row's duplicates are ghosts: zero area, a degenerate ring, never emitted
    members = collect(GridInterface.parentindices(OceananigansExt.unique_cells(g.grid)))
    ghosts = setdiff(1:ncells(g), members)
    @test length(ghosts) == Nx ÷ 2
    @test all(k -> cell_area(g, k) == 0.0, ghosts)
    @test all(k -> GridInterface.cell_extent(g, k).radius == 0.0, ghosts)
    # a ghost contains nothing
    @test !any(k -> GridInterface.cell_contains(g, k, GridInterface.cell_centroid(g, 1)), ghosts)
    @test all(k -> cell_area(g, k) == cell_area(g.grid, k), members)

    tree = GridInterface.treeify(g; leaf_capacity = GridInterface.ForSweeps())
    @test tree isa GridInterface.Structured.MaskedCursor
    @test sort(GridInterface.subtree_indices(tree)) == members
    emitted = Int[]
    STI.depth_first_search(_ -> true, tree) do i
        push!(emitted, i)
    end
    @test sort(emitted) == members

    # the regridder is sized on the layout, its areas are the layout's
    R = ConservativeRegridding.Regridder(grid, grid; threaded = false)
    @test size(R) == (Nx * Ny, Nx * Ny)
    @test all(k -> R.src_areas[k] == 0.0, ghosts)
    @test all(k -> R.intersections[k, k] ≈ cell_area(g, k), members)
end

@testset "An immersed-boundary grid regrids its underlying layout" begin
    bathy(λ, φ) = φ > 60 ? 10.0 : -1000.0
    grid = TripolarGrid(size=(40, 20, 2), z=(-1000, 0))
    ibg = ImmersedBoundaryGrid(grid, GridFittedBottom(bathy))
    @test GridInterface.gridify(ibg) isa OceananigansExt.FoldedLayoutGrid
    @test ncells(GridInterface.gridify(ibg)) == 40 * 20
    ll = LatitudeLongitudeGrid(size=(20, 10, 1), longitude=(0, 360), latitude=(-90, 90), z=(0, 1))
    @test GridInterface.gridify(ll) isa OceananigansExt.OceananigansLatLonGrid
end

@testset "ConservativeRegridding extension works with Oceananigans" begin
    @info "Testing ConservativeRegridding extension..."

    # Test with LatitudeLongitudeGrid
    @info "  Testing LatitudeLongitudeGrid regridding..."
    coarse_grid = LatitudeLongitudeGrid(size=(90, 45, 1),
                                        longitude=(0, 360),
                                        latitude=(-90, 90),
                                        z=(0, 1))

    fine_grid = LatitudeLongitudeGrid(size=(180, 90, 1),
                                      longitude=(0, 360),
                                      latitude=(-90, 90),
                                      z=(0, 1))

    coarse_field = CenterField(coarse_grid)
    fine_field = CenterField(fine_grid)

    # Build regridder
    regridder = ConservativeRegridding.Regridder(coarse_field, fine_field)

    # Test: field of 1's regrids to 1's (fine -> coarse)
    set!(fine_field, 1)
    ConservativeRegridding.regrid!(coarse_field, regridder, fine_field)
    @test all(interior(coarse_field) .≈ 1)

    # Test: field of 1's regrids to 1's (coarse -> fine)
    set!(coarse_field, 1)
    ConservativeRegridding.regrid!(fine_field, transpose(regridder), coarse_field)
    @test all(interior(fine_field) .≈ 1)

    # A conservative regridded field remains connected to its source operation.
    source_operation = Field(fine_field + 1)
    regridded_operation = RegriddedOperation(coarse_field, regridder, source_operation)
    regridded_field = Field(regridded_operation)

    @test Oceananigans.Fields.location(regridded_operation) == Oceananigans.Fields.location(coarse_field)

    set!(fine_field, 1)
    compute!(regridded_field)
    @test all(interior(regridded_field) .≈ 2)

    set!(fine_field, 2)
    compute!(regridded_field)
    @test all(interior(regridded_field) .≈ 3)

    # The high-level constructor allocates its destination and reuses a regridder
    # built from the source and destination grids.
    high_level_operation = RegriddedOperation(source_operation, coarse_grid)
    high_level_field = Field(high_level_operation)

    @test Oceananigans.Fields.location(high_level_operation) == Oceananigans.Fields.location(source_operation)

    set!(fine_field, 3)
    compute!(high_level_field)
    @test all(interior(high_level_field) .≈ 4)

    # Test with RectilinearGrid
    @info "  Testing RectilinearGrid regridding..."
    coarse_rect_grid = RectilinearGrid(size=(50, 50),
                                       x=(0, 1), y=(0, 1),
                                       topology=(Periodic, Periodic, Flat))

    fine_rect_grid = RectilinearGrid(size=(100, 100),
                                     x=(0, 1), y=(0, 1),
                                     topology=(Periodic, Periodic, Flat))

    coarse_rect = CenterField(coarse_rect_grid)
    fine_rect = CenterField(fine_rect_grid)

    # Build regridder
    rect_regridder = ConservativeRegridding.Regridder(coarse_rect, fine_rect)

    # Test: field of 1's regrids to 1's (fine -> coarse)
    set!(fine_rect, 1)
    ConservativeRegridding.regrid!(coarse_rect, rect_regridder, fine_rect)
    @test all(interior(coarse_rect) .≈ 1)

    # Test: field of 1's regrids to 1's (coarse -> fine)
    set!(coarse_rect, 1)
    ConservativeRegridding.regrid!(fine_rect, transpose(rect_regridder), coarse_rect)
    @test all(interior(fine_rect) .≈ 1)
end

@testset "Regridder stores the cells of curvilinear and cubed-sphere providers" begin
    lonlat = LatitudeLongitudeGrid(size=(36, 18, 1), longitude=(0, 360), latitude=(-90, 90), z=(0, 1))
    # Each native grid with the wrapper `Regridder` puts around its provider.
    # A structured quadrilateral provider gets its vertices stored.
    # The U-pivot layout grid is not one, so it gets its polygons stored.
    grids = (
        RotatedLatitudeLongitudeGrid(size=(30, 14, 1), longitude=(0, 360), latitude=(-90, 90), z=(0, 1), north_pole=(70, 55)) =>
            GridInterface.Structured.GridAndFaceMatrices,
        TripolarGrid(size=(40, 20, 1), fold_topology=CenterFolded) => GridInterface.GridAndGeometry,
        ConformalCubedSphereGrid(; panel_size=(8, 8, 1), z=(0, 1)) => GridInterface.Structured.GridAndFaceMatrices,
    )
    for (native, Wrapper) in grids
        # Every read converts stored longitudes and latitudes.
        grid = GridInterface.gridify(native)
        @test GridInterface.has_expensive_cell_geometry(grid)
        wrapped = ConservativeRegridding.with_stored_geometry(grid)
        @test wrapped isa Wrapper
        @test parent(wrapped) === grid
        @test !GridInterface.has_expensive_cell_geometry(wrapped)

        # The result is the same either way, bit for bit.
        stored = ConservativeRegridding.Regridder(lonlat, grid; threaded = false)
        given = ConservativeRegridding.Regridder(lonlat, grid; threaded = false, autowrap = false)
        @test stored.intersections == given.intersections
        @test stored.src_areas == given.src_areas && stored.dst_areas == given.dst_areas
    end
end

@testset "A native cubed sphere needs no manifold argument" begin
    lonlat = LatitudeLongitudeGrid(size=(36, 18, 1), longitude=(0, 360), latitude=(-90, 90), z=(0, 1))
    cubed_sphere = ConformalCubedSphereGrid(; panel_size=(8, 8, 1), z=(0, 1))
    grid = GridInterface.gridify(cubed_sphere)
    manifold = GO.best_manifold(grid)

    @test GO.best_manifold(cubed_sphere) == manifold
    for (dst, src) in ((lonlat, cubed_sphere), (cubed_sphere, lonlat))
        native = ConservativeRegridding.Regridder(dst, src; threaded = false)
        explicit = ConservativeRegridding.Regridder(manifold, dst, src; threaded = false)
        @test native.intersections == explicit.intersections
        @test native.src_areas == explicit.src_areas && native.dst_areas == explicit.dst_areas
    end
    regridder = ConservativeRegridding.Regridder(lonlat, cubed_sphere; threaded = false)
    @test size(regridder) == (36 * 18, 6 * 8 * 8)
    out = zeros(36 * 18)
    ConservativeRegridding.regrid!(out, regridder, ones(6 * 8 * 8))
    @test all(isapprox.(out, 1.0; atol = 1e-9))
    @test ConservativeRegridding.areas(cubed_sphere) == ConservativeRegridding.areas(grid)
    @test sum(ConservativeRegridding.areas(cubed_sphere)) ≈ 4π * manifold.radius^2
end
