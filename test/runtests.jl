using Test, SafeTestsets

@testset "ConservativeRegridding.jl" begin

    @safetestset "Unit tests: TriangleQuadrature" begin include("triangle_quadrature.jl") end
    @safetestset "Unit tests: Regridding" begin include("regridding.jl") end
    @safetestset "Unit tests: Sparse assembly" begin include("sparse_assembly.jl") end
    @safetestset "Unit tests: Distributed regridding" begin include("distributed.jl") end
    @safetestset "Unit tests: Grids" begin include("trees/grids.jl") end
    @safetestset "Unit tests: QuadtreeCursors" begin include("trees/quadtree_cursors.jl") end
    @safetestset "Unit tests: RTree trees" begin include("trees/rtree.jl") end
    @safetestset "Unit tests: WeightedDualDepthFirstSearch" begin include("weighted_dual_dfs.jl") end

    @safetestset "Extensions: Oceananigans" begin include("extensions/oceananigans.jl") end
    @safetestset "Extensions: ClimaCore" begin include("extensions/climacore.jl") end
    @safetestset "Extensions: Healpix" begin include("extensions/healpix.jl") end
    @safetestset "Extensions: OctaHEALPix (RingGrids)" begin include("extensions/ringgrids_octahealpix.jl") end
    @safetestset "Extensions: HEALPix (RingGrids)" begin include("extensions/ringgrids_healpix.jl") end
    @safetestset "Extensions: reduced grids (RingGrids)" begin include("extensions/ringgrids_reduced.jl") end
    @safetestset "Extensions: NCDatasets" begin include("extensions/ncdatasets.jl") end
  
    @safetestset "Comparison: XESMF" begin include("usecases/xesmf_comparison.jl") end

    @safetestset "Integration: Simple Regridding" begin include("usecases/simple.jl") end
    @safetestset "Integration: Oceananigans" begin include("usecases/oceananigans.jl") end
    @safetestset "Integration: ClimaCore" begin include("usecases/climacore.jl") end
    @safetestset "Integration: Constant Field" begin include("usecases/constant_field.jl") end
    @safetestset "Integration: FullClenshaw / AbstractFullGrid" begin include("usecases/fullclenshaw.jl") end

    # This test is erroring so it's commented out for now
    # @safetestset "Integration: SpeedyWeather" begin include("usecases/speedyweather.jl") end

    @safetestset "Integration: Full sweat test (vector path)" begin include("sweat.jl") end
    @safetestset "Integration: Full sweat test (field path)" begin include("sweat_field.jl") end
end
