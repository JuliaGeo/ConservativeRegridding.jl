# Opt-in: `julia --project=test test/gpu/regridder_adapt.jl` with CUDA.jl available in the load path.
using ConservativeRegridding
using Test
import Adapt, CUDA
import GeometryOps as GO, GeoInterface as GI

CUDA.functional() || (@info "CUDA not functional, skipping"; exit())
CUDA.allowscalar(false)

function make_grid(nx, ny)
    [GI.Polygon([GI.LinearRing([((i-1)/nx, (j-1)/ny), (i/nx, (j-1)/ny), (i/nx, j/ny), ((i-1)/nx, j/ny), ((i-1)/nx, (j-1)/ny)])])
     for i in 1:nx, j in 1:ny]
end

@testset "Regridder on CUDA" begin
    r = ConservativeRegridding.Regridder(GO.Planar(), make_grid(8, 8), make_grid(4, 4); threaded = false)
    src = collect(1.0:16.0)
    reference = ConservativeRegridding.regrid!(zeros(64), r, src)

    r_gpu = Adapt.adapt(CUDA.CuArray, r)
    dst = CUDA.zeros(Float64, 64)
    ConservativeRegridding.regrid!(dst, r_gpu, CUDA.CuArray(src))
    @test Array(dst) ≈ reference
end
