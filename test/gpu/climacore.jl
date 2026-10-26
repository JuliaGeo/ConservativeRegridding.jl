# Opt-in: `julia --project=test test/gpu/climacore.jl` with CUDA.jl available in the load path.
using ConservativeRegridding
using Test
import CUDA
import GeometryOps as GO
using ClimaCore: CommonSpaces, ClimaComms

CUDA.functional() || (@info "CUDA not functional, skipping"; exit())
CUDA.allowscalar(false)

space(device) = CommonSpaces.CubedSphereSpace(; radius = GO.Spherical().radius, n_quad_points = 4, h_elem = 8, device)
fv = [GO.UnitSphereFromGeographic()((lon, lat)) for lon in range(-180, 180, length = 73), lat in range(-90, 90, length = 37)]

@testset "ClimaCore regridders built from a CUDA space" begin
    cpu, gpu = space(ClimaComms.CPUSingleThreaded()), space(ClimaComms.CUDADevice())
    Regridder = ConservativeRegridding.Regridder
    @test Regridder(GO.Spherical(), fv, gpu).intersections ≈ Regridder(GO.Spherical(), fv, cpu).intersections
    @test Regridder(GO.Spherical(), gpu, fv).intersections ≈ Regridder(GO.Spherical(), cpu, fv).intersections
end
