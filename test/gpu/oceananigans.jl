# Opt-in: `julia --project=test test/gpu/oceananigans.jl` with CUDA.jl available in the load path.
using ConservativeRegridding
using Test
import CUDA
using Oceananigans
using Oceananigans.Architectures: on_architecture

CUDA.functional() || (@info "CUDA not functional, skipping"; exit())
CUDA.allowscalar(false)

latlon(arch) = LatitudeLongitudeGrid(arch; size = (72, 36, 1), longitude = (0, 360), latitude = (-90, 90), z = (0, 1))
tripolar(arch) = TripolarGrid(arch; size = (40, 20, 1), fold_topology = CenterFolded)

@testset "Oceananigans regridding on GPU grids" begin
    src_cpu, src_gpu = CenterField(latlon(CPU())), CenterField(latlon(GPU()))
    dst_cpu, dst_gpu = CenterField(tripolar(CPU())), CenterField(tripolar(GPU()))
    set!(src_cpu, (λ, φ, z) -> φ)
    set!(src_gpu, (λ, φ, z) -> φ)

    R_cpu = ConservativeRegridding.Regridder(dst_cpu, src_cpu)
    R_gpu = ConservativeRegridding.Regridder(dst_gpu, src_gpu)
    @test R_gpu.intersections ≈ R_cpu.intersections

    ConservativeRegridding.regrid!(dst_cpu, R_cpu, src_cpu)
    ConservativeRegridding.regrid!(dst_gpu, on_architecture(GPU(), R_gpu), src_gpu)
    @test Array(interior(dst_gpu)) ≈ Array(interior(dst_cpu))
end
