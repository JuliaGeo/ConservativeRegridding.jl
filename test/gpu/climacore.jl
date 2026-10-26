# Opt-in: `julia --project=test test/gpu/climacore.jl` with CUDA.jl available in the load path.
using ConservativeRegridding
using Test
using SparseArrays
import CUDA
import GeometryOps as GO
using ClimaCore: CommonSpaces, ClimaComms, Fields

CUDA.functional() || (@info "CUDA not functional, skipping"; exit())
CUDA.allowscalar(false)

space(device) = CommonSpaces.CubedSphereSpace(; radius = GO.Spherical().radius, n_quad_points = 4, h_elem = 8, device)
fv = [GO.UnitSphereFromGeographic()((lon, lat)) for lon in range(-180, 180, length = 73), lat in range(-90, 90, length = 37)]

@testset "ClimaCore regridding on a CUDA space" begin
    cpu, gpu = space(ClimaComms.CPUSingleThreaded()), space(ClimaComms.CUDADevice())
    Regridder = ConservativeRegridding.Regridder
    se_to_fv_cpu, se_to_fv_gpu = Regridder(GO.Spherical(), fv, cpu), Regridder(GO.Spherical(), fv, gpu)
    fv_to_se_cpu, fv_to_se_gpu = Regridder(GO.Spherical(), cpu, fv), Regridder(GO.Spherical(), gpu, fv)
    @test SparseMatrixCSC(se_to_fv_gpu.intersections) ≈ se_to_fv_cpu.intersections
    @test SparseMatrixCSC(fv_to_se_gpu.intersections) ≈ fv_to_se_cpu.intersections

    fv_values_cpu = zeros(length(fv_to_se_cpu.src_areas))
    fv_values_gpu = CUDA.zeros(Float64, length(fv_values_cpu))
    ConservativeRegridding.regrid!(fv_values_cpu, se_to_fv_cpu, Fields.coordinate_field(cpu).lat)
    ConservativeRegridding.regrid!(fv_values_gpu, se_to_fv_gpu, Fields.coordinate_field(gpu).lat)
    @test Array(fv_values_gpu) ≈ fv_values_cpu

    se_values_cpu, se_values_gpu = Fields.zeros(cpu), Fields.zeros(gpu)
    ConservativeRegridding.regrid!(se_values_cpu, fv_to_se_cpu, fv_values_cpu)
    ConservativeRegridding.regrid!(se_values_gpu, fv_to_se_gpu, fv_values_gpu)
    @test Array(parent(se_values_gpu)) ≈ parent(se_values_cpu)
end
