using ConservativeRegridding
using ConservativeRegridding: Regridder, regrid!
using JLArrays
using LinearAlgebra: transpose
using Random: MersenneTwister
using SparseArrays: sparse, sprand
using Test

@testset "Regridding with intersections stored by rows on a GPU array type" begin
    ndst, nsrc = 40, 60
    A = sprand(MersenneTwister(1), ndst, nsrc, 0.2) + sparse(1:ndst, 1:ndst, ones(ndst), ndst, nsrc)
    dst_areas, src_areas = vec(sum(A; dims = 2)), vec(sum(A; dims = 1))
    src = rand(MersenneTwister(2), nsrc)

    cpu = Regridder(A, dst_areas, src_areas, zeros(ndst), zeros(nsrc))
    gpu = Regridder(transpose(JLSparseMatrixCSC(sparse(transpose(A)))),
                    jl(dst_areas), jl(src_areas), jl(zeros(ndst)), jl(zeros(nsrc)))

    for FT in (Float32, Float64)
        dst = jl(zeros(FT, ndst))
        regrid!(dst, gpu, jl(FT.(src)))
        @test Array(dst) ≈ regrid!(zeros(ndst), cpu, src)
    end
end
