using ConservativeRegridding
using Test
import GeometryOps as GO, GeoInterface as GI

const CR = ConservativeRegridding

function make_grid(nx, ny)
    [GI.Polygon([GI.LinearRing([((i-1)/nx, (j-1)/ny), (i/nx, (j-1)/ny), (i/nx, j/ny), ((i-1)/nx, j/ny), ((i-1)/nx, (j-1)/ny)])])
     for i in 1:nx, j in 1:ny]
end

# Regrid on simulated processes, process `p` storing the entries `owned_dst[p]` and `owned_src[p]`.
# Messages are passed between processes in memory.
function simulated_regrid(r, src, owned_dst, owned_src)
    nprocs = length(owned_dst)
    owner = zeros(Int, length(src))
    for p in 1:nprocs
        owner[owned_src[p]] .= p
    end
    parts = [CR.localize(r.intersections, owned_dst[p], j -> owner[j], p, nprocs) for p in 1:nprocs]
    needed = last.(parts)
    plans = [CR.exchange_plan(needed[p], [needed[q][p] for q in 1:nprocs], owned_src[p], p) for p in 1:nprocs]

    # messages[(q, p)] holds the values process q sends to process p.
    messages = Dict{Tuple{Int, Int}, Vector{Float64}}()
    for q in 1:nprocs
        sent = src[owned_src[q]][plans[q].send_slots]
        offsets = cumsum([0; plans[q].send_lengths])
        for (k, p) in enumerate(plans[q].send_pids)
            messages[(q, p)] = sent[offsets[k]+1:offsets[k+1]]
        end
    end

    dst = zeros(size(r, 1))
    for p in 1:nprocs
        values = vcat(src[owned_src[p]][plans[p].self_slots], (messages[(q, p)] for q in plans[p].recv_pids)...)
        A_local = first(parts[p])
        nrows, ncols = size(A_local)
        local_regridder = CR.Regridder(A_local, r.dst_areas[owned_dst[p]], zeros(ncols), zeros(nrows), zeros(ncols))
        dst[owned_dst[p]] = CR.regrid!(zeros(nrows), local_regridder, values)
    end
    return dst
end

@testset "Simulated distributed regridding matches serial" begin
    r = CR.Regridder(GO.Planar(), make_grid(12, 10), make_grid(7, 9); threaded = false)
    src = sin.(1:size(r, 2)) .+ 2
    reference = CR.regrid!(zeros(size(r, 1)), r, src)
    ndst, nsrc = size(r)
    for nprocs in (1, 2, 3)
        blocks(n) = [collect(((p-1)*cld(n, nprocs)+1):min(p*cld(n, nprocs), n)) for p in 1:nprocs]
        strided(n) = [collect(p:nprocs:n) for p in 1:nprocs]
        for (owned_dst, owned_src) in ((blocks(ndst), blocks(nsrc)), (strided(ndst), blocks(nsrc)), (blocks(ndst), strided(nsrc)))
            @test simulated_regrid(r, src, owned_dst, owned_src) ≈ reference
        end
    end
end
