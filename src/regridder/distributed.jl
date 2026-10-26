# # Distributed regridding
# Each process owns some destination and source entries, numbered in a global index space.
# It keeps the rows of the regridding matrix for its own destination entries and receives
# the source values those rows use from the processes that store them.

"""
    local_indices(x, n, pid) -> (owned, owner)

Global indices of the `n` entries of `x` that process `pid` stores, in storage order, and
a function from a global index to the process that stores it.

Defaults to every entry stored on `pid`.
"""
local_indices(x, n, pid) = (1:n, Returns(pid))

"""
    localize(A, owned_dst, src_owner, pid, nprocs) -> (A_local, needed)

Rows `owned_dst` of the global matrix `A`, restricted to the source columns they use.
`needed[p]` lists the used columns stored on process `p`, sorted. The columns of `A_local`
are `needed[pid]` followed by `needed[p]` for every other process `p` in increasing order.
"""
function localize(A, owned_dst, src_owner, pid, nprocs)
    rows = A[owned_dst, :]
    needed = [Int[] for _ in 1:nprocs]
    for j in unique!(sort!(SparseArrays.findnz(rows)[2]))
        push!(needed[src_owner(j)], j)
    end
    order = vcat(needed[pid], (needed[p] for p in 1:nprocs if p != pid)...)
    return rows[:, order], needed
end

"""
    exchange_plan(needed, incoming, owned_src, pid)

Source storage slots, ordered as `owned_src`, that process `pid` uses itself (`self_slots`,
in `needed[pid]` order) and sends (`send_slots`, grouped by process in `send_pids` order),
with the length of each message sent and received. `incoming[p]` is `needed[pid]` on process `p`.
"""
function exchange_plan(needed, incoming, owned_src, pid)
    slot = Dict(g => s for (s, g) in enumerate(owned_src))
    send_pids = [p for p in eachindex(incoming) if p != pid && !isempty(incoming[p])]
    recv_pids = [p for p in eachindex(needed) if p != pid && !isempty(needed[p])]
    return (; self_slots = [slot[g] for g in needed[pid]],
              send_slots = [slot[g] for p in send_pids for g in incoming[p]],
              send_pids, send_lengths = length.(incoming[send_pids]),
              recv_pids, recv_lengths = length.(needed[recv_pids]))
end
