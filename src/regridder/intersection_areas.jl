import GeometryOps as GO
using GeometryOps: SpatialTreeInterface as STI

# Intersection-operator interface: the operator drives assembly via one trait
# (`IntersectionReturnStyle`) + two hooks (`work_items`, `output_matrix_size`),
# each with a default reproducing the built-in area computation.

"""
    abstract type IntersectionReturnStyle

Trait for how an intersection operator delivers its contribution per work item
during sparse-matrix assembly. Resolved once via `IntersectionReturnStyle(op)`
at the top of [`intersection_areas`](@ref) and threaded through the parallel
assembly, so the lookup never happens in the hot loop.

Subtypes:
- [`OutOfPlaceSingleResult`](@ref): kernel `op(src_cell, dst_cell) -> area`; driver stores the COO triplet.
- [`InPlace`](@ref): kernel `op(rows, cols, vals, item, src, dst) -> nothing` pushes its own COO.

Defaults to [`OutOfPlaceSingleResult`](@ref), matching [`DefaultIntersectionOperator`](@ref).
"""
abstract type IntersectionReturnStyle end

"""
    OutOfPlaceSingleResult <: IntersectionReturnStyle

In this [`IntersectionReturnStyle`](@ref), the operator is a function 
`op(src_cell, dst_cell) -> result`.

The harness around it will store the result in a COO triplet `(dst_index, src_index, result)`,
so the operator can remain relatively pure.

The operator must also implement the
[`should_store_result(op, result) -> Bool`](@ref should_store_result) method, 
which determines whether the result should be stored in the sparse matrix.
"""
struct OutOfPlaceSingleResult <: IntersectionReturnStyle end

"""
    InPlace <: IntersectionReturnStyle

In this [`IntersectionReturnStyle`](@ref), the operator is a function 
`op(rows, cols, vals, item, src, dst)`, pushing to the vectors
`rows`, `cols`, and `vals` in place; `src` and `dst` are the grids
[`intersection_areas`](@ref) was given (read cells with `cell_geometry`).

Here, `item` is a single entry from the list returned by [`work_items`](@ref).
Usually, that's a single candidate pair `(src_index, dst_index)`.

This provides maximum flexibility, at the cost of a slightly more complex implementation
being required.
"""
struct InPlace <: IntersectionReturnStyle end

"""
    IntersectionReturnStyle(op) -> IntersectionReturnStyle

Return the [`IntersectionReturnStyle`](@ref) of operator `op`. Defaults to
[`OutOfPlaceSingleResult`](@ref); block-assembling operators override to [`InPlace`](@ref).
"""
IntersectionReturnStyle(op) = OutOfPlaceSingleResult()

"""
    work_items(op, candidate_pairs) -> items

Map candidate `(src_index, dst_index)` pairs to the input you want to pass to the 
intersection operator.  This can be used to e.g. run a grouping pass on the source index
over the candidates, as is done for the spectral element regridder.

By default, this is a no-op and returns the candidate pairs as is.
"""
work_items(op, candidate_pairs) = candidate_pairs

"""
    task_local_operator(op) -> op′

Return the operator instance which the current assembly task should use. 

This is mainly to enable intersection operators to materialize task-local caches.
Repeated calls on one task may return operators backed by the same reusable cache;
different tasks must never share mutable cache storage.

Defaults to returning `op` unchanged.  For any threadsafe operator, this is a no-op.
"""
task_local_operator(op) = op

"""
    output_matrix_size(op, src, dst) -> (nrows, ncols)

Shape of the sparse matrix [`intersection_areas`](@ref) assembles for `op`.

Defaults to `(ncells(dst), ncells(src))` — the dense index domains for dst
rows and src columns. Operators whose counts differ from cell counts (e.g.
spectral-element node counts, a chunk's block) may override this.
"""
output_matrix_size(op, src, dst) = (ncells(dst), ncells(src))

"""
    output_eltype(op, [src, dst]) -> eltype

Element type of the sparse matrix [`intersection_areas`](@ref) assembles for `op`.

Defaults to `Float64`. Operators may override this to e.g. return a matrix of intersection polygons,
rather than just areas.
"""
function output_eltype end
output_eltype(op, src, dst) = output_eltype(op)
output_eltype(op) = Float64

"""
    should_store_result(op, result) -> Bool

Determine whether the result should be stored in the sparse matrix, after it has been computed.

There is a default implementation for `::Number` results across all operators,
which is simply `result > 0`.  All other combinations of operator and result type
**must** have explicit dispatches implemented.
"""
function should_store_result end
should_store_result(op, result) = should_store_result(result)
should_store_result(result::T) where T <: Number = result > zero(T)
should_store_result(result) = error("""
    `should_store_result` is not implemented for type $(typeof(result)).
    You must implement `should_store_result(op, result) -> Bool` for your operator.
    """)

function get_all_candidate_pairs!(candidate_idxs::Vector{Tuple{Int, Int}}, threaded::True,
        predicate_f::F, src_tree::T1, dst_tree::T2) where {F, T1, T2}
    # from utils/MultithreadedDualDepthFirstSearch.jl
    return multithreaded_dual_query!(candidate_idxs, predicate_f, src_tree, dst_tree)
end

function get_all_candidate_pairs!(candidate_idxs::Vector{Tuple{Int, Int}}, threaded::False,
        predicate_f::F, src_tree::T1, dst_tree::T2) where {F, T1, T2}
    empty!(candidate_idxs)
    # The serial and threaded paths share this deterministic weighted order.
    weighted_dual_depth_first_search(predicate_f, src_tree, dst_tree) do i1, i2
        push!(candidate_idxs, (i1, i2))
    end
    return candidate_idxs
end

get_all_candidate_pairs(threaded, predicate_f, src_tree, dst_tree) =
    get_all_candidate_pairs!(Tuple{Int, Int}[], threaded, predicate_f, src_tree, dst_tree)

"""
    candidate_pairs(threaded, dst_tree, src_tree) -> Vector{Tuple{Int,Int}}

The candidate `(src_index, dst_index)` pairs the dual-tree search of
[`intersection_areas`](@ref) would name: every pair of leaves of `src_tree` and
`dst_tree` whose extents intersect (`Extents.intersects`, so spherical caps and
Cartesian boxes may be paired), each listed once, in the deterministic weighted
order both the serial and the threaded search share. Every pair that truly
overlaps is listed; a listed pair need not overlap.

`threaded` is a `GeometryOpsCore.BoolsAsTypes`. Pass the result as the
`candidate_pairs` argument of [`intersection_areas`](@ref) to assemble the matrix
from it.
"""
candidate_pairs(threaded::BoolsAsTypes, dst_tree, src_tree) =
    get_all_candidate_pairs(threaded, Extents.intersects, src_tree, dst_tree)

# Shared parallel COO assembly. `style` (the resolved `IntersectionReturnStyle`)
# is threaded through so the trait is never looked up in the hot loop.

# Run the operator for one work item and store its COO contribution(s).
@inline function _run_and_store!(::OutOfPlaceSingleResult, op::O, rows::R, cols::C, vals::V, (i1, i2), src::T1, dst::T2) where {O, R, C, V, T1, T2}
    p1 = cell_geometry(src, i1)
    p2 = cell_geometry(dst, i2)
    result = op(p1, p2) # usually an area of intersection, by default
    if should_store_result(op, result)
        push!(rows, i2)   # row = destination index
        push!(cols, i1)   # col = source index
        push!(vals, result)
    end
    return nothing
end

@inline function _run_and_store!(::InPlace, op::O, rows::R, cols::C, vals::V, item::I, src::T1, dst::T2) where {O, R, C, V, I, T1, T2}
    op(rows, cols, vals, item, src, dst)   # the operator stores in place
    return nothing
end

# One chunk of work items → its COO triplets. `style` is passed in, not re-resolved.
# `task_local_operator`'s return type may not be inferrable, so resolve the per-task
# operator here and pay one dynamic dispatch per chunk into the type-stable kernel
# below — never one per item.
function _assemble_chunk(style, op, items, src, dst, ValType)
    chunk_op = task_local_operator(op)
    return _assemble_chunk_kernel(style, chunk_op, items, src, dst, ValType)
end

function _assemble_chunk_kernel(style::S, op::O, items::I, src::T1, dst::T2, ::Type{ValType}) where {S, O, I, T1, T2, ValType}
    rows = Int[]
    cols = Int[]
    vals = ValType[]
    return _assemble_chunk_kernel!(style, op, items, src, dst, rows, cols, vals)
end

function _assemble_chunk_kernel!(style::S, op::O, items::I, src::T1, dst::T2,
        rows::Vector{Int}, cols::Vector{Int}, vals::Vector{ValType}) where {S, O, I, T1, T2, ValType}
    for item in items
        _run_and_store!(style, op, rows, cols, vals, item, src, dst)
    end
    return COOChunk(rows, cols, vals)
end

# Produce ordered COO chunks in parallel. `$`-interpolation keeps spawned tasks
# type-stable (concrete `style`/`op`/grids, no boxing).
function _collect_coo_chunks(
        style::S, op::O, items::I, src::T1, dst::T2, ::True;
        npartitions, progress,
    ) where {S, O, I, T1, T2}
    # Partition the list of work items,
    partitions = ChunkSplitters.chunks(items; n = npartitions)
    if progress
        progress_meter = ProgressMeter.Progress(length(partitions); desc = "Computing intersection areas")
    end
    ValType = output_eltype(op, src, dst)
    # and assemble the COO triplets for each partition in parallel.
    # This is a bit oversubscribed though I guess.  But Julia's dynamic
    # scheduler should handle it fine.
    result_tasks = [
        StableTasks.@spawn begin
            ret = _assemble_chunk($style, $op, partition, $src, $dst, $ValType)
            $(progress ? :(ProgressMeter.next!(progress_meter)) : :())
            ret
        end
        for partition in partitions
    ]
    return COOChunk{ValType}[fetch(task) for task in result_tasks]
end

# The sequential producer has the same output shape as the threaded producer: one chunk.
function _collect_coo_chunks(
        style::S, op::O, items::I, src::T1, dst::T2, ::False;
        kwargs...,
    ) where {S, O, I, T1, T2}
    ValType = output_eltype(op, src, dst)
    chunk = _assemble_chunk(style, op, items, src, dst, ValType)
    return COOChunk{ValType}[chunk]
end

function assemble_sparse_matrix_coo(
        style::S, op::O, items::I, src::T1, dst::T2,
        threaded::BoolsAsTypes; kwargs...,
    ) where {S, O, I, T1, T2}
    chunks = _collect_coo_chunks(
        style, op, items, src, dst, threaded; kwargs...,
    )
    return _concat_chunks(chunks)
end

"""
    intersection_areas(manifold, threaded, dst, src;
                       intersection_operator = DefaultIntersectionOperator(manifold),
                       dst_tree = treeify(dst; leaf_capacity = ForSweeps()),
                       src_tree = treeify(src; leaf_capacity = ForSweeps()),
                       npartitions = Threads.nthreads() * 4, progress = false,
                       cache = nothing)

Assemble the sparse intersection matrix between the grids `src` and `dst` on
`manifold`.  Returns a `SparseMatrixCSC` of the output of the intersection operator.

The candidate pairs of cells come from a dual-tree search of `src_tree` against
`dst_tree`.  The trees are SpatialTreeInterface trees whose leaves hold the cell
indices of the grids.  The operator reads the cells of each pair from the grids, with
`cell_geometry`.

This is more of a developer level function, which pulls together the intersection operator interface.
Users should go through [`Regridder`](@ref)`(…; intersection_operator = …)`.

On `Spherical` the default operator clips convex cells only, so for cells that are
not convex or that have holes, pass
`DefaultIntersectionOperator(`[`intersection_algorithm`](@ref)`(manifold, src, dst))`
as `intersection_operator`.

This calls out to five functions, which dispatch on `intersection_operator`:

- [`IntersectionReturnStyle(intersection_operator)`](@ref IntersectionReturnStyle): return an
  [`IntersectionReturnStyle`](@ref) trait object, defining how the operator wants to receive and store
  the results of its computation.  This is usually either [`OutOfPlaceSingleResult`](@ref) or
  [`InPlace`](@ref).
- [`work_items(intersection_operator, candidate_pairs)`](@ref work_items): return a vector of
  "work items".  For the regular area-of-intersection operator, this is a vector of
  `(src_index, dst_index)` pairs.  But it can also be more complex, as in the spectral element
  regridder.
- [`output_matrix_size(intersection_operator, src, dst)`](@ref output_matrix_size):
  return the `(nrows, ncols)` shape of the sparse matrix.  For the regular operator, this is
  `(ncells(dst), ncells(src))`.  For the spectral element regridder, this is more complex.
- [`output_eltype(intersection_operator, src, dst)`](@ref output_eltype): return the
  element type of the sparse matrix.  This is usually `Float64`, but may be different, especially
  if you wish to build up e.g. a matrix of intersection _polygons_, rather than just areas.
- [`task_local_operator(intersection_operator)`](@ref task_local_operator): return a private
  operator for each assembly task, for operators that carry mutable state such as caches.

`threaded` is a `GeometryOpsCore.BoolsAsTypes` (`True()`/`False()`; convert via
`booltype(::Bool)`). When threaded, work items are partitioned into `npartitions`
chunks assembled on separate tasks via ChunkSplitters.jl.

Pass a [`SparseMatrixAssemblyCache`](@ref) with `cache=...` to reuse candidate
and serial COO buffers across calls.
"""
function intersection_areas(
        manifold::M, threaded::BoolsAsTypes, dst, src;
        intersection_operator = DefaultIntersectionOperator(manifold),
        dst_tree = treeify(dst; leaf_capacity = ForSweeps()),
        src_tree = treeify(src; leaf_capacity = ForSweeps()),
        npartitions::Int = Threads.nthreads() * 4,
        progress = false,
        cache = nothing,
    ) where {M <: Manifold}

    # Resolve the return-style trait once, here, and thread `style` through everything.
    style = IntersectionReturnStyle(intersection_operator)
    ValType = output_eltype(intersection_operator, src, dst)
    scratch = _assembly_cache(ValType, cache)

    try
        # Every spatial tree participates through the public extent protocol.  In
        # particular, spherical searches may pair cap and Cartesian XYZ extents.
        predicate_f = Extents.intersects

        # First, run the dual depth first search to get all candidate pairs of
        # cells that may intersect.
        candidate_pairs = get_all_candidate_pairs!(
            scratch.candidate_pairs, threaded, predicate_f, src_tree, dst_tree)

        # Map candidate pairs → work units (default: one pair per unit), assemble the
        # COO triplets (in parallel or serially), and build the sparse matrix.
        items = work_items(intersection_operator, candidate_pairs)
        nrows, ncols = output_matrix_size(intersection_operator, src, dst)
        return _assemble_sparse(
            style, intersection_operator, items, src, dst, threaded, nrows, ncols,
            scratch; npartitions, progress)
    finally
        empty!(scratch)
    end
end

"""
    intersection_areas(manifold, threaded, dst, src, candidate_pairs;
                       intersection_operator = DefaultIntersectionOperator(manifold),
                       npartitions = Threads.nthreads() * 4, progress = false,
                       cache = nothing)

Assemble the sparse intersection matrix between the grids `src` and `dst` on
`manifold`, from a list of candidate pairs of cells that you supply.  Returns a
`SparseMatrixCSC` of the output of the intersection operator.

Use this method when you already know which cells can overlap.  The other method of
`intersection_areas` finds the candidate pairs itself, by searching the trees of the
two grids.  This method skips that search.

`candidate_pairs` is a vector of `(src_index, dst_index)` tuples of cell indices:

- Every pair of cells that overlaps must be in the list.  A pair that is missing gets
  no entry in the matrix.
- A pair in the list does not have to overlap.  The operator measures it and stores
  nothing for it.
- Each pair must appear only once.

[`candidate_pairs`](@ref) returns the list that the tree search would produce.  With
that list, both methods return the same matrix.

`threaded` and the keywords `intersection_operator`, `npartitions`, `progress` and
`cache` mean the same as in the other method.  That includes the note about
non-convex cells on the sphere.
"""
function intersection_areas(
        manifold::M, threaded::BoolsAsTypes, dst, src,
        candidate_pairs::AbstractVector{Tuple{Int, Int}};
        intersection_operator = DefaultIntersectionOperator(manifold),
        npartitions::Int = Threads.nthreads() * 4,
        progress = false,
        cache = nothing,
    ) where {M <: Manifold}
    style = IntersectionReturnStyle(intersection_operator)
    ValType = output_eltype(intersection_operator, src, dst)
    scratch = _assembly_cache(ValType, cache)
    try
        items = work_items(intersection_operator, candidate_pairs)
        nrows, ncols = output_matrix_size(intersection_operator, src, dst)
        return _assemble_sparse(
            style, intersection_operator, items, src, dst, threaded, nrows, ncols,
            scratch; npartitions, progress)
    finally
        empty!(scratch)
    end
end
