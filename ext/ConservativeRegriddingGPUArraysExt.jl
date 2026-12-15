module ConservativeRegriddingGPUArraysExt

using ConservativeRegridding: ConservativeRegridding, Regridder
using GPUArrays: AbstractGPUSparseMatrixCSC
using KernelAbstractions: @kernel, @index, get_backend
using LinearAlgebra: Transpose
using SparseArrays: getcolptr, rowvals, nonzeros

# dᵢ is row i of the intersections (column i of their stored parent) times the source,
# summed by one thread in a fixed order.
@kernel function _transpose_matvec!(d, colptr, rowval, nzval, s)
    i = @index(Global)
    dᵢ = zero(eltype(nzval)) * zero(eltype(s))
    @inbounds for k in colptr[i]:(colptr[i + 1] - 1)
        dᵢ += nzval[k] * s[rowval[k]]
    end
    @inbounds d[i] = dᵢ
end

function ConservativeRegridding.perform_regridding!(
    dst_arraylike::AbstractVector,
    regridder::Regridder{<:Transpose{<:Any, <:AbstractGPUSparseMatrixCSC}},
    src_arraylike::AbstractVector;
    kwargs...,
)
    A = parent(regridder.intersections)
    size(A) == (length(src_arraylike), length(dst_arraylike)) || throw(DimensionMismatch(
        "regridder of size $(size(regridder)) cannot map $(length(src_arraylike)) source " *
        "to $(length(dst_arraylike)) destination values"))
    _transpose_matvec!(get_backend(dst_arraylike), 64)(
        dst_arraylike, getcolptr(A), rowvals(A), nonzeros(A), src_arraylike;
        ndrange = length(dst_arraylike),
    )
    return dst_arraylike
end

end
