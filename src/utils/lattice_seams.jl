# The seams of a one-face lattice, for the extensions' providers: the bodies of
# their `facecross` and `facefan` methods. `periodic` and `collapsed` are
# `NTuple{2,Bool}`: whether lattice axis 1 (2) closes on itself, and whether
# the bottom (top) row is one point, a pole.
using GridInterface.Structured: AbstractStructuredGrid, facefan, faceindex, facesize

# `facecross`: a periodic axis wraps onto the opposite side; a collapsed row has
# nothing across it.
@inline function lattice_crossing(periodic, collapsed, ni, nj, i, j, side)
    if side == 1
        return periodic[2] && !collapsed[1] ? (1, i, nj, 3) : nothing
    elseif side == 2
        return periodic[1] ? (1, 1, j, 4) : nothing
    elseif side == 3
        return periodic[2] && !collapsed[2] ? (1, i, 1, 1) : nothing
    end
    return periodic[1] ? (1, ni, j, 2) : nothing
end

# `facefan`: every cell of a collapsed row meets at its pole, counter-clockwise
# about it (westward along the bottom row, eastward along the top); any other
# vertex is GridInterface's default walk through `facecross`.
function lattice_fan(g::AbstractStructuredGrid, collapsed, f, a, b)
    ni, nj = facesize(g, f)
    collapsed[1] && b == 1 && return Int[faceindex(g, f, i, 1) for i in ni:-1:1]
    collapsed[2] && b == nj + 1 && return Int[faceindex(g, f, i, nj) for i in 1:ni]
    return invoke(facefan, Tuple{AbstractStructuredGrid,Any,Any,Any}, g, f, a, b)
end
