# Opt-in: `mpiexec -n 3 julia --project=test test/mpi/climacore_oceananigans.jl` with the launcher
# from `MPI.mpiexec()`. Each process compares its part of the result with a serial regrid.
using ConservativeRegridding
using Test
import GeometryOps as GO
using ClimaCore: CommonSpaces, ClimaComms, Fields, Spaces
using Oceananigans
using Oceananigans.DistributedComputations: Distributed, Partition

const CR = ConservativeRegridding

context = ClimaComms.MPICommsContext()
ClimaComms.init(context)
pid, nprocs = ClimaComms.mypid(context), ClimaComms.nprocs(context)

space(context) = CommonSpaces.CubedSphereSpace(; radius = GO.Spherical().radius, n_quad_points = 4, h_elem = 6, context)
fv_field(arch) = CenterField(LatitudeLongitudeGrid(arch; size = (36, 18, 1), longitude = (0, 360), latitude = (-90, 90), z = (0, 1)))
latitude(space) = Fields.coordinate_field(space).lat

@testset "Distributed SE ↔ FV regridding on $nprocs processes" begin
    se, se_serial = space(context), space(ClimaComms.SingletonCommsContext())
    fv, fv_serial = fv_field(Distributed(CPU(); partition = Partition(y = nprocs))), fv_field(CPU())
    rows = (pid - 1) * size(fv, 2) .+ (1:size(fv, 2))

    CR.regrid!(fv, CR.Regridder(GO.Spherical(), fv, se), latitude(se))
    CR.regrid!(fv_serial, CR.Regridder(GO.Spherical(), fv_serial, se_serial), latitude(se_serial))
    @test interior(fv) ≈ interior(fv_serial)[:, rows, :]

    se_values, se_serial_values = Fields.zeros(se), Fields.zeros(se_serial)
    CR.regrid!(se_values, CR.Regridder(GO.Spherical(), se, fv), fv)
    CR.regrid!(se_serial_values, CR.Regridder(GO.Spherical(), se_serial, fv_serial), fv_serial)
    elems = Spaces.topology(se).local_elem_gidx
    @test parent(se_values) ≈ parent(se_serial_values)[:, :, :, :, elems]
end
