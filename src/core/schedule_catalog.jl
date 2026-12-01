"""
    ScheduleCatalog(system_uuid, candidates)

The components of the system with UUID `system_uuid` that carry a schedule, from one scan of
that system with [`schedule_candidates`](@ref). A model keeps one in its internal state and
reads it with [`get_schedule_catalog!`](@ref).
"""
struct ScheduleCatalog
    system_uuid::Base.UUID
    candidates::Vector{IS.InfrastructureSystemsComponent}
end

"""
The catalog that belongs to no system: the next [`get_schedule_catalog!`](@ref) scans.
"""
ScheduleCatalog() =
    ScheduleCatalog(Base.UUID(UInt128(0)), IS.InfrastructureSystemsComponent[])

"""
    schedule_candidates(sys) -> Vector{IS.InfrastructureSystemsComponent}

Extension point: the components of `sys` that carry a schedule, whether or not they are
available. [`get_schedule_catalog!`](@ref) calls it once per system and keeps the result.
The default returns no components; packages that model schedules add a method for their
system type.
"""
schedule_candidates(::IS.InfrastructureSystemsContainer) =
    IS.InfrastructureSystemsComponent[]
