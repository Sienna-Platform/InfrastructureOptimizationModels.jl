const DeviceModelForBranches =
    DeviceModel{<:IS.InfrastructureSystemsComponent, <:AbstractDeviceFormulation}
const BranchModelContainer = Dict{Symbol, DeviceModelForBranches}

"Abstract supertype for network model formulations."
abstract type AbstractNetworkModel <: IS.Optimization.AbstractInfrastructureModel end

"""
Abstract anchor for the network container of a problem template, parameterized on its
network formulation. The concrete container lives in the package that owns the domain.

A container implements [`get_duals`](@ref), [`get_subsystem`](@ref) and
[`get_use_slacks`](@ref). A container whose constraints record duals also implements
[`component_for_network_dual`](@ref).
"""
abstract type AbstractNetworkContainer{T <: AbstractNetworkModel} end

"""
Return the network formulation type of a network container.
"""
get_network_formulation(::AbstractNetworkContainer{T}) where {T} = T

function _throw_missing_network_contract(container::AbstractNetworkContainer, name::String)
    throw(
        ArgumentError(
            "$name is not implemented for $(typeof(container)). " *
            "Downstream packages must implement `$name(::YourNetworkContainer)`.",
        ),
    )
end

"""
Return the constraint types of a network container for which duals are recorded.
"""
get_duals(container::AbstractNetworkContainer) =
    _throw_missing_network_contract(container, "get_duals")

"""
Return the name of the subsystem that filters the components of a network container,
or `nothing` when it is not restricted to a subsystem.
"""
get_subsystem(container::AbstractNetworkContainer) =
    _throw_missing_network_contract(container, "get_subsystem")

"""
Return `true` when a network container adds balance slacks.
"""
get_use_slacks(container::AbstractNetworkContainer) =
    _throw_missing_network_contract(container, "get_use_slacks")

"""
Return the component type that carries the duals of a network container.
"""
component_for_network_dual(container::AbstractNetworkContainer) =
    _throw_missing_network_contract(container, "component_for_network_dual")
