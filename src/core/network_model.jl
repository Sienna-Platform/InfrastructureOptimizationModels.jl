const DeviceModelForBranches =
    DeviceModel{<:IS.InfrastructureSystemsComponent, <:AbstractDeviceFormulation}
const BranchModelContainer = Dict{Symbol, DeviceModelForBranches}

"Abstract supertype for network model formulations."
abstract type AbstractNetworkFormulation end

"""
Abstract anchor for the network model of a problem template, parameterized on its
network formulation. The concrete model lives in the package that owns the domain.

A network model implements [`get_duals`](@ref), [`get_subsystem`](@ref) and
[`get_use_slacks`](@ref). A network model whose constraints record duals also implements
[`component_for_network_dual`](@ref).
"""
abstract type AbstractNetworkModel{T <: AbstractNetworkFormulation} end

"""
Return the network formulation type of a network model.
"""
get_network_formulation(::AbstractNetworkModel{T}) where {T} = T

function _throw_missing_network_contract(network_model::AbstractNetworkModel, name::String)
    throw(
        ArgumentError(
            "$name is not implemented for $(typeof(network_model)). " *
            "Downstream packages must implement `$name(::YourNetworkModel)`.",
        ),
    )
end

"""
Return the constraint types of a network model for which duals are recorded.
"""
get_duals(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "get_duals")

"""
Return the name of the subsystem that filters the components of a network model,
or `nothing` when it is not restricted to a subsystem.
"""
get_subsystem(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "get_subsystem")

"""
Return `true` when a network model adds balance slacks.
"""
get_use_slacks(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "get_use_slacks")

"""
Return the component type that carries the duals of a network model.
"""
component_for_network_dual(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "component_for_network_dual")
