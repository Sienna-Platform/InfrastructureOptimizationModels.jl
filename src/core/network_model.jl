"""
Type alias for a [`DeviceModel`](@ref) representing a branch component.
"""
const DeviceModelForBranches =
    DeviceModel{<:IS.InfrastructureSystemsComponent, <:AbstractDeviceFormulation}

"""
Dictionary mapping branch component type names (`Symbol`) to their
[`DeviceModelForBranches`](@ref) configurations.
"""
const BranchModelContainer = Dict{Symbol, DeviceModelForBranches}

"Abstract supertype for network model formulations; type parameter of [`AbstractNetworkModel`](@ref)."
abstract type AbstractNetworkFormulation end

"""
Abstract anchor for the network model of an [`AbstractProblemTemplate`](@ref), parameterized
on its [`AbstractNetworkFormulation`](@ref). The concrete model lives in the package that owns
the domain.

A network model implements [`get_duals`](@ref) and [`get_subsystem`](@ref).
"""
abstract type AbstractNetworkModel{T <: AbstractNetworkFormulation} end

"""
Return the [`AbstractNetworkFormulation`](@ref) type of an [`AbstractNetworkModel`](@ref).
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
Return the constraint types of an [`AbstractNetworkModel`](@ref) for which duals are recorded.

Downstream packages implement this method for their concrete network model.
"""
get_duals(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "get_duals")

"""
Return the name of the subsystem that filters the components of an
[`AbstractNetworkModel`](@ref), or `nothing` when it is not restricted to a subsystem.

Downstream packages implement this method for their concrete network model.
"""
get_subsystem(network_model::AbstractNetworkModel) =
    _throw_missing_network_contract(network_model, "get_subsystem")
