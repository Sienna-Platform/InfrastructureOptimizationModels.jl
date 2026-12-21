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

"""
Abstract anchor for the branch-reduction bookkeeping carried by a [`NetworkModel`](@ref).
The concrete tracker (and all reduction machinery) lives in the matrix-aware
downstream package (`PowerOperationsModels`), which constructs it during network model
instantiation via [`set_reduced_branch_tracker!`](@ref).
"""
abstract type AbstractBranchReductionTracker end

"""
Abstract anchor for the declaration of which network a [`NetworkModel`](@ref) is built on and
how it is reduced. Concrete sources (a reduction specification, a prebuilt matrix, a
prebuilt factorization core) live in the matrix-aware downstream package
(`PowerOperationsModels`), so IOM carries no dependency on any matrix implementation.
"""
abstract type AbstractNetworkSource end

"""
Abstract anchor for the network artifacts a build derives from an
[`AbstractNetworkSource`](@ref): the reduction data plus whichever matrices the
network formulation needs. Concrete containers live in `PowerOperationsModels`.
"""
abstract type AbstractNetworkData end

"""
Source used when a [`NetworkModel`](@ref) is constructed without an explicit one: build the
network from the system with no reductions applied.
"""
struct DefaultNetworkSource <: AbstractNetworkSource end

"Abstract supertype for network model formulations; neutral anchor for [`NetworkModel`](@ref)."
abstract type AbstractNetworkModel end

function _check_network_formulation(::Type{T}) where {T <: AbstractNetworkModel}
    if !isconcretetype(T)
        throw(
            ArgumentError(
                "The network model must contain only concrete types, $(T) is an Abstract Type",
            ),
        )
    end
end

"""
Establishes the [`NetworkModel`](@ref) for a given AC network formulation type.

# Arguments
- `::Type{T}` where `T <: `[`AbstractNetworkModel`](@ref): the network formulation type.

# Accepted keyword arguments
- `use_slacks::Bool` = false
  Adds slack buses to the network modeling.
- `slack_penalty::Real` = `BALANCE_SLACK_COST`
  Objective cost of one unit of balance slack per hour, applied when `use_slacks` is `true`.
  Must be finite and nonnegative.
- `network_source::`[`AbstractNetworkSource`](@ref) = [`DefaultNetworkSource`](@ref)`()`
  Declares which network the model is built on and how it is reduced. The default
  builds it from the system with no reductions. Concrete sources (a reduction
  specification, a prebuilt matrix, a prebuilt factorization core) live in the
  matrix-aware downstream package.
- `irreducible_components::`[`InfrastructureSystems.ComponentSelector`](@extref) = [`InfrastructureSystems.make_selector`](@extref)`()`
  Selects the components whose buses the network reduction must keep, in addition to
  the buses that the template keeps. The matrix-aware downstream package resolves the
  selector to bus numbers. The default selects no component.
- `duals::Vector{DataType}` = Vector{DataType}()
  Constraint types for which duals should be recorded.
- `attributes::Dict{String, Any}` = Dict{String, Any}()
  Free-form options for the network model. Read them with [`get_attribute`](@ref).

# Notes
- `network_data` holds every matrix and the reduction data derived from
  `network_source` during `instantiate_network_model!`; it is `nothing` before then.
- `subnetworks`, `modeled_branch_types` and `reduced_branch_tracker` are internal
  fields managed by the model.
- `subsystem` can be set after construction via [`set_subsystem!`](@ref).

# Examples
```julia
# Concrete network formulation types (e.g. PTDFPowerModel, CopperPlatePowerModel)
# are defined in downstream packages such as PowerOperationsModels.
nw = NetworkModel(
    PTDFPowerModel;
    network_source = NetworkReductionSpec(RadialReduction()),
)
nw2 = NetworkModel(CopperPlatePowerModel)
```
"""
mutable struct NetworkModel{T <: AbstractNetworkModel}
    use_slacks::Bool
    slack_penalty::Float64
    network_source::AbstractNetworkSource
    irreducible_components::IS.ComponentSelector
    subnetworks::Dict{Int, Set{Int}}
    bus_area_map::Dict{IS.InfrastructureSystemsComponent, Int}
    duals::Vector{DataType}
    attributes::Dict{String, Any}
    network_data::Union{Nothing, AbstractNetworkData}
    subsystem::Union{Nothing, String}
    hvdc_network_model::Union{Nothing, AbstractHVDCNetworkModel}
    modeled_branch_types::Vector{DataType}
    reduced_branch_tracker::Union{Nothing, AbstractBranchReductionTracker}

    function NetworkModel(
        ::Type{T};
        use_slacks = false,
        slack_penalty::Real = BALANCE_SLACK_COST,
        network_source = DefaultNetworkSource(),
        irreducible_components::IS.ComponentSelector = IS.make_selector(),
        duals = Vector{DataType}(),
        hvdc_network_model = nothing,
        attributes = Dict{String, Any}(),
    ) where {T <: AbstractNetworkModel}
        _check_network_formulation(T)
        _check_slack_penalty(slack_penalty)
        new{T}(
            use_slacks,
            slack_penalty,
            network_source,
            irreducible_components,
            Dict{Int, Set{Int}}(),
            Dict{IS.InfrastructureSystemsComponent, Int}(),
            duals,
            attributes,
            # Populated by the network-matrix-aware instantiation code (POM); IOM
            # holds it behind an abstract type so it carries no PNM dependency.
            nothing,
            nothing,
            hvdc_network_model,
            Vector{DataType}(),
            nothing,
        )
    end
end

"""
Return `true` if slack variables are enabled on the [`NetworkModel`](@ref) `m`.
"""
get_use_slacks(m::NetworkModel) = m.use_slacks

"""
Return the objective penalty applied per unit of slack on the [`NetworkModel`](@ref) `m`.
"""
get_slack_penalty(m::NetworkModel) = m.slack_penalty

"""
Return the [`AbstractNetworkSource`](@ref) specifying how the network in `m` is built and
reduced.
"""
get_network_source(m::NetworkModel) = m.network_source

"""
Return the [`InfrastructureSystems.ComponentSelector`](@extref) specifying components whose
buses must be retained during network reduction.
"""
get_irreducible_components(m::NetworkModel) = m.irreducible_components

"""
Return the [`AbstractNetworkData`](@ref) derived during network instantiation, or `nothing`
before instantiation.
"""
get_network_data(m::NetworkModel) = m.network_data

"""
Return the vector of constraint types for which dual values are recorded on `m`.
"""
get_duals(m::NetworkModel) = m.duals

"""
Return the dictionary of free-form attributes configured on the [`NetworkModel`](@ref) `m`.
"""
get_attributes(m::NetworkModel) = m.attributes

"""
Return the value of attribute `key` on the [`NetworkModel`](@ref) `m`, or `nothing` if not
present.
"""
get_attribute(m::NetworkModel, key::String) = get(m.attributes, key, nothing)

"""
Return the network matrix derived during instantiation. Implemented in the matrix-aware
downstream package, which owns the concrete [`AbstractNetworkData`](@ref).
"""
function get_network_matrix end

"""
Return the contingency matrix derived during instantiation. Implemented in downstream
packages.
"""
function get_contingency_matrix end

"""
Return the network reduction derived during instantiation. Implemented in downstream
packages.
"""
function get_network_reduction end

"""
Return the [`AbstractNetworkModel`](@ref) formulation type parameter `T` of a
[`NetworkModel`](@ref).
"""
get_network_formulation(::NetworkModel{T}) where {T} = T

"""
Return the [`AbstractBranchReductionTracker`](@ref) attached to `m`, or `nothing` if none
has been set.
"""
get_reduced_branch_tracker(m::NetworkModel) = m.reduced_branch_tracker

"""
Return the branch component types represented by the [`NetworkModel`](@ref) `m`.
"""
get_modeled_branch_types(m::NetworkModel) = m.modeled_branch_types

"""
Return the reference bus numbers for all subnetworks in the [`NetworkModel`](@ref) `m`.
"""
get_reference_buses(m::NetworkModel{T}) where {T <: AbstractNetworkModel} =
    collect(keys(m.subnetworks))

"""
Return the mapping from reference bus number to the set of bus numbers in each subnetwork of
the [`NetworkModel`](@ref) `m`.
"""
get_subnetworks(m::NetworkModel) = m.subnetworks

"""
Return the mapping from bus components to their subnetwork reference bus numbers on `m`.
"""
get_bus_area_map(m::NetworkModel) = m.bus_area_map

"""
Return `true` if the [`NetworkModel`](@ref) `m` has populated subnetwork assignments.
"""
has_subnetworks(m::NetworkModel) = !isempty(m.bus_area_map)

"""
Return the subsystem identifier assigned to the [`NetworkModel`](@ref) `m`, or `nothing` if
unset.
"""
get_subsystem(m::NetworkModel) = m.subsystem

"""
Return the [`AbstractHVDCNetworkModel`](@ref) attached to `m`, or `nothing` if none is set.
"""
get_hvdc_network_model(m::NetworkModel) = m.hvdc_network_model

"""
Assign subsystem identifier `id` to the [`NetworkModel`](@ref) `m`.
"""
set_subsystem!(m::NetworkModel, id::String) = m.subsystem = id

"""
Set the [`AbstractHVDCNetworkModel`](@ref) for the [`NetworkModel`](@ref) `m` (or `nothing`
to clear it).
"""
set_hvdc_network_model!(m::NetworkModel, val::Union{Nothing, AbstractHVDCNetworkModel}) =
    m.hvdc_network_model = val

"""
Attach an [`AbstractBranchReductionTracker`](@ref) to the [`NetworkModel`](@ref) `m`.
"""
function set_reduced_branch_tracker!(m::NetworkModel, val::AbstractBranchReductionTracker)
    m.reduced_branch_tracker = val
    return
end

"""
Store the instantiated [`AbstractNetworkData`](@ref) on the [`NetworkModel`](@ref) `m` (or
`nothing` to clear it).
"""
function set_network_data!(m::NetworkModel, val::Union{Nothing, AbstractNetworkData})
    m.network_data = val
    return
end

"""
Register constraint type `dual` for dual-value recording on the [`NetworkModel`](@ref)
`model`. Throws an error if `dual` is already stored.
"""
function add_dual!(model::NetworkModel, dual)
    dual in model.duals && error("dual = $dual is already stored")
    push!(model.duals, dual)
    @debug "Added dual" dual _group = LOG_GROUP_NETWORK_CONSTRUCTION
    return
end

"""
True if any branch [`DeviceModel`](@ref) in `branch_models` uses a formulation that
consumes `DeviceModel.outages` (per [`supports_outages`](@ref)). `PowerOperationsModels`'s
`AbstractSecurityConstrainedStaticBranch` specialization makes that trait
return `true`; non-SC formulations default to `false`.

[`BranchModelContainer`](@ref) (`Dict{Symbol, DeviceModelForBranches}`) is defined at
the top of this file and exported from IOM.
"""
function _template_has_outage_aware_branch(branch_models::BranchModelContainer)
    for v in values(branch_models)
        if supports_outages(get_formulation(v))
            return true
        end
    end
    return false
end

# Default implementations for network model compatibility checks
# These can be extended in PowerOperationsModels for specific network formulations

"""
Return `true` if the [`AbstractNetworkModel`](@ref) formulation requires every AC branch
type present in the system to have a branch model in the template. Defaults to `true`.
"""
requires_all_branch_models(::Type{<:AbstractNetworkModel}) = true

"""
Return `true` if the [`AbstractNetworkModel`](@ref) formulation supports branch filtering on
branch models. Defaults to `false`.
"""
supports_branch_filtering(::Type{<:AbstractNetworkModel}) = false

"""
Return `true` if the [`AbstractNetworkModel`](@ref) formulation silently ignores branch
filters with a warning instead of throwing when branch filters are present. Defaults to
`false`.
"""
ignores_branch_filtering(::Type{<:AbstractNetworkModel}) = false

"""
Return `true` if the [`AbstractNetworkModel`](@ref) formulation models transmission
branches. Defaults to `true`.
"""
branches_modeled(::Type{<:AbstractNetworkModel}) = true

function _check_branch_network_compatibility(
    ::NetworkModel{T},
    unmodeled_branch_types::Vector{DataType},
) where {T <: AbstractNetworkModel}
    if requires_all_branch_models(T) && !isempty(unmodeled_branch_types)
        for d in unmodeled_branch_types
            @error "The system has a branch branch type $(d) but the DeviceModel is not included in the Template."
        end
        throw(
            IS.ConflictingInputsError(
                "Network model $(T) requires all AC Transmission devices have a model",
            ),
        )
    end
    return
end

function _validate_branch_models(
    ::Type{T},
    model_has_branch_filters::Bool,
) where {T <: AbstractNetworkModel}
    if supports_branch_filtering(T) || !model_has_branch_filters
        return
    elseif model_has_branch_filters
        if ignores_branch_filtering(T)
            @warn "Branch filtering is ignored for network model $(T)"
        else
            throw(
                IS.ConflictingInputsError(
                    "Branch filtering is not supported for network model $(T). Remove branch \\
                    filter functions from branch models or use a different network model.",
                ),
            )
        end
    else
        throw(
            IS.ConflictingInputsError(
                "Network model $(T) can't be validated against branch models",
            ),
        )
    end
    return
end

"""
Validate that `network_model` is compatible with the template's branch models, checking
missing branch models (via [`requires_all_branch_models`](@ref)) and branch filtering
support (via [`supports_branch_filtering`](@ref) and [`ignores_branch_filtering`](@ref)).
Throws [`InfrastructureSystems.ConflictingInputsError`](@extref) on incompatible
configurations.
"""
function validate_network_model(
    network_model::NetworkModel{T},
    unmodeled_branch_types::Vector{DataType},
    model_has_branch_filters::Bool,
) where {T <: AbstractNetworkModel}
    _check_branch_network_compatibility(network_model, unmodeled_branch_types)
    _validate_branch_models(T, model_has_branch_filters)
    return
end

# NOTE: instantiate_network_model! implementations have been moved to
# PowerOperationsModels/src/network_models/instantiate_network_model.jl
# IOM retains only the generic dispatch entry point in operation_model_interface.jl
