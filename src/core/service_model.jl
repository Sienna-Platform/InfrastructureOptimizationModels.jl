function _check_service_formulation(::Type{D}) where {D}
    # Reject genuinely abstract supertypes (e.g. `Reserve`). A parametric component
    # family that left a trailing type parameter free — such as
    # `ReserveDemandCurve{ReserveUp}` once PSY parameterized it on a unit-system type —
    # is *not* concrete but *is* a valid dispatch/selection key, so it must be allowed.
    if isabstracttype(D)
        throw(
            ArgumentError(
                "The service model must contain only concrete types, $(D) is an Abstract Type",
            ),
        )
    end
end

"""
    ServiceModel(
        ::Type{D},
        ::Type{B};
        use_slacks = false,
        slack_penalty = SERVICES_SLACK_COST,
        feedforwards = Vector{AbstractAffectFeedforward}(),
        duals = Vector{DataType}(),
        time_series_names = get_default_time_series_names(D, B),
        attributes = Dict{String, Any}(),
        contributing_devices_map = Dict{
            String,
            Dict{DataType, Vector{<:InfrastructureSystems.InfrastructureSystemsComponent}},
        }(),
    )

Establishes the model for all services of a particular type. A [`ServiceModel`](@ref)
represents every service of its type in the system. Uses the keyword argument `feedforwards`
to enable passing values between operation models at simulation time.

# Arguments

  - `::Type{D}`: Concrete [`InfrastructureSystems.InfrastructureSystemsComponent`](@extref) service type.
  - `::Type{B}`: [`AbstractServiceFormulation`](@ref) subtype.

# Keyword Arguments

  - `use_slacks::Bool = false`: Add slack variables to the service model. Implementation is
    formulation-dependent and not all formulations feature slacks.
  - `slack_penalty::Real = SERVICES_SLACK_COST`: Objective cost of one unit of slack per
    hour, applied when `use_slacks` is `true`. Must be finite and nonnegative. Only
    formulations that read [`get_slack_penalty`](@ref) use it.
  - `feedforwards::Vector{<:`[`AbstractAffectFeedforward`](@ref)`} = Vector{AbstractAffectFeedforward}()`:
    Feedforwards used to pass values between operation models at simulation time.
  - `duals::Vector{DataType} = Vector{DataType}()`: Constraint types for which dual values
    should be recorded. Each `DataType` must be a valid [`ConstraintType`](@ref).
  - `time_series_names::Dict{Type{<:`[`TimeSeriesParameter`](@ref)`}, String} = `[`get_default_time_series_names`](@ref)`(D, B)`:
    Mapping from time series parameter types to time series names associated with the
    service.
  - `attributes::Dict{String, Any} = Dict{String, Any}()`: Free-form attributes merged on
    top of [`get_default_attributes`](@ref)`(D, B)`.
  - `contributing_devices_map::Dict{String, Dict{DataType, Vector{<:`[`InfrastructureSystems.InfrastructureSystemsComponent`](@extref)`}}} = Dict{String, Dict{DataType, Vector{<:InfrastructureSystems.InfrastructureSystemsComponent}}}()`:
    Nested mapping (`service name => device type => contributing devices`) identifying which
    devices contribute to each service.
"""
mutable struct ServiceModel{D <: IS.InfrastructureSystemsComponent, B}
    # Heterogeneous by design: concrete Vector of the abstract type, not a UnionAll field.
    feedforwards::Vector{AbstractAffectFeedforward}
    use_slacks::Bool
    slack_penalty::Float64
    duals::Vector{DataType}
    time_series_names::Dict{Type{<:TimeSeriesParameter}, String}
    attributes::Dict{String, Any}
    # Per service: service name -> device type -> contributing devices.
    contributing_devices_map::Dict{
        String,
        Dict{DataType, Vector{<:IS.InfrastructureSystemsComponent}},
    }
    subsystem::Union{Nothing, String}
    # Maps outage ids to monitored components grouped by device type. The downstream package indexes its matrices with them.
    outages::Dict{Int, Dict{DataType, Set{String}}}
    function ServiceModel(
        ::Type{D},
        ::Type{B};
        use_slacks = false,
        slack_penalty::Real = SERVICES_SLACK_COST,
        feedforwards = Vector{AbstractAffectFeedforward}(),
        duals = Vector{DataType}(),
        time_series_names = get_default_time_series_names(D, B),
        attributes = Dict{String, Any}(),
        contributing_devices_map = Dict{
            String,
            Dict{DataType, Vector{<:IS.InfrastructureSystemsComponent}},
        }(),
    ) where {D <: IS.InfrastructureSystemsComponent, B}
        attributes_for_model = get_default_attributes(D, B)
        for (k, v) in attributes
            attributes_for_model[k] = v
        end

        _check_service_formulation(D)
        _check_service_formulation(B)
        check_slack_penalty(slack_penalty)
        new{D, B}(
            convert(Vector{AbstractAffectFeedforward}, feedforwards),
            use_slacks,
            slack_penalty,
            duals,
            time_series_names,
            attributes_for_model,
            contributing_devices_map,
            nothing,
            Dict{Int, Dict{DataType, Set{String}}}(),
        )
    end
end

"""
Return the service component type parameter `D` of a [`ServiceModel`](@ref).
"""
get_component_type(
    ::ServiceModel{D, B},
) where {D <: IS.InfrastructureSystemsComponent, B} = D

"""
Return the formulation type parameter `B` of a [`ServiceModel`](@ref).
"""
get_formulation(
    ::ServiceModel{D, B},
) where {D <: IS.InfrastructureSystemsComponent, B} = B

get_feedforwards(m::ServiceModel) = m.feedforwards

"""
Return `true` if slack variables are enabled on the [`ServiceModel`](@ref) `m`.
"""
get_use_slacks(m::ServiceModel) = m.use_slacks

"""
Return the objective penalty applied per unit of slack on the [`ServiceModel`](@ref) `m`.
"""
get_slack_penalty(m::ServiceModel) = m.slack_penalty

"""
Return the vector of constraint types for which dual values are recorded on the
[`ServiceModel`](@ref) `m`.
"""
get_duals(m::ServiceModel) = m.duals

"""
Return the dictionary mapping [`TimeSeriesParameter`](@ref) subtypes to time series names on
the [`ServiceModel`](@ref) `m`.
"""
get_time_series_names(m::ServiceModel) = m.time_series_names

"""
Return the dictionary of free-form attributes configured on the [`ServiceModel`](@ref) `m`.
"""
get_attributes(m::ServiceModel) = m.attributes

"""
Return the value of attribute `key` on the [`ServiceModel`](@ref) `m`, or `nothing` if not
present.
"""
get_attribute(m::ServiceModel, key::String) = get(m.attributes, key, nothing)

"""
Return the nested mapping (`service name => device type => contributing devices`) stored on
the [`ServiceModel`](@ref) `m`.
"""
get_contributing_devices_map(m::ServiceModel) = m.contributing_devices_map
# Returned for a service with no entry in the map. Callers treat it as read-only (shared).
const _EMPTY_CONTRIBUTING_DEVICES_MAP =
    Dict{DataType, Vector{<:IS.InfrastructureSystemsComponent}}()

"""
Return the `device type => contributing devices` map for `service_name` on the
[`ServiceModel`](@ref) `m`, or an empty read-only dictionary if `service_name` has no entry.
"""
get_contributing_devices_map(m::ServiceModel, service_name::AbstractString) =
    get(m.contributing_devices_map, service_name, _EMPTY_CONTRIBUTING_DEVICES_MAP)
# The flatten accessors below mix device types, so the element type widens.
# Build code must iterate `get_contributing_devices_map` groups instead.

"""
Return a flattened vector of all contributing devices across every service in the
[`ServiceModel`](@ref) `m`.

Because this mixes device types and widens the element type, build code should iterate
[`get_contributing_devices_map`](@ref) by type group instead.
"""
get_contributing_devices(m::ServiceModel) =
    [z for inner in values(m.contributing_devices_map) for x in values(inner) for z in x]

"""
Return a flattened vector of all devices contributing to `service_name` in the
[`ServiceModel`](@ref) `m`.

Because this mixes device types and widens the element type, build code should iterate
[`get_contributing_devices_map`](@ref) by type group instead.
"""
get_contributing_devices(m::ServiceModel, service_name::AbstractString) =
    [z for x in values(get_contributing_devices_map(m, service_name)) for z in x]

"""
Return the device types that contribute to the service `service_name` in the
[`ServiceModel`](@ref) `m`. Return an empty collection if the service has no entry.
"""
contributing_device_types(m::ServiceModel, service_name::AbstractString) =
    keys(get_contributing_devices_map(m, service_name))

"""
Add `device` to the contributing devices of the service `service_name` on the
[`ServiceModel`](@ref) `m`. The function creates the entry for the service and for the type
`D` if they do not exist. Each device type keeps its own `Vector{D}`.
"""
function add_contributing_device!(
    m::ServiceModel,
    service_name::AbstractString,
    device::D,
) where {D <: IS.InfrastructureSystemsComponent}
    inner = get!(
        Dict{DataType, Vector{<:IS.InfrastructureSystemsComponent}},
        m.contributing_devices_map,
        String(service_name),
    )
    devices = get!(Vector{D}, inner, D)::Vector{D}
    push!(devices, device)
    return
end

"""
Return the subsystem identifier assigned to the [`ServiceModel`](@ref) `m`, or `nothing` if
unset.
"""
get_subsystem(m::ServiceModel) = m.subsystem

"""
Return the outage mapping (`outage id => device type => monitored component names`) stored on
the [`ServiceModel`](@ref) `m`.
"""
get_outages(m::ServiceModel) = m.outages

"""
Assign subsystem identifier `id` to the [`ServiceModel`](@ref) `m`.
"""
set_subsystem!(m::ServiceModel, id::String) = m.subsystem = id

function set_model!(dict::Dict, key::Symbol, model::ServiceModel)
    if haskey(dict, key)
        @warn "Overwriting $(key) existing model"
    end
    dict[key] = model
    return
end

function set_model!(
    dict::Dict,
    model::ServiceModel{D, B},
) where {D <: IS.InfrastructureSystemsComponent, B}
    set_model!(dict, Symbol(D), model)
    return
end
