"""
Minimal mock for PSY.System.
Implements only the interface required by OptimizationContainer and models.
"""

using InfrastructureSystems
const IS = InfrastructureSystems

mutable struct MockSystem <: IS.InfrastructureSystemsContainer
    base_power::Float64
    components::Dict{DataType, Vector{Any}}
    time_series::Dict{Any, Any}
    stores_in_memory::Bool
    uuid::Base.UUID
end

# Convenience constructors
MockSystem() = MockSystem(100.0)
MockSystem(base_power::Float64) = MockSystem(base_power, false)
MockSystem(base_power::Float64, stores_in_memory::Bool) =
    MockSystem(
        base_power,
        Dict{DataType, Vector{Any}}(),
        Dict{Any, Any}(),
        stores_in_memory,
        IS.make_uuid(),
    )

const MOCK_SYSTEM_UUID = Base.UUID("0f6e2a39-8d4c-4b8e-9a51-3c2d7e1b5a40")

# The global normalization constant (the system base power) and UUID that a downstream
# package reads from its system and gives to the `OptimizationContainer`, `DecisionModel`
# and `EmulationModel` constructors.
mock_model_kwargs(sys::MockSystem) =
    (global_normalization_constant = sys.base_power, system_uuid = MOCK_SYSTEM_UUID)

# The IS container interface for time series, as a downstream system type implements it.
IS.get_time_series_counts_by_type(::MockSystem) = [Dict("type" => "Deterministic")]
IS.get_forecast_initial_timestamp(::MockSystem; kwargs...) = IOM.UNSET_FORECAST_INI_TIME
# Tests that read through the readers keep an `IS.SystemData` in the time series dict.
IS.build_forecast_reader(sys::MockSystem, ::Type{T}; kwargs...) where {T} =
    IS.build_forecast_reader(sys.time_series[:data], T; kwargs...)
IS.build_static_time_series_reader(sys::MockSystem; kwargs...) =
    IS.build_static_time_series_reader(sys.time_series[:data]; kwargs...)
InfrastructureOptimizationModels.get_system_uuid(sys::MockSystem) = sys.uuid

function IOM.get_available_components(
    ::IOM.AbstractNetworkModel,
    ::Type{T},
    sys::MockSystem,
) where {T <: IS.InfrastructureSystemsComponent}
    return T[c for c in get_components(T, sys)]
end

function IOM.get_available_components(
    ::DeviceModel{T},
    sys::MockSystem,
) where {T <: IS.InfrastructureSystemsComponent}
    return T[c for c in get_components(T, sys) if get_available(c)]
end

function get_components(::Type{T}, sys::MockSystem) where {T}
    return get(sys.components, T, T[])
end

function get_component(::Type{T}, sys::MockSystem, name::String) where {T}
    for component in get_components(T, sys)
        if get_name(component) == name
            return component
        end
    end
    @error "Component with name '$(name)' not found."
end

function add_component!(sys::MockSystem, component)
    comp_type = typeof(component)
    if !haskey(sys.components, comp_type)
        sys.components[comp_type] = []
    end
    push!(sys.components[comp_type], component)
    return
end

function get_time_series(
    ::Type{T},
    sys::MockSystem,
    component,
    args...;
    kwargs...,
) where {T}
    return get(sys.time_series, (T, component), nothing)
end

function add_time_series!(sys::MockSystem, component, ts)
    sys.time_series[(typeof(ts), component)] = ts
    return
end
