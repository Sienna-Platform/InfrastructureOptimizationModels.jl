"""
Thin wrappers around `add_param_container_split_axes!` and `add_param_container_shared_axes!`.
Each one constructs one `ParameterAttributes` subtype and is named after it; the `T <: ...`
constraints are primarily sanity checks (each builder has a single method) rather than selecting
among multiple overloads of a single function.
"""

"""
Allocate a time-series [`ParameterContainer`](@ref) ([`TimeSeriesAttributes`](@ref)).
Parameter and multiplier arrays may have different first axes, so this is the only builder
using [`add_param_container_split_axes!`](@ref).

The element type is [`get_param_eltype`](@ref)`(container, T)`: a
[`LeftHandSideTimeSeriesParameter`](@ref) container, like that of any parameter that
[`requires_rebuild`](@ref), always holds `Float64`, because its values are constraint
coefficients, never JuMP parameters.
"""
function add_time_series_parameter_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    ::Type{V},
    name::String,
    param_axs,
    multiplier_axs,
    additional_axs,
    time_steps::UnitRange{Int};
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: TimeSeriesParameter,
    U <: IS.InfrastructureSystemsComponent,
    V <: IS.TimeSeriesData,
}
    param_key = ParameterKey(T, U, meta)
    if isabstracttype(V)
        error("$V can't be abstract: $param_key")
    end
    attributes = TimeSeriesAttributes(V, name)
    return add_param_container_split_axes!(
        container,
        param_key,
        attributes,
        get_param_eltype(container, T),
        param_axs,
        multiplier_axs,
        additional_axs,
        time_steps;
        sparse = sparse,
    )
end

"""
Allocate a cost-function [`ParameterContainer`](@ref) ([`CostFunctionAttributes`](@ref))
using [`add_param_container_shared_axes!`](@ref).

Note that `data_type` sets both the attributes' type parameter and the parameter array's element
type, bypassing [`get_param_eltype`](@ref)`(container, T)`.
"""
function add_cost_function_parameter_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    variable_types::Tuple{Vararg{Type}},
    axs...;
    sos_variable::SOSStatusVariable.Value = SOSStatusVariable.NO_VARIABLE,
    uses_compact_power::Bool = false,
    data_type::DataType = Float64,
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {T <: ObjectiveFunctionParameter, U <: IS.InfrastructureSystemsComponent}
    param_key = ParameterKey(T, U, meta)
    attributes =
        CostFunctionAttributes{data_type}(variable_types, sos_variable, uses_compact_power)
    return add_param_container_shared_axes!(
        container,
        param_key,
        attributes,
        data_type,
        axs...;
        sparse = sparse,
    )
end

"""
Allocate a [`ParameterContainer`](@ref) fed by another container's values
([`VariableValueAttributes`](@ref)) for a [`VariableValueParameter`](@ref).
`source_key` is the variable/aux-variable key supplying those values.
"""
function add_variable_value_parameter_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    source_key::V,
    axs...;
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: VariableValueParameter,
    U <: IS.InfrastructureSystemsComponent,
    V <: OptimizationContainerKey,
}
    param_key = ParameterKey(T, U, meta)
    attributes = VariableValueAttributes(source_key)
    return add_param_container_shared_axes!(
        container, param_key, attributes, get_param_eltype(container, T), axs...;
        sparse = sparse)
end

"""
Allocate an event [`ParameterContainer`](@ref) ([`EventParametersAttributes`](@ref)) for an
[`EventParameter`](@ref). `U` is the component type the event affects; `V` is the
supplemental-attribute type describing the event itself.
"""
function add_event_parameter_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    ::Type{V},
    axs...;
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: EventParameter,
    U <: IS.InfrastructureSystemsComponent,
    V <: IS.SupplementalAttribute,
}
    param_key = ParameterKey(T, U, meta)
    attributes = EventParametersAttributes(V, T)
    return add_param_container_shared_axes!(
        container, param_key, attributes, get_param_eltype(container, T), axs...;
        sparse = sparse)
end
