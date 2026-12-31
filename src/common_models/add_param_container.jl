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
    set_parameter_rows!(get_row, container, P, parameter, items::Vector)

Write one row of `parameter`, a parameter of type `P`, for each item: row `i` for
`items[i]`. `get_row(item)` returns `values` or `values => multiplier`. `values` is one
number for all time steps, or one value for each time step. Each value goes through
`unwrap_for_param`. `multiplier` fills the same row of the multiplier array. Without it the
multipliers stay.
"""
function set_parameter_rows!(
    get_row::G,
    container::OptimizationContainer,
    ::Type{P},
    parameter::ParameterContainer,
    items::Vector,
) where {G, P <: ParameterType}
    for (i, item) in enumerate(items)
        _set_parameter_row!(container, P, parameter, i, get_row(item))
    end
    return
end

function _set_parameter_row!(
    container::OptimizationContainer,
    ::Type{P},
    parameter::ParameterContainer,
    i::Int,
    row::Pair,
) where {P <: ParameterType}
    _set_parameter_row!(container, P, parameter, i, first(row))
    _set_multiplier_at!(get_multiplier_array_data(parameter), last(row), i)
    return
end

function _set_parameter_row!(
    container::OptimizationContainer,
    ::Type{P},
    parameter::ParameterContainer,
    i::Int,
    values,
) where {P <: ParameterType}
    additional_axes = Base.front(Base.tail(axes(get_parameter_array(parameter))))
    _set_parameter_values!(
        get_parameter_array_data(parameter),
        get_jump_model(container),
        P(),
        values,
        additional_axes,
        i,
    )
    return
end

"""
    set_parameter_rows!(get_row, container, P, parameter, series::Vector{<:ModelSeries}; ...)

Read the model window of each series and write row `i` of `parameter` for `series[i]`.
`get_row(series[i], values)` returns `values` or `values => multiplier`.

With a `sense`, the values are PWL cost curves. The function throws `ArgumentError` for a
curve with the wrong curvature (see [`validate_pwl_cost_series`](@ref)). `initial_time`
selects the window.
"""
function set_parameter_rows!(
    get_row::G,
    container::OptimizationContainer,
    ::Type{P},
    parameter::ParameterContainer,
    series::Vector{<:ModelSeries};
    sense::Union{Nothing, AbstractPiecewiseLinearCostSense} = nothing,
    initial_time::Dates.DateTime = get_initial_time(container),
) where {G, P <: ParameterType}
    for (i, s) in enumerate(series)
        values = read_model_window!(container, s, initial_time)
        _check_curvature(sense, get_owner(s), values)
        _set_parameter_row!(container, P, parameter, i, get_row(s, values))
    end
    return
end

_check_curvature(::Nothing, component, values) = nothing
_check_curvature(sense::AbstractPiecewiseLinearCostSense, component, values) =
    validate_pwl_cost_series(sense, component, values)

"""
    add_time_series_parameters!(container, P, D, series, multipliers; ...)

Add the time series parameter `P` of the component type `D` from `series`, a vector of
[`ModelSeries`](@ref) of one stored name. `series[i]` gives the values of the parameter row
`names[i]`, and `multipliers[i]` is its multiplier. Series that share stored data share one
row of the parameter array. `additional_axes` are the axes between the names and the time
steps. Empty `series` adds nothing.
"""
function add_time_series_parameters!(
    container::OptimizationContainer,
    ::Type{P},
    ::Type{D},
    series::Vector{<:ModelSeries},
    multipliers::Vector{Float64};
    names::Vector{String} = String[IS.get_name(get_owner(s)) for s in series],
    additional_axes::Tuple = (),
    subsystem = nothing,
) where {P <: TimeSeriesParameter, D <: IS.InfrastructureSystemsComponent}
    IS.@assert_op length(series) == length(multipliers)
    IS.@assert_op length(series) == length(names)
    isempty(series) && return
    ts_name = IS.get_name(get_metadata(first(series)))
    if any(s -> IS.get_name(get_metadata(s)) != ts_name, series)
        ts_names = unique(IS.get_name(get_metadata(s)) for s in series)
        throw(
            ArgumentError(
                "The series of $P for $D have more than one stored name: $ts_names",
            ),
        )
    end
    # The first series of each stored array, in the order of the parameter rows.
    rows = OrderedDict{String, eltype(series)}()
    keys_by_name = map(series) do s
        key = get_model_series_key(container, get_metadata(s))
        get!(rows, key, s)
        return key
    end
    ts_type = get_default_time_series_type(container)
    time_steps = get_time_steps(container)
    parameter = add_time_series_parameter_container!(
        container,
        P,
        D,
        ts_type,
        ts_name,
        collect(keys(rows)),
        names,
        additional_axes,
        time_steps,
    )
    attributes = get_attributes(parameter)
    set_subsystem!(attributes, subsystem)
    data = get_parameter_array_data(parameter)
    jump_model = get_jump_model(container)
    reader = get_time_series_reader!(container, ts_type, ts_name)
    initial_time = get_initial_time(container)
    for (i, s) in enumerate(values(rows))
        row_values = read_time_series_values!(
            reader, get_owner(s), initial_time, length(time_steps))
        _set_parameter_values!(data, jump_model, P(), row_values, additional_axes, i)
    end
    get_multiplier_array_data(parameter) .= multipliers
    for (name, key) in zip(names, keys_by_name)
        add_component_name!(attributes, name, key)
    end
    return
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
