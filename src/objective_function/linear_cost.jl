"Parameter to define startup cost time series"
struct StartupCostParameter <: ObjectiveFunctionParameter end

"Parameter to define shutdown cost time series"
struct ShutdownCostParameter <: ObjectiveFunctionParameter end

"""
    ParameterRate(P, multiplier, read = identity)

A cost rate that changes with the time step. The `get_rate` function of
[`add_linear_cost!`](@ref) returns it. The rate at step `t` is `read(value) * multiplier`.
`value` is the value of parameter `P` at `t` times its parameter multiplier. `read` turns it
into a number, for example one stage of a tuple.
The rows of `P` must have the device names.
"""
struct ParameterRate{P <: ParameterType, R}
    multiplier::Float64
    read::R
end

ParameterRate(::Type{P}, multiplier::Float64, read = identity) where {P <: ParameterType} =
    ParameterRate{P, typeof(read)}(multiplier, read)

# The arrays of one call. It is mutable so that a dynamic call passes it without a new box.
mutable struct _CostArrays{C, V, E, T}
    const container::C
    const variable::V
    const entries::E
    const time_steps::T
end

# The rate of one device with its parameter arrays.
struct _SeriesRate{R, V, M}
    rate::R
    values::V
    multipliers::M
end

_rate_at(rate::Float64, ::String, ::Int) = rate
function _rate_at(series::_SeriesRate, name::String, t::Int)
    value = series.values[name, t] .* series.multipliers[name, t]
    return series.rate.read(value) * series.rate.multiplier
end

_add_to_entry!(container, ::Float64, entry, cost) = JuMP.add_to_expression!(entry, cost)
function _add_to_entry!(container, ::_SeriesRate, entry, cost)
    JuMP.add_to_expression!(entry, cost)
    _log_variant_cost!(
        get_objective_expression(container).variant_expression_terms, entry, cost)
    return
end

# The log lets `reset_variant_terms` restore the entry before the next update. Without
# specialization each `push!` makes one tuple box and not two.
@noinline function _log_variant_cost!(terms, @nospecialize(entry), @nospecialize(cost))
    push!(terms, (entry, cost))
    return
end

# The expressions that take a cost: `E`, and the production cost when `E` is a part of it.
_cost_entries(container, ::Type{E}, ::Type{D}) where {E <: ExpressionType, D} =
    _existing_entry(container, E, D)
_cost_entries(container, ::Type{E}, ::Type{D}) where {E <: ConstituentCostExpression, D} = (
    _existing_entry(container, E, D)...,
    _existing_entry(container, ProductionCostExpression, D)...,
)

function _existing_entry(container, ::Type{E}, ::Type{D}) where {E <: ExpressionType, D}
    has_container_key(container, E, D) || return ()
    return (get_expression(container, E, D),)
end

_add_to_entries!(container, ::Tuple{}, rate, name, t, cost) = nothing
function _add_to_entries!(container, entries::Tuple, rate, name, t, cost)
    _add_to_entry!(container, rate, first(entries)[name, t], cost)
    _add_to_entries!(container, Base.tail(entries), rate, name, t, cost)
    return
end

# A device without the variable, or with a cost that no decision changes.
_is_always_on(::Type{U}, d, ::Type{F}) where {U <: VariableType, F} =
    skip_variable(U, d, F) || skip_proportional_cost(d, U)
_is_always_on(::Type{<:ExpressionType}, d, ::Type) = false

"""
    add_linear_cost!(get_rate, container, U, devices, F, E; time_steps)

Add `rate * U[name, t]` of each device to the objective and to the cost expression `E`. A
part of the production cost also goes to `ProductionCostExpression`. `U` is a variable or an
expression, linear or quadratic. `time_steps` are the steps of `U`; give them for a sparse `U`.

`get_rate(device)` returns the rate with its sign and step length:

  - a `Float64`: the same rate at each step, in the invariant objective. Zero leaves the
    device out.
  - a [`ParameterRate`](@ref): the rate of each step from a parameter, in the variant
    objective.

A device that is always on (see [`skip_variable`](@ref) and
[`skip_proportional_cost`](@ref)) adds no objective term. Its cost goes to `E` at the steps
where its status is one. Return zero for a variable that is zero on such a device, such
as a start.

# Example

```julia
add_linear_cost!(d -> d.price, container, PumpFlow, pumps, PumpDispatch, ProductionCostExpression)
```
"""
function add_linear_cost!(
    get_rate::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    ::Type{F},
    ::Type{E};
    time_steps = axes(_get_entry(container, U, D), 2),
) where {
    G,
    U <: Union{VariableType, ExpressionType},
    D <: IS.InfrastructureSystemsComponent,
    F,
    E <: ExpressionType,
}
    arrays = _CostArrays(
        container, _get_entry(container, U, D), _cost_entries(container, E, D),
        time_steps)
    _add_linear_costs!(get_rate, arrays, U, devices, F)
    return
end

# Function barrier: the array types are known only at run time.
function _add_linear_costs!(
    get_rate::G,
    arrays,
    ::Type{U},
    devices,
    ::Type{F},
) where {G, U, F}
    for d in devices
        _add_device_cost!(get_rate(d), arrays, U, d, F)
    end
    return
end

function _add_device_cost!(rate::Float64, arrays, ::Type{U}, d, ::Type{F}) where {U, F}
    iszero(rate) && return
    _add_rate!(rate, arrays, U, d, F)
    return
end

function _add_device_cost!(
    rate::ParameterRate{P},
    arrays,
    ::Type{U},
    d::D,
    ::Type{F},
) where {P, U, D, F}
    _add_series_cost!(rate, arrays, U, d, F, get_parameter(arrays.container, P, D))
    return
end

# Function barrier: the parameter arrays are known only at run time.
function _add_series_cost!(
    rate,
    arrays,
    ::Type{U},
    d,
    ::Type{F},
    parameter,
) where {U, F}
    series = _SeriesRate(
        rate, get_parameter_array(parameter), get_multiplier_array(parameter))
    _add_rate!(series, arrays, U, d, F)
    return
end

function _add_rate!(rate, arrays, ::Type{U}, d::D, ::Type{F}) where {U, D, F}
    name = get_name(d)
    if _is_always_on(U, d, F)
        statuses = get_component_statuses(arrays.container, D)
        _add_fixed_cost!(arrays, rate, statuses, name)
    else
        _add_priced_cost!(arrays, rate, name)
    end
    return
end

# A constant rate needs no temporary expression.
_add_rate_to_entries!(::Tuple{}, rate::Float64, quantity, name, t) = nothing
function _add_rate_to_entries!(entries::Tuple, rate::Float64, quantity, name, t)
    JuMP.add_to_expression!(first(entries)[name, t], rate, quantity)
    _add_rate_to_entries!(Base.tail(entries), rate, quantity, name, t)
    return
end

function _add_priced_cost!(arrays, rate::Float64, name)
    # Read for each device: a quadratic term replaces this object.
    objective = get_objective_expression(arrays.container).invariant_terms
    for t in arrays.time_steps
        quantity = arrays.variable[name, t]
        _add_rate_to_entries!(arrays.entries, rate, quantity, name, t)
        JuMP.add_to_expression!(objective, rate, quantity)
    end
    return
end

function _add_priced_cost!(arrays, rate::_SeriesRate, name)
    for t in arrays.time_steps
        value = _rate_at(rate, name, t)
        iszero(value) && continue
        cost = arrays.variable[name, t] * value
        _add_to_entries!(arrays.container, arrays.entries, rate, name, t, cost)
        add_to_objective_variant_expression!(arrays.container, cost)
    end
    return
end

function _add_fixed_cost!(arrays, rate, statuses, name)
    for t in arrays.time_steps
        cost = _rate_at(rate, name, t) * get_component_status(statuses, name, t)
        iszero(cost) && continue
        _add_to_entries!(arrays.container, arrays.entries, rate, name, t, cost)
    end
    return
end

"""
    add_linear_cost!(get_rate, container, U, devices, service; time_steps)

Add `rate * U[service, name, t]` of each device to the invariant objective, for the
variables of `(service, device, t)`. `get_rate(device)` returns a `Float64`. Zero leaves the
device out.
"""
function add_linear_cost!(
    get_rate::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    service::S;
    time_steps = get_time_steps(container),
) where {
    G,
    U <: VariableType,
    D <: IS.InfrastructureSystemsComponent,
    S <: IS.InfrastructureSystemsComponent,
}
    variable = get_variable(container, U, ComponentPairKey{D, S})
    _add_service_costs!(
        get_rate, container, variable, devices, get_name(service), time_steps)
    return
end

function _add_service_costs!(
    get_rate::G,
    container,
    variable,
    devices,
    service_name,
    time_steps,
) where {G}
    for d in devices
        rate = get_rate(d)
        iszero(rate) && continue
        name = get_name(d)
        for t in time_steps
            add_to_objective_invariant_expression!(
                container, variable[(service_name, name, t)] * rate)
        end
    end
    return
end

"""
    add_unused_limit_cost!(get_rate, container, U, P, devices, F, E)

Add `rate * (limit - U[name, t])` of each device to the objective and to the cost expression
`E`, at the steps where its status is one. The limit is the time series parameter `P`. A
device without a row in `P` has the upper bound of `U` as its limit. `get_rate(device)`
returns a `Float64` with the step length. Zero leaves the device out. The library must define
`get_variable_upper_bound` for a device without the parameter.
"""
function add_unused_limit_cost!(
    get_rate::G,
    container::OptimizationContainer,
    ::Type{U},
    ::Type{P},
    devices::Vector{D},
    ::Type{F},
    ::Type{E},
) where {
    G,
    U <: VariableType,
    P <: TimeSeriesParameter,
    D <: IS.InfrastructureSystemsComponent,
    F,
    E <: ExpressionType,
}
    arrays = _CostArrays(
        container, get_variable(container, U, D), _cost_entries(container, E, D),
        get_time_steps(container))
    _add_unused_limit_costs!(
        get_rate, arrays, get_component_statuses(container, D), U, P, devices, F)
    return
end

function _add_unused_limit_costs!(
    get_rate::G,
    arrays,
    statuses,
    ::Type{U},
    ::Type{P},
    devices::Vector{D},
    ::Type{F},
) where {G, U, P, D, F}
    container = arrays.container
    # The parameter can have rows for only some of the devices of a type.
    with_row = String[]
    if has_container_key(container, P, D)
        parameter = get_parameter(container, P, D)
        with_row = axes(get_multiplier_array(parameter), 1)
    end
    for d in devices
        rate = get_rate(d)
        iszero(rate) && continue
        name = get_name(d)
        if name in with_row
            values = get_parameter_column_refs(parameter, name)
            multipliers = get_multiplier_array(parameter)
            _add_unused_cost!(
                t -> values[t] * multipliers[name, t], arrays, statuses, rate, name)
        else
            _add_unused_cost!(
                Returns(get_variable_upper_bound(U, d, F)),
                arrays, statuses, rate, name,
            )
        end
    end
    return
end

function _add_unused_cost!(
    limit::L,
    arrays,
    statuses,
    rate::Float64,
    name,
) where {L}
    for t in arrays.time_steps
        iszero(get_component_status(statuses, name, t)) && continue
        cost = (limit(t) - arrays.variable[name, t]) * rate
        _add_to_entries!(arrays.container, arrays.entries, rate, name, t, cost)
        add_to_objective_invariant_expression!(arrays.container, cost)
    end
    return
end
