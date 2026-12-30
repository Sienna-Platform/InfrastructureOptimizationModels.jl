"""
The sense of a curve that is not an offer. The cost of a `CostCurve` goes to
[`get_curve_cost_expression`](@ref) of the sense, `FuelCostExpression` by default. The cost
of an `EnergyInputCurve` goes to the expressions of its energy input.
"""
abstract type AbstractDirectCostSense end

"The [`AbstractDirectCostSense`](@ref) with no special rule."
struct DirectCostSense <: AbstractDirectCostSense end

"""
    prices_input_at_zero(sense::AbstractDirectCostSense) -> Bool

Return true when the input at zero output of a linear or quadratic `EnergyInputCurve` of
`sense` enters the model. It is true if a library does not add a method.
"""
prices_input_at_zero(::AbstractDirectCostSense) = true

"""
    get_curve_cost_expression(sense::AbstractDirectCostSense) -> Type{<:CostExpressions}

The cost expression that takes the cost of a `CostCurve` of `sense`. It is
`FuelCostExpression` if a library does not add a method.
"""
get_curve_cost_expression(::AbstractDirectCostSense) = FuelCostExpression

"""
    CurveCost(sense, curve, scale, vom_rate)

The cost curve of one device. The `get_curve` function of [`add_curve_cost!`](@ref)
returns it.

  - `sense`: an [`AbstractDirectCostSense`](@ref), or an
    [`AbstractPiecewiseLinearCostSense`](@ref) for a curve of blocks (an offer).
  - `curve`: the `IS.CostCurve` or the `IS.EnergyInputCurve`.
  - `scale`: the system base power in the power units of `curve`.
  - `vom_rate`: the VOM cost of one system base unit of power for one hour.
"""
struct CurveCost{S, C}
    sense::S
    curve::C
    scale::Float64
    vom_rate::Float64
end

"""
    add_curve_cost!(get_curve, container, U, devices, F; multiplier, skip_empty_curves)

Add the cost curve of each device on `U`: the variables, the rows, the objective terms and
the cost expressions. `U` is a variable or a linear expression with one entry for each device
and step. `get_curve(device)` returns a [`CurveCost`](@ref).

A curve can be linear, quadratic, piecewise points or piecewise blocks. Only two things can
come from a time series: curves of blocks, and the price of an `EnergyInputCurve`.
The constant term of a linear or quadratic `CostCurve` is not added. Price it with
[`add_linear_cost!`](@ref) on the status variable.

The function also adds the VOM cost, the input at zero output of an
`EnergyInputCurve` and, for `PowerAboveMinimumVariable`, the cost of the output below the
minimum (see [`get_pwl_anchor_points`](@ref)).

A linear or quadratic `EnergyInputCurve` with a price series prices the whole energy input.
The caller fills the consumption expression (`FuelConsumptionExpression`) before this call,
for example with [`add_curve_to_expression!`](@ref).
The price series needs the rows of `FuelCostParameter` for the device.
A curve of points fills the expression here.

A library must define `get_variable_cost_bounds` for quadratic curves. For blocks, it
defines [`pwl_offset_kind`](@ref) if a curve can start above its anchor point, and
[`get_pwl_anchor_points`](@ref) for `PowerAboveMinimumVariable`.

`multiplier` is the sign of a `CostCurve`. A curve of blocks gets its sign from
[`get_objective_sign`](@ref). With `skip_empty_curves`, a curve of blocks with no quantity
adds no curve terms; use it for a device with two sides.

# Example

```julia
add_curve_cost!(container, PumpFlow, pumps, PumpDispatch) do d
    return CurveCost(DirectCostSense(), d.curve, 1.0, 0.0)
end
```
"""
function add_curve_cost!(
    get_curve::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    ::Type{F};
    multiplier::Float64 = 1.0,
    skip_empty_curves::Bool = false,
) where {
    G,
    U <: Union{VariableType, ExpressionType},
    D <: IS.InfrastructureSystemsComponent,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    for d in devices
        _add_device_curve!(
            get_curve(d), container, U, d, F, multiplier, skip_empty_curves)
    end
    return
end

# Function barrier: the curve type is known only at run time.
function _add_device_curve!(
    cost::CurveCost,
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    multiplier::Float64,
    skip_empty_curves::Bool,
) where {U, F}
    _is_skipped(cost.sense, cost.curve, skip_empty_curves) ||
        _add_curve!(
            cost.sense, cost.curve, container, U, d, F, cost.scale, multiplier)
    _add_vom_cost!(cost, container, U, d, F)
    return
end

# Only a curve of blocks can have no quantity.
_is_skipped(::AbstractDirectCostSense, curve, ::Bool) = false
_is_skipped(::AbstractPiecewiseLinearCostSense, curve, skip_empty_curves::Bool) =
    skip_empty_curves && !is_nontrivial_curve(curve)

function _add_vom_cost!(
    cost::CurveCost,
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
) where {U, F}
    rate = cost.vom_rate * get_resolution_in_hours(container)
    _add_output_rate!(rate, container, U, d, F, VOMCostExpression)
    return
end

# A constant rate on the output: a linear term or the VOM cost.
function _add_output_rate!(
    rate::Float64,
    container::OptimizationContainer,
    ::Type{U},
    d::D,
    ::Type{F},
    ::Type{E},
) where {U <: Union{VariableType, ExpressionType}, D, F, E <: ExpressionType}
    iszero(rate) && return
    arrays = _CostArrays(
        container, _get_entry(container, U, D), _cost_entries(container, E, D),
        get_time_steps(container))
    _add_priced_cost!(arrays, rate, get_name(d))
    _add_below_minimum_cost!(container, U, d, F, rate, E)
    return
end

# `PowerAboveMinimumVariable` does not hold the minimum `P_min_t * on_t` of the output.
_add_below_minimum_cost!(
    ::OptimizationContainer,
    ::Type,
    d,
    ::Type,
    ::Float64,
    ::Type,
) = nothing

function _add_below_minimum_cost!(
    container::OptimizationContainer,
    ::Type{PowerAboveMinimumVariable},
    d::D,
    ::Type{F},
    rate::Float64,
    ::Type{E},
) where {D, F, E <: ExpressionType}
    iszero(rate) && return
    minimum_output = get_pwl_anchor_points(container, d, PowerAboveMinimumVariable)
    status = get_on_status_row(container, F, d; commitment_first = true)
    _add_status_cost!(container, status, rate .* minimum_output, E, D, get_name(d))
    return
end

# `rates[t] * status[t]` in `E` and in the invariant objective.
function _add_status_cost!(
    container::OptimizationContainer,
    status::Vector,
    rates::Vector{Float64},
    ::Type{E},
    ::Type{D},
    name::String,
) where {E <: ExpressionType, D}
    for (t, on, rate) in zip(get_time_steps(container), status, rates)
        iszero(rate) && continue
        add_cost_term_invariant!(container, on, rate, E, D, name, t)
    end
    return
end

# Input at zero output: `constant * dt * on_t` goes to the consumption expression. A fixed
# price applies here; a time series price applies to the whole consumption.
function _add_input_at_zero_cost!(
    sense::AbstractDirectCostSense,
    curve::IS.EnergyInputCurve,
    container::OptimizationContainer,
    d::D,
    ::Type{F},
) where {D, F}
    prices_input_at_zero(sense) || return
    constant = IS.get_constant_term(IS.get_function_data(IS.get_value_curve(curve)))
    iszero(constant) && return
    rate = constant * get_resolution_in_hours(container)
    status = get_on_status_row(container, F, d; commitment_first = true)
    name = get_name(d)
    _add_status_input!(
        _cost_entries(container, energy_input_consumption_expression(curve), D), name,
        get_time_steps(container), status, fill(rate, length(status)))
    IS.is_time_series_backed(curve) && return
    _add_status_cost!(
        container, status,
        fill(rate * IS.get_energy_input_cost(curve), length(status)),
        energy_input_cost_expression(curve), D, name)
    return
end

"""
    add_curve_to_expression!(get_curve, container, E, U, devices, F)

Add the energy input of each device on its variable `U` to the expression `E`, times the step
length. `get_curve(device)` returns a [`CurveCost`](@ref). A curve that does not fill `E`
adds nothing: an `IS.CostCurve`, or an `IS.EnergyInputCurve` of a different energy input type.
The function reads only `curve` and `scale`. Nothing goes to the objective.

Only the linear and quadratic terms of the curve go to `E`. For `PowerAboveMinimumVariable`,
the function also adds the input of the output below the minimum. It does not add the
constant term: [`add_curve_cost!`](@ref) adds it. A curve of points, blocks or average
rates adds nothing. On `PowerAboveMinimumVariable`, a nonzero quadratic term is an error, and a
zero quadratic term gives a linear curve.
"""
function add_curve_to_expression!(
    get_curve::G,
    container::OptimizationContainer,
    ::Type{E},
    ::Type{U},
    devices::Vector{D},
    ::Type{F},
) where {
    G,
    E <: ExpressionType,
    U <: VariableType,
    D <: IS.InfrastructureSystemsComponent,
    F <: AbstractDeviceFormulation,
}
    for d in devices
        cost = get_curve(d)
        _fills_expression(cost.curve, E) || continue
        # Function barrier: the curve type is known only at run time.
        _add_input!(cost, container, E, U, d, F)
    end
    return
end

_fills_expression(::IS.CostCurve, ::Type) = false
_fills_expression(curve::IS.EnergyInputCurve, ::Type{E}) where {E} =
    energy_input_consumption_expression(curve) == E

# Points, blocks and average rates add nothing.
_add_input!(
    ::CurveCost{
        <:Any,
        <:IS.ProductionVariableCostCurve{
            <:Union{
                IS.PiecewisePointCurve,
                IS.IncrementalCurve,
                IS.AverageRateCurve,
                IS.TimeSeriesPiecewisePointCurve,
                IS.TimeSeriesIncrementalCurve,
                IS.TimeSeriesAverageRateCurve,
            },
        },
    },
    ::OptimizationContainer,
    ::Type,
    ::Type,
    d,
    ::Type,
) = nothing

function _add_input!(
    cost::CurveCost{
        <:Any,
        <:IS.ProductionVariableCostCurve{<:Union{IS.LinearCurve, IS.QuadraticCurve}},
    },
    container::OptimizationContainer,
    ::Type{E},
    ::Type{U},
    d::D,
    ::Type{F},
) where {E, U, D, F}
    data = convert(
        IS.QuadraticFunctionData,
        IS.get_function_data(IS.get_value_curve(cost.curve)),
    )
    _check_quadratic_input(U, get_name(d), F, data)
    dt = get_resolution_in_hours(container)
    proportional =
        get_proportional_cost_per_system_unit(
            IS.get_proportional_term(data), cost.scale) * dt
    quadratic =
        get_quadratic_cost_per_system_unit(IS.get_quadratic_term(data), cost.scale) * dt
    iszero(proportional) && iszero(quadratic) && return
    entries = get_expression(container, E, D)
    _add_below_minimum_input!(entries, container, U, d, F, proportional)
    _add_output_input!(
        entries, get_variable(container, U, D), get_name(d), get_time_steps(container),
        proportional, quadratic)
    return
end

# A zero quadratic term is a linear curve here. The cost curve gives the warning.
_check_quadratic_input(::Type{<:VariableType}, ::String, ::Type, function_data) = nothing

function _check_quadratic_input(
    ::Type{PowerAboveMinimumVariable},
    name::String,
    ::Type{F},
    data::IS.QuadraticFunctionData,
) where {F}
    abs(IS.get_quadratic_term(data)) < eps() && return
    throw(
        IS.ConflictingInputsError(
            "$name has a quadratic input curve. $F accepts linear and piecewise curves \
            only.",
        ),
    )
end

# `PowerAboveMinimumVariable` does not hold the minimum `P_min_t * on_t` of the output.
_add_below_minimum_input!(
    entries,
    ::OptimizationContainer,
    ::Type{<:VariableType},
    d,
    ::Type,
    ::Float64,
) = nothing

function _add_below_minimum_input!(
    entries,
    container::OptimizationContainer,
    ::Type{PowerAboveMinimumVariable},
    d,
    ::Type{F},
    rate::Float64,
) where {F}
    minimum_output = get_pwl_anchor_points(container, d, PowerAboveMinimumVariable)
    status = get_on_status_row(container, F, d; commitment_first = true)
    _add_status_input!(
        (entries,), get_name(d), get_time_steps(container), status, rate .* minimum_output)
    return
end

# Function barriers: the containers give the arrays with abstract types.
function _add_status_input!(entries::Tuple, name::String, time_steps, status, rates)
    for (t, on, rate) in zip(time_steps, status, rates)
        _add_rate_to_entries!(entries, rate, on, name, t)
    end
    return
end

function _add_output_input!(
    entries,
    variable,
    name::String,
    time_steps,
    proportional::Float64,
    quadratic::Float64,
)
    for t in time_steps
        power = variable[name, t]
        JuMP.add_to_expression!(entries[name, t], proportional, power)
        iszero(quadratic) ||
            JuMP.add_to_expression!(entries[name, t], quadratic, power, power)
    end
    return
end

"""
    ParameterCurve(breakpoints, slopes)

A curve of blocks from two parameters (see [`get_parameter`](@ref)) with the axes
`(name, block, t)`, in the power units of the curve. The curve of a time step holds the
parameter values times their multipliers.
"""
struct ParameterCurve{B <: ParameterContainer, S <: ParameterContainer}
    breakpoints::B
    slopes::S
end

"""
    add_curve_cost!(get_curve, container, U, devices, service)

Add the curve of blocks of each device for `service`, on the variables `U` of
`(service, device, t)`. `get_curve(device)` returns a [`CurveCost`](@ref) whose sense is an
[`AbstractPiecewiseLinearCostSense`](@ref) with the keys of a service and whose curve is a
[`ParameterCurve`](@ref). The terms change between solves, so they go to the variant
objective. A curve has no VOM cost here.
"""
function add_curve_cost!(
    get_curve::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    service::S,
) where {
    G,
    U <: VariableType,
    D <: IS.InfrastructureSystemsComponent,
    S <: IS.InfrastructureSystemsComponent,
}
    variable = get_variable(container, U, ComponentPairKey{D, S})
    service_name = get_name(service)
    for d in devices
        _add_service_curve!(
            get_curve(d), container, D, get_name(d), service_name, variable)
    end
    return
end

# Function barrier: the types of the curve and of the variables are known only at run time.
function _add_service_curve!(
    cost::CurveCost{<:AbstractPiecewiseLinearCostSense, <:ParameterCurve},
    container::OptimizationContainer,
    ::Type{D},
    name::String,
    service_name::String,
    variable,
) where {D}
    time_steps = get_time_steps(container)
    constraint = get_block_constraint(cost.sense)
    links = lazy_container_addition!(
        container, constraint, D, [service_name], [name], time_steps; sparse = true)
    widths = lazy_container_addition!(
        container, get_block_width_constraint(constraint), D, [service_name], [name],
        1:1, time_steps; sparse = true)
    cost_entries = _block_cost_entries(cost.sense, container, D)
    _each_curve_step(cost.curve, container, name, cost.scale) do t, breakpoints, slopes
        add_pwl_cost_step!(
            cost.sense, container, D, name, t, variable[(service_name, name, t)],
            breakpoints, slopes, 0.0, links, widths, true, cost_entries)
    end
    return
end

# A curve of blocks: an offer. Its variables and rows are those of the delta formulation.
function _add_curve!(
    sense::AbstractPiecewiseLinearCostSense,
    curve::IS.CostCurve,
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    ::Float64,
) where {U, F}
    add_pwl_cost_term!(sense, container, d, U, F, curve, scale)
    return
end

"""
    update_curve_cost!(get_curve, container, U, devices, F)

Write the curves of blocks that [`add_curve_cost!`](@ref) added again, from the present
values of their parameters: the block widths, the offsets of the link rows, the cost
expressions and the variant objective. Use it for a model that is solved again and not built
again. `get_curve`, `U`, `devices` and `F` are those of the build. A curve that is not from
a time series does not change.

Call `cost_function_unsynch` first: it removes all variant terms. This function writes only
the curves of blocks. Call [`add_linear_cost!`](@ref) again for each device with a
[`ParameterRate`](@ref). For a fuel price series, call it on `FuelConsumptionExpression`
with `ParameterRate(FuelCostParameter, 1.0)`.

# Example

```julia
IOM.cost_function_unsynch(container)
set_parameter_rows!(_ -> new_curves, container, PumpSlope, slopes, pumps)
set_parameter_rows!(_ -> new_curves, container, PumpBreakpoint, breakpoints, pumps)
update_curve_cost!(get_curve, container, PumpFlow, pumps, PumpDispatch)
IOM.update_objective_function!(container)
IOM.set_synchronized_status!(IOM.get_objective_expression(container), true)
```
"""
function update_curve_cost!(
    get_curve::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    ::Type{F},
) where {
    G,
    U <: Union{VariableType, ExpressionType},
    D <: IS.InfrastructureSystemsComponent,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    for d in devices
        _update_device_curve!(get_curve(d), container, U, d, F)
    end
    return
end

_update_device_curve!(::CurveCost, ::OptimizationContainer, ::Type, d, ::Type) = nothing

function _update_device_curve!(
    cost::CurveCost{
        <:AbstractPiecewiseLinearCostSense,
        <:IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
    },
    container::OptimizationContainer,
    ::Type{U},
    d::D,
    ::Type{F},
) where {U, D, F}
    sense = cost.sense
    name = get_name(d)
    # The build adds no blocks for a device that it does not price.
    has_container_key(container, get_block_variable(sense), D) || return
    blocks = get_variable(container, get_block_variable(sense), D)
    haskey(blocks, get_pwl_block_key(sense, name, 1, first(get_time_steps(container)))) ||
        return
    links = get_constraint(container, get_block_constraint(sense), D)
    anchor_points = get_pwl_anchor_points(container, d, U)
    offset_multipliers = get_pwl_offset_multipliers(container, d, U, F)
    _update_blocks!(
        _block_curve(sense, container, D, cost.curve), sense, container, D, name,
        cost.scale,
    ) do t, breakpoints
        _validate_pwl_start(d, U, F, breakpoints, anchor_points[t], t)
        update_pwl_offset!(
            links[get_pwl_link_key(sense, name, t)...],
            first(breakpoints), anchor_points[t], offset_multipliers[t])
    end
    return
end

"""
    update_curve_cost!(get_curve, container, U, devices, service)

The same for the curves of blocks of `devices` for `service`.
"""
function update_curve_cost!(
    get_curve::G,
    container::OptimizationContainer,
    ::Type{U},
    devices::Vector{D},
    ::S,
) where {
    G,
    U <: VariableType,
    D <: IS.InfrastructureSystemsComponent,
    S <: IS.InfrastructureSystemsComponent,
}
    for d in devices
        cost = get_curve(d)
        # The link row of a service has no offset.
        _update_blocks!(
            Returns(nothing), cost.curve, cost.sense, container, D, get_name(d), cost.scale,
        )
    end
    return
end

# Function barrier: the types of the parameters and of the containers are known only at run
# time.
function _update_blocks!(
    update_link!::G,
    curve::ParameterCurve,
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{D},
    name::String,
    scale::Float64,
) where {G, D}
    blocks = get_variable(container, get_block_variable(sense), D)
    widths = get_constraint(
        container, get_block_width_constraint(get_block_constraint(sense)), D)
    cost_entries = _block_cost_entries(sense, container, D)
    _each_curve_step(curve, container, name, scale) do t, breakpoints, slopes
        update_link!(t, breakpoints)
        pwl_vars = Vector{JuMP.VariableRef}(undef, length(slopes))
        for k in eachindex(slopes)
            key = get_pwl_block_key(sense, name, k, t)
            JuMP.set_normalized_rhs(widths[key], breakpoints[k + 1] - breakpoints[k])
            pwl_vars[k] = blocks[key]
        end
        _add_block_costs!(
            sense, container, cost_entries, name, t, pwl_vars, slopes, true)
    end
    return
end
