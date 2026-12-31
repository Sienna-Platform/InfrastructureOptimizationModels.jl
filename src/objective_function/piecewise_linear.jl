##################################################
# Point curves: the lambda (convex combination) formulation
##################################################

const _PointCurve = Union{
    IS.CostCurve{IS.PiecewisePointCurve},
    IS.EnergyInputCurve{IS.PiecewisePointCurve},
}

# A fuel curve has no `multiplier`: a fuel cost is never negative.
_point_multiplier(::IS.CostCurve, multiplier::Float64) = multiplier
_point_multiplier(::IS.EnergyInputCurve, ::Float64) = 1.0

# `PowerAboveMinimumVariable` does not hold the minimum output: the link row adds
# `P_min_t * on_t`.
struct _NoMinimum end

_minimum_output(::OptimizationContainer, ::Type, component) = _NoMinimum()
_minimum_output(
    container::OptimizationContainer,
    ::Type{PowerAboveMinimumVariable},
    component,
) = get_pwl_anchor_points(container, component, PowerAboveMinimumVariable)

_add_link_row(
    model::JuMP.Model,
    ::_NoMinimum,
    power,
    status::Vector,
    t::Int,
    weights::Vector{JuMP.VariableRef},
    breakpoints::Vector{Float64},
) = JuMP.@constraint(
    model, power == sum(weights[i] * breakpoints[i] for i in eachindex(breakpoints)))

_add_link_row(
    model::JuMP.Model,
    minimum_output::Vector{Float64},
    power,
    status::Vector,
    t::Int,
    weights::Vector{JuMP.VariableRef},
    breakpoints::Vector{Float64},
) = JuMP.@constraint(
    model,
    status[t] * minimum_output[t] + power ==
    sum(weights[i] * breakpoints[i] for i in eachindex(breakpoints)))

# The points of a `CostCurve` give the cost.
struct _PointCosts{E}
    entries::E
end

# The points of an `EnergyInputCurve` give the energy input, and the price gives the cost.
struct _PointInputs{C, E, P}
    consumption::C
    entries::E
    price::P
end

_point_target(
    container::OptimizationContainer,
    sense::AbstractDirectCostSense,
    ::IS.CostCurve,
    ::Type{D},
) where {D} =
    _PointCosts(_cost_entries(container, get_curve_cost_expression(sense), D))

_point_target(
    container::OptimizationContainer,
    ::AbstractDirectCostSense,
    curve::IS.EnergyInputCurve,
    ::Type{D},
) where {D} = _PointInputs(
    _cost_entries(container, energy_input_consumption_expression(curve), D),
    _cost_entries(container, energy_input_cost_expression(curve), D),
    _energy_input_price(container, curve, D),
)

# A fixed price, or the parameter arrays of a price series.
function _energy_input_price(
    container::OptimizationContainer,
    curve::IS.EnergyInputCurve,
    ::Type{D},
) where {D}
    IS.is_time_series_backed(curve) || return IS.get_energy_input_cost(curve)
    parameter = get_parameter(container, FuelCostParameter, D)
    return _SeriesRate(
        ParameterRate(FuelCostParameter, 1.0), get_parameter_array(parameter),
        get_multiplier_array(parameter))
end

_add_to_objective!(container::OptimizationContainer, ::Float64, cost) =
    add_to_objective_invariant_expression!(container, cost)
_add_to_objective!(container::OptimizationContainer, ::_SeriesRate, cost) =
    add_to_objective_variant_expression!(container, cost)

function _add_point_cost!(
    target::_PointCosts,
    container::OptimizationContainer,
    name::String,
    t::Int,
    cost::JuMP.AffExpr,
)
    _add_to_entries!(container, target.entries, 1.0, name, t, cost)
    add_to_objective_invariant_expression!(container, cost)
    return
end

function _add_point_cost!(
    target::_PointInputs,
    container::OptimizationContainer,
    name::String,
    t::Int,
    input::JuMP.AffExpr,
)
    _add_to_entries!(container, target.consumption, 1.0, name, t, input)
    cost = input * _rate_at(target.price, name, t)
    _add_to_entries!(container, target.entries, target.price, name, t, cost)
    _add_to_objective!(container, target.price, cost)
    return
end

# The containers of the cost of the device itself have an empty meta. A curve of a different
# cost expression needs its own containers and variable names.
_point_meta(::Type{FuelCostExpression}) = CONTAINER_KEY_EMPTY_META
_point_meta(::Type{E}) where {E <: CostExpressions} = string(nameof(E))

# A curve of points ``(P_i, C_i)``. At each step the weights ``\\lambda_i \\in [0, 1]`` give
# the power ``\\sum_i \\lambda_i P_i``, sum to the on status, and cost
# ``\\sum_i \\lambda_i C_i``. The curve gets an SOS2 set if its cost with the sign of the
# objective is not convex. A curve with only zero costs adds nothing.
function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::_PointCurve,
    container::OptimizationContainer,
    ::Type{U},
    d::D,
    ::Type{F},
    scale::Float64,
    multiplier::Float64,
) where {U, D, F}
    _check_time_varying_energy_input_cost(d, curve)
    data = get_piecewise_pointcurve_per_system_unit(
        IS.get_function_data(IS.get_value_curve(curve)), scale)
    iszero(IS.get_y_coords(data)) && return
    rate = get_resolution_in_hours(container) * _point_multiplier(curve, multiplier)
    convex = IS.is_convex(sign(rate) * data)
    if !convex
        @warn(
            "The cost function provided for $(get_name(d)) is not compatible with a linear PWL cost function. " *
            "An SOS-2 formulation will be added to the model. This will result in additional binary variables."
        )
    end
    name = get_name(d)
    meta = _point_meta(get_curve_cost_expression(sense))
    base_name = "PiecewiseLinearCostVariable_"
    if !isempty(meta)
        base_name *= "$(meta)_"
    end
    # Each container is read one time for each device, before the loop.
    containers = (
        weights = lazy_container_addition!(
            container, PiecewiseLinearCostVariable, D; meta),
        link = lazy_container_addition!(
            container, PiecewiseLinearCostConstraint, D, String[], Int[];
            sparse = true, meta),
        sum = lazy_container_addition!(
            container, PiecewiseLinearCostNormalizationConstraint, D, String[], Int[];
            sparse = true, meta),
    )
    _add_point_steps!(
        container,
        D,
        name,
        data,
        _get_entry(container, U, D),
        _minimum_output(container, U, d),
        _weight_status(container, U, F, d),
        containers,
        base_name * name,
        _point_target(container, sense, curve, D),
        rate,
        convex,
    )
    return
end

# An expression can be nonzero when the device is off: its weights sum to the component status.
_weight_status(
    container::OptimizationContainer, ::Type{<:VariableType}, ::Type{F}, d,
) where {F} = get_on_status_row(container, F, d)
_weight_status(
    container::OptimizationContainer, ::Type{<:ExpressionType}, ::Type, d::D,
) where {D} = _component_status_row(
    get_component_statuses(container, D), get_name(d), get_time_steps(container))

# The loop over the steps of one device. It is a function barrier for the container types.
function _add_point_steps!(
    container::OptimizationContainer,
    ::Type{D},
    name::String,
    data::IS.PiecewiseLinearData,
    power,
    minimum_output,
    status::Vector,
    containers,
    base_name::String,
    target,
    rate::Float64,
    convex::Bool,
) where {D <: IS.InfrastructureSystemsComponent}
    model = get_jump_model(container)
    breakpoints = IS.get_x_coords(data)
    values = IS.get_y_coords(data)
    for t in get_time_steps(container)
        weights = _add_pwl_weights!(
            containers.weights, model, name, t, length(breakpoints), base_name)
        containers.link[name, t] = _add_link_row(
            model, minimum_output, power[name, t], status, t, weights, breakpoints)
        containers.sum[name, t] = JuMP.@constraint(model, sum(weights) == status[t])
        convex || add_pwl_sos2_constraint!(container, D, name, t, weights)
        # The cost or the energy input of the step: the value of each point times `rate`.
        weighted = JuMP.AffExpr(0.0)
        for i in eachindex(values)
            JuMP.add_to_expression!(weighted, values[i] * rate, weights[i])
        end
        _add_point_cost!(target, container, name, t, weighted)
    end
    return
end

_rebuild_with_value_curve(c::IS.CostCurve, vc) =
    IS.CostCurve(; value_curve = vc, power_units = IS.get_power_units(c))
_rebuild_with_value_curve(c::IS.EnergyInputCurve, vc) = IS.EnergyInputCurve(;
    value_curve = vc,
    power_units = IS.get_power_units(c),
    energy_input_units = IS.get_energy_input_units(c),
    energy_input_cost = IS.get_energy_input_cost(c),
    energy_input_cost_units = IS.get_energy_input_cost_units(c),
    energy_input_cost_time_series = IS.get_energy_input_cost_time_series(c),
    energy_input_type = IS.get_energy_input_type(c),
)

"""
    get_point_data(name::String, curve) -> IS.PiecewiseLinearData

The points of the value curve `curve` of the component `name`. An average rate curve gives
a warning that explains the conversion.
"""
get_point_data(::String, curve::IS.PiecewisePointCurve) = IS.get_function_data(curve)
get_point_data(::String, curve::IS.PiecewiseIncrementalCurve) =
    IS.get_function_data(IS.InputOutputCurve(curve))
function get_point_data(name::String, curve::IS.PiecewiseAverageCurve)
    data = IS.get_function_data(IS.InputOutputCurve(curve))
    points = join(("($(p.x), $(p.y))" for p in IS.get_points(data)), ", ")
    @warn(
        "The cost curve of $name gives average rates. The model uses a curve of points " *
        "in its place. The value at each breakpoint is the average rate times the power, " *
        "and a straight line joins the points: $points. Between two breakpoints the " *
        "average rate is not constant."
    )
    return data
end

function _add_curve!(
    ::AbstractDirectCostSense,
    curve::IS.ProductionVariableCostCurve,
    ::OptimizationContainer,
    ::Type,
    d,
    ::Type,
    ::Float64,
    ::Float64,
)
    throw(
        IS.ConflictingInputsError(
            "The cost curve of $(get_name(d)) has no cost form: \
            $(typeof(IS.get_value_curve(curve))). Linear, quadratic, points, piecewise \
            incremental rate and piecewise average rate curves have a cost form. A time \
            series has a cost form only for the price of an EnergyInputCurve or for the \
            blocks of an offer.",
        ),
    )
end

# Incremental and average rate curves of the cost itself are priced as their points.
function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::Union{
        IS.CostCurve{IS.PiecewiseIncrementalCurve},
        IS.CostCurve{IS.PiecewiseAverageCurve},
        IS.EnergyInputCurve{IS.PiecewiseIncrementalCurve},
        IS.EnergyInputCurve{IS.PiecewiseAverageCurve},
    },
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    multiplier::Float64,
) where {U, F}
    value_curve = IS.get_value_curve(curve)
    points = IS.InputOutputCurve(
        get_point_data(get_name(d), value_curve), IS.get_input_at_zero(value_curve))
    _add_curve!(
        sense, _rebuild_with_value_curve(curve, points), container, U, d, F, scale,
        multiplier)
    return
end
