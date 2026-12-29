# Add quadratic cost term to objective and expression
function _add_quadraticcurve_variable_term_to_model!(
    container::OptimizationContainer,
    ::Type{T},
    component::V,
    proportional_term_per_unit::Float64,
    quadratic_term_per_unit::Float64,
    time_period::Int,
    ::Type{E} = FuelCostExpression,
) where {T <: VariableType, V <: IS.InfrastructureSystemsComponent, E <: CostExpressions}
    dt = get_resolution_in_hours(container)
    name = get_name(component)
    var = get_variable(container, T, V)[name, time_period]

    if abs(quadratic_term_per_unit) >= eps()
        @debug "$name Quadratic Variable Cost" _group = LOG_GROUP_COST_FUNCTIONS name
        q_cost =
            (var .^ 2 * quadratic_term_per_unit + var * proportional_term_per_unit) * dt
        add_to_objective_invariant_expression!(container, q_cost)
        # add_cost_to_expression! handles ConstituentCostExpression -> ProductionCostExpression
        # propagation via _propagate_to_production_cost!.
        add_cost_to_expression!(
            container, E, q_cost, V, name, time_period)
    else
        add_cost_term_invariant!(
            container, var, proportional_term_per_unit * dt,
            E, V, name, time_period)
    end
    return
end

# `PowerAboveMinimumVariable` has no quadratic cost: the term would need
# `(P_min_t * on_t + p_t)^2`.
_check_quadratic_term(::Type{<:VariableType}, ::String, ::Float64) = nothing

function _check_quadratic_term(
    ::Type{PowerAboveMinimumVariable},
    name::String,
    quadratic_term::Float64,
)
    abs(quadratic_term) < eps() && return
    throw(
        IS.ConflictingInputsError(
            "Quadratic Cost Curves are not compatible with Compact formulations: \
            $name has a nonzero quadratic term.",
        ),
    )
end

# The terms are those of the device curve, which the monotonicity check reads. `multiplier`
# gives them the objective sign.
# Dispatch for vector proportional/quadratic terms
function _add_quadraticcurve_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    component::IS.InfrastructureSystemsComponent,
    proportional_term_per_unit::Vector{Float64},
    quadratic_term_per_unit::Vector{Float64},
    ::Type{E} = FuelCostExpression;
    multiplier::Float64 = 1.0,
) where {T <: VariableType, U <: AbstractDeviceFormulation, E <: CostExpressions}
    bounds = get_variable_cost_bounds(T, component, U)
    for t in get_time_steps(container)
        _check_quadratic_monotonicity(
            get_name(component),
            quadratic_term_per_unit[t],
            proportional_term_per_unit[t],
            bounds.min,
            bounds.max,
        )
        _add_quadraticcurve_variable_term_to_model!(
            container,
            T,
            component,
            multiplier * proportional_term_per_unit[t],
            multiplier * quadratic_term_per_unit[t],
            t,
            E,
        )
    end
    return
end

# Dispatch for scalar proportional/quadratic terms
function _add_quadraticcurve_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    component::IS.InfrastructureSystemsComponent,
    proportional_term_per_unit::Float64,
    quadratic_term_per_unit::Float64,
    ::Type{E} = FuelCostExpression;
    multiplier::Float64 = 1.0,
) where {T <: VariableType, U <: AbstractDeviceFormulation, E <: CostExpressions}
    bounds = get_variable_cost_bounds(T, component, U)
    _check_quadratic_monotonicity(get_name(component),
        quadratic_term_per_unit,
        proportional_term_per_unit,
        bounds.min,
        bounds.max,
    )
    for t in get_time_steps(container)
        _add_quadraticcurve_variable_term_to_model!(
            container,
            T,
            component,
            multiplier * proportional_term_per_unit,
            multiplier * quadratic_term_per_unit,
            t,
            E,
        )
    end
    return
end

function _check_quadratic_monotonicity(
    name::String,
    quad_term::Float64,
    linear_term::Float64,
    lb::Float64,
    ub::Float64,
)
    fp_lb = 2 * quad_term * lb + linear_term
    fp_ub = 2 * quad_term * ub + linear_term

    if fp_lb < 0 || fp_ub < 0
        @warn "Cost function for component $name is not monotonically increasing in the range [$lb, $ub]. \
               This can lead to unexpected outputs"
    end
    return
end

function _add_curve!(
    ::AbstractDirectCostSense,
    curve::IS.CostCurve{IS.QuadraticCurve},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    multiplier::Float64,
) where {U, F}
    data = IS.get_function_data(IS.get_value_curve(curve))
    _check_quadratic_term(U, get_name(d), IS.get_quadratic_term(data))
    proportional =
        get_proportional_cost_per_system_unit(IS.get_proportional_term(data), scale)
    _add_quadraticcurve_variable_cost!(
        container,
        U,
        F,
        d,
        proportional,
        get_quadratic_cost_per_system_unit(IS.get_quadratic_term(data), scale);
        multiplier = multiplier,
    )
    _add_below_minimum_cost!(
        container, U, d, F,
        proportional * multiplier * get_resolution_in_hours(container),
        FuelCostExpression)
    return
end

# A fuel curve has no `multiplier`: a fuel cost is never negative.
function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::IS.EnergyInputCurve{IS.QuadraticCurve},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    ::Float64,
) where {U, F}
    data = IS.get_function_data(IS.get_value_curve(curve))
    _check_quadratic_term(U, get_name(d), IS.get_quadratic_term(data))
    _add_input_at_zero_cost!(sense, curve, container, d, F)
    _check_time_varying_energy_input_cost(d, curve)
    # A time series price applies to the consumption expression, which holds both terms.
    if IS.is_time_series_backed(curve)
        add_linear_cost!(
            _ -> ParameterRate(FuelCostParameter, 1.0), container,
            FuelConsumptionExpression, [d], F, FuelCostExpression)
        return
    end
    price = IS.get_energy_input_cost(curve)
    proportional =
        get_proportional_cost_per_system_unit(IS.get_proportional_term(data), scale) *
        price
    cost_expression = energy_input_cost_expression(curve)
    _add_quadraticcurve_variable_cost!(
        container,
        U,
        F,
        d,
        proportional,
        get_quadratic_cost_per_system_unit(IS.get_quadratic_term(data), scale) * price,
        cost_expression,
    )
    _add_below_minimum_cost!(
        container, U, d, F, proportional * get_resolution_in_hours(container),
        cost_expression)
    return
end
