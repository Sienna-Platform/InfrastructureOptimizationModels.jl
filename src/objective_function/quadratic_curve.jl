# `PowerAboveMinimumVariable` has no quadratic cost: the term would need
# `(P_min_t * on_t + p_t)^2`. A zero term is a linear cost, with a warning.
_check_quadratic_term(::Type, ::String, function_data) = nothing

function _check_quadratic_term(
    ::Type{PowerAboveMinimumVariable},
    name::String,
    data::IS.QuadraticFunctionData,
)
    if abs(IS.get_quadratic_term(data)) < eps()
        @warn "The cost curve of $name is a QuadraticCurve with a zero quadratic term. The \
               compact formulation uses it as a linear curve. Use a LinearCurve for this unit." _id =
            Symbol(:zero_quadratic_term_, name) maxlog = 1
        return
    end
    throw(
        IS.ConflictingInputsError(
            "Quadratic Cost Curves are not compatible with Compact formulations: \
            $name has a nonzero quadratic term.",
        ),
    )
end

# A variable needs no temporary expression.
_add_square!(cost::JuMP.QuadExpr, rate::Float64, power::JuMP.VariableRef) =
    JuMP.add_to_expression!(cost, rate, power, power)
_add_square!(cost::JuMP.QuadExpr, rate::Float64, power::JuMP.AffExpr) =
    JuMP.add_to_expression!(cost, rate * power, power)

# The terms are those of the device curve, which the monotonicity check reads. `multiplier`
# gives them the objective sign. A zero quadratic term leaves a linear cost.
function _add_quadraticcurve_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    component::V,
    proportional_term_per_unit::Float64,
    quadratic_term_per_unit::Float64,
    ::Type{E} = FuelCostExpression;
    multiplier::Float64 = 1.0,
) where {
    T <: Union{VariableType, ExpressionType},
    U <: AbstractDeviceFormulation,
    V <: IS.InfrastructureSystemsComponent,
    E <: CostExpressions,
}
    name = get_name(component)
    bounds = get_variable_cost_bounds(container, T, component, U)
    _check_quadratic_monotonicity(
        name, quadratic_term_per_unit, proportional_term_per_unit, bounds.min, bounds.max)
    dt = get_resolution_in_hours(container)
    linear_rate = multiplier * proportional_term_per_unit * dt
    if abs(quadratic_term_per_unit) < eps()
        _add_output_rate!(linear_rate, container, T, component, U, E)
        return
    end
    quadratic_rate = multiplier * quadratic_term_per_unit * dt
    variable = _get_entry(container, T, V)
    for t in get_time_steps(container)
        power = variable[name, t]
        cost = JuMP.QuadExpr()
        _add_square!(cost, quadratic_rate, power)
        JuMP.add_to_expression!(cost, linear_rate, power)
        add_to_objective_invariant_expression!(container, cost)
        # Also propagates to `ProductionCostExpression`.
        add_cost_to_expression!(container, E, cost, V, name, t)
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

function _add_power_cost!(
    data::IS.QuadraticFunctionData,
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    price::Float64,
    ::Type{E},
) where {U, F, E}
    _add_quadraticcurve_variable_cost!(
        container,
        U,
        F,
        d,
        get_proportional_cost_per_system_unit(IS.get_proportional_term(data), scale),
        get_quadratic_cost_per_system_unit(IS.get_quadratic_term(data), scale),
        E;
        multiplier = price,
    )
    return
end
