function _add_curve!(
    ::AbstractDirectCostSense,
    curve::IS.CostCurve{IS.LinearCurve},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    multiplier::Float64,
) where {U, F}
    term = IS.get_proportional_term(IS.get_function_data(IS.get_value_curve(curve)))
    rate =
        get_proportional_cost_per_system_unit(term, scale) * multiplier *
        get_resolution_in_hours(container)
    _add_output_rate!(rate, container, U, d, F, FuelCostExpression)
    return
end

# A fuel curve has no `multiplier`: a fuel cost is never negative.
function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::IS.EnergyInputCurve{IS.LinearCurve},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    ::Float64,
) where {U, F}
    _add_input_at_zero_cost!(sense, curve, container, d, F)
    _check_time_varying_energy_input_cost(d, curve)
    # Exactly one of the fixed and the time series fuel cost fields is set.
    if IS.is_time_series_backed(curve)
        add_linear_cost!(
            _ -> ParameterRate(FuelCostParameter, 1.0), container,
            FuelConsumptionExpression, [d], F, FuelCostExpression)
        return
    end
    term = IS.get_proportional_term(IS.get_function_data(IS.get_value_curve(curve)))
    rate =
        get_proportional_cost_per_system_unit(term, scale) *
        IS.get_energy_input_cost(curve) * get_resolution_in_hours(container)
    _add_output_rate!(rate, container, U, d, F, energy_input_cost_expression(curve))
    return
end
