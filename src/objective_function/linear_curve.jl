function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::IS.CostCurve{<:Union{IS.LinearCurve, IS.QuadraticCurve}},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    multiplier::Float64,
) where {U, F}
    data = IS.get_function_data(IS.get_value_curve(curve))
    _check_quadratic_term(U, get_name(d), data)
    _add_power_cost!(
        data, container, U, d, F, scale, multiplier, get_curve_cost_expression(sense))
    return
end

# A fuel curve has no `multiplier`: a fuel cost is never negative.
function _add_curve!(
    sense::AbstractDirectCostSense,
    curve::IS.EnergyInputCurve{<:Union{IS.LinearCurve, IS.QuadraticCurve}},
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    ::Float64,
) where {U, F}
    data = IS.get_function_data(IS.get_value_curve(curve))
    _check_quadratic_term(U, get_name(d), data)
    _add_input_at_zero_cost!(sense, curve, container, d, F)
    _check_time_varying_energy_input_cost(d, curve)
    # A time series price applies to the consumption expression, which holds all terms.
    # Exactly one of the fixed and the time series fuel cost fields is set.
    if IS.is_time_series_backed(curve)
        add_linear_cost!(
            _ -> ParameterRate(FuelCostParameter, 1.0), container,
            FuelConsumptionExpression, [d], F, FuelCostExpression)
        return
    end
    _add_power_cost!(
        data, container, U, d, F, scale, IS.get_energy_input_cost(curve),
        energy_input_cost_expression(curve))
    return
end

function _add_power_cost!(
    data::IS.LinearFunctionData,
    container::OptimizationContainer,
    ::Type{U},
    d,
    ::Type{F},
    scale::Float64,
    price::Float64,
    ::Type{E},
) where {U, F, E}
    rate =
        get_proportional_cost_per_system_unit(IS.get_proportional_term(data), scale) *
        price * get_resolution_in_hours(container)
    _add_output_rate!(rate, container, U, d, F, E)
    return
end
