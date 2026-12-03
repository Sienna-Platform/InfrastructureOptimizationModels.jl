"""
Adds to the cost function cost terms for sum of variables with common factor to be used for cost expression for optimization_container model.

# Arguments

  - container::OptimizationContainer : the optimization_container model built in InfrastructureOptimizationModels
  - var_key::VariableKey: The variable name
  - component_name::String: The component_name of the variable container
  - cost_component::IS.CostCurve{IS.LinearCurve} : container for cost to be associated with variable
"""
function add_variable_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    cost_function::IS.CostCurve{IS.LinearCurve},
    ::Type{U},
) where {T <: VariableType, U <: AbstractDeviceFormulation}
    value_curve = get_value_curve(cost_function)
    power_units = get_power_units(cost_function)
    proportional_term = get_proportional_term(get_function_data(value_curve))
    multiplier = objective_function_multiplier(T, U)
    add_proportional_cost_invariant!(
        container, T, component, proportional_term, power_units, multiplier,
        FuelCostExpression)
    return
end

function _add_fuel_linear_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    component::V,
    ::Float64, # already normalized in MMBTU/p.u.
    fuel_cost::IS.TimeSeriesKey,
) where {T <: VariableType, V <: IS.InfrastructureSystemsComponent}
    _add_time_varying_fuel_variable_cost!(container, T, component, fuel_cost)
    return
end

"""
Adds to the cost function cost terms for sum of variables with common factor to be used for cost expression for optimization_container model.

# Arguments

  - container::OptimizationContainer : the optimization_container model built in InfrastructureOptimizationModels
  - var_key::VariableKey: The variable name
  - component_name::String: The component_name of the variable container
  - cost_component::IS.EnergyInputCurve{IS.LinearCurve} : container for cost to be associated with variable
"""
function add_variable_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    cost_function::IS.EnergyInputCurve{IS.LinearCurve},
    ::Type{<:AbstractDeviceFormulation},
) where {T <: VariableType}
    _check_time_varying_energy_input_cost(component, cost_function)
    value_curve = IS.get_value_curve(cost_function)
    power_units = IS.get_power_units(cost_function)
    proportional_term = IS.get_proportional_term(IS.get_function_data(value_curve))
    # Multiplier is not necessary here. There is no negative cost for fuel curves.
    # Exactly one of the EnergyInputCurve's fixed/time-series fuel cost fields is set.
    if IS.is_time_series_backed(cost_function)
        # Time-varying fuel cost: normalize, then delegate to variant path
        base_power = get_model_base_power(container)
        device_base_power = get_base_power(component)
        fuel_curve_per_unit = get_proportional_cost_per_system_unit(
            proportional_term, power_units, base_power, device_base_power)
        _add_fuel_linear_variable_cost!(
            container, T, component, fuel_curve_per_unit,
            IS.get_energy_input_cost_time_series(cost_function))
    else
        add_proportional_cost_invariant!(
            container, T, component, proportional_term, power_units,
            IS.get_energy_input_cost(cost_function),
            energy_input_cost_expression(cost_function))
    end
    return
end
