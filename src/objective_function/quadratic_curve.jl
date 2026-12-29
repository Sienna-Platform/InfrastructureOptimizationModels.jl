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

@doc raw"""
Adds to the cost function cost terms for sum of variables with common factor to be used for
cost expression for an [`OptimizationContainer`](@ref) model.

# Equation

``` gen_cost = dt*sign*(sum(variable.^2)*cost_data[1] + sum(variable)*cost_data[2]) ```

# LaTeX

`` cost = dt\times sign (sum_{i\in I} c_1 v_i^2 + sum_{i\in I} c_2 v_i ) ``

for quadratic factor large enough. If the first term of the quadratic objective is 0.0, adds a
linear cost term `sum(variable)*cost_data[2]`

# Arguments

* `container::`[`OptimizationContainer`](@ref) : the optimization container model built in `InfrastructureOptimizationModels`
* `var_key::`[`VariableKey`](@ref) : the variable name
* `component_name::String` : the `component_name` of the variable container
* `cost_component::`[`InfrastructureSystems.CostCurve`](@extref)`{`[`InfrastructureSystems.QuadraticCurve`](@extref)`}` : container for quadratic factors
"""
function add_variable_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    cost_function::IS.CostCurve{IS.QuadraticCurve},
    ::Type{U},
    units_scaling_multiplier::Float64,
) where {T <: VariableType, U <: AbstractDeviceFormulation}
    multiplier = objective_function_multiplier(T, U)
    value_curve = get_value_curve(cost_function)
    cost_component = get_function_data(value_curve)
    quadratic_term = get_quadratic_term(cost_component)
    proportional_term = get_proportional_term(cost_component)
    proportional_term_per_unit =
        get_proportional_cost_per_system_unit(proportional_term, units_scaling_multiplier)
    quadratic_term_per_unit =
        get_quadratic_cost_per_system_unit(quadratic_term, units_scaling_multiplier)
    _add_quadraticcurve_variable_cost!(
        container,
        T,
        U,
        component,
        proportional_term_per_unit,
        quadratic_term_per_unit;
        multiplier = multiplier,
    )
    return
end

function _add_fuel_quadratic_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    component::IS.InfrastructureSystemsComponent,
    proportional_fuel_curve::Float64,
    quadratic_fuel_curve::Float64,
    fuel_cost::Float64,
    ::Type{E} = FuelCostExpression,
) where {T <: VariableType, U <: AbstractDeviceFormulation, E <: CostExpressions}
    _add_quadraticcurve_variable_cost!(
        container,
        T,
        U,
        component,
        proportional_fuel_curve * fuel_cost,
        quadratic_fuel_curve * fuel_cost,
        E,
    )
end

function _add_fuel_quadratic_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{<:AbstractDeviceFormulation},
    component::IS.InfrastructureSystemsComponent,
    proportional_fuel_curve::Float64,
    quadratic_fuel_curve::Float64,
    fuel_cost::IS.TimeSeriesKey,
    ::Type{FuelCostExpression} = FuelCostExpression,
) where {T <: VariableType}
    _add_time_varying_fuel_variable_cost!(container, T, component, fuel_cost)
end

@doc raw"""
Adds to the cost function cost terms for sum of variables with common factor to be used for
cost expression for an [`OptimizationContainer`](@ref) model.

# Equation

``` gen_cost = dt*(sum(variable.^2)*cost_data[1]*fuel_cost + sum(variable)*cost_data[2]*fuel_cost) ```

# LaTeX

`` cost = dt\times  (sum_{i\in I} c_f c_1 v_i^2 + sum_{i\in I} c_f c_2 v_i ) ``

for quadratic factor large enough. If the first term of the quadratic objective is 0.0, adds a
linear cost term `sum(variable)*cost_data[2]`

# Arguments

* `container::`[`OptimizationContainer`](@ref) : the optimization container model built in `InfrastructureOptimizationModels`
* `var_key::`[`VariableKey`](@ref) : the variable name
* `component_name::String` : the `component_name` of the variable container
* `cost_component::InfrastructureSystems.EnergyInputCurve{`[`InfrastructureSystems.QuadraticCurve`](@extref)`}` : container for quadratic factors
"""
function add_variable_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    cost_function::IS.EnergyInputCurve{IS.QuadraticCurve},
    ::Type{U},
    units_scaling_multiplier::Float64,
) where {T <: VariableType, U <: AbstractDeviceFormulation}
    _check_time_varying_energy_input_cost(component, cost_function)
    value_curve = IS.get_value_curve(cost_function)
    cost_component = IS.get_function_data(value_curve)
    quadratic_term = IS.get_quadratic_term(cost_component)
    proportional_term = IS.get_proportional_term(cost_component)
    proportional_term_per_unit =
        get_proportional_cost_per_system_unit(proportional_term, units_scaling_multiplier)
    quadratic_term_per_unit =
        get_quadratic_cost_per_system_unit(quadratic_term, units_scaling_multiplier)
    # Exactly one of the EnergyInputCurve's fixed/time-series fuel cost fields is set.
    fuel_cost = if IS.is_time_series_backed(cost_function)
        IS.get_energy_input_cost_time_series(cost_function)
    else
        IS.get_energy_input_cost(cost_function)
    end
    # No objective_function_multiplier: there is no negative cost for fuel curves
    # (matches the linear fuel path).
    _add_fuel_quadratic_variable_cost!(
        container,
        T,
        U,
        component,
        proportional_term_per_unit,
        quadratic_term_per_unit,
        fuel_cost,
        energy_input_cost_expression(cost_function),
    )
    return
end
