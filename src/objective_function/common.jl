# there's also a ReserveDemandCurve version in POM.
"""
Add a cost expression term to a cost-related expression container.
"""
function add_cost_to_expression!(
    container::OptimizationContainer,
    ::Type{S},
    cost_expression::JuMPOrFloat,
    ::Type{T},
    component_name::String,
    time_period::Int,
) where {
    S <: Union{CostExpressions, EnergyInputConsumptionExpression},
    T <: IS.InfrastructureSystemsComponent,
}
    if has_container_key(container, S, T)
        device_cost_expression = get_expression(container, S, T)
        JuMP.add_to_expression!(
            device_cost_expression[component_name, time_period],
            cost_expression,
        )
    end
    _propagate_to_production_cost!(
        container, S, T, component_name, time_period, cost_expression)
    return
end

# TODO export this.
# set to -1.0 for loads in POM
objective_function_multiplier(::Type{<:VariableType}, ::Type{<:AbstractDeviceFormulation}) =
    1.0

##################################
#### ActivePowerVariable Cost ####
##################################

function add_variable_cost!(
    container::OptimizationContainer,
    ::Type{U},
    devices::Union{Vector{T}, IS.FlattenIteratorWrapper{T}},
    ::Type{V},
) where {
    T <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    for d in devices
        op_cost_data = get_operation_cost(d)
        add_variable_cost_to_objective!(container, U, d, op_cost_data, V)
        add_vom_cost_to_objective!(container, U, d, op_cost_data, V)
    end
    return
end

##################################
########## VOM Cost ##############
##################################

# called in value_curve_cost.jl and above in ActivePowerVariable cost.
function add_vom_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::C,
    op_cost::IS.DeviceParameter,
    ::Type{U},
) where {
    T <: VariableType,
    U <: AbstractDeviceFormulation,
    C <: IS.InfrastructureSystemsComponent,
}
    variable_cost_data = variable_cost(op_cost, T, C, U)
    power_units = IS.get_power_units(variable_cost_data)
    cost_term = IS.get_proportional_term(IS.get_vom_cost(variable_cost_data))
    add_proportional_cost_invariant!(
        container, T, component, cost_term, power_units, 1.0, VOMCostExpression)
    return
end

# FIXME move, thin wrapper around add_variable_cost_to_objective!.

function add_variable_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::C,
    op_cost::IS.DeviceParameter,
    ::Type{U},
) where {
    T <: VariableType,
    U <: AbstractDeviceFormulation,
    C <: IS.InfrastructureSystemsComponent,
}
    variable_cost_data = variable_cost(op_cost, T, C, U)
    add_variable_cost_to_objective!(container, T, component, variable_cost_data, U)
    return
end

##################################################
################## Fuel Cost #####################
##################################################

"""
Parameter to define fuel cost time series
"""
struct FuelCostParameter <: ObjectiveFunctionParameter end

"""
The expression an `IS.EnergyInputCurve` fills with the energy its device takes in:
`FuelConsumptionExpression` for `FUEL`, `HeatConsumptionExpression` for `HEAT`.
"""
energy_input_consumption_expression(curve::IS.EnergyInputCurve) =
    _energy_input_consumption_expression(Val(IS.get_energy_input_type(curve)))
_energy_input_consumption_expression(::Val{IS.EnergyInputType.FUEL}) =
    FuelConsumptionExpression
_energy_input_consumption_expression(::Val{IS.EnergyInputType.HEAT}) =
    HeatConsumptionExpression

"""
The cost expression an `IS.EnergyInputCurve` prices into: `FuelCostExpression` for `FUEL`,
`HeatCostExpression` for `HEAT`.
"""
energy_input_cost_expression(curve::IS.EnergyInputCurve) =
    _energy_input_cost_expression(Val(IS.get_energy_input_type(curve)))
_energy_input_cost_expression(::Val{IS.EnergyInputType.FUEL}) = FuelCostExpression
_energy_input_cost_expression(::Val{IS.EnergyInputType.HEAT}) = HeatCostExpression

# FuelCostParameter prices fuel only; a time series heat price has no parameter yet.
function _check_time_varying_energy_input_cost(
    component::IS.InfrastructureSystemsComponent,
    cost_function::IS.EnergyInputCurve,
)
    if IS.is_time_series_backed(cost_function) &&
       IS.get_energy_input_type(cost_function) != IS.EnergyInputType.FUEL
        throw(
            ArgumentError(
                "$(nameof(typeof(component))) $(get_name(component)) has a time series " *
                "energy_input_cost on an EnergyInputCurve with energy_input_type " *
                "$(IS.get_energy_input_type(cost_function)); only FUEL inputs take a time " *
                "series price. Use a fixed energy_input_cost.",
            ),
        )
    end
    return
end

# used in quadratic_curve and piecewise_linear objective functions.
function _add_time_varying_fuel_variable_cost!(
    container::OptimizationContainer,
    ::Type{T},
    component::V,
    ::IS.TimeSeriesKey,
) where {T <: VariableType, V <: IS.InfrastructureSystemsComponent}
    expression = get_expression(container, FuelConsumptionExpression, V)
    name = get_name(component)
    for t in get_time_steps(container)
        add_cost_term_variant!(
            container,
            expression[name, t],
            FuelCostParameter,
            FuelCostExpression,
            V,
            name,
            t,
        )
    end
    return
end

# Used for dispatch (on/off decision) for devices where operation_cost::Union{MarketBidCost, FooCost}
# currently: ThermalGen, ControllableLoad subtypes.

# FIXME only called in POM, device specific code.
function _onvar_cost(::IS.CostCurve{IS.PiecewisePointCurve})
    # OnVariableCost is included in the Point itself for PiecewisePointCurve
    return 0.0
end

function _onvar_cost(
    cost_function::Union{IS.CostCurve{IS.LinearCurve}, IS.CostCurve{IS.QuadraticCurve}},
)
    value_curve = IS.get_value_curve(cost_function)
    cost_component = IS.get_function_data(value_curve)
    # Cost at zero output (y-intercept), always in \$/h.
    constant_term = IS.get_constant_term(cost_component)
    return constant_term
end

function _onvar_cost(::IS.CostCurve{IS.PiecewiseIncrementalCurve})
    # Input at min is used to transform to InputOutputCurve
    return 0.0
end

function _onvar_cost(
    ::OptimizationContainer,
    cost_function::IS.CostCurve{T},
    ::IS.InfrastructureSystemsComponent,
    ::Int,
) where {T <: IS.ValueCurve}
    return _onvar_cost(cost_function)
end
