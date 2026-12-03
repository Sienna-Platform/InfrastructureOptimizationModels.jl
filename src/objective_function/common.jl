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
    S <: Union{CostExpressions, FuelConsumptionExpression},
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
        add_variable_cost_per_device!(container, U, d, V)
    end
    return
end

"""
Extension point: add the variable cost and the VOM cost of one device to the objective.
A downstream package reads the operation cost of the device and calls
`add_variable_cost_to_objective!` and `add_vom_cost_to_objective!`.
"""
function add_variable_cost_per_device!(
    ::OptimizationContainer,
    ::Type{U},
    ::C,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    error("add_variable_cost_per_device! is not implemented for $C, $U and $V")
end

##################################################
################## Fuel Cost #####################
##################################################

"""
Parameter to define fuel cost time series
"""
struct FuelCostParameter <: ObjectiveFunctionParameter end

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
