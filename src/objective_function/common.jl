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
"""
    objective_function_multiplier(U, F)

The sign of the cost of the variable `U` in the formulation `F`. The caller passes this value
as `multiplier` to [`add_curve_cost!`](@ref).
"""
objective_function_multiplier(::Type{<:VariableType}, ::Type{<:AbstractDeviceFormulation}) =
    1.0

##################################################
################## Fuel Cost #####################
##################################################

"""
Parameter to define fuel cost time series
"""
struct FuelCostParameter <: ObjectiveFunctionParameter end

"""
The expression an `InfrastructureSystems.EnergyInputCurve` fills with the energy
its device takes in: [`FuelConsumptionExpression`](@ref) for `FUEL`,
[`HeatConsumptionExpression`](@ref) for `HEAT`.
"""
energy_input_consumption_expression(curve::IS.EnergyInputCurve) =
    _energy_input_consumption_expression(Val(IS.get_energy_input_type(curve)))
_energy_input_consumption_expression(::Val{IS.EnergyInputType.FUEL}) =
    FuelConsumptionExpression
_energy_input_consumption_expression(::Val{IS.EnergyInputType.HEAT}) =
    HeatConsumptionExpression

"""
The cost expression an `InfrastructureSystems.EnergyInputCurve` prices into:
[`FuelCostExpression`](@ref) for `FUEL`, [`HeatCostExpression`](@ref) for `HEAT`.
"""
energy_input_cost_expression(curve::IS.EnergyInputCurve) =
    _energy_input_cost_expression(Val(IS.get_energy_input_type(curve)))
_energy_input_cost_expression(::Val{IS.EnergyInputType.FUEL}) = FuelCostExpression
_energy_input_cost_expression(::Val{IS.EnergyInputType.HEAT}) = HeatCostExpression

# FuelCostParameter prices fuel only; a time series heat price has no parameter yet.
_check_time_varying_energy_input_cost(
    ::IS.InfrastructureSystemsComponent,
    ::IS.CostCurve,
) = nothing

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
