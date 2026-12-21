#################################################################################
# Standard Variable Types
# Only types that IOM's own infrastructure code references belong here.
# Device-specific variable types are defined in PowerOperationsModels.jl.
#################################################################################

# Device Power Variables (used in objective_function/, rateofchange_constraints)
"""
Active power output variable for a device, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct ActivePowerVariable <: VariableType end

"""
Active power charging or consumption (input) variable for a device, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct ActivePowerInVariable <: VariableType end

"""
Active power discharging or generation (output) variable for a device, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct ActivePowerOutVariable <: VariableType end

"""
Active power output above minimum generation level for a committed device, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct PowerAboveMinimumVariable <: VariableType end

# Device Status Variables (used in range_constraint, objective_function/)
"""
Binary commitment (on/off) status variable for a device (dimensionless, `0` or `1`).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct OnVariable <: VariableType end

"""
Binary startup transition variable for a device (dimensionless, `0` or `1`).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct StartVariable <: VariableType end

"""
Binary shutdown transition variable for a device (dimensionless, `0` or `1`).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct StopVariable <: VariableType end

# A component's power and commitment are zero while it is inactive; its start and stop
# variables stay free so a component that goes inactive while running shuts down.
fixed_when_inactive(::Type{ActivePowerVariable}) = true
fixed_when_inactive(::Type{ActivePowerInVariable}) = true
fixed_when_inactive(::Type{ActivePowerOutVariable}) = true
fixed_when_inactive(::Type{PowerAboveMinimumVariable}) = true
fixed_when_inactive(::Type{OnVariable}) = true

# Reservation Variable (used in range_constraint for reserve bounds)
"""
Binary reservation status variable indicating whether a device is reserved for an operating
mode such as charging or discharging (dimensionless, `0` or `1`).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct ReservationVariable <: VariableType end

# ServiceRequirementVariable moved to POM — not needed by IOM objective formulations.

# Cost Variables (used in piecewise_linear)
"""
Lambda weight variables ``\\lambda_i \\in [0, 1]`` for the convex-combination PWL cost formulation.

Each breakpoint of an [`InfrastructureSystems.PiecewisePointCurve`](@extref) gets one lambda
variable per component per time step. The operating point and cost are expressed as weighted
averages of breakpoint values. Stored in the variables dictionary of an
[`OptimizationContainer`](@ref) as a sparse variable container.
"""
struct PiecewiseLinearCostVariable <: SparseVariableType end
should_write_resulting_value(::Type{PiecewiseLinearCostVariable}) = false

# Rate Constraint Slack Variables (used in rateofchange_constraints)
"""
Nonnegative upward ramp-rate constraint slack variable, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct RateofChangeConstraintSlackUp <: VariableType end

"""
Nonnegative downward ramp-rate constraint slack variable, in system per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct RateofChangeConstraintSlackDown <: VariableType end

# HVDC Variables (used in add_pwl_methods)
"""
DC bus voltage magnitude variable for HVDC network formulations, in per-unit (p.u.).
Stored in the variables dictionary of an [`OptimizationContainer`](@ref) under a [`VariableKey`](@ref).
"""
struct DCVoltage <: VariableType end

#################################################################################
# Standard Expression Types
# These are the base expression types for aggregating terms
#################################################################################

# Abstract types for expression hierarchies (used in IOM infrastructure code)
"""
Abstract supertype for system-wide or nodal balance [`ExpressionType`](@ref)s stored in an
[`OptimizationContainer`](@ref).
"""
abstract type SystemBalanceExpressions <: ExpressionType end

"""
Abstract supertype for lower-bound range-constraint [`ExpressionType`](@ref)s stored in an
[`OptimizationContainer`](@ref).
"""
abstract type RangeConstraintLBExpressions <: ExpressionType end

"""
Abstract supertype for upper-bound range-constraint [`ExpressionType`](@ref)s stored in an
[`OptimizationContainer`](@ref).
"""
abstract type RangeConstraintUBExpressions <: ExpressionType end

"""
Abstract supertype for objective cost [`ExpressionType`](@ref)s stored in an
[`OptimizationContainer`](@ref) as quadratic expressions (`JuMP.QuadExpr`).
"""
abstract type CostExpressions <: ExpressionType end

"""
Abstract supertype for post-contingency [`ExpressionType`](@ref)s stored in an
[`OptimizationContainer`](@ref).
"""
abstract type PostContingencyExpressions <: ExpressionType end

# Concrete expression types used in IOM code
"""
Aggregate production cost expression per device and time step, in natural currency units
(USD). Terms recorded in any [`ConstituentCostExpression`](@ref) subtype automatically
propagate into this expression. Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct ProductionCostExpression <: CostExpressions end

"""
Abstract supertype for constituent production cost [`ExpressionType`](@ref)s (fuel, startup,
shutdown, fixed, VOM, and heat costs), in natural currency units (USD). Terms added to a
subtype automatically propagate into [`ProductionCostExpression`](@ref). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
abstract type ConstituentCostExpression <: CostExpressions end

"""
Fuel cost expression per device and time step, in natural currency units (USD).
Automatically propagates into [`ProductionCostExpression`](@ref). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct FuelCostExpression <: ConstituentCostExpression end

"""
Startup cost expression per device and time step, in natural currency units (USD).
Automatically propagates into [`ProductionCostExpression`](@ref). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct StartUpCostExpression <: ConstituentCostExpression end

"""
Shutdown cost expression per device and time step, in natural currency units (USD).
Automatically propagates into [`ProductionCostExpression`](@ref). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct ShutDownCostExpression <: ConstituentCostExpression end

"""
Fixed (no-load or commitment) operating cost expression per device and time step, in natural
currency units (USD). Automatically propagates into [`ProductionCostExpression`](@ref).
Stored in an [`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a
`JuMP.QuadExpr`.
"""
struct FixedCostExpression <: ConstituentCostExpression end

"""
Variable operations and maintenance (VOM) cost expression per device and time step, in
natural currency units (USD). Automatically propagates into
[`ProductionCostExpression`](@ref). Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct VOMCostExpression <: ConstituentCostExpression end

"""
Curtailment cost expression per device and time step, in natural currency units (USD).
Unlike [`ConstituentCostExpression`](@ref) subtypes, curtailment costs do not propagate into
[`ProductionCostExpression`](@ref). Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct CurtailmentCostExpression <: CostExpressions end

"""
Heat input cost expression per device and time step (priced from a heat-based
[`InfrastructureSystems.EnergyInputCurve`](@extref)), in natural currency units (USD).
Automatically propagates into [`ProductionCostExpression`](@ref). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref) as a `JuMP.QuadExpr`.
"""
struct HeatCostExpression <: ConstituentCostExpression end

"""
Abstract supertype for energy input consumption [`ExpressionType`](@ref)s per device and
time step, populated from an [`InfrastructureSystems.EnergyInputCurve`](@extref) in the
natural energy input units of the curve. Stored in an [`OptimizationContainer`](@ref) under
an [`ExpressionKey`](@ref).
"""
abstract type EnergyInputConsumptionExpression <: ExpressionType end

"""
Fuel consumption expression per device and time step, populated from a fuel-based
[`InfrastructureSystems.EnergyInputCurve`](@extref) in the natural energy input units of the
curve. Stored in an [`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct FuelConsumptionExpression <: EnergyInputConsumptionExpression end

"""
Heat consumption expression per device and time step, populated from a heat-based
[`InfrastructureSystems.EnergyInputCurve`](@extref) in the natural energy input units of the
curve. Stored in an [`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct HeatConsumptionExpression <: EnergyInputConsumptionExpression end

"""
Lower-bound active power range expression aggregating device active power and downward
reserve or service contributions, in system per-unit (p.u.). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct ActivePowerRangeExpressionLB <: RangeConstraintLBExpressions end

"""
Upper-bound active power range expression aggregating device active power and upward
reserve or service contributions, in system per-unit (p.u.). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct ActivePowerRangeExpressionUB <: RangeConstraintUBExpressions end

# Concrete expression types defined here for POM (not used in IOM code directly,
# but IOM exports them and POM relies on getting them from IOM)
"""
System-wide, area-level, or nodal active power balance expression aggregating injections,
withdrawals, and branch flows, in system per-unit (p.u.). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct ActivePowerBalance <: SystemBalanceExpressions end

"""
Nodal reactive power balance expression aggregating reactive power injections, withdrawals,
and branch flows, in system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref)
under an [`ExpressionKey`](@ref).
"""
struct ReactivePowerBalance <: SystemBalanceExpressions end

"""
Upward emergency power response expression per area and time step (used in area balance and
AGC formulations), in system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref)
under an [`ExpressionKey`](@ref).
"""
struct EmergencyUp <: ExpressionType end

"""
Downward emergency power response expression per area and time step (used in area balance
and AGC formulations), in system per-unit (p.u.). Stored in an
[`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct EmergencyDown <: ExpressionType end

"""
Raw Area Control Error (ACE) expression per area and time step for AGC formulations, in
system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref).
"""
struct RawACE <: ExpressionType end

"""
Post-contingency active power flow on a monitored branch for each
`(outage, monitored branch, t)`, in system per-unit (p.u.). A zero entry means no
post-contingency limit applies at that step (the outage or the monitored branch is out of
service then), not a flow of zero. Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref).
"""
struct PostContingencyBranchFlow <: PostContingencyExpressions end

"""
Post-contingency active power generation expression per device, outage, and time step, in
system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref).
"""
struct PostContingencyActivePowerGeneration <: PostContingencyExpressions end

"""
Net active power injection expression (output minus input) for bidirectional devices, in
system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref) under an
[`ExpressionKey`](@ref).
"""
struct NetActivePower <: ExpressionType end

"""
Nodal DC current balance expression at DC buses for voltage-dispatch HVDC network
formulations, in system per-unit (p.u.). Stored in an [`OptimizationContainer`](@ref) under
an [`ExpressionKey`](@ref).
"""
struct DCCurrentBalance <: ExpressionType end

"""
HVDC power balance expression for HVDC links or converter formulations, in system per-unit
(p.u.). Stored in an [`OptimizationContainer`](@ref) under an [`ExpressionKey`](@ref).
"""
struct HVDCPowerBalance <: ExpressionType end

# Output writing configuration for expression types
should_write_resulting_value(::Type{<:CostExpressions}) = true
should_write_resulting_value(::Type{<:EnergyInputConsumptionExpression}) = true
should_write_resulting_value(::Type{RawACE}) = true
should_write_resulting_value(::Type{ActivePowerBalance}) = true
should_write_resulting_value(::Type{ReactivePowerBalance}) = true
should_write_resulting_value(::Type{DCCurrentBalance}) = true
should_write_resulting_value(::Type{PostContingencyBranchFlow}) = true

# CostExpressions container method (moved here from optimization_container.jl
# because it requires the cost expression types to be defined first). Covers
# ProductionCostExpression, ConstituentCostExpression subtypes, and
# CurtailmentCostExpression — all use a JuMP.QuadExpr container so quadratic
# fuel terms can be stored in the same expression.
function add_expression_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs...;
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: CostExpressions,
    U <: InfrastructureSystemsType,
}
    expr_container =
        _add_container!(container, T, U, JuMP.QuadExpr, sparse, axs...; meta = meta)
    remove_undef!(expr_container)
    return expr_container
end

#################################################################################
# Base Methods
#################################################################################

"""
    requires_initialization(formulation::AbstractDeviceFormulation)

Check whether a device formulation requires [`InitialCondition`](@ref) entries.
The default implementation returns `false`; override for formulations with inter-temporal
state variables.
"""
function requires_initialization(::AbstractDeviceFormulation)
    return false
end

"""
    add_to_expression!(
        container::OptimizationContainer,
        expression_type::Type{<:ExpressionType},
        variable_type::Type{<:VariableType},
        devices,
        model::DeviceModel,
        network_model::NetworkModel,
    )

Add contributions of `variable_type` (a [`VariableType`](@ref)) for `devices` to the
`expression_type` (an [`ExpressionType`](@ref)) stored in `container` (an
[`OptimizationContainer`](@ref)), given `model` (a [`DeviceModel`](@ref)) and
`network_model` (a [`NetworkModel`](@ref)).

This is a generic fallback that throws an error; downstream formulations should implement
specific methods.
"""
function add_to_expression!(
    container::OptimizationContainer,
    expression_type::Type{<:ExpressionType},
    variable_type::Type{<:VariableType},
    devices,
    model::DeviceModel,
    network_model::NetworkModel,
)
    error(
        "add_to_expression! not implemented for expression_type=$expression_type, variable_type=$variable_type, device_type=$(typeof(devices.values[1]))",
    )
end
