#################################################################################
# Piecewise Linear Cost Types
# Abstract types and the interface for piecewise linear cost curves.
# A concrete package defines one cost sense per curve role and implements the
# interface functions for it.
#################################################################################

"""
Abstract type for the sense of a piecewise linear cost curve. A concrete sense selects the
parameter, variable and constraint types and the sign of the objective term.
"""
abstract type AbstractPiecewiseLinearCostSense end

#################################################################################
# Parameter types
#################################################################################

"Parameters to define the cost at the minimum available power"
abstract type AbstractCostAtMinParameter <: ObjectiveFunctionParameter end

"Parameters to define the slopes of a piecewise linear cost function"
abstract type AbstractPiecewiseLinearSlopeParameter <: ObjectiveFunctionParameter end

# ObjectiveFunctionParameter (not TimeSeriesParameter) so storage is Float64, matching the
# slope twin and every reader; under TimeSeriesParameter recurrent builds stored VariableRefs.
"Parameters to define the breakpoints of a piecewise linear function"
abstract type AbstractPiecewiseLinearBreakpointParameter <: ObjectiveFunctionParameter end

#################################################################################
# Variable and constraint types
#################################################################################

"Abstract type for piecewise linear block variables"
abstract type AbstractPiecewiseLinearBlockVariable <: SparseVariableType end

"Abstract type for piecewise linear block constraints"
abstract type AbstractPiecewiseLinearBlockConstraint <: ConstraintType end

"Abstract type for piecewise linear block width constraints"
abstract type AbstractPiecewiseLinearBlockWidthConstraint <: ConstraintType end

#################################################################################
# Interface
#################################################################################

"""
    get_slope_parameter(sense::AbstractPiecewiseLinearCostSense)

Return the [`AbstractPiecewiseLinearSlopeParameter`](@ref) type for `sense`.
"""
function get_slope_parameter end

"""
    get_breakpoint_parameter(sense::AbstractPiecewiseLinearCostSense)

Return the [`AbstractPiecewiseLinearBreakpointParameter`](@ref) type for `sense`.
"""
function get_breakpoint_parameter end

"""
    get_block_variable(sense::AbstractPiecewiseLinearCostSense)

Return the [`AbstractPiecewiseLinearBlockVariable`](@ref) type for `sense`.
"""
function get_block_variable end

"""
    get_block_constraint(sense::AbstractPiecewiseLinearCostSense)

Return the [`AbstractPiecewiseLinearBlockConstraint`](@ref) type for `sense`.
"""
function get_block_constraint end

"""
    get_block_width_constraint(::Type{<:AbstractPiecewiseLinearBlockConstraint})

Return the [`AbstractPiecewiseLinearBlockWidthConstraint`](@ref) type that pairs with a
block constraint type.
"""
function get_block_width_constraint end

"""
    get_objective_sign(sense::AbstractPiecewiseLinearCostSense)

Return `OBJECTIVE_FUNCTION_POSITIVE` or `OBJECTIVE_FUNCTION_NEGATIVE`. The cost term of
`sense` enters the objective with this sign.
"""
function get_objective_sign end

"""
    get_pwl_cost_curve(sense::AbstractPiecewiseLinearCostSense, component)

Return the `IS.CostCurve` of `component` that `sense` reads.
"""
function get_pwl_cost_curve end

"""
    get_pwl_block_key(sense, name::String, k::Int, t::Int)

Return the key of block `k` of component `name` at time step `t` in the block containers.
"""
get_pwl_block_key(::AbstractPiecewiseLinearCostSense, name::String, k::Int, t::Int) =
    (name, k, t)

"""
    get_pwl_link_key(sense, name::String, t::Int)

Return the key of the linking constraint of component `name` at time step `t`.
"""
get_pwl_link_key(::AbstractPiecewiseLinearCostSense, name::String, t::Int) = (name, t)

"""
    validate_pwl_breakpoints(sense, container, component, ::Type{V}, ::Type{F}, breakpoints, t)

Interface function that the driver calls at each time step `t` with the breakpoints on the
system base. A domain package implements it for its component types. When
[`has_pwl_offset`](@ref) is false, the method gets the anchor point of `component` from
[`get_pwl_anchor_point`](@ref), calls [`validate_pwl_breakpoints_data`](@ref), and throws
when the result is false.
"""
function validate_pwl_breakpoints end

"""
    validate_pwl_breakpoints_data(breakpoints, anchor_point) -> Bool

Return true when the first breakpoint is at `anchor_point`. The anchor point is the value at
which the curve must start because the linking row cannot carry a different start.
"""
validate_pwl_breakpoints_data(breakpoints::Vector{Float64}, anchor_point::Float64) =
    iszero(first(breakpoints) - anchor_point)

"""
    add_pwl_term_to_objective!(sense, container, ::Type{C}, name, t, cost_expr, variant)

Hook that adds `cost_expr` to the production cost expression and to the objective. A true
`variant` selects the variant objective and a false `variant` selects the invariant objective.
"""
function add_pwl_term_to_objective!(
    ::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    t::Int,
    cost_expr::JuMP.AffExpr,
    variant::Bool,
) where {C <: IS.InfrastructureSystemsComponent}
    if variant
        add_variant_cost_to_expression!(
            container, ProductionCostExpression, cost_expr, C, name, t)
        add_to_objective_variant_expression!(container, cost_expr)
    else
        add_cost_to_expression!(container, ProductionCostExpression, cost_expr, C, name, t)
        add_to_objective_invariant_expression!(container, cost_expr)
    end
    return
end
