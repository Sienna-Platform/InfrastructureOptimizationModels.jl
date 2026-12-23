#################################################################################
# Piecewise Linear Cost Types
# Abstract types and the interface for piecewise linear cost curves.
# A concrete package defines one cost sense for each curve role, for example a supply
# offer, a demand bid, or a plain cost curve, and implements the interface functions for it.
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
should_write_resulting_value(::Type{<:AbstractPiecewiseLinearBlockVariable}) = false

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
    get_pwl_block_key(sense, name::String, k::Int, t::Int)

Return the key of block `k` of component `name` at time step `t` in the block containers.
[`add_pwl_cost_term!`](@ref) requires the default key `(name, k, t)`. A sense with other
keys must call [`add_pwl_cost_step!`](@ref) with containers that it allocates.
"""
get_pwl_block_key(::AbstractPiecewiseLinearCostSense, name::String, k::Int, t::Int) =
    (name, k, t)

"""
    get_pwl_link_key(sense, name::String, t::Int)

Return the key of the linking constraint of component `name` at time step `t`.
[`add_pwl_cost_term!`](@ref) requires the default key `(name, t)`. A sense with other keys
must call [`add_pwl_cost_step!`](@ref) with containers that it allocates.
"""
get_pwl_link_key(::AbstractPiecewiseLinearCostSense, name::String, t::Int) = (name, t)

"""
    validate_pwl_breakpoints_data(breakpoints, anchor_point) -> Bool

Return true when the first breakpoint is at `anchor_point`, within `PWL_START_TOLERANCE`.
The anchor point is the value at which the curve must start because the linking row cannot
carry a different start.
"""
validate_pwl_breakpoints_data(breakpoints::Vector{Float64}, anchor_point::Float64) =
    isapprox(first(breakpoints), anchor_point; atol = PWL_START_TOLERANCE)

"""
    get_pwl_anchor_points(container, component, ::Type{V}) -> Vector{Float64}

Extension point: the power that the first breakpoint of the curve of `component` is
measured from, for each time step, on the system base. `V` is the priced variable type.
For [`PowerAboveMinimumVariable`](@ref) it is the minimum power of each time step.
"""
function get_pwl_anchor_points(
    ::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{V},
) where {V <: VariableType}
    error(
        "`get_pwl_anchor_points` not implemented for component $(typeof(component)), \
        variable $V. Implement it in the downstream package (e.g. POM).",
    )
end

"""
    get_pwl_offset_multipliers(container, component, ::Type{V}, ::Type{F}) -> Vector

Extension point: the multiplier of the offset of the linking row of `component`, for each
time step. A multiplier is a `Float64` or a `JuMP.VariableRef`. A zero multiplier gives a
row with no offset at that time step.
"""
function get_pwl_offset_multipliers(
    ::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{V},
    ::Type{F},
) where {
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    error(
        "`get_pwl_offset_multipliers` not implemented for component $(typeof(component)), \
        variable $V, formulation $F. Implement it in the downstream package (e.g. POM).",
    )
end

"""
    has_pwl_offset(::Type{C}, ::Type{V}, ::Type{F}) -> Bool

Extension point: true when the linking row carries the start of the curve as an offset.
When it is false, the curve must start at the anchor point of each time step; see
[`get_pwl_anchor_points`](@ref).
"""
function has_pwl_offset(
    ::Type{C},
    ::Type{V},
    ::Type{F},
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    error(
        "`has_pwl_offset` not implemented for component $C, variable $V, formulation $F. \
        Implement it in the downstream package (e.g. POM).",
    )
end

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
