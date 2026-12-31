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
keys must use the service method of [`add_curve_cost!`](@ref).
"""
get_pwl_block_key(::AbstractPiecewiseLinearCostSense, name::String, k::Int, t::Int) =
    (name, k, t)

"""
    get_pwl_link_key(sense, name::String, t::Int)

Return the key of the linking constraint of component `name` at time step `t`.
[`add_pwl_cost_term!`](@ref) requires the default key `(name, t)`. A sense with other keys
must use the service method of [`add_curve_cost!`](@ref).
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
measured from, for each time step, on the system base. `V` is the priced variable or
expression type.
It is zero by default. For [`PowerAboveMinimumVariable`](@ref) it is the minimum power of each time
step, and a library must add the method.
"""
function get_pwl_anchor_points(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{V},
) where {V <: Union{VariableType, ExpressionType}}
    return _default_anchor_points(container, component, V)
end

# A second public method would be ambiguous with a library method on all variables.
_default_anchor_points(
    container::OptimizationContainer,
    ::IS.InfrastructureSystemsComponent,
    ::Type,
) = zeros(length(get_time_steps(container)))

function _default_anchor_points(
    ::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{V},
) where {V <: PowerAboveMinimumVariable}
    error(
        "`get_pwl_anchor_points` not implemented for component $(typeof(component)), \
        variable $V. Implement it in the downstream package (e.g. POM).",
    )
end

"""
How the link row of a curve of blocks holds the start of the curve. See
[`pwl_offset_kind`](@ref).
"""
abstract type PWLOffsetKind end
"The link row has no offset: the curve starts at the anchor point."
struct NoPWLOffset <: PWLOffsetKind end
"The offset is the first breakpoint. An `OnStatusParameter` can switch it off."
struct ConstantPWLOffset <: PWLOffsetKind end
"The offset is the first breakpoint times the `OnVariable`."
struct OnVariablePWLOffset <: PWLOffsetKind end

"""
    pwl_offset_kind(::Type{C}, ::Type{V}, ::Type{F}) -> PWLOffsetKind

Extension point: the offset of the link row for the component type `C`, the priced variable
or expression `V` and the formulation `F`. It is [`NoPWLOffset`](@ref) if a library does not add a method.
"""
pwl_offset_kind(::Type, ::Type, ::Type) = NoPWLOffset()

"""
    has_pwl_offset(::Type{C}, ::Type{V}, ::Type{F}) -> Bool

True when the link row carries the start of the curve as an offset. When it is false, the
curve must start at the anchor point of each time step; see
[`get_pwl_anchor_points`](@ref).
"""
function has_pwl_offset(
    ::Type{C},
    ::Type{V},
    ::Type{F},
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: Union{VariableType, ExpressionType},
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    return _has_pwl_offset(pwl_offset_kind(C, V, F))
end

_has_pwl_offset(::PWLOffsetKind) = true
_has_pwl_offset(::NoPWLOffset) = false

"""
    get_pwl_offset_multipliers(container, component, ::Type{V}, ::Type{F}) -> Vector

Multiplier of the offset of the link row, for each time step: the `OnVariable` of the
component, its `OnStatusParameter`, ones for a constant offset, or zeros for a row with no
offset. A constant multiplier is zero at the steps where the component is inactive. The
`OnVariable` is fixed to zero there. The build and the offset update read it, so they cannot
disagree.
"""
function get_pwl_offset_multipliers(
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: Union{VariableType, ExpressionType},
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    kind = pwl_offset_kind(C, V, F)
    multipliers = _kind_multipliers(kind, container, component)
    return _apply_component_statuses(
        multipliers,
        _offset_statuses(kind, multipliers, container, C),
        get_name(component),
        get_time_steps(container),
    )
end

# The `OnVariable` is fixed to zero while its component is inactive, so it needs no status.
_offset_statuses(
    ::PWLOffsetKind, ::Vector, container::OptimizationContainer, ::Type{C},
) where {C} = get_component_statuses(container, C)
_offset_statuses(
    ::OnVariablePWLOffset, ::Vector{JuMP.VariableRef}, ::OptimizationContainer, ::Type,
) = AllComponentsActive()

_apply_component_statuses(
    multipliers::Vector,
    ::AllComponentsActive,
    ::String,
    ::UnitRange{Int},
) = multipliers

function _apply_component_statuses(
    multipliers::Vector,
    statuses::ComponentStatusArray,
    name::String,
    time_steps::UnitRange{Int},
)
    return [
        get_component_status(statuses, name, t) * multipliers[i] for
        (i, t) in enumerate(time_steps)
    ]
end

function _kind_multipliers(
    ::NoPWLOffset,
    container::OptimizationContainer,
    ::IS.InfrastructureSystemsComponent,
)
    return zeros(length(get_time_steps(container)))
end

function _kind_multipliers(
    ::ConstantPWLOffset,
    container::OptimizationContainer,
    component::C,
) where {C <: IS.InfrastructureSystemsComponent}
    time_steps = get_time_steps(container)
    # An OnStatusParameter (for example from a feedforward) can switch the component off. A
    # component that is not in its axis is always on.
    if !has_container_key(container, OnStatusParameter, C)
        return ones(length(time_steps))
    end
    return _pwl_offset_multipliers(
        get_parameter_array(container, OnStatusParameter, C),
        get_name(component),
        time_steps,
    )
end

function _kind_multipliers(
    ::OnVariablePWLOffset,
    container::OptimizationContainer,
    component::C,
) where {C <: IS.InfrastructureSystemsComponent}
    # A component that is not in the axis of the OnVariable is always on.
    return _pwl_offset_multipliers(
        get_variable(container, OnVariable, C),
        get_name(component),
        get_time_steps(container),
    )
end

# Function barrier: the container gives `status` with an abstract type.
function _pwl_offset_multipliers(
    status::DenseAxisArray{M, 2},
    name::String,
    time_steps::UnitRange{Int},
) where {M <: JuMPOrFloat}
    if !(name in axes(status, 1))
        return ones(length(time_steps))
    end
    multipliers = Vector{M}(undef, length(time_steps))
    for (i, t) in enumerate(time_steps)
        multipliers[i] = status[name, t]
    end
    return multipliers
end

"""
    get_cost_expressions(sense::AbstractPiecewiseLinearCostSense) -> Tuple

The cost expressions that take the cost of a curve of blocks. It is
`(ProductionCostExpression,)` if a library does not add a method.
"""
get_cost_expressions(::AbstractPiecewiseLinearCostSense) = (ProductionCostExpression,)
