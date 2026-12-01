##################################################
# PWL Delta (Block) Formulation
#
# Pure objective function formulation for the delta (block) PWL method.
# Variables δ_k >= 0 with block width bounds,
# P = Σ δ_k + offset, objective = Σ δ_k * slope_k.
#
# ValueCurve-specific mapping (ValueCurve → slopes/breakpoints)
# stays in value_curve_cost.jl.
#
# Data type relationship:
#   IS.PiecewiseStepData  →  this formulation (slopes already stored per segment)
#   IS.PiecewiseIncrementalCurve  →  this formulation
#   IS.PiecewiseAverageCurve      =  AverageRateCurve{PiecewiseStepData}  →  this formulation
#
# The segment-width upper bounds (δ_k ≤ P_{k+1} - P_k) naturally enforce ordering
# without SOS2, so non-convex (declining slope) curves remain LP-feasible.
# Contrast with the lambda formulation (objective_function_pwl_lambda.jl) which
# operates on IS.PiecewiseLinearData (point values) and requires SOS2 for non-convex curves.
##################################################

##################################################
############## PWL Delta Variables ###############
##################################################

_pwl_key_label(key::Tuple{String, Int, Int}) = "$(key[1]), pwl_$(key[2]), $(key[3])"
_pwl_key_label(key::Tuple) = join(key, ", ")

"""
Create PWL delta variables for a component at a given time period.

Creates `n_points` variables with specified bounds. The method with a leading `sense`
keys each variable with `get_pwl_block_key(sense, name, k, t)`. The method without it
keys each variable `(name, k, t)`.

# Arguments
- `sense`: the piecewise linear cost sense that selects the keys
- `container`: the optimization container
- `V`: variable type for the delta variables (caller provides)
- `C`: component type
- `name`: component name
- `t`: time period
- `n_points`: number of PWL points (= number of delta variables)
- `upper_bound`: upper bound for variables (default 1.0; use `Inf` for the block
   formulation where segment capacity is enforced by constraints instead)

# Returns
Vector of the created JuMP variables.
"""
function add_pwl_variables_delta!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{V},
    ::Type{C},
    name::String,
    t::Int,
    n_points::Int;
    upper_bound::Float64 = 1.0,
) where {V <: SparseVariableType, C <: IS.InfrastructureSystemsComponent}
    var_container = lazy_container_addition!(container, V, C)
    pwl_vars = Vector{JuMP.VariableRef}(undef, n_points)
    jump_model = get_jump_model(container)
    for i in 1:n_points
        key = get_pwl_block_key(sense, name, i, t)
        base_name = "$(V)_$(C)_{$(_pwl_key_label(key))}"
        if isfinite(upper_bound)
            pwl_vars[i] =
                var_container[key] = JuMP.@variable(
                    jump_model,
                    base_name = base_name,
                    lower_bound = 0.0,
                    upper_bound = upper_bound,
                )
        else
            pwl_vars[i] =
                var_container[key] = JuMP.@variable(
                    jump_model,
                    base_name = base_name,
                    lower_bound = 0.0,
                )
        end
    end
    return pwl_vars
end

function add_pwl_variables_delta!(
    container::OptimizationContainer,
    ::Type{V},
    ::Type{C},
    name::String,
    t::Int,
    n_points::Int;
    upper_bound::Float64 = 1.0,
) where {V <: SparseVariableType, C <: IS.InfrastructureSystemsComponent}
    return add_pwl_variables_delta!(
        DefaultPiecewiseLinearSense(),
        container,
        V,
        C,
        name,
        t,
        n_points;
        upper_bound = upper_bound,
    )
end

##################################################
############## PWL Delta Expressions #############
##################################################

"""
Compute PWL objective expression from delta variables and slopes.

Returns the objective expression without adding it to the objective (caller decides
whether to use invariant or variant).

    objective_term = Σ δ[i] * slope[i] * multiplier

# Arguments
- `pwl_vars`: vector of PWL delta variables
- `slopes`: vector of slope values (rate per segment, already normalized)
- `multiplier`: additional multiplier (e.g., dt for time resolution)

# Returns
JuMP affine expression representing the objective function term.
"""
function get_pwl_cost_expression_delta(
    pwl_vars::AbstractVector{JuMP.VariableRef},
    slopes::AbstractVector{Float64},
    multiplier::Float64,
)
    @assert length(pwl_vars) == length(slopes)
    cost = JuMP.AffExpr(0.0)
    for (i, slope) in enumerate(slopes)
        JuMP.add_to_expression!(cost, slope * multiplier, pwl_vars[i])
    end
    return cost
end

##################################################
############## PWL Block Constraints #############
##################################################

"""
Add block PWL constraints: linking constraint and per-block upper bounds.

    power_var == Σ δ[k] + min_power_offset
    δ[k] <= breakpoints[k+1] - breakpoints[k]   for each k

# Arguments
- `sense`: the piecewise linear cost sense. `get_pwl_link_key` gives the key of the
   linking row and `get_pwl_block_key` gives the key of each width row.
- `jump_model`: the JuMP model
- `con_container`: constraint container to store the linking constraint
- `width_container`: sparse constraint container to store each per-block width row
- `name`: component name
- `t`: time period
- `power_var`: the power variable being linked
- `pwl_vars`: vector of delta variables (length = n_blocks)
- `breakpoints`: vector of breakpoint values (length = n_blocks + 1)
- `min_power_offset`: offset for minimum generation power (default 0.0)
"""
function add_pwl_block_constraints!(
    sense::AbstractPiecewiseLinearCostSense,
    jump_model::JuMP.Model,
    con_container,
    width_container,
    name::String,
    t::Int,
    power_var::JuMPOrFloat,
    pwl_vars::Vector{JuMP.VariableRef},
    breakpoints::Vector{<:JuMPOrFloat},
    min_power_offset::JuMPOrFloat = 0.0,
)
    @assert length(pwl_vars) == length(breakpoints) - 1
    sum_pwl = sum(pwl_vars) + min_power_offset
    con_container[get_pwl_link_key(sense, name, t)...] =
        JuMP.@constraint(jump_model, power_var == sum_pwl)
    for (ix, var) in enumerate(pwl_vars)
        width_container[get_pwl_block_key(sense, name, ix, t)] =
            JuMP.@constraint(jump_model, var <= breakpoints[ix + 1] - breakpoints[ix])
    end
    return
end

##################################################
# Min-Gen-Power Dispatch Defaults
# POM overrides these for specific device types and formulations.
##################################################

# Fallbacks accept any formulation (device or service): service formulations
# (e.g. StepwiseCostReserve) carry no min-gen-power offset, so they resolve here.
_include_min_gen_power_in_constraint(
    ::Type,
    ::Type{<:VariableType},
    ::Type,
) = false

_include_constant_min_gen_power_in_constraint(
    ::Type,
    ::Type{<:VariableType},
    ::Type,
) = false

"""
What the block minimum-power offset multiplies: the device's `OnVariable`, its
`OnStatusParameter`, `1.0` for a constant offset, or `0.0` when the row has no offset.
Shared by the build and `update_pwl_offset!` so the two cannot disagree.
"""
function _pwl_offset_anchor(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    ::Type{D},
    name::String,
    period::Int,
)::Union{
    Float64,
    JuMP.VariableRef,
} where {
    T <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    D,
}
    if _include_constant_min_gen_power_in_constraint(T, U, D)
        # An OnStatusParameter (e.g. from a SemiContinuousFeedforward) can switch the unit
        # off. Devices outside its axis are always on.
        has_container_key(container, OnStatusParameter, T) || return 1.0
        on_status = get_parameter_array(container, OnStatusParameter, T)
        if name in axes(on_status, 1)
            return on_status[name, period]
        end
        return 1.0
    elseif _include_min_gen_power_in_constraint(T, U, D)
        # The OnVariable container holds the non-must-run devices only, so a name absent
        # from its axis is must-run and always committed.
        on_vars = get_variable(container, OnVariable, T)
        if name in axes(on_vars, 1)
            return on_vars[name, period]
        end
        return 1.0
    end
    return 0.0
end

"""
Power the first breakpoint is measured from: zero, or the per-step minimum
for `PowerAboveMinimumVariable`, which holds only the output above it.
"""
_pwl_offset_base(
    ::OptimizationContainer,
    ::IS.InfrastructureSystemsComponent,
    ::Type{<:VariableType},
    ::Int,
) = 0.0
_pwl_offset_base(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{PowerAboveMinimumVariable},
    period::Int,
) = get_min_active_power_values(container, component)[period]

"""
    update_pwl_offset!(container, row, component, U, D, period, first_breakpoint)

Move a block `row` built by `add_pwl_constraint_delta!` to a new first
breakpoint in place, for models updated between solves without a rebuild.
"""
function update_pwl_offset!(
    container::OptimizationContainer,
    row::JuMP.ConstraintRef,
    component::T,
    ::Type{U},
    ::Type{D},
    period::Int,
    first_breakpoint::Float64,
) where {T <: IS.InfrastructureSystemsComponent, U <: VariableType, D}
    _set_pwl_offset!(
        row,
        _pwl_offset_anchor(container, T, U, D, get_name(component), period),
        first_breakpoint - _pwl_offset_base(container, component, U, period),
    )
    return
end

# The row reads `power - Σδ - offset * anchor == 0`, or `power - Σδ == offset * anchor`,
# with `offset` the first breakpoint above the base.
_set_pwl_offset!(row::JuMP.ConstraintRef, anchor::JuMP.VariableRef, offset::Float64) =
    JuMP.set_normalized_coefficient(row, anchor, -offset)
_set_pwl_offset!(row::JuMP.ConstraintRef, anchor::Float64, offset::Float64) =
    JuMP.set_normalized_rhs(row, offset * anchor)

##################################################
# PWL Block Constraint Wrapper
##################################################

function _lazy_pwl_constraint_containers!(
    container::OptimizationContainer,
    ::Type{W},
    ::Type{T},
    variables;
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: IS.InfrastructureSystemsComponent,
    W <: AbstractPiecewiseLinearBlockConstraint,
}
    link_container = lazy_container_addition!(
        container,
        W,
        T,
        axes(variables)...;
        meta = meta,
    )
    # Sparse and keyed (name, block, t): tranche counts vary by call site, so this
    # mirrors how the block variables are keyed rather than the dense (name, t) linking axes.
    width_container = lazy_container_addition!(
        container,
        get_block_width_constraint(W),
        T,
        axes(variables, 1),
        1:1,
        axes(variables, 2);
        sparse = true,
        meta = meta,
    )
    return link_container, width_container
end

# Offset of the first breakpoint above the base, times the anchor that carries the
# minimum power of the component.
function _pwl_offset(
    container::OptimizationContainer,
    component::T,
    ::Type{U},
    ::Type{D},
    breakpoints,
    period::Int,
) where {T <: IS.InfrastructureSystemsComponent, U <: VariableType, D}
    anchor = _pwl_offset_anchor(container, T, U, D, get_name(component), period)
    offset =
        jump_fixed_value(first(breakpoints))::Float64 -
        _pwl_offset_base(container, component, U, period)
    return offset * anchor
end

"""
Implement the constraints for PWL block variables. That is:

```math
\\sum_{k\\in\\mathcal{K}} \\delta_{k,t} = p_t \\\\
\\sum_{k\\in\\mathcal{K}} \\delta_{k,t} \\leq P_{k+1,t}^{max} - P_{k,t}^{max}
```

The row also carries the offset `(P_0 - base)·anchor` from `_pwl_offset_anchor`
and `_pwl_offset_base`, so the blocks start at the first breakpoint `P_0`.
"""
function add_pwl_constraint_delta!(
    container::OptimizationContainer,
    component::T,
    ::Type{U},
    ::Type{D},
    break_points::Vector{<:JuMPOrFloat},
    pwl_vars::Vector{JuMP.VariableRef},
    period::Int,
    ::Type{W};
    meta = CONTAINER_KEY_EMPTY_META,
) where {T <: IS.InfrastructureSystemsComponent, U <: VariableType,
    D,
    W <: AbstractPiecewiseLinearBlockConstraint}
    variables = get_variable(container, U, T, meta)
    link_container, width_container =
        _lazy_pwl_constraint_containers!(container, W, T, variables; meta = meta)
    name = get_name(component)
    add_pwl_block_constraints!(
        DefaultPiecewiseLinearSense(),
        get_jump_model(container),
        link_container,
        width_container,
        name,
        period,
        variables[name, period],
        pwl_vars,
        break_points,
        _pwl_offset(container, component, U, D, break_points, period),
    )
    return
end
