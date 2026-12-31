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

Creates `n_points` variables with specified bounds. Each variable is keyed
with [`get_pwl_block_key`](@ref)`(sense, name, k, t)`.

# Arguments
- `sense`: the piecewise linear cost sense that selects the keys
- `container`: the [`OptimizationContainer`](@ref)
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
- `sense`: the piecewise linear cost sense. [`get_pwl_link_key`](@ref) gives the key of the
   linking row and [`get_pwl_block_key`](@ref) gives the key of each width row.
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
    con_container::JuMPArray,
    width_container::SparseAxisArray,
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
# Offset of the linking row
##################################################

"""
    update_pwl_offset!(row, first_breakpoint, anchor_point, multiplier, constant = 0.0)

Move a linking `row` that [`add_pwl_cost_step!`](@ref) built to a new first breakpoint in
place, for a model that is updated between solves and not built again. `anchor_point` and
`multiplier` are the values that the build received for the time step of `row`. A JuMP
variable `multiplier` keeps the offset in its coefficient. A number `multiplier` keeps the
offset in the right-hand side.
`constant` is the constant of the priced expression. A number `multiplier` subtracts it there.
"""
function update_pwl_offset!(
    row::JuMP.ConstraintRef,
    first_breakpoint::Float64,
    anchor_point::Float64,
    multiplier::JuMP.VariableRef,
    constant::Float64 = 0.0,
)
    JuMP.set_normalized_coefficient(row, multiplier, anchor_point - first_breakpoint)
    return
end

function update_pwl_offset!(
    row::JuMP.ConstraintRef,
    first_breakpoint::Float64,
    anchor_point::Float64,
    multiplier::Float64,
    constant::Float64 = 0.0,
)
    JuMP.set_normalized_rhs(
        row, (first_breakpoint - anchor_point) * multiplier - constant)
    return
end

##################################################
# PWL Block Constraint Wrapper
##################################################

function _lazy_pwl_constraint_containers!(
    container::OptimizationContainer,
    ::Type{W},
    ::Type{T},
    variables::DenseAxisArray,
) where {
    T <: IS.InfrastructureSystemsComponent,
    W <: AbstractPiecewiseLinearBlockConstraint,
}
    link_container = lazy_container_addition!(
        container,
        W,
        T,
        axes(variables)...,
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
    )
    return link_container::JuMPConstraintArray, width_container::SparseAxisArray
end

# Offset of the linking row: the first breakpoint above the anchor point, times the
# multiplier of the component at that time step.
_pwl_offset(breakpoints::Vector{Float64}, anchor_point::Float64, multiplier::JuMPOrFloat) =
    (first(breakpoints) - anchor_point) * multiplier
