##################################################
# PWL Lambda (Convex Combination) Formulation
#
# Pure formulation math for the lambda/convex-combination PWL method.
# Variables λ_i ∈ [0,1], Σ λ_i = on_status, P = Σ λ_i * P_i,
# cost = Σ λ_i * C_i.
#
# Cost-data-specific mapping (CostCurve/EnergyInputCurve → PiecewiseLinearData)
# stays in piecewise_linear.jl.
#
# Data type relationship:
#   IS.PiecewiseLinearData  →  this formulation (absolute (P, C) values at breakpoints)
#   IS.PiecewisePointCurve  =  InputOutputCurve{PiecewiseLinearData}  →  this formulation
#
# For convex cost curves the LP relaxation is exact — no extra constraints needed.
# For non-convex curves (marginal rate decreases at some breakpoint), an SOS2 constraint
# is automatically added, restricting at most two neighboring λ values to be nonzero.
# This converts the problem to a MILP.
# Contrast with the delta formulation (objective_function_pwl_delta.jl) which
# operates on IS.PiecewiseStepData (slopes) and never needs SOS2.
##################################################

##################################################
################# SOS Methods ####################
##################################################

# might belong in POM, but here for now.
abstract type VariableValueParameter <: ParameterType end
"""
Parameter to define unit commitment status updated from the system state
"""
struct OnStatusParameter <: VariableValueParameter end

"""
Parameter to fix a variable value (e.g., from feedforward).
"""
struct FixValueParameter <: VariableValueParameter end

"""
Struct to create the PiecewiseLinearCostConstraint associated with a specified variable.

See the piecewise linear cost functions section for more information.
"""
struct PiecewiseLinearCostConstraint <: ConstraintType end

"""
Normalization constraint for PWL cost: sum of delta variables equals the on status of
[`get_on_status`](@ref).
"""
struct PiecewiseLinearCostNormalizationConstraint <: ConstraintType end

"""
Trait function: does device formulation `V` commit the unit (on/off variables)?
Defaults to `false`; thermal unit commitment formulations return `true`.
Downstream packages extend it as `IOM.uses_commitment_formulation`.
"""
uses_commitment_formulation(::Type{<:AbstractDeviceFormulation}) = false

"""
Trait function: does device type `T` use commitment (on/off) variables?
Defaults to `false`; POM specializes for thermal and hydro device types.
"""
uses_commitment_variables(::Type{<:IS.InfrastructureSystemsComponent}) = false

function _sos_status(
    ::Type{T},
    ::Type{V},
) where {T <: IS.InfrastructureSystemsComponent, V <: AbstractDeviceFormulation}
    if uses_commitment_variables(T) && uses_commitment_formulation(V)
        return SOSStatusVariable.VARIABLE
    end
    return SOSStatusVariable.NO_VARIABLE
end

function _get_sos_value(
    container::OptimizationContainer,
    ::Type{V},
    component::T,
) where {T <: IS.InfrastructureSystemsComponent, V <: AbstractDeviceFormulation}
    if skip_proportional_cost(component)
        return SOSStatusVariable.NO_VARIABLE
    elseif has_container_key(container, OnStatusParameter, T)
        return SOSStatusVariable.PARAMETER
    else
        return _sos_status(T, V)
    end
end

_get_sos_value(
    ::OptimizationContainer,
    ::Type{<:IS.InfrastructureSystemsComponent},
    ::Type{<:AbstractServiceFormulation},
) = SOSStatusVariable.NO_VARIABLE

##################################################
################# PWL Variables ##################
##################################################

# This cases bounds the data by 1 - 0
function add_pwl_variables_lambda!(
    container::OptimizationContainer,
    ::Type{T},
    component_name::String,
    time_period::Int,
    cost_data::IS.PiecewiseLinearData,
) where {T <: IS.InfrastructureSystemsComponent}
    var_container = lazy_container_addition!(container, PiecewiseLinearCostVariable, T)
    # length(PiecewiseStepData) gets number of segments, here we want number of points
    return _add_pwl_weights!(
        var_container, get_jump_model(container), component_name, time_period,
        length(cost_data) + 1)
end

# The weights of `n_points` points at one step, stored in `var_container`.
function _add_pwl_weights!(
    var_container,
    model::JuMP.Model,
    name::String,
    t::Int,
    n_points::Int,
)
    weights = Vector{JuMP.VariableRef}(undef, n_points)
    for i in 1:n_points
        weights[i] =
            var_container[name, i, t] = JuMP.@variable(
                model,
                base_name = "PiecewiseLinearCostVariable_$(name)_{pwl_$(i), $t}",
                lower_bound = 0.0,
                upper_bound = 1.0
            )
    end
    return weights
end

##################################################
################# PWL Constraints ################
##################################################

# The on status of the lambda cost rows: the component status when nothing commits the
# component, the `OnStatusParameter` scaled by the component status, or the commitment
# variable, which is fixed to zero while the component is inactive.
function _determine_bin_lhs(
    container::OptimizationContainer,
    sos_status::SOSStatusVariable.Value,
    ::Type{T},
    name::String,
    period::Int;
    on_var_type::Type{<:VariableType} = OnVariable,
) where {T <: IS.InfrastructureSystemsComponent}
    if sos_status == SOSStatusVariable.NO_VARIABLE
        @debug "Using Piecewise Linear cost function but no variable/parameter ref for ON status is passed. The on status is the component status" _group =
            LOG_GROUP_COST_FUNCTIONS
        return get_component_status(container, T, name, period)
    elseif sos_status == SOSStatusVariable.PARAMETER
        @debug "Using Piecewise Linear cost function with parameter OnStatusParameter, $T" _group =
            LOG_GROUP_COST_FUNCTIONS
        on_status =
            get_parameter(container, OnStatusParameter, T).parameter_array[name, period]
        return _scale_by_status(on_status, get_component_status(container, T, name, period))
    elseif sos_status == SOSStatusVariable.VARIABLE
        @debug "Using Piecewise Linear cost function with variable $on_var_type for $T" _group =
            LOG_GROUP_COST_FUNCTIONS
        return get_variable(container, on_var_type, T)[name, period]
    else
        @assert false
    end
end

# The source of the on status, with the precedence of [`get_on_status`](@ref).
function _on_status_source(
    container::OptimizationContainer,
    ::Type{F},
    component::T,
    commitment_first::Bool,
) where {F <: AbstractDeviceFormulation, T <: IS.InfrastructureSystemsComponent}
    source = _get_sos_value(container, F, component)
    if commitment_first && source == SOSStatusVariable.PARAMETER &&
       _sos_status(T, F) == SOSStatusVariable.VARIABLE
        return SOSStatusVariable.VARIABLE
    end
    return source
end

"""
    get_on_status(container, ::Type{F}, component, t; on_var_type = OnVariable, commitment_first = false)

The on status of `component` at step `t` under device formulation `F`:

  - the component status (see [`get_component_statuses`](@ref)) for a component that is
    always committed (see [`skip_proportional_cost`](@ref)), which is committed whenever it
    is active;
  - otherwise the `OnStatusParameter` value scaled by the component status when the
    container holds that parameter;
  - otherwise the commitment variable `on_var_type` when the formulation commits the
    component, and the component status when it does not.

This is the precedence of the piecewise linear cost rows. With `commitment_first = true`, a
formulation that commits the component reads its own commitment variable even when the
container also holds an `OnStatusParameter`; the parameter then serves only formulations
without a commitment variable.

Returns a `Float64`, a JuMP variable or parameter, or an affine expression.
"""
function get_on_status(
    container::OptimizationContainer,
    ::Type{F},
    component::T,
    t::Int;
    on_var_type::Type{<:VariableType} = OnVariable,
    commitment_first::Bool = false,
) where {F <: AbstractDeviceFormulation, T <: IS.InfrastructureSystemsComponent}
    source = _on_status_source(container, F, component, commitment_first)
    return _determine_bin_lhs(
        container, source, T, get_name(component), t; on_var_type = on_var_type)
end

"""
    get_on_status_row(container, F, component; commitment_first = false) -> Vector

The values of [`get_on_status`](@ref) at each time step. It reads each container one time.
"""
function get_on_status_row(
    container::OptimizationContainer,
    ::Type{F},
    component::T;
    commitment_first::Bool = false,
) where {F <: AbstractDeviceFormulation, T <: IS.InfrastructureSystemsComponent}
    source = _on_status_source(container, F, component, commitment_first)
    name = get_name(component)
    time_steps = get_time_steps(container)
    if source == SOSStatusVariable.VARIABLE
        return _variable_row(
            get_variable(container, OnVariable, T), name, time_steps)
    end
    statuses = get_component_statuses(container, T)
    if source == SOSStatusVariable.PARAMETER
        return _parameter_status_row(
            get_parameter(container, OnStatusParameter, T).parameter_array,
            statuses, name, time_steps)
    end
    return _component_status_row(statuses, name, time_steps)
end

# Function barriers: the containers give the arrays with abstract types.
_variable_row(values, name::String, time_steps) =
    [values[name, t] for t in time_steps]
_parameter_status_row(values, statuses, name::String, time_steps) = [
    _scale_by_status(values[name, t], get_component_status(statuses, name, t)) for
    t in time_steps
]
_component_status_row(statuses, name::String, time_steps) =
    [get_component_status(statuses, name, t) for t in time_steps]

##################################################
################ PWL Expressions #################
##################################################

# accepts scaled function data.
function get_pwl_cost_expression_lambda(
    container::OptimizationContainer,
    ::Type{T},
    name::String,
    time_period::Int,
    cost_data::IS.PiecewiseLinearData,
    multiplier::Float64,
) where {T <: IS.InfrastructureSystemsComponent}
    pwl_var_container = get_variable(container, PiecewiseLinearCostVariable, T)
    gen_cost = JuMP.AffExpr(0.0)
    y_coords_cost_data = IS.get_y_coords(cost_data)
    for (i, cost) in enumerate(y_coords_cost_data)
        JuMP.add_to_expression!(
            gen_cost,
            (cost * multiplier),
            pwl_var_container[name, i, time_period],
        )
    end
    return gen_cost
end

##################################################
# Lambda PWL Constraint Helpers
# (linking, normalization, SOS2)
##################################################

"""
Add PWL linking constraint: power variable equals weighted sum of breakpoints.

    P[name, t] == Σ δ[i] * breakpoint[i]

# Arguments
- `container`: the optimization container
- `K`: constraint type (caller provides)
- `C`: component type
- `name`: component name
- `t`: time period
- `power_var`: the power variable to link (JuMP variable reference)
- `pwl_vars`: vector of PWL delta variables
- `breakpoints`: vector of breakpoint values (in p.u.)
"""
function add_pwl_linking_constraint!(
    container::OptimizationContainer,
    ::Type{K},
    ::Type{C},
    name::String,
    t::Int,
    power_var::JuMP.VariableRef,
    pwl_vars::Vector{JuMP.VariableRef},
    breakpoints::Vector{Float64},
) where {K <: ConstraintType, C <: IS.InfrastructureSystemsComponent}
    @assert length(pwl_vars) == length(breakpoints)
    # Create sparse container with (name, time) indexing if it doesn't exist
    if !has_container_key(container, K, C)
        con_key = ConstraintKey(K, C)
        contents = Dict{Tuple{String, Int}, Union{Nothing, JuMP.ConstraintRef}}()
        _assign_container!(
            container,
            container.constraints,
            con_key,
            JuMP.Containers.SparseAxisArray(contents),
        )
    end
    con_container = get_constraint(container, K, C)
    jump_model = get_jump_model(container)
    con_container[name, t] = JuMP.@constraint(
        jump_model,
        power_var == sum(pwl_vars[i] * breakpoints[i] for i in eachindex(breakpoints))
    )
    return
end

"""
Add PWL normalization constraint: delta variables sum to on_status.

    Σ δ[i] == on_status

# Arguments
- `container`: the optimization container
- `K`: constraint type (caller provides)
- `C`: component type
- `name`: component name
- `t`: time period
- `pwl_vars`: vector of PWL delta variables
- `on_status`: the on status: a number (the component status), a JuMP variable or parameter,
  or an affine expression (a parameter scaled by the component status); see
  [`get_on_status`](@ref)
"""
function add_pwl_normalization_constraint!(
    container::OptimizationContainer,
    ::Type{K},
    ::Type{C},
    name::String,
    t::Int,
    pwl_vars::Vector{JuMP.VariableRef},
    on_status::JuMPOrFloat,
) where {K <: ConstraintType, C <: IS.InfrastructureSystemsComponent}
    # Create sparse container with (name, time) indexing if it doesn't exist
    if !has_container_key(container, K, C)
        con_key = ConstraintKey(K, C)
        contents = Dict{Tuple{String, Int}, Union{Nothing, JuMP.ConstraintRef}}()
        _assign_container!(
            container,
            container.constraints,
            con_key,
            JuMP.Containers.SparseAxisArray(contents),
        )
    end
    con_container = get_constraint(container, K, C)
    jump_model = get_jump_model(container)
    con_container[name, t] = JuMP.@constraint(
        jump_model,
        sum(pwl_vars) == on_status
    )
    return
end

"""
Add SOS2 constraint for PWL variables (required for non-convex curves).

# Arguments
- `container`: the optimization container
- `C`: component type
- `name`: component name
- `t`: time period
- `pwl_vars`: vector of PWL delta variables
"""
function add_pwl_sos2_constraint!(
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    t::Int,
    pwl_vars::Vector{JuMP.VariableRef},
) where {C <: IS.InfrastructureSystemsComponent}
    jump_model = get_jump_model(container)
    n_points = length(pwl_vars)
    JuMP.@constraint(jump_model, pwl_vars in MOI.SOS2(collect(1:n_points)))
    return
end

const MANUAL_SOS2_WEIGHTS_META = "weights"

"""
Add SOS2 adjacency on existing `weights` of component `name` at step `t` with one binary
``z_j`` per segment instead of a solver SOS2 set, so fixing the binaries leaves an LP and
MILP duals work:

```math
\\sum_j z_j = u, \\quad \\lambda_1 \\le z_1, \\quad \\lambda_i \\le z_{i-1} + z_i,
\\quad \\lambda_n \\le z_{n-1}
```

where ``u`` is `on_status`, the value the weights sum to (see [`get_on_status`](@ref)). The
binaries go in [`ManualSOS2BinaryVariable`](@ref) and the rows in
[`ManualSOS2SegmentSelectionConstraint`](@ref) and [`ManualSOS2AdjacencyConstraint`](@ref),
keyed on `C` with `meta`, which keeps them apart from the quadratic approximation's. A
second call for the same `name`, `t` and `meta` throws.

# Arguments

  - `container::OptimizationContainer`: the optimization container
  - `::Type{C}`: the component type the rows are keyed on
  - `name::String`: the component name
  - `t::Int`: the time step
  - `weights::Vector{JuMP.VariableRef}`: the breakpoint weights, at least two
  - `on_status::JuMPOrFloat`: what the weights sum to; the binaries sum to it too
  - `meta::String`: the container meta, `"weights"` by default

See also [`add_pwl_sos2_constraint!`](@ref), the solver SOS2 form.
"""
function add_manual_sos2_constraint!(
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    t::Int,
    weights::Vector{JuMP.VariableRef},
    on_status::JuMPOrFloat;
    meta::String = MANUAL_SOS2_WEIGHTS_META,
) where {C <: IS.InfrastructureSystemsComponent}
    n_points = length(weights)
    IS.@assert_op n_points >= 2
    n_bins = n_points - 1
    jump_model = get_jump_model(container)
    z_container = lazy_container_addition!(container, ManualSOS2BinaryVariable, C; meta)
    selection = lazy_container_addition!(
        container, ManualSOS2SegmentSelectionConstraint, C, String[], Int[];
        sparse = true, meta)
    adjacency = lazy_container_addition!(
        container, ManualSOS2AdjacencyConstraint, C, String[], Int[], Int[];
        sparse = true, meta)
    if haskey(selection, (name, t))
        throw(
            ArgumentError(
                "Manual SOS2 rows for $(nameof(C)) $(name) at step $(t) with meta " *
                "\"$(meta)\" already exist",
            ),
        )
    end
    z = Vector{JuMP.VariableRef}(undef, n_bins)
    for j in 1:n_bins
        z[j] =
            z_container[name, j, t] = JuMP.@variable(
                jump_model,
                base_name = "ManualSOS2Binary_$(C)_{$(name), $(j), $(t)}",
                binary = true,
            )
    end
    selection[name, t] = JuMP.@constraint(jump_model, sum(z) == on_status)
    adjacency[name, 1, t] = JuMP.@constraint(jump_model, weights[1] <= z[1])
    for i in 2:(n_points - 1)
        adjacency[name, i, t] =
            JuMP.@constraint(jump_model, weights[i] <= z[i - 1] + z[i])
    end
    adjacency[name, n_points, t] =
        JuMP.@constraint(jump_model, weights[n_points] <= z[n_bins])
    return
end
