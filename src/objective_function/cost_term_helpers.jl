# Generic helpers for adding costs to expressions and objectives
#
# Design principles:
# - Pass (name::String, ::Type{C}) instead of component::C when that's all we need
# - Separate quantity computation from cost conversion
# - No concrete expression or parameter types - caller passes them
# - One time step for each call

#######################################
###### Constituent Propagation ########
#######################################

# Add `cost` to the `E` entry of `name` at `t`, if that expression exists.
function _add_to_cost_entry!(
    container::OptimizationContainer,
    ::Type{E},
    ::Type{C},
    name::String,
    t::Int,
    cost,
) where {E <: ExpressionType, C <: IS.InfrastructureSystemsComponent}
    has_container_key(container, E, C) || return
    JuMP.add_to_expression!(get_expression(container, E, C)[name, t], cost)
    return
end

# Default no-op: any expression type that is not a ConstituentCostExpression
# does not propagate into the aggregate ProductionCostExpression.
_propagate_to_production_cost!(
    ::OptimizationContainer,
    ::Type{<:ExpressionType},
    ::Type{<:IS.InfrastructureSystemsComponent},
    ::String,
    ::Int,
    ::Any,
) = nothing

# ConstituentCostExpression overload: also write the same cost into
# ProductionCostExpression so the aggregate stays consistent with its parts.
_propagate_to_production_cost!(
    container::OptimizationContainer,
    ::Type{<:ConstituentCostExpression},
    ::Type{C},
    name::String,
    t::Int,
    cost,
) where {C <: IS.InfrastructureSystemsComponent} =
    _add_to_cost_entry!(container, ProductionCostExpression, C, name, t, cost)

#######################################
######## Linear Cost Helpers ##########
#######################################

"""
Add cost term to a target expression (no objective hook).

Computes `cost = quantity * rate`, adds it to expression `E` for component `C` at
time `t` if that expression exists, and propagates into [`ProductionCostExpression`](@ref)
when `E <: `[`ConstituentCostExpression`](@ref). Use this when the caller wants to record
the cost in an expression container without adding to the JuMP objective (e.g.,
fuel consumption, where the term is a downstream quantity rather than a cost
that should be minimized).

# Arguments
- `container`: the [`OptimizationContainer`](@ref)
- `quantity`: the value being costed (e.g., variable value, expression value)
- `rate`: scalar cost rate (e.g., `\$/MWh`, `\$/MMBTU`)
- `E`: target expression type (caller provides)
- `C`: component type
- `name`: component name
- `t`: time period
"""
function add_cost_term_to_expression!(
    container::OptimizationContainer,
    quantity::JuMPOrFloat,
    rate::Float64,
    ::Type{E},
    ::Type{C},
    name::String,
    t::Int,
) where {E <: ExpressionType, C <: IS.InfrastructureSystemsComponent}
    cost = quantity * rate
    _add_to_cost_entry!(container, E, C, name, t, cost)
    _propagate_to_production_cost!(container, E, C, name, t, cost)
    return cost
end

"""
Add cost term to expression and invariant objective.

Computes `cost = quantity * rate`, adds to target expression (if present),
propagates to [`ProductionCostExpression`](@ref) (when applicable), and adds to the
time-invariant part of the objective.

# Arguments
- `container`: the [`OptimizationContainer`](@ref)
- `quantity`: the value being costed (e.g., variable value, expression value)
- `rate`: scalar cost rate (e.g., `\$/MWh`, `\$/MMBTU`)
- `E`: target expression type (caller provides, e.g., [`ProductionCostExpression`](@ref))
- `C`: component type
- `name`: component name
- `t`: time period
"""
function add_cost_term_invariant!(
    container::OptimizationContainer,
    quantity::JuMPOrFloat,
    rate::Float64,
    ::Type{E},
    ::Type{C},
    name::String,
    t::Int,
) where {E <: ExpressionType, C <: IS.InfrastructureSystemsComponent}
    cost = add_cost_term_to_expression!(container, quantity, rate, E, C, name, t)
    add_to_objective_invariant_expression!(container, cost)
    return cost
end
