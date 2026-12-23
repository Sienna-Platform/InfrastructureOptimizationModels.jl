# Generic helpers for building constraints
#
# Design principles:
# - Single timestep only - device looping stays in caller (POM)
# - Pass limits directly, not devices
# - Use binary_var argument to unify simple and semicontinuous cases
# - Caller manages container creation (dense for bulk operations)

#######################################
######## Bound Direction (internal) ###
#######################################

"""
Abstract type for bound direction. Used to unify upper/lower bound logic.
"""
abstract type BoundDirection end
struct LowerBound <: BoundDirection end
struct UpperBound <: BoundDirection end

"""Meta tag for constraint container ("lb" or "ub")."""
constraint_meta(::LowerBound) = "lb"
constraint_meta(::UpperBound) = "ub"

"""Extract the relevant bound from a (min=, max=) NamedTuple."""
get_bound(::LowerBound, limits) = limits.min
get_bound(::UpperBound, limits) = limits.max

"""Extract the bound at step `t` from per-step limit vectors."""
get_bound(::LowerBound, limits, t::Int) = limits.min[t]
get_bound(::UpperBound, limits, t::Int) = limits.max[t]

"""Create a bound constraint with the appropriate direction."""
_make_bound_constraint(::LowerBound, model, lhs, rhs) = JuMP.@constraint(model, lhs >= rhs)
_make_bound_constraint(::UpperBound, model, lhs, rhs) = JuMP.@constraint(model, lhs <= rhs)

#######################################
######## Range Constraint Helpers #####
#######################################

"""
Add a range bound constraint.

    LowerBound: variable >= bound * binary_var
    UpperBound: variable <= bound * binary_var

When `binary_var = 1.0` (default), this is a simple bound constraint.
When `binary_var` is a JuMP variable, this is a semicontinuous constraint.

# Arguments
- `dir`: `LowerBound()` or `UpperBound()`
- `jump_model`: the JuMP model
- `con_container`: constraint container (DenseAxisArray or SparseAxisArray)
- `name`: component name
- `t`: time period
- `variable`: the variable or expression to constrain
- `bound`: the bound value
- `binary_var`: multiplier for semicontinuous constraints (default: 1.0)
"""
function add_range_bound_constraint!(
    dir::BoundDirection,
    jump_model::JuMP.Model,
    con_container,
    name::String,
    t::Int,
    variable::JuMPOrFloat,
    bound::Float64,
    binary_var::JuMPOrFloat = 1.0,
)
    con_container[name, t] =
        _make_bound_constraint(dir, jump_model, variable, bound * binary_var)
    return
end

add_range_bound_constraint!(
    dir::BoundDirection,
    jump_model::JuMP.Model,
    con_container,
    name::String,
    t::Int,
    variable::JuMPOrFloat,
    bound::Int,
    binary_var::JuMPOrFloat = 1.0,
) = add_range_bound_constraint!(
    dir,
    jump_model,
    con_container,
    name,
    t,
    variable,
    Float64(bound),
    binary_var,
)

"""
Add an equality constraint.

    variable == value

Use this for the fixed-value case when min ≈ max.
"""
function add_range_equality_constraint!(
    jump_model::JuMP.Model,
    con_container,
    name::String,
    t::Int,
    variable::JuMPOrFloat,
    value::Float64,
)
    con_container[name, t] = JuMP.@constraint(jump_model, variable == value)
    return
end

#######################################
######## Ramp Constraint Helpers ######
#######################################

"""Create paired up/down constraint containers."""
function add_updown_constraints_containers!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{V},
    names,
    time_steps,
) where {T <: ConstraintType, V <: IS.InfrastructureSystemsComponent}
    return (
        up = add_constraints_container!(container, T, V, names, time_steps; meta = "up"),
        down = add_constraints_container!(
            container,
            T,
            V,
            names,
            time_steps;
            meta = "dn",
        ),
    )
end

"""
Add a pair of ramp-up and ramp-down constraints for a single (name, t). The start/stop terms
relax the limits, for example when a unit is starting up or shutting down.

    Ramp up:   current.up - previous <= limits.up * dt + slack.up + startstop.up
    Ramp down: previous - current.down <= limits.down * dt + slack.down + startstop.down

# Arguments
- `jump_model`: the JuMP model
- `cons`: UpDownPair of constraint containers (up=, down=)
- `name`: component name
- `t`: time period
- `current`: UpDownPair of current values (up=, down=); use same value for both if not using expressions
- `previous`: previous timestep value (ic_power for t=1, variable[t-1] for t>1)
- `limits`: UpDown (Float64) ramp limits
- `dt`: minutes per period
- `startstop`: UpDownPair of start/stop condition terms
- `slack`: UpDownPair of slack variables
"""
@inline function add_ramp_constraint_startstop_pair!(
    jump_model::JuMP.Model,
    cons::UpDownPair{C}, # constraint containers
    name::String,
    t::Int,
    current::UpDownPair{V},
    previous::JuMPOrFloat,
    limits::UpDown,
    dt::Number,
    startstop::UpDownPair{R},
    slack::UpDownPair{S},
) where {C, V <: JuMPOrFloat, S <: JuMPOrFloat, R <: JuMPOrFloat}
    cons.up[name, t] = JuMP.@constraint(
        jump_model,
        current.up - previous <= limits.up * dt + slack.up + startstop.up
    )
    # must decrease by AT MOST ramp limit
    cons.down[name, t] = JuMP.@constraint(
        jump_model,
        previous - current.down <= limits.down * dt + startstop.down + slack.down
    )
    return
end

@doc raw"""
    add_rate_of_change_constraints!(relaxation, container, ::Type{T}, ::Type{V}, names,
        limits, initial, current, previous, slack)

Limit the change of a quantity over one time step, for each component in `names`. The rows
are stored under the constraint type `T` and the component type `V`, with meta `"up"` and
`"dn"`:

`` u_t - x_{t-1} \leq r^{up} \Delta t + s^{up}_t + m^{up}_t ``

`` x_{t-1} - l_t \leq r^{down} \Delta t + s^{down}_t + m^{down}_t ``

`` u ``, `` l `` and `` x `` are `current.up`, `current.down` and `previous`; `` x_0 `` is `initial`.
`` \Delta t `` is [`get_minutes_per_period`](@ref).

# Arguments
- `relaxation`: a function of `(i, t)` that returns `(up = ..., down = ...)`, the terms
  `` m `` that relax the rows of `names[i]` at step `t`. It is called once for each component
  and time step, so its return type must be inferrable from its captured values.
- `names::Vector{String}`: component names
- `limits::Vector{UpDown}`: rate limits per minute of each component
- `initial::Vector`: the value of each component before the first time step
- `current`: `(up = ..., down = ...)` arrays indexed by `(name, t)`. Give the same array twice
  when both rows limit the same quantity.
- `previous`: array indexed by `(name, t)`
- `slack`: `(up = ..., down = ...)`, each an array indexed by `(name, t)` or a `Float64`
"""
function add_rate_of_change_constraints!(
    relaxation::F,
    container::OptimizationContainer,
    ::Type{T},
    ::Type{V},
    names::Vector{String},
    limits::Vector{UpDown},
    initial::Vector,
    current::NamedTuple{(:up, :down)},
    previous::AbstractArray,
    slack::NamedTuple{(:up, :down)},
) where {F, T <: ConstraintType, V <: IS.InfrastructureSystemsComponent}
    IS.@assert_op length(names) == length(limits)
    IS.@assert_op length(names) == length(initial)
    time_steps = get_time_steps(container)
    cons = add_updown_constraints_containers!(container, T, V, names, time_steps)
    _add_rate_of_change_rows!(
        relaxation, get_jump_model(container), cons, names, time_steps, limits, initial,
        current, previous, slack, get_minutes_per_period(container))
    return
end

# Function barrier: the containers have abstract types in the caller. The first step is
# outside the loop because `initial` can mix numbers and parameters.
function _add_rate_of_change_rows!(
    relaxation::F,
    jump_model::JuMP.Model,
    cons::UpDownPair,
    names::Vector{String},
    time_steps::UnitRange{Int},
    limits::Vector{UpDown},
    initial::Vector,
    current::NamedTuple{(:up, :down)},
    previous::AbstractArray,
    slack::NamedTuple{(:up, :down)},
    minutes_per_period::Float64,
) where {F}
    for (i, name) in enumerate(names)
        t_1 = first(time_steps)
        add_ramp_constraint_startstop_pair!(
            jump_model, cons, name, t_1, _updown_at(current, name, t_1), initial[i],
            limits[i], minutes_per_period, relaxation(i, t_1), _updown_at(slack, name, t_1),
        )
        for t in time_steps[2:end]
            add_ramp_constraint_startstop_pair!(
                jump_model, cons, name, t, _updown_at(current, name, t),
                previous[name, t - 1], limits[i], minutes_per_period, relaxation(i, t),
                _updown_at(slack, name, t))
        end
    end
    return
end

_updown_at(pair::NamedTuple{(:up, :down)}, name::String, t::Int) =
    (up = _value_at(pair.up, name, t), down = _value_at(pair.down, name, t))
_value_at(values::AbstractArray, name::String, t::Int) = values[name, t]
_value_at(value::Float64, ::String, ::Int) = value

get_bound_direction(::RangeConstraintLBExpressions) = LowerBound()
get_bound_direction(::RangeConstraintUBExpressions) = UpperBound()

"""
    get_minutes_per_period(container) -> Float64

The length of one time step of `container` in minutes, as the ramp rows scale per-minute ramp
limits. Resolutions under one minute give a fraction of a minute, with a warning.
"""
function get_minutes_per_period(container::OptimizationContainer)
    resolution = get_resolution(container)
    if resolution < Dates.Minute(1)
        @warn("Not all formulations support under 1-minute resolutions. Exercise caution.")
    end
    return Dates.value(Dates.Millisecond(resolution)) / 60_000
end
