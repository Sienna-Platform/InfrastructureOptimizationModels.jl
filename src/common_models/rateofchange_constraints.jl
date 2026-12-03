function _get_minutes_per_period(container::OptimizationContainer)
    resolution = get_resolution(container)
    if resolution > Dates.Minute(1)
        minutes_per_period = Float64(Dates.value(Dates.Minute(resolution)))
    else
        @warn("Not all formulations support under 1-minute resolutions. Exercise caution.")
        minutes_per_period = Dates.value(Dates.Second(resolution)) / 60
    end
    return minutes_per_period
end

"""
The devices in `devices` with a ramp limit for the constraint `T` that can bind in one time
step. A ramp limit cannot bind when the ramp over one step is at least the spread between the
smallest per-step minimum and the maximum of [`get_min_max_bounds`](@ref).
"""
function _get_ramp_constraint_devices(
    container::OptimizationContainer,
    ::Type{T},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
) where {
    T <: ConstraintType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
}
    minutes_per_period = _get_minutes_per_period(container)
    filtered_device = Vector{V}()
    for d in devices
        if !has_ramp_limits(d, T, W)
            continue
        end
        ramp_limits = get_ramp_limits(d, T, W)::UpDown
        p_max = (get_min_max_bounds(d, T, W)::MinMax).max
        p_min = minimum(get_min_max_bound_values(container, T, d, model).min)
        max_rate = abs(p_min - p_max) / minutes_per_period
        if (ramp_limits.up >= max_rate) & (ramp_limits.down >= max_rate)
            @debug "Generator has a nonbinding ramp limits. Constraints Skipped" IS.get_name(
                d,
            )
        else
            push!(filtered_device, d)
        end
    end
    return filtered_device
end

function _initial_conditions_by_name(ics::Vector{U}) where {U <: InitialCondition}
    ic_by_name = Dict{String, U}()
    for ic in ics
        ic_by_name[get_component_name(ic)] = ic
    end
    return ic_by_name
end

function _initial_condition_value(
    ic_by_name::Dict{String, U},
    name::String,
    ::Type{V},
) where {U <: InitialCondition, V}
    if !haskey(ic_by_name, name)
        error(
            "Ramp device $name of type $V has no initial condition of type $U. " *
            "Each device with ramp constraints needs one.",
        )
    end
    return get_value(ic_by_name[name])
end

# The setup that all ramp builders share.
function _ramp_setup(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
) where {
    T <: ConstraintType,
    U <: VariableType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
}
    time_steps = get_time_steps(container)
    ramp_devices = _get_ramp_constraint_devices(container, T, devices, model)
    IC = _get_initial_condition_type(T, V, W)
    device_names = IS.get_name.(ramp_devices)
    return (
        time_steps = time_steps,
        variable = get_variable(container, U, V),
        ramp_devices = ramp_devices,
        minutes_per_period = _get_minutes_per_period(container),
        ic_by_name = _initial_conditions_by_name(get_initial_condition(container, IC, V)),
        jump_model = get_jump_model(container),
        cons = add_updown_constraints_containers!(
            container, T, V, device_names, time_steps),
    )
end

function _get_ramp_slack_vars(
    container::OptimizationContainer,
    model::DeviceModel{V, W},
    name::String,
    t::Int,
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractDeviceFormulation}
    if get_use_slacks(model)
        slack_up = get_variable(container, RateofChangeConstraintSlackUp, V)
        slack_dn = get_variable(container, RateofChangeConstraintSlackDown, V)
        return (up = slack_up[name, t], down = slack_dn[name, t])
    else
        return (up = 0.0, down = 0.0)
    end
end

@doc raw"""
Constructs allowed rate-of-change constraints from variables, initial condtions, and rate data.


If t = 1:

``` variable[name, 1] - initial_conditions[ix].value <= rate_data[1][ix].up ```

``` initial_conditions[ix].value - variable[name, 1] <= rate_data[1][ix].down ```

If t > 1:

``` variable[name, t] - variable[name, t-1] <= rate_data[1][ix].up ```

``` variable[name, t-1] - variable[name, t] <= rate_data[1][ix].down ```

# LaTeX

`` -r^{down} \leq x_1 - x_{init} \leq r^{up}, \text{ for } t = 1 ``

`` -r^{down} \leq x_t - x_{t-1} \leq r^{up}, \forall t \geq 2 ``

"""
function add_linear_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{S},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
    ::Type{<:AbstractNetworkModel},
) where {
    S <: Union{PowerAboveMinimumVariable, ActivePowerVariable},
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
}
    (;
        time_steps,
        variable,
        ramp_devices,
        minutes_per_period,
        ic_by_name,
        jump_model,
        cons,
    ) =
        _ramp_setup(container, T, U, devices, model)

    expr_dn = get_expression(container, ActivePowerRangeExpressionLB, V)
    expr_up = get_expression(container, ActivePowerRangeExpressionUB, V)
    _add_linear_ramp_rows!(
        container, T, model, ramp_devices, time_steps, jump_model, cons, ic_by_name,
        variable, expr_up, expr_dn, minutes_per_period, false)
    return
end

# Function barrier: the arguments come from `_ramp_setup` with abstract types. The rows at
# `t` use `current_up[name, t]` and `current_dn[name, t]`, and ramp from `variable[name, t - 1]`.
function _add_linear_ramp_rows!(
    container::OptimizationContainer,
    ::Type{T},
    model::DeviceModel{V, W},
    ramp_devices::Vector{V},
    time_steps::UnitRange{Int},
    jump_model::JuMP.Model,
    cons::UpDownPair{C},
    ic_by_name::Dict{String, I},
    variable::A,
    current_up::B,
    current_dn::D,
    minutes_per_period::Float64,
    parameters::Bool,
) where {
    T <: ConstraintType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
    C,
    I <: InitialCondition,
    A <: AbstractArray,
    B <: AbstractArray,
    D <: AbstractArray,
}
    for dev in ramp_devices
        name = IS.get_name(dev)
        ramp_limits = get_ramp_limits(dev, T, W)::UpDown
        ic_power = _initial_condition_value(ic_by_name, name, V)
        @debug "add rate_of_change_constraint" name ic_power
        @assert (parameters && isa(ic_power, JuMP.VariableRef)) || !parameters

        slack = _get_ramp_slack_vars(container, model, name, 1)
        add_ramp_constraint_pair!(
            jump_model, cons, name, 1,
            (up = current_up[name, 1], down = current_dn[name, 1]),
            ic_power, ramp_limits, minutes_per_period, slack,
        )

        for t in time_steps[2:end]
            slack = _get_ramp_slack_vars(container, model, name, t)
            add_ramp_constraint_pair!(
                jump_model, cons, name, t,
                (up = current_up[name, t], down = current_dn[name, t]),
                variable[name, t - 1], ramp_limits, minutes_per_period, slack)
        end
    end
    return
end

# Helper function containing the shared ramp constraint logic
function _add_linear_ramp_constraints_impl!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{<:VariableType},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractDeviceFormulation}
    (;
        time_steps,
        variable,
        ramp_devices,
        minutes_per_period,
        ic_by_name,
        jump_model,
        cons,
    ) =
        _ramp_setup(container, T, U, devices, model)

    _add_linear_ramp_rows!(
        container, T, model, ramp_devices, time_steps, jump_model, cons, ic_by_name,
        variable, variable, variable, minutes_per_period,
        built_for_recurrent_solves(container))
    return
end

function add_linear_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{<:VariableType},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
    X::Type{<:AbstractNetworkModel},
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractDeviceFormulation}
    return _add_linear_ramp_constraints_impl!(container, T, U, devices, model)
end

"""
Ramp rows on `ActivePowerVariable` gated by a fixed commitment status. With an
`OnStatusParameter` (from a `SemiContinuousFeedforward`), a big-M of the maximum of
[`get_min_max_bounds`](@ref) relaxes the rows at a start-up or a shut-down. Without it, this
builds the same rows as [`add_linear_ramp_constraints!`](@ref) on the variable.
"""
function add_commitment_gated_linear_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{ActivePowerVariable},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
    X::Type{<:AbstractNetworkModel},
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractDeviceFormulation}

    # Fallback to generic implementation if OnStatusParameter is not present
    if !has_container_key(container, OnStatusParameter, V)
        return _add_linear_ramp_constraints_impl!(container, T, U, devices, model)
    end
    on_status = get_parameter(container, OnStatusParameter, V).parameter_array
    add_commitment_gated_linear_ramp_constraints!(
        container, T, U, on_status, devices, model)
    return
end

"""
Ramp rows on `ActivePowerVariable` gated by the commitment status `on_status[name, t]`, a
fixed 0/1 parameter or a binary variable. A big-M of the maximum of
[`get_min_max_bounds`](@ref) relaxes the rows at a start-up or a shut-down.

At `t = 1`, the rows ramp from the initial-condition power with the big-M
`p_max * (1 - y_1)`, as in psy5 PowerSimulations. The rows do not read an initial status.
Thus a unit that is on at `t = 1` with an initial power of 0 must reach its minimum power
within `r_up * Δt`. When the minimum power is larger than `r_up * Δt`, use ramp slacks.
"""
function add_commitment_gated_linear_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{ActivePowerVariable},
    on_status::AbstractArray,
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractDeviceFormulation}
    (;
        time_steps,
        variable,
        ramp_devices,
        minutes_per_period,
        ic_by_name,
        jump_model,
        cons,
    ) =
        _ramp_setup(container, T, U, devices, model)

    _add_commitment_gated_ramp_rows!(
        container, T, model, ramp_devices, time_steps, jump_model, cons, ic_by_name,
        variable, on_status, minutes_per_period)
    return
end

# Function barrier for `add_commitment_gated_linear_ramp_constraints!`.
function _add_commitment_gated_ramp_rows!(
    container::OptimizationContainer,
    ::Type{T},
    model::DeviceModel{V, W},
    ramp_devices::Vector{V},
    time_steps::UnitRange{Int},
    jump_model::JuMP.Model,
    cons::UpDownPair{C},
    ic_by_name::Dict{String, I},
    variable::A,
    on_status::B,
    minutes_per_period::Float64,
) where {
    T <: ConstraintType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
    C,
    I <: InitialCondition,
    A <: AbstractArray,
    B <: AbstractArray,
}
    # The feedforward parameter path only stores non-must-run units; a name absent from
    # this axis is must-run and always committed (on_status ≡ 1.0).
    on_status_names = Set(axes(on_status, 1))

    for dev in ramp_devices
        name = IS.get_name(dev)
        ramp_limits = get_ramp_limits(dev, T, W)::UpDown
        p_max = (get_min_max_bounds(dev, T, W)::MinMax).max
        ic_power = _initial_condition_value(ic_by_name, name, V)
        slack_1 = _get_ramp_slack_vars(container, model, name, 1)

        if name in on_status_names
            # t = 1: ramp from the IC power, big-M p_max * (1 - y_1), as in psy5 PSI.
            ycur = on_status[name, 1]
            big_m = p_max * (1 - ycur)
            startstop = (up = big_m, down = big_m)
            cur = (up = variable[name, 1], down = variable[name, 1])
            add_ramp_constraint_startstop_pair!(
                jump_model, cons, name, 1,
                cur, ic_power, ramp_limits, minutes_per_period, startstop, slack_1)

            # --- t ≥ 2: gate by previous status y_{t-1}
            for t in time_steps[2:end]
                yprev = on_status[name, t - 1]   # 0/1 fixed from UC
                ycur = on_status[name, t]       # 0/1 fixed from UC
                slack = _get_ramp_slack_vars(container, model, name, t)
                big_m = p_max * (2 - yprev - ycur)
                startstop = (up = big_m, down = big_m)
                cur = (up = variable[name, t], down = variable[name, t])
                add_ramp_constraint_startstop_pair!(
                    jump_model, cons, name, t,
                    cur, variable[name, t - 1], ramp_limits, minutes_per_period, startstop,
                    slack)
            end
        else
            # Must-run: the status is always 1, so every row, t = 1 included, has big-M 0.
            startstop = (up = 0.0, down = 0.0)
            cur_1 = (up = variable[name, 1], down = variable[name, 1])
            add_ramp_constraint_startstop_pair!(
                jump_model, cons, name, 1,
                cur_1, ic_power, ramp_limits, minutes_per_period, startstop, slack_1)

            for t in time_steps[2:end]
                slack = _get_ramp_slack_vars(container, model, name, t)
                cur = (up = variable[name, t], down = variable[name, t])
                add_ramp_constraint_startstop_pair!(
                    jump_model, cons, name, t,
                    cur, variable[name, t - 1], ramp_limits, minutes_per_period, startstop,
                    slack)
            end
        end
    end

    return
end

# A row on total power relaxes the ramp by P_min at start-up and shut-down. With
# p' = p - P_min·u that relaxation cancels, so a row on p' has no start/stop term.
_has_startstop_ramp_allowance(::Type{ActivePowerVariable}) = true
_has_startstop_ramp_allowance(::Type{PowerAboveMinimumVariable}) = false

@doc raw"""
Constructs allowed rate-of-change constraints from variables, initial condtions, start/stop status, and rate data

# Equations
If t = 1:

``` variable[name, 1] - initial_conditions[ix].value <= rate_data[1][ix].up + rate_data[2][ix].max*varstart[name, 1] ```

``` initial_conditions[ix].value - variable[name, 1] <= rate_data[1][ix].down + rate_data[2][ix].min*varstop[name, 1] ```

If t > 1:

``` variable[name, t] - variable[name, t-1] <= rate_data[1][ix].up + rate_data[2][ix].max*varstart[name, t] ```

``` variable[name, t-1] - variable[name, t] <= rate_data[1][ix].down + rate_data[2][ix].min*varstop[name, t] ```

# LaTeX

`` -r^{down} - r^{min} x^{stop}_1 \leq x_1 - x_{init} \leq r^{up} + r^{max} x^{start}_1, \text{ for } t = 1 ``

`` -r^{down} - r^{min} x^{stop}_t \leq x_t - x_{t-1} \leq r^{up} + r^{max} x^{start}_t, \forall t \geq 2 ``

For `PowerAboveMinimumVariable` the rows have no start/stop term, because the `P_min`
relaxation cancels on the output above minimum.
"""
function add_semicontinuous_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{S},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
    ::Type{<:AbstractNetworkModel},
) where {
    S <: Union{PowerAboveMinimumVariable, ActivePowerVariable},
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
}
    (;
        time_steps,
        variable,
        ramp_devices,
        minutes_per_period,
        ic_by_name,
        jump_model,
        cons,
    ) =
        _ramp_setup(container, T, U, devices, model)

    varstart = get_variable(container, StartVariable, V)
    varstop = get_variable(container, StopVariable, V)
    expr_dn = get_expression(container, ActivePowerRangeExpressionLB, V)
    expr_up = get_expression(container, ActivePowerRangeExpressionUB, V)

    _add_semicontinuous_ramp_rows!(
        container, T, U, model, ramp_devices, time_steps, jump_model, cons, ic_by_name,
        variable, varstart, varstop, expr_up, expr_dn, minutes_per_period)
    return
end

# Function barrier for `add_semicontinuous_ramp_constraints!`.
function _add_semicontinuous_ramp_rows!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    model::DeviceModel{V, W},
    ramp_devices::Vector{V},
    time_steps::UnitRange{Int},
    jump_model::JuMP.Model,
    cons::UpDownPair{C},
    ic_by_name::Dict{String, I},
    variable::A,
    varstart::S,
    varstop::P,
    expr_up::E,
    expr_dn::F,
    minutes_per_period::Float64,
) where {
    T <: ConstraintType,
    U <: VariableType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
    C,
    I <: InitialCondition,
    A <: AbstractArray,
    S <: AbstractArray,
    P <: AbstractArray,
    E <: AbstractArray,
    F <: AbstractArray,
}
    for device in ramp_devices
        name = IS.get_name(device)
        ramp_limits = get_ramp_limits(device, T, W)::UpDown
        p_min = get_min_max_bound_values(container, T, device, model).min
        ic_power = _initial_condition_value(ic_by_name, name, V)
        @debug "add rate_of_change_constraint" name ic_power

        must_run = skip_variable(StartVariable, device, W)

        for t in time_steps
            slack = _get_ramp_slack_vars(container, model, name, t)
            if t == 1
                prev = ic_power
            else
                prev = variable[name, t - 1]
            end
            cur = (up = expr_up[name, t], down = expr_dn[name, t])
            if must_run || !_has_startstop_ramp_allowance(U)
                add_ramp_constraint_pair!(
                    jump_model, cons, name, t,
                    cur, prev, ramp_limits, minutes_per_period, slack)
            else
                startstop = (
                    up = p_min[t] * varstart[name, t],
                    down = p_min[t] * varstop[name, t],
                )
                add_ramp_constraint_startstop_pair!(
                    jump_model, cons, name, t,
                    cur, prev, ramp_limits, minutes_per_period, startstop, slack)
            end
        end
    end
    return
end
