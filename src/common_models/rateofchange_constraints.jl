"""
    get_minutes_per_period(container) -> Real

The length of one time step of `container` in minutes, as the ramp rows scale per-minute ramp
limits. Resolutions under one minute give a fraction of a minute, with a warning.
"""
function get_minutes_per_period(container::OptimizationContainer)
    resolution = get_resolution(container)
    if resolution > Dates.Minute(1)
        minutes_per_period = Dates.value(Dates.Minute(resolution))
    else
        @warn("Not all formulations support under 1-minute resolutions. Exercise caution.")
        minutes_per_period = Dates.value(Dates.Second(resolution)) / 60
    end
    return minutes_per_period
end

function _get_ramp_constraint_devices(
    container::OptimizationContainer,
    devices::Union{Vector{U}, IS.FlattenIteratorWrapper{U}},
) where {U <: IS.InfrastructureSystemsComponent}
    minutes_per_period = get_minutes_per_period(container)
    filtered_device = Vector{U}()
    for d in devices
        ramp_limits = get_ramp_limits(d)
        if ramp_limits !== nothing
            p_lims = get_active_power_limits(d)
            p_min = minimum(get_min_active_power_values(container, d))
            max_rate = abs(p_min - p_lims.max) / minutes_per_period
            if (ramp_limits.up >= max_rate) & (ramp_limits.down >= max_rate)
                @debug "Generator has a nonbinding ramp limits. Constraints Skipped" IS.get_name(
                    d,
                )
                continue
            else
                push!(filtered_device, d)
            end
        end
    end
    return filtered_device
end

"""
    get_ramp_constraint_devices(container, devices, model::DeviceModel)

Extension point: the devices that get ramp constraints under `model`. Formulations whose
selection depends on the device model add a method; the default drops the devices whose ramp
limits cannot bind at the container's resolution.
"""
function get_ramp_constraint_devices(
    container::OptimizationContainer,
    devices,
    ::DeviceModel,
)
    return _get_ramp_constraint_devices(container, devices)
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
    # common setup for all ramp constraints
    time_steps = get_time_steps(container)
    variable = get_variable(container, U, V)
    ramp_devices = get_ramp_constraint_devices(container, devices, model)
    minutes_per_period = get_minutes_per_period(container)
    IC = _get_initial_condition_type(T, V, W)
    initial_conditions_power = get_initial_condition(container, IC, V)
    jump_model = get_jump_model(container)
    device_name_set = IS.get_name.(ramp_devices)
    cons = add_updown_constraints_containers!(container, T, V, device_name_set, time_steps)

    expr_dn = get_expression(container, ActivePowerRangeExpressionLB, V)
    expr_up = get_expression(container, ActivePowerRangeExpressionUB, V)

    for ic in initial_conditions_power
        name = get_component_name(ic)
        # This is to filter out devices that dont need a ramping constraint
        name ∉ device_name_set && continue
        ramp_limits = get_ramp_limits(get_component(ic))
        ic_power = get_value(ic)
        @debug "add rate_of_change_constraint" name ic_power

        slack = _get_ramp_slack_vars(container, model, name, 1)
        add_ramp_constraint_pair!(
            jump_model, cons, name, 1,
            (up = expr_up[name, 1], down = expr_dn[name, 1]),
            ic_power, ramp_limits, minutes_per_period, slack,
        )

        for t in time_steps[2:end]
            slack = _get_ramp_slack_vars(container, model, name, t)
            add_ramp_constraint_pair!(
                jump_model, cons, name, t,
                (up = expr_up[name, t], down = expr_dn[name, t]),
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
    # common setup for all ramp constraints
    time_steps = get_time_steps(container)
    variable = get_variable(container, U, V)
    ramp_devices = get_ramp_constraint_devices(container, devices, model)
    minutes_per_period = get_minutes_per_period(container)
    IC = _get_initial_condition_type(T, V, W)
    initial_conditions_power = get_initial_condition(container, IC, V)
    jump_model = get_jump_model(container)
    device_name_set = IS.get_name.(ramp_devices)
    cons = add_updown_constraints_containers!(container, T, V, device_name_set, time_steps)

    for ic in initial_conditions_power
        name = get_component_name(ic)
        # This is to filter out devices that dont need a ramping constraint
        name ∉ device_name_set && continue
        ramp_limits = get_ramp_limits(get_component(ic))
        ic_power = get_value(ic)
        @debug "add rate_of_change_constraint" name ic_power

        slack = _get_ramp_slack_vars(container, model, name, 1)
        cur = (up = variable[name, 1], down = variable[name, 1])
        add_ramp_constraint_pair!(
            jump_model, cons, name, 1,
            cur, ic_power, ramp_limits, minutes_per_period, slack)

        for t in time_steps[2:end]
            slack = _get_ramp_slack_vars(container, model, name, t)
            cur = (up = variable[name, t], down = variable[name, t])
            add_ramp_constraint_pair!(
                jump_model, cons, name, t,
                cur, variable[name, t - 1], ramp_limits, minutes_per_period, slack)
        end
    end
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

# Initial on/off status (1.0 = on) relaxing the t = 1 ramp big-M, mirroring the t ≥ 2
# `2 - yprev - ycur` gating. Non-recurrent builds have an exact Float64 power IC; recurrent
# builds have a parameter VariableRef of unknown build-time value, so treat the prior status
# as off — this fully relaxes t = 1 (never makes a start-up infeasible) and the per-step IC
# update enforces the ramp on re-solve.
_initial_on_status(ic_power::Float64) = ic_power > ABSOLUTE_TOLERANCE ? 1.0 : 0.0
_initial_on_status(::JuMP.VariableRef) = 0.0

# TODO thermal-specific: move to POM?
abstract type AbstractThermalDispatchFormulation <: AbstractThermalFormulation end
abstract type AbstractThermalUnitCommitment <: AbstractThermalFormulation end

function add_linear_ramp_constraints!(
    container::OptimizationContainer,
    T::Type{<:ConstraintType},
    U::Type{ActivePowerVariable},
    devices::Union{Vector{V}, IS.FlattenIteratorWrapper{V}},
    model::DeviceModel{V, W},
    X::Type{<:AbstractNetworkModel},
) where {V <: IS.InfrastructureSystemsComponent, W <: AbstractThermalDispatchFormulation}

    # Fallback to generic implementation if OnStatusParameter is not present
    if !has_container_key(container, OnStatusParameter, V)
        return _add_linear_ramp_constraints_impl!(container, T, U, devices, model)
    end

    # common setup for all ramp constraints
    time_steps = get_time_steps(container)
    variable = get_variable(container, U, V)
    ramp_devices = get_ramp_constraint_devices(container, devices, model)
    minutes_per_period = get_minutes_per_period(container)
    IC = _get_initial_condition_type(T, V, W)
    initial_conditions_power = get_initial_condition(container, IC, V)
    jump_model = get_jump_model(container)
    device_name_set = [IS.get_name(r) for r in ramp_devices]
    cons = add_updown_constraints_containers!(container, T, V, device_name_set, time_steps)

    # Commitment path from UC as a PARAMETER (fixed 0/1)
    on_param = get_parameter(container, OnStatusParameter, V)
    on_status = on_param.parameter_array  # on_status[name, t] ∈ {0,1} (fixed)
    # The feedforward parameter path only stores the components that are not always
    # committed; a name absent from this axis is always committed, so its commitment is the
    # constant 1.0. An outage does not relax its ramp rows: ramp limits still apply while
    # it is inactive.
    on_status_names = Set(axes(on_status, 1))

    ic_power_by_name = Dict(
        get_component_name(ic) => get_value(ic) for ic in initial_conditions_power
    )

    for dev in ramp_devices
        name = IS.get_name(dev)
        ramp_limits = get_ramp_limits(dev)
        power_limits = get_active_power_limits(dev)
        ic_power = ic_power_by_name[name]
        y_init = _initial_on_status(ic_power)
        slack_1 = _get_ramp_slack_vars(container, model, name, 1)

        if name in on_status_names
            # --- t = 1: Use ic_power to determine starting ramp condition
            ycur = on_status[name, 1]
            # Gate by the initial status as the "previous" status; the old `1 - ycur` gave
            # big_m = 0 for a unit started at t = 1 from off, infeasible when `Pmin > r_up·dt`.
            big_m = power_limits.max * (2 - y_init - ycur)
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
                big_m = power_limits.max * (2 - yprev - ycur)
                startstop = (up = big_m, down = big_m)
                cur = (up = variable[name, t], down = variable[name, t])
                add_ramp_constraint_startstop_pair!(
                    jump_model, cons, name, t,
                    cur, variable[name, t - 1], ramp_limits, minutes_per_period, startstop,
                    slack)
            end
        else
            # Always committed: the commitment is the constant 1.0, whether or not the
            # component is active. At t = 1 this reduces to
            # power_limits.max * (2 - y_init - 1.0); for t ≥ 2, yprev = ycur = 1.0 makes
            # big_m = 0, so only the ramp limits apply and an outage must be reached within
            # them.
            big_m_1 = power_limits.max * (2 - y_init - 1.0)
            startstop_1 = (up = big_m_1, down = big_m_1)
            cur_1 = (up = variable[name, 1], down = variable[name, 1])
            add_ramp_constraint_startstop_pair!(
                jump_model, cons, name, 1,
                cur_1, ic_power, ramp_limits, minutes_per_period, startstop_1, slack_1)

            startstop = (up = 0.0, down = 0.0)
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
    # common setup for all ramp constraints
    time_steps = get_time_steps(container)
    variable = get_variable(container, U, V)
    ramp_devices = get_ramp_constraint_devices(container, devices, model)
    minutes_per_period = get_minutes_per_period(container)
    IC = _get_initial_condition_type(T, V, W)
    initial_conditions_power = get_initial_condition(container, IC, V)
    jump_model = get_jump_model(container)
    device_name_set = IS.get_name.(ramp_devices)
    cons = add_updown_constraints_containers!(container, T, V, device_name_set, time_steps)

    varstart = get_variable(container, StartVariable, V)
    varstop = get_variable(container, StopVariable, V)
    expr_dn = get_expression(container, ActivePowerRangeExpressionLB, V)
    expr_up = get_expression(container, ActivePowerRangeExpressionUB, V)

    for ic in initial_conditions_power
        name = get_component_name(ic)
        # This is to filter out devices that dont need a ramping constraint
        name ∉ device_name_set && continue
        device = get_component(ic)
        ramp_limits = get_ramp_limits(device)
        p_min = get_min_active_power_values(container, device)
        ic_power = get_value(ic)
        @debug "add rate_of_change_constraint" name ic_power

        must_run = get_must_run(device)

        for t in time_steps
            slack = _get_ramp_slack_vars(container, model, name, t)
            prev = t == 1 ? ic_power : variable[name, t - 1]
            cur = (up = expr_up[name, t], down = expr_dn[name, t])
            if must_run || !_has_startstop_ramp_allowance(S)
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
