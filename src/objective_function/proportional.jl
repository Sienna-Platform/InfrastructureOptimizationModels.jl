# add_proportional_cost! is used for Thermals (a bunch) and ControllableLoads (once) in POM
# add_proportional_cost_maybe_time_variant! is used to define a add_proportional_cost! in
# POM, for Thermals and ControllableLoads with certain formulations.

# this is only used for ControllableLoads with non-PowerLoadInterruptible formulations.
# The rest go through a thin wrapper around the maybe-variant version.
"""
Default implementation for proportional cost, where the cost term is not time variant.
See also: [`add_proportional_cost_maybe_time_variant!`](@ref) for a common basis for devices
that might have time-variant proportional costs.
"""
function add_proportional_cost!(
    container::OptimizationContainer,
    ::Type{U},
    devices::Union{Vector{T}, IS.FlattenIteratorWrapper{T}},
    ::Type{V},
) where {
    T <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    for d in devices
        add_proportional_cost_per_device!(container, U, d, V)
    end
    return
end

"""
Extension point: add the time-invariant proportional cost of one device to the objective.
A downstream package reads the operation cost of the device and calls
[`add_proportional_cost_to_objective!`](@ref).
"""
function add_proportional_cost_per_device!(
    ::OptimizationContainer,
    ::Type{U},
    ::C,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    error("add_proportional_cost_per_device! is not implemented for $C, $U and $V")
end

function _proportional_cost_dt(
    container::OptimizationContainer,
    ::Type{U},
) where {U <: VariableType}
    if cost_scales_with_resolution(U)
        return get_resolution_in_hours(container)
    end
    return 1.0
end

"""
Add the time-invariant proportional cost of `d` to the objective. `op_cost` is the
operation cost of `d`; `proportional_cost` gives the cost term.

A component whose cost is skipped (see [`skip_proportional_cost`](@ref)) is committed
whenever it is active: its cost is booked in [`FixedCostExpression`](@ref), outside the
objective, scaled by its status (see [`get_component_statuses`](@ref)), so nothing is booked
at an inactive step.
"""
function add_proportional_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{U},
    d::C,
    op_cost,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    cost_term = proportional_cost(op_cost, U, d, V)
    iszero(cost_term) && return
    multiplier = objective_function_multiplier(U, V)
    # Scale by the timestep to match variable/VOM cost dt-scaling (else sub-hourly
    # resolutions over-weight proportional costs).
    dt = _proportional_cost_dt(container, U)
    name = get_name(d)
    rate = cost_term * multiplier * dt
    skip = skip_proportional_cost(d, U)
    statuses = get_component_statuses(container, C)
    for t in get_time_steps(container)
        if skip
            # Always committed: booked in FixedCostExpression at the active steps only,
            # outside the objective.
            active_rate = rate * get_component_status(statuses, name, t)
            iszero(active_rate) && continue
            add_cost_to_expression!(
                container, FixedCostExpression, active_rate, C, name, t)
        else
            variable = get_variable(container, U, C)[name, t]
            add_cost_term_invariant!(
                container, variable, rate,
                FixedCostExpression, C, name, t,
            )
        end
    end
    return
end

"""
Common basis for maybe time variant proportional costs for devices that might be always
committed (see [`skip_proportional_cost`](@ref)); their cost is booked as in
[`add_proportional_cost_to_objective!`](@ref), scaled by the component status.
Currently used for the thermal and the `(ControllableLoad, PowerLoadInterruption)` device,
formulation pairs.
"""
function add_proportional_cost_maybe_time_variant!(
    container::OptimizationContainer,
    ::Type{U},
    devices::Union{Vector{T}, IS.FlattenIteratorWrapper{T}},
    ::Type{V},
) where {
    T <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    for d in devices
        add_proportional_cost_maybe_time_variant_per_device!(container, U, d, V)
    end
    return
end

"""
Extension point: add the maybe time variant proportional cost of one device to the
objective. A downstream package reads the operation cost of the device and calls
[`add_proportional_cost_maybe_time_variant_to_objective!`](@ref).
"""
function add_proportional_cost_maybe_time_variant_per_device!(
    ::OptimizationContainer,
    ::Type{U},
    ::C,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    error(
        "add_proportional_cost_maybe_time_variant_per_device! is not implemented for $C, $U and $V",
    )
end

"""
Add the maybe time variant proportional cost of `d` to the objective. `op_cost` is the
operation cost of `d`; `proportional_cost` gives the cost term at each time step.
"""
function add_proportional_cost_maybe_time_variant_to_objective!(
    container::OptimizationContainer,
    ::Type{U},
    d::C,
    op_cost,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    multiplier = objective_function_multiplier(U, V)
    # Same dt scaling as the time-invariant proportional path above.
    dt = _proportional_cost_dt(container, U)
    name = get_name(d)
    add_as_time_variant = is_time_variant_proportional(op_cost)
    skip = skip_proportional_cost(d, U)
    statuses = get_component_statuses(container, C)
    for t in get_time_steps(container)
        cost_term = proportional_cost(container, op_cost, U, d, V, t)
        iszero(cost_term) && continue
        rate = cost_term * multiplier * dt

        if skip
            # Always committed: booked in FixedCostExpression at the active steps only,
            # outside the objective. A time-variant rate is logged, so the reset before
            # an in-place update removes it.
            active_rate = rate * get_component_status(statuses, name, t)
            iszero(active_rate) && continue
            if add_as_time_variant
                add_variant_cost_to_expression!(
                    container, FixedCostExpression, active_rate, C, name, t)
            else
                add_cost_to_expression!(
                    container, FixedCostExpression, active_rate, C, name, t)
            end
        else
            variable = get_variable(container, U, C)[name, t]
            if add_as_time_variant
                add_cost_term_variant!(
                    container, variable, rate, FixedCostExpression, C, name, t)
            else
                add_cost_term_invariant!(
                    container, variable, rate, FixedCostExpression, C, name, t)
            end
        end
    end
    return
end
