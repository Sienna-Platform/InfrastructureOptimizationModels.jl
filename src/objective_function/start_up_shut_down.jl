# ideally would define in POM, but put here for now.
"Parameter to define startup cost time series"
struct StartupCostParameter <: ObjectiveFunctionParameter end

"Parameter to define shutdown cost time series"
struct ShutdownCostParameter <: ObjectiveFunctionParameter end

# The shutdown cost is a Float64 or a LinearCurve whose proportional term is the cost.
_shutdown_cost_value(x::Float64) = x
_shutdown_cost_value(x::IS.LinearCurve) = IS.get_proportional_term(x)

# Function barrier: the loop specializes on the concrete type of `variable`.
function _add_cost_term_steps!(
    container::OptimizationContainer,
    variable::AbstractArray,
    rate::Float64,
    ::Type{E},
    ::Type{C},
    name::String,
) where {E <: ExpressionType, C <: IS.InfrastructureSystemsComponent}
    for t in get_time_steps(container)
        add_cost_term_invariant!(container, variable[name, t], rate, E, C, name, t)
    end
    return
end

#################################################################################
# Shutdown cost
#################################################################################

"""
Add shut-down costs for `devices` to the objective in `container` for variable type `U`
under device formulation `V`.

Skips devices for which [`skip_variable`](@ref)`(U, d, V)` is `true`, and delegates each
remaining device to [`add_shut_down_cost_per_device!`](@ref).
"""
function add_shut_down_cost!(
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
        skip_variable(U, d, V) && continue
        add_shut_down_cost_per_device!(container, U, d, V)
    end
    return
end

"""
Extension point: add the shut-down cost of one device to the objective. A downstream
package reads the operation cost of the device and calls
[`add_shut_down_cost_to_objective!`](@ref) or
[`add_shut_down_cost_time_series_to_objective!`](@ref).
"""
function add_shut_down_cost_per_device!(
    ::OptimizationContainer,
    ::Type{U},
    ::C,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    error("add_shut_down_cost_per_device! is not implemented for $C, $U and $V")
end

"""
Add a static shut-down cost of `component` to the objective. `shut_down` is a `Float64`
or an [`InfrastructureSystems.LinearCurve`](@extref) whose proportional term is the cost.
"""
function add_shut_down_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{U},
    component::C,
    shut_down::Union{Float64, IS.LinearCurve},
    ::Type{V},
) where {
    U <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    V <: AbstractDeviceFormulation,
}
    cost_term = _shutdown_cost_value(shut_down)
    iszero(cost_term) && return
    rate = cost_term * objective_function_multiplier(U, V)
    name = get_name(component)
    variable = get_variable(container, U, C)
    _add_cost_term_steps!(container, variable, rate, ShutDownCostExpression, C, name)
    return
end

"""
Add the shut-down cost of `component` to the objective from the
[`ShutdownCostParameter`](@ref) time series.
"""
function add_shut_down_cost_time_series_to_objective!(
    container::OptimizationContainer,
    ::Type{U},
    component::C,
    ::Type{V},
) where {
    U <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    V <: AbstractDeviceFormulation,
}
    multiplier = objective_function_multiplier(U, V)
    name = get_name(component)
    param = get_parameter_array(container, ShutdownCostParameter, C)
    mult = get_parameter_multiplier_array(container, ShutdownCostParameter, C)
    variable = get_variable(container, U, C)
    _add_shut_down_cost_time_series_steps!(
        container, variable, param, mult, multiplier, C, name)
    return
end

function _add_shut_down_cost_time_series_steps!(
    container::OptimizationContainer,
    variable::AbstractArray,
    param::AbstractArray,
    mult::AbstractArray,
    multiplier::Real,
    ::Type{C},
    name::String,
) where {C <: IS.InfrastructureSystemsComponent}
    for t in get_time_steps(container)
        cost_term = param[name, t] * mult[name, t]
        iszero(cost_term) && continue
        rate = cost_term * multiplier
        add_cost_term_variant!(
            container, variable[name, t], rate, ShutDownCostExpression, C, name, t)
    end
    return
end

#################################################################################
# Startup cost
#################################################################################

"""
Add start-up costs for `devices` to the objective in `container` for variable type `U`
under device formulation `V`.

Skips devices for which [`skip_variable`](@ref)`(U, d, V)` is `true`, and delegates each
remaining device to [`add_start_up_cost_per_device!`](@ref).
"""
function add_start_up_cost!(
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
        skip_variable(U, d, V) && continue
        add_start_up_cost_per_device!(container, U, d, V)
    end
    return
end

"""
Extension point: add the start-up cost of one device to the objective. A downstream
package reads the operation cost of the device and calls
[`add_start_up_cost_to_objective!`](@ref) or
[`add_start_up_cost_time_series_to_objective!`](@ref).
"""
function add_start_up_cost_per_device!(
    ::OptimizationContainer,
    ::Type{U},
    ::C,
    ::Type{V},
) where {
    C <: IS.InfrastructureSystemsComponent,
    U <: VariableType,
    V <: AbstractDeviceFormulation,
}
    error("add_start_up_cost_per_device! is not implemented for $C, $U and $V")
end

"""
Add a static start-up cost of `component` to the objective. `start_up` is a `Float64`, a
`NamedTuple` or a `StartUpStages`; `start_up_cost` maps it to the cost term.
"""
function add_start_up_cost_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::C,
    start_up,
    ::Type{U},
) where {
    T <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    U <: AbstractDeviceFormulation,
}
    cost_term = start_up_cost(start_up, C, T, U)
    iszero(cost_term) && return
    rate = cost_term * objective_function_multiplier(T, U)
    name = get_name(component)
    variable = get_variable(container, T, C)
    _add_cost_term_steps!(container, variable, rate, StartUpCostExpression, C, name)
    return
end

"""
Add the start-up cost of `component` to the objective from the
[`StartupCostParameter`](@ref) time series.
"""
function add_start_up_cost_time_series_to_objective!(
    container::OptimizationContainer,
    ::Type{T},
    component::C,
    ::Type{U},
) where {
    T <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    U <: AbstractDeviceFormulation,
}
    multiplier = objective_function_multiplier(T, U)
    name = get_name(component)
    param = get_parameter_array(container, StartupCostParameter, C)
    mult = get_parameter_multiplier_array(container, StartupCostParameter, C)
    variable = get_variable(container, T, C)
    _add_start_up_cost_time_series_steps!(
        container, variable, param, mult, multiplier, C, T, U, name)
    return
end

function _add_start_up_cost_time_series_steps!(
    container::OptimizationContainer,
    variable::AbstractArray,
    param::AbstractArray,
    mult::AbstractArray,
    multiplier::Real,
    ::Type{C},
    ::Type{T},
    ::Type{U},
    name::String,
) where {
    C <: IS.InfrastructureSystemsComponent,
    T <: VariableType,
    U <: AbstractDeviceFormulation,
}
    for t in get_time_steps(container)
        # Broadcast so Tuple-valued parameters (for multi-start formulations) work
        # alongside Float64-valued ones.
        raw_startup_cost = param[name, t] .* mult[name, t]
        cost_term = start_up_cost(raw_startup_cost, C, T, U)
        iszero(cost_term) && continue
        rate = cost_term * multiplier
        add_cost_term_variant!(
            container, variable[name, t], rate, StartUpCostExpression, C, name, t)
    end
    return
end
