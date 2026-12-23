"""
Extension point: Add parameters to the [`OptimizationContainer`](@ref).
Concrete implementations are in `PowerOperationsModels`.
"""
function add_parameters!(
    ::OptimizationContainer,
    ::Type{T},
    devices::U,
    model::DeviceModel{D, W},
) where {
    T <: ParameterType,
    U <: Union{Vector{D}, IS.FlattenIteratorWrapper{D}},
    W <: AbstractDeviceFormulation,
} where {D <: IS.InfrastructureSystemsComponent}
    error(
        "add_parameters! not implemented for parameter type $T, device type $D with formulation $W. Implement this method in PowerOperationsModels.",
    )
end

###############################
###### get_foo functions ######
###############################

# stuff associated to a formulation: attributes, time series names
"""
    get_default_attributes(::Type{U}, ::Type{F}) -> Dict{String, Any}

Extension point: Return the default attributes dictionary (`Dict{String, Any}`) for the
`(component_type, formulation_type)` pair `(U, F)`.

[`DeviceModel`](@ref) and [`ServiceModel`](@ref) invoke this method automatically at
construction time and merge any user-supplied `attributes` onto the returned defaults, so
callers only need to pass keys they wish to override. Downstream packages specialize this
method per `(component_type, formulation_type)` pair.
"""
function get_default_attributes(
    ::Type{U},
    ::Type{F},
) where {U <: IS.InfrastructureSystemsComponent, F <: AbstractDeviceFormulation}
    return Dict{String, Any}()
end

"""
    get_default_time_series_names(::Type{U}, ::Type{F}) -> Dict{Type{<:TimeSeriesParameter}, String}

Extension point: Return the default mapping (`Dict{Type{<:TimeSeriesParameter}, String}`)
from [`TimeSeriesParameter`](@ref) subtypes to time series names for the
`(component_type, formulation_type)` pair `(U, F)`.

[`DeviceModel`](@ref) and [`ServiceModel`](@ref) invoke this method automatically at
construction time when `time_series_names` is not supplied. Downstream packages specialize
this method per `(component_type, formulation_type)` pair.
"""
function get_default_time_series_names(
    ::Type{U},
    ::Type{F},
) where {U <: IS.InfrastructureSystemsComponent, F <: AbstractDeviceFormulation}
    return Dict{Type{<:ParameterType}, String}()
end

# variable properties, for device or service formulation
"""
Extension point: Is the variable binary/integer?
"""
function get_variable_binary(
    ::Type{T},
    ::Type{U},
    ::Type{F},
) where {
    T <: VariableType,
    U <: IS.InfrastructureSystemsComponent,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    error("`get_variable_binary` not implemented for $T and $U (with formulation $F).")
end

"""
Extension point: Get variable lower bound.
"""
get_variable_lower_bound(
    ::Type{<:VariableType},
    ::IS.InfrastructureSystemsComponent,
    ::Type{<:Union{AbstractDeviceFormulation, AbstractServiceFormulation}},
) = nothing

"""
Extension point: Get variable upper bound.
"""
get_variable_upper_bound(
    ::Type{<:VariableType},
    ::IS.InfrastructureSystemsComponent,
    ::Type{<:Union{AbstractDeviceFormulation, AbstractServiceFormulation}},
) = nothing

"""
Extension point: whether [`add_variables!`](@ref) creates no variable for this device. A skipped
device is left off the variable container's axis.
"""
skip_variable(::Type{<:VariableType}, ::IS.InfrastructureSystemsComponent, ::Type) = false

"""
Extension point: Get variable warm start value.
"""
get_variable_warm_start_value(
    ::Type{<:VariableType},
    ::IS.InfrastructureSystemsComponent,
    ::Type{<:Union{AbstractDeviceFormulation, AbstractServiceFormulation}},
) = nothing

###############################
###### Proportional Cost ######
###############################

"""
Extension point: Get proportional cost term from operation cost data.
Non-time-varying signature - returns a single cost value for all time steps.
"""
function proportional_cost(
    ::O,
    ::Type{V},
    ::C,
    ::Type{F},
) where {
    O <: IS.DeviceParameter,
    V <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    F <: AbstractDeviceFormulation,
}
    error(
        "proportional cost not implemented for non-time-varying case for cost type $O, variable type $V, component type $C, formulation $F.",
    )
end

"""
Extension point: Get proportional cost term from operation cost data.
Time-varying signature - may return different values per time step.
"""
function proportional_cost(
    ::OptimizationContainer,
    ::O,
    ::Type{V},
    ::C,
    ::Type{F},
    ::Int,
) where {
    O <: IS.DeviceParameter,
    V <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    F <: AbstractDeviceFormulation,
}
    error(
        "proportional cost not implemented for time-varying case for cost type $O, variable type $V, component type $C, formulation $F.",
    )
end

"""
Extension point: Check if proportional cost term is time-variant.
Returns true if the cost should be added to the variant objective expression.
"""
is_time_variant_proportional(::IS.DeviceParameter) = false

"""
Extension point: whether to skip adding proportional cost for a given device.

For thermals, POM skips must-run units.
"""
skip_proportional_cost(d::IS.InfrastructureSystemsComponent) = false

"""
Extension point: downstream packages override this method to skip the proportional cost of one variable type. The default calls the one-argument form.
"""
skip_proportional_cost(d::IS.InfrastructureSystemsComponent, ::Type{<:VariableType}) =
    skip_proportional_cost(d)

"""
Ramp slacks are priced per unit of slack used, also for always-committed components: a
penalty booked as a constant would leave the ramp limits unpriced.
"""
skip_proportional_cost(
    ::IS.InfrastructureSystemsComponent,
    ::Type{<:Union{RateofChangeConstraintSlackUp, RateofChangeConstraintSlackDown}},
) = false

"""
Extension point: whether a variable's proportional cost is a per-hour rate, multiplied by
the step length in hours. Return `false` for variables whose value already grows with the
step length, so their cost applies once per step.
"""
cost_scales_with_resolution(::Type{<:VariableType}) = true

# A ramp slack is the change over one step beyond the ramp limit (rate times step length),
# so it already grows with the step and its penalty applies once per step.
cost_scales_with_resolution(
    ::Type{<:Union{RateofChangeConstraintSlackUp, RateofChangeConstraintSlackDown}},
) = false

###############################
#### System query stubs #######
###############################
# Extension points for querying a system object. POM provides methods for
# PSY.System; tests provide methods for MockSystem. IOM reads sys.data only in
# code marked "TODO TS refactor".

# TODO TS refactor:
"Extension point: counts summary of time series on the system."
function get_time_series_counts end

# TODO TS refactor:
"Extension point: counts by component type of time series on the system."
function get_time_series_counts_by_type end

# TODO TS refactor:
"Extension point: forecast interval configured on the system."
function get_forecast_interval end

# TODO TS refactor:
"Extension point: summary table of forecasts on the system."
function get_forecast_summary_table end

# TODO TS refactor:
"Extension point: transform single time series into deterministic forecasts on the system."
function transform_single_time_series! end

"Extension point: get components of type `T` in a subsystem of the system."
function get_subsystem_components end

###############################
###### Start-up Cost ##########
###############################

"""
Extension point: Convert raw startup cost to a scalar value.
Device-specific implementations (e.g., for StartUpStages, MultiStartVariable) are in POM.
"""
function start_up_cost(
    cost::Any, # could be NamedTuple, StartUpStages, AffExpr, or Float.
    ::Type{T},
    ::Type{V},
    ::Type{F},
) where {
    T <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: AbstractDeviceFormulation,
}
    error(
        "start_up_cost not implemented for cost type $(typeof(cost)), device type $T, " *
        "variable type $V, formulation $F.",
    )
end

"""
    calculate_aux_variable_value!(container, key, system, context::AbstractSolveContext)
    calculate_aux_variable_value!(container, key, system, data::AbstractEvaluationData)

Extension point: Calculate auxiliary variable values.
Concrete implementations in PowerOperationsModels for specific aux variable types.

A standalone aux variable gets the [`AbstractSolveContext`](@ref) of the solve
as the fourth argument.
An evaluator-bound aux variable gets the [`AbstractEvaluationData`](@ref) that
produced it as the fourth argument.
Both forms have the same name and the same number of arguments.
Thus each method must give a type to its fourth argument.
"""
function calculate_aux_variable_value! end

"""
Extension point: Check if an auxiliary variable type is produced by an external
evaluator (see [`AbstractEvaluator`](@ref)). Default: false. Override in `PowerOperationsModels` for
evaluator-bound aux variable subtypes.

Each aux variable of such a type must also be bound to the one evaluator that produces it
with [`bind_aux_variable!`](@ref). `check_optimization_container` errors if it is not.
"""
is_from_evaluator(::Type{<:AuxVariableType}) = false

"""
    add_evaluator_aux_variables!(container, T::DataType, data::AbstractEvaluationData, system)

Extension point: add the aux variables that the evaluator registered under `T` produces,
and bind each one with [`bind_aux_variable!`](@ref).
The domain package calls it after it stores `data` with [`add_evaluation_data!`](@ref).
Each evaluation data type must implement it.
"""
function add_evaluator_aux_variables!(
    ::OptimizationContainer,
    T::DataType,
    data::AbstractEvaluationData,
    ::Any,
)
    error(
        "`add_evaluator_aux_variables!` not implemented for evaluator $T with data $(typeof(data)).",
    )
end

"""
Extension point: Get minimum and maximum bounds for a given component, constraint type, and device formulation.
For the ramp constraints, the method must return a `MinMax` (`(min = ..., max = ...)` with
`Float64` values). The ramp builders assert this type.
"""
function get_min_max_bounds(
    component::IS.InfrastructureSystemsComponent,
    ::Type{T},
    ::Type{F},
) where {T <: ConstraintType, F <: AbstractDeviceFormulation}
    error(
        "`get_min_max_bounds` not implemented for component $(typeof(component)), \
        constraint $T, formulation $F. Implement it in the downstream package (e.g. POM).",
    )
end

"""
Extension point: `true` when `component` has ramp limits for the constraint `T` under the
formulation `W`. The ramp builders skip a component that returns `false`.
"""
function has_ramp_limits(
    component::IS.InfrastructureSystemsComponent,
    ::Type{T},
    ::Type{W},
) where {T <: ConstraintType, W <: AbstractDeviceFormulation}
    error(
        "`has_ramp_limits` not implemented for component $(typeof(component)), \
        constraint $T, formulation $W. Implement it in the downstream package (e.g. POM).",
    )
end

"""
Extension point: the ramp limits `(up, down)` of `component` for the constraint `T` under the
formulation `W`, per minute on the system base. The ramp builders call it only when
[`has_ramp_limits`](@ref) is `true`. The method must return an `UpDown`
(`(up = ..., down = ...)` with `Float64` values). The ramp builders assert this type.
"""
function get_ramp_limits(
    component::IS.InfrastructureSystemsComponent,
    ::Type{T},
    ::Type{W},
) where {T <: ConstraintType, W <: AbstractDeviceFormulation}
    error(
        "`get_ramp_limits` not implemented for component $(typeof(component)), \
        constraint $T, formulation $W. Implement it in the downstream package (e.g. POM).",
    )
end

"""
Extension point: the `(min, max)` bounds of the variable `V` of `component` under the
formulation `F`. The quadratic cost code reads them to check that the cost is monotonic.
"""
function get_variable_cost_bounds(
    ::Type{V},
    component::IS.InfrastructureSystemsComponent,
    ::Type{F},
) where {V <: VariableType, F <: AbstractDeviceFormulation}
    error(
        "`get_variable_cost_bounds` not implemented for component $(typeof(component)), \
        variable $V, formulation $F. Implement it in the downstream package (e.g. POM).",
    )
end

"""
Per-step minimum and maximum bounds of `device` for the constraint `T`, as two vectors over
the time steps. The default repeats [`get_min_max_bounds`](@ref) at every step. A formulation
whose bounds change by step implements this method. [`fill_slacked_range_constraints!`](@ref)
still reads the static [`get_min_max_bounds`](@ref) (branch ratings only), so it has no
per-step bounds.
"""
function get_min_max_bound_values(
    container::OptimizationContainer,
    ::Type{T},
    device::V,
    ::DeviceModel{V, W},
) where {
    T <: ConstraintType,
    V <: IS.InfrastructureSystemsComponent,
    W <: AbstractDeviceFormulation,
}
    limits = get_min_max_bounds(device, T, W)
    n = length(get_time_steps(container))
    return (min = fill(Float64(limits.min), n), max = fill(Float64(limits.max), n))
end

"""
Extension point: variable cost.

A downstream package gives a method for its cost types. Storage devices map
`ActivePower{In/Out}` to the charge or discharge variable cost.
"""
function variable_cost(
    cost::IS.DeviceParameter,
    ::Type{U},
    ::Type{C},
    ::Type{V},
) where {
    U <: VariableType,
    C <: IS.InfrastructureSystemsComponent,
    V <: AbstractDeviceFormulation,
}
    error("variable_cost is not implemented for $(typeof(cost)), $C, $U and $V")
end

variable_cost(
    ::Nothing,
    ::Type{<:VariableType},
    ::Type{<:IS.InfrastructureSystemsComponent},
    ::Type{<:AbstractDeviceFormulation},
) = 0.0

"""
Extension point: get the [`InitialConditionType`](@ref) for a given constraint, device, and formulation.
Concrete implementations in POM. Used for ramp constraints.
"""
_get_initial_condition_type(
    X::Type{<:ConstraintType},
    Y::Type{<:IS.InfrastructureSystemsComponent},
    Z::Type{<:AbstractDeviceFormulation},
) = error("`_get_initial_condition_type` not implemented for $X , $Y and $Z")

"""
    update_container_parameter_values!(optimization_container, model, key, input)

Update parameter values in the [`OptimizationContainer`](@ref) from the given input data.
This is an extension point — concrete implementations should be defined in
`PowerOperationsModels` (or `PowerSimulations` for simulation-specific variants).

The simulation calls it for each parameter key of a model at every step, after
[`update_model_parameters!`](@ref).
"""
function update_container_parameter_values! end

"""
Component type associated with network duals. Returns [`PowerSystems.ACBus`](@extref) when
passed in `nothing`. Only called in a single spot in [`add_constraint_dual!`](@ref) for the
[`NetworkModel`](@ref).
"""
function component_for_network_dual end
