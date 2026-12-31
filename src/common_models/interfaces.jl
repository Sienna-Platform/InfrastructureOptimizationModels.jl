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
Extension point: whether the proportional cost of a device that has the variable `U` is
fixed, such as for a unit that is always on. [`add_linear_cost!`](@ref) then adds it to the
cost expression and not to the objective. A device without the variable needs no method, see
[`skip_variable`](@ref).
"""
skip_proportional_cost(::IS.InfrastructureSystemsComponent, ::Type{<:VariableType}) = false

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
Extension point: the `(min, max)` bounds of the variable or expression `V` of `component`
under the formulation `F`. The quadratic cost code reads them to check that the cost is
monotonic.
"""
function get_variable_cost_bounds(
    ::Type{V},
    component::IS.InfrastructureSystemsComponent,
    ::Type{F},
) where {V <: Union{VariableType, ExpressionType}, F <: AbstractDeviceFormulation}
    error(
        "`get_variable_cost_bounds` not implemented for component $(typeof(component)), \
        variable $V, formulation $F. Implement it in the downstream package (e.g. POM).",
    )
end

"""
The bounds with the container. Add a method if a bound comes from a parameter. The default
is the form with no container.
"""
get_variable_cost_bounds(
    ::OptimizationContainer,
    ::Type{V},
    component::IS.InfrastructureSystemsComponent,
    ::Type{F},
) where {V <: Union{VariableType, ExpressionType}, F <: AbstractDeviceFormulation} =
    get_variable_cost_bounds(V, component, F)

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
