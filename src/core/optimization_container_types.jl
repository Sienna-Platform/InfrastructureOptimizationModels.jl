abstract type AbstractOptimizationContainer end

abstract type OptimizationKeyType end

"""
Abstract supertype for all decision variable types stored in an [`OptimizationContainer`](@ref)
and indexed by [`VariableKey`](@ref).
"""
abstract type VariableType <: OptimizationKeyType end

"""
Abstract supertype for all constraint types stored in an [`OptimizationContainer`](@ref)
and indexed by [`ConstraintKey`](@ref).
"""
abstract type ConstraintType <: OptimizationKeyType end

"""
Abstract supertype for all auxiliary variable types stored in an [`OptimizationContainer`](@ref)
and indexed by [`AuxVarKey`](@ref).
"""
abstract type AuxVariableType <: OptimizationKeyType end

"""
Abstract supertype for all parameter types stored in an [`OptimizationContainer`](@ref)
and indexed by [`ParameterKey`](@ref).
"""
abstract type ParameterType <: OptimizationKeyType end

"""
Abstract supertype for all initial condition types stored in an [`OptimizationContainer`](@ref).
"""
abstract type InitialConditionType <: OptimizationKeyType end

"""
Abstract supertype for all expression types stored in an [`OptimizationContainer`](@ref)
and indexed by [`ExpressionKey`](@ref).
"""
abstract type ExpressionType <: OptimizationKeyType end

abstract type ObjectiveFunctionParameter <: ParameterType end

"Parameter whose values are read from a time series."
abstract type TimeSeriesParameter <: ParameterType end

"""
[`OptimizationContainer`](@ref) construction stage.
"""
abstract type ConstructStage end

"""
First [`OptimizationContainer`](@ref) construction stage, during which variables, parameters,
and expressions are allocated before constraints and objective terms are built.

See also [`ModelConstructStage`](@ref).
"""
struct ArgumentConstructStage <: ConstructStage end

"""
Second [`OptimizationContainer`](@ref) construction stage, during which constraints and
objective terms are constructed using the arguments allocated in [`ArgumentConstructStage`](@ref).
"""
struct ModelConstructStage <: ConstructStage end

abstract type AbstractModelStoreParams end

"""
Abstract type for Device Formulations (a.k.a Models).
Subtypes define how a particular device type is represented in the optimization problem
and are paired with component types in a [`DeviceModel`](@ref). Downstream packages such as
`PowerOperationsModels` define concrete subtypes.
"""
abstract type AbstractDeviceFormulation end

"""
Abstract type for Service Formulations.
Subtypes define how services are represented in the optimization problem and are paired with
service types in a [`ServiceModel`](@ref). Downstream packages such as
`PowerOperationsModels` define concrete subtypes.
"""
abstract type AbstractServiceFormulation end

"""
Abstract type for HVDC Network Model Formulations.
Subtypes define how HVDC networks are modeled (e.g., transport, voltage dispatch) and are
attached to a [`NetworkModel`](@ref). Downstream packages such as `PowerOperationsModels`
define concrete subtypes.
"""
abstract type AbstractHVDCNetworkModel end

"""
Return `true` if outputs for the given key type or [`OptimizationContainerKey`](@ref) should
be converted from per-unit to natural units when exported. Defaults to `false`.
"""
convert_output_to_natural_units(::Type{<:OptimizationKeyType}) = false

"""
Return `true` if values for the given key type or [`OptimizationContainerKey`](@ref) should
be written to outputs after solving. Defaults to `true` for [`VariableType`](@ref),
[`ConstraintType`](@ref), and [`AuxVariableType`](@ref), and `false` for
[`ExpressionType`](@ref) and [`ParameterType`](@ref).
"""
should_write_resulting_value(::Type{<:VariableType}) = true
should_write_resulting_value(::Type{<:ConstraintType}) = true
should_write_resulting_value(::Type{<:AuxVariableType}) = true
should_write_resulting_value(::Type{<:ExpressionType}) = false
# TODO: Piecewise linear parameter are broken to write
should_write_resulting_value(::Type{<:ParameterType}) = false
