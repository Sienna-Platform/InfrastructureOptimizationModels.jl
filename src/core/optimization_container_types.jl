abstract type AbstractOptimizationContainer end

abstract type OptimizationKeyType end
abstract type VariableType <: OptimizationKeyType end
abstract type ConstraintType <: OptimizationKeyType end
abstract type AuxVariableType <: OptimizationKeyType end
abstract type ParameterType <: OptimizationKeyType end
abstract type InitialConditionType <: OptimizationKeyType end
abstract type ExpressionType <: OptimizationKeyType end

abstract type ObjectiveFunctionParameter <: ParameterType end

"Parameter whose values are read from a time series."
abstract type TimeSeriesParameter <: ParameterType end

"""
Optimization Container construction stage
"""
abstract type ConstructStage end

struct ArgumentConstructStage <: ConstructStage end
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

convert_output_to_natural_units(::Type{<:OptimizationKeyType}) = false

should_write_resulting_value(::Type{<:VariableType}) = true
should_write_resulting_value(::Type{<:ConstraintType}) = true
should_write_resulting_value(::Type{<:AuxVariableType}) = true
should_write_resulting_value(::Type{<:ExpressionType}) = false
# TODO: Piecewise linear parameter are broken to write
should_write_resulting_value(::Type{<:ParameterType}) = false
