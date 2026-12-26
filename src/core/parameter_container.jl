#################################################################################
# Parameter Attributes - metadata types for parameter containers
#################################################################################

abstract type ParameterAttributes end

struct NoAttributes <: ParameterAttributes end

struct TimeSeriesAttributes{T <: IS.TimeSeriesData} <: ParameterAttributes
    name::String
    component_name_to_ts_uuid::Dict{String, String}
    subsystem::Base.RefValue{String}
end

function TimeSeriesAttributes(
    ::Type{T},
    name::String,
    component_name_to_ts_uuid = Dict{String, String}(),
) where {T <: IS.TimeSeriesData}
    return TimeSeriesAttributes{T}(
        name,
        component_name_to_ts_uuid,
        Base.RefValue{String}(""),
    )
end

get_time_series_type(::TimeSeriesAttributes{T}) where {T <: IS.TimeSeriesData} = T
get_time_series_name(attr::TimeSeriesAttributes) = attr.name

get_subsystem(attr::TimeSeriesAttributes) = attr.subsystem[]
function set_subsystem!(attr::TimeSeriesAttributes, val::String)
    attr.subsystem[] = val
    return
end
set_subsystem!(::TimeSeriesAttributes, ::Nothing) = nothing

function add_component_name!(attr::TimeSeriesAttributes, name::String, uuid::String)
    if haskey(attr.component_name_to_ts_uuid, name)
        throw(ArgumentError("$name is already stored"))
    end

    attr.component_name_to_ts_uuid[name] = uuid
    return
end

get_component_names(attr::TimeSeriesAttributes) = keys(attr.component_name_to_ts_uuid)
function _get_ts_uuid(attr::TimeSeriesAttributes, name::String)
    if !haskey(attr.component_name_to_ts_uuid, name)
        throw(
            ArgumentError(
                "No time series UUID found for in attributes for component $name: available names are $(keys(attr.component_name_to_ts_uuid))",
            ),
        )
    end
    return attr.component_name_to_ts_uuid[name]
end

struct VariableValueAttributes{T <: OptimizationContainerKey} <: ParameterAttributes
    attribute_key::T
    attribute_key_string::String
    affected_keys::Set{OptimizationContainerKey}
end

function VariableValueAttributes(key::T) where {T <: OptimizationContainerKey}
    return VariableValueAttributes{T}(
        key,
        encode_key_as_string(key),
        Set{OptimizationContainerKey}(),
    )
end

get_attribute_key(attr::VariableValueAttributes) = attr.attribute_key
get_attribute_key_string(attr::VariableValueAttributes) = attr.attribute_key_string

struct CostFunctionAttributes{T} <: ParameterAttributes
    variable_types::Tuple{Vararg{Type}}
    variable_types_string::String
    sos_status::SOSStatusVariable.Value
    uses_compact_power::Bool
end

function CostFunctionAttributes{T}(
    variable_types::Tuple{Vararg{Type}},
    sos_status::SOSStatusVariable.Value,
    uses_compact_power::Bool,
) where {T}
    return CostFunctionAttributes{T}(
        variable_types,
        join(strip_module_name.(variable_types), ","),
        sos_status,
        uses_compact_power,
    )
end

get_sos_status(attr::CostFunctionAttributes) = attr.sos_status
get_variable_types(attr::CostFunctionAttributes) = attr.variable_types
get_variable_types_string(attr::CostFunctionAttributes) = attr.variable_types_string
get_uses_compact_power(attr::CostFunctionAttributes) = attr.uses_compact_power

struct EventParametersAttributes{
    T <: IS.SupplementalAttribute,
    U <: ParameterType,
} <: ParameterAttributes
end

function EventParametersAttributes(
    ::Type{T},
    ::Type{U},
) where {T <: IS.SupplementalAttribute, U <: ParameterType}
    return EventParametersAttributes{T, U}()
end

function get_param_type(
    ::EventParametersAttributes{T, U},
) where {T <: IS.SupplementalAttribute, U <: ParameterType}
    return U
end

function get_attribute_type(
    ::EventParametersAttributes{T, U},
) where {T <: IS.SupplementalAttribute, U <: ParameterType}
    return T
end

#################################################################################
# Parameter Container - holds parameter arrays and their attributes
#################################################################################

struct ParameterContainer{T <: AbstractArray, U <: AbstractArray, A <: ParameterAttributes}
    attributes::A
    parameter_array::T
    multiplier_array::U
end

function ParameterContainer(parameter_array, multiplier_array)
    return ParameterContainer(NoAttributes(), parameter_array, multiplier_array)
end

get_parameter_array(c::ParameterContainer) = c.parameter_array
# Underlying dense storage of the parameter array. `parent` on a JuMP `DenseAxisArray`
# returns the array itself, so reach for `.data` directly to bypass the axis-keyed lookup.
# Restricted to dense storage: `SparseAxisArray` has no `.data` field.
get_parameter_array_data(c::ParameterContainer{<:DenseAxisArray}) =
    get_parameter_array(c).data
get_multiplier_array(c::ParameterContainer) = c.multiplier_array
# Same shortcut for the multiplier array — used by the integer-indexed fast path.
get_multiplier_array_data(c::ParameterContainer{<:Any, <:DenseAxisArray}) =
    get_multiplier_array(c).data
get_attributes(c::ParameterContainer) = c.attributes
Base.length(c::ParameterContainer) = length(c.parameter_array)
Base.size(c::ParameterContainer) = size(c.parameter_array)

function get_column_names(key::ParameterKey, c::ParameterContainer)
    return get_column_names_from_axis_array(key, get_multiplier_array(c))
end

#################################################################################
# Parameter value calculation methods
#################################################################################

function calculate_parameter_values(container::ParameterContainer)
    return calculate_parameter_values(
        container.attributes,
        container.parameter_array,
        container.multiplier_array,
    )
end

function calculate_parameter_values(
    attributes::ParameterAttributes,
    param_array::DenseAxisArray,
    multiplier_array::DenseAxisArray,
)
    return get_parameter_values(attributes, param_array, multiplier_array) .*
           multiplier_array
end

function calculate_parameter_values(
    ::ParameterAttributes,
    param_array::SparseAxisArray,
    multiplier_array::SparseAxisArray,
)
    # jump_value before to_matrix: the matrix is Float64, so VariableRef-backed
    # parameter arrays (recurrent builds) must be resolved to values first.
    p_array = to_matrix(jump_value.(param_array))
    m_array = to_matrix(multiplier_array)
    return p_array .* m_array
end

function get_parameter_column_refs(container::ParameterContainer, column::AbstractString)
    return get_parameter_column_refs(
        container.attributes,
        container.parameter_array,
        column,
    )
end

function get_parameter_column_refs(::ParameterAttributes, param_array, column)
    return param_array
end

function get_parameter_column_refs(
    attributes::TimeSeriesAttributes{T},
    param_array::DenseAxisArray,
    column,
) where {T <: IS.TimeSeriesData}
    expand_ixs((_get_ts_uuid(attributes, column),), param_array)
    return param_array[expand_ixs((_get_ts_uuid(attributes, column),), param_array)...]
end

function get_parameter_column_values(container::ParameterContainer, column::AbstractString)
    return jump_value.(get_parameter_column_refs(container, column))
end

function get_parameter_values(container::ParameterContainer)
    return get_parameter_values(
        container.attributes,
        container.parameter_array,
        container.multiplier_array,
    )
end

# TODO: SparseAxisArray versions of these functions

function get_parameter_values(
    ::ParameterAttributes,
    param_array::DenseAxisArray,
    multiplier_array::DenseAxisArray,
)
    # Return raw values; the multiplier is applied once by `calculate_parameter_values`.
    return jump_value.(param_array)
end

function get_parameter_values(
    attr::EventParametersAttributes,
    param_array::DenseAxisArray,
    multiplier_array::DenseAxisArray,
)
    return jump_value.(param_array)
end

function get_parameter_values(
    attributes::TimeSeriesAttributes{T},
    param_array::DenseAxisArray,
    multiplier_array::DenseAxisArray,
) where {T <: IS.TimeSeriesData}
    exploded_param_array = DenseAxisArray{Float64}(undef, axes(multiplier_array)...)
    for name in axes(multiplier_array)[1]
        param_col = param_array[_get_ts_uuid(attributes, name), axes(param_array)[2:end]...]
        device_axes = axes(multiplier_array)[2:end]
        exploded_param_array[name, device_axes...] = jump_value.(param_col)
    end

    return exploded_param_array
end

#################################################################################
# Parameter setting methods
#################################################################################

const ValidDataParamEltypes = Union{Float64, Tuple{Vararg{Float64}}}

function _set_parameter!(
    array::AbstractArray{T},
    ::JuMP.Model,
    value::Union{T, AbstractVector{T}},
    ixs::Tuple,
) where {T <: ValidDataParamEltypes}
    assign_maybe_broadcast!(array, value, ixs)
    return
end

function _set_parameter!(
    array::AbstractArray{JuMP.VariableRef},
    model::JuMP.Model,
    value::Union{T, AbstractVector{T}},
    ixs::Tuple,
) where {T <: ValidDataParamEltypes}
    assign_maybe_broadcast!(array, add_jump_parameter.(Ref(model), value), ixs)
    return
end

function _set_parameter!(
    array::SparseAxisArray{Union{Nothing, JuMP.VariableRef}},
    model::JuMP.Model,
    value::Union{T, AbstractVector{T}},
    ixs::Tuple,
) where {T <: ValidDataParamEltypes}
    assign_maybe_broadcast!(array, add_jump_parameter.(Ref(model), value), ixs)
    return
end

function set_multiplier!(
    container::ParameterContainer,
    multiplier::Float64,
    ixs::Vararg{Any, N},
) where {N}
    assign_maybe_broadcast!(get_multiplier_array(container), multiplier, ixs)
    return
end

function set_parameter!(
    container::ParameterContainer,
    jump_model::JuMP.Model,
    parameter::Union{ValidDataParamEltypes, AbstractVector{<:ValidDataParamEltypes}},
    ixs::Vararg{Any, N},
) where {N}
    param_array = get_parameter_array(container)
    _set_parameter!(param_array, jump_model, parameter, ixs)
    return
end

# For a caller that already holds the JuMP parameter.
function set_parameter!(
    container::ParameterContainer,
    ::JuMP.Model,
    parameter::JuMP.VariableRef,
    ixs::Vararg{Any, N},
) where {N}
    assign_maybe_broadcast!(get_parameter_array(container), parameter, ixs)
    return
end

# Fast-path setters that skip DenseAxisArray's string-keyed axis lookup. Callers pass
# `get_parameter_array_data(container)` once, then write into the underlying Array
# by integer indices. The (i, t) layout matches the canonical (component, time) axis
# order produced by the `add_*_parameter_container!` builders.
#
# 2D scalar path: covers Float64 and Tuple{Vararg{Float64}} eltypes (the latter is
# used by piecewise cost parameters whose storage is a Matrix of tuples).
@inline function _set_parameter_at!(
    parent_param::Array{T, 2},
    ::JuMP.Model,
    value::T,
    i::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    parent_param[i, t] = value
    return
end

# A recurrent build stores JuMP parameters.
@inline function _set_parameter_at!(
    parent_param::Array{JuMP.VariableRef, 2},
    jump_model::JuMP.Model,
    value::Float64,
    i::Int,
    t::Int,
)
    parent_param[i, t] = add_jump_parameter(jump_model, value)
    return
end

# 3D fast paths (parameter container with a middle additional axis, e.g. piecewise
# tranches). The supplied `value` is a length-(size(parent_param, 2)) vector that fills
# the middle axis at position (i, :, t). Eltype constrained to `ValidDataParamEltypes`
# so tuples-of-floats are also accepted (piecewise breakpoint storage).
@inline function _set_parameter_at!(
    parent_param::Array{T, 3},
    ::JuMP.Model,
    value::AbstractVector{<:T},
    i::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    @views parent_param[i, :, t] .= value
    return
end

@inline function _set_parameter_at!(
    parent_param::Array{JuMP.VariableRef, 3},
    jump_model::JuMP.Model,
    value::AbstractVector{Float64},
    i::Int,
    t::Int,
)
    for k in 1:size(parent_param, 2)
        parent_param[i, k, t] = add_jump_parameter(jump_model, value[k])
    end
    return
end

# Fast-path setters for one row of the multiplier array.

# 2D row fill: assigns `value` across the whole time slice for component `i`
# (the canonical pattern at parameter-creation time, where the multiplier is
# constant per device).
@inline function _set_multiplier_at!(
    parent_mult::Array{T, 2},
    value::T,
    i::Int,
) where {T <: ValidDataParamEltypes}
    @views parent_mult[i, :] .= value
    return
end

# 3D row fill: assigns `value` across all (tranche, time) for component `i`.
@inline function _set_multiplier_at!(
    parent_mult::Array{T, 3},
    value::T,
    i::Int,
) where {T <: ValidDataParamEltypes}
    @views parent_mult[i, :, :] .= value
    return
end

# Fast-path setters for the simulation-step parameter-VALUE update path.
# Used by `_update_parameter_values!` and `_fix_parameter_value!` overloads
# where the parameter container already exists and we are pushing new values
# into it from upstream model results or time series. Caller hoists
# `parent_param = get_parameter_array_data(parameter_container)` (and an
# optional `parent_mult` / `parent_var`) above the device loop, then writes
# by integer (i, t) — bypassing DenseAxisArray's string-keyed axis lookup.
#
# For Float64-typed storage we write directly; for `JuMP.VariableRef` storage
# we update the JuMP parameter's bound via `JuMP.fix(...; force=true)`.
@inline function _set_param_value_at!(
    parent_param::Array{T, 2},
    value::T,
    i::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    @inbounds parent_param[i, t] = value
    return
end

@inline function _set_param_value_at!(
    parent_param::Array{JuMP.VariableRef, 2},
    value::Float64,
    i::Int,
    t::Int,
)
    @inbounds JuMP.fix(parent_param[i, t], value; force = true)
    return
end

# 3D paths for piecewise-tranche updates.
@inline function _set_param_value_at!(
    parent_param::Array{T, 3},
    value::AbstractVector{<:T},
    i::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    @inbounds @views parent_param[i, :, t] .= value
    return
end

@inline function _set_param_value_at!(
    parent_param::Array{JuMP.VariableRef, 3},
    value::AbstractVector{Float64},
    i::Int,
    t::Int,
)
    @inbounds for k in 1:size(parent_param, 2)
        JuMP.fix(parent_param[i, k, t], value[k]; force = true)
    end
    return
end

_size_wrapper(value) = size(value)
_size_wrapper(::Tuple) = ()

_step_value(values::AbstractVector, t::Int) = values[t]
_step_value(value::Number, ::Int) = value

# Function barrier: Julia specializes on the types of the storage and of the values.
function _set_parameter_values!(data, jump_model, parameter, values, additional_axes, i)
    for t in axes(data, ndims(data))
        value = unwrap_for_param(parameter, _step_value(values, t), additional_axes)
        @assert _size_wrapper(value) == length.(additional_axes)
        _set_parameter_at!(data, jump_model, value, i, t)
    end
    return
end

"""
Write row `i` of `parameter`, a parameter of type `P`. `values` is one number for all time
steps, or one value for each time step. Each value goes through `unwrap_for_param`.
`multiplier` fills the same row of the multiplier array.
"""
function set_parameter_row!(
    container,
    ::Type{P},
    parameter::ParameterContainer,
    i::Int,
    values,
    multiplier::Float64,
) where {P <: ParameterType}
    additional_axes = Base.front(Base.tail(axes(get_parameter_array(parameter))))
    _set_parameter_values!(
        get_parameter_array_data(parameter),
        get_jump_model(container),
        P(),
        values,
        additional_axes,
        i,
    )
    _set_multiplier_at!(get_multiplier_array_data(parameter), multiplier, i)
    return
end
