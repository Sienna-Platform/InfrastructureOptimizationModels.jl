#################################################################################
# Parameter Attributes - metadata types for parameter containers
#################################################################################

"""
Abstract supertype for metadata attached to a [`ParameterContainer`](@ref) describing how
its parameter values are populated and updated (e.g., from time series, upstream variable
values, cost functions, or events).
"""
abstract type ParameterAttributes end

"""
Placeholder [`ParameterAttributes`](@ref) subtype for a [`ParameterContainer`](@ref) that
requires no additional metadata.
"""
struct NoAttributes <: ParameterAttributes end

"""
[`ParameterAttributes`](@ref) subtype for parameters backed by
[`InfrastructureSystems.TimeSeriesData`](@extref) of type `T`.

Tracks the time-series `name`, multiplier index, mapping from component names to time-series
UUIDs, and optional subsystem identifier.
"""
struct TimeSeriesAttributes{T <: IS.TimeSeriesData} <: ParameterAttributes
    name::String
    multiplier_id::Base.RefValue{Int}
    component_name_to_ts_uuid::Dict{String, String}
    subsystem::Base.RefValue{String}
end

function TimeSeriesAttributes(
    ::Type{T},
    name::String,
    multiplier_id::Int = 1,
    component_name_to_ts_uuid = Dict{String, String}(),
) where {T <: IS.TimeSeriesData}
    return TimeSeriesAttributes{T}(
        name,
        Base.RefValue{Int}(multiplier_id),
        component_name_to_ts_uuid,
        Base.RefValue{String}(""),
    )
end

get_time_series_type(::TimeSeriesAttributes{T}) where {T <: IS.TimeSeriesData} = T
get_time_series_name(attr::TimeSeriesAttributes) = attr.name
get_time_series_multiplier_id(attr::TimeSeriesAttributes) = attr.multiplier_id[]

"""
Return the subsystem identifier string associated with `attr` (empty string if unset).
"""
get_subsystem(attr::TimeSeriesAttributes) = attr.subsystem[]

"""
Set the subsystem identifier on `attr` (a no-op when `val` is `nothing`).
"""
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

"""
Return the collection of component names registered in `attr`.
"""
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

"""
[`ParameterAttributes`](@ref) subtype for parameters whose values are fed from another
model's [`OptimizationContainer`](@ref) entry identified by `attribute_key` (an
[`OptimizationContainerKey`](@ref) of type `T`), along with the set of `affected_keys`.
"""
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

"""
[`ParameterAttributes`](@ref) subtype for parameters storing cost-function data of type `T`
(e.g., piecewise linear or quadratic cost coefficients), recording the associated variable
types, [`SOSStatusVariable`](@ref) setting, and whether compact power representation is used.
"""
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

"""
[`ParameterAttributes`](@ref) subtype for event-driven parameters parameterized by an
[`InfrastructureSystems.SupplementalAttribute`](@extref) type `T` and a
[`ParameterType`](@ref) `U`.
"""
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

"""
Container holding a parameter array, its corresponding multiplier array, and metadata
[`ParameterAttributes`](@ref) inside an [`OptimizationContainer`](@ref).

# Fields
- `attributes::A`: Metadata describing the parameter source and update behavior
- `parameter_array::T`: Array of numeric values or `JuMP.VariableRef` parameter references
- `multiplier_array::U`: Array of per-component/per-step scaling multipliers
"""
struct ParameterContainer{T <: AbstractArray, U <: AbstractArray, A <: ParameterAttributes}
    attributes::A
    parameter_array::T
    multiplier_array::U
end

function ParameterContainer(parameter_array, multiplier_array)
    return ParameterContainer(NoAttributes(), parameter_array, multiplier_array)
end

"""
Return the underlying parameter array stored in `c`.
"""
get_parameter_array(c::ParameterContainer) = c.parameter_array
# Underlying dense storage of the parameter array. `parent` on a JuMP `DenseAxisArray`
# returns the array itself, so reach for `.data` directly to bypass the axis-keyed lookup.
# Restricted to dense storage: `SparseAxisArray` has no `.data` field.
get_parameter_array_data(c::ParameterContainer{<:DenseAxisArray}) =
    get_parameter_array(c).data

"""
Return the multiplier array stored in `c`.
"""
get_multiplier_array(c::ParameterContainer) = c.multiplier_array
# Same shortcut for the multiplier array — used by the integer-indexed fast path.
get_multiplier_array_data(c::ParameterContainer{<:Any, <:DenseAxisArray}) =
    get_multiplier_array(c).data

"""
Return the [`ParameterAttributes`](@ref) metadata stored in `c`.
"""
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

"""
Return the parameter array entries (raw values or `JuMP.VariableRef` references) for
component `column` in `container`. For [`TimeSeriesAttributes`](@ref), resolves `column`
through its time-series UUID.
"""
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

"""
Return the evaluated numeric parameter values for component `column` in `container` by
applying [`jump_value`](@ref) to [`get_parameter_column_refs`](@ref).
"""
function get_parameter_column_values(container::ParameterContainer, column::AbstractString)
    return jump_value.(get_parameter_column_refs(container, column))
end

"""
Return the raw numeric parameter values stored in `container` (without applying the
multiplier array), resolving any `JuMP.VariableRef` entries via [`jump_value`](@ref). For
[`TimeSeriesAttributes`](@ref), expands the UUID-indexed array onto the component axes of
the multiplier array.
"""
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

"""
Valid numeric element types (`Union{Float64, Tuple{Vararg{Float64}}}`) accepted for
data-backed parameter and multiplier arrays in a [`ParameterContainer`](@ref).
"""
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

# Overload for when a JuMP parameter VariableRef is passed directly (recurrent-solve
# path where a parallel branch type reuses the VariableRef created by the first type).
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

# 2D recurrent-rebuild paths: param storage is `Array{JuMP.VariableRef, 2}`. Either we
# need a fresh JuMP parameter (Float64 input) or we reuse one created by an earlier
# parallel branch type (VariableRef input).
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

@inline function _set_parameter_at!(
    parent_param::Array{JuMP.VariableRef, 2},
    ::JuMP.Model,
    parameter::JuMP.VariableRef,
    i::Int,
    t::Int,
)
    parent_param[i, t] = parameter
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

# Fast-path setters for the multiplier array, mirroring `_set_parameter_at!`.
# Multipliers are always Float64-valued (or tuples-of-floats for piecewise
# parameters), so a single typed family covers every call site. Callers should
# hoist `parent_mult = get_multiplier_array_data(parameter_container)` once
# above the device loop and pass the integer device row index.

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

# 2D scalar write at a single (component, time) cell.
@inline function _set_multiplier_at!(
    parent_mult::Array{T, 2},
    value::T,
    i::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    parent_mult[i, t] = value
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

# 3D point write at a single (component, tranche, time) cell.
@inline function _set_multiplier_at!(
    parent_mult::Array{T, 3},
    value::T,
    i::Int,
    j::Int,
    t::Int,
) where {T <: ValidDataParamEltypes}
    parent_mult[i, j, t] = value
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
