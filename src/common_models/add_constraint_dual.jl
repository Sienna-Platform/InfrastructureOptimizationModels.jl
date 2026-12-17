# The axis types of a stored array that hold integer time steps or numbers.
const IntegerAxis = Union{Vector{Int}, UnitRange{Int}}

"""
    dual_assigned_later(::Type{<:ConstraintType}) -> Bool

Return `true` for a constraint type whose rows a build pass after the device or network
`ModelConstructStage` creates. `add_constraint_dual!` records such a type in
`get_deferred_duals(container)` and skips it. The later pass calls `assign_dual_variable!`
after it adds the rows. `check_optimization_container` errors for a recorded type that no
pass assigned. The default is `false`, so a requested dual with no constraint container
still fails in `_validate_keys`.
"""
dual_assigned_later(::Type{<:ConstraintType}) = false

# Device model
function add_constraint_dual!(
    container::OptimizationContainer,
    sys::IS.InfrastructureSystemsContainer,
    model::DeviceModel{T, D},
) where {T <: IS.InfrastructureSystemsComponent, D <: AbstractDeviceFormulation}
    if !isempty(get_duals(model))
        devices = get_available_components(model, sys)
        for constraint_type in get_duals(model)
            if dual_assigned_later(constraint_type)
                push!(get_deferred_duals(container), (constraint_type, T))
                continue
            end
            assign_dual_variable!(container, constraint_type, devices, D)
        end
    end
    return
end

# Network model
function add_constraint_dual!(
    container::OptimizationContainer,
    sys::IS.InfrastructureSystemsContainer,
    model::NetworkModel{T},
) where {T <: AbstractNetworkModel}
    if !isempty(get_duals(model))
        # component is ACBus, but we don't have PSY as a dependency.
        component_type = component_for_network_dual(nothing)
        devices = get_available_components(model, component_type, sys)
        for constraint_type in get_duals(model)
            if dual_assigned_later(constraint_type)
                push!(get_deferred_duals(container), (constraint_type, component_type))
                continue
            end
            assign_dual_variable!(container, constraint_type, devices, model)
        end
    end
    return
end

# Service model
#
# Services of the same type share merged constraint containers keyed by
# `(constraint_type, service_type)` with empty meta, so the dual mirrors the existing
# constraint container exactly (as the device/network paths do) rather than building a
# per-service `[service_name]` axis. The `haskey` check keeps dual creation idempotent.
function add_constraint_dual!(
    container::OptimizationContainer,
    sys::IS.InfrastructureSystemsContainer,
    model::ServiceModel{T, D},
) where {T <: IS.InfrastructureSystemsComponent, D <: AbstractServiceFormulation}
    if !isempty(get_duals(model))
        for constraint_type in get_duals(model)
            for key in _existing_constraint_keys(container, constraint_type, T)
                # `_existing_constraint_keys` filters on `get_entry_type(key) === constraint_type`,
                # so `constraint_type` is exactly the key's entry type (avoids re-deriving it).
                dual_key = ConstraintKey(constraint_type, T, key.meta)
                haskey(get_duals(container), dual_key) && continue
                existing = get_constraint(container, key)
                _assign_dual_from_existing!(
                    container,
                    key,
                    existing,
                    T,
                    "ServiceModel{$(nameof(T)), $(nameof(D))}",
                )
            end
        end
    end
    return
end

_existing_constraint_keys(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{D},
) where {T <: ConstraintType, D} = filter(
    key -> get_entry_type(key) === T && get_component_type(key) === D,
    get_constraint_keys(container),
)

function _validate_keys(
    keys::Vector{<:ConstraintKey},
    ::Type{T},
    ::Type{D},
) where {T, D}
    isempty(keys) && throw(
        IS.InvalidValue(
            "No constraint of type $T for $D is stored; cannot assign a dual variable.",
        ),
    )
    return
end

# device formulation
function assign_dual_variable!(
    container::OptimizationContainer,
    constraint_type::Type{<:ConstraintType},
    devices::U,
    ::Type{F},
) where {
    U <: Union{Vector{D}, IS.FlattenIteratorWrapper{D}},
} where {D <: IS.InfrastructureSystemsComponent, F <: AbstractDeviceFormulation}
    @assert !isempty(devices)
    constraint_keys = _existing_constraint_keys(container, constraint_type, D)
    _validate_keys(constraint_keys, constraint_type, D)
    for key in constraint_keys
        existing = get_constraint(container, key)
        _assign_dual_from_existing!(
            container,
            key,
            existing,
            D,
            "DeviceModel{$(nameof(D)), $(nameof(F))}",
        )
    end
    return
end

# network model with buses
function assign_dual_variable!(
    container::OptimizationContainer,
    constraint_type::Type{<:ConstraintType},
    devices::U,
    ::NetworkModel{N},
) where {
    U <: Union{Vector{D}, IS.FlattenIteratorWrapper{D}},
} where {D <: IS.InfrastructureSystemsComponent, N <: AbstractNetworkModel}
    IS.@assert_op !isempty(devices)
    constraint_keys = _existing_constraint_keys(container, constraint_type, D)
    _validate_keys(constraint_keys, constraint_type, D)
    for key in constraint_keys
        existing = get_constraint(container, key)
        _assign_dual_from_existing!(
            container,
            key,
            existing,
            D,
            "NetworkModel{$(nameof(N))}",
        )
    end
    return
end

# A dual has every axis of its constraint, and the model store sizes a dual array from the
# column names of those axes with the time steps last (`get_column_names_from_axis_array`). A
# dense constraint whose last axis holds labels, such as the `["horizon"]` axis of a row that
# sums over the whole horizon, has no time axis, so it has no per-step dual to store.
_require_time_axis(::ConstraintKey, ::IntegerAxis, ::String) = nothing

function _require_time_axis(key::ConstraintKey, ::Any, model_label::String)
    throw(
        ArgumentError(
            "$model_label: a dual was requested for constraint key " *
            "$(encode_key_as_string(key)), whose rows have no time axis, so they have " *
            "no per-step dual. Remove $(get_entry_type(key)) from `duals`.",
        ),
    )
end

# Reuse every axis of the existing constraint container so the dual matches the
# constraint exactly. Network reductions (radial / degree-two) drop branches that
# pass the device-model filter, so the constraint axis is a strict subset of
# IS.get_name.(devices), and a constraint can have axes besides its rows and time.
# Sizing the dual from the device list and the time steps would leave the dual copy
# in process_duals incompatible with the constraint matrix.
function _assign_dual_from_existing!(
    container::OptimizationContainer,
    key::ConstraintKey,
    existing::DenseAxisArray,
    ::Type{D},
    model_label::String,
) where {D}
    _require_time_axis(key, last(axes(existing)), model_label)
    add_dual_container!(
        container,
        get_entry_type(key),
        D,
        axes(existing)...;
        meta = key.meta,
    )
    return
end

function _assign_dual_from_existing!(
    container::OptimizationContainer,
    key::ConstraintKey,
    existing::SparseAxisArray,
    ::Type{D},
    ::String,
) where {D}
    # The dual must mirror the constraint's sparse keys exactly. Routing through
    # `add_dual_container!`'s `sparse_container_spec(Float64, axs...)` would feed
    # the key collection to `Iterators.product`, wrapping each n-tuple key in an
    # extra 1-tuple (`Tuple{Tuple{String, String, Int}}`) and breaking the
    # per-key copy in `_copy_dual_values!`. Build the dual dict directly from the
    # existing keys so the dual and constraint share the same key type.
    dual_container = SparseAxisArray(
        Dict(k => zero(Float64) for k in keys(existing.data)),
    )
    const_key = ConstraintKey(get_entry_type(key), D, key.meta)
    _assign_container!(container, container.duals, const_key, dual_container)
    return
end
