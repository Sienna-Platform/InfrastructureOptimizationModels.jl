"""
    dual_assigned_later(::Type{<:ConstraintType}) -> Bool

Return `true` for a constraint type whose rows a build pass after the device or network
[`ModelConstructStage`](@ref) creates. [`add_constraint_dual!`](@ref) records such a type in
`get_deferred_duals(container)` and skips it. The later pass calls `assign_dual_variable!`
after it adds the rows. `check_optimization_container` errors for a recorded type that no
pass assigned. The default is `false`, so a requested dual with no constraint container
still fails in `_validate_keys`.
"""
dual_assigned_later(::Type{<:ConstraintType}) = false

"""
Allocate dual containers in `container` for every constraint type listed in `get_duals(model)`.

Dispatches on [`DeviceModel`](@ref), [`NetworkModel`](@ref), and [`ServiceModel`](@ref).
Constraint types for which [`dual_assigned_later`](@ref) returns `true` are deferred for a
later build pass rather than allocated immediately. For each remaining constraint type, the
dual container mirrors the axes (or sparse keys) of the existing constraint container.
"""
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
                    () -> "ServiceModel{$(nameof(T)), $(nameof(D))}",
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
            () -> "DeviceModel{$(nameof(D)), $(nameof(F))}",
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
            () -> "NetworkModel{$(nameof(N))}",
        )
    end
    return
end

# The model store writes a dual per model time step: it sizes the time axis of a dual array as
# `1:T` and copies the solved duals into it by position. A dense constraint with no axis equal
# to the model's time steps after its row axis, such as the `["horizon"]` label axis of a row
# that sums over the whole horizon, a budget window axis, or a block axis, has no per-step
# dual to store. The time axis need not be last: a constraint indexed (row, time, step) is
# stored with time last.
function _require_time_steps_axis(
    key::ConstraintKey,
    constraint_axes::Tuple,
    time_steps,
    model_label::Function,
)
    other_axes = Base.tail(constraint_axes)
    if any(axis -> collect(axis) == collect(time_steps), other_axes)
        return
    end
    shown = join(_axis_summary.(other_axes), "; ")
    throw(
        ArgumentError(
            "$(model_label()): a dual was requested for constraint key " *
            "$(encode_key_as_string(key)), whose axes after its rows are $shown. The " *
            "model has $(length(time_steps)) time steps, and the store writes a dual per " *
            "model time step, so only a constraint with an axis equal to the time steps " *
            "has a per-step dual. Remove $(nameof(get_entry_type(key))) from `duals`.",
        ),
    )
end

function _axis_summary(axis)
    if length(axis) <= 6
        return repr(collect(axis))
    end
    return "$(length(axis)) values starting $(repr(collect(axis)[1:3]))"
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
    model_label::Function,
) where {D}
    _require_time_steps_axis(
        key,
        axes(existing),
        get_time_steps(container),
        model_label,
    )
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
    ::Function,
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
