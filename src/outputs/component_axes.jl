"Axes and axis data of one model. `dataset_axes!` adds component axes to it."
struct AxisRegistry
    axes::Dict{String, IS.OutputAxis}
    data::Dict{Tuple{String, String}, IS.AxisData}
    model::String
    resolved::Dict{Tuple{Type, Vector{String}}, Tuple{Vector{Int64}, Vector{String}}}
end

function AxisRegistry(model::String, axes::Vector{<:IS.OutputAxis})
    return AxisRegistry(
        Dict{String, IS.OutputAxis}(IS.axis_name(a) => a for a in axes),
        Dict{Tuple{String, String}, IS.AxisData}(),
        model,
        Dict{Tuple{Type, Vector{String}}, Tuple{Vector{Int64}, Vector{String}}}(),
    )
end

"Return the column labels of `array` as one string vector per component axis."
function column_labels(key::OptimizationContainerKey, array::DenseAxisArray)
    return Vector{String}[collect(c) for c in get_column_names_from_axis_array(key, array)]
end

"Return `true` if the only column label is the encoded name of `key`."
function is_componentless(key::OptimizationContainerKey, labels::Vector{Vector{String}})
    return labels == collect(get_column_names_from_key(key))
end

"""
Return `true` if every label contains the name delimiter. A mix is plain names: a component
name can contain the delimiter.
"""
function is_encoded(labels::Vector{String})
    return !isempty(labels) && all(l -> occursin(COMPONENT_NAME_DELIMITER, l), labels)
end

function _resolve_labels!(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
) where {U}
    return get!(reg.resolved, (U, labels)) do
        (resolved_ids, names) = resolve_ids_and_names(sys, U, labels)
        _check_resolved(string(nameof(U)), resolved_ids, names, labels)
        return (Vector{Int64}(resolved_ids), names)
    end
end

function _check_resolved(axis::String, ids, names, labels::Vector{String})
    if length(names) != length(labels) || (!isempty(ids) && length(ids) != length(labels))
        throw(
            ArgumentError(
                "resolve_ids_and_names for $axis returned $(length(ids)) ids and " *
                "$(length(names)) names for $(length(labels)) labels.",
            ),
        )
    end
    return
end

function _id_matrix(ids::Vector{Int64})
    if isempty(ids)
        return Matrix{Int64}(undef, 0, 0)
    end
    return reshape(ids, 1, :)
end

function _same_axis_data(
    reg::AxisRegistry,
    name::String,
    ids::Matrix{Int64},
    labels::Matrix{String},
)
    data = reg.data[(reg.model, name)]
    return IS.get_ids(data) == ids && IS.get_labels(data) == labels
end

"""
Add a component axis for `labels` to `reg`. Return the axis name. An axis with the same ids
and labels is used again. `position` is the position of the component type in the key: a
second component type of one dataset has its own fallback name.
"""
function register_component_axis!(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    position::Int = 1,
) where {U}
    ids = Int64[]
    names = labels
    if !is_encoded(labels)
        (ids, names) = _resolve_labels!(reg, sys, U, labels)
    end
    return _register_axis!(reg, U, ids, names, dataset_name, position)
end

function _register_axis!(
    reg::AxisRegistry,
    ::Type{U},
    ids::Vector{Int64},
    names::Vector{String},
    dataset_name::String,
    position::Int,
) where {U}
    labels = names
    has_ids = !isempty(ids)
    id_matrix = _id_matrix(ids)
    label_matrix = reshape(names, 1, :)
    suffix = _lower_snake(dataset_name)
    subsets = ["", suffix]
    if position > 1
        push!(subsets, string(suffix, "_", position))
    end
    for subset in subsets
        columns = [IS.ComponentAxisColumn(string(nameof(U)), has_ids)]
        axis = IS.ComponentAxis(columns, length(labels), subset)
        name = IS.axis_name(axis)
        if !haskey(reg.axes, name)
            reg.axes[name] = axis
            reg.data[(reg.model, name)] = IS.AxisData(id_matrix, label_matrix)
            return name
        end
        if _same_axis_data(reg, name, id_matrix, label_matrix)
            return name
        end
    end
    throw(
        ArgumentError(
            "Axis for $(nameof(U)) already exists with different labels or ids. Dataset: $dataset_name.",
        ),
    )
end

_has_labels(axis::IS.LabelAxis, labels::Vector{String}) = IS.get_labels(axis) == labels
_has_labels(::IS.OutputAxis, ::Vector{String}) = false

"Add a label axis for `labels` to `reg` under `name`. Return `name`."
function register_label_axis!(
    reg::AxisRegistry,
    labels::Vector{String},
    name::String,
    dataset_name::String,
)
    if !haskey(reg.axes, name)
        reg.axes[name] = IS.LabelAxis(name, labels)
        return name
    end
    if _has_labels(reg.axes[name], labels)
        return name
    end
    throw(
        ArgumentError(
            "Label axis $name already exists with different labels. Dataset: $dataset_name.",
        ),
    )
end

function _label_axis_name(dataset_name::String, i::Int, count::Int)
    if isone(count)
        return _lower_snake(dataset_name)
    end
    return _lower_snake(dataset_name) * "_" * string(i)
end

"""
Add one axis per label vector of `key` to `reg`. The first label vectors, one per type of the
key component, are component axes. Every other label vector is a label axis. Return the axis
names.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    key::OptimizationContainerKey{T, U},
    labels::Vector{Vector{String}},
    dataset_name::String,
) where {T, U}
    types = _axis_types(U)
    axis_names = String[]
    for (position, (type, column)) in enumerate(zip(types, labels))
        push!(
            axis_names,
            register_component_axis!(reg, sys, type, column, dataset_name, position),
        )
    end
    append!(axis_names, _extra_axes!(reg, length(types), labels, dataset_name))
    return axis_names
end

function _extra_axes!(
    reg::AxisRegistry,
    offset::Int,
    labels::Vector{Vector{String}},
    dataset_name::String,
)
    extra = labels[(offset + 1):end]
    axis_names = String[]
    for (j, column) in enumerate(extra)
        label_axis_name = _label_axis_name(dataset_name, offset + j, length(extra))
        push!(axis_names, register_label_axis!(reg, column, label_axis_name, dataset_name))
    end
    return axis_names
end

"""
Add the axes of a groups dataset to `reg`: a component axis of the first type of `key` with no
ids for the first label vector, then the label axes of `dataset_axes!` for the others. IS
requires a component axis for a dataset with a component type. Return the axis names.
"""
function group_axes!(
    reg::AxisRegistry,
    key::OptimizationContainerKey{T, U},
    labels::Vector{Vector{String}},
    dataset_name::String,
) where {T, U}
    type = first(_axis_types(U))
    axis_names = String[
        _register_axis!(
        reg,
        type,
        Int64[],
        first(labels),
        dataset_name * "_" * GROUPS_META,
        1,
    ),
    ]
    append!(axis_names, _extra_axes!(reg, 1, labels, dataset_name))
    return axis_names
end
