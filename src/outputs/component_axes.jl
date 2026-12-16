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

"""
Return the ids and names of `labels`, the labels of a component axis of type `U` in the dataset
`dataset_name`. A resolution error is rethrown with the model and the dataset added.
"""
function _resolve_labels!(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
) where {U}
    return get!(reg.resolved, (U, labels)) do
        (resolved_ids, names) = _resolve_ids_and_names(reg, sys, U, labels, dataset_name)
        _check_resolved(reg, dataset_name, U, resolved_ids, names, labels)
        return (Vector{Int64}(resolved_ids), names)
    end
end

function _resolve_ids_and_names(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
) where {U}
    try
        return resolve_ids_and_names(sys, U, labels)
    catch e
        e isa ArgumentError || rethrow()
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: cannot resolve the " *
                "$(nameof(U)) labels to ids: $(e.msg)",
            ),
        )
    end
end

function _check_resolved(
    reg::AxisRegistry,
    dataset_name::String,
    ::Type{U},
    ids,
    names,
    labels::Vector{String},
) where {U}
    if length(names) != length(labels) || length(ids) != length(labels)
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: resolve_ids_and_names for " *
                "$(nameof(U)) returned $(length(ids)) ids and $(length(names)) names for " *
                "$(length(labels)) labels. Every row of a component axis must resolve to " *
                "one id.",
            ),
        )
    end
    return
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

function _check_not_encoded(
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
) where {U}
    if is_encoded(labels)
        throw(
            ArgumentError(
                "Dataset $dataset_name: every $(nameof(U)) label joins index values with " *
                "\"$COMPONENT_NAME_DELIMITER\", for example \"$(first(labels))\". " *
                "A component axis row must be one entity with an id.",
            ),
        )
    end
    return
end

"Return the column types, ids, and labels that `meaning` adds before the columns of a key."
function _entity_rows(::KeyQualifiers, count::Int)
    return (String[], Matrix{Int64}(undef, 0, count), Matrix{String}(undef, 0, count))
end

function _entity_rows(meaning::KeyEntityQualifiers, count::Int)
    entity = meaning.entity
    return (
        [string(nameof(typeof(entity)))],
        fill(IS.get_id(entity), 1, count),
        fill(String(IS.output_label(entity)), 1, count),
    )
end

"""
Add a component axis for `labels` to `reg`. Return the axis name. Every label resolves to the
id of a component of type `U`. A `KeyEntityQualifiers` `meaning` adds its entity as the first
column, the same in every row. An axis with the same columns, ids, and labels is used again.
`position` is the position of the component type in the key: a second component type of one
dataset has its own fallback name. Throw an `ArgumentError` that names `dataset_name` when
every label joins index values with the name delimiter.
"""
function register_component_axis!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    position::Int,
) where {U}
    _check_not_encoded(U, labels, dataset_name)
    (ids, names) = _resolve_labels!(reg, sys, U, labels, dataset_name)
    (types, entity_ids, entity_labels) = _entity_rows(meaning, length(labels))
    return _register_axis!(
        reg,
        vcat(types, [string(nameof(U))]),
        vcat(entity_ids, reshape(ids, 1, :)),
        vcat(entity_labels, reshape(names, 1, :)),
        dataset_name,
        position,
    )
end

function register_component_axis!(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    position::Int = 1,
) where {U}
    return register_component_axis!(
        reg,
        sys,
        KeyQualifiers(Dict{String, String}()),
        U,
        labels,
        dataset_name,
        position,
    )
end

function _register_axis!(
    reg::AxisRegistry,
    column_types::Vector{String},
    ids::Matrix{Int64},
    labels::Matrix{String},
    dataset_name::String,
    position::Int,
)
    columns = [IS.ComponentAxisColumn(t) for t in column_types]
    suffix = _lower_snake(dataset_name)
    subsets = ["", suffix]
    if position > 1
        push!(subsets, string(suffix, "_", position))
    end
    for subset in subsets
        axis = IS.ComponentAxis(columns, size(ids, 2), subset)
        name = IS.axis_name(axis)
        if !haskey(reg.axes, name)
            reg.axes[name] = axis
            reg.data[(reg.model, name)] = IS.AxisData(ids, labels)
            return name
        end
        if _same_axis_data(reg, name, ids, labels)
            return name
        end
    end
    throw(
        ArgumentError(
            "Axis for $(join(column_types, ", ")) already exists with different labels or ids. Dataset: $dataset_name.",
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
key component, are component axes; `meaning` adds its entity to the first of them. Every other
label vector is a label axis. Return the axis names.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    key::OptimizationContainerKey{T, U},
    meaning::OutputKeyMeaning,
    labels::Vector{Vector{String}},
    dataset_name::String,
) where {T, U}
    types = _axis_types(U)
    axis_names = String[register_component_axis!(
        reg,
        sys,
        meaning,
        first(types),
        first(labels),
        dataset_name,
        1,
    )]
    for position in 2:min(length(types), length(labels))
        push!(
            axis_names,
            register_component_axis!(
                reg,
                sys,
                types[position],
                labels[position],
                dataset_name,
                position,
            ),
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
