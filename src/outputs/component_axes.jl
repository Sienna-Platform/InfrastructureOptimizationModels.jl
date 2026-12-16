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

"""
Return `true` if the array of `key` is componentless: it has no labels but time, or its only
label is the encoded name of `key` and time is its last axis.
"""
is_componentless(::OptimizationContainerKey, ::DenseAxisArray{T, 1}) where {T} = true

function is_componentless(
    key::OptimizationContainerKey,
    array::DenseAxisArray{T, 2},
) where {T}
    return String[string(l) for l in axes(array, 1)] == [encode_key_as_string(key)]
end

is_componentless(::OptimizationContainerKey, ::DenseAxisArray) = false
is_componentless(::OptimizationContainerKey, ::SparseAxisArray) = false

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

"""
Throw an `ArgumentError` that names the model and `dataset_name` when `meaning` has an entity
and no position is a component type to hold it.
"""
_check_entity_position(::AxisRegistry, ::KeyQualifiers, ::Any, ::String) = nothing

function _check_entity_position(
    reg::AxisRegistry,
    ::KeyEntityQualifiers,
    first_component,
    dataset_name::String,
)
    if isnothing(first_component)
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: output_key_meaning gives the " *
                "key an entity, but none of its index positions is a component type to " *
                "hold it.",
            ),
        )
    end
    return
end

function _position_axis!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    i::Int,
) where {U}
    return register_component_axis!(reg, sys, meaning, U, labels, dataset_name, i)
end

function _position_axis!(
    reg::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    position::LabelPosition,
    labels::Vector{String},
    dataset_name::String,
    ::Int,
)
    return register_label_axis!(reg, labels, position.name, dataset_name)
end

function _position_axis!(
    reg::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    position::RenamedLabelPosition,
    labels::Vector{String},
    dataset_name::String,
    ::Int,
)
    written = String[]
    for label in labels
        if !haskey(position.labels, label)
            throw(
                ArgumentError(
                    "Model $(reg.model), dataset $dataset_name: label position " *
                    "$(position.name) has the index label \"$label\", which is not a key " *
                    "of its labels map. The keys are $(sort!(collect(keys(position.labels)))).",
                ),
            )
        end
        push!(written, position.labels[label])
    end
    return register_label_axis!(reg, written, position.name, dataset_name)
end

function _position_axis!(
    reg::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    ::AggregatePosition,
    ::Vector{String},
    dataset_name::String,
    ::Int,
)
    throw(
        ArgumentError(
            "Model $(reg.model), dataset $dataset_name: AggregatePosition is not " *
            "supported.",
        ),
    )
end

"""
Add one axis per position of `index` to `reg`, from `labels`, the labels of each position
except time. A component type gives a component axis, and `meaning` adds its entity to the
first of them. A label position gives a label axis. Return the axis names in index order.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    labels::Vector{Vector{String}},
    dataset_name::String,
)
    if length(labels) != length(index.positions)
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: $(length(labels)) label " *
                "vectors for $(length(index.positions)) index positions.",
            ),
        )
    end
    first_component = findfirst(_is_component_position, index.positions)
    _check_entity_position(reg, meaning, first_component, dataset_name)
    no_entity = KeyQualifiers(Dict{String, String}())
    axis_names = String[]
    for (i, position) in enumerate(index.positions)
        push!(
            axis_names,
            _position_axis!(
                reg,
                sys,
                i == first_component ? meaning : no_entity,
                position,
                labels[i],
                dataset_name,
                i,
            ),
        )
    end
    return axis_names
end
