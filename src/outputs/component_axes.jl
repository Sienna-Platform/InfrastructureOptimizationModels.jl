"Axes and axis data of one model. `dataset_axes!` adds component and aggregate axes."
struct AxisRegistry
    axes::Dict{String, IS.OutputAxis}
    data::Dict{Tuple{String, String}, IS.AbstractAxisData}
    model::String
    resolved::Dict{Tuple{Type, Vector{String}}, Tuple{Vector{Int64}, Vector{String}}}
end

function AxisRegistry(model::String, axes::Vector{<:IS.OutputAxis})
    return AxisRegistry(
        Dict{String, IS.OutputAxis}(IS.axis_name(a) => a for a in axes),
        Dict{Tuple{String, String}, IS.AbstractAxisData}(),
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

"Return `true` when the axis `name` of `reg` has the axis data `data`."
function _same_axis_data(reg::AxisRegistry, name::String, data::IS.AbstractAxisData)
    key = (reg.model, name)
    return haskey(reg.data, key) && _same_rows(reg.data[key], data)
end

_same_rows(a::IS.AxisData, b::IS.AxisData) =
    IS.get_ids(a) == IS.get_ids(b) && IS.get_labels(a) == IS.get_labels(b)

function _same_rows(a::IS.AggregateAxisData, b::IS.AggregateAxisData)
    IS.get_labels(a) == IS.get_labels(b) || return false
    for k in eachindex(IS.get_labels(a))
        if IS.get_member_ids(a, k) != IS.get_member_ids(b, k) ||
           IS.get_member_types(a, k) != IS.get_member_types(b, k)
            return false
        end
    end
    return true
end

_same_rows(::IS.AbstractAxisData, ::IS.AbstractAxisData) = false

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
An axis of a dataset before the writer adds it to an `AxisRegistry`. The writer leaves out the
rows of an axis that an earlier dataset holds before it adds the axis (see
`outputs_metadata`).
"""
abstract type PlannedAxis end

"""
A component axis: the component type of each column, the ids and labels of its rows, and the
position of the axis in its dataset, which names a subset.
"""
struct PlannedComponentAxis <: PlannedAxis
    columns::Vector{String}
    data::IS.AxisData
    position::Int
end

"""
An aggregate axis: its name, the labels and members of its rows, and the position of the axis
in its dataset, which names a subset.
"""
struct PlannedAggregateAxis <: PlannedAxis
    name::String
    data::IS.AggregateAxisData
    position::Int
end

"""
A label axis: its name and labels. A `held_only` axis, the axis of a label position of a
sparse dataset, holds only the labels of cells where its dataset has a value.
"""
struct PlannedLabelAxis <: PlannedAxis
    name::String
    labels::Vector{String}
    held_only::Bool
end

PlannedLabelAxis(name::String, labels::Vector{String}) =
    PlannedLabelAxis(name, labels, false)

"Add the planned axis `axis` of the dataset `dataset_name` to `reg`. Return the axis name."
function register_planned_axis!(
    reg::AxisRegistry,
    axis::PlannedComponentAxis,
    dataset_name::String,
)
    return _register_entity_axis!(
        reg,
        [IS.ComponentAxisColumn(t) for t in axis.columns],
        _row_count(axis),
        axis.data,
        dataset_name,
        axis.position,
    )
end

function register_planned_axis!(
    reg::AxisRegistry,
    axis::PlannedAggregateAxis,
    dataset_name::String,
)
    return _register_entity_axis!(
        reg, axis.name, _row_count(axis), axis.data, dataset_name, axis.position,
    )
end

register_planned_axis!(reg::AxisRegistry, axis::PlannedLabelAxis, dataset_name::String) =
    register_label_axis!(reg, axis.labels, axis.name, dataset_name)

# The part of `IS.axis_signature` that the axis gives.
_signature_part(axis::PlannedComponentAxis) = string("component:", join(axis.columns, ","))
_signature_part(axis::PlannedAggregateAxis) = string("aggregate:", axis.name)
_signature_part(axis::PlannedLabelAxis) = string("label:", axis.name)

_is_entity_axis(::PlannedComponentAxis) = true
_is_entity_axis(::PlannedAggregateAxis) = true
_is_entity_axis(::PlannedLabelAxis) = false

_row_count(axis::PlannedComponentAxis) = size(IS.get_ids(axis.data), 2)
_row_count(axis::PlannedAggregateAxis) = length(IS.get_labels(axis.data))
_row_count(axis::PlannedLabelAxis) = length(axis.labels)

"""
Return what tells the row `k` of `axis` apart from the rows of other datasets: the ids of its
columns, or the sorted member ids of an aggregate row, as IS compares rows, and the text of a
label, as the writer matches cells.
"""
_row_key(axis::PlannedComponentAxis, k::Int) = IS.get_ids(axis.data)[:, k]
_row_key(axis::PlannedAggregateAxis, k::Int) =
    sort!(collect(IS.get_member_ids(axis.data, k)))
_row_key(axis::PlannedLabelAxis, k::Int) = axis.labels[k]

function _row_text(axis::PlannedComponentAxis, k::Int)
    labels = join(repr.(IS.get_labels(axis.data)[:, k]), ", ")
    return "($labels) with ids $(IS.get_ids(axis.data)[:, k])"
end

function _row_text(axis::PlannedAggregateAxis, k::Int)
    return "($(repr(IS.get_labels(axis.data)[k]))) with member ids $(_row_key(axis, k))"
end

_row_text(axis::PlannedLabelAxis, k::Int) = "$(axis.name) $(repr(axis.labels[k]))"

"Return `axis` with only the rows `keep`, in that order."
function _keep_rows(axis::PlannedComponentAxis, keep::Vector{Int})
    data = IS.AxisData(IS.get_ids(axis.data)[:, keep], IS.get_labels(axis.data)[:, keep])
    return PlannedComponentAxis(axis.columns, data, axis.position)
end

function _keep_rows(axis::PlannedAggregateAxis, keep::Vector{Int})
    data = IS.AggregateAxisData(
        IS.get_labels(axis.data)[keep],
        Vector{Int64}[collect(IS.get_member_ids(axis.data, k)) for k in keep],
        Vector{String}[collect(IS.get_member_types(axis.data, k)) for k in keep],
    )
    return PlannedAggregateAxis(axis.name, data, axis.position)
end

_keep_rows(axis::PlannedLabelAxis, keep::Vector{Int}) =
    PlannedLabelAxis(axis.name, axis.labels[keep], axis.held_only)

_held_only(axis::PlannedLabelAxis) = axis.held_only
_held_only(::PlannedAxis) = false

"""
Return the planned component axis for `labels`. Every label resolves to the id of a component
of type `U`. A `KeyEntityQualifiers` `meaning` adds its entity as the first column, the same
in every row. `position` is the position of the axis in the dataset `dataset_name`.
"""
function _plan_component_axis!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    position::Int,
) where {U}
    (ids, names) = _resolve_labels!(reg, sys, U, labels, dataset_name)
    return _planned_component_axis(
        meaning,
        [string(nameof(U))],
        reshape(ids, 1, :),
        reshape(names, 1, :),
        position,
    )
end

"Return the planned component axis of the columns `columns`, after the entity of `meaning`."
function _planned_component_axis(
    meaning::OutputKeyMeaning,
    columns::Vector{String},
    ids::Matrix{Int64},
    labels::Matrix{String},
    position::Int,
)
    (types, entity_ids, entity_labels) = _entity_rows(meaning, size(ids, 2))
    return PlannedComponentAxis(
        vcat(types, columns),
        IS.AxisData(vcat(entity_ids, ids), vcat(entity_labels, labels)),
        position,
    )
end

"""
Add a component axis for `labels` to `reg`. Return the axis name. Every label resolves to the
id of a component of type `U`. A `KeyEntityQualifiers` `meaning` adds its entity as the first
column, the same in every row. An axis with the same columns, ids, and labels is used again.
`position` is the position of the component type in the key: a second component type of one
dataset has its own fallback name.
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
    axis = _plan_component_axis!(reg, sys, meaning, U, labels, dataset_name, position)
    return register_planned_axis!(reg, axis, dataset_name)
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

"""
Add the component or aggregate axis of `base` with `length` rows and the axis data `data` to
`reg`. Return the axis name. `base` is the columns of a component axis or the name of an
aggregate axis. An axis with the same name and data is used again. When the name holds other
rows, the axis gets the subset of `dataset_name`, and then the subset of `dataset_name` and
`position`, the position of the axis in the dataset.
"""
function _register_entity_axis!(
    reg::AxisRegistry,
    base,
    length::Int,
    data::IS.AbstractAxisData,
    dataset_name::String,
    position::Int,
)
    suffix = _lower_snake(dataset_name)
    subsets = ["", suffix]
    if position > 1
        push!(subsets, string(suffix, "_", position))
    end
    for subset in subsets
        axis = _entity_axis(base, length, subset)
        name = IS.axis_name(axis)
        if !haskey(reg.axes, name)
            reg.axes[name] = axis
            reg.data[(reg.model, name)] = data
            return name
        end
        if _same_axis_data(reg, name, data)
            return name
        end
    end
    throw(
        ArgumentError(
            "Model $(reg.model), dataset $dataset_name: axis " *
            "$(IS.axis_name(_entity_axis(base, length, ""))) and its subsets " *
            "$(subsets[2:end]) already exist with other rows.",
        ),
    )
end

_entity_axis(columns::Vector{IS.ComponentAxisColumn}, length::Int, subset::String) =
    IS.ComponentAxis(columns, length, subset)
_entity_axis(name::String, length::Int, subset::String) =
    IS.AggregateAxis(name, length, subset)

"""
Return the planned aggregate axis for `labels`. The axis is named `rows.axis`, and the members
of the row of each label are `rows.members[label]`, stored by id and type name.
"""
function _plan_aggregate_axis(
    reg::AxisRegistry,
    rows::AggregateRows,
    labels::Vector{String},
    dataset_name::String,
    position::Int,
)
    members = [rows.members[l] for l in labels]
    data = _aggregate_axis_data(
        reg,
        labels,
        [Int64[IS.get_id(m) for m in row] for row in members],
        [String[string(nameof(typeof(m))) for m in row] for row in members],
        dataset_name,
    )
    return PlannedAggregateAxis(rows.axis, data, position)
end

"""
Add an aggregate axis for `labels` to `reg`. Return the axis name. The axis is named
`rows.axis`, and the members of the row of each label are `rows.members[label]`, stored by
id and type name. An axis with the same name and rows is used again. When the name holds
other rows, the axis gets a subset, as a component axis does.
"""
function register_aggregate_axis!(
    reg::AxisRegistry,
    rows::AggregateRows,
    labels::Vector{String},
    dataset_name::String,
    position::Int = 1,
)
    axis = _plan_aggregate_axis(reg, rows, labels, dataset_name, position)
    return register_planned_axis!(reg, axis, dataset_name)
end

function _aggregate_axis_data(
    reg::AxisRegistry,
    labels::Vector{String},
    ids::Vector{Vector{Int64}},
    types::Vector{Vector{String}},
    dataset_name::String,
)
    try
        return IS.AggregateAxisData(labels, ids, types)
    catch e
        e isa ArgumentError || rethrow()
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: the aggregate rows of " *
                "output_aggregate_rows do not fit an aggregate axis: $(e.msg)",
            ),
        )
    end
end

_has_labels(axis::IS.LabelAxis, labels::Vector{String}) = IS.get_labels(axis) == labels
_has_labels(::IS.OutputAxis, ::Vector{String}) = false

"""
Add a label axis for `labels` to `reg`. Return the axis name: `name`, or, when an axis named
`name` holds other labels, `name` and the lower snake of `dataset_name`. An axis of that
name with the same labels is used again.
"""
function register_label_axis!(
    reg::AxisRegistry,
    labels::Vector{String},
    name::String,
    dataset_name::String,
)
    renamed = string(name, "_", _lower_snake(dataset_name))
    for axis_name in (name, renamed)
        if !haskey(reg.axes, axis_name)
            reg.axes[axis_name] = IS.LabelAxis(axis_name, labels)
            return axis_name
        end
        if _has_labels(reg.axes[axis_name], labels)
            return axis_name
        end
    end
    throw(
        ArgumentError(
            "Model $(reg.model), dataset $dataset_name: the label axes $name and " *
            "$renamed already exist with other labels than $labels.",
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

"""
Return the planned axes of the index position `position` of the dataset `dataset_name`, the
`i`-th position, from `labels`, its labels: a component axis for a component type, a label
axis for a label position, an aggregate axis for `AggregateRows`, and a component axis of the
entities and a label axis of the parts for a `PartGroup`.
"""
function _plan_position!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
    i::Int,
) where {U}
    return PlannedAxis[_plan_component_axis!(reg, sys, meaning, U, labels, dataset_name, i)]
end

function _plan_position!(
    ::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    position::LabelPosition,
    labels::Vector{String},
    ::String,
    ::Int,
)
    return PlannedAxis[PlannedLabelAxis(position.name, labels)]
end

function _plan_position!(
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
    return PlannedAxis[PlannedLabelAxis(position.name, written)]
end

function _plan_position!(
    reg::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    rows::AggregateRows,
    labels::Vector{String},
    dataset_name::String,
    i::Int,
)
    return PlannedAxis[_plan_aggregate_axis(reg, rows, labels, dataset_name, i)]
end

function _plan_position!(
    ::AxisRegistry,
    ::Any,
    meaning::OutputKeyMeaning,
    group::PartGroup,
    ::Vector{String},
    ::String,
    i::Int,
)
    entities = _planned_component_axis(
        meaning,
        [string(nameof(group.type))],
        reshape(group.ids, 1, :),
        reshape(group.labels, 1, :),
        i,
    )
    return PlannedAxis[entities, PlannedLabelAxis(group.rows.axis, group.rows.labels)]
end

function _plan_position!(
    reg::AxisRegistry,
    ::Any,
    ::OutputKeyMeaning,
    ::AggregatePosition,
    ::Vector{String},
    dataset_name::String,
    i::Int,
)
    throw(
        ArgumentError(
            "Model $(reg.model), dataset $dataset_name: index position $i is an " *
            "AggregatePosition; pass the AggregateRows of output_aggregate_rows in its " *
            "place.",
        ),
    )
end

"Return `meaning` for the position `i` when it is `first_component`, and no entity otherwise."
function _meaning_at(i::Int, first_component, meaning::OutputKeyMeaning)
    if i == first_component
        return meaning
    end
    return KeyQualifiers(Dict{String, String}())
end

"""
Return the planned axes of a dense dataset, one or two per position of `index`, in index
order: see `dataset_axes!`.
"""
function plan_dataset_axes!(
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
    axes = PlannedAxis[]
    for (i, position) in enumerate(index.positions)
        append!(
            axes,
            _plan_position!(
                reg,
                sys,
                _meaning_at(i, first_component, meaning),
                position,
                labels[i],
                dataset_name,
                i,
            ),
        )
    end
    return axes
end

"""
Add one axis per position of `index` to `reg`, from `labels`, the labels of each position
except time. A component type gives a component axis, and `meaning` adds its entity to the
first of them. A label position gives a label axis, an `AggregateRows` gives an aggregate
axis, and a `PartGroup` gives a component axis of its entities and a label axis of its parts.
Return the axis names in index order.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    labels::Vector{Vector{String}},
    dataset_name::String,
)
    axes = plan_dataset_axes!(reg, sys, index, meaning, labels, dataset_name)
    return String[register_planned_axis!(reg, axis, dataset_name) for axis in axes]
end

"""
How the writer places the store columns of a sparse key in the values of its dataset: the
column named `columns[c]` goes to the cell `cells[c]` of an array whose leading dimensions
have the lengths `shape`, one per axis of the dataset except the model axes, in order. A
cell that no column reaches holds the fill value. `store_rows[c]` is the row of the column
`columns[c]` in the store array.
"""
struct SparseScatter
    columns::Vector{String}
    shape::Vector{Int}
    cells::Vector{Int}
    store_rows::Vector{Int}
end

"Return the distinct values of `values` in order of first appearance, and the place of each."
function _first_appearance(values::Vector{T}) where {T}
    place_of = Dict{T, Int}()
    distinct = T[]
    places = Int[]
    for value in values
        place = get!(place_of, value) do
            push!(distinct, value)
            return length(distinct)
        end
        push!(places, place)
    end
    return (distinct, places)
end

"""
A column of the component axis of a sparse dataset: its component type name, the ids and
labels of its distinct entities, and the place among them of the entity of each tuple.
"""
struct SparseColumn
    type::String
    ids::Vector{Int64}
    labels::Vector{String}
    places::Vector{Int}
end

"""
Return the `SparseColumn` of a component position of a sparse dataset whose labels, one per
tuple, are `labels`: a component type, whose labels resolve to ids, or a `PartGroup`, whose
labels each give a part of an entity.
"""
function _sparse_column(
    reg::AxisRegistry,
    sys,
    ::Type{U},
    labels::Vector{String},
    dataset_name::String,
) where {U}
    (distinct, places) = _first_appearance(labels)
    (ids, names) = _resolve_labels!(reg, sys, U, distinct, dataset_name)
    return SparseColumn(string(nameof(U)), ids, names, places)
end

function _sparse_column(
    ::AxisRegistry,
    ::Any,
    group::PartGroup,
    labels::Vector{String},
    ::String,
)
    place_of = Dict{Int64, Int}(id => i for (i, id) in enumerate(group.ids))
    places = Int[place_of[IS.get_id(first(group.rows.rows[l]))] for l in labels]
    return SparseColumn(string(nameof(group.type)), group.ids, group.labels, places)
end

"An axis of a sparse dataset and the place on it of each tuple of the dataset."
struct PlacedAxis
    axis::PlannedAxis
    places::Vector{Int}
end

"""
Return the component axis of a sparse dataset: a column for each position `entity_at` of
`positions`, in index order, and a row per distinct tuple of their entities in `tuples`.
`meaning` adds its entity as the first column.
"""
function _plan_sparse_entity_axis!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    positions::Tuple,
    entity_at::Vector{Int},
    tuples::Vector{Vector{String}},
    dataset_name::String,
)
    columns = SparseColumn[
        _sparse_column(reg, sys, positions[j], String[t[j] for t in tuples], dataset_name)
        for j in entity_at
    ]
    (rows, row_places) = _first_appearance([
        Int[column.places[c] for column in columns] for c in eachindex(tuples)
    ])
    ids = Matrix{Int64}(undef, length(columns), length(rows))
    names = Matrix{String}(undef, length(columns), length(rows))
    for (r, row) in enumerate(rows), (j, column) in enumerate(columns)
        ids[j, r] = column.ids[row[j]]
        names[j, r] = column.labels[row[j]]
    end
    axis = _planned_component_axis(
        meaning,
        String[column.type for column in columns],
        ids,
        names,
        first(entity_at),
    )
    return PlacedAxis(axis, row_places)
end

"""
Return the axes that `position`, the `p`-th position of a sparse dataset, adds after the
component axis, with the place of each tuple of `layout` on them: none for a component type,
the label axis of every part for a `PartGroup`, an aggregate axis of the aggregate rows in
`layout` for `AggregateRows`, and a `held_only` label axis of the labels in `layout` for a
label position.
"""
_sparse_axes(::AxisRegistry, ::Any, ::Type, ::Int, ::SparseEntry, ::String) = PlacedAxis[]

function _sparse_axes(
    ::AxisRegistry,
    ::Any,
    group::PartGroup,
    p::Int,
    layout::SparseEntry,
    ::String,
)
    axis = PlannedLabelAxis(group.rows.axis, group.rows.labels)
    return PlacedAxis[PlacedAxis(
        axis,
        Int[last(group.rows.rows[t[p]]) for t in layout.tuples],
    )]
end

function _sparse_axes(
    reg::AxisRegistry,
    ::Any,
    rows::AggregateRows,
    p::Int,
    layout::SparseEntry,
    dataset_name::String,
)
    (labels, places) = _first_appearance(String[t[p] for t in layout.tuples])
    axis = _plan_aggregate_axis(reg, rows, labels, dataset_name, p)
    return PlacedAxis[PlacedAxis(axis, places)]
end

function _sparse_axes(
    reg::AxisRegistry,
    sys,
    position,
    p::Int,
    layout::SparseEntry,
    dataset_name::String,
)
    (labels, places) = _first_appearance(String[t[p] for t in layout.tuples])
    no_entity = KeyQualifiers(Dict{String, String}())
    axis = only(_plan_position!(reg, sys, no_entity, position, labels, dataset_name, p))
    return PlacedAxis[PlacedAxis(_held_only_axis(axis), places)]
end

_held_only_axis(axis::PlannedLabelAxis) = PlannedLabelAxis(axis.name, axis.labels, true)

"""
Throw an `ArgumentError` that names the model and `dataset_name` when no position of `index`
gives an axis to hold the rows of a sparse dataset: a component type, a `PartGroup`, or an
`AggregateRows`.
"""
function _check_sparse_rows_axis(
    reg::AxisRegistry,
    index::OutputIndex,
    dataset_name::String,
)
    if !any(p -> _is_component_position(p) || _is_aggregate_rows(p), index.positions)
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: a sparse entry needs a " *
                "component type or aggregate rows among its index positions " *
                "$(index.positions) to hold its rows.",
            ),
        )
    end
    return
end

"""
Add the axes of a sparse key to `reg`. Return the axis names, and the `SparseScatter` that
places the store columns of `layout` in the values of the dataset. Each position of `index`
except time is a concrete component type, a label position, an `AggregateRows`, or a
`PartGroup`. The component types and the part group share one component axis, with a column
each in index order and a row per distinct tuple of their entities in `layout`, and
`meaning` adds its entity as its first column. Then each other position adds an axis, in
index order: a label axis of the labels in `layout`, an aggregate axis of the aggregate rows
in `layout`, or the label axis of every part of the part group. The dataset is dense over
its axes, and a cell that no tuple reaches holds the fill value. `layout` may be a part of
`whole`, the layout of the key: the store rows of the scatter are the rows of the columns in
`whole`.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
    dataset_name::String,
    whole::SparseEntry = layout,
)
    (axes, scatter) =
        plan_dataset_axes!(reg, sys, index, meaning, layout, dataset_name, whole)
    names = String[register_planned_axis!(reg, axis, dataset_name) for axis in axes]
    return (names, scatter)
end

"""
Return the planned axes of a sparse dataset, the component axis and then one axis per other
position, and the `SparseScatter` that places the store columns of `layout` in its values:
see `dataset_axes!`.
"""
function plan_dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
    dataset_name::String,
    whole::SparseEntry,
)
    positions = index.positions
    entity_at = findall(_is_component_position, positions)
    placed = PlacedAxis[]
    if isempty(entity_at)
        _check_sparse_rows_axis(reg, index, dataset_name)
        _check_entity_position(reg, meaning, nothing, dataset_name)
    else
        push!(
            placed,
            _plan_sparse_entity_axis!(
                reg, sys, meaning, positions, entity_at, layout.tuples, dataset_name,
            ),
        )
    end
    for (p, position) in enumerate(positions)
        append!(placed, _sparse_axes(reg, sys, position, p, layout, dataset_name))
    end
    shape = Int[_row_count(x.axis) for x in placed]
    cells = ones(Int, length(layout.tuples))
    stride = 1
    for (x, n) in zip(placed, shape)
        cells .+= (x.places .- 1) .* stride
        stride *= n
    end
    row_of_column = Dict{String, Int}(c => i for (i, c) in enumerate(whole.columns))
    store_rows = Int[row_of_column[c] for c in layout.columns]
    return (
        PlannedAxis[x.axis for x in placed],
        SparseScatter(layout.columns, shape, cells, store_rows),
    )
end
