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

"A label axis: its name and labels."
struct PlannedLabelAxis <: PlannedAxis
    name::String
    labels::Vector{String}
end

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

"""
Return what tells the row `k` of `axis` apart from the rows of other datasets, as IS compares
rows: the ids of its columns, or the sorted member ids of an aggregate row.
"""
_row_key(axis::PlannedComponentAxis, k::Int) = IS.get_ids(axis.data)[:, k]
_row_key(axis::PlannedAggregateAxis, k::Int) =
    sort!(collect(IS.get_member_ids(axis.data, k)))

function _row_text(axis::PlannedComponentAxis, k::Int)
    labels = join(repr.(IS.get_labels(axis.data)[:, k]), ", ")
    return "($labels) with ids $(IS.get_ids(axis.data)[:, k])"
end

function _row_text(axis::PlannedAggregateAxis, k::Int)
    return "($(repr(IS.get_labels(axis.data)[k]))) with member ids $(_row_key(axis, k))"
end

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
Return the positions of `index` that are component types. Throw an `ArgumentError` that names
the model and `dataset_name` when there is none.
"""
function entity_positions(reg::AxisRegistry, index::OutputIndex, dataset_name::String)
    entity_at = findall(_is_component_position, index.positions)
    if isempty(entity_at)
        throw(
            ArgumentError(
                "Model $(reg.model), dataset $dataset_name: a sparse entry needs a " *
                "component type among its index positions $(index.positions) to hold " *
                "its rows.",
            ),
        )
    end
    return entity_at
end

"""
How the writer places the store columns of a sparse key in the values of its dataset: the
column named `columns[c]` goes to the cell `cells[c]` of an array whose leading dimensions
have the lengths `shape`, the component rows and then each label axis. A cell that no column
reaches holds the fill value. `store_rows[c]` is the row of the column `columns[c]` in the
store array.
"""
struct SparseScatter
    columns::Vector{String}
    shape::Vector{Int}
    cells::Vector{Int}
    store_rows::Vector{Int}
end

"Return the distinct values of `values` in order of first appearance, and the place of each."
function _first_appearance(values::Vector{String})
    place_of = Dict{String, Int}()
    distinct = String[]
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

function _plan_sparse_entity_axis!(
    reg::AxisRegistry,
    sys,
    meaning::OutputKeyMeaning,
    types::Vector{DataType},
    rows::Vector{Vector{String}},
    dataset_name::String,
    position::Int,
)
    ids = Matrix{Int64}(undef, length(types), length(rows))
    names = Matrix{String}(undef, length(types), length(rows))
    for (j, U) in enumerate(types)
        (distinct, places) = _first_appearance(String[row[j] for row in rows])
        (resolved_ids, resolved_names) =
            _resolve_labels!(reg, sys, U, distinct, dataset_name)
        ids[j, :] = resolved_ids[places]
        names[j, :] = resolved_names[places]
    end
    return _planned_component_axis(
        meaning,
        String[string(nameof(U)) for U in types],
        ids,
        names,
        position,
    )
end

"""
Add the axes of a sparse key to `reg`: one component axis with a column per component type
of `index` and a row per distinct tuple of their labels in `layout`, then one label axis per
other position of `index`. `meaning` adds its entity to the component axis as its first
column. Return the axis names, and the `SparseScatter` that places the store columns in the
values of the dataset.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
    dataset_name::String,
)
    entity_at = entity_positions(reg, index, dataset_name)
    types = DataType[index.positions[j] for j in entity_at]
    return dataset_axes!(reg, sys, index, meaning, layout, dataset_name, types)
end

"""
The same as `dataset_axes!` for a sparse key, with `types` as the component type of each
component position of `index`, in index order. Use it for a position whose type is abstract:
`types` holds the concrete type of its labels. `layout` may be a part of `whole`, the layout
of the key: a label axis holds the labels of `whole`, so that the parts share it, and the
store rows of the scatter are the rows of the columns in `whole`.
"""
function dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
    dataset_name::String,
    types::Vector{DataType},
    whole::SparseEntry = layout,
)
    (axes, scatter) =
        plan_dataset_axes!(reg, sys, index, meaning, layout, dataset_name, types, whole)
    names = String[register_planned_axis!(reg, axis, dataset_name) for axis in axes]
    return (names, scatter)
end

"""
Return the planned axes of a sparse dataset, the component axis and then the label axes, and
the `SparseScatter` that places the store columns in its values: see `dataset_axes!`.
"""
function plan_dataset_axes!(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
    dataset_name::String,
    types::Vector{DataType},
    whole::SparseEntry,
)
    entity_at = entity_positions(reg, index, dataset_name)
    label_at = setdiff(1:length(index.positions), entity_at)
    row_of = Dict{Vector{String}, Int}()
    rows = Vector{String}[]
    cells = Int[]
    for t in layout.tuples
        entity = t[entity_at]
        push!(
            cells,
            get!(row_of, entity) do
                push!(rows, entity)
                return length(rows)
            end,
        )
    end
    axes = PlannedAxis[
        _plan_sparse_entity_axis!(
        reg, sys, meaning, types, rows, dataset_name, first(entity_at),
    ),
    ]
    no_entity = KeyQualifiers(Dict{String, String}())
    shape = Int[length(rows)]
    stride = length(rows)
    for p in label_at
        (labels, _) = _first_appearance(String[t[p] for t in whole.tuples])
        place_of = Dict{String, Int}(l => i for (i, l) in enumerate(labels))
        places = Int[place_of[t[p]] for t in layout.tuples]
        append!(
            axes,
            _plan_position!(
                reg, sys, no_entity, index.positions[p], labels, dataset_name, p,
            ),
        )
        cells = cells .+ (places .- 1) .* stride
        stride *= length(labels)
        push!(shape, length(labels))
    end
    row_of_column = Dict{String, Int}(c => i for (i, c) in enumerate(whole.columns))
    store_rows = Int[row_of_column[c] for c in layout.columns]
    return (axes, SparseScatter(layout.columns, shape, cells, store_rows))
end
