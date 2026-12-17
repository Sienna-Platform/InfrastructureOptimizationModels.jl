"""
Return one concrete type per label of an abstract index position of `key`: the type that
resolves the label to an id. `position` indexes `output_index(key).positions`, and `labels`
are the labels at that position, one per row of the sparse array that is present, without
the aggregate rows that `output_aggregate_rows` gives members. Each type must be a concrete
subtype of the position's abstract type. The writer writes one dataset per combination of
the concrete types of the abstract positions of a key. A domain package adds a method for
each key with an abstract position.
"""
function output_concrete_types(
    model,
    key::OptimizationContainerKey,
    position::Int,
    labels::Vector{String},
)
    abstract_type = output_index(key).positions[position]
    throw(
        ArgumentError(
            "Key $(encode_key_as_string(key)): index position $position is the abstract " *
            "type $abstract_type, so its labels have no concrete type. Define " *
            "IOM.output_concrete_types for the key.",
        ),
    )
end

"""
The aggregate rows of an index position of a key: rows that are each a set of entities with
no id of its own, such as a parallel branch group or a subnetwork. `axis` names the
aggregate axis that holds them. `members` maps the label of each aggregate row to its member
entities, one or more; the outputs file stores the id (`IS.get_id`) and the type name of
each member.
"""
struct AggregateRows
    axis::String
    members::Dict{String, Vector{IS.InfrastructureSystemsType}}
end

"""
Return the `AggregateRows` of the index position `position` of `key` in `model`. `position`
indexes `output_index(key).positions`. At a component position, the rows whose label is a
key of `members` go to the dataset named the key string plus `__aggregates`, on an aggregate
axis named `axis`; the other rows stay component rows, and `output_concrete_types` sees only
them. At an `AggregatePosition`, every label must be a key of `members`, and the dataset
keeps the key string as its name. The default has no members. A domain package adds a method
for each key with aggregate rows.
"""
function output_aggregate_rows(model, key::OptimizationContainerKey, position::Int)
    return AggregateRows("", Dict{String, Vector{IS.InfrastructureSystemsType}}())
end

"""
The part rows of an index position of a key: rows that each hold one part of an entity, such
as one winding of a three-winding transformer. `axis` names the label axis of the parts, and
`labels` holds the label of every part, in order. `rows` maps the label of each part row to
its entity and the index of its part in `labels`. The outputs file stores the id
(`IS.get_id`), the type name, and the label (`IS.output_label`) of each entity.
"""
struct PartRows
    axis::String
    labels::Vector{String}
    rows::Dict{String, Tuple{IS.InfrastructureSystemsType, Int}}
end

"""
Return the `PartRows` of the index position `position` of `key` in `model`. `position`
indexes `output_index(key).positions`. At a component position, the rows whose label is a key
of `rows` go to one dataset per entity type, named the key string plus the entity type name,
with a component axis of the entities, in the order their rows first appear, and a label
axis named `axis` with `labels`. A part of an entity that no row gives holds the fill value.
The other rows stay component rows, and `output_concrete_types` sees only them. The default
has no rows. A domain package adds a method for each key with part rows.
"""
function output_part_rows(model, key::OptimizationContainerKey, position::Int)
    return PartRows("", String[], Dict{String, Tuple{IS.InfrastructureSystemsType, Int}}())
end

"""
The part rows of one entity type at an index position, as their dataset holds them: the ids
and labels of the entities of type `type`, in the order their rows first appear, and the cell
of each row in the grid of the entities by the parts of `rows`, entity first.
"""
struct PartGroup
    rows::PartRows
    type::DataType
    ids::Vector{Int64}
    labels::Vector{String}
    cells::Vector{Int}
end

_is_component_position(::PartGroup) = true

_is_part_group(::PartGroup) = true
_is_part_group(::Any) = false

"An index position whose type is concrete: it names the type of its labels."
struct ConcretePosition end

"An index position whose type is abstract: its labels name their own concrete types."
struct AbstractPosition end

function _position_kind(::Type{T}) where {T}
    if isconcretetype(T)
        return ConcretePosition()
    end
    return AbstractPosition()
end

"""
Return the concrete type of each of `labels` at the component position `position` of `index`.
`model_label` names the model in errors.
"""
function position_concrete_types(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    return _position_concrete_types(
        _position_kind(index.positions[position]),
        model,
        model_label,
        key,
        index,
        position,
        labels,
    )
end

function _position_concrete_types(
    ::ConcretePosition,
    ::Any,
    ::String,
    ::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    return fill(index.positions[position], length(labels))
end

function _position_concrete_types(
    ::AbstractPosition,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    abstract_type = index.positions[position]
    types = output_concrete_types(model, key, position, labels)
    if length(types) != length(labels)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): " *
                "output_concrete_types returned $(length(types)) types for " *
                "$(length(labels)) labels at index position $position.",
            ),
        )
    end
    for T in types
        if !(isconcretetype(T) && T <: abstract_type)
            throw(
                ArgumentError(
                    "Model $model_label, key $(encode_key_as_string(key)): " *
                    "output_concrete_types returned $T at index position $position, which " *
                    "is not a concrete subtype of $abstract_type.",
                ),
            )
        end
    end
    return Vector{DataType}(types)
end

"Return the dataset name suffix parts that a concrete type `T` at a position adds."
_suffix_parts(::ConcretePosition, ::Type) = String[]
_suffix_parts(::AbstractPosition, ::Type{T}) where {T} = String[string(nameof(T))]

"Return `name` with the `parts` joined to it by the name delimiter."
function dataset_name_with_suffix(name::String, parts::Vector{String})
    return join(vcat(name, parts), "__")
end

"The dataset name suffix part of aggregate rows."
const _AGGREGATES_SUFFIX = "aggregates"

# A group of the rows of one index position that go to one dataset:
# `(suffix, position, rows)`, as `position_groups` returns them.
const _PositionGroup = Tuple{Vector{String}, Any, Union{Colon, Vector{Int}}}

"""
Return the groups of the rows of the index position `position` of `index`, whose labels are
`labels`, as `(suffix, position, rows)`: the name suffix parts that the dataset of the group
gets, what the dataset writes at the position (a type, a label position, `AggregateRows`, or
a `PartGroup`), and the rows of the group in `labels`, `:` for all. At a component position,
the labels that `output_aggregate_rows` gives members form one group, the labels that
`output_part_rows` gives form one group per entity type, and `output_concrete_types` types
the other labels. `model_label` names the model in errors.
"""
function position_groups(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    return _position_groups(
        index.positions[position], model, model_label, key, index, position, labels,
    )
end

function _position_groups(
    position,
    ::Any,
    ::String,
    ::OptimizationContainerKey,
    ::OutputIndex,
    ::Int,
    ::Vector{String},
)
    return _PositionGroup[(String[], position, :)]
end

function _position_groups(
    ::Type{T},
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
) where {T}
    rows = output_aggregate_rows(model, key, position)
    parts = output_part_rows(model, key, position)
    aggregate = findall(l -> haskey(rows.members, l), labels)
    part = findall(l -> haskey(parts.rows, l), labels)
    kind = _position_kind(T)
    if isempty(aggregate) && isempty(part)
        return _entity_groups(kind, model, model_label, key, index, position, labels, :)
    end
    _check_split_labels(labels[intersect(aggregate, part)], model_label, key, position)
    if !isempty(aggregate)
        _check_aggregate_rows(rows, labels[aggregate], model_label, key, position)
    end
    part_groups = _part_groups(parts, labels, part, model_label, key, position)
    entity = setdiff(eachindex(labels), aggregate, part)
    groups = _entity_groups(kind, model, model_label, key, index, position, labels, entity)
    if !isempty(aggregate)
        push!(groups, (String[_AGGREGATES_SUFFIX], rows, aggregate))
    end
    append!(groups, part_groups)
    return groups
end

"""
Throw an `ArgumentError` that names the model, `key`, and the labels when `labels`, which both
`output_aggregate_rows` and `output_part_rows` give at the index position `position`, is not
empty.
"""
function _check_split_labels(
    labels::Vector{String},
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
)
    if !isempty(labels)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): the labels " *
                "$labels at index position $position are each an aggregate row and a part " *
                "row. A row is one or the other.",
            ),
        )
    end
    return
end

"""
Return one group per entity type of the part rows `part` of `labels`, as
`(suffix, PartGroup, rows)`, in order of type name.
"""
function _part_groups(
    parts::PartRows,
    labels::Vector{String},
    part::Vector{Int},
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
)
    if isempty(part)
        return _PositionGroup[]
    end
    _check_part_rows(parts, labels[part], model_label, key, position)
    rows_of = Dict{DataType, Vector{Int}}()
    for i in part
        (entity, _) = parts.rows[labels[i]]
        push!(get!(rows_of, typeof(entity)) do
                return Int[]
            end, i)
    end
    groups = _PositionGroup[
        (
            String[string(nameof(T))],
            _part_group(parts, T, labels[rows], model_label, key, position),
            rows,
        ) for (T, rows) in rows_of
    ]
    return sort!(groups; by = first)
end

"""
Throw an `ArgumentError` that names the model, `key`, and the labels when `parts` has no axis
name, or when a part row of `labels` has a part index that `parts.labels` does not hold.
"""
function _check_part_rows(
    parts::PartRows,
    labels::Vector{String},
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
)
    where_ = "Model $model_label, key $(encode_key_as_string(key)): output_part_rows"
    if isempty(parts.axis)
        throw(
            ArgumentError(
                "$where_ gives the part rows $labels at index position $position no axis " *
                "name.",
            ),
        )
    end
    for label in labels
        (_, k) = parts.rows[label]
        if !(1 <= k <= length(parts.labels))
            throw(
                ArgumentError(
                    "$where_ gives the row \"$label\" at index position $position part $k, " *
                    "but the part labels are $(parts.labels).",
                ),
            )
        end
    end
    return
end

"""
Return the `PartGroup` of the part rows `labels` of `parts`, whose entities have the type `T`.
An entity is known by its id. Throw an `ArgumentError` that names the model, `key`, and the
labels when two rows give the same part of one entity.
"""
function _part_group(
    parts::PartRows,
    ::Type{T},
    labels::Vector{String},
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
) where {T}
    place_of = Dict{Int64, Int}()
    ids = Int64[]
    entity_labels = String[]
    places = Int[]
    for label in labels
        (entity, _) = parts.rows[label]
        id = IS.get_id(entity)
        push!(places, get!(place_of, id) do
            push!(ids, id)
            push!(entity_labels, String(IS.output_label(entity)))
            return length(ids)
        end)
    end
    cells = Int[
        place + (parts.rows[l][2] - 1) * length(ids) for (l, place) in zip(labels, places)
    ]
    label_of = Dict{Int, String}()
    for (label, cell, place) in zip(labels, cells, places)
        if haskey(label_of, cell)
            k = parts.rows[label][2]
            throw(
                ArgumentError(
                    "Model $model_label, key $(encode_key_as_string(key)): " *
                    "output_part_rows gives the rows \"$(label_of[cell])\" and \"$label\" " *
                    "at index position $position the same part $k " *
                    "(\"$(parts.labels[k])\") of the entity \"$(entity_labels[place])\".",
                ),
            )
        end
        label_of[cell] = label
    end
    return PartGroup(parts, T, ids, entity_labels, cells)
end

function _position_groups(
    ::AggregatePosition,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    ::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    rows = output_aggregate_rows(model, key, position)
    without = String[l for l in labels if !haskey(rows.members, l)]
    if !isempty(without)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): index position " *
                "$position is an AggregatePosition, but output_aggregate_rows gives no " *
                "members for the labels $without. Every label of an aggregate position " *
                "must be an aggregate row.",
            ),
        )
    end
    _check_aggregate_rows(rows, labels, model_label, key, position)
    return _PositionGroup[(String[], rows, :)]
end

"""
Throw an `ArgumentError` that names the model, `key`, and the labels when `rows` has no axis
name, or when an aggregate row of `labels` has no member.
"""
function _check_aggregate_rows(
    rows::AggregateRows,
    labels::Vector{String},
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
)
    where_ = "Model $model_label, key $(encode_key_as_string(key)): output_aggregate_rows"
    if isempty(rows.axis)
        throw(
            ArgumentError(
                "$where_ gives the aggregate rows $labels at index position $position no " *
                "axis name.",
            ),
        )
    end
    empty_rows = String[l for l in labels if isempty(rows.members[l])]
    if !isempty(empty_rows)
        throw(
            ArgumentError(
                "$where_ gives the aggregate rows $empty_rows at index position " *
                "$position no members. Every aggregate row has one member or more.",
            ),
        )
    end
    return
end

_has_no_rows(::Colon) = false
_has_no_rows(rows::Vector{Int}) = isempty(rows)

"""
Return the groups of the component rows `rows` of `labels` at the component position
`position` of `index`: one group of the position's type for a concrete position, and one
group per concrete type that `output_concrete_types` gives the labels of `rows` for an
abstract position, in order of type name. No component rows give no group.
"""
function _entity_groups(
    ::ConcretePosition,
    ::Any,
    ::String,
    ::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    ::Vector{String},
    rows::Union{Colon, Vector{Int}},
)
    if _has_no_rows(rows)
        return _PositionGroup[]
    end
    return _PositionGroup[(String[], index.positions[position], rows)]
end

function _entity_groups(
    ::AbstractPosition,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
    rows::Union{Colon, Vector{Int}},
)
    if _has_no_rows(rows)
        return _PositionGroup[]
    end
    types = position_concrete_types(
        model, model_label, key, index, position, _select_labels(rows, labels),
    )
    return _PositionGroup[
        (suffix, T, _compose_rows(rows, group)) for
        (suffix, T, group) in _concrete_type_groups(types)
    ]
end

"""
Return the rows of the labels of a position that `group` takes, where `group` indexes the
labels that `rows` takes.
"""
_compose_rows(::Colon, group::Vector{Int}) = group
_compose_rows(rows::Vector{Int}, group::Vector{Int}) = rows[group]

"""
Return one group per concrete type in `types`, the type of each label, as
`(suffix, type, rows)`, in order of type name.
"""
function _concrete_type_groups(types::Vector{DataType})
    rows_of = Dict{DataType, Vector{Int}}()
    for (i, T) in enumerate(types)
        push!(get!(rows_of, T) do
                return Int[]
            end, i)
    end
    return sort!(
        _PositionGroup[([string(nameof(T))], T, rows) for (T, rows) in rows_of];
        by = first,
    )
end

"""
Throw an `ArgumentError` that names the model, `key`, and the labels when the sparse entry
of `key` has aggregate rows or part rows at the index position `position` of `index`: an
`AggregatePosition`, `labels` that `output_aggregate_rows` gives members, or `labels` that
`output_part_rows` gives. The writer writes aggregate rows and part rows of dense entries
only. `model_label` names the model.
"""
function check_sparse_position(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    _check_sparse_position(
        index.positions[position], model, model_label, key, position, labels,
    )
    return
end

_check_sparse_position(
    ::Any,
    ::Any,
    ::String,
    ::OptimizationContainerKey,
    ::Int,
    ::Vector{String},
) = nothing

function _check_sparse_position(
    ::Type,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
    labels::Vector{String},
)
    rows = output_aggregate_rows(model, key, position)
    aggregate = String[l for l in labels if haskey(rows.members, l)]
    if !isempty(aggregate)
        throw(
            _sparse_rows_error(
                model_label,
                key,
                position,
                "has the aggregate rows $aggregate",
            ),
        )
    end
    parts = output_part_rows(model, key, position)
    part = String[l for l in labels if haskey(parts.rows, l)]
    if !isempty(part)
        throw(_sparse_rows_error(model_label, key, position, "has the part rows $part"))
    end
    return
end

function _check_sparse_position(
    ::AggregatePosition,
    ::Any,
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
    ::Vector{String},
)
    throw(_sparse_rows_error(model_label, key, position, "is an AggregatePosition"))
end

function _sparse_rows_error(
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
    what::String,
)
    return ArgumentError(
        "Model $model_label, key $(encode_key_as_string(key)): index position $position " *
        "of the sparse entry $what. The outputs writer writes aggregate rows and part " *
        "rows of dense entries only.",
    )
end
