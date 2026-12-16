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
gets, what the dataset writes at the position (a type, a label position, or
`AggregateRows`), and the rows of the group in `labels`, `:` for all. At a component
position, the labels that `output_aggregate_rows` gives members form one group, and
`output_concrete_types` types the other labels. `model_label` names the model in errors.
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
    aggregate = findall(l -> haskey(rows.members, l), labels)
    kind = _position_kind(T)
    if isempty(aggregate)
        return _entity_groups(kind, model, model_label, key, index, position, labels, :)
    end
    _check_aggregate_rows(rows, labels[aggregate], model_label, key, position)
    entity = findall(l -> !haskey(rows.members, l), labels)
    groups = _entity_groups(kind, model, model_label, key, index, position, labels, entity)
    push!(groups, (String[_AGGREGATES_SUFFIX], rows, aggregate))
    return groups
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
of `key` has aggregate rows at the index position `position` of `index`: an
`AggregatePosition`, or `labels` that `output_aggregate_rows` gives members. The writer
writes aggregate rows of dense entries only. `model_label` names the model.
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
            _sparse_aggregate_error(
                model_label,
                key,
                position,
                "has the aggregate rows $aggregate",
            ),
        )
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
    throw(_sparse_aggregate_error(model_label, key, position, "is an AggregatePosition"))
end

function _sparse_aggregate_error(
    model_label::String,
    key::OptimizationContainerKey,
    position::Int,
    what::String,
)
    return ArgumentError(
        "Model $model_label, key $(encode_key_as_string(key)): index position $position " *
        "of the sparse entry $what. The outputs writer writes aggregate rows of dense " *
        "entries only.",
    )
end
