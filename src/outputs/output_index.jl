"""
An index position of an output key whose labels are not components. The dataset has a label
axis named `name` with the labels of the position.
"""
struct LabelPosition
    name::String
end

"""
A label position whose index labels are written under other names. `labels` maps each index
label to the label that the dataset holds; every index label must be a key of `labels`.
"""
struct RenamedLabelPosition
    name::String
    labels::Dict{String, String}
end

Base.:(==)(a::RenamedLabelPosition, b::RenamedLabelPosition) =
    a.name == b.name && a.labels == b.labels
Base.hash(p::RenamedLabelPosition, h::UInt) = hash(p.labels, hash(p.name, h))

"""
An index position whose every row is an aggregate: a set of entities with no id of its own.
`output_aggregate_rows` gives the members of each row, and the dataset has an aggregate
axis.
"""
struct AggregatePosition end

"""
What each index position of the arrays of an output key means. `positions` has one entry per
index position except time, in index order: a component type, a `LabelPosition`, a
`RenamedLabelPosition`, or an `AggregatePosition()`. `time` is the position of time among
all index positions. The stores hold each array with time moved to its last position.
"""
struct OutputIndex{P <: Tuple}
    positions::P
    time::Int
end

Base.:(==)(a::OutputIndex, b::OutputIndex) =
    a.time == b.time && a.positions == b.positions
Base.hash(i::OutputIndex, h::UInt) = hash(i.positions, hash(i.time, h))

"""
Return the `OutputIndex` of `key` in the model `model`. The writer and `check_output_traits`
call this form. The default returns `output_index(key)`. A domain package adds a method on its
model type for a key whose index needs domain knowledge or whose signature names no type the
package owns.
"""
output_index(model, key::OptimizationContainerKey) = output_index(key)

"""
Return the `OutputIndex` of `key` from its types alone. The default reads the component type
of the key: one component position and time last, and for a [`ComponentPairKey`](@ref)`{A, B}`
the positions `B` then `A`. The piecewise linear slope and breakpoint parameters and block
width constraints have the component, then a label position (`tranche`, `breakpoint`, or
`block`), then time. A package adds a method for a key type it owns whose arrays have other
positions. See also `output_index(model, key)`.
"""
output_index(::OptimizationContainerKey{T, U}) where {T, U} = OutputIndex((U,), 2)
output_index(::OptimizationContainerKey{T, ComponentPairKey{A, B}}) where {T, A, B} =
    OutputIndex((B, A), 3)
output_index(::ParameterKey{<:AbstractPiecewiseLinearSlopeParameter, U}) where {U} =
    OutputIndex((U, LabelPosition("tranche")), 3)
output_index(::ParameterKey{<:AbstractPiecewiseLinearBreakpointParameter, U}) where {U} =
    OutputIndex((U, LabelPosition("breakpoint")), 3)
output_index(::ConstraintKey{<:AbstractPiecewiseLinearBlockWidthConstraint, U}) where {U} =
    OutputIndex((U, LabelPosition("block")), 3)

_index_count(index::OutputIndex) = length(index.positions) + 1

"Return `true` if `count` index positions fit `index`: its positions plus time, with time among them."
function index_fits(index::OutputIndex, count::Int)
    return _index_count(index) == count && 1 <= index.time <= count
end

"""
Return why `index` does not fit the `count` index positions of the arrays of `key` in the
model named `model_label`.
"""
function index_mismatch_message(
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    count::Int,
)
    return "Model $model_label, key $(encode_key_as_string(key)): output_index has " *
           "$(length(index.positions)) positions and time position $(index.time), but " *
           "the arrays have $count index positions. Define IOM.output_index for the key " *
           "with one position per index position except time."
end

_is_component_position(::Type) = true
_is_component_position(::Any) = false

"""
Return the label of each index position of `array` except time, as strings, in index order.
"""
function column_labels(array::DenseAxisArray, index::OutputIndex)
    return Vector{String}[
        String[string(l) for l in axes(array, d)] for d in 1:ndims(array) if d != index.time
    ]
end

# The index of the store arrays of a key whose container arrays have the index `index`: the
# stores move time last and keep the other positions in order.
_store_index(index::OutputIndex) = OutputIndex(index.positions, _index_count(index))

"""
Return the permutation of `count` index positions that puts time last and reverses the other
positions, the order of the values that the writer hands to the dataset.
"""
function time_last_order(count::Int, time::Int)
    return (reverse(filter(!=(time), collect(1:count)))..., time)
end

"""
The rows of each dimension of an array of values that a dataset holds: `:` for every row of a
dimension, or a `Vector{Int}` of the rows it takes, in the order it writes them. There is one
entry per dimension of the array, time included.
"""
struct PositionSelection
    rows::Vector{Union{Colon, Vector{Int}}}
end

"The selection of every row of the `count` dimensions of an array."
PositionSelection(count::Int) =
    PositionSelection(Union{Colon, Vector{Int}}[Colon() for _ in 1:count])

# `p` counts the positions except time.
function _position_dim(p::Int, time::Int)
    if p < time
        return p
    end
    return p + 1
end

"""
The selection of the `rows` of the index positions of `count` dimensions, one entry per
position except time, in index order, where `time` is the dimension of time. Time keeps every row.
"""
function PositionSelection(count::Int, time::Int, rows::Vector{<:Union{Colon, Vector{Int}}})
    IS.@assert_op length(rows) == count - 1
    selection = PositionSelection(count)
    for (p, r) in enumerate(rows)
        selection.rows[_position_dim(p, time)] = r
    end
    return selection
end

"Return the part of `data` that `selection` takes, as a view."
select_rows(data::AbstractArray, selection::PositionSelection) =
    view(data, selection.rows...)

"The layout of a key whose container array is dense: the store holds it as it is."
struct DenseEntry end

"""
The layout of a key whose container array is sparse. The store holds it as a dense array with
one column per index tuple without time, named by `encode_tuple_to_column`. `count` is the
number of index positions of the container array, time included. `columns` are the store
column names in store order, and `tuples[c]` has the label of column `c` at each position
except time.
"""
struct SparseEntry
    count::Int
    columns::Vector{String}
    tuples::Vector{Vector{String}}
end

"""
Return the layout of the container array `array` of `key` in the model named `model`,
whose index is `index`: a
`SparseEntry` for a sparse array, and a `DenseEntry` for a dense one. The columns are rebuilt
from the keys of the array, because a component name can hold the name delimiter and a joined
column name does not split back into its labels.
"""
entry_layout(::DenseAxisArray, ::String, ::OptimizationContainerKey, ::OutputIndex) =
    DenseEntry()

function entry_layout(
    array::SparseAxisArray{T, N},
    model::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
) where {T, N}
    if index.time != N
        throw(
            ArgumentError(
                "Model $model, key $(encode_key_as_string(key)): the store flattens a sparse array " *
                "with time at its last position, $N, but output_index has time at " *
                "position $(index.time).",
            ),
        )
    end
    tuple_of_column = Dict{String, Vector{String}}()
    for k in keys(array.data)
        get!(tuple_of_column, encode_tuple_to_column(k[1:(N - 1)])) do
            return String[string(l) for l in k[1:(N - 1)]]
        end
    end
    columns = sort!(collect(keys(tuple_of_column)))
    return SparseEntry(N, columns, [tuple_of_column[c] for c in columns])
end

_layout_count(::DenseEntry, array::DenseAxisArray) = ndims(array)
_layout_count(layout::SparseEntry, ::DenseAxisArray) = layout.count
