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

"An index position that the outputs writer writes as aggregate rows."
struct AggregatePosition end

"""
What each index position of the arrays of an output key means. `positions` has one entry per
index position except time, in index order: a component type, a `LabelPosition`, a
`RenamedLabelPosition`, or an `AggregatePosition()`. `time` is the position of time among
all index positions. The writer moves time to the end of the values it writes.
"""
struct OutputIndex{P <: Tuple}
    positions::P
    time::Int
end

Base.:(==)(a::OutputIndex, b::OutputIndex) =
    a.time == b.time && a.positions == b.positions
Base.hash(i::OutputIndex, h::UInt) = hash(i.positions, hash(i.time, h))

"""
Return the `OutputIndex` of `key`. The default reads the component type of the key: one
component position and time last, and for a `ComponentPairKey{A, B}` the positions `B` then
`A`. A domain package adds a method for a key whose arrays have other positions.
"""
output_index(::OptimizationContainerKey{T, U}) where {T, U} = OutputIndex((U,), 2)
output_index(::OptimizationContainerKey{T, ComponentPairKey{A, B}}) where {T, A, B} =
    OutputIndex((B, A), 3)

_index_count(index::OutputIndex) = length(index.positions) + 1

"Return `true` if `count` index positions fit `index`: its positions plus time, with time among them."
function index_fits(index::OutputIndex, count::Int)
    return _index_count(index) == count && 1 <= index.time <= count
end

"Return why `index` does not fit the `count` index positions of the arrays of `key`."
function index_mismatch_message(
    key::OptimizationContainerKey,
    index::OutputIndex,
    count::Int,
)
    return "Key $(encode_key_as_string(key)): output_index has " *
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

"""
Return the permutation of `count` index positions that puts time last and reverses the other
positions, the order of the values that the writer hands to the dataset.
"""
function time_last_order(count::Int, time::Int)
    return (reverse(filter(!=(time), collect(1:count)))..., time)
end

"Return the dimension of the first index position that is not time."
first_position_dim(time::Int) = isone(time) ? 2 : 1
