_float_column(stats, field::Symbol) = Float64[to_nan(getfield(s, field)) for s in stats]
_int_column(stats, field::Symbol) = Int64[getfield(s, field) for s in stats]

function _natural_column(name::String, quantity_kind::String, units::String)
    return IS.OutputColumn(name, "f64", quantity_kind, IS.NU, units)
end

_seconds_column(name::String) = _natural_column(name, "Duration", "s")

# The objective has no unit: IOM does not know the currency of the model.
"Return the `optimizer_stats` table description and its columns for `stats`."
function optimizer_stats_table(stats::AbstractDict)
    rows = collect(values(stats))
    table = IS.OutputTable(
        "optimizer_stats",
        length(rows),
        [
            IS.OutputColumn("execution", "i64"),
            IS.OutputColumn("objective_value", "f64"),
            IS.OutputColumn("termination_status", "i64"),
            IS.OutputColumn("primal_status", "i64"),
            IS.OutputColumn("dual_status", "i64"),
            _seconds_column("solve_time"),
            _seconds_column("solver_solve_time"),
            IS.OutputColumn("objective_bound", "f64"),
            _natural_column("relative_gap", "Fraction", "1"),
        ],
    )
    columns = (
        execution = collect(Int64, 1:length(rows)),
        objective_value = _float_column(rows, :objective_value),
        termination_status = _int_column(rows, :termination_status),
        primal_status = _int_column(rows, :primal_status),
        dual_status = _int_column(rows, :dual_status),
        solve_time = _float_column(rows, :solve_time),
        solver_solve_time = _float_column(rows, :solver_solve_time),
        objective_bound = _float_column(rows, :objective_bound),
        relative_gap = _float_column(rows, :relative_gap),
    )
    return (table, columns)
end

"Return the arrays of `key` in `store`, one per execution, in execution order."
function store_arrays(store::DecisionModelStore, key::OptimizationContainerKey)
    container = get_data_field(store, get_store_container_type(key))
    return collect(values(container[key]))
end

"Return the array of `key` in `store`. The array holds every execution."
function store_arrays(store::EmulationModelStore, key::OptimizationContainerKey)
    container = get_data_field(store, get_store_container_type(key))
    return [container[key].values]
end

"""
Return the values of one execution in Julia order of the dataset axes, without `execution`:
time first, then the other index positions in reverse order. `time` is the time position of
`data`. `selection` takes rows of the dimensions of `data`.
"""
function execution_slice(data::AbstractArray, time::Int, selection::PositionSelection)
    return permutedims(
        select_rows(data, selection),
        (time, reverse(filter(!=(time), collect(1:ndims(data))))...),
    )
end

execution_slice(data::AbstractArray, time::Int) =
    execution_slice(data, time, PositionSelection(ndims(data)))

execution_slice(array::DenseAxisArray, time::Int, selection::PositionSelection) =
    execution_slice(array.data, time, selection)

execution_slice(array::DenseAxisArray, time::Int) = execution_slice(array.data, time)

# The fill value of an f64 dataset, which `IS.dataset_descriptor` declares.
const _FILL_VALUE = NaN

"Return the values of the store array `array` of a dense key, as the store holds them."
_entry_data(::DenseEntry, array::DenseAxisArray) = array.data

"""
Return the store array `array` of a sparse key as a dense array: the component rows, then the
label axes, then time. `scatter` may hold only some of the columns of `array`. A cell that no
column reaches holds the fill value.
"""
function _entry_data(scatter::SparseScatter, array::DenseAxisArray)
    steps = size(array.data, 2)
    values = fill(_FILL_VALUE, prod(scatter.shape), steps)
    for (r, cell) in zip(scatter.store_rows, scatter.cells)
        for t in 1:steps
            values[cell, t] = array.data[r, t]
        end
    end
    return reshape(values, Tuple(vcat(scatter.shape, steps)))
end

"""
How the writer places the part rows of one entity type in the values of their dataset: the
dimension `dim` of a store array becomes two, `entities` entities and then `parts` parts. The
store row `store_rows[r]` goes to the cell `cells[r]` of those two, entity first. A cell that
no row reaches holds the fill value.
"""
struct PartScatter
    dim::Int
    entities::Int
    parts::Int
    store_rows::Vector{Int}
    cells::Vector{Int}
end

"Return the `PartScatter` of `group` at the dimension `dim`, whose store rows are `rows`."
function _part_scatter(group::PartGroup, dim::Int, rows::Vector{Int})
    return PartScatter(dim, length(group.ids), length(group.rows.labels), rows, group.cells)
end

"Return the store array `array` of a dense key with the dimension `scatter.dim` split in two."
_entry_data(scatter::PartScatter, array::DenseAxisArray) = _part_values(scatter, array.data)

function _part_values(scatter::PartScatter, data::AbstractArray{T, N}) where {T, N}
    dims = size(data)
    before = prod(i -> dims[i], 1:(scatter.dim - 1); init = 1)
    after = prod(i -> dims[i], (scatter.dim + 1):N; init = 1)
    source = reshape(data, before, dims[scatter.dim], after)
    values = fill(_FILL_VALUE, before, scatter.entities * scatter.parts, after)
    for (r, cell) in zip(scatter.store_rows, scatter.cells)
        values[:, cell, :] .= view(source, :, r, :)
    end
    return reshape(values, ntuple(i -> _part_dim_length(dims, scatter, i), Val(N + 1)))
end

function _part_dim_length(dims::Tuple, scatter::PartScatter, i::Int)
    if i < scatter.dim
        return dims[i]
    elseif i == scatter.dim
        return scatter.entities
    elseif i == scatter.dim + 1
        return scatter.parts
    end
    return dims[i - 1]
end

"The index position of time in the values that `_entry_data` returns."
_entry_time(::DenseEntry, time::Int) = time
_entry_time(scatter::SparseScatter, ::Int) = length(scatter.shape) + 1

function _entry_time(scatter::PartScatter, time::Int)
    if time > scatter.dim
        return time + 1
    end
    return time
end

const _MODEL_AXIS_NAMES = (
    IS.axis_name(IS.ExecutionAxis),
    IS.axis_name(IS.HorizonAxis),
    IS.axis_name(IS.TimeAxis),
)

"Return `true` when every axis of `d` is a model axis, so it holds one vector per execution."
_is_flat(d::IS.OutputDataset) = all(in(_MODEL_AXIS_NAMES), IS.get_axis_names(d))

function _dataset_values(d::IS.OutputDataset, values::AbstractArray)
    if _is_flat(d)
        return vec(values)
    end
    return values
end

function _decision_values(slice::AbstractArray, has_horizon::Bool, flat::Bool)
    if !has_horizon
        return dropdims(slice; dims = 1)
    end
    if flat
        return vec(slice)
    end
    return slice
end

# A container with no entries (e.g. a sparse container that no index filled) is stored
# with a zero-length label axis. It has no data to write, so the artifact omits it.
function _has_no_elements(array::DenseAxisArray)
    return any(iszero, size(array)[1:(end - 1)])
end

function _all_arrays_empty(store::AbstractModelStore, key::OptimizationContainerKey)
    arrays = store_arrays(store, key)
    empty_executions = findall(_has_no_elements, arrays)
    if isempty(empty_executions)
        return false
    end
    if length(empty_executions) != length(arrays)
        throw(
            ArgumentError(
                "key $(encode_key_as_string(key)) has no elements in executions " *
                "$empty_executions but has elements in the others",
            ),
        )
    end
    return true
end

function _store_keys(store::AbstractModelStore)
    keys_found = OptimizationContainerKey[]
    skipped = String[]
    no_elements = String[]
    for type in STORE_CONTAINERS
        for key in Base.keys(get_data_field(store, type))
            if !writes_output_dataset(key)
                push!(skipped, encode_key_as_string(key))
            elseif _all_arrays_empty(store, key)
                push!(no_elements, encode_key_as_string(key))
            else
                push!(keys_found, key)
            end
        end
    end
    if !isempty(skipped)
        @info "Outputs artifact skips keys that write no dataset: $(join(sort!(skipped), ", "))"
    end
    if !isempty(no_elements)
        @info "Outputs artifact skips keys with no elements: $(join(sort!(no_elements), ", "))"
    end
    return sort!(keys_found; by = encode_key_as_string)
end

function _trailing_axes(
    ::DecisionModelStore,
    key::OptimizationContainerKey,
    array::DenseAxisArray,
    time::Int,
    params::ModelStoreParams,
)
    horizon = get_horizon_count(params)
    steps = length(axes(array, time))
    if steps == horizon
        return [IS.axis_name(IS.HorizonAxis)]
    end
    if isone(steps)
        return String[]
    end
    throw(
        ArgumentError(
            "Key $(encode_key_as_string(key)) has $steps time steps, expected $horizon or 1.",
        ),
    )
end

_trailing_axes(
    ::EmulationModelStore,
    ::OptimizationContainerKey,
    ::DenseAxisArray,
    ::Int,
    ::Any,
) = String[]

_data_axes(::DecisionModelStore, components::Vector{String}, trailing::Vector{String}) =
    vcat([IS.axis_name(IS.ExecutionAxis)], components, trailing)
_data_axes(::EmulationModelStore, components::Vector{String}, ::Vector{String}) =
    vcat([IS.axis_name(IS.TimeAxis)], components)

"""
Where the values of a dataset come from: the store arrays of `key`, which `layout` turns into
values (see `_entry_data`), with time at the dimension `time` of the values, and the rows of
the values that `selection` takes. `layout` is `DenseEntry()`, a `SparseScatter`, or a
`PartScatter`.
"""
struct ValueSource{L}
    key::OptimizationContainerKey
    time::Int
    selection::PositionSelection
    layout::L
end

"Return the values of `source` in the store array `array` of one execution, as `execution_slice` orders them."
function _source_values(source::ValueSource, array::DenseAxisArray)
    return execution_slice(_entry_data(source.layout, array), source.time, source.selection)
end

"Return the dimensions of the values of `source` except time, in order."
_value_dims(source::ValueSource) =
    filter(!=(source.time), collect(1:length(source.selection.rows)))

"""
Return `source` with only the rows `rows[i]` of the dimension `dims[i]` of what it takes, for
each `i`.
"""
function _take_rows(source::ValueSource, dims::Vector{Int}, rows::Vector{Vector{Int}})
    selected = copy(source.selection.rows)
    for (dim, r) in zip(dims, rows)
        selected[dim] = _compose_rows(selected[dim], r)
    end
    return ValueSource(source.key, source.time, PositionSelection(selected), source.layout)
end

"""
A check that the store holds the same values at the cells that two keys share. `dropped`
takes the cells that the dataset `left_out` of a later key leaves out, and `kept` the same
cells, in the same order, of the dataset `dataset`, which holds them. For each axis, `rows`
names the rows or labels that `dropped` takes, and `dims` is the dimension of the axis in
what `_source_values` returns. `held` marks the cells of `dropped` that the later key has a
value at, in the order of `_source_values` without time; the check compares only those.
"""
struct SharedRowCheck{K, D, N}
    kept::ValueSource{K}
    dropped::ValueSource{D}
    dataset::String
    left_out::String
    rows::Vector{Vector{String}}
    dims::Vector{Int}
    held::BitArray{N}
end

"""
A dataset of a key, where its values come from, and the checks of the rows it holds that the
datasets of later keys leave out.
"""
struct KeyDataset{L}
    dataset::IS.OutputDataset
    source::ValueSource{L}
    shared::Vector{SharedRowCheck}
end

"""
A dataset of a key before the writer adds its axes: its name and qualifiers, the planned
axis of each dimension of its values except time, in order, the cells of those dimensions
that the key has rows for (see `_held_cells`), its trailing model axes, and where its values
come from.
"""
struct DatasetPlan
    name::String
    qualifiers::Dict{String, String}
    axes::Vector{PlannedAxis}
    held::BitArray
    trailing::Vector{String}
    source::ValueSource
end

function _key_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
)
    return _key_dataset_plans!(reg, store, sys, key, params, nothing)
end

function _data_axes_of(
    reg::AxisRegistry,
    store::AbstractModelStore,
    components::Vector{String},
    trailing::Vector{String},
)
    return IS.OutputAxis[reg.axes[name] for name in _data_axes(store, components, trailing)]
end

_componentless_qualifiers(::OptimizationContainerKey, meaning::KeyQualifiers) =
    meaning.qualifiers

function _componentless_qualifiers(key::OptimizationContainerKey, ::KeyEntityQualifiers)
    throw(
        ArgumentError(
            "output_key_meaning gives key $(encode_key_as_string(key)) an entity, but the " *
            "key has no component axis to hold it.",
        ),
    )
end

"""
Return the `DatasetPlan`s of `key`. The dataset is named by the key string and has the
qualifiers of `output_key_meaning(model, key)`.
"""
function _key_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
    model,
)
    array = first(store_arrays(store, key))
    name = encode_key_as_string(key)
    container_array = _checked_container_array(reg, model, key)
    meaning = output_key_meaning(model, key)
    if is_componentless(key, array)
        time = ndims(array)
        return DatasetPlan[DatasetPlan(
            name,
            _componentless_qualifiers(key, meaning),
            PlannedAxis[],
            trues(()),
            _trailing_axes(store, key, array, time, params),
            ValueSource(key, time, PositionSelection(ndims(array)), DenseEntry()),
        )]
    end
    index = output_index(model, key)
    layout = entry_layout(container_array, reg.model, key, index)
    plans = _entry_dataset_plans!(
        reg, store, sys, key, params, model, array, index, meaning, layout,
    )
    for plan in plans
        _check_distinct_labels(reg.model, key, plan.name, plan.axes)
    end
    return plans
end

"""
Throw an `ArgumentError` that names the model, `key`, the dataset `dataset_name`, the axis,
and the label when a label axis of `axes` holds a label twice. The outputs file matches the
cells of datasets by label text.
"""
function _check_distinct_labels(
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
    axes::Vector{PlannedAxis},
)
    for axis in axes
        _check_distinct_labels(model_label, key, dataset_name, axis)
    end
    return
end

_check_distinct_labels(::String, ::OptimizationContainerKey, ::String, ::PlannedAxis) =
    nothing

function _check_distinct_labels(
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
    axis::PlannedLabelAxis,
)
    seen = Set{String}()
    for label in axis.labels
        if label in seen
            throw(
                ArgumentError(
                    "Model $model_label, key $(encode_key_as_string(key)), dataset " *
                    "$dataset_name: the label axis $(axis.name) holds the label " *
                    "\"$label\" more than once. Each index label needs its own label.",
                ),
            )
        end
        push!(seen, label)
    end
    return
end

"""
Return the array of `key` in the optimization container of `model`, the multiplier array for a
parameter. The container holds every key of the store, in the field that holds the store's
container type. Throw an `ArgumentError` that names the model and `key` when it does not.
"""
function _checked_container_array(reg::AxisRegistry, model, key::OptimizationContainerKey)
    entries = getfield(get_optimization_container(model), get_store_container_type(key))
    if !haskey(entries, key)
        throw(
            ArgumentError(
                "Model $(reg.model): the store holds key $(encode_key_as_string(key)), " *
                "but the optimization container of the model does not.",
            ),
        )
    end
    return _array_of(entries[key])
end

function _check_index_fits(
    reg::AxisRegistry,
    key::OptimizationContainerKey,
    index::OutputIndex,
    count::Int,
)
    if !index_fits(index, count)
        throw(
            ArgumentError(
                "Model $(reg.model): " * index_mismatch_message(key, index, count),
            ),
        )
    end
    return
end

function _entry_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
    model,
    array::DenseAxisArray,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::DenseEntry,
)
    name = encode_key_as_string(key)
    _check_index_fits(reg, key, index, _layout_count(layout, array))
    labels = column_labels(array, index)
    trailing = _trailing_axes(store, key, array, index.time, params)
    plans = DatasetPlan[]
    for (suffix, groups, rows) in _dense_splits(model, reg.model, key, index, labels)
        dataset_name = dataset_name_with_suffix(name, suffix)
        (axes, held) =
            _split_axes(reg, sys, index, meaning, labels, dataset_name, groups, rows)
        source = _dense_source(key, ndims(array), index.time, groups, rows)
        push!(
            plans,
            DatasetPlan(dataset_name, meaning.qualifiers, axes, held, trailing, source),
        )
    end
    return plans
end

"""
Return the `ValueSource` of a dataset of the dense key `key`, whose store arrays have `count`
dimensions with time at `time`. `groups` and `rows` give what the dataset writes at each
index position and the rows it takes there. A `PartGroup` splits the dimension of its
position in two.
"""
function _dense_source(
    key::OptimizationContainerKey,
    count::Int,
    time::Int,
    groups::Vector{Any},
    rows::Vector{Union{Colon, Vector{Int}}},
)
    selection = PositionSelection(count, time, rows)
    part_at = findall(_is_part_group, groups)
    if isempty(part_at)
        return ValueSource(key, time, selection, DenseEntry())
    end
    p = only(part_at)
    scatter = _part_scatter(groups[p], _position_dim(p, time), rows[p])
    d = scatter.dim
    split = vcat(
        selection.rows[1:(d - 1)],
        Union{Colon, Vector{Int}}[Colon(), Colon()],
        selection.rows[(d + 1):end],
    )
    return ValueSource(key, _entry_time(scatter, time), PositionSelection(split), scatter)
end

_select_labels(::Colon, labels::Vector{String}) = labels
_select_labels(rows::Vector{Int}, labels::Vector{String}) = labels[rows]

"""
Return the groups of each index position of `index`, whose distinct labels are `labels` (see
`position_groups`). `model_label` names the model in errors. Throw an `ArgumentError` that
names the model, `key` and the positions when more than one index position has aggregate
rows or part rows, counting an `AggregatePosition`: a dataset name does not say which
position holds them.
"""
function _split_position_groups(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    labels::Vector{Vector{String}},
)
    groups_at = [
        position_groups(model, model_label, key, index, p, labels[p]) for
        p in eachindex(index.positions)
    ]
    split_at = findall(groups -> any(_is_split_group, groups), groups_at)
    if length(split_at) > 1
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): index positions " *
                "$split_at have aggregate rows or part rows. The writer writes aggregate " *
                "rows and part rows at one index position of a key at most.",
            ),
        )
    end
    return groups_at
end

"""
Return the datasets that a dense entry splits into, as `(suffix, positions, rows)`: the name
suffix parts, what the dataset writes at each index position except time (see
`position_groups`), and the rows of each such position that it takes. There is one dataset
per combination of the groups of the positions, in order of suffix. `model_label` names the
model in errors. See `_split_position_groups` for the positions that may split off rows.
"""
function _dense_splits(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    labels::Vector{Vector{String}},
)
    groups_at = _split_position_groups(model, model_label, key, index, labels)
    splits = Tuple{Vector{String}, Vector{Any}, Vector{Union{Colon, Vector{Int}}}}[]
    for combination in Iterators.product(groups_at...)
        push!(
            splits,
            (
                reduce(vcat, [g[1] for g in combination]),
                Any[g[2] for g in combination],
                Union{Colon, Vector{Int}}[g[3] for g in combination],
            ),
        )
    end
    return sort!(splits; by = first)
end

_is_split_group(group::_PositionGroup) = _splits_off(group[2])
_splits_off(::AggregateRows) = true
_splits_off(::PartGroup) = true
_splits_off(::Any) = false

"""
Return the datasets that a sparse entry splits into, as `(suffix, positions, part)`: the
name suffix parts, what the dataset writes at each index position except time (see
`position_groups`), and the tuples of `layout` that it holds. The groups of a position come
from its distinct labels. The tuples whose labels fall in the same group at every position
form one dataset, in order of suffix. `model_label` names the model in errors. See
`_split_position_groups` for the positions that may split off rows.
"""
function _sparse_splits(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    layout::SparseEntry,
)
    labels = Vector{String}[]
    places = Vector{Int}[]
    for p in eachindex(index.positions)
        (distinct, label_places) = _first_appearance(String[t[p] for t in layout.tuples])
        push!(labels, distinct)
        push!(places, label_places)
    end
    groups_at = _split_position_groups(model, model_label, key, index, labels)
    group_of = [_label_groups(g, length(l)) for (g, l) in zip(groups_at, labels)]
    tuples_of = Dict{Vector{Int}, Vector{Int}}()
    for c in eachindex(layout.tuples)
        combination = Int[group_of[p][places[p][c]] for p in eachindex(places)]
        push!(get!(tuples_of, combination) do
                return Int[]
            end, c)
    end
    splits = Tuple{Vector{String}, Vector{Any}, SparseEntry}[]
    for (combination, tuples) in tuples_of
        groups = [groups_at[p][g] for (p, g) in enumerate(combination)]
        push!(
            splits,
            (
                reduce(vcat, [g[1] for g in groups]; init = String[]),
                Any[g[2] for g in groups],
                SparseEntry(layout.count, layout.columns[tuples], layout.tuples[tuples]),
            ),
        )
    end
    return sort!(splits; by = first)
end

"Return the place in `groups` of the group of each of the `n` labels of a position."
function _label_groups(groups::Vector{_PositionGroup}, n::Int)
    group_of = zeros(Int, n)
    for (g, group) in enumerate(groups)
        group_of[group[3]] .= g
    end
    IS.@assert_op count(iszero, group_of) == 0
    return group_of
end

"""
Return the planned axes of the dataset `dataset_name` of a split of a key, whose positions
are `positions`, and the cells of its axes that the key has rows for (see `_held_cells`). A
dense entry, whose labels are `labels`, takes the rows `rows`; a sparse entry, whose layout
is `whole`, holds the tuples of `part`.
"""
function _split_axes(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    labels::Vector{Vector{String}},
    dataset_name::String,
    positions::Vector{Any},
    rows::Vector{Union{Colon, Vector{Int}}},
)
    axes = plan_dataset_axes!(
        reg,
        sys,
        OutputIndex(Tuple(positions), index.time),
        meaning,
        Vector{String}[_select_labels(r, l) for (r, l) in zip(rows, labels)],
        dataset_name,
    )
    return (axes, _held_cells(positions, axes))
end

function _split_axes(
    reg::AxisRegistry,
    sys,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    whole::SparseEntry,
    dataset_name::String,
    positions::Vector{Any},
    part::SparseEntry,
)
    (axes, scatter) = plan_dataset_axes!(
        reg,
        sys,
        OutputIndex(Tuple(positions), index.time),
        meaning,
        part,
        dataset_name,
        whole,
    )
    return (axes, _held_cells(scatter))
end

"""
Return the cells of the values of a dataset, one dimension per axis except the model axes,
that its key has rows for. A dense dataset, whose positions are `positions` and whose axes
are `axes`, has rows for every cell except the parts that no row of a `PartGroup` gives. A
sparse dataset has rows for the cells that `scatter` places a store column in. The other
cells hold the fill value.
"""
function _held_cells(positions::Vector{Any}, axes::Vector{PlannedAxis})
    held = trues(Tuple(_row_count(axis) for axis in axes))
    d = 1
    for position in positions
        _clear_absent_parts!(held, position, d)
        d += _axis_count(position)
    end
    return held
end

_held_cells(scatter::SparseScatter) = _cells_at(scatter.shape, scatter.cells)

"Return the cells of an array of the size `shape` whose linear indices are `cells`."
function _cells_at(shape::Vector{Int}, cells::Vector{Int})
    held = falses(Tuple(shape))
    held[cells] .= true
    return held
end

"The number of axes that a position of a dense dataset gives."
_axis_count(::PartGroup) = 2
_axis_count(::Any) = 1

"""
Clear the cells of `held` of the parts that no row of `group`, whose entity axis is the
dimension `d`, gives.
"""
function _clear_absent_parts!(held::BitArray, group::PartGroup, d::Int)
    entities = length(group.ids)
    parts = length(group.rows.labels)
    shape = ones(Int, ndims(held))
    shape[d] = entities
    shape[d + 1] = parts
    held .&= reshape(_cells_at([entities, parts], group.cells), Tuple(shape))
    return
end

_clear_absent_parts!(::BitArray, ::Any, ::Int) = nothing

"Return `held` with only the rows `rows[i]` of the dimension `at[i]`, for each `i`."
_take_cells(held::BitArray, at::Vector{Int}, rows::Vector{Vector{Int}}) =
    held[_cell_index(ndims(held), at, rows)...]

"""
Return an index of `n` dimensions that takes the rows `rows[i]` of the dimension `at[i]`,
for each `i`, and every row of the other dimensions.
"""
function _cell_index(n::Int, at::Vector{Int}, rows::Vector{Vector{Int}})
    index = Union{Colon, Vector{Int}}[Colon() for _ in 1:n]
    for (d, r) in zip(at, rows)
        index[d] = r
    end
    return index
end

"""
Return `axes` and `held`, the cells of them that a dataset has rows for, with only the rows
`rows[i]` of the axis `at[i]`, for each `i`.
"""
function _keep_axis_rows(
    axes::Vector{PlannedAxis},
    held::BitArray,
    at::Vector{Int},
    rows::Vector{Vector{Int}},
)
    kept = copy(axes)
    for (d, r) in zip(at, rows)
        kept[d] = _keep_rows(axes[d], r)
    end
    return (kept, _take_cells(held, at, rows))
end

"""
Return the number of component and aggregate axes of the dataset of a split whose positions
are `positions`. A dense entry, whose split takes rows, has one per component position,
part group, or aggregate rows. A sparse entry, whose split holds tuples, has one component
axis for its component positions and part group, and one per aggregate rows.
"""
_entity_axis_count(positions::Vector{Any}, ::Vector{Union{Colon, Vector{Int}}}) =
    count(p -> _is_component_position(p) || _splits_off(p), positions)

function _entity_axis_count(positions::Vector{Any}, ::SparseEntry)
    aggregates = count(_is_aggregate_rows, positions)
    if any(_is_component_position, positions)
        return aggregates + 1
    end
    return aggregates
end

"Throw an `ArgumentError` that names the model and `key` when a store array of `key` has other columns than `layout`."
function _check_sparse_columns(
    reg::AxisRegistry,
    store::AbstractModelStore,
    key::OptimizationContainerKey,
    layout::SparseEntry,
)
    for (i, array) in enumerate(store_arrays(store, key))
        if String[string(l) for l in axes(array, 1)] != layout.columns
            throw(
                ArgumentError(
                    "Model $(reg.model), key $(encode_key_as_string(key)): the columns of " *
                    "the store array $i differ from the keys of its sparse container array.",
                ),
            )
        end
    end
    return
end

function _entry_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
    model,
    array::DenseAxisArray,
    index::OutputIndex,
    meaning::OutputKeyMeaning,
    layout::SparseEntry,
)
    name = encode_key_as_string(key)
    _check_index_fits(reg, key, index, _layout_count(layout, array))
    _check_sparse_columns(reg, store, key, layout)
    trailing = _trailing_axes(store, key, array, ndims(array), params)
    plans = DatasetPlan[]
    for (suffix, positions, part) in _sparse_splits(model, reg.model, key, index, layout)
        dataset_name = dataset_name_with_suffix(name, suffix)
        (axes, scatter) = plan_dataset_axes!(
            reg,
            sys,
            OutputIndex(Tuple(positions), index.time),
            meaning,
            part,
            dataset_name,
            layout,
        )
        source = ValueSource(
            key,
            _entry_time(scatter, ndims(array)),
            PositionSelection(length(scatter.shape) + 1),
            scatter,
        )
        held = _held_cells(scatter)
        push!(
            plans,
            DatasetPlan(dataset_name, meaning.qualifiers, axes, held, trailing, source),
        )
    end
    return plans
end

"A dataset written so far, and the dimension of each of its axes in its values."
struct WrittenDataset
    dataset::KeyDataset
    dims::Vector{Int}
end

_written_key(written::WrittenDataset) = written.dataset.source.key
_written_name(written::WrittenDataset) = IS.get_name(written.dataset.dataset)

"A dataset that `check_output_traits` plans: its key and its name."
struct CheckedDataset
    key::OptimizationContainerKey
    name::String
end

_written_key(dataset::CheckedDataset) = dataset.key
_written_name(dataset::CheckedDataset) = dataset.name

"""
The datasets so far that share an entry type, qualifiers, and axis signature, with label
axes named by their label positions: for each one, what the caller keeps of it, the cells
of its axes that its key has values at (see `_held_cells`), and, for each of its axes, the
place of each row key (see `_row_key`). No two of their grids share a tuple of component and
aggregate rows.
"""
struct SharedRowGroup{W}
    written::Vector{W}
    held::Vector{BitArray}
    rows::Vector{Vector{Dict}}
end

SharedRowGroup{W}() where {W} = SharedRowGroup{W}(W[], BitArray[], Vector{Vector{Dict}}())

"Add `written`, whose axes are `axes` and whose cells with values are `held`, to `group`."
function _record_rows!(
    group::SharedRowGroup{W},
    written::W,
    axes::Vector{PlannedAxis},
    held::BitArray,
) where {W}
    push!(group.written, written)
    push!(group.held, held)
    push!(
        group.rows,
        Dict[Dict(_row_key(axis, k) => k for k in 1:_row_count(axis)) for axis in axes],
    )
    return
end

"""
The cells of a later dataset that the grid of the dataset `written` of a group also has: for
each axis, the rows or labels of the later dataset that `written` has, and the same rows or
labels in `written`. The cells are every combination of those rows and labels.
"""
struct SharedTuples
    written::Int
    rows::Vector{Vector{Int}}
    held::Vector{Vector{Int}}
end

"""
Return the rows of each component and aggregate axis of `axes`, the axes of the later
dataset `dataset_name` of `key`, that the dataset keeps, and the `SharedTuples` of each
dataset of `group` whose grid has some of its tuples of component and aggregate rows. A cell
is such a tuple and one label per label axis, matched by label text. `held` marks the cells
of `axes` that `key` has values at. A row is left out when the datasets of `group` hold each
cell of it where `key` has a value; a dataset holds only the cells where its key has a
value. Throw an `ArgumentError` that names the model, both datasets and their keys, and the
cell when a grid of `group` has a cell where `key` has a value and the earlier key has none
(see `_check_fill_cells`), or when a grid of `group` has a tuple whose rows are all kept (see
`_check_left_out`).
"""
function _leave_out_shared_rows(
    group::SharedRowGroup,
    axes::Vector{PlannedAxis},
    held::BitArray,
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    entity_at = findall(_is_entity_axis, axes)
    shared = SharedTuples[]
    for w in eachindex(group.written)
        tuples = _shared_tuples(w, group.rows[w], axes)
        if all(d -> !isempty(tuples.rows[d]), entity_at)
            push!(shared, tuples)
        end
    end
    if isempty(shared)
        return ([collect(1:_row_count(axes[d])) for d in entity_at], shared)
    end
    covered = falses(size(held))
    for tuples in shared
        _check_fill_cells(group, tuples, axes, held, model_label, key, dataset_name)
        covered[tuples.rows...] .|= group.held[tuples.written][tuples.held...]
    end
    uncovered = held .& .!covered
    kept = [_rows_with_cells(uncovered, d) for d in entity_at]
    for tuples in shared
        _check_left_out(
            group, tuples, axes, uncovered, entity_at, kept, model_label, key, dataset_name,
        )
    end
    return (kept, shared)
end

"Return whether the row of the cell `c` at each dimension `entity_at[p]` is in `rows[p]`."
_in_tuples(c::CartesianIndex, entity_at::Vector{Int}, rows::Vector{Vector{Int}}) =
    all(p -> c[entity_at[p]] in rows[p], eachindex(entity_at))

"Return the rows of the dimension `d` of `cells` that have a marked cell."
_rows_with_cells(cells::BitArray, d::Int) =
    findall(r -> any(selectdim(cells, d, r)), 1:size(cells, d))

"""
Throw an `ArgumentError` that names the model, both datasets and their keys, the tuple, and a
cell of `uncovered`, when the later dataset keeps every row of a tuple that the dataset
`tuples.written` of `group` holds. The cell is in the tuple when `uncovered` has one there.
"""
function _check_left_out(
    group::SharedRowGroup,
    tuples::SharedTuples,
    axes::Vector{PlannedAxis},
    uncovered::BitArray,
    entity_at::Vector{Int},
    kept::Vector{Vector{Int}},
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    remaining = [intersect(tuples.rows[d], kept[p]) for (p, d) in enumerate(entity_at)]
    if any(isempty, remaining)
        return
    end
    cells = CartesianIndices(uncovered)
    at = findfirst(c -> uncovered[c] && _in_tuples(c, entity_at, remaining), cells)
    if isnothing(at)
        tuple_rows = Int[first(r) for r in remaining]
        (d, row) = (first(entity_at), first(tuple_rows))
        # `row` is kept, so it has a cell in `uncovered`.
        at = findfirst(c -> uncovered[c] && c[d] == row, cells)::CartesianIndex
    else
        tuple_rows = Int[at[d] for d in entity_at]
    end
    written = group.written[tuples.written]
    later_key = encode_key_as_string(key)
    throw(
        ArgumentError(
            "Model $model_label: dataset $(_written_name(written)) of key " *
            "$(encode_key_as_string(_written_key(written))) and dataset $dataset_name of " *
            "key $later_key both hold $(_tuple_text(axes[entity_at], tuple_rows)), and " *
            "key $later_key has a value at $(_cell_text(axes, collect(Tuple(at)))), " *
            "which no earlier key holds. The outputs file leaves out a row of the later " *
            "key only when the earlier keys hold each cell of the row where the later key " *
            "has a value.",
        ),
    )
end

"""
Throw an `ArgumentError` that names the model, both datasets and their keys, and the cell
when the later dataset `dataset_name` of `key` has a value at a cell that the grid of the
dataset `tuples.written` of `group` has without a value of its key there. `axes` are the
axes of the later dataset and `held` the cells of them where `key` has a value. The later
dataset can neither leave out the value nor write a row that the earlier dataset holds.
"""
function _check_fill_cells(
    group::SharedRowGroup,
    tuples::SharedTuples,
    axes::Vector{PlannedAxis},
    held::BitArray,
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    earlier_held = group.held[tuples.written]
    if all(earlier_held)
        return
    end
    unwritable = held[tuples.rows...] .& .!earlier_held[tuples.held...]
    if !any(unwritable)
        return
    end
    at = findfirst(unwritable)::CartesianIndex
    text = _tuple_text(axes, Int[tuples.rows[d][at[d]] for d in eachindex(axes)])
    written = group.written[tuples.written]
    throw(
        ArgumentError(
            "Model $model_label: dataset $dataset_name of key " *
            "$(encode_key_as_string(key)) holds $text, which the grid of dataset " *
            "$(_written_name(written)) of key " *
            "$(encode_key_as_string(_written_key(written))) covers without a row there. " *
            "The outputs file can neither leave out the value nor write in dataset " *
            "$dataset_name a row that an earlier dataset holds.",
        ),
    )
end

function _shared_tuples(w::Int, places::Vector{Dict}, axes::Vector{PlannedAxis})
    rows = [Int[] for _ in axes]
    held = [Int[] for _ in axes]
    for (d, axis) in enumerate(axes)
        for k in 1:_row_count(axis)
            row = _row_key(axis, k)
            if haskey(places[d], row)
                push!(rows[d], k)
                push!(held[d], places[d][row])
            end
        end
    end
    return SharedTuples(w, rows, held)
end

"Return the text of the tuple of the row `rows[p]` of each of `axes`: a row for one axis."
function _tuple_text(axes::Vector{PlannedAxis}, rows::Vector{Int})
    return _tuple_text(String[_row_text(axis, k) for (axis, k) in zip(axes, rows)])
end

function _tuple_text(parts::Vector{String})
    if isone(length(parts))
        return "the row $(only(parts))"
    end
    return "the tuple [$(join(parts, "; "))]"
end

"Return the text of the cell of the row or label `rows[d]` of each of `axes`."
_cell_text(axes::Vector{PlannedAxis}, rows::Vector{Int}) =
    "the cell [$(join(String[_row_text(axis, k) for (axis, k) in zip(axes, rows)], "; "))]"

"""
Return the places of the axes of `axes` that lose rows, and the rows each keeps, when the
component and aggregate axes at `entity_at` keep the rows `kept`. A `held_only` label axis
then keeps the labels with a cell of `held` in the kept rows; another label axis keeps every
label. When no component or aggregate axis loses rows, no axis does.
"""
function _rows_to_keep(
    axes::Vector{PlannedAxis},
    held::BitArray,
    entity_at::Vector{Int},
    kept::Vector{Vector{Int}},
)
    lost = findall(p -> length(kept[p]) < _row_count(axes[entity_at[p]]), eachindex(kept))
    at = entity_at[lost]
    rows = kept[lost]
    if isempty(at)
        return (at, rows)
    end
    kept_held = _take_cells(held, at, rows)
    for d in findall(_held_only, axes)
        labels = _rows_with_cells(kept_held, d)
        if length(labels) < _row_count(axes[d])
            push!(at, d)
            push!(rows, labels)
        end
    end
    return (at, rows)
end

"Add the axes of `plan` to `reg`. Return its `KeyDataset`."
function _register_dataset!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    model,
    plan::DatasetPlan,
)
    names = String[register_planned_axis!(reg, axis, plan.name) for axis in plan.axes]
    dataset = dataset_descriptor(
        plan.source.key,
        model;
        name = plan.name,
        axes = _data_axes_of(reg, store, names, plan.trailing),
        qualifiers = plan.qualifiers,
    )
    return KeyDataset(dataset, plan.source, SharedRowCheck[])
end

"""
Add the dataset of `plan` to `datasets`. The outputs file writes each cell of datasets with
the same entry type, qualifiers, and axis signature once, with label axes named by their
label positions. A dataset leaves out the rows that `_leave_out_shared_rows` leaves out, and
a sparse dataset then the labels of its label positions with no value in the rows it keeps
(see `_rows_to_keep`). Each earlier dataset whose grid has some of the left-out cells gets a
`SharedRowCheck` of those cells, which compares the cells where the later key has a value. A
dataset left with no rows is not added.
"""
function _add_dataset!(
    datasets::Vector{KeyDataset},
    groups::Dict{
        Tuple{String, Dict{String, String}, Vector{String}},
        SharedRowGroup{WrittenDataset},
    },
    reg::AxisRegistry,
    store::AbstractModelStore,
    model,
    plan::DatasetPlan,
)
    entity_at = findall(_is_entity_axis, plan.axes)
    if isempty(entity_at)
        push!(datasets, _register_dataset!(reg, store, model, plan))
        return
    end
    signature =
        _data_axes(store, String[_signature_part(a) for a in plan.axes], plan.trailing)
    group = get!(groups, (entry_type_name(plan.source.key), plan.qualifiers, signature)) do
        return SharedRowGroup{WrittenDataset}()
    end
    dims = _value_dims(plan.source)
    IS.@assert_op length(dims) == length(plan.axes)
    (kept, shared) = _leave_out_shared_rows(
        group, plan.axes, plan.held, reg.model, plan.source.key, plan.name,
    )
    for tuples in shared
        written = group.written[tuples.written]
        push!(
            written.dataset.shared,
            SharedRowCheck(
                _take_rows(written.dataset.source, written.dims, tuples.held),
                _take_rows(plan.source, dims, tuples.rows),
                IS.get_name(written.dataset.dataset),
                plan.name,
                [
                    String[_row_text(axis, k) for k in rows] for
                    (axis, rows) in zip(plan.axes, tuples.rows)
                ],
                Int[_slice_dim(plan.source, d) for d in dims],
                _slice_cells(plan.held[tuples.rows...]),
            ),
        )
    end
    if any(isempty, kept)
        return
    end
    (at, rows) = _rows_to_keep(plan.axes, plan.held, entity_at, kept)
    if !isempty(at)
        (axes, held) = _keep_axis_rows(plan.axes, plan.held, at, rows)
        plan = DatasetPlan(
            plan.name,
            plan.qualifiers,
            axes,
            held,
            plan.trailing,
            _take_rows(plan.source, dims[at], rows),
        )
    end
    kd = _register_dataset!(reg, store, model, plan)
    push!(datasets, kd)
    _record_rows!(group, WrittenDataset(kd, dims), plan.axes, plan.held)
    return
end

"""
Return `held`, cells of the dimensions of some values except time, in the order of
`_source_values` without time: the dimensions in reverse order.
"""
_slice_cells(held::BitArray) = permutedims(held, reverse(ntuple(identity, ndims(held))))

"Return the dimension of the values of `source` at `dim` in what `_source_values` returns."
function _slice_dim(source::ValueSource, dim::Int)
    others = _value_dims(source)
    return 1 + length(others) - findfirst(==(dim), others)::Int + 1
end

"""
A key whose datasets with a component or aggregate axis `check_output_traits` plans: its
index, its number of time steps, what its splits take their labels from (the labels of each
position of a dense entry, or the layout of a sparse entry), and the splits of those
datasets.
"""
struct PlannedKey{S, T}
    key::OptimizationContainerKey
    index::OutputIndex
    steps::Int
    source::S
    splits::Vector{T}
end

"""
Return the name, the planned axes, and the cells of them that the key has rows for (see
`_held_cells`) of each dataset of the splits of `entry`.
"""
function _planned_split_axes(
    reg::AxisRegistry,
    sys,
    entry::PlannedKey,
    meaning::OutputKeyMeaning,
)
    name = encode_key_as_string(entry.key)
    planned = Tuple{String, Vector{PlannedAxis}, BitArray}[]
    for (suffix, positions, rows) in entry.splits
        dataset_name = dataset_name_with_suffix(name, suffix)
        (axes, held) = _split_axes(
            reg, sys, entry.index, meaning, entry.source, dataset_name, positions, rows,
        )
        _check_distinct_labels(reg.model, entry.key, dataset_name, axes)
        push!(planned, (dataset_name, axes, held))
    end
    return planned
end

"""
Return why the datasets of a key of `planned` do not get their axes, and why a key holds
rows of an earlier key, in order of key string, that the writer cannot leave out. A key of
`missing_meanings`, whose `output_key_meaning` fails, is left to that report. The writer
groups datasets by the number of time steps as this check does, since the trailing model
axes follow from it.
"""
function _shared_row_failures(
    planned::Vector{PlannedKey},
    model,
    model_label::String,
    missing_meanings::Dict{String, String},
)
    axis_failures = Dict{String, String}()
    shared_failures = Dict{String, String}()
    if isempty(planned)
        return (axis_failures, shared_failures)
    end
    sys = get_system(model)
    reg = AxisRegistry(model_label, IS.OutputAxis[])
    groups = Dict{
        Tuple{String, Dict{String, String}, Vector{String}, Int},
        SharedRowGroup{CheckedDataset},
    }()
    for entry in sort(planned; by = e -> encode_key_as_string(e.key))
        name = encode_key_as_string(entry.key)
        if haskey(missing_meanings, name)
            continue
        end
        meaning = output_key_meaning(model, entry.key)
        datasets = try
            _planned_split_axes(reg, sys, entry, meaning)
        catch e
            e isa ArgumentError || rethrow()
            axis_failures[name] = e.msg
            continue
        end
        for (dataset_name, axes, held) in datasets
            signature = String[_signature_part(axis) for axis in axes]
            group = get!(
                groups,
                (entry_type_name(entry.key), meaning.qualifiers, signature, entry.steps),
            ) do
                return SharedRowGroup{CheckedDataset}()
            end
            kept = try
                first(
                    _leave_out_shared_rows(
                        group, axes, held, model_label, entry.key, dataset_name,
                    ),
                )
            catch e
                e isa ArgumentError || rethrow()
                shared_failures[name] = e.msg
                break
            end
            if !any(isempty, kept)
                entity_at = findall(_is_entity_axis, axes)
                (at, rows) = _rows_to_keep(axes, held, entity_at, kept)
                (kept_axes, kept_held) = _keep_axis_rows(axes, held, at, rows)
                _record_rows!(
                    group, CheckedDataset(entry.key, dataset_name), kept_axes, kept_held,
                )
            end
        end
    end
    return (axis_failures, shared_failures)
end

"""
Return the outputs metadata, the axis data, and the `KeyDataset`s of `store`.
`table` is the `optimizer_stats` table description. Datasets of one entry type, qualifiers,
and axis signature, with label axes named by their label positions, write each cell once:
the first key, in order of key string, holds it, and the datasets of the later keys leave
it out (see `_leave_out_shared_rows`).
"""
function outputs_metadata(
    model::AbstractOptimizationModel,
    model_name::String,
    store::AbstractModelStore,
    params::ModelStoreParams,
    sys,
    settings::Settings,
    producer::IS.ProducerInfo,
    initial_time::Dates.DateTime,
    table::IS.OutputTable,
)
    reg = AxisRegistry(model_name, model_axes(store, params, initial_time))
    plans = DatasetPlan[]
    for key in _store_keys(store)
        append!(plans, _key_dataset_plans!(reg, store, sys, key, params, model))
    end
    datasets = KeyDataset[]
    groups = Dict{
        Tuple{String, Dict{String, String}, Vector{String}},
        SharedRowGroup{WrittenDataset},
    }()
    for plan in plans
        _add_dataset!(datasets, groups, reg, store, model, plan)
    end
    uuid = get_system_uuid(params)
    settings_values = settings_dict(settings, get_global_normalization_constant(params))
    add_output_settings!(settings_values, model)
    entry = IS.OutputsModel(;
        name = model_name,
        model_type = model_type_name(store),
        source_data_uuid = string(uuid),
        supports_realized_values_post_calculation = supports_realized_values_post_calculation(
            store,
            params,
        ),
        settings = settings_values,
        axes = IS.OutputAxis[reg.axes[k] for k in sort!(collect(keys(reg.axes)))],
        datasets = IS.OutputDataset[kd.dataset for kd in datasets],
        tables = [table],
        attachments = output_attachments(model),
    )
    metadata = IS.OutputsDocument(
        "single",
        producer,
        Dict{String, String}(string(uuid) => make_system_dirname(uuid)),
        [entry],
    )
    IS.validate_document(metadata)
    return (metadata, reg.data, datasets)
end

function write_executions!(
    w::IS.OutputsWriter,
    model::String,
    store::DecisionModelStore,
    datasets,
)
    for kd in datasets
        _write_executions!(w, model, store, kd)
        _check_shared_rows(model, store, kd)
    end
    flush(w)
    return
end

function _write_executions!(
    w::IS.OutputsWriter,
    model::String,
    store::DecisionModelStore,
    kd::KeyDataset,
)
    d = kd.dataset
    name = IS.get_name(d)
    has_horizon = IS.axis_name(IS.HorizonAxis) in IS.get_axis_names(d)
    flat = _is_flat(d)
    for (i, array) in enumerate(store_arrays(store, kd.source.key))
        IS.write_execution!(
            w,
            model,
            name,
            _decision_values(_source_values(kd.source, array), has_horizon, flat),
            i,
        )
    end
    return
end

function write_executions!(
    w::IS.OutputsWriter,
    model::String,
    store::EmulationModelStore,
    datasets,
)
    for kd in datasets
        source = kd.source
        array = only(store_arrays(store, source.key))
        data = _entry_data(source.layout, array)
        IS.write_values!(
            w,
            model,
            IS.get_name(kd.dataset),
            _dataset_values(
                kd.dataset,
                permutedims(
                    select_rows(data, source.selection),
                    time_last_order(ndims(data), source.time),
                ),
            ),
        )
        _check_shared_rows(model, store, kd)
    end
    flush(w)
    return
end

"Run the `SharedRowCheck`s of `kd` on every execution of `store`."
function _check_shared_rows(model::String, store::AbstractModelStore, kd::KeyDataset)
    for check in kd.shared
        kept = store_arrays(store, check.kept.key)
        dropped = store_arrays(store, check.dropped.key)
        for i in eachindex(kept, dropped)
            _check_shared_values(model, store, check, kept[i], dropped[i], i)
        end
    end
    return
end

# NaN is the fill value and a solver value, so two NaN are the same value.
_same_value(a::Real, b::Real) = a == b || (isnan(a) && isnan(b))

# A cell where the later key has no value holds the fill value there and is not compared.
# `held` has the dimensions of the values without time, which comes first.
_differs(a::AbstractArray, b::AbstractArray, held::BitArray, at::CartesianIndex) =
    held[CartesianIndex(Base.tail(Tuple(at)))] && !_same_value(a[at], b[at])

"""
Throw an `ArgumentError` that names the model, both keys, both datasets, the cell, the
execution, and both values when the cells of `check` differ between `kept` and `dropped`, the
store arrays of the two keys, at a cell where the later key has a value. `i` is the place of
the arrays in `store_arrays`.
"""
function _check_shared_values(
    model::String,
    store::AbstractModelStore,
    check::SharedRowCheck,
    kept::DenseAxisArray,
    dropped::DenseAxisArray,
    i::Int,
)
    a = _source_values(check.kept, kept)
    b = _source_values(check.dropped, dropped)
    IS.@assert_op size(a) == size(b)
    at = findfirst(c -> _differs(a, b, check.held, c), CartesianIndices(a))
    if isnothing(at)
        return
    end
    throw(
        ArgumentError(
            "Model $model: keys $(encode_key_as_string(check.kept.key)) and " *
            "$(encode_key_as_string(check.dropped.key)) both hold " *
            "$(_tuple_text(String[r[at[d]] for (r, d) in zip(check.rows, check.dims)])), " *
            "which the outputs file writes in dataset $(check.dataset) and leaves out of " *
            "dataset $(check.left_out), but their values differ in execution " *
            "$(_execution(store, i, at)): $(a[at]) and $(b[at]).",
        ),
    )
end

"Return the execution of the index `at` of the values of the `i`-th store array."
_execution(::DecisionModelStore, i::Int, ::CartesianIndex) = i
_execution(::EmulationModelStore, ::Int, at::CartesianIndex) = at[1]

"Write one declared attachment of `model` into an HDF5 group. `IS.write_attachment!` calls it."
struct OutputAttachmentWriter{M <: AbstractOptimizationModel} <: Function
    model::M
    attachment::IS.OutputAttachment
end

function (w::OutputAttachmentWriter)(group::HDF5.Group)
    write_output_attachment!(group, w.model, w.attachment)
    return
end

"Write every attachment that `entry` declares. Return `nothing`."
function write_output_attachments!(
    w::IS.OutputsWriter,
    model::AbstractOptimizationModel,
    entry::IS.OutputsModel,
)
    for attachment in IS.get_attachments(entry)
        IS.write_attachment!(
            OutputAttachmentWriter(model, attachment),
            w,
            IS.get_name(entry),
            IS.get_name(attachment),
        )
    end
    return
end

"""
Write the outputs artifact of `store` to `dir`. Remove a previous artifact in `dir` first.
Return `dir`.
"""
function write_store_outputs!(
    model::AbstractOptimizationModel,
    dir::AbstractString,
    model_name::String,
    store::AbstractModelStore,
    params::ModelStoreParams,
    sys,
    settings::Settings,
    producer::IS.ProducerInfo,
    initial_time::Dates.DateTime,
)
    check = output_document_check(model)
    rm(joinpath(dir, "outputs.json"); force = true)
    rm(joinpath(dir, "outputs.h5"); force = true)
    (table, columns) = optimizer_stats_table(store.optimizer_stats)
    (metadata, axis_data, datasets) = outputs_metadata(
        model, model_name, store, params, sys, settings, producer, initial_time, table,
    )
    w = IS.open_outputs_writer(
        dir,
        metadata;
        axis_data = axis_data,
        check = check,
    )
    try
        write_executions!(w, model_name, store, datasets)
        IS.write_table!(w, model_name, "optimizer_stats", columns)
        write_output_attachments!(w, model, only(IS.get_models(metadata)))
        IS.finalize!(w; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(w)
        rethrow()
    end
    return dir
end

"""
Write the outputs artifact of `model` to its output directory. Return the directory.
The caller must write the system bundle at `joinpath(dir, make_system_dirname(uuid))` first.
`system_to_file` does not apply: the artifact always declares the bundle.
"""
function write_model_outputs!(
    model::AbstractOptimizationModel,
    producer::IS.ProducerInfo,
)
    return write_store_outputs!(
        model,
        get_output_dir(model),
        string(get_name(model)),
        get_store(model),
        get_store_params(model),
        get_system(model),
        get_settings(model),
        producer,
        get_initial_time(model),
    )
end
