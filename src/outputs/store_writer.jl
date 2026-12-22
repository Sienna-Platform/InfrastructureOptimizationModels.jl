_float_column(stats, field::Symbol) = Float64[to_nan(getfield(s, field)) for s in stats]
_int_column(stats, field::Symbol) = Int64[getfield(s, field) for s in stats]
_bool_column(stats, field::Symbol) = Bool[getfield(s, field) for s in stats]

function _natural_column(name::String, quantity_kind::String, units::String)
    return IS.OutputColumn(name, "f64", quantity_kind, IS.NU, units)
end

_seconds_column(name::String) = _natural_column(name, "Duration", "s")

# The objective has no unit: IOM does not know the currency of the model.
"Return the column descriptions of the `optimizer_stats` table."
function _optimizer_stats_columns()
    return IS.OutputColumn[
        IS.OutputColumn("execution", "i64"),
        IS.OutputColumn("detailed_stats", "bool"),
        IS.OutputColumn("objective_value", "f64"),
        IS.OutputColumn("termination_status", "i64"),
        IS.OutputColumn("primal_status", "i64"),
        IS.OutputColumn("dual_status", "i64"),
        _seconds_column("solver_solve_time"),
        IS.OutputColumn("result_count", "i64"),
        IS.OutputColumn("has_values", "bool"),
        IS.OutputColumn("has_duals", "bool"),
        IS.OutputColumn("objective_bound", "f64"),
        _natural_column("relative_gap", "Fraction", "1"),
        IS.OutputColumn("dual_objective_value", "f64"),
        _seconds_column("solve_time"),
        IS.OutputColumn("barrier_iterations", "f64"),
        IS.OutputColumn("simplex_iterations", "f64"),
        IS.OutputColumn("node_count", "f64"),
        _seconds_column("timed_solve_time"),
        _seconds_column("timed_calculate_aux_variables"),
        _seconds_column("timed_calculate_dual_variables"),
        IS.OutputColumn("solve_bytes_alloc", "f64"),
        _seconds_column("sec_in_gc"),
    ]
end

"""
Return the `optimizer_stats` columns of `stats`, whose rows are the executions
`executions`. A `missing` value is `NaN`.
"""
function _optimizer_stats_values(
    stats::AbstractVector{OptimizerStats},
    executions::AbstractVector{Int},
)
    IS.@assert_op length(stats) == length(executions)
    return (
        execution = collect(Int64, executions),
        detailed_stats = _bool_column(stats, :detailed_stats),
        objective_value = _float_column(stats, :objective_value),
        termination_status = _int_column(stats, :termination_status),
        primal_status = _int_column(stats, :primal_status),
        dual_status = _int_column(stats, :dual_status),
        solver_solve_time = _float_column(stats, :solver_solve_time),
        result_count = _int_column(stats, :result_count),
        has_values = _bool_column(stats, :has_values),
        has_duals = _bool_column(stats, :has_duals),
        objective_bound = _float_column(stats, :objective_bound),
        relative_gap = _float_column(stats, :relative_gap),
        dual_objective_value = _float_column(stats, :dual_objective_value),
        solve_time = _float_column(stats, :solve_time),
        barrier_iterations = _float_column(stats, :barrier_iterations),
        simplex_iterations = _float_column(stats, :simplex_iterations),
        node_count = _float_column(stats, :node_count),
        timed_solve_time = _float_column(stats, :timed_solve_time),
        timed_calculate_aux_variables = _float_column(
            stats,
            :timed_calculate_aux_variables,
        ),
        timed_calculate_dual_variables = _float_column(
            stats,
            :timed_calculate_dual_variables,
        ),
        solve_bytes_alloc = _float_column(stats, :solve_bytes_alloc),
        sec_in_gc = _float_column(stats, :sec_in_gc),
    )
end

"Return the `optimizer_stats` table description and its columns for `stats`."
function optimizer_stats_table(stats::AbstractDict)
    rows = collect(values(stats))
    table = IS.OutputTable("optimizer_stats", length(rows), _optimizer_stats_columns())
    return (table, _optimizer_stats_values(rows, 1:length(rows)))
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

_entry_data(::DenseEntry, array::DenseAxisArray) = array.data

# `scatter` may hold only some of the columns of `array`; a cell that no column reaches
# holds the fill value.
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

function _part_scatter(group::PartGroup, dim::Int, rows::Vector{Int})
    return PartScatter(dim, length(group.ids), length(group.rows.labels), rows, group.cells)
end

# The dimension `scatter.dim` becomes two: entities, then parts.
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

function _all_arrays_empty(
    model_label::String,
    store::AbstractModelStore,
    key::OptimizationContainerKey,
)
    arrays = store_arrays(store, key)
    empty_executions = findall(_has_no_elements, arrays)
    if isempty(empty_executions)
        return false
    end
    if length(empty_executions) != length(arrays)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): the key has no " *
                "elements in executions $empty_executions but has elements in the others.",
            ),
        )
    end
    return true
end

function _store_keys(model_label::String, store::AbstractModelStore)
    keys_found = OptimizationContainerKey[]
    skipped = String[]
    no_elements = String[]
    for type in STORE_CONTAINERS
        for key in Base.keys(get_data_field(store, type))
            if !writes_output_dataset(key)
                push!(skipped, encode_key_as_string(key))
            elseif _all_arrays_empty(model_label, store, key)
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
    model_label::String,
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
            "Model $model_label, key $(encode_key_as_string(key)): the key has $steps " *
            "time steps, expected $horizon or 1.",
        ),
    )
end

_trailing_axes(
    ::String,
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
values (see `_entry_data`) times `scale`, with time at the dimension `time` of the values,
and the rows of the values that `selection` takes. `layout` is `DenseEntry()`, a
`SparseScatter`, or a `PartScatter`. `scale` is `output_value_factor` of the key, divided by
the step length in hours for a dual per model step (see `dual_scales_with_resolution`).
"""
struct ValueSource{L}
    key::OptimizationContainerKey
    time::Int
    selection::PositionSelection
    layout::L
    scale::Float64
end

# The one point where store values become the values of a dataset, for every execution of a
# decision or an emulation model.
function _source_data(source::ValueSource, array::DenseAxisArray)
    data = _entry_data(source.layout, array)
    if isone(source.scale)
        return data
    end
    return data .* source.scale
end

function _source_values(source::ValueSource, array::DenseAxisArray)
    return execution_slice(_source_data(source, array), source.time, source.selection)
end

# The factor of a key times, for a dual per model step, the inverse of the step length in
# hours: the objective gives a cost per hour the weight `get_resolution_in_hours`.
function _value_scale(
    model_label::String,
    key::OptimizationContainerKey,
    model,
    step_hours::Float64,
)
    factor = try
        output_value_factor(key, model)::Float64
    catch e
        e isa ArgumentError || rethrow()
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): $(e.msg)",
            ),
        )
    end
    if !_valid_value_factor(factor)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): " *
                "output_value_factor is $factor, expected a positive finite number.",
            ),
        )
    end
    return factor / _step_divisor(model_label, key, model, step_hours)
end

_step_divisor(::String, ::OptimizationContainerKey, ::Any, ::Float64) = 1.0

function _step_divisor(
    model_label::String,
    key::ConstraintKey,
    model,
    step_hours::Float64,
)
    per_step = try
        dual_scales_with_resolution(key, model)::Bool
    catch e
        e isa ArgumentError || rethrow()
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): $(e.msg)",
            ),
        )
    end
    if !per_step
        return 1.0
    end
    if !(step_hours > 0.0)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): the dual is per " *
                "model step, but the step length of the model is $step_hours hours.",
            ),
        )
    end
    return step_hours
end

_value_dims(source::ValueSource) =
    filter(!=(source.time), collect(1:length(source.selection.rows)))

function _take_rows(source::ValueSource, dims::Vector{Int}, rows::Vector{Vector{Int}})
    selected = copy(source.selection.rows)
    for (dim, r) in zip(dims, rows)
        selected[dim] = _compose_rows(selected[dim], r)
    end
    return ValueSource(
        source.key, source.time, PositionSelection(selected), source.layout, source.scale,
    )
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

function _data_axes_of(
    reg::AxisRegistry,
    store::AbstractModelStore,
    components::Vector{String},
    trailing::Vector{String},
)
    return IS.OutputAxis[reg.axes[name] for name in _data_axes(store, components, trailing)]
end

_componentless_qualifiers(::String, ::OptimizationContainerKey, meaning::KeyQualifiers) =
    meaning.qualifiers

function _componentless_qualifiers(
    model_label::String,
    key::OptimizationContainerKey,
    ::KeyEntityQualifiers,
)
    throw(
        ArgumentError(
            "Model $model_label, key $(encode_key_as_string(key)): output_key_meaning " *
            "gives the key an entity, but the key has no component axis to hold it.",
        ),
    )
end

function _key_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
    model,
    step_hours::Float64,
    array::DenseAxisArray,
)
    name = encode_key_as_string(key)
    container_array = _checked_container_array(reg, model, key)
    meaning = output_key_meaning(model, key)
    scale = _value_scale(reg.model, key, model, step_hours)
    if is_componentless(key, array)
        time = ndims(array)
        return DatasetPlan[DatasetPlan(
            name,
            _componentless_qualifiers(reg.model, key, meaning),
            PlannedAxis[],
            trues(()),
            _trailing_axes(reg.model, store, key, array, time, params),
            ValueSource(key, time, PositionSelection(ndims(array)), DenseEntry(), scale),
        )]
    end
    index = output_index(model, key)
    layout = entry_layout(container_array, reg.model, key, index)
    _check_index_fits(reg, key, index, _layout_count(layout, array))
    plans = _entry_dataset_plans!(
        reg,
        store,
        sys,
        key,
        params,
        model,
        array,
        _store_index(index),
        meaning,
        layout,
        scale,
    )
    for plan in plans
        _check_distinct_labels(reg.model, key, plan.name, plan.axes)
    end
    return plans
end

# `_key_dataset_plans!` on the first array that the store holds for `key`.
function _store_key_dataset_plans!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
    model,
    step_hours::Float64,
)
    _check_store_columns(
        reg, store, key, _checked_container_array(reg, model, key), model,
    )
    return _key_dataset_plans!(
        reg, store, sys, key, params, model, step_hours, first(store_arrays(store, key)),
    )
end

# The outputs file matches the cells of datasets by label text, so a label axis must not
# hold a label twice.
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

function _checked_container_array(reg::AxisRegistry, model, key::OptimizationContainerKey)
    container = get_optimization_container(model)
    entries = getfield(container, get_store_container_type(key))
    if !haskey(entries, key)
        throw(
            ArgumentError(
                "Model $(reg.model): the store holds key $(encode_key_as_string(key)), " *
                "but the optimization container of the model does not.",
            ),
        )
    end
    return _output_array(model, container, key)
end

function _check_index_fits(
    reg::AxisRegistry,
    key::OptimizationContainerKey,
    index::OutputIndex,
    count::Int,
)
    if !index_fits(index, count)
        throw(ArgumentError(index_mismatch_message(reg.model, key, index, count)))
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
    scale::Float64,
)
    name = encode_key_as_string(key)
    labels = column_labels(array, index)
    trailing = _trailing_axes(reg.model, store, key, array, index.time, params)
    plans = DatasetPlan[]
    for (suffix, groups, rows) in _dense_splits(model, reg.model, key, index, labels)
        dataset_name = dataset_name_with_suffix(name, suffix)
        planned = _split_axes(reg, sys, index, meaning, labels, dataset_name, groups, rows)
        source = _dense_source(key, ndims(array), index.time, groups, rows, scale)
        push!(
            plans,
            DatasetPlan(
                dataset_name, meaning.qualifiers, planned.axes, planned.held, trailing,
                source,
            ),
        )
    end
    return plans
end

# A `PartGroup` splits the dimension of its position in two.
function _dense_source(
    key::OptimizationContainerKey,
    count::Int,
    time::Int,
    groups::Vector{Any},
    rows::Vector{Union{Colon, Vector{Int}}},
    scale::Float64,
)
    selection = PositionSelection(count, time, rows)
    part_at = findall(_is_part_group, groups)
    if isempty(part_at)
        return ValueSource(key, time, selection, DenseEntry(), scale)
    end
    p = only(part_at)
    scatter = _part_scatter(groups[p], _position_dim(p, time), rows[p])
    d = scatter.dim
    split = vcat(
        selection.rows[1:(d - 1)],
        Union{Colon, Vector{Int}}[Colon(), Colon()],
        selection.rows[(d + 1):end],
    )
    return ValueSource(
        key, _entry_time(scatter, time), PositionSelection(split), scatter, scale,
    )
end

_select_labels(::Colon, labels::Vector{String}) = labels
_select_labels(rows::Vector{Int}, labels::Vector{String}) = labels[rows]

# Only one index position may have aggregate or part rows, counting an
# `AggregatePosition`: a dataset name does not say which position holds them.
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

# One dataset per combination of the groups of the positions, in order of suffix.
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

# The tuples whose labels fall in the same group at every position form one dataset, in
# order of suffix.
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

function _label_groups(groups::Vector{_PositionGroup}, n::Int)
    group_of = zeros(Int, n)
    for (g, group) in enumerate(groups)
        group_of[group[3]] .= g
    end
    IS.@assert_op count(iszero, group_of) == 0
    return group_of
end

# Returns `(axes, held)`; a sparse entry also returns the `scatter` that places its store
# columns.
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
    return (axes = axes, held = _held_cells(positions, axes))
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
    return (axes = axes, held = _held_cells(scatter), scatter = scatter)
end

# The cells that the key has rows for; the others hold the fill value. A dense dataset
# lacks only the parts that no row of a `PartGroup` gives.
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

function _cells_at(shape::Vector{Int}, cells::Vector{Int})
    held = falses(Tuple(shape))
    held[cells] .= true
    return held
end

_axis_count(::PartGroup) = 2
_axis_count(::Any) = 1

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

_take_cells(held::BitArray, at::Vector{Int}, rows::Vector{Vector{Int}}) =
    held[_cell_index(ndims(held), at, rows)...]

function _cell_index(n::Int, at::Vector{Int}, rows::Vector{Vector{Int}})
    index = Union{Colon, Vector{Int}}[Colon() for _ in 1:n]
    for (d, r) in zip(at, rows)
        index[d] = r
    end
    return index
end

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

# A dense split has one such axis per component position, part group, or aggregate rows; a
# sparse split puts its component positions and part group on one component axis.
_entity_axis_count(positions::Vector{Any}, ::Vector{Union{Colon, Vector{Int}}}) =
    count(p -> _is_component_position(p) || _splits_off(p), positions)

function _entity_axis_count(positions::Vector{Any}, ::SparseEntry)
    aggregates = count(_is_aggregate_rows, positions)
    if any(_is_component_position, positions)
        return aggregates + 1
    end
    return aggregates
end

# The columns of a sparse key's store arrays must be the keys of its container array.
_check_store_columns(
    ::AxisRegistry,
    ::AbstractModelStore,
    ::OptimizationContainerKey,
    ::AbstractArray,
    ::Any,
) = nothing

function _check_store_columns(
    reg::AxisRegistry,
    store::AbstractModelStore,
    key::OptimizationContainerKey,
    container_array::SparseAxisArray,
    model,
)
    layout = entry_layout(container_array, reg.model, key, output_index(model, key))
    _check_sparse_columns(reg, store, key, layout)
    return
end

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
    scale::Float64,
)
    name = encode_key_as_string(key)
    trailing = _trailing_axes(reg.model, store, key, array, ndims(array), params)
    plans = DatasetPlan[]
    for (suffix, positions, part) in _sparse_splits(model, reg.model, key, index, layout)
        dataset_name = dataset_name_with_suffix(name, suffix)
        planned =
            _split_axes(reg, sys, index, meaning, layout, dataset_name, positions, part)
        scatter = planned.scatter
        source = ValueSource(
            key,
            _entry_time(scatter, ndims(array)),
            PositionSelection(length(scatter.shape) + 1),
            scatter,
            scale,
        )
        push!(
            plans,
            DatasetPlan(
                dataset_name, meaning.qualifiers, planned.axes, planned.held, trailing,
                source,
            ),
        )
    end
    return plans
end

"Return the `KeyDataset`s of `plans`, whose datasets have the filters `filters`."
function _key_datasets(
    reg::AxisRegistry,
    store::AbstractModelStore,
    model,
    plans::Vector{DatasetPlan},
    filters::Vector{String},
)
    datasets = KeyDataset[]
    groups = Dict{
        Tuple{String, Dict{String, String}, Vector{String}},
        SharedRowGroup{WrittenDataset},
    }()
    for plan in plans
        _add_dataset!(datasets, groups, reg, store, model, plan, filters)
    end
    return datasets
end

"Return the outputs document entry of the model `model_name`."
function _outputs_model_entry(
    model,
    model_name::String,
    store::AbstractModelStore,
    params::ModelStoreParams,
    settings::Settings,
    reg::AxisRegistry,
    datasets::Vector{KeyDataset},
    table::IS.OutputTable,
)
    settings_values = settings_dict(settings, get_global_normalization_constant(params))
    add_output_settings!(settings_values, model)
    return IS.OutputsModel(;
        name = model_name,
        model_type = model_type_name(store),
        source_data_uuid = string(get_system_uuid(params)),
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
    step_hours = get_resolution_in_hours(settings)
    for key in _store_keys(model_name, store)
        append!(
            plans,
            _store_key_dataset_plans!(reg, store, sys, key, params, model, step_hours),
        )
    end
    datasets = _key_datasets(reg, store, model, plans, String[])
    entry = _outputs_model_entry(
        model, model_name, store, params, settings, reg, datasets, table,
    )
    uuid = get_system_uuid(params)
    metadata = IS.OutputsDocument(
        "single",
        producer,
        Dict{String, String}(string(uuid) => make_system_dirname(uuid)),
        [entry],
    )
    IS.validate_document(metadata)
    return (metadata, reg.data, datasets)
end

# The values of one execution of the dataset of a decision model.
function _execution_values(kd::KeyDataset, array::DenseAxisArray)
    has_horizon = IS.axis_name(IS.HorizonAxis) in IS.get_axis_names(kd.dataset)
    return _decision_values(
        _source_values(kd.source, array),
        has_horizon,
        _is_flat(kd.dataset),
    )
end

# The values of the time rows of the dataset of an emulation model, time last.
function _time_rows_values(kd::KeyDataset, array::DenseAxisArray)
    source = kd.source
    data = _source_data(source, array)
    return _dataset_values(
        kd.dataset,
        permutedims(
            select_rows(data, source.selection),
            time_last_order(ndims(data), source.time),
        ),
    )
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
    name = IS.get_name(kd.dataset)
    for (i, array) in enumerate(store_arrays(store, kd.source.key))
        IS.write_execution!(w, model, name, _execution_values(kd, array), i)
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
        array = only(store_arrays(store, kd.source.key))
        IS.write_values!(w, model, IS.get_name(kd.dataset), _time_rows_values(kd, array))
        _check_shared_rows(model, store, kd)
    end
    flush(w)
    return
end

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
