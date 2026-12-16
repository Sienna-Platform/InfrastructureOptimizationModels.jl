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
    row_of = Dict{String, Int}(string(l) => r for (r, l) in enumerate(axes(array, 1)))
    for (column, cell) in zip(scatter.columns, scatter.cells)
        r = row_of[column]
        for t in 1:steps
            values[cell, t] = array.data[r, t]
        end
    end
    return reshape(values, Tuple(vcat(scatter.shape, steps)))
end

"The index position of time in the values that `_entry_data` returns."
_entry_time(::DenseEntry, time::Int) = time
_entry_time(scatter::SparseScatter, ::Int) = length(scatter.shape) + 1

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
A dataset of `key`, the time position of its values, and the `selection` of the rows of the
values that the dataset holds. `layout` is `DenseEntry()`, or the `SparseScatter` that turns a store array into the values.
"""
struct KeyDataset{L <: Union{DenseEntry, SparseScatter}}
    key::OptimizationContainerKey
    dataset::IS.OutputDataset
    time::Int
    selection::PositionSelection
    layout::L
end

function _key_dataset!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    params::ModelStoreParams,
)
    return _key_dataset!(reg, store, sys, key, params, nothing)
end

function _data_axes_of(
    reg::AxisRegistry,
    store::AbstractModelStore,
    components::Vector{String},
    trailing::Vector{String},
)
    return IS.OutputAxis[reg.axes[name] for name in _data_axes(store, components, trailing)]
end

"Return the rows of `labels` that are not in `groups` and the rows that are, in order."
function _partition_rows(groups::Set{String}, labels::Vector{String})
    component_rows = Int[]
    group_rows = Int[]
    for (i, label) in enumerate(labels)
        if label in groups
            push!(group_rows, i)
        else
            push!(component_rows, i)
        end
    end
    return (component_rows, group_rows)
end

"""
Throw an `ArgumentError` that names `key` when `non_component_labels(model, key)` meets
`labels`, the labels of its first component axis: every row of a component axis must be an
entity with an id.
"""
function _check_entity_rows(key::OptimizationContainerKey, model, labels::Vector{String})
    (_, group_rows) = _partition_rows(non_component_labels(model, key), labels)
    if !isempty(group_rows)
        throw(
            ArgumentError(
                "Key $(encode_key_as_string(key)) has rows that are not entities " *
                "(non_component_labels): $(labels[group_rows]). Every row of a component " *
                "axis must resolve to an id.",
            ),
        )
    end
    return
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
Return the `KeyDataset`s of `key`. The dataset is named by the key string and has the
qualifiers of `output_key_meaning(model, key)`.
"""
function _key_dataset!(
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
        trailing = _trailing_axes(store, key, array, time, params)
        axes = _data_axes_of(reg, store, String[], trailing)
        qualifiers = _componentless_qualifiers(key, meaning)
        return KeyDataset[KeyDataset(
            key,
            dataset_descriptor(
                key,
                model;
                name = name,
                axes = axes,
                qualifiers = qualifiers,
            ),
            time,
            PositionSelection(ndims(array)),
            DenseEntry(),
        )]
    end
    index = output_index(key)
    layout = entry_layout(container_array, reg.model, key, index)
    return _entry_datasets!(
        reg, store, sys, key, params, model, array, index, meaning, layout,
    )
end

"""
Return the array of `key` in the optimization container of `model`. The container holds every
key of the store, in the field that holds the store's container type. Throw an
`ArgumentError` that names the model and `key` when it does not.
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

function _entry_datasets!(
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
    _check_entity_rows(key, model, first(labels))
    datasets = KeyDataset[]
    for (suffix, types, rows) in _dense_splits(reg, model, key, index, labels)
        dataset_name = dataset_name_with_suffix(name, suffix)
        components = dataset_axes!(
            reg,
            sys,
            OutputIndex(Tuple(types), index.time),
            meaning,
            Vector{String}[_select_labels(r, l) for (r, l) in zip(rows, labels)],
            dataset_name,
        )
        axes = _data_axes_of(reg, store, components, trailing)
        push!(
            datasets,
            KeyDataset(
                key,
                dataset_descriptor(
                    key,
                    model;
                    name = dataset_name,
                    axes = axes,
                    qualifiers = meaning.qualifiers,
                ),
                index.time,
                PositionSelection(ndims(array), index.time, rows),
                layout,
            ),
        )
    end
    return datasets
end

_select_labels(::Colon, labels::Vector{String}) = labels
_select_labels(rows::Vector{Int}, labels::Vector{String}) = labels[rows]

"""
Return the groups of the labels of one index position, as `(suffix, type, rows)`: the name
suffix part, the type of the group, and its rows in `labels` (`:` for all). A position of a
concrete type is one group with no suffix. An abstract position has a group per concrete type
in `types`, the type of each label, in order of type name.
"""
function _label_groups(::ConcretePosition, position, ::Vector)
    return Tuple{Vector{String}, Any, Union{Colon, Vector{Int}}}[(String[], position, :)]
end

function _label_groups(::AbstractPosition, ::Any, types::Vector{DataType})
    rows_of = Dict{DataType, Vector{Int}}()
    for (i, T) in enumerate(types)
        push!(get!(rows_of, T) do
                return Int[]
            end, i)
    end
    return sort!(
        Tuple{Vector{String}, Any, Union{Colon, Vector{Int}}}[
            ([string(nameof(T))], T, rows) for (T, rows) in rows_of
        ];
        by = first,
    )
end

"""
Return the datasets that a dense entry splits into, as `(suffix, types, rows)`: the name
suffix parts, the type of each index position except time, and the rows of each such position
that the dataset takes. There is one dataset per combination of the concrete types of the
abstract positions, in order of suffix.
"""
function _dense_splits(
    reg::AxisRegistry,
    model,
    key::OptimizationContainerKey,
    index::OutputIndex,
    labels::Vector{Vector{String}},
)
    groups_at = [
        _label_groups(
            _position_kind(position),
            position,
            position_concrete_types(model, reg.model, key, index, p, labels[p]),
        ) for (p, position) in enumerate(index.positions)
    ]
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

function _entry_datasets!(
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
    entity_at = entity_positions(reg, index, name)
    _check_entity_rows(
        key,
        model,
        unique!(String[t[first(entity_at)] for t in layout.tuples]),
    )
    trailing = _trailing_axes(store, key, array, ndims(array), params)
    datasets = KeyDataset[]
    for (suffix, types, part) in
        _concrete_splits(reg, model, key, index, entity_at, layout)
        dataset_name = dataset_name_with_suffix(name, suffix)
        (components, scatter) =
            dataset_axes!(reg, sys, index, meaning, part, dataset_name, types)
        axes = _data_axes_of(reg, store, components, trailing)
        push!(
            datasets,
            KeyDataset(
                key,
                dataset_descriptor(
                    key,
                    model;
                    name = dataset_name,
                    axes = axes,
                    qualifiers = meaning.qualifiers,
                ),
                _entry_time(scatter, ndims(array)),
                PositionSelection(length(scatter.shape) + 1),
                scatter,
            ),
        )
    end
    return datasets
end

"""
Return the parts of `layout` that become datasets, as `(suffix, types, part)`: the name
suffix parts, the concrete type of each entity position, and the tuples of `layout` with
those types. A key with no abstract position has one part with no suffix. The parts are in
order of their suffix.
"""
function _concrete_splits(
    reg::AxisRegistry,
    model,
    key::OptimizationContainerKey,
    index::OutputIndex,
    entity_at::Vector{Int},
    layout::SparseEntry,
)
    types_at = [
        position_concrete_types(
            model, reg.model, key, index, j, String[t[j] for t in layout.tuples],
        ) for j in entity_at
    ]
    rows_of = Dict{Vector{DataType}, Vector{Int}}()
    for c in eachindex(layout.tuples)
        rows = get!(rows_of, DataType[types[c] for types in types_at]) do
            return Int[]
        end
        push!(rows, c)
    end
    splits = Tuple{Vector{String}, Vector{DataType}, SparseEntry}[]
    for (types, rows) in rows_of
        suffix = String[]
        for (j, T) in zip(entity_at, types)
            append!(suffix, _suffix_parts(_position_kind(index.positions[j]), T))
        end
        part = SparseEntry(layout.count, layout.columns[rows], layout.tuples[rows])
        push!(splits, (suffix, types, part))
    end
    return sort!(splits; by = first)
end

"""
Return the outputs metadata, the axis data, and the `KeyDataset`s of `store`.
`table` is the `optimizer_stats` table description.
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
    datasets = KeyDataset[]
    for key in _store_keys(store)
        append!(datasets, _key_dataset!(reg, store, sys, key, params, model))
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
    for (i, array) in enumerate(store_arrays(store, kd.key))
        IS.write_execution!(
            w,
            model,
            name,
            _decision_values(
                execution_slice(_entry_data(kd.layout, array), kd.time, kd.selection),
                has_horizon,
                flat,
            ),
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
        array = only(store_arrays(store, kd.key))
        data = _entry_data(kd.layout, array)
        IS.write_values!(
            w,
            model,
            IS.get_name(kd.dataset),
            _dataset_values(
                kd.dataset,
                permutedims(
                    select_rows(data, kd.selection),
                    time_last_order(ndims(data), kd.time),
                ),
            ),
        )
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
