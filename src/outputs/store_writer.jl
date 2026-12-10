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

_rows_view(data::AbstractArray, ::Colon) = data
_rows_view(data::AbstractArray, rows::Vector{Int}) = selectdim(data, 1, rows)

"""
Return the values of one execution in Julia order of the dataset axes, without `execution`.
`rows` selects rows of the first component axis: `:` or a `Vector{Int}`.
"""
function execution_slice(array::DenseAxisArray, rows = :)
    return permutedims(_rows_view(array.data, rows), reverse(1:ndims(array)))
end

function _dataset_values(d::IS.OutputDataset, values::AbstractArray)
    if isempty(IS.get_component_type(d))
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
        @info "Outputs artifact skips keys without a schema quantity kind: $(join(sort!(skipped), ", "))"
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
    params::ModelStoreParams,
)
    horizon = get_horizon_count(params)
    steps = length(axes(array)[end])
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

_trailing_axes(::EmulationModelStore, ::OptimizationContainerKey, ::DenseAxisArray, ::Any) =
    String[]

_data_axes(::DecisionModelStore, components::Vector{String}, trailing::Vector{String}) =
    vcat([IS.axis_name(IS.ExecutionAxis)], components, trailing)
_data_axes(::EmulationModelStore, components::Vector{String}, ::Vector{String}) =
    vcat([IS.axis_name(IS.TimeAxis)], components)

"""
A dataset of `key` and the rows of the first component axis of the key arrays that it holds.
`rows` is `:` for every row, or a `Vector{Int}`.
"""
struct KeyDataset{R <: Union{Colon, Vector{Int}}}
    key::OptimizationContainerKey
    dataset::IS.OutputDataset
    rows::R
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

_check_splittable(::OptimizationContainerKey{T, U}) where {T, U} = nothing

function _check_splittable(key::OptimizationContainerKey{T, <:ComponentPairKey}) where {T}
    throw(
        ArgumentError(
            "non_component_labels returned labels of the first component axis of the pair key " *
            "$(encode_key_as_string(key)). Only keys of one component type can split.",
        ),
    )
end

"""
Return the datasets of `key` for the rows of `labels[1]` that `groups` selects and the others.
Registers the axes in `reg`. The component dataset holds the other rows; the groups dataset
holds the selected rows. A dataset with no rows is omitted.
"""
function _split_key_datasets!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    sys,
    key::OptimizationContainerKey,
    model,
    labels::Vector{Vector{String}},
    trailing::Vector{String},
    component_rows::Vector{Int},
    group_rows::Vector{Int},
)
    name = encode_key_as_string(key)
    datasets = KeyDataset[]
    if !isempty(component_rows)
        component_labels = copy(labels)
        component_labels[1] = labels[1][component_rows]
        components = dataset_axes!(reg, sys, key, component_labels, name)
        axes = _data_axes_of(reg, store, components, trailing)
        push!(
            datasets,
            KeyDataset(key, dataset_descriptor(key, model; axes = axes), component_rows),
        )
    end
    group_labels = copy(labels)
    group_labels[1] = labels[1][group_rows]
    groups = group_axes!(reg, key, group_labels, name)
    axes = _data_axes_of(reg, store, groups, trailing)
    push!(
        datasets,
        KeyDataset(key, dataset_descriptor_groups(key, model; axes = axes), group_rows),
    )
    return datasets
end

"""
Return the `KeyDataset`s of `key`: one, or two when `non_component_labels(model, key)` meets
the labels of the first component axis.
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
    labels = column_labels(key, array)
    trailing = _trailing_axes(store, key, array, params)
    if is_componentless(key, labels)
        axes = _data_axes_of(reg, store, String[], trailing)
        return KeyDataset[KeyDataset(
            key,
            dataset_descriptor_componentless(key, model; axes = axes),
            :,
        )]
    end
    (component_rows, group_rows) =
        _partition_rows(non_component_labels(model, key), first(labels))
    if isempty(group_rows)
        components = dataset_axes!(reg, sys, key, labels, encode_key_as_string(key))
        axes = _data_axes_of(reg, store, components, trailing)
        return KeyDataset[KeyDataset(key, dataset_descriptor(key, model; axes = axes), :)]
    end
    _check_splittable(key)
    return _split_key_datasets!(
        reg, store, sys, key, model, labels, trailing, component_rows, group_rows,
    )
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

_time_last(data::AbstractMatrix) = data

function _time_last(data::AbstractArray{T, N}) where {T, N}
    return permutedims(data, (reverse(1:(N - 1))..., N))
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
    dkey = IS.dataset_key(d)
    has_horizon = IS.axis_name(IS.HorizonAxis) in IS.get_axis_names(d)
    flat = isempty(IS.get_component_type(d))
    for (i, array) in enumerate(store_arrays(store, kd.key))
        IS.write_execution!(
            w,
            model,
            dkey,
            _decision_values(execution_slice(array, kd.rows), has_horizon, flat),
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
        IS.write_values!(
            w,
            model,
            IS.dataset_key(kd.dataset),
            _dataset_values(kd.dataset, _time_last(_rows_view(array.data, kd.rows))),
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
