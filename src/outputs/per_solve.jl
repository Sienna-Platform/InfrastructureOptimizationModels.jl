"""
The outputs of one model, from [`describe_model_outputs`](@ref): its outputs model, the axis
data and datasets that the outputs file holds, and the labels of each key that it writes, one
vector per dimension except time.
"""
struct ModelOutputsDescription
    model_name::String
    outputs_model::IS.OutputsModel
    axis_data::Dict{Tuple{String, String}, IS.AbstractAxisData}
    datasets::Vector{KeyDataset}
    labels::Dict{OptimizationContainerKey, Vector{Vector{String}}}
    system_uuid::Base.UUID
end

"""
Return the name of the model that `desc` describes.

See also: [`describe_model_outputs`](@ref)
"""
get_model_name(desc::ModelOutputsDescription) = desc.model_name

"""
Return the outputs document entry of the model that `desc` describes.

See also: [`describe_model_outputs`](@ref)
"""
get_outputs_model(desc::ModelOutputsDescription) = desc.outputs_model

"""
Return the axis data of the model that `desc` describes, by model name and axis name.

See also: [`describe_model_outputs`](@ref)
"""
get_axis_data(desc::ModelOutputsDescription) = desc.axis_data

function _output_filters(compress_outputs::Bool)
    if compress_outputs
        return ["shuffle", "deflate:3"]
    end
    return String[]
end

# The array that `_store_array` gives for the values of one solve of `key`, from the
# container array: planning reads only its labels and shape.
_layout_array(
    model,
    key::OptimizationContainerKey,
    array::DenseAxisArray,
    time_steps::UnitRange{Int},
) = _store_array(model, key, array, time_steps)

function _layout_array(
    ::Any,
    ::OptimizationContainerKey,
    array::SparseAxisArray,
    time_steps::UnitRange{Int},
)
    columns = Vector{String}(only(get_column_names_from_axis_array(array)))
    return DenseAxisArray(
        fill(NaN, length(columns), length(time_steps)), columns, time_steps,
    )
end

# The labels of every dimension except time, which is last.
_array_labels(array::DenseAxisArray) =
    [String[string(l) for l in axes(array, d)] for d in 1:(ndims(array) - 1)]

"""
Return the [`ModelOutputsDescription`](@ref) of the outputs that `model` writes over
`num_executions` executions. It reads the built optimization container and
`get_system(model)`, never the store, so it works before the first solve.

A decision model has an `execution` axis of `num_executions` and a `horizon` axis, and
supports realized values when `num_executions` is above one. An emulation model has a `time`
axis of `num_executions` rows, one per execution, and does not support them.

Throw an `ArgumentError` when a key lacks an output trait, `num_executions` is below one, or
the model is not built.

# Arguments

  - `model::AbstractOptimizationModel`: the built model
  - `num_executions::Int`: the number of executions that the outputs file holds
  - `compress_outputs::Bool = false`: shuffle and deflate the datasets

See also: [`write_solve_outputs!`](@ref), [`open_model_outputs`](@ref)
"""
function describe_model_outputs(
    model::AbstractOptimizationModel,
    num_executions::Int;
    compress_outputs::Bool = false,
)
    check_output_traits(model)
    model_name = string(get_name(model))
    if num_executions < 1
        throw(
            ArgumentError(
                "Model $model_name: num_executions is $num_executions; it must be at least 1.",
            ),
        )
    end
    built = get_store_params(model)
    if isnothing(built)
        throw(
            ArgumentError(
                "Model $model_name: describe_model_outputs needs a built model, and the " *
                "model has no store parameters.",
            ),
        )
    end
    params = ModelStoreParams(
        num_executions,
        get_horizon_count(built),
        get_interval(built),
        get_resolution(built),
        get_global_normalization_constant(built),
        get_system_uuid(built),
    )
    # The store only selects the decision or emulation methods; describe reads no data from it.
    store = get_store(model)
    settings = get_settings(model)
    container = get_optimization_container(model)
    time_steps = get_time_steps(container)
    reg = AxisRegistry(model_name, model_axes(store, params, get_initial_time(model)))
    step_hours = get_resolution_in_hours(settings)
    labels = Dict{OptimizationContainerKey, Vector{Vector{String}}}()
    plans = DatasetPlan[]
    skipped = String[]
    no_elements = String[]
    for key in sort!(collect(get_container_keys(container)); by = encode_key_as_string)
        if !writes_output_dataset(key)
            if should_write_resulting_value(key)
                push!(skipped, encode_key_as_string(key))
            end
            continue
        end
        array = _layout_array(model, key, _output_array(model, container, key), time_steps)
        labels[key] = _array_labels(array)
        if _has_no_elements(array)
            push!(no_elements, encode_key_as_string(key))
            continue
        end
        append!(
            plans,
            _key_dataset_plans!(
                reg, store, get_system(model), key, params, model, step_hours, array,
            ),
        )
    end
    if !isempty(skipped)
        @info "Outputs artifact skips keys that write no dataset: $(join(skipped, ", "))"
    end
    if !isempty(no_elements)
        @info "Outputs artifact skips keys with no elements: $(join(no_elements, ", "))"
    end
    datasets = _key_datasets(reg, store, model, plans, _output_filters(compress_outputs))
    table = IS.OutputTable("optimizer_stats", num_executions, _optimizer_stats_columns())
    entry = _outputs_model_entry(
        model, model_name, store, params, settings, reg, datasets, table,
    )
    return ModelOutputsDescription(
        model_name, entry, reg.data, datasets, labels, get_system_uuid(built),
    )
end

"Return the name of `model`. Throw an `ArgumentError` when `desc` describes another model."
function _described_model_name(
    desc::ModelOutputsDescription,
    model::AbstractOptimizationModel,
)
    name = string(get_name(model))
    if name != get_model_name(desc)
        throw(
            ArgumentError(
                "Model $name: the outputs description belongs to model $(get_model_name(desc)).",
            ),
        )
    end
    return name
end

"""
Write every attachment that `desc` declares for `model` into the open writer `w`, through the
domain package's `write_output_attachment!` method for each. [`open_model_outputs`](@ref)
calls it after the System bundle and before the solves; a caller that opens its own writer
calls it once per model after opening.

Throw an `ArgumentError` when `desc` describes another model.

See also: [`open_model_outputs`](@ref), [`output_attachments`](@ref)
"""
function write_output_attachments!(
    w::IS.OutputsWriter,
    desc::ModelOutputsDescription,
    model::AbstractOptimizationModel,
)
    _described_model_name(desc, model)
    write_output_attachments!(w, model, get_outputs_model(desc))
    return
end

"""
Write the outputs file of a standalone run of `model` to its output directory, and return that
directory. `f` receives the open writer, runs the solves and writes their outputs.

The steps are:

 1. remove `outputs.json`, `outputs.h5` and the model System's bundle of an earlier run;
 2. open the outputs document that `desc` describes, with [`output_document_check`](@ref);
 3. write the System bundle through `IS.write_system_bundle`;
 4. write the declared attachments, then call `f(w)`;
 5. finalize the outputs as `SUCCESSFULLY_FINALIZED`. When step 3, 4 or 5 throws, mark them
    `FAILED`, close the file and rethrow.

Throw an `ArgumentError` before any file changes when `desc` describes another model.

# Arguments

  - `f::Function`: called once with the open `IS.OutputsWriter`
  - `model::AbstractOptimizationModel`: the built model
  - `desc::ModelOutputsDescription`: the description of `model`
  - `producer::IS.ProducerInfo`: the package that writes the outputs

See also: [`describe_model_outputs`](@ref), [`write_solve_outputs!`](@ref),
[`write_failed_solve_outputs!`](@ref)
"""
function open_model_outputs(
    f::Function,
    model::AbstractOptimizationModel,
    desc::ModelOutputsDescription,
    producer::IS.ProducerInfo,
)
    _described_model_name(desc, model)
    dir = get_output_dir(model)
    bundle_name = make_system_dirname(desc.system_uuid)
    bundle = joinpath(dir, bundle_name)
    rm(joinpath(dir, "outputs.json"); force = true)
    rm(joinpath(dir, "outputs.h5"); force = true)
    rm(bundle; force = true, recursive = true)
    entry = get_outputs_model(desc)
    doc = IS.OutputsDocument(
        "single",
        producer,
        Dict{String, String}(string(desc.system_uuid) => bundle_name),
        [entry],
    )
    w = IS.open_outputs_writer(
        dir,
        doc;
        axis_data = get_axis_data(desc),
        check = output_document_check(model),
    )
    try
        IS.write_system_bundle(get_system(model), bundle)
        write_output_attachments!(w, desc, model)
        f(w)
        IS.finalize!(w; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(w)
        rethrow()
    end
    return dir
end

# The values that one solve gives for `key`, in the axes of its container.
_solve_values(
    ::AbstractOptimizationModel,
    container::OptimizationContainer,
    key::ConstraintKey,
) = jump_value.(get_duals(container)[key])

_solve_values(
    model::AbstractOptimizationModel,
    ::OptimizationContainer,
    key::ParameterKey,
) = output_parameter_values(model, key)

_solve_values(
    ::AbstractOptimizationModel,
    container::OptimizationContainer,
    key::OptimizationContainerKey,
) = lookup_value(container, key)

_solve_array(::String, ::OptimizationContainerKey, values::DenseAxisArray) = values

function _solve_array(model_name::String, key::OptimizationContainerKey, values)
    throw(
        ArgumentError(
            "Model $model_name, key $(encode_key_as_string(key)): the solve gives a " *
            "$(typeof(values)), and the outputs file and the returned arrays take only a " *
            "DenseAxisArray.",
        ),
    )
end

"Return the values of the last solve of `model`, dense with time last, for each key that passes `should_write_resulting_value`."
function _solve_arrays(model_name::String, model::AbstractOptimizationModel)
    container = get_optimization_container(model)
    time_steps = get_time_steps(container)
    arrays = Dict{OptimizationContainerKey, DenseAxisArray}()
    for key in get_container_keys(container)
        if should_write_resulting_value(key)
            values = _solve_values(model, container, key)
            arrays[key] =
                _solve_array(model_name, key, _store_array(model, key, values, time_steps))
        end
    end
    return arrays
end

"Throw an `ArgumentError` when the written keys of `arrays`, or their labels, differ from those of `desc`."
function _check_solve_labels(
    model_name::String,
    desc::ModelOutputsDescription,
    arrays::Dict{OptimizationContainerKey, DenseAxisArray},
)
    for key in sort!(collect(keys(desc.labels)); by = encode_key_as_string)
        name = encode_key_as_string(key)
        if !haskey(arrays, key)
            throw(
                ArgumentError(
                    "Model $model_name, key $name: the description holds the key, but the " *
                    "solve does not.",
                ),
            )
        end
        solved = _array_labels(arrays[key])
        described = desc.labels[key]
        if solved != described
            throw(
                ArgumentError(
                    "Model $model_name, key $name: the solve has the labels $solved, but " *
                    "the description holds $described.",
                ),
            )
        end
    end
    for key in sort!(collect(keys(arrays)); by = encode_key_as_string)
        if writes_output_dataset(key) && !haskey(desc.labels, key)
            throw(
                ArgumentError(
                    "Model $model_name, key $(encode_key_as_string(key)): the solve holds " *
                    "the key, but the description does not.",
                ),
            )
        end
    end
    return
end

function _check_solve_shared_rows(
    model_name::String,
    kd::KeyDataset,
    arrays::Dict{OptimizationContainerKey, DenseAxisArray},
    index::Int,
)
    for check in kd.shared
        _check_shared_values(
            model_name, check, arrays[check.kept.key], arrays[check.dropped.key],
            FixedExecution(index),
        )
    end
    return
end

function _write_solve_dataset!(
    w::IS.OutputsWriter,
    model_name::String,
    ::DecisionModelStore,
    kd::KeyDataset,
    array::DenseAxisArray,
    index::Int,
)
    IS.write_execution!(
        w, model_name, IS.get_name(kd.dataset), _execution_values(kd, array), index,
    )
    return
end

function _write_solve_dataset!(
    w::IS.OutputsWriter,
    model_name::String,
    ::EmulationModelStore,
    kd::KeyDataset,
    array::DenseAxisArray,
    index::Int,
)
    IS.write_rows!(
        w, model_name, IS.get_name(kd.dataset), _time_rows_values(kd, array), index:index,
    )
    return
end

"""
Write the outputs of the last solve of `model` into the open writer `w` as execution `index`:
every dataset that `desc` describes, and row `index` of the `optimizer_stats` table. For an
emulation model, execution `index` is row `index` of the `time` axis.

Return the solve's values of every key that passes `should_write_resulting_value`, also of a
key that writes no dataset. The arrays are dense with time last, and hold the system-base
values before `output_value_factor` scaling. An array can share memory with the optimization
container, so copy the values to keep them past the next solve.

Throw an `ArgumentError` before any write of the solve when `desc` describes another model, a
value is not a `DenseAxisArray`, the keys or their labels differ from the description, or two
keys that share rows hold different values there.

# Arguments

  - `w::IS.OutputsWriter`: the open writer of a document that holds the model of `desc`
  - `desc::ModelOutputsDescription`: the description of `model`
  - `model::AbstractOptimizationModel`: the solved model
  - `index::Int`: the execution, from 1

See also: [`write_failed_solve_outputs!`](@ref), [`describe_model_outputs`](@ref),
[`open_model_outputs`](@ref)
"""
function write_solve_outputs!(
    w::IS.OutputsWriter,
    desc::ModelOutputsDescription,
    model::AbstractOptimizationModel,
    index::Int,
)
    model_name = _described_model_name(desc, model)
    arrays = _solve_arrays(model_name, model)
    _check_solve_labels(model_name, desc, arrays)
    for kd in desc.datasets
        _check_solve_shared_rows(model_name, kd, arrays, index)
    end
    store = get_store(model)
    for kd in desc.datasets
        _write_solve_dataset!(w, model_name, store, kd, arrays[kd.source.key], index)
    end
    IS.write_table_rows!(
        w,
        model_name,
        "optimizer_stats",
        _optimizer_stats_values([get_optimizer_stats(model)], [index]),
        index:index,
    )
    return arrays
end

# A failed solve refreshes only the timing fields of the container's stats; the others still
# hold the previous solve, so they come from the JuMP model or stay unset.
function _failed_solve_stats(model::AbstractOptimizationModel)
    solved = get_optimizer_stats(model)
    stats = OptimizerStats()
    stats.detailed_stats = solved.detailed_stats
    stats.timed_solve_time = solved.timed_solve_time
    stats.solve_bytes_alloc = solved.solve_bytes_alloc
    stats.sec_in_gc = solved.sec_in_gc
    write_optimizer_stats!(stats, get_jump_model(model))
    return stats
end

"""
Record a failed solve of `model` as execution `index` in the open writer `w`: write row `index`
of the `optimizer_stats` table with the solve's termination status, and mark the execution as
skipped in every dataset of the model that has a run axis. For an emulation model, execution
`index` is row `index` of the `time` axis.

Throw an `ArgumentError` before any write when `desc` describes another model.

# Arguments

  - `w::IS.OutputsWriter`: the open writer of a document that holds the model of `desc`
  - `desc::ModelOutputsDescription`: the description of `model`
  - `model::AbstractOptimizationModel`: the model whose solve failed
  - `index::Int`: the execution, from 1

See also: [`write_solve_outputs!`](@ref), [`describe_model_outputs`](@ref),
[`open_model_outputs`](@ref)
"""
function write_failed_solve_outputs!(
    w::IS.OutputsWriter,
    desc::ModelOutputsDescription,
    model::AbstractOptimizationModel,
    index::Int,
)
    model_name = _described_model_name(desc, model)
    IS.write_table_rows!(
        w,
        model_name,
        "optimizer_stats",
        _optimizer_stats_values([_failed_solve_stats(model)], [index]),
        index:index,
    )
    IS.mark_skipped!(w, model_name, index:index)
    return
end
