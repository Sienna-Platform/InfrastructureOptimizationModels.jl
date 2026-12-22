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
