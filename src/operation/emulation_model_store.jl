"""
Stores outputs data for one EmulationModel.
Parameterized by `T <: AbstractDataset` to support different storage backends
(e.g., `InMemoryDataset`, `HDF5Dataset`).
"""
mutable struct EmulationModelStore{T <: AbstractDataset} <: AbstractModelStore
    data_container::DatasetContainer{T}
    optimizer_stats::OrderedDict{Int, OptimizerStats}
end

get_data_field(store::EmulationModelStore, ::Val{S}) where {S} =
    getfield(store.data_container, S)
@inline Base.@constprop :aggressive get_data_field(
    store::EmulationModelStore,
    type::Symbol,
) =
    get_data_field(store, Val(type))

function EmulationModelStore()
    return EmulationModelStore(
        DatasetContainer{InMemoryDataset}(),
        OrderedDict{Int, OptimizerStats}(),
    )
end

"""
    Base.empty!(store::EmulationModelStore)

Empty the [`EmulationModelStore`](@ref)
"""
function Base.empty!(store::EmulationModelStore)
    for name in fieldnames(DatasetContainer)
        empty!(get_data_field(store, name))
    end
    empty!(store.optimizer_stats)
    return
end

function Base.isempty(store::EmulationModelStore)
    for name in fieldnames(DatasetContainer)
        !isempty(get_data_field(store, name)) && return false
    end
    return isempty(store.optimizer_stats)
end

function initialize_storage!(
    store::EmulationModelStore{InMemoryDataset},
    container::OptimizationContainer,
    params::ModelStoreParams,
)
    _initialize_storage!(store, container, container, params)
    return
end

function initialize_storage!(
    store::EmulationModelStore{InMemoryDataset},
    model::AbstractOptimizationModel,
    params::ModelStoreParams,
)
    _initialize_storage!(store, model, get_optimization_container(model), params)
    return
end

# `source` is what the column names of a written parameter come from: the model, or the
# container when no model is given.
function _initialize_storage!(
    store::EmulationModelStore{InMemoryDataset},
    source,
    container::OptimizationContainer,
    params::ModelStoreParams,
)
    num_of_executions = get_num_executions(params)
    for type in STORE_CONTAINERS
        field_containers = getfield(container, type)
        outputs_container = get_data_field(store, type)
        for (key, field_container) in field_containers
            @debug "Adding $(encode_key_as_string(key)) to EmulationModelStore" _group =
                LOG_GROUP_MODEL_STORE
            column_names =
                _store_column_names(source, container, type, field_container, key)
            outputs_container[key] = InMemoryDataset(
                fill!(
                    DenseAxisArray{Float64}(undef, column_names..., 1:num_of_executions),
                    NaN,
                ),
            )
        end
    end
    return
end

# `array` holds one execution's values; the dataset's `set_value!` places them by the
# dataset's own dimensions, so a 2D array is a (component, time) column of a 2D dataset or a
# (component, label) slice of a 3D one.
function write_output!(
    store::EmulationModelStore,
    ::Symbol,
    key::OptimizationContainerKey,
    index::EmulationModelIndexType,
    update_timestamp::Dates.DateTime,
    array::Union{DenseAxisArray{Float64, 1}, DenseAxisArray{Float64, 2}},
)
    container = get_data_field(store, get_store_container_type(key))
    _check_output_labels(key, container[key], array)
    set_value!(container[key], array, index)
    set_last_recorded_row!(container[key], index)
    set_update_timestamp!(container[key], update_timestamp)
    return
end

# `set_value!` copies by position, so a write must carry the component labels the dataset
# was allocated with, in the same order. A 1D array is indexed by time and has none.
_check_output_labels(
    ::OptimizationContainerKey,
    ::InMemoryDataset,
    ::DenseAxisArray{Float64, 1},
) =
    nothing

function _check_output_labels(
    key::OptimizationContainerKey,
    dataset::InMemoryDataset{2},
    array::DenseAxisArray{Float64, 2},
)
    _check_axis_labels(key, axes(dataset.values, 1), axes(array, 1))
    return
end

function _check_output_labels(
    key::OptimizationContainerKey,
    dataset::InMemoryDataset{3},
    array::DenseAxisArray{Float64, 2},
)
    _check_axis_labels(key, axes(dataset.values, 1), axes(array, 1))
    _check_axis_labels(key, axes(dataset.values, 2), axes(array, 2))
    return
end

# Integer axes (e.g. bus numbers) are allocated as their string labels.
_axis_labels(axis::AbstractVector{<:AbstractString}) = axis
_axis_labels(axis::AbstractVector) = string.(axis)

function _check_axis_labels(
    key::OptimizationContainerKey,
    allocated::AbstractVector,
    written::AbstractVector,
)
    if _axis_labels(written) != _axis_labels(allocated)
        throw(
            ArgumentError(
                "The labels written for $(encode_key_as_string(key)) differ from the " *
                "labels its storage was allocated with.",
            ),
        )
    end
    return
end

function read_outputs(
    store::EmulationModelStore{InMemoryDataset},
    key::OptimizationContainerKey;
    index::Union{Int, Nothing} = nothing,
    len::Union{Int, Nothing} = nothing,
)
    container = get_data_field(store, get_store_container_type(key))
    data = container[key].values
    # Return a copy because callers may mutate it.
    if isnothing(index)
        @assert_op len === nothing
        return data[:, :]
    elseif isnothing(len)
        return data[:, index:end]
    else
        return data[:, index:(index + len - 1)]
    end
end

function get_column_names(
    store::EmulationModelStore{InMemoryDataset},
    key::OptimizationContainerKey,
)
    container = get_data_field(store, get_store_container_type(key))
    return get_column_names_from_axis_array(key, container[key].values)
end

function get_dataset_size(store::EmulationModelStore, key::OptimizationContainerKey)
    container = get_data_field(store, get_store_container_type(key))
    return size(container[key].values)
end

function get_last_updated_timestamp(
    store::EmulationModelStore,
    key::OptimizationContainerKey,
)
    container = get_data_field(store, get_store_container_type(key))
    return get_update_timestamp(container[key])
end
function get_last_recorded_row(x::EmulationModelStore, key::OptimizationContainerKey)
    return get_last_recorded_row(x.data_container, key)
end

function _check_new_optimizer_stats_index(store::EmulationModelStore, key)
    if haskey(store.optimizer_stats, key)
        error("Optimizer stats already exist for index = $key")
    end
    return
end
