"""
Stores outputs data for one DecisionModel
"""
mutable struct DecisionModelStore <: AbstractModelStore
    # All DenseAxisArrays have axes (column names, row indexes)
    duals::Dict{ConstraintKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}
    parameters::Dict{ParameterKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}
    variables::Dict{VariableKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}
    aux_variables::Dict{AuxVarKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}
    expressions::Dict{ExpressionKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}
    optimizer_stats::OrderedDict{Dates.DateTime, OptimizerStats}
end

function DecisionModelStore()
    return DecisionModelStore(
        Dict{ConstraintKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}(),
        Dict{ParameterKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}(),
        Dict{VariableKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}(),
        Dict{AuxVarKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}(),
        Dict{ExpressionKey, OrderedDict{Dates.DateTime, DenseAxisArray{Float64}}}(),
        OrderedDict{Dates.DateTime, OptimizerStats}(),
    )
end

function initialize_storage!(
    store::DecisionModelStore,
    container::AbstractOptimizationContainer,
    params::ModelStoreParams,
)
    _initialize_storage!(store, container, container, params)
    return
end

function initialize_storage!(
    store::DecisionModelStore,
    model::AbstractOptimizationModel,
    params::ModelStoreParams,
)
    _initialize_storage!(store, model, get_optimization_container(model), params)
    return
end

# `source` is what the column names of a written parameter come from: the model, or the
# container when no model is given.
function _initialize_storage!(
    store::DecisionModelStore,
    source,
    container::AbstractOptimizationContainer,
    params::ModelStoreParams,
)
    num_of_executions = get_num_executions(params)
    if length(get_time_steps(container)) < 1
        error("The time step count in the optimization container is not defined")
    end
    time_steps_count = get_time_steps(container)[end]
    initial_time = get_initial_time(container)
    model_interval = get_interval(params)
    for type in STORE_CONTAINERS
        field_containers = getfield(container, type)
        outputs_container = getfield(store, type)
        for (key, field_container) in field_containers
            !should_write_resulting_value(key) && continue
            @debug "Adding $(encode_key_as_string(key)) to DecisionModelStore" _group =
                LOG_GROUP_MODEL_STORE
            column_names =
                _store_column_names(source, container, type, field_container, key)
            data = OrderedDict{
                Dates.DateTime,
                DenseAxisArray{Float64, length(column_names) + 1},
            }()
            for timestamp in
                range(initial_time; step = model_interval, length = num_of_executions)
                data[timestamp] = fill!(
                    DenseAxisArray{Float64}(undef, column_names..., 1:time_steps_count),
                    NaN,
                )
            end
            outputs_container[key] = data
        end
    end
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 2, <:Tuple{Vector{String}, UnitRange}},
) where {T}
    container = getfield(store, get_store_container_type(key))
    container[key][index] = array
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 2, <:Tuple{Vector{Int}, UnitRange}},
) where {T}
    columns = get_column_names_from_axis_array(array)
    container = getfield(store, get_store_container_type(key))
    container[key][index] = DenseAxisArray(array.data, columns..., 1:size(array, 2))
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 2, <:Tuple{Vector{String}, Vector{Int}}},
) where {T}
    container = getfield(store, get_store_container_type(key))
    container[key][index] = DenseAxisArray(array.data, axes(array, 1), 1:size(array, 2))
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 1, <:Tuple{U}},
) where {T, U <: Union{Vector{String}, UnitRange}}
    container = getfield(store, get_store_container_type(key))
    container[key][index] = array
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 3, <:Tuple{Vector{String}, Vector{String}, UnitRange{Int}}},
) where {T}
    container = getfield(store, get_store_container_type(key))
    container[key][index] = array
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 3, <:Tuple{Vector{String}, UnitRange, UnitRange}},
) where {T}
    container = getfield(store, get_store_container_type(key))
    container[key][index] = array
    return
end

function write_output!(
    store::DecisionModelStore,
    name::Symbol,
    key::OptimizationContainerKey,
    index::DecisionModelIndexType,
    update_timestamp::Dates.DateTime,
    array::DenseAxisArray{T, 3, <:Tuple{Vector{String}, Vector{Int}, UnitRange}},
) where {T}
    columns = get_column_names_from_axis_array(array)
    container = getfield(store, get_store_container_type(key))
    container[key][index] = DenseAxisArray(array.data, columns..., 1:size(array, 3))
    return
end
