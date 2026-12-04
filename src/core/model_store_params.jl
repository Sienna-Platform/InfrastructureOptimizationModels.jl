struct ModelStoreParams <: AbstractModelStoreParams
    num_executions::Int
    horizon_count::Int
    interval::Dates.Millisecond
    resolution::Dates.Millisecond
    global_normalization_constant::Float64
    system_uuid::Base.UUID
    container_metadata::OptimizationContainerMetadata

    function ModelStoreParams(
        num_executions::Int,
        horizon_count::Int,
        interval::Dates.Millisecond,
        resolution::Dates.Millisecond,
        global_normalization_constant::Float64,
        system_uuid::Base.UUID,
        container_metadata = OptimizationContainerMetadata(),
    )
        new(
            num_executions,
            horizon_count,
            Dates.Millisecond(interval),
            Dates.Millisecond(resolution),
            global_normalization_constant,
            system_uuid,
            container_metadata,
        )
    end
end

function ModelStoreParams(
    num_executions::Int,
    horizon::Dates.Millisecond,
    interval::Dates.Millisecond,
    resolution::Dates.Millisecond,
    global_normalization_constant::Float64,
    system_uuid::Base.UUID,
    container_metadata = OptimizationContainerMetadata(),
)
    return ModelStoreParams(
        num_executions,
        horizon ÷ resolution,
        Dates.Millisecond(interval),
        Dates.Millisecond(resolution),
        global_normalization_constant,
        system_uuid,
        container_metadata,
    )
end

get_num_executions(params::ModelStoreParams) = params.num_executions
get_horizon_count(params::ModelStoreParams) = params.horizon_count
get_interval(params::ModelStoreParams) = params.interval
get_resolution(params::ModelStoreParams) = params.resolution
get_global_normalization_constant(params::ModelStoreParams) =
    params.global_normalization_constant
get_system_uuid(params::ModelStoreParams) = params.system_uuid
deserialize_key(params::ModelStoreParams, name) =
    deserialize_key(params.container_metadata, name)
