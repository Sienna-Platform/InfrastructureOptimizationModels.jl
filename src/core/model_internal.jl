"""
Common structure to keep track of optimization models' internal information.
"""
mutable struct ModelInternal{T <: AbstractOptimizationContainer}
    container::T
    initial_conditions_model_container::Union{Nothing, T}
    status::ModelBuildStatus.Value
    released::Bool
    base_conversion::Bool
    executions::Int
    execution_count::Int
    output_dir::Union{Nothing, String}
    # Concrete value type (not `<:TimeSeriesCache`, a UnionAll field) — matches what
    # the constructor builds; reads happen per parameter per solve step.
    time_series_cache::Dict{TimeSeriesCacheKey, TimeSeriesCache}
    # One reader per (time series type, name, resolution, interval), built on first use.
    time_series_readers::Dict{
        Tuple{Type, String, Dates.Millisecond, Dates.Millisecond},
        Union{IS.ForecastReader, IS.StaticTimeSeriesReader},
    }
    recorders::Vector{Symbol}
    console_level::Base.CoreLogging.LogLevel
    file_level::Base.CoreLogging.LogLevel
    # ModelStoreParams is the only concrete subtype; feeds get_interval per solve.
    store_params::Union{Nothing, ModelStoreParams}
    schedule_catalog::ScheduleCatalog
    ext::Dict{String, Any}
end

function ModelInternal(
    container::T;
    ext = Dict{String, Any}(),
    recorders = Symbol[],
) where {T <: AbstractOptimizationContainer}
    return ModelInternal{T}(
        container,
        nothing,
        ModelBuildStatus.EMPTY,
        false,
        true,
        1, #Default executions is 1. The model will be run at least once
        0,
        nothing,
        Dict{TimeSeriesCacheKey, TimeSeriesCache}(),
        Dict{
            Tuple{Type, String, Dates.Millisecond, Dates.Millisecond},
            Union{IS.ForecastReader, IS.StaticTimeSeriesReader},
        }(),
        recorders,
        Logging.Warn,
        Logging.Info,
        nothing,
        ScheduleCatalog(),
        ext,
    )
end

function add_recorder!(internal::ModelInternal, recorder::Symbol)
    push!(internal.recorders, recorder)
    return
end

get_container(internal::ModelInternal) = internal.container
get_recorders(internal::ModelInternal) = internal.recorders
get_store_params(internal::ModelInternal) = internal.store_params
get_status(internal::ModelInternal) = internal.status
"""
Return `true` if the optimization model's internal container has been released from memory.
"""
is_released(internal::ModelInternal) = internal.released

"""
Return the dictionary of constraint containers stored in `internal`'s
[`OptimizationContainer`](@ref).
"""
get_constraints(internal::ModelInternal) = internal.container.constraints
get_execution_count(internal::ModelInternal) = internal.execution_count
get_executions(internal::ModelInternal) = internal.executions

"""
Return the auxiliary [`OptimizationContainer`](@ref) used to solve the initialization
problem, or `nothing` if none is set.
"""
get_initial_conditions_model_container(internal::ModelInternal) =
    internal.initial_conditions_model_container

"""
Return the [`OptimizationContainer`](@ref) owned by `internal`.
"""
get_optimization_container(internal::ModelInternal) = internal.container
get_output_dir(internal::ModelInternal) = internal.output_dir
get_time_series_cache(internal::ModelInternal) = internal.time_series_cache
get_time_series_readers(internal::ModelInternal) = internal.time_series_readers
get_schedule_catalog(internal::ModelInternal) = internal.schedule_catalog

set_container!(internal::ModelInternal, val) = internal.container = val
set_console_level!(internal::ModelInternal, val) = internal.console_level = val
set_file_level!(internal::ModelInternal, val) = internal.file_level = val

set_executions!(internal::ModelInternal, val::Int) = internal.executions = val
set_execution_count!(internal::ModelInternal, val::Int) = internal.execution_count = val
"""
Mark whether the optimization model's internal container has been released from memory.
"""
set_released!(internal::ModelInternal, val::Bool) = internal.released = val

function set_schedule_catalog!(internal::ModelInternal, catalog::ScheduleCatalog)
    internal.schedule_catalog = catalog
    return
end

"""
Set the auxiliary [`OptimizationContainer`](@ref) used to solve the initialization problem
(or `nothing` to clear it).
"""
function set_initial_conditions_model_container!(
    internal::ModelInternal,
    val::Union{Nothing, AbstractOptimizationContainer},
)
    internal.initial_conditions_model_container = val
    return
end

function set_status!(internal::ModelInternal, status::ModelBuildStatus.Value)
    internal.status = status
    return
end

set_output_dir!(internal::ModelInternal, path::AbstractString) = internal.output_dir = path
function set_store_params!(internal::ModelInternal, store_params::ModelStoreParams)
    internal.store_params = store_params
    return
end

function configure_logging(internal::ModelInternal, file_name, file_mode)
    return configure_logging(;
        console = true,
        console_stream = stderr,
        console_level = internal.console_level,
        file = true,
        filename = joinpath(internal.output_dir, file_name),
        file_level = internal.file_level,
        file_mode = file_mode,
        tracker = nothing,
        set_global = false,
    )
end
