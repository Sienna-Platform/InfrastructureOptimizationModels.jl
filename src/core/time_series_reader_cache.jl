const TimeSeriesReaderKey = Tuple{Type, String, Dates.Millisecond, Dates.Millisecond}

# The catalog rows of one series name by owner id, for one owner category.
const SeriesRows = Dict{Int, Vector{IS.TimeSeriesMetadata}}

"""
The time series readers of one optimization container, one per (series type, name,
resolution, interval), each built on first use against the system of the container. The
build reads parameter values through them, and a simulation refreshes parameters through the
same readers at each step. It also keeps the catalog rows of each series name that the model
asked for, and two answers for each series association id. When it reads the first rows, it
keeps the change count of the time series, which [`refresh_time_series!`](@ref) compares with
the store.
"""
mutable struct TimeSeriesReaderCache
    system::Union{Nothing, IS.InfrastructureSystemsContainer}
    readers::Dict{
        TimeSeriesReaderKey,
        Union{IS.AbstractForecastReader, IS.StaticTimeSeriesReader},
    }
    rows::Dict{Tuple{IS.InfraStore.OwnerCategory, String}, SeriesRows}
    series_names::Dict{Int64, String}
    # True if a curve series has a nonzero step in any window.
    nontrivial_curves::Dict{Int64, Bool}
    # The time series manager and its change count at the first read of an owner. The
    # manager is `nothing` before that read.
    manager::Union{Nothing, IS.TimeSeriesManager}
    change_count::Int
    # True if the checks of the template passed for the contents.
    checked::Bool
end

function TimeSeriesReaderCache(system = nothing)
    return TimeSeriesReaderCache(
        system,
        Dict{
            TimeSeriesReaderKey,
            Union{IS.AbstractForecastReader, IS.StaticTimeSeriesReader},
        }(),
        Dict{Tuple{IS.InfraStore.OwnerCategory, String}, SeriesRows}(),
        Dict{Int64, String}(),
        Dict{Int64, Bool}(),
        nothing,
        0,
        false,
    )
end

# All contents are snapshots of the store, so they have one life.
function Base.empty!(cache::TimeSeriesReaderCache)
    empty!(cache.readers)
    empty!(cache.rows)
    empty!(cache.series_names)
    empty!(cache.nontrivial_curves)
    cache.manager = nothing
    cache.checked = false
    return cache
end

has_system(cache::TimeSeriesReaderCache) = !isnothing(cache.system)

function get_system(cache::TimeSeriesReaderCache)
    if !has_system(cache)
        error(
            "The time series reader cache has no system. Give the system to the " *
            "OptimizationContainer constructor or to init_optimization_container!.",
        )
    end
    return cache.system
end

set_system!(cache::TimeSeriesReaderCache, sys::IS.InfrastructureSystemsContainer) =
    cache.system = sys

get_readers(cache::TimeSeriesReaderCache) = cache.readers

# A copy of a container must not copy the system or share a reader's store handles.
# `refresh_time_series!` gives a copied model its system.
Base.deepcopy_internal(cache::TimeSeriesReaderCache, copies::IdDict) =
    get!(() -> TimeSeriesReaderCache(), copies, cache)
