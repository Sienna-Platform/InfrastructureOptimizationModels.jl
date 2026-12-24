const TimeSeriesReaderKey = Tuple{Type, String, Dates.Millisecond, Dates.Millisecond}

"""
The time series readers of one optimization container, one per (series type, name,
resolution, interval), each built on first use against the system that
`init_optimization_container!` binds. The build reads parameter values through them, and a
simulation refreshes parameters through the same readers at each step.
"""
mutable struct TimeSeriesReaderCache
    system::Union{Nothing, IS.InfrastructureSystemsContainer}
    readers::Dict{
        TimeSeriesReaderKey,
        Union{IS.AbstractForecastReader, IS.StaticTimeSeriesReader},
    }
end

function TimeSeriesReaderCache()
    return TimeSeriesReaderCache(
        nothing,
        Dict{
            TimeSeriesReaderKey,
            Union{IS.AbstractForecastReader, IS.StaticTimeSeriesReader},
        }(),
    )
end

has_system(cache::TimeSeriesReaderCache) = !isnothing(cache.system)

function get_system(cache::TimeSeriesReaderCache)
    if !has_system(cache)
        error(
            "The time series reader cache has no system. init_optimization_container! " *
            "binds one before the build reads time series.",
        )
    end
    return cache.system
end

set_system!(cache::TimeSeriesReaderCache, sys::IS.InfrastructureSystemsContainer) =
    cache.system = sys

get_readers(cache::TimeSeriesReaderCache) = cache.readers

# A copy of a container must not copy the bound system or share a reader's store handles.
Base.deepcopy_internal(cache::TimeSeriesReaderCache, copies::IdDict) =
    get!(() -> TimeSeriesReaderCache(), copies, cache)
