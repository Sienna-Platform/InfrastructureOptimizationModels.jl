"""
The model's reader over every `T` series named `name` at the model resolution, built on
first use. A forecast reader serves a `DecisionModel` window at each step and is narrowed
to the model's interval when one is set; a static reader serves an `EmulationModel` value.
`empty_time_series_cache!` drops the readers.
"""
function get_time_series_reader!(
    model::AbstractOptimizationModel,
    ::Type{T},
    name::String,
) where {T <: IS.TimeSeriesData}
    container = get_optimization_container(model)
    # A model reads its own system, whether or not it has been built.
    set_system!(get_time_series_reader_cache(container), get_system(model))
    return get_time_series_reader!(container, T, name)
end

"""
The container's reader over every `T` series named `name`, built on first use. `resolution`
and `interval` default to the model settings; pass them to read a series at another
resolution or interval.
"""
function get_time_series_reader!(
    container::OptimizationContainer,
    ::Type{T},
    name::String;
    resolution::Dates.Millisecond = UNSET_RESOLUTION,
    interval::Dates.Millisecond = UNSET_INTERVAL,
) where {T <: IS.TimeSeriesData}
    settings = get_settings(container)
    if resolution == UNSET_RESOLUTION
        resolution = get_resolution(settings)
    end
    # The settings interval, not the store's: the store substitutes the resolution for a
    # single-window forecast's zero interval, which matches no stored forecast.
    if interval == UNSET_INTERVAL
        interval = get_interval(settings)
    end
    cache = get_time_series_reader_cache(container)
    # The dict's values are abstractly typed, but `T` fixes which reader comes back.
    # Asserting it lets callers infer the concrete reader type and specialize on it.
    return get!(
        get_readers(cache),
        (T, name, resolution, interval),
    ) do
        _build_time_series_reader(
            get_system(cache),
            T,
            name,
            resolution,
            interval,
        )
    end::_time_series_reader_type(T)
end

_time_series_reader_type(::Type{T}) where {T <: IS.Forecast} = IS.ForecastReader{T}
_time_series_reader_type(::Type{<:IS.StaticTimeSeries}) = IS.StaticTimeSeriesReader

# Lazy readers return multi-dimensional windows as views, not copies.
_build_time_series_reader(
    sys,
    ::Type{T},
    name,
    resolution,
    interval,
) where {T <: IS.Forecast} =
    IS.build_forecast_reader(
        sys,
        T;
        resolution = resolution,
        interval = _to_is_interval(interval),
        name = name,
        lazy = true,
    )

# A static series has no interval.
_build_time_series_reader(sys, ::Type{<:IS.StaticTimeSeries}, name, resolution, _) =
    IS.build_static_time_series_reader(
        sys;
        resolution = resolution,
        name = name,
        lazy = true,
    )
