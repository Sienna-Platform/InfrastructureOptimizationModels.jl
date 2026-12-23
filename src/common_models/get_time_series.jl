# NOTE not included currently.
function _get_time_series(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    attributes::TimeSeriesAttributes{T};
    interval::Dates.Millisecond = UNSET_INTERVAL,
) where {T <: IS.TimeSeriesData}
    return get_time_series_initial_values!(
        container,
        T,
        component,
        get_time_series_name(attributes);
        interval = interval,
    )
end

function get_time_series(
    container::OptimizationContainer,
    component::T,
    ::Type{P},
    meta = CONTAINER_KEY_EMPTY_META;
    interval::Dates.Millisecond = UNSET_INTERVAL,
) where {T <: IS.InfrastructureSystemsComponent, P <: TimeSeriesParameter}
    parameter_container = get_parameter(container, P, T, meta)
    return _get_time_series(
        container,
        component,
        parameter_container.attributes;
        interval = interval,
    )
end

# This is just for temporary compatibility with current code. Needs to be eliminated once the time series
# refactor is done.
function get_time_series(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    forecast_name::String;
    interval::Dates.Millisecond = UNSET_INTERVAL,
)
    ts_type = get_default_time_series_type(container)
    return _get_time_series(
        container,
        component,
        TimeSeriesAttributes(ts_type, forecast_name);
        interval = interval,
    )
end
