"""
    resolve_time_series(::Type{<:DecisionModel}, sys, settings) -> ModelTimeSeries
    resolve_time_series(::Type{<:EmulationModel}, sys, settings) -> ModelTimeSeries

Extension point that the model constructors call with `DecisionModel{M}` or
`EmulationModel{M}`. It checks the settings against the data in `sys`. When all checks
pass, it writes the `resolution`, `horizon` and `initial_time` to `settings`. It never
changes `sys`. A downstream package adds a method for
`::Type{<:DecisionModel{MyProblem}}`. Such a method must set the `initial_time`.

For a decision model, the stored `Deterministic` forecasts define the window grid. Without
them, `horizon` and `interval` make the grid from the `SingleTimeSeries`.

The model constructor resolves the grid one time. A later build keeps that grid, also after
a change of the time series in `sys` (see [`refresh_time_series!`](@ref)). To get a new
grid, construct a new model.
"""
function resolve_time_series(
    ::Type{<:DecisionModel},
    sys::IS.InfrastructureSystemsContainer,
    settings::Settings,
)
    static = _component_rows(IS.get_static_time_series_summary_table(sys))
    forecast = _component_rows(IS.get_forecast_summary_table(sys))
    resolution = reconcile_resolution(settings, static, forecast)
    stored_types = Set(r.time_series_type for t in (static, forecast) for r in t)
    if !("Deterministic" in stored_types) && !("SingleTimeSeries" in stored_types)
        throw(
            IS.ConflictingInputsError(
                "The components have no Deterministic forecast and no SingleTimeSeries. " *
                "They have these types: $(collect(stored_types))",
            ),
        )
    end
    forecasts = _forecast_rows(forecast, resolution, "Deterministic")
    if isempty(forecasts)
        time_series = _resolve_single_time_series(sys, settings, forecast, resolution)
    else
        time_series = _resolve_forecasts(settings, forecasts, resolution)
    end
    parameters = get_time_series_parameters(time_series)
    initial_time = get_initial_time(settings)
    if initial_time == UNSET_INI_TIME
        initial_time = parameters.initial_timestamp
    else
        IS.get_window_start_row(parameters, initial_time)
    end
    set_resolution!(settings, resolution)
    set_horizon!(settings, Dates.Millisecond(parameters.horizon))
    set_initial_time!(settings, initial_time)
    return time_series
end

function resolve_time_series(
    ::Type{<:EmulationModel},
    sys::IS.InfrastructureSystemsContainer,
    settings::Settings,
)
    static_rows = _component_rows(IS.get_static_time_series_summary_table(sys))
    resolution = reconcile_resolution(
        settings,
        static_rows,
        _component_rows(IS.get_forecast_summary_table(sys)),
    )
    # An emulation model solves one step.
    horizon = get_horizon(settings)
    if horizon != UNSET_HORIZON && horizon != resolution
        throw(
            IS.ConflictingInputsError(
                "The horizon $(Dates.canonicalize(horizon)) of an " *
                "EmulationModel must be equal to the resolution " *
                "$(Dates.canonicalize(resolution)).",
            ),
        )
    end
    static = filter(
        r -> r.time_series_type == "SingleTimeSeries" && r.resolution == resolution,
        static_rows,
    )
    if isempty(static)
        throw(
            IS.ConflictingInputsError(
                "An EmulationModel needs SingleTimeSeries data. The System has none at " *
                "resolution $(Dates.canonicalize(resolution)).",
            ),
        )
    end
    # The data of the emulator must match, with and without an explicit `initial_time`.
    grids = unique((r.initial_timestamp, r.time_step_count) for r in static)
    if length(grids) != 1
        labels = ["(start $start, length $len)" for (start, len) in grids]
        throw(
            IS.ConflictingInputsError(
                "The SingleTimeSeries of the components at resolution " *
                "$(Dates.canonicalize(resolution)) must have one start and one length. " *
                "Two of them are $(labels[1]) and $(labels[2]).",
            ),
        )
    end
    grid_start, grid_length = only(grids)
    initial_time = get_initial_time(settings)
    if initial_time == UNSET_INI_TIME
        initial_time = grid_start
    elseif initial_time ∉ range(grid_start; step = resolution, length = grid_length)
        throw(
            IS.ConflictingInputsError(
                "initial_time $initial_time is not a step of the SingleTimeSeries at " *
                "resolution $(Dates.canonicalize(resolution)).",
            ),
        )
    end
    set_resolution!(settings, resolution)
    set_horizon!(settings, resolution)
    set_initial_time!(settings, initial_time)
    return ModelTimeSeries{IS.SingleTimeSeries}(IS.StaticTimeSeriesParameters())
end

# The rows of a summary table that components own. A model does not read the series of a
# supplemental attribute, so only these rows define a model.
_component_rows(table) =
    filter(r -> r.owner_category == IS.InfraStore.Component, eachrow(table))

"""
Return the model resolution: the resolution of `settings`, or else the one resolution of
the data. `static` and `forecast` are the summary rows of the components. Throws
`IS.ConflictingInputsError` if the components have no time series, if an unset resolution
is ambiguous, or if the data does not have the set resolution.
"""
function reconcile_resolution(settings::Settings, static, forecast)
    # The summary tables hold `CompoundPeriod`s.
    # A `NonSequentialTimeSeries` row has no resolution.
    available_resolutions = sort!(
        unique(
            _to_ms(r.resolution) for t in (static, forecast) for
            r in t if !isnothing(r.resolution)
        ),
    )
    if isempty(available_resolutions)
        throw(IS.ConflictingInputsError("The components have no time series data."))
    end
    resolution = get_resolution(settings)
    if resolution == UNSET_RESOLUTION
        if length(available_resolutions) != 1
            throw(
                IS.ConflictingInputsError(
                    "The data has more than one resolution. Set the `resolution` keyword " *
                    "argument of the model. Time Series Resolutions: " *
                    "$(Dates.canonicalize.(available_resolutions))",
                ),
            )
        end
        return only(available_resolutions)
    elseif resolution ∉ available_resolutions
        throw(
            IS.ConflictingInputsError(
                "Resolution $resolution is not available in the system " *
                "data. Time Series Resolutions: " *
                "$(Dates.canonicalize.(available_resolutions))",
            ),
        )
    end
    return resolution
end

function _check_multiple_intervals(model_interval, available_intervals)
    if model_interval == UNSET_INTERVAL && length(available_intervals) > 1
        throw(
            IS.ConflictingInputsError(
                "The System has multiple forecast intervals: $(available_intervals). Set " *
                "the `interval` keyword argument of the DecisionModel.",
            ),
        )
    end
    return
end

_to_ms(period) = Dates.Millisecond(Dates.toms(period))

# The stored forecasts of `type_name` at `resolution`.
function _forecast_rows(forecast, resolution::Dates.Millisecond, type_name::String)
    return [
        (
            horizon = _to_ms(r.horizon),
            interval = _to_ms(r.interval),
            initial_timestamp = r.initial_timestamp,
            count = r.window_count,
        ) for
        r in forecast if r.time_series_type == type_name && r.resolution == resolution
    ]
end

function _resolve_forecasts(
    settings::Settings,
    forecasts,
    resolution::Dates.Millisecond,
)
    model_interval = get_interval(settings)
    available_intervals = Set(r.interval for r in forecasts)
    _check_multiple_intervals(model_interval, available_intervals)
    if model_interval != UNSET_INTERVAL && model_interval ∉ available_intervals
        throw(
            IS.ConflictingInputsError(
                "Interval $(Dates.canonicalize(model_interval)) is not available in the system data. " *
                "Available forecast intervals: $(available_intervals)",
            ),
        )
    end
    interval = model_interval
    if interval == UNSET_INTERVAL
        interval = only(available_intervals)
    end
    # The store gives one grid to all forecasts of one resolution and interval.
    stored = first(r for r in forecasts if r.interval == interval)
    horizon = get_horizon(settings)
    if horizon == UNSET_HORIZON
        horizon = stored.horizon
    elseif horizon < resolution || !iszero(horizon % resolution)
        throw(
            IS.ConflictingInputsError(
                "The horizon $(Dates.canonicalize(horizon)) must be a positive whole " *
                "multiple of the resolution $(Dates.canonicalize(resolution)).",
            ),
        )
    elseif horizon > stored.horizon
        throw(
            IS.ConflictingInputsError(
                "horizon $(Dates.canonicalize(horizon)) is longer than the " *
                "forecast horizon $(Dates.canonicalize(stored.horizon))",
            ),
        )
    end
    return ModelTimeSeries{DecisionSeriesType}(
        IS.ForecastParameters(;
            horizon = horizon,
            initial_timestamp = stored.initial_timestamp,
            interval = interval,
            count = stored.count,
            resolution = resolution,
        ),
    )
end

function _resolve_single_time_series(
    sys,
    settings::Settings,
    forecast,
    resolution::Dates.Millisecond,
)
    horizon = get_horizon(settings)
    interval = get_interval(settings)
    zero_stored_interval = false
    if horizon == UNSET_HORIZON || interval == UNSET_INTERVAL
        # ponytail: reads stored DSTS geometry; delete with the DSTS type.
        horizon, interval, zero_stored_interval =
            _stored_window_geometry(forecast, resolution, horizon, interval)
    end
    parameters = IS.derive_forecast_parameters(
        sys;
        horizon = horizon,
        interval = interval,
        resolution = resolution,
    )
    # A stored single window has a zero interval. Keep it, as for a stored Deterministic.
    if zero_stored_interval && parameters.count == 1
        parameters = IS.ForecastParameters(;
            horizon = parameters.horizon,
            initial_timestamp = parameters.initial_timestamp,
            interval = Dates.Millisecond(0),
            count = 1,
            resolution = parameters.resolution,
        )
    end
    return ModelTimeSeries{DecisionSeriesType}(parameters)
end

function _stored_window_geometry(forecast, resolution, horizon, interval)
    rows = _forecast_rows(forecast, resolution, "DeterministicSingleTimeSeries")
    _check_multiple_intervals(interval, Set(r.interval for r in rows))
    if interval != UNSET_INTERVAL
        exact = filter(r -> r.interval == interval, rows)
        # A single-window row stores a zero interval, which matches any interval.
        if isempty(exact)
            filter!(r -> iszero(r.interval), rows)
        else
            rows = exact
        end
    end
    if isempty(rows)
        throw(
            IS.ConflictingInputsError(
                "The System has no Deterministic forecast at resolution " *
                "$(Dates.canonicalize(resolution)). The model needs `horizon` and " *
                "`interval`.",
            ),
        )
    end
    row = first(rows)
    if horizon == UNSET_HORIZON
        horizon = row.horizon
    end
    zero_stored_interval = false
    if interval == UNSET_INTERVAL
        interval = row.interval
        if iszero(interval)
            interval = horizon
            zero_stored_interval = true
        end
    end
    return horizon, interval, zero_stored_interval
end
