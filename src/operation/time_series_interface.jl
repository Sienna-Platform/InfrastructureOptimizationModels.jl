"""
The model's reader over every `T` series named `name` at the model resolution, built on
first use. A forecast reader serves a `DecisionModel` window at each step and is narrowed
to the model's interval when one is set; a static reader serves an `EmulationModel` value.
`empty_time_series_cache!` drops the readers and the catalog rows.
"""
function get_time_series_reader!(
    model::AbstractOptimizationModel,
    ::Type{T},
    name::String,
) where {T <: IS.TimeSeriesData}
    return get_time_series_reader!(get_optimization_container(model), T, name)
end

"""
The container's reader over every `T` series named `name`, built on first use. A name in
the `time_series_names` of the settings reads the series that it maps to. The resolution
and the interval are those of the model settings.
"""
function get_time_series_reader!(
    container::OptimizationContainer,
    ::Type{T},
    name::String,
) where {T <: IS.TimeSeriesData}
    settings = get_settings(container)
    resolution = get_resolution(settings)
    # The settings interval, not the store's: the store substitutes the resolution for a
    # single-window forecast's zero interval, which matches no stored forecast.
    interval = get_interval(settings)
    stored_name = _stored_name(container, name)
    cache = get_time_series_reader_cache(container)
    # The dict's values are abstractly typed, but `T` fixes which reader comes back.
    # Asserting it lets callers infer the concrete reader type and specialize on it.
    time_series = get_model_time_series(container)
    return get!(
        get_readers(cache),
        (T, stored_name, resolution, interval),
    ) do
        _build_time_series_reader(
            time_series,
            get_system(cache),
            T,
            stored_name,
            resolution,
            interval,
        )
    end::_time_series_reader_type(T)
end

_time_series_reader_type(::Type{T}) where {T <: IS.Forecast} = IS.ForecastReader{T}
_time_series_reader_type(::Type{<:IS.StaticTimeSeries}) = IS.StaticTimeSeriesReader
_time_series_reader_type(::Type{DecisionSeriesType}) = IS.ForecastWindowReader

# Lazy readers return multi-dimensional windows as views, not copies.
_build_time_series_reader(
    ::ModelTimeSeries,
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
_build_time_series_reader(
    ::ModelTimeSeries,
    sys,
    ::Type{<:IS.StaticTimeSeries},
    name,
    resolution,
    _,
) =
    IS.build_static_time_series_reader(
        sys;
        resolution = resolution,
        name = name,
        lazy = true,
    )

function _build_time_series_reader(
    time_series::ModelTimeSeries,
    sys,
    ::Type{DecisionSeriesType},
    name,
    resolution,
    interval,
)
    parameters = get_time_series_parameters(time_series)
    if resolution != parameters.resolution
        throw(
            IS.ConflictingInputsError(
                "Series $name: the model reads windows at resolution " *
                "$(Dates.canonicalize(parameters.resolution)), not " *
                "$(Dates.canonicalize(resolution)).",
            ),
        )
    end
    return IS.build_forecast_window_reader(
        sys;
        parameters = parameters,
        name = name,
        interval = _to_is_interval(interval),
    )
end

"""
The values of the series `name` of `owner` that the model reads from `time`: one value for
each time step of the container. A series with value axes gives one flattened
(column-major) vector for each step. The values can be views of the reader's buffers. They
are valid until the next read of `name`.

Throws `IS.ConflictingInputsError` if a forecast has no window at `time`, or if a static
series does not cover all the time steps. The forecast readers reject a short horizon when
they are built.
"""
function read_model_window!(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
    time::Dates.DateTime = get_initial_time(container),
)
    reader = get_time_series_reader!(
        container,
        get_default_time_series_type(container),
        String(name),
    )
    return _read_checked_window!(
        reader, owner, _stored_name(container, name), time,
        length(get_time_steps(container)))
end

function _read_checked_window!(
    reader::IS.StaticTimeSeriesReader,
    owner,
    name,
    time::Dates.DateTime,
    len::Int,
)
    _check_coverage(
        owner, name, time, len, IS.get_static_time_series_reader_grid(reader))
    return read_time_series_values!(reader, owner, time, len)
end

function _read_checked_window!(
    reader::IS.AbstractForecastReader,
    owner,
    name,
    time::Dates.DateTime,
    len::Int,
)
    _check_window_start(IS.get_forecast_reader_timeline(reader), owner, name, time)
    return read_time_series_values!(reader, owner, time, len)
end

_series_label(owner, name) =
    "Time series \"$name\" of $(nameof(typeof(owner))) \"$(IS.get_name(owner))\""

function _check_coverage(owner, name, time::Dates.DateTime, len::Int, grid)
    available_first = grid.initial_timestamp
    available_last = available_first + (grid.length - 1) * grid.resolution
    required_last = time + (len - 1) * grid.resolution
    if time < available_first || required_last > available_last
        throw(
            IS.ConflictingInputsError(
                "$(_series_label(owner, name)) covers $available_first to " *
                "$available_last, but the model reads $time to $required_last.",
            ),
        )
    end
    return
end

# The IS error for a time off the window grid does not name the series.
function _check_window_start(timeline, owner, name, time::Dates.DateTime)
    first_time = timeline.initial_timestamp
    interval = timeline.interval
    last_window = first_time + (timeline.count - 1) * interval
    # A single-window forecast has a zero interval, so the grid test needs the first window
    # handled on its own.
    starts_window =
        time == first_time || (
            first_time < time <= last_window && iszero(
                Dates.Millisecond(time - first_time) % Dates.Millisecond(interval),
            )
        )
    starts_window && return
    windows = if timeline.count == 1
        "has one window, at $first_time"
    else
        "has windows starting every $(Dates.canonicalize(interval)) from " *
        "$first_time to $last_window"
    end
    throw(
        IS.ConflictingInputsError(
            "$(_series_label(owner, name)) $windows, but the model reads from $time.",
        ),
    )
end

"""
The values of the series of `owner` for `len` steps from `time`, read through `reader`. A
forecast reader keeps the window that it read, so a second read at the same time is free.
Its values can be views, which are valid until the next read of `reader`.
"""
function read_time_series_values!(
    reader::IS.AbstractForecastReader,
    owner::IS.InfrastructureSystemsType,
    time::Dates.DateTime,
    len::Int,
)
    IS.read_forecast_window!(reader, time)
    window = IS.get_forecast_window(reader, IS.get_forecast_entry_index(reader, owner))
    return _window_values(reader, window, len)
end

_window_values(::IS.AbstractForecastReader, window::AbstractVector, len::Int) =
    view(window, 1:len)
_window_values(::IS.AbstractForecastReader, window::AbstractArray, len::Int) =
    collect(_window_steps(window, len))

"""
One window's first `horizon` steps, one per time step. A window's first axis is time; a
series with value axes holds a small array at each step (say, one value per block and
product), given as one vector flattened column-major. Steps are views, so nothing is copied.
"""
_window_steps(window::AbstractVector, horizon::Int) = view(window, 1:horizon)
_window_steps(window::AbstractArray, horizon::Int) =
    (vec(selectdim(window, 1, t)) for t in 1:horizon)

# A supplemental attribute can own a static series.
# Reads the whole reader once per step for each component, so a multi-step static
# read is O(components × steps) reads; an emulator reads one step, which every component
# shares. Keep each step's values for the build if a model ever reads many static steps.
function read_time_series_values!(
    reader::IS.StaticTimeSeriesReader,
    owner::IS.InfrastructureSystemsType,
    initial_time::Dates.DateTime,
    len::Int,
)
    index = IS.get_static_time_series_entry_index(reader, owner)
    resolution = IS.get_static_time_series_reader_grid(reader).resolution
    return map(0:(len - 1)) do step
        IS.read_static_time_series_values!(reader, initial_time + step * resolution)
        return _static_step_value(IS.get_static_time_series_value(reader, index))
    end
end

# A series with value axes holds an array at each step, given flattened as one vector.
_static_step_value(value) = value
_static_step_value(value::AbstractArray) = vec(value)

# True if the row has a type that a model of the given type reads. A decision model reads no
# `DeterministicSingleTimeSeries` row. There is one method for each type, because a generic
# `TimeSeriesMetadata{<:T}` method with `where {T}` does not match these types.
_is_model_type(::Type, ::IS.TimeSeriesMetadata) = false
_is_model_type(
    ::Type{<:IS.SingleTimeSeries},
    ::IS.TimeSeriesMetadata{<:IS.SingleTimeSeries},
) = true
_is_model_type(
    ::Type{<:IS.Deterministic},
    ::IS.TimeSeriesMetadata{<:IS.Deterministic},
) = true
_is_model_type(
    ::Type{DecisionSeriesType},
    ::IS.TimeSeriesMetadata{<:DecisionSeriesType},
) = true

# A `Deterministic` and a `SingleTimeSeries` of one owner are an error for a decision model.
# `rows` are the rows of one owner that have a type and resolution that the model reads.
_is_exclusive(::Type, rows) = true
_is_exclusive(::Type{DecisionSeriesType}, rows) =
    allequal(Base.typename(IS.get_time_series_type(md)).wrapper for md in rows)

function _throw_both_types(md::IS.TimeSeriesMetadata, owner, remedy)
    throw(
        IS.ConflictingInputsError(
            "$(summary(owner)): series $(IS.get_name(md)) has a Deterministic " *
            "forecast and a SingleTimeSeries at resolution " *
            "$(Dates.canonicalize(IS.get_resolution(md))). The two are mutually " *
            "exclusive. $remedy",
        ),
    )
end

_has_model_resolution(_, ::Nothing) = true
_has_model_resolution(md, resolution::Dates.Period) = IS.get_resolution(md) == resolution

_has_model_interval(_, ::Nothing) = true
_has_model_interval(md, interval::Dates.Period) = IS.get_interval(md) == interval

_series_type_label(::Type{T}) where {T} = nameof(T)
_series_type_label(::Type{DecisionSeriesType}) = "Deterministic or SingleTimeSeries"

# The rows of one owner that a model of type `T` reads. `T` is a type parameter: the model
# series type is a value at run time, and a closure that captures a type value is slow.
# `reads(owner)` is asked only for an owner with a problem.
function _readable_rows(
    ::Type{T},
    stored,
    resolution,
    interval::Dates.Millisecond,
    owner,
    remedy,
    reads,
) where {T}
    matched = filter(
        md -> _is_model_type(T, md) && _has_model_resolution(md, resolution),
        stored,
    )
    if !_is_exclusive(T, matched)
        reads(owner) && _throw_both_types(first(matched), owner, remedy)
        return empty!(matched)
    end
    filter!(
        md -> _has_model_interval(
            md, _to_is_interval(IS.get_time_series_type(md), interval)),
        matched,
    )
    return matched
end

# The name of the series that the model reads for `name`.
_stored_name(container::OptimizationContainer, name::AbstractString)::String =
    get(get_time_series_names(get_settings(container)), name, name)

# The rows of the series `name` by owner id, for one owner category. One catalog query for
# each category and name.
function _series_rows(
    container::OptimizationContainer,
    category::IS.InfraStore.OwnerCategory,
    name::String,
)
    cache = get_time_series_reader_cache(container)
    return get!(cache.rows, (category, name)) do
        rows = SeriesRows()
        for md in IS.list_time_series_metadata(
            get_system(cache); owner_category = category, name = name,
        )
            push!(get!(() -> IS.TimeSeriesMetadata[], rows, IS.get_owner_id(md)), md)
        end
        return rows
    end
end

# Records the change count of the time series at the first read of an owner. Rows that the
# cache has before that can be older than the count, so the next refresh reads them again.
function _keep_change_count!(cache::TimeSeriesReaderCache, owner)
    isnothing(cache.manager) || return
    if !isempty(cache.rows)
        cache.checked = false
    end
    cache.manager = IS.get_time_series_manager(owner)
    cache.change_count = IS.get_time_series_change_count(cache.manager)
    return
end

# The remedy for a forecast and a static series of one name, without a model to change.
const _STORE_OTHER_NAME = "Store the actual data under another name."

"""
The metadata rows of the series `name` of `owner` that the model reads: its series type,
resolution and interval. Returns no rows if `owner` has no series of that name. Throws
`IS.ConflictingInputsError` if it has some, but the model reads none of them.
"""
list_model_series_metadata(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::Vector{IS.TimeSeriesMetadata} = _list_model_rows(
    container, owner, name, _STORE_OTHER_NAME, Returns(true))

# `remedy` tells the user how to separate a forecast and a static series of one name. An
# owner with a problem that the model does not read has no rows.
function _list_model_rows(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
    remedy::String,
    reads,
)::Vector{IS.TimeSeriesMetadata}
    stored_name = _stored_name(container, name)
    _keep_change_count!(get_time_series_reader_cache(container), owner)
    rows = _series_rows(container, IS.get_owner_category(owner), stored_name)
    id = IS.get_id(owner)
    haskey(rows, id) || return IS.TimeSeriesMetadata[]
    stored = rows[id]
    ts_type = get_default_time_series_type(container)
    settings = get_settings(container)
    resolution = _to_is_resolution(get_resolution(settings))
    interval = get_interval(settings)
    matched = _readable_rows(ts_type, stored, resolution, interval, owner, remedy, reads)
    isempty(matched) || return matched
    reads(owner) || return matched
    available = [
        (
            nameof(IS.get_time_series_type(md)),
            IS.get_resolution(md),
            IS.get_interval(md),
        ) for md in stored
    ]
    throw(
        IS.ConflictingInputsError(
            "$(summary(owner)): series $stored_name. The model reads " *
            "$(_series_type_label(ts_type)) at resolution=$resolution " *
            "interval=$(_to_is_interval(interval)). Stored " *
            "(type, resolution, interval): $available",
        ),
    )
end

"""
True if the model reads a series `name` of `owner`, false if `owner` has no series of that
name. Throws as [`list_model_series_metadata`](@ref) does.
"""
has_model_series(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::Bool = !isempty(list_model_series_metadata(container, owner, name))

"""
True if the model can read one series `name` of `owner`. Does not throw for a series with a
problem. Use it for a component whose series the model reads only if it can.
"""
function can_read_series(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::Bool
    _is_readable(container, owner, name, "", Returns(false)) || return false
    parameters = get_time_series_parameters(get_model_time_series(container))
    return _can_read_windows(parameters, container, owner, name)
end

_can_read_windows(::IS.StaticTimeSeriesParameters, _, _, _) = true
function _can_read_windows(::IS.ForecastParameters, container, owner, name)
    reader = get_time_series_reader!(container, DecisionSeriesType, String(name))
    return IS.can_read_forecast_owner(reader, owner)
end

"""
Throw if `owner` has a series `name` that the model cannot read, with the series checks of
the model constructor. An owner without the series is accepted.
"""
check_model_series(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
) = _check_series_coverage(container, [owner], name, _STORE_OTHER_NAME)

"""
The metadata of the series `name` of `owner` that the model reads.
"""
function get_model_series_metadata(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::IS.TimeSeriesMetadata
    rows = list_model_series_metadata(container, owner, name)
    if isempty(rows)
        throw(ArgumentError("$(summary(owner)): no series $name that the model reads."))
    end
    return _only_row(rows, owner, name)
end

# A reader cannot select a series by features.
function _only_row(rows, owner, name)
    if length(rows) > 1
        throw(
            ArgumentError(
                "$(summary(owner)): more than one series $name that the model reads. " *
                "The series differ only in features. Store one of them under another " *
                "name.",
            ),
        )
    end
    return only(rows)
end

"""
The name of the series of `key`, which `owner` has. The first key of a name reads the
catalog. The other keys of that name do not.
"""
function get_series_name(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    key::IS.TimeSeriesKey,
)::String
    names = get_time_series_reader_cache(container).series_names
    id = IS.get_association_id(key)
    if !haskey(names, id)
        name = IS.get_name(IS.get_time_series_metadata(owner, key))
        _keep_change_count!(get_time_series_reader_cache(container), owner)
        rows = _series_rows(container, IS.get_owner_category(owner), name)
        for owner_rows in values(rows), md in owner_rows
            names[IS.get_association_id(md)] = name
        end
    end
    return names[id]
end

"""
The largest number of segments of one step of the piecewise step series `name` of `owner`
that the model reads. It reads the metadata only, not the values.
"""
get_max_tranches(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::Int = IS.get_max_segments(get_model_series_metadata(container, owner, name))

"""
All windows of the series `name` of `owner` that the model reads, as (window start, values).
A model without windows gets the stored values as one window. The windows of a static series
are views of one array.

Throws `ArgumentError` if the series has value axes: it must have one value at each step.
"""
function get_model_windows(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
)
    md = get_model_series_metadata(container, owner, name)
    series = IS.get_time_series(owner, IS.get_time_series_key(md))
    parameters = get_time_series_parameters(get_model_time_series(container))
    return _model_windows(parameters, series, owner)
end

function _model_windows(
    ::IS.StaticTimeSeriesParameters,
    series::IS.StaticTimeSeries,
    owner,
)
    values = _one_value_per_step(IS.get_time_series_values(owner, series), owner, series)
    return [(IS.get_initial_timestamp(series), view(values, 1:length(values)))]
end

function _model_windows(
    parameters::IS.ForecastParameters,
    forecast::IS.AbstractDeterministic,
    owner,
)
    steps = div(parameters.horizon, parameters.resolution)
    return map(IS.get_initial_times(forecast)) do start
        values = _one_value_per_step(
            IS.get_time_series_values(owner, forecast; start_time = start),
            owner,
            forecast,
        )
        return (start, view(values, 1:steps))
    end
end

function _model_windows(
    parameters::IS.ForecastParameters,
    series::IS.StaticTimeSeries,
    owner,
)
    values = _one_value_per_step(IS.get_time_series_values(owner, series), owner, series)
    steps = div(parameters.horizon, parameters.resolution)
    offset = IS.get_window_row_offset(
        parameters, IS.get_initial_timestamp(series), length(values))
    starts = IS.get_initial_times(
        parameters.initial_timestamp,
        parameters.count,
        parameters.interval,
    )
    return map(starts) do start
        row = offset + IS.get_window_start_row(parameters, start)
        return (start, view(values, row:(row + steps - 1)))
    end
end

_one_value_per_step(values::AbstractVector, owner, series) = values
function _one_value_per_step(::AbstractArray, owner, series)
    throw(
        ArgumentError(
            "$(_series_label(owner, IS.get_name(series))) has more than one value at " *
            "each step. `get_model_windows` reads one value at each step.",
        ),
    )
end

"""
The value of the series `name` of `owner` one step before the initial time of the model, or
`default` if the series has no value at that step. A forecast gives the value of the latest
window that starts at or before that step. `owner` must have the series.

Throws `IS.ConflictingInputsError` if the windows of a forecast do not start a whole number
of steps apart.
"""
function get_value_before_window(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
    default::Float64,
)::Float64
    settings = get_settings(container)
    time = get_initial_time(settings) - get_resolution(settings)
    md = get_model_series_metadata(container, owner, name)
    stored_name = IS.get_name(md)
    _check_window_interval(md, owner, stored_name)
    _has_value_at(md, time) || return default
    return _value_at(md, owner, stored_name, time)
end

_check_window_interval(::IS.TimeSeriesMetadata, owner, name) = nothing

# The step before a window is a sample of the previous window only if the windows start a
# whole number of steps apart.
function _check_window_interval(
    metadata::IS.TimeSeriesMetadata{<:IS.Forecast},
    owner,
    name,
)
    interval = Dates.Millisecond(IS.get_interval(metadata))
    resolution = Dates.Millisecond(IS.get_resolution(metadata))
    if IS.get_count(metadata) > 1 && !iszero(interval % resolution)
        throw(
            IS.ConflictingInputsError(
                "$(_series_label(owner, name)) has windows starting every " *
                "$(Dates.canonicalize(interval)) at a resolution of " *
                "$(Dates.canonicalize(resolution)). The interval must be a whole number " *
                "of resolution steps, so that the step before each window is a sample " *
                "of the previous one.",
            ),
        )
    end
    return
end

# The last timestamp of a single time series.
_last_timestamp(metadata::IS.TimeSeriesMetadata{<:IS.SingleTimeSeries}) =
    IS.get_initial_timestamp(metadata) +
    (IS.get_length(metadata) - 1) * IS.get_resolution(metadata)

_has_value_at(
    metadata::IS.TimeSeriesMetadata{<:IS.SingleTimeSeries},
    time::Dates.DateTime,
) = IS.get_initial_timestamp(metadata) <= time <= _last_timestamp(metadata)

function _value_at(
    metadata::IS.TimeSeriesMetadata{<:IS.SingleTimeSeries},
    owner,
    name::String,
    time::Dates.DateTime,
)
    values = IS.get_time_series_values(
        IS.SingleTimeSeries,
        owner,
        name;
        start_time = time,
        len = 1,
        resolution = IS.get_resolution(metadata),
    )
    return Float64(only(values))
end

# A forecast is read from the latest window that starts at or before `time`, which is the
# window of the previous step of a rolling simulation. Returns that window's start and the
# position of `time` in it, counted from 0.
function _forecast_window_position(
    metadata::IS.TimeSeriesMetadata{<:IS.Forecast},
    time::Dates.DateTime,
)
    first_time = IS.get_initial_timestamp(metadata)
    resolution = Dates.Millisecond(IS.get_resolution(metadata))
    interval = Dates.Millisecond(IS.get_interval(metadata))
    count = IS.get_count(metadata)
    elapsed = Dates.Millisecond(time - first_time)
    # A single-window forecast has a zero interval, so its only window is the first.
    k = 0
    if count > 1
        k = min(count - 1, fld(Dates.value(elapsed), Dates.value(interval)))
    end
    start = first_time + k * interval
    offset = Dates.value(Dates.Millisecond(time - start)) ÷ Dates.value(resolution)
    return start, offset
end

function _has_value_at(metadata::IS.TimeSeriesMetadata{<:IS.Forecast}, time::Dates.DateTime)
    time < IS.get_initial_timestamp(metadata) && return false
    _, offset = _forecast_window_position(metadata, time)
    resolution = Dates.Millisecond(IS.get_resolution(metadata))
    steps =
        Dates.value(Dates.Millisecond(IS.get_horizon(metadata))) ÷ Dates.value(resolution)
    return offset < steps
end

function _value_at(
    metadata::IS.TimeSeriesMetadata{<:IS.Forecast},
    owner,
    name::String,
    time::Dates.DateTime,
)
    start, offset = _forecast_window_position(metadata, time)
    values = IS.get_time_series_values(
        IS.get_time_series_type(metadata),
        owner,
        name;
        start_time = start,
        len = offset + 1,
        resolution = IS.get_resolution(metadata),
        interval = IS.get_interval(metadata),
    )
    return Float64(last(values))
end

"""
The ids of the components of `sys` that have a series `name` of any type. For a scan that has
no container. One catalog query.
"""
function get_series_owner_ids(
    sys::IS.InfrastructureSystemsContainer,
    name::AbstractString,
)::Set{Int}
    rows = IS.list_time_series_metadata(
        sys;
        owner_category = IS.get_owner_category(IS.InfrastructureSystemsComponent),
        name = String(name),
    )
    return Set{Int}(IS.get_owner_id(md) for md in rows)
end

"""
The ids of the components that have a series `name` of any type. A name in the
`time_series_names` of the settings gives the owners of the series that it maps to. One
catalog query serves all reads of the name.
"""
function get_series_owner_ids(
    container::OptimizationContainer,
    name::AbstractString,
)::Set{Int}
    rows = _series_rows(
        container,
        IS.get_owner_category(IS.InfrastructureSystemsComponent),
        _stored_name(container, name),
    )
    return Set{Int}(keys(rows))
end

"""
    get_series_owners(container, name)
    get_series_owners(sys, name)

The components that have a series `name` of any type, in the order of their ids. With a
container, a name in the `time_series_names` of the settings gives the owners of the series
that it maps to, and one catalog query serves all reads of the name. A System needs a method
for `IS.get_component(sys, id)`.
"""
function get_series_owners(container::OptimizationContainer, name::AbstractString)
    cache = get_time_series_reader_cache(container)
    owners = _components_by_id(get_system(cache), get_series_owner_ids(container, name))
    isempty(owners) || _keep_change_count!(cache, first(owners))
    return owners
end

get_series_owners(sys::IS.InfrastructureSystemsContainer, name::AbstractString) =
    _components_by_id(sys, get_series_owner_ids(sys, name))

_components_by_id(sys, ids) = IS.InfrastructureSystemsComponent[
    IS.get_component(sys, id) for id in sort!(collect(ids))
]

"""
The parameter row key of the series of the metadata row `md`. Two series have one key only
if they give the same values at each step that the model reads.
"""
get_model_series_key(::OptimizationContainer, md::IS.TimeSeriesMetadata) =
    IS.get_data_hash(md)

# The hash of a static array does not include the start of the series.
function get_model_series_key(
    container::OptimizationContainer,
    md::IS.TimeSeriesMetadata{<:IS.StaticTimeSeries},
)
    start = IS.get_initial_timestamp(md)
    key = IS.get_data_hash(md)
    start == get_time_series_start(container) && return key
    return key * "@" * string(start)
end

"""
The first time that the model can read from its time series.
"""
get_time_series_start(container::OptimizationContainer) =
    _grid_start(container, get_time_series_parameters(get_model_time_series(container)))
_grid_start(_, parameters::IS.ForecastParameters) = parameters.initial_timestamp
# A model without windows reads from its initial time.
_grid_start(container, ::IS.StaticTimeSeriesParameters) = get_initial_time(container)

"""
    fixed_series(template, sys)

The series that a model reads by a name that no `DeviceModel` or `ServiceModel` gives, as a
tuple of [`FixedSeries`](@ref). The model checks these series in its constructor.

Extension point: a downstream package adds a method for its template type. A template
without fixed names needs no method. The method must not call IOM build functions.
"""
fixed_series(::AbstractProblemTemplate, ::IS.InfrastructureSystemsContainer) = ()

"""
    FixedSeries(name, reads; check = Returns(nothing), mappable = true)

A series that a model reads by the fixed name `name`, see [`fixed_series`](@ref).
`reads(owner)` is true if the model reads the series of `owner`; it must not throw.
`check(owner, stored_name)` throws for an owner that must not have the series. The setting
`time_series_names` of the model gives `stored_name`. It cannot change the name if
`mappable` is false.
"""
struct FixedSeries{R, C}
    name::String
    reads::R
    check::C
    mappable::Bool
end
FixedSeries(name, reads; check = Returns(nothing), mappable = true) =
    FixedSeries(name, reads, check, mappable)

function _fixed_remedy(series::FixedSeries)
    series.mappable || return "Remove one of the two."
    return "Store the actual data under another name and set the model keyword " *
           "`time_series_names = Dict(\"$(series.name)\" => \"<that name>\")`."
end

function _check_series_map(names::Dict{String, String}, series)
    valid = String[fixed.name for fixed in series if fixed.mappable]
    unread = sort!(filter(!in(valid), collect(keys(names))))
    if !isempty(unread)
        throw(
            IS.ConflictingInputsError(
                "time_series_names has the keys $unread, which the model does not read. " *
                "The valid keys are $valid.",
            ),
        )
    end
    return
end

function _check_fixed_series(container::OptimizationContainer, series)
    names = get_time_series_names(get_settings(container))
    _check_series_map(names, series)
    for fixed in series
        name = fixed.name
        owners = get_series_owners(container, name)
        stored_name = _stored_name(container, name)
        foreach(owner -> fixed.check(owner, stored_name), owners)
        if haskey(names, name)
            _check_mapped_owners(container, name, names[name], owners, fixed.reads)
        end
        filter!(fixed.reads, owners)
        _check_series_coverage(container, owners, name, _fixed_remedy(fixed))
    end
    return
end

# A wrong name in the map, or a component without the mapped name, would give a model without
# the data, with no error.
function _check_mapped_owners(container, name, mapped_name, owners, reads)
    if isempty(owners)
        throw(
            IS.ConflictingInputsError(
                "time_series_names maps \"$name\" to \"$mapped_name\", but no " *
                "component has a series \"$mapped_name\".",
            ),
        )
    end
    category = IS.get_owner_category(IS.InfrastructureSystemsComponent)
    unmapped = setdiff(
        keys(_series_rows(container, category, name)),
        keys(_series_rows(container, category, mapped_name)),
    )
    sys = get_system(get_time_series_reader_cache(container))
    lost = filter!(reads, _components_by_id(sys, unmapped))
    isempty(lost) && return
    throw(
        IS.ConflictingInputsError(
            "time_series_names maps \"$name\" to \"$mapped_name\". These components have " *
            "a series \"$name\" and no series \"$mapped_name\", so the model would not " *
            "read their data: $(join(summary.(lost), ", ")). Add the series " *
            "\"$mapped_name\" to them, or remove the series \"$name\".",
        ),
    )
end

_model_label(::DeviceModel) = "DeviceModel"
_model_label(::ServiceModel) = "ServiceModel"

# The map is for the fixed names only. A model reads its own names as they are.
function _check_unmapped_name(names::Dict{String, String}, component_model, name)
    haskey(names, name) || return
    throw(
        IS.ConflictingInputsError(
            "time_series_names has the key \"$name\", which the " *
            "$(_model_label(component_model)) of " *
            "$(nameof(get_component_type(component_model))) also reads. Set the name in " *
            "the `time_series_names` of that $(_model_label(component_model)).",
        ),
    )
end

"""
    reads_series(template, P, component, component_model)

True if the model reads the series of `component` for the parameter type `P`, which
`component_model` names. The default is `true`.

IOM calls this function only for a component whose series the model cannot read, before it
throws. A method that returns `false` accepts the component. The build must then not read
the series of that component.

Extension point: a downstream package adds methods for its template type.
"""
reads_series(
    ::AbstractProblemTemplate,
    ::Type{<:ParameterType},
    ::IS.InfrastructureSystemsType,
    component_model,
) = true

# The model must be able to read each series that its template names, for each component.
# A model with windows also checks that the series covers them.
function _check_template_coverage(model::AbstractOptimizationModel)
    template = get_template(model)
    sys = get_system(model)
    container = get_optimization_container(model)
    mapped_names = get_time_series_names(get_settings(container))
    for models in (
            get_device_models(template),
            get_branch_models(template),
            get_service_models(template),
        ), component_model in values(models)
        series_names = get_time_series_names(component_model)
        isempty(series_names) && continue
        components = get_available_components(component_model, sys)
        # In name order, so that two bad series give the same error in each session.
        for (P, name) in sort!(collect(series_names); by = last)
            _check_unmapped_name(mapped_names, component_model, name)
            _check_series_coverage(
                container,
                components,
                name,
                "Store the actual data under another name and set `time_series_names` in " *
                "the DeviceModel or ServiceModel.",
                owner -> reads_series(template, P, owner, component_model),
            )
        end
    end
    _check_fixed_series(container, fixed_series(template, sys))
    get_time_series_reader_cache(container).checked = true
    return
end

# True if the model can read one series `name` of `owner`. Throws if it cannot and reads it.
function _is_readable(container, owner, name, remedy, reads)
    rows = _list_model_rows(container, owner, name, remedy, reads)
    isempty(rows) && return false
    length(rows) > 1 && !reads(owner) && return false
    _only_row(rows, owner, name)
    return true
end

# Throws if the model reads the series `name` of one of `owners` and cannot. An owner without
# the series is accepted. `reads(owner)` is asked only for an owner with a problem.
function _check_series_coverage(
    container::OptimizationContainer,
    owners,
    name::AbstractString,
    remedy::String,
    reads = Returns(true),
)
    isempty(owners) && return
    readable = collect(
        Iterators.filter(
            owner -> _is_readable(container, owner, name, remedy, reads),
            owners,
        ),
    )
    parameters = get_time_series_parameters(get_model_time_series(container))
    _check_windows(parameters, container, readable, name, reads)
    return
end

# A model without windows has no window to cover.
_check_windows(::IS.StaticTimeSeriesParameters, _, _, _, _) = nothing

# If no owner has the series, this function builds no reader, so that the data of other
# components cannot stop the model. The reader that it builds is the reader of the build.
function _check_windows(::IS.ForecastParameters, container, owners, name, reads)
    isempty(owners) && return
    reader = get_time_series_reader!(container, DecisionSeriesType, String(name))
    for owner in owners
        IS.can_read_forecast_owner(reader, owner) && continue
        reads(owner) && IS.check_forecast_owner(reader, owner)
    end
    return
end

# True if the checks passed and the time series did not change after the first read of the
# cache. A reader of a name without rows has no change count, so it is not current.
function _is_current(cache::TimeSeriesReaderCache)
    cache.checked || return false
    names = Set(last(key) for key in keys(cache.rows))
    all(key -> key[2] in names, keys(cache.readers)) || return false
    isempty(cache.rows) && return true
    isnothing(cache.manager) && return false
    return IS.get_time_series_change_count(cache.manager) == cache.change_count
end

"""
Make the time series that `model` read agree with its System. Call it at the start of a
build, before any read. If the time series changed after the model read them (an add, a
removal or a new owner id), or the last checks did not pass, this function empties the time
series cache and does the series checks of the constructor again. It does not resolve the
window grid again: the model keeps the settings that the constructor resolved. A copy of a
model has no System until this function or `build!` gives it one.

Throws `IS.ConflictingInputsError` if the model cannot read a series that it needs with
those settings.
"""
function refresh_time_series!(model::AbstractOptimizationModel)
    container = get_optimization_container(model)
    cache = get_time_series_reader_cache(container)
    _is_current(cache) && return
    empty!(cache)
    # A copy of a model has a cache with no system.
    set_system!(cache, get_system(model))
    _check_template_coverage(model)
    return
end
