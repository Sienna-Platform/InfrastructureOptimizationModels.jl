"""
The model's reader over every `T` series named `name` at the model resolution, built on
first use. A forecast reader serves a [`DecisionModel`](@ref) window at each step and is
narrowed to the model's interval when one is set; a static reader serves an
[`EmulationModel`](@ref) value. `empty_time_series_cache!` drops the readers and the catalog
rows.
"""
function get_time_series_reader!(
    model::AbstractOptimizationModel,
    ::Type{T},
    name::String,
) where {T <: IS.TimeSeriesData}
    return get_time_series_reader!(get_optimization_container(model), T, name)
end

"""
The container's reader over every `T` series named `name`, built on first use. `name` is the
stored name: the reader does not apply `time_series_names`. The resolution and the interval
are those of the model settings.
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
    cache = get_time_series_reader_cache(container)
    # The dict's values are abstractly typed, but `T` fixes which reader comes back.
    # Asserting it lets callers infer the concrete reader type and specialize on it.
    time_series = get_model_time_series(container)
    return get!(
        get_readers(cache),
        (T, name, resolution, interval),
    ) do
        _build_time_series_reader(
            time_series,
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
The values of a series that the model reads from `time`: one value for each time step of the
container. A series with value axes gives one flattened (column-major) vector for each step.
The values can be views of the reader's buffers. They are valid until the next read of the
series name.

Throws `IS.ConflictingInputsError` if a forecast has no window at `time`, or if a static
series does not cover all the time steps. The forecast readers reject a short horizon when
they are built.
"""
function read_model_window!(
    container::OptimizationContainer,
    series::ModelSeries,
    time::Dates.DateTime = get_initial_time(container),
)
    name = IS.get_name(series.metadata)
    reader = get_time_series_reader!(
        container, get_default_time_series_type(container), name)
    return _read_checked_window!(
        reader, series.owner, name, time, length(get_time_steps(container)))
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

_has_model_resolution(_, ::Nothing) = true
_has_model_resolution(md, resolution::Dates.Period) = IS.get_resolution(md) == resolution

_has_model_interval(_, ::Nothing) = true
_has_model_interval(md, interval::Dates.Period) = IS.get_interval(md) == interval

_series_type_label(::Type{T}) where {T} = nameof(T)
_series_type_label(::Type{DecisionSeriesType}) = "Deterministic or SingleTimeSeries"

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

# Adds the series `stored_name` of `owner` to `found`, if it has one. `T` is the series type
# of the model.
function _push_owner_series!(
    found,
    ::Type{T},
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    stored_name::String,
) where {T}
    rows = _series_rows(container, IS.get_owner_category(owner), stored_name)
    id = IS.get_id(owner)
    haskey(rows, id) || return
    md = _select_model_row(T, get_settings(container), owner, stored_name, rows[id])
    push!(found, eltype(found)(owner, md))
    return
end

# The one row that the model reads, of the `rows` that `owner` has for one name. `T` is a
# type parameter because a closure that captures a type value is slow.
function _select_model_row(
    ::Type{T},
    settings::Settings,
    owner,
    stored_name::String,
    rows,
)::IS.TimeSeriesMetadata where {T}
    resolution = _to_is_resolution(get_resolution(settings))
    interval = get_interval(settings)
    matched = filter(
        md -> _is_model_type(T, md) && _has_model_resolution(md, resolution),
        rows,
    )
    _check_exclusive(T, matched, owner, stored_name)
    filter!(
        md -> _has_model_interval(
            md, _to_is_interval(IS.get_time_series_type(md), interval)),
        matched,
    )
    _check_one_row(T, settings, matched, rows, owner, stored_name)
    return only(matched)
end

function _check_exclusive(::Type{T}, matched, owner, stored_name::String) where {T}
    _is_exclusive(T, matched) && return
    throw(
        IS.ConflictingInputsError(
            "$(summary(owner)): series $stored_name has a Deterministic forecast and " *
            "a SingleTimeSeries at resolution " *
            "$(Dates.canonicalize(IS.get_resolution(first(matched)))). The two are " *
            "mutually exclusive. Store the actual data under another name and set " *
            "`time_series_names` of the DeviceModel, the ServiceModel or the model.",
        ),
    )
end

function _check_one_row(
    ::Type{T},
    settings::Settings,
    matched,
    rows,
    owner,
    stored_name::String,
) where {T}
    if isempty(matched)
        resolution = _to_is_resolution(get_resolution(settings))
        interval = _to_is_interval(get_interval(settings))
        available = [
            (
                nameof(IS.get_time_series_type(md)),
                IS.get_resolution(md),
                IS.get_interval(md),
            ) for md in rows
        ]
        throw(
            IS.ConflictingInputsError(
                "$(summary(owner)): series $stored_name. The model reads " *
                "$(_series_type_label(T)) at resolution=$resolution " *
                "interval=$interval. Stored " *
                "(type, resolution, interval): $available",
            ),
        )
    end
    # A reader cannot select a series by features.
    if length(matched) > 1
        throw(
            ArgumentError(
                "$(summary(owner)): more than one series $stored_name that the model " *
                "reads. The series differ only in features. Store one of them under " *
                "another name.",
            ),
        )
    end
    return
end

"""
    find_series(container, owners, name)

The series `name` that the model reads of each owner, in the order of `owners`. An owner
without the series is left out. A name in the `time_series_names` of the settings finds the
series that it maps to.

Throws as [`find_stored_series`](@ref) does, and `IS.ConflictingInputsError` if the name is
mapped and an owner has a series `name` but no series of the mapped name.
"""
function find_series(
    container::OptimizationContainer,
    owners::AbstractVector{O},
    name::AbstractString,
)::Vector{ModelSeries{O}} where {O <: IS.InfrastructureSystemsType}
    stored_name = _stored_name(container, name)
    found = find_stored_series(container, owners, stored_name)
    _check_no_lost_data(container, owners, name, stored_name, found)
    return found
end

# An owner with only the default name of a mapped series would lose its data with no error.
function _check_no_lost_data(
    container::OptimizationContainer,
    owners,
    name,
    stored_name,
    found,
)
    is_mapped = haskey(get_time_series_names(get_settings(container)), name)
    (is_mapped && !isempty(owners)) || return
    rows = _series_rows(container, IS.get_owner_category(first(owners)), String(name))
    found_ids = Set(IS.get_id(series.owner) for series in found)
    lost = filter(
        o -> haskey(rows, IS.get_id(o)) && !(IS.get_id(o) in found_ids), owners)
    isempty(lost) && return
    throw(
        IS.ConflictingInputsError(
            "time_series_names maps \"$name\" to \"$stored_name\". These components have " *
            "a series \"$name\" and no series \"$stored_name\", so the model would not " *
            "read their data: $(join(summary.(lost), ", ")). Add the series " *
            "\"$stored_name\" to them, or remove the series \"$name\".",
        ),
    )
end

"""
    find_stored_series(container, owners, stored_name)

The same as [`find_series`](@ref) for the name in the store: it does not apply
`time_series_names`.

Throws `IS.ConflictingInputsError` for a series of a type, resolution or interval that the
model does not read, and `ArgumentError` for two series that differ only in features. It
reads no values: a series that does not cover the windows of the model throws when it is
read.
"""
function find_stored_series(
    container::OptimizationContainer,
    owners::AbstractVector{O},
    stored_name::AbstractString,
)::Vector{ModelSeries{O}} where {O <: IS.InfrastructureSystemsType}
    found = ModelSeries{O}[]
    T = get_default_time_series_type(container)
    for owner in owners
        _push_owner_series!(found, T, container, owner, String(stored_name))
    end
    return found
end

"""
    find_series_by_key(container, owners, keys)

The series of the key `keys[i]` of `owners[i]`, such as the key that a cost holds. The name
comes from the store, so `time_series_names` does not apply. Throws as
[`find_stored_series`](@ref) does.
"""
function find_series_by_key(
    container::OptimizationContainer,
    owners::AbstractVector{O},
    keys::AbstractVector{<:IS.TimeSeriesKey},
)::Vector{ModelSeries{O}} where {O <: IS.InfrastructureSystemsType}
    IS.@assert_op length(owners) == length(keys)
    found = ModelSeries{O}[]
    T = get_default_time_series_type(container)
    for (owner, key) in zip(owners, keys)
        _push_owner_series!(found, T, container, owner, _series_name(container, owner, key))
    end
    return found
end

# The name of the series of `key`, which `owner` has. The first key of a name reads the
# catalog. The other keys of that name do not.
function _series_name(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    key::IS.TimeSeriesKey,
)::String
    names = get_time_series_reader_cache(container).series_names
    id = IS.get_association_id(key)
    if !haskey(names, id)
        name = IS.get_name(IS.get_time_series_metadata(owner, key))
        rows = _series_rows(container, IS.get_owner_category(owner), name)
        for owner_rows in values(rows), md in owner_rows
            names[IS.get_association_id(md)] = name
        end
    end
    return names[id]
end

"""
    require_series(container, owners, name)

The same as [`find_series`](@ref), but each owner must have the series. Throws
`ArgumentError` that names the owners without it.
"""
function require_series(
    container::OptimizationContainer,
    owners::AbstractVector{O},
    name::AbstractString,
)::Vector{ModelSeries{O}} where {O <: IS.InfrastructureSystemsType}
    found = find_series(container, owners, name)
    if length(found) < length(owners)
        found_ids = Set(IS.get_id(series.owner) for series in found)
        missing_owners = filter(owner -> !(IS.get_id(owner) in found_ids), owners)
        throw(
            ArgumentError(
                "$(join(summary.(missing_owners), ", ")): no series $name that the " *
                "model reads.",
            ),
        )
    end
    return found
end

"""
The largest number of segments of one step of a piecewise step series. It reads the
metadata only, not the values.
"""
get_max_tranches(series::ModelSeries)::Int = IS.get_max_segments(series.metadata)

"""
    get_model_windows(container, series::ModelSeries)

All windows of a series that the model reads, as (window start, values).
A model without windows gets the stored values as one window. The windows of a static series
are views of one array.

Throws `ArgumentError` if the series has value axes: it must have one value at each step.
Throws `IS.ConflictingInputsError` if a static series does not cover the windows.
"""
function get_model_windows(container::OptimizationContainer, series::ModelSeries)
    data = IS.get_time_series(series.owner, IS.get_time_series_key(series.metadata))
    parameters = get_time_series_parameters(get_model_time_series(container))
    return _model_windows(parameters, data, series.owner)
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
    if offset < 0
        throw(
            IS.ConflictingInputsError(
                "$(_series_label(owner, IS.get_name(series))) does not cover the " *
                "windows of the model.",
            ),
        )
    end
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
    get_value_before_window(container, series::ModelSeries, default)

The value of a series one step before the initial time of the model, or `default` if the
series has no value at that step. A forecast gives the value of the latest window that starts
at or before that step.

Throws `IS.ConflictingInputsError` if the windows of a forecast do not start a whole number
of steps apart.
"""
function get_value_before_window(
    container::OptimizationContainer,
    series::ModelSeries,
    default::Float64,
)::Float64
    settings = get_settings(container)
    time = get_initial_time(settings) - get_resolution(settings)
    owner, md = series.owner, series.metadata
    _check_window_interval(md, owner)
    _has_value_at(md, time) || return default
    return _value_at(md, owner, time)
end

_check_window_interval(::IS.TimeSeriesMetadata, owner) = nothing

# The step before a window is a sample of the previous window only if the windows start a
# whole number of steps apart.
function _check_window_interval(
    metadata::IS.TimeSeriesMetadata{<:IS.Forecast},
    owner,
)
    interval = Dates.Millisecond(IS.get_interval(metadata))
    resolution = Dates.Millisecond(IS.get_resolution(metadata))
    if IS.get_count(metadata) > 1 && !iszero(interval % resolution)
        throw(
            IS.ConflictingInputsError(
                "$(_series_label(owner, IS.get_name(metadata))) has windows starting every " *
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
    time::Dates.DateTime,
)
    values = IS.get_time_series_values(
        IS.SingleTimeSeries,
        owner,
        IS.get_name(metadata);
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
    time::Dates.DateTime,
)
    start, offset = _forecast_window_position(metadata, time)
    values = IS.get_time_series_values(
        IS.get_time_series_type(metadata),
        owner,
        IS.get_name(metadata);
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
    get_series_owners(container, name)

The components that have a series `name` of any type, in the order of their ids. A name in
the `time_series_names` of the settings gives the owners of the series that it maps to. One
catalog query serves all reads of the name. A System needs a method for
`IS.get_component(sys, id)`.
"""
function get_series_owners(container::OptimizationContainer, name::AbstractString)
    sys = get_system(get_time_series_reader_cache(container))
    rows = _series_rows(
        container,
        IS.get_owner_category(IS.InfrastructureSystemsComponent),
        _stored_name(container, name),
    )
    return IS.InfrastructureSystemsComponent[
        IS.get_component(sys, id) for id in sort!(collect(keys(rows)))
    ]
end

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
    get_mappable_series_names(template)

The series names that a build of `template` reads and that no `DeviceModel` or
`ServiceModel` gives. Only these names can be keys of the `time_series_names` of a model.

Extension point: a downstream package adds a method for its template type. The default is
`()`.
"""
get_mappable_series_names(::AbstractProblemTemplate) = ()

_model_label(::DeviceModel) = "DeviceModel"
_model_label(::ServiceModel) = "ServiceModel"

# `names` is the map of the model. `find_series` would also apply it to the names of a
# component model, so such a key is an error.
function _check_time_series_names(
    template::AbstractProblemTemplate,
    names::Dict{String, String},
)
    for models in (
            get_device_models(template),
            get_branch_models(template),
            get_service_models(template),
        ), component_model in values(models)
        # In name order, so that two bad keys give the same error in each session.
        for name in sort!(collect(values(get_time_series_names(component_model))))
            haskey(names, name) || continue
            throw(
                IS.ConflictingInputsError(
                    "time_series_names has the key \"$name\", which the " *
                    "$(_model_label(component_model)) of " *
                    "$(nameof(get_component_type(component_model))) also reads. Set the " *
                    "name in the `time_series_names` of that " *
                    "$(_model_label(component_model)).",
                ),
            )
        end
    end
    valid = collect(String, get_mappable_series_names(template))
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

"""
Prepare the time series reads of a build of `model`. Call it at the start of a build, before
any read. It empties the time series cache, so the build reads the data that the System has
now, and it gives the cache the System of `model`. A copy of a model has no System until this
function or `build!` gives it one. It does not resolve the window grid again: the model keeps
the settings that the constructor resolved.

Throws `IS.ConflictingInputsError` if `time_series_names` maps a name to a series that no
component has.
"""
function refresh_time_series!(model::AbstractOptimizationModel)
    container = get_optimization_container(model)
    cache = get_time_series_reader_cache(container)
    empty!(cache)
    set_system!(cache, get_system(model))
    _check_mapped_series_exist(container)
    return
end

function _check_mapped_series_exist(container::OptimizationContainer)
    names = get_time_series_names(get_settings(container))
    # In name order, so that two bad names give the same error in each session.
    for (name, mapped_name) in sort!(collect(names); by = first)
        isempty(get_series_owners(container, name)) || continue
        throw(
            IS.ConflictingInputsError(
                "time_series_names maps \"$name\" to \"$mapped_name\", but no " *
                "component has a series \"$mapped_name\".",
            ),
        )
    end
    return
end
