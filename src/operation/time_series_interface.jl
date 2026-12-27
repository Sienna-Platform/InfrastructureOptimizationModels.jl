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
        reader, owner, name, time, length(get_time_steps(container)))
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
# A member forecast's window is (time, member): one row of members per step.
_window_values(
    ::IS.ForecastReader{<:Union{IS.Probabilistic, IS.Scenarios}},
    window::AbstractMatrix,
    len::Int,
) = view(window, 1:len, :)

"""
One window's first `horizon` steps, one per time step. A window's first axis is time; a
series with value axes holds a small array at each step (say, one value per block and
product), given as one vector flattened column-major. Steps are views, so nothing is copied.
"""
_window_steps(window::AbstractVector, horizon::Int) = view(window, 1:horizon)
_window_steps(window::AbstractArray, horizon::Int) =
    (vec(selectdim(window, 1, t)) for t in 1:horizon)

# A supplemental attribute can own a static series.
# ponytail: reads the whole reader once per step for each component, so a multi-step static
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
_check_exclusive(::Type, rows, owner) = nothing
function _check_exclusive(::Type{DecisionSeriesType}, rows, owner)
    if !allequal(Base.typename(IS.get_time_series_type(md)).wrapper for md in rows)
        md = first(rows)
        throw(
            IS.ConflictingInputsError(
                "$(summary(owner)): series $(IS.get_name(md)) has a Deterministic " *
                "forecast and a SingleTimeSeries at resolution " *
                "$(Dates.canonicalize(IS.get_resolution(md))). The two are mutually " *
                "exclusive: store the actual data under another name and set " *
                "`time_series_names` in the DeviceModel or ServiceModel.",
            ),
        )
    end
    return
end

_has_model_resolution(_, ::Nothing) = true
_has_model_resolution(md, resolution::Dates.Period) = IS.get_resolution(md) == resolution

_has_model_interval(_, ::Nothing) = true
_has_model_interval(md, interval::Dates.Period) = IS.get_interval(md) == interval

_series_type_label(::Type{T}) where {T} = nameof(T)
_series_type_label(::Type{DecisionSeriesType}) = "Deterministic or SingleTimeSeries"

# The rows of one owner that a model of type `T` reads. `T` is a type parameter: the model
# series type is a value at run time, and a closure that captures a type value is slow.
function _readable_rows(
    ::Type{T},
    stored,
    resolution,
    interval::Dates.Millisecond,
    owner,
) where {T}
    matched = filter(
        md -> _is_model_type(T, md) && _has_model_resolution(md, resolution),
        stored,
    )
    _check_exclusive(T, matched, owner)
    filter!(
        md -> _has_model_interval(
            md, _to_is_interval(IS.get_time_series_type(md), interval)),
        matched,
    )
    return matched
end

# The rows of the series `name` by owner id, for the owner category of `owner`. One catalog
# query for each category and name.
function _series_rows(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::String,
)
    cache = get_time_series_reader_cache(container)
    category = IS.get_owner_category(owner)
    return get!(cache.rows, (category, name)) do
        if isempty(cache.rows)
            cache.manager = IS.get_time_series_manager(owner)
            cache.change_count = IS.get_time_series_change_count(cache.manager)
        end
        rows = SeriesRows()
        for md in IS.list_time_series_metadata(
            get_system(cache); owner_category = category, name = name,
        )
            push!(get!(() -> IS.TimeSeriesMetadata[], rows, IS.get_owner_id(md)), md)
        end
        return rows
    end
end

"""
The metadata rows of the series `name` of `owner` that the model reads: its series type,
resolution and interval. Returns no rows if `owner` has no series of that name. Throws
`IS.ConflictingInputsError` if it has some, but the model reads none of them.
"""
function list_model_series_metadata(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsType,
    name::AbstractString,
)::Vector{IS.TimeSeriesMetadata}
    rows = _series_rows(container, owner, String(name))
    id = IS.get_id(owner)
    haskey(rows, id) || return IS.TimeSeriesMetadata[]
    stored = rows[id]
    ts_type = get_default_time_series_type(container)
    settings = get_settings(container)
    resolution = _to_is_resolution(get_resolution(settings))
    interval = get_interval(settings)
    matched = _readable_rows(ts_type, stored, resolution, interval, owner)
    isempty(matched) || return matched
    available = [
        (
            nameof(IS.get_time_series_type(md)),
            IS.get_resolution(md),
            IS.get_interval(md),
        ) for md in stored
    ]
    throw(
        IS.ConflictingInputsError(
            "$(summary(owner)): series $name. The model reads " *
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
    md = first(rows)
    for other in rows
        if IS.get_data_hash(other) != IS.get_data_hash(md) ||
           IS.get_initial_timestamp(other) != IS.get_initial_timestamp(md)
            throw(
                ArgumentError(
                    "$(summary(owner)): more than one series $name that the model reads. " *
                    "The series differ only in features. Store one of them under " *
                    "another name.",
                ),
            )
        end
    end
    return md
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
        rows = _series_rows(container, owner, name)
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
    _check_window_interval(md, owner, name)
    _has_value_at(md, time) || return default
    return _value_at(md, owner, String(name), time)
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

# Every component that reads a series that the template names must cover the model windows.
# A series that the model does not read is not checked. A model without windows has no check.
_check_template_coverage(
    ::AbstractOptimizationModel,
    ::ModelTimeSeries{<:Any, IS.StaticTimeSeriesParameters},
) = nothing

function _check_template_coverage(
    model::AbstractOptimizationModel,
    ::ModelTimeSeries{<:Any, IS.ForecastParameters},
)
    template = get_template(model)
    sys = get_system(model)
    container = get_optimization_container(model)
    set_system!(get_time_series_reader_cache(container), sys)
    # The models that share a name share its catalog query.
    owners_by_name = Dict{String, Vector{IS.InfrastructureSystemsComponent}}()
    for models in (
            get_device_models(template),
            get_branch_models(template),
            get_service_models(template),
        ), component_model in values(models)
        names = get_time_series_names(component_model)
        isempty(names) && continue
        components = get_available_components(component_model, sys)
        for name in values(names)
            owners = get!(
                () -> IS.InfrastructureSystemsComponent[], owners_by_name, String(name),
            )
            append!(owners, components)
        end
    end
    for (name, owners) in owners_by_name
        check_series_coverage(container, owners, name)
    end
    return
end

"""
Throws `IS.ConflictingInputsError` if the model cannot read the series `name` of one of the
components `owners`. An owner without the series is accepted. If no owner has the series,
this function builds no reader, so that the data of other components cannot stop the model.
The reader that this function builds is the reader of the build. The system must be bound to
the reader cache of `container`.
"""
function check_series_coverage(container, owners, name::AbstractString)
    isempty(owners) && return
    rows = _series_rows(container, first(owners), String(name))
    any(
        o ->
            haskey(rows, IS.get_id(o)) &&
                any(md -> _is_model_type(DecisionSeriesType, md), rows[IS.get_id(o)]),
        owners,
    ) || return
    reader = get_time_series_reader!(container, DecisionSeriesType, String(name))
    foreach(owner -> IS.check_forecast_owner(reader, owner), owners)
    return
end

# True if the time series did not change after the first read of the cache. A reader of a name
# without rows has no change count, so it is not current.
function _is_current(cache::TimeSeriesReaderCache)
    names = Set(last(key) for key in keys(cache.rows))
    all(key -> key[2] in names, keys(cache.readers)) || return false
    isempty(cache.rows) && return true
    return IS.get_time_series_change_count(cache.manager) == cache.change_count
end

"""
Make the time series that `model` read agree with its System. Call it at the start of a
build. If the time series changed after the model read them (an add, a removal or a new
owner id), this function empties the time series cache and does the checks of the
constructor again.

Throws `IS.ConflictingInputsError` if the model cannot use the new data with the settings
that the constructor resolved.
"""
function refresh_time_series!(model::AbstractOptimizationModel)
    container = get_optimization_container(model)
    cache = get_time_series_reader_cache(container)
    _is_current(cache) && return
    resolved = get_model_time_series(container)
    time_series = resolve_time_series(
        typeof(model), get_system(model), copy(get_settings(container)))
    if time_series != resolved
        throw(
            IS.ConflictingInputsError(
                "The time series of the System changed. The model resolved " *
                "$(get_time_series_parameters(resolved)), but the data now gives " *
                "$(get_time_series_parameters(time_series)). You must construct a new " *
                "model.",
            ),
        )
    end
    # The stale cache stays until here, so a second call throws again.
    empty!(cache)
    _check_template_coverage(model, resolved)
    return
end
