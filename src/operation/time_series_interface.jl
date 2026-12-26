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
Read the first window of the time series `time_series_name` of `component`: one value per
time step of the container, starting at its initial time. A series with value axes gives one
flattened (column-major) vector per step. `interval` and `resolution` default to the model
settings.

The read goes through the container's reader for the series, which a simulation also
refreshes the parameters from, so components whose series share stored data read it once.
"""
function get_time_series_initial_values!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    time_series_name::AbstractString;
    interval::Dates.Millisecond = UNSET_INTERVAL,
    resolution::Dates.Millisecond = UNSET_RESOLUTION,
) where {T <: IS.TimeSeriesData}
    reader = get_time_series_reader!(
        container,
        T,
        String(time_series_name);
        interval = interval,
        resolution = resolution,
    )
    return read_time_series_values!(
        reader,
        component,
        get_initial_time(container),
        length(get_time_steps(container)),
    )
end

"""
Return copies of `len` values of the series of `component` from `initial_time`, read through
`reader`. A forecast reader keeps the window that it read, so a second read at the same time
is free.
"""
function read_time_series_values!(
    reader::IS.AbstractForecastReader,
    component::IS.InfrastructureSystemsComponent,
    initial_time::Dates.DateTime,
    len::Int,
)
    IS.read_forecast_window!(reader, initial_time)
    window = IS.get_forecast_window(reader, IS.get_forecast_entry_index(reader, component))
    return _copy_window_steps(reader, window, len)
end

# The reader reuses its buffers at the next read, so the build keeps copies.
_copy_window_steps(::IS.AbstractForecastReader, window::AbstractVector, len::Int) =
    window[1:len]
_copy_window_steps(::IS.AbstractForecastReader, window::AbstractArray, len::Int) =
    [collect(step) for step in _window_steps(window, len)]
# A member forecast's window is (time, member): one row of members per step.
_copy_window_steps(
    ::IS.ForecastReader{<:Union{IS.Probabilistic, IS.Scenarios}},
    window::AbstractMatrix,
    len::Int,
) = window[1:len, :]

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

# A `Deterministic` query also matches `DeterministicSingleTimeSeries` rows.
_is_native(::IS.TimeSeriesMetadata{<:IS.Deterministic}) = true
_is_native(::IS.TimeSeriesMetadata) = false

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
                "`time_series_names` of the component model.",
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

# The rows of the series `name` by owner id. One catalog query for each category and name.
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
    rows = _series_rows(container, IS.get_owner_category(owner), String(name))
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
The stored series `name` of `owner` that the model reads.
"""
function get_model_series(
    container::OptimizationContainer,
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
)
    md = get_model_series_metadata(container, owner, name)
    return IS.get_time_series(owner, IS.get_time_series_key(md))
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
    rows = _series_rows(container, IS.get_owner_category(first(owners)), String(name))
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
