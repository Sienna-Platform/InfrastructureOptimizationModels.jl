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
    return _initial_values(
        reader,
        component,
        get_initial_time(container),
        length(get_time_steps(container)),
    )
end

# The reader keeps the window it read, so a repeat read at the initial time is free.
function _initial_values(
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

# ponytail: reads the whole reader once per step for each component, so a multi-step static
# read is O(components × steps) reads; an emulator reads one step, which every component
# shares. Keep each step's values for the build if a model ever reads many static steps.
function _initial_values(
    reader::IS.StaticTimeSeriesReader,
    component::IS.InfrastructureSystemsComponent,
    initial_time::Dates.DateTime,
    len::Int,
)
    index = IS.get_static_time_series_entry_index(reader, component)
    resolution = IS.get_static_time_series_reader_grid(reader).resolution
    return map(0:(len - 1)) do step
        IS.read_static_time_series_values!(reader, initial_time + step * resolution)
        return _static_step_value(IS.get_static_time_series_value(reader, index))
    end
end

# A series with value axes holds an array at each step, given flattened as one vector.
_static_step_value(value) = value
_static_step_value(value::AbstractArray) = vec(value)

"""
Read `len` time steps of the time series `time_series_name` of `component`, starting at
`initial_time`. A series with value axes gives one flattened (column-major) vector per step.
"""
function get_time_series_window(
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    time_series_name::AbstractString,
    initial_time::Dates.DateTime,
    len::Int;
    interval::Dates.Millisecond = UNSET_INTERVAL,
    resolution::Dates.Millisecond = UNSET_RESOLUTION,
) where {T <: IS.TimeSeriesData}
    forecast = IS.get_time_series(
        T,
        component,
        time_series_name;
        start_time = initial_time,
        len = len,
        count = 1,
        interval = _to_is_interval(T, interval),
        resolution = _to_is_resolution(resolution),
    )
    return _initial_values(component, forecast, _value_axes(forecast), initial_time, len)
end

# Only these two series types carry value axes; any other forecast keeps the TimeArray read.
_value_axes(::Any) = nothing
_value_axes(series::Union{IS.Deterministic, IS.SingleTimeSeries}) =
    IS.get_value_axes(series)

_initial_values(component, forecast, ::Nothing, initial_time, len) =
    IS.get_time_series_values(component, forecast; start_time = initial_time, len = len)

# A series with value axes gives one flattened (column-major) vector per time step, so a
# series of any rank fills a 3-D (owner, position, time) container and reuses the 3-D
# parameter code. IS's TimeArray read holds 2 dims at most.
function _initial_values(
    ::IS.InfrastructureSystemsComponent,
    forecast::IS.Deterministic,
    ::Vector{IS.TimeSeriesAxis},
    ::Dates.DateTime,
    len::Int,
)
    window = only(values(IS.get_data(forecast)))
    return [vec(collect(selectdim(window, 1, t))) for t in 1:len]
end

function _initial_values(
    ::IS.InfrastructureSystemsComponent,
    series::IS.SingleTimeSeries,
    ::Vector{IS.TimeSeriesAxis},
    initial_time::Dates.DateTime,
    len::Int,
)
    first_row =
        length(IS.get_initial_timestamp(series):IS.get_resolution(series):initial_time)
    array = IS.get_array(series)
    return [vec(collect(selectdim(array, 1, first_row + t - 1))) for t in 1:len]
end

# A `Deterministic` query also matches `DeterministicSingleTimeSeries` rows.
_is_native(::IS.TimeSeriesMetadata{<:IS.Deterministic}) = true
_is_native(::IS.TimeSeriesMetadata) = false

"""
Return the stored type that a model of type `T` reads for the series `name` of `owner`.
Use it in catalog queries, so that a static query has no interval. For a decision model,
throws `IS.ConflictingInputsError` if `owner` has the two types at `resolution`.
"""
model_series_type(::Type{T}, owner, name, resolution) where {T} = T

function model_series_type(
    ::Type{DecisionSeriesType},
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
    resolution::Union{Nothing, Dates.Period},
)
    forecasts = IS.list_time_series_metadata(
        owner;
        time_series_type = IS.Deterministic,
        name = name,
        resolution = resolution,
    )
    if !any(_is_native, forecasts)
        return IS.SingleTimeSeries
    end
    if !isempty(
        IS.list_time_series_metadata(
            owner;
            time_series_type = IS.SingleTimeSeries,
            name = name,
            resolution = resolution,
        ),
    )
        throw(
            IS.ConflictingInputsError(
                "$(summary(owner)): series $name has a Deterministic forecast and a " *
                "SingleTimeSeries at resolution $(Dates.canonicalize(resolution)). The " *
                "two are mutually exclusive: store the actual data under another name " *
                "and set `time_series_names` in the DeviceModel or ServiceModel.",
            ),
        )
    end
    return IS.Deterministic
end

"""
Return the parameter row key of the series `name` of each owner that a model of type `T`
reads, as `IS.get_time_series_hashes` with the `resolution` and `interval` settings of the
model. Two owners have one key only if they give the same values at each step that the
model reads. Thus, the key of a static series that does not start at the model grid
contains the start of the series.
"""
function model_series_hashes(
    ::OptimizationContainer,
    owners,
    ::Type{T},
    name::AbstractString;
    resolution::Dates.Millisecond,
    interval::Dates.Millisecond,
) where {T}
    return IS.get_time_series_hashes(
        owners,
        T,
        name;
        resolution = _to_is_resolution(resolution),
        interval = _to_is_interval(T, interval),
    )
end

# The hash of a static array does not include the start of the series.
function model_series_hashes(
    container::OptimizationContainer,
    owners,
    ::Type{T},
    name::AbstractString;
    resolution::Dates.Millisecond,
    interval::Dates.Millisecond,
) where {T <: IS.StaticTimeSeries}
    is_resolution = _to_is_resolution(resolution)
    hashes = IS.get_time_series_hashes(owners, T, name; resolution = is_resolution)
    grid_start = _grid_start(container)
    for owner in owners
        id = IS.get_id(owner)
        haskey(hashes, id) || continue
        starts = unique(
            IS.get_initial_timestamp(md) for md in IS.list_time_series_metadata(
                owner;
                time_series_type = T,
                name = name,
                resolution = is_resolution,
            )
        )
        if starts != [grid_start]
            hashes[id] *= "@" * join(starts, ",")
        end
    end
    return hashes
end

# The first time that the model can read.
_grid_start(container::OptimizationContainer) =
    _grid_start(container, get_time_series_parameters(get_model_time_series(container)))
_grid_start(_, parameters::IS.ForecastParameters) = parameters.initial_timestamp
# A model without windows reads from its initial time.
_grid_start(container, ::IS.StaticTimeSeriesParameters) = get_initial_time(container)

function model_series_hashes(
    container::OptimizationContainer,
    owners,
    ::Type{DecisionSeriesType},
    name::AbstractString;
    resolution::Dates.Millisecond,
    interval::Dates.Millisecond,
)
    is_resolution = _to_is_resolution(resolution)
    components = collect(owners)
    native = [
        model_series_type(DecisionSeriesType, o, name, is_resolution) ==
        IS.Deterministic for o in components
    ]
    return merge(
        model_series_hashes(
            container,
            components[native],
            IS.Deterministic,
            name;
            resolution = resolution,
            interval = interval,
        ),
        model_series_hashes(
            container,
            components[.!native],
            IS.SingleTimeSeries,
            name;
            resolution = resolution,
            interval = interval,
        ),
    )
end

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
    for models in (
            get_device_models(template),
            get_branch_models(template),
            get_service_models(template),
        ), component_model in values(models)
        names = get_time_series_names(component_model)
        isempty(names) && continue
        for component in get_available_components(component_model, sys),
            name in values(names)

            check_series_coverage(container, component, name)
        end
    end
    return
end

"""
Throws `IS.ConflictingInputsError` if the model cannot read the series `name` of `owner`.
The reader that this function builds is the reader of the build. The system must be bound
to the reader cache of `container`.
"""
function check_series_coverage(
    container,
    owner::IS.InfrastructureSystemsComponent,
    name::AbstractString,
)
    if IS.has_time_series(owner, DecisionSeriesType, name)
        reader = get_time_series_reader!(container, DecisionSeriesType, String(name))
        IS.get_forecast_entry_index(reader, owner)
    end
    return
end
