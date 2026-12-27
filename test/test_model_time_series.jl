struct DataSystem <: IS.InfrastructureSystemsContainer
    data::IS.SystemData
end

IS.get_component(sys::DataSystem, id::Int) = IS.get_component(sys.data, id)

for f in (
    :get_forecast_summary_table,
    :derive_forecast_parameters,
    :build_forecast_window_reader,
    :build_static_time_series_reader,
    :get_static_time_series_summary_table,
)
    @eval IS.$f(sys::DataSystem, args...; kwargs...) = IS.$f(sys.data, args...; kwargs...)
end

# The catalog queries of the whole System, by series name.
const CATALOG_QUERIES = String[]

function IS.list_time_series_metadata(sys::DataSystem; kwargs...)
    push!(CATALOG_QUERIES, kwargs[:name])
    return IS.list_time_series_metadata(sys.data; kwargs...)
end

_empty_system() = DataSystem(IS.SystemData(; time_series_in_memory = true))

_ms(period) = Millisecond(period)

function _add_static!(
    sys,
    component;
    resolution = Hour(1),
    len = 48,
    name = "ts",
    start = DateTime(2024, 1, 1),
)
    timestamps = range(start; step = resolution, length = len)
    series = IS.SingleTimeSeries(;
        name = name,
        data = IOM.TS.TimeArray(collect(timestamps), ones(len)),
    )
    IS.add_time_series!(sys.data, component, series)
    return
end

# Three windows of 24 hours.
function _add_forecast!(sys, component; interval = Hour(12), name = "ts")
    data = IS.SortedDict(
        DateTime(2024, 1, 1) + k * interval => ones(24) for k in 0:2
    )
    series = IS.Deterministic(; name = name, resolution = Hour(1), data = data)
    IS.add_time_series!(sys.data, component, series)
    return
end

function _add_component!(sys, name)
    component = IS.TestComponent(name, 5)
    IS.add_component!(sys.data, component)
    return component
end

function _forecast_system(intervals...)
    sys = _empty_system()
    component = _add_component!(sys, "c")
    for (i, interval) in enumerate(intervals)
        _add_forecast!(sys, component; interval = interval, name = "ts$i")
    end
    return sys
end

_decide(sys; kwargs...) =
    IOM.resolve_time_series(IOM.DecisionModel, sys, IOM.Settings(nothing; kwargs...))

function _static_system(; resolution = Hour(1), len = 48)
    sys = _empty_system()
    _add_static!(sys, _add_component!(sys, "c"); resolution = resolution, len = len)
    return sys
end

function _two_features!(sys, component)
    data = IOM.TS.TimeArray(
        collect(range(DateTime(2024, 1, 1); step = Hour(1), length = 48)), ones(48))
    series = IS.SingleTimeSeries(; name = "ts", data = data)
    for year in ("2030", "2040")
        IS.add_time_series!(
            sys.data, component, series; features = Dict("model_year" => year))
    end
    return
end

@testset "A decision model resolves its settings from static data" begin
    settings = IOM.Settings(nothing; horizon = Hour(24), interval = Hour(12))
    series = IOM.resolve_time_series(IOM.DecisionModel, _static_system(), settings)
    parameters = IOM.get_time_series_parameters(series)
    @test IOM.get_time_series_type(series) == IOM.DecisionSeriesType
    @test parameters.count == 3
    @test IOM.get_resolution(settings) == Millisecond(Hour(1))
    @test IOM.get_initial_time(settings) == parameters.initial_timestamp
end

@testset "Settings that do not fit the data are errors" begin
    decide(; kwargs...) = IOM.resolve_time_series(
        IOM.DecisionModel, _static_system(), IOM.Settings(nothing; kwargs...))
    @test_throws IS.ConflictingInputsError decide()
    @test_throws IS.ConflictingInputsError decide(; horizon = Hour(24))
    @test_throws IS.ConflictingInputsError decide(;
        horizon = Hour(24), interval = Hour(12), resolution = Minute(5))
    @test_throws IS.ConflictingInputsError decide(;
        horizon = Hour(24), interval = Hour(12), initial_time = DateTime(2024, 1, 1, 5))
    @test_throws IS.ConflictingInputsError IOM.resolve_time_series(
        IOM.DecisionModel, _empty_system(), IOM.Settings(nothing))
end

@testset "An emulation model resolves its settings from static data" begin
    settings = IOM.Settings(nothing)
    series = IOM.resolve_time_series(IOM.EmulationModel, _static_system(), settings)
    @test IOM.get_time_series_type(series) == IS.SingleTimeSeries
    @test IOM.get_horizon(settings) == IOM.get_resolution(settings) == Millisecond(Hour(1))
    @test IOM.get_initial_time(settings) == DateTime(2024, 1, 1)
    @test_throws IS.ConflictingInputsError IOM.resolve_time_series(
        IOM.EmulationModel, _empty_system(), IOM.Settings(nothing))
    @test_throws IS.ConflictingInputsError IOM.resolve_time_series(
        IOM.EmulationModel, _static_system(), IOM.Settings(nothing; horizon = Hour(24)))
end

_emulate(sys, time) = IOM.resolve_time_series(
    IOM.EmulationModel, sys, IOM.Settings(nothing; initial_time = time))

# The error has the type and its message has the text.
macro test_conflict(text, expression)
    return esc(quote
        @test_throws IS.ConflictingInputsError $expression
        @test_throws $text $expression
    end)
end

@testset "An emulation model needs an initial_time on the static grid" begin
    _emulate(_static_system(), DateTime(2024, 1, 2, 23))
    for time in (
        DateTime(2023, 12, 31, 23),
        DateTime(2024, 1, 1, 0, 30),
        DateTime(2024, 1, 3),
    )
        @test_conflict "$time is not a step" _emulate(_static_system(), time)
    end
end

@testset "The static series of an emulation model share one start and length" begin
    for (kwargs, pair) in (
        ((; len = 24), "(start 2024-01-01T00:00:00, length 24)"),
        ((; start = DateTime(2023, 12, 31)), "(start 2023-12-31T00:00:00, length 48)"),
    )
        sys = _static_system()
        _add_static!(sys, _add_component!(sys, "other"); kwargs...)
        for time in (IOM.UNSET_INI_TIME, DateTime(2024, 1, 1))
            @test_conflict "at resolution 1 hour" _emulate(sys, time)
            @test_throws [pair, "(start 2024-01-01T00:00:00, length 48)"] _emulate(
                sys,
                time,
            )
        end
    end

    forecasts = _forecast_system(Hour(12))
    for time in (IOM.UNSET_INI_TIME, DateTime(2024, 1, 1))
        @test_conflict "needs SingleTimeSeries data" _emulate(forecasts, time)
    end
end

@testset "A decision model takes the window grid of the stored forecasts" begin
    for resolution in (IOM.UNSET_RESOLUTION, Hour(1), Minute(60), Millisecond(3600000))
        settings = IOM.Settings(nothing; resolution = resolution)
        series = IOM.resolve_time_series(
            IOM.DecisionModel, _forecast_system(Hour(12)), settings)
        parameters = IOM.get_time_series_parameters(series)
        @test IOM.get_horizon(settings) == _ms(Hour(24))
        @test (parameters.interval, parameters.count) == (_ms(Hour(12)), 3)
        @test IOM.get_initial_time(settings) == DateTime(2024, 1, 1)
    end
end

@testset "Settings that do not fit the stored forecasts are errors" begin
    for (text, kwargs) in (
        "longer than the forecast horizon" => (; horizon = Hour(25)),
        "positive whole multiple" => (; horizon = Minute(90)),
        "positive whole multiple" => (; horizon = Minute(30)),
        "positive whole multiple" => (; horizon = Hour(-1)),
        "not available in the system data" => (; interval = Hour(6)),
        "not on the window grid" => (; initial_time = DateTime(2024, 1, 1, 5)),
    )
        @test_conflict text _decide(_forecast_system(Hour(12)); kwargs...)
    end
    two_intervals = _forecast_system(Hour(12), Hour(6))
    @test_conflict "multiple forecast intervals" _decide(two_intervals)
    series = _decide(two_intervals; interval = Hour(6))
    @test IOM.get_time_series_parameters(series).interval == _ms(Hour(6))
end

function _transform!(sys, horizon, interval)
    IS.transform_single_time_series!(
        sys.data, IS.DeterministicSingleTimeSeries, horizon, interval;
        delete_existing = false)
    return sys
end

@testset "A model without horizon and interval reads the stored transform" begin
    settings = IOM.Settings(nothing)
    sys = _transform!(_static_system(), Hour(24), Hour(12))
    series = IOM.resolve_time_series(IOM.DecisionModel, sys, settings)
    parameters = IOM.get_time_series_parameters(series)
    @test IOM.get_horizon(settings) == _ms(Hour(24))
    @test (parameters.interval, parameters.count) == (_ms(Hour(12)), 3)

    # A single window has a stored interval of zero. Its window spans the horizon.
    single = _transform!(_static_system(), Hour(48), Hour(48))
    parameters = IOM.get_time_series_parameters(_decide(single))
    @test (parameters.interval, parameters.count) == (_ms(Hour(48)), 1)

    # The rows of the model interval win over the zero-interval rows.
    both = _transform!(single, Hour(12), Hour(12))
    parameters = IOM.get_time_series_parameters(_decide(both; interval = Hour(12)))
    @test (parameters.horizon, parameters.count) == (_ms(Hour(12)), 4)
end

# A container of a decision model that reads `sys`.
function _series_container(
    sys;
    resolution = Hour(1),
    interval = Hour(12),
    time_series = _decide(_forecast_system(Hour(12))),
)
    mock = MockSystem(100.0)
    settings = IOM.Settings(mock; resolution = resolution, interval = interval)
    container = IOM.OptimizationContainer(
        settings, JuMP.Model(), time_series; mock_model_kwargs(mock)...)
    IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
    return container
end

# The same for an emulation model, which reads the static series.
_static_container(sys) = _series_container(
    sys;
    interval = IOM.UNSET_INTERVAL,
    time_series = IOM.resolve_time_series(
        IOM.EmulationModel, _static_system(), IOM.Settings(nothing)),
)

@testset "The series rule follows the stored data of each owner" begin
    sys = _empty_system()
    forecast, static, both, mixed =
        (_add_component!(sys, n) for n in ("forecast", "static", "both", "mixed"))
    _add_forecast!(sys, forecast)
    _add_static!(sys, static)
    _add_forecast!(sys, both)
    _add_static!(sys, both)
    _add_forecast!(sys, mixed)
    _add_static!(sys, mixed; resolution = Minute(30))
    absent = _add_component!(sys, "absent")
    container = _series_container(sys)
    has(owner) = IOM.has_model_series(container, owner, "ts")
    one(owner) = IOM.get_model_series_metadata(container, owner, "ts")
    type_of(owner) = nameof(IS.get_time_series_type(one(owner)))
    key_of(owner) = IOM.get_model_series_key(container, one(owner))

    empty!(CATALOG_QUERIES)
    @test type_of(forecast) == :Deterministic
    @test type_of(static) == :SingleTimeSeries
    @test type_of(mixed) == :Deterministic
    @test !has(absent)
    @test_throws ArgumentError one(absent)
    @test_throws r"mutually exclusive" has(both)
    @test !IOM.has_model_series(container, forecast, "no_series")
    @test CATALOG_QUERIES == ["ts", "no_series"]
    empty!(IOM.get_time_series_reader_cache(container))
    @test has(forecast)
    @test CATALOG_QUERIES == ["ts", "no_series", "ts"]

    # An emulation model reads the static series of each owner.
    emulation = _static_container(sys)
    for owner in (static, both)
        md = IOM.get_model_series_metadata(emulation, owner, "ts")
        @test nameof(IS.get_time_series_type(md)) == :SingleTimeSeries
    end
    @test_throws ["forecast", "SingleTimeSeries", "Stored", "Deterministic"] IOM.has_model_series(
        emulation, forecast, "ts")

    # Two owners that share data have one row key.
    twin = _add_component!(sys, "twin")
    _add_static!(sys, twin)
    # One static array at two starts gives two row keys: the values differ at each step.
    early = _add_component!(sys, "early")
    _add_static!(sys, early; start = DateTime(2023, 12, 31))
    empty!(IOM.get_time_series_reader_cache(container))
    @test key_of(static) == key_of(twin) == IS.get_data_hash(one(static))
    @test key_of(early) != key_of(static)
    @test endswith(key_of(early), "@2023-12-31T00:00:00")

    # Two series of one owner that differ only in features.
    featured = _add_component!(sys, "featured")
    for (year, value) in (("2030", 1.0), ("2040", 2.0))
        data = IOM.TS.TimeArray(
            collect(range(DateTime(2024, 1, 1); step = Hour(1), length = 48)),
            fill(value, 48),
        )
        IS.add_time_series!(
            sys.data,
            featured,
            IS.SingleTimeSeries(; name = "ts", data = data);
            features = Dict("model_year" => year),
        )
    end
    # Equal data does not make two rows one series.
    twins = _add_component!(sys, "twins")
    _two_features!(sys, twins)
    empty!(IOM.get_time_series_reader_cache(container))
    @test_throws "more than one series ts" one(featured)
    @test_throws "more than one series ts" one(twins)
    @test_throws "more than one series ts" IOM._check_series_coverage(
        container, [static, twins], "ts", "")

    short = _add_component!(sys, "short")
    _add_static!(sys, short; len = 30)
    empty!(IOM.get_time_series_reader_cache(container))
    check(owners, name) = IOM._check_series_coverage(container, owners, name, "")
    @test isnothing(check([static, absent], "ts"))
    @test isnothing(check([static], "no_series"))
    @test_throws r"does not cover" check([static, short], "ts")

    # A name that only other components have builds no reader.
    empty!(IOM.get_time_series_reader_cache(container))
    _add_static!(sys, _add_component!(sys, "outsider"); name = "outside", len = 30)
    @test isnothing(check([static, absent], "outside"))
    @test isempty(IOM.get_readers(IOM.get_time_series_reader_cache(container)))
end

# A container of a decision model, with its steps and its initial time.
function _windowed_container(sys, initial_time; steps = 24, kwargs...)
    container = _series_container(sys; kwargs...)
    IOM.set_time_steps!(container, 1:steps)
    IOM.set_initial_time!(IOM.get_settings(container), initial_time)
    return container
end

# Windows at 00:00, 12:00 and 24:00 on January 1. Window `k` holds the value `k`.
function _add_numbered_forecast!(sys, component; name = "ts")
    data = IS.SortedDict(
        DateTime(2024, 1, 1) + Hour(12 * (k - 1)) => fill(Float64(k), 24) for k in 1:3
    )
    series = IS.Deterministic(; name = name, resolution = Hour(1), data = data)
    return IS.add_time_series!(sys.data, component, series)
end

# The values 1, 2, ... from `start`, one for each hour.
function _add_count!(sys, component; name = "ts", start = DateTime(2024, 1, 1), len = 48)
    stamps = collect(range(start; step = Hour(1), length = len))
    data = IOM.TS.TimeArray(stamps, collect(1.0:len))
    return IS.add_time_series!(sys.data, component, IS.SingleTimeSeries(; name, data))
end

@testset "A model window holds the values from a time and names a bad read" begin
    sys = _empty_system()
    forecast = _add_component!(sys, "forecast")
    _add_numbered_forecast!(sys, forecast)
    static = _add_component!(sys, "static")
    _add_count!(sys, static)
    t0 = DateTime(2024, 1, 1)

    container = _windowed_container(sys, t0)
    read(owner, args...) = IOM.read_model_window!(container, owner, "ts", args...)
    @test read(forecast) == fill(1.0, 24)
    @test read(forecast, t0 + Hour(12)) == fill(2.0, 24)
    @test read(static, t0 + Hour(12)) == 13.0:36.0
    @test_conflict "has windows starting every" read(forecast, t0 + Hour(1))

    # The reader of the forecasts rejects a horizon that is shorter than the model horizon.
    short_sys = _empty_system()
    short = _add_component!(short_sys, "short")
    IS.add_time_series!(
        short_sys.data,
        short,
        IS.Deterministic(;
            name = "ts",
            resolution = Hour(1),
            data = IS.SortedDict(t0 + Hour(12 * k) => ones(12) for k in 0:2),
        ),
    )
    @test_conflict ["short", "Deterministic forecast ts has the grid"] begin
        IOM.read_model_window!(_windowed_container(short_sys, t0), short, "ts")
    end

    emulation = _static_container(sys)
    IOM.set_time_steps!(emulation, 1:2)
    IOM.set_initial_time!(IOM.get_settings(emulation), t0 + Hour(47))
    @test_conflict "covers $t0 to $(t0 + Hour(47)), but the model reads" begin
        IOM.read_model_window!(emulation, static, "ts")
    end
    @test IOM.read_model_window!(emulation, static, "ts", t0) == [1.0, 2.0]
end

@testset "The value before the initial time of a model" begin
    sys = _empty_system()
    forecast = _add_component!(sys, "forecast")
    _add_numbered_forecast!(sys, forecast)
    static = _add_component!(sys, "static")
    _add_count!(sys, static)
    t0 = DateTime(2024, 1, 1)
    before(owner, time) = IOM.get_value_before_window(
        _windowed_container(sys, time), owner, "ts", -1.0)
    @test before(static, t0) == -1.0
    @test before(static, t0 + Hour(12)) == 12.0
    @test before(forecast, t0) == -1.0
    # The window at 00:00 is the last one that starts at or before 11:00.
    @test before(forecast, t0 + Hour(12)) == 1.0
    @test before(forecast, t0 + Hour(13)) == 2.0
    @test before(forecast, t0 + Hour(60)) == -1.0
end

@testset "All windows that a model reads of one series" begin
    sys = _empty_system()
    forecast = _add_component!(sys, "forecast")
    _add_numbered_forecast!(sys, forecast)
    static = _add_component!(sys, "static")
    _add_count!(sys, static)
    t0 = DateTime(2024, 1, 1)
    container = _series_container(sys)
    starts = [t0, t0 + Hour(12), t0 + Hour(24)]
    windows(owner) = IOM.get_model_windows(container, owner, "ts")
    @test first.(windows(forecast)) == starts
    @test last.(windows(forecast)) == [fill(1.0, 24), fill(2.0, 24), fill(3.0, 24)]
    @test first.(windows(static)) == starts
    @test last.(windows(static)) == [1.0:24.0, 13.0:36.0, 25.0:48.0]
    # The windows of a static series are views of one array.
    @test allequal(parent(values) for (_, values) in windows(static))

    emulation = _static_container(sys)
    @test IOM.get_model_windows(emulation, static, "ts") == [(t0, collect(1.0:48.0))]
end

_curve(key) = IS.CostCurve(
    IS.TimeSeriesPiecewiseIncrementalCurve(key, nothing, nothing), IS.NaturalUnit())

_bid(width, blocks = 1) =
    IS.PiecewiseStepData([width * k for k in 0:blocks], zeros(blocks))

# A curve forecast with one value for each of the three windows.
function _add_bids!(sys, component, windows...)
    data = IS.SortedDict(
        DateTime(2024, 1, 1) + Hour(12 * (k - 1)) => fill(value, 24) for
        (k, value) in enumerate(windows)
    )
    series = IS.Deterministic(; name = "bid", resolution = Hour(1), data = data)
    return IS.add_time_series!(sys.data, component, series)
end

@testset "The name and the size of a curve series" begin
    sys = _empty_system()
    owners = [_add_component!(sys, name) for name in ("a", "b")]
    keys_ = [
        _add_bids!(sys, owners[1], _bid(1.0), _bid(1.0), _bid(1.0)),
        _add_bids!(sys, owners[2], _bid(1.0), _bid(1.0), _bid(1.0, 3)),
    ]
    container = _windowed_container(sys, DateTime(2024, 1, 1))
    empty!(CATALOG_QUERIES)
    @test IOM.get_series_name(container, owners[1], keys_[1]) == "bid"
    @test IOM.get_series_name(container, owners[2], keys_[2]) == "bid"
    @test CATALOG_QUERIES == ["bid"]
    @test IOM.get_max_tranches(container, owners[1], "bid") == 1
    @test IOM.get_max_tranches(container, owners[2], "bid") == 3
end

@testset "A curve with a bid in a later window only" begin
    sys = _empty_system()
    later, inert = (_add_component!(sys, name) for name in ("later", "inert"))
    later_curve = _curve(_add_bids!(sys, later, _bid(0.0), _bid(0.0), _bid(1.0)))
    inert_curve = _curve(_add_bids!(sys, inert, _bid(0.0), _bid(0.0), _bid(0.0)))
    container = _windowed_container(sys, DateTime(2024, 1, 1))
    @test !IOM.is_nontrivial_curve(container, later, later_curve)
    @test IOM.has_nontrivial_window(container, later, later_curve)
    @test !IOM.has_nontrivial_window(container, inert, inert_curve)
    # The answer stays without a second read.
    IS.remove_time_series!(sys.data, IS.Deterministic, later, "bid")
    @test IOM.has_nontrivial_window(container, later, later_curve)
end

# The model does not read the transform, so it must not judge the curve by its windows.
@testset "The interval of a forecast and the step before the window" begin
    sys = _empty_system()
    owner = _add_component!(sys, "c")
    _add_forecast!(sys, owner; interval = Minute(90))
    t0 = DateTime(2024, 1, 1)
    container = _windowed_container(
        sys,
        t0 + Minute(90);
        interval = Minute(90),
        time_series = _decide(_forecast_system(Minute(90))),
    )
    # A window of the model needs no whole number of steps.
    @test IOM.read_model_window!(container, owner, "ts") == ones(24)
    @test_conflict ["of TestComponent", "whole number of resolution steps"] begin
        IOM.get_value_before_window(container, owner, "ts", -1.0)
    end
end

@testset "The windows of a series with value axes are an error" begin
    sys = _empty_system()
    owner = _add_component!(sys, "c")
    t0 = DateTime(2024, 1, 1)
    IS.add_time_series!(
        sys.data,
        owner,
        IS.Deterministic(
            "ts",
            IS.SortedDict(t0 + Hour(12 * k) => ones(24, 3) for k in 0:2),
            Hour(1),
            Hour(12);
            value_axes = [IS.TimeSeriesAxis("bus", [10, 20, 30])],
        ),
    )
    container = _windowed_container(sys, t0)
    @test_throws "more than one value at each step" IOM.get_model_windows(
        container, owner, "ts")
end

@testset "A curve keyed to a transform is judged by the series that the model reads" begin
    sys = _empty_system()
    owner = _add_component!(sys, "c")
    t0 = DateTime(2024, 1, 1)
    # The two windows of the transform hold hours 1 to 48. The bid comes after them.
    bids = [fill(_bid(0.0), 48); fill(_bid(1.0), 12)]
    data = IOM.TS.TimeArray(collect(range(t0; step = Hour(1), length = 60)), bids)
    IS.add_time_series!(sys.data, owner, IS.SingleTimeSeries(; name = "bid", data))
    IS.transform_single_time_series!(
        sys.data, IS.DeterministicSingleTimeSeries, Hour(24), Hour(24))
    metadata = only(
        IS.list_time_series_metadata(
            owner; time_series_type = IS.DeterministicSingleTimeSeries),
    )
    curve = _curve(IS.get_time_series_key(metadata))
    container = _windowed_container(sys, t0)
    @test IOM.has_nontrivial_window(container, owner, curve)
end

@testset "A static curve series has to reach the first time of the model" begin
    sys = _empty_system()
    owner = _add_component!(sys, "c")
    t0 = DateTime(2024, 1, 1)
    bids = [_bid(1.0), _bid(0.0), _bid(0.0)]
    data = IOM.TS.TimeArray(collect(range(t0; step = Hour(1), length = 3)), bids)
    curve = _curve(
        IS.add_time_series!(
            sys.data, owner, IS.SingleTimeSeries(; name = "bid", data)),
    )
    function has_bid(initial_time)
        container = IOM.OptimizationContainer(
            IOM.Settings(MockSystem(100.0); resolution = Hour(1)),
            JuMP.Model(), IS.SingleTimeSeries; mock_model_kwargs(MockSystem(100.0))...)
        IOM.set_initial_time!(IOM.get_settings(container), initial_time)
        IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
        return IOM.has_nontrivial_window(container, owner, curve)
    end
    @test has_bid(t0)
    @test !has_bid(t0 + Hour(1))
    @test_conflict ["bid", "covers $t0 to $(t0 + Hour(2))"] has_bid(t0 + Hour(3))
end

@testset "A series that the model cannot read is an error" begin
    sys = _empty_system()
    owner = _add_component!(sys, "load")
    _add_forecast!(sys, owner; interval = Hour(6))
    for (container, stored) in (
        (_series_container(sys), "interval"),
        (_series_container(sys; resolution = Minute(5), interval = Hour(6)), "resolution"),
    )
        @test_conflict ["load", "ts", "Stored", "Deterministic", stored] IOM.has_model_series(
            container, owner, "ts")
        @test !IOM.has_model_series(container, owner, "absent")
    end
    @test IOM.has_model_series(_series_container(sys; interval = Hour(6)), owner, "ts")
    @test_conflict ["load", "ts", "Stored", "Deterministic"] IOM._check_series_coverage(
        _series_container(sys), [owner], "ts", "")
end

# A Probabilistic at the model resolution does not hide that no readable series has it.
@testset "A series at another resolution only is an error" begin
    sys = _empty_system()
    owner = _add_component!(sys, "load")
    _add_static!(sys, owner; len = 24)
    data = IS.SortedDict(DateTime(2024, 1, 1) + Hour(k) => ones(24, 2) for k in 0:1)
    probabilistic = IS.Probabilistic(;
        name = "ts", resolution = Minute(5), data = data, percentiles = [0.1, 0.9])
    IS.add_time_series!(sys.data, owner, probabilistic)
    container = _series_container(sys; resolution = Minute(5))
    @test_conflict ["load", "ts", "Stored", "Probabilistic"] IOM.has_model_series(
        container, owner, "ts")
end

@testset "The owners of a series name" begin
    sys = _empty_system()
    forecast = _add_component!(sys, "forecast")
    _add_forecast!(sys, forecast)
    static = _add_component!(sys, "static")
    _add_static!(sys, static; resolution = Minute(30))
    _add_component!(sys, "absent")
    empty!(CATALOG_QUERIES)
    @test IOM.get_series_owner_ids(sys, "ts") == Set(IS.get_id.([forecast, static]))
    @test isempty(IOM.get_series_owner_ids(sys, "other"))
    @test CATALOG_QUERIES == ["ts", "other"]
    @test IOM.get_series_owners(sys, "ts") == [forecast, static]
    container = _series_container(sys)
    IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
    empty!(CATALOG_QUERIES)
    @test IOM.get_series_owners(container, "ts") == [forecast, static]
    @test IOM.get_series_owner_ids(container, "ts") ==
          Set(IS.get_id.([forecast, static]))
    @test IOM.has_model_series(container, forecast, "ts")
    @test CATALOG_QUERIES == ["ts"]
end

@testset "A copy of Settings is independent and keeps the optimizer" begin
    settings = IOM.Settings(nothing; optimizer = HiGHS.Optimizer)
    copied = copy(settings)
    IOM.set_horizon!(copied, Hour(24))
    IOM.get_ext(copied)["key"] = 1
    @test IOM.get_horizon(settings) == IOM.UNSET_HORIZON
    @test isempty(IOM.get_ext(settings))
    @test IOM.get_optimizer(copied) === IOM.get_optimizer(settings)
end

@testset "The build needs an initial time" begin
    sys = MockSystem(100.0)
    settings = IOM.Settings(sys; horizon = Hour(24), resolution = Hour(1))
    container = IOM.OptimizationContainer(
        settings, JuMP.Model(), IS.Deterministic; mock_model_kwargs(sys)...)
    @test_throws IS.ConflictingInputsError IOM.init_optimization_container!(
        container, MockNetworkModel(TestNetwork), sys, 1)
end

@testset "A failed check does not change the settings" begin
    decision = IOM.Settings(nothing; horizon = Hour(48), interval = Hour(12))
    @test_throws IS.ConflictingInputsError IOM.resolve_time_series(
        IOM.DecisionModel, _forecast_system(Hour(12)), decision)
    emulation = IOM.Settings(nothing; horizon = Hour(2))
    @test_throws IS.ConflictingInputsError IOM.resolve_time_series(
        IOM.EmulationModel, _static_system(), emulation)
    for settings in (decision, emulation)
        @test IOM.get_resolution(settings) == IOM.UNSET_RESOLUTION
        @test IOM.get_initial_time(settings) == IOM.UNSET_INI_TIME
    end
end

@testset "A static series of a supplemental attribute is read through a reader" begin
    sys = _empty_system()
    component = _add_component!(sys, "c")
    outage = IS.TestSupplemental(; value = 1.0)
    IS.add_supplemental_attribute!(sys.data, component, outage)
    _add_static!(sys, outage; len = 3)
    reader = IS.build_static_time_series_reader(
        sys.data; resolution = Hour(1), name = "ts", lazy = true)
    @test IOM.read_time_series_values!(reader, outage, DateTime(2024, 1, 1, 1), 2) ==
          [1.0, 1.0]
end

@testset "The series of a supplemental attribute do not define a model" begin
    function outage_system()
        sys = _empty_system()
        component = _add_component!(sys, "c")
        _add_static!(sys, component; len = 72)
        outage = IS.TestSupplemental(; value = 1.0)
        IS.add_supplemental_attribute!(sys.data, component, outage)
        _add_forecast!(sys, outage; name = "outage")
        minutes = IS.SingleTimeSeries(
            "short_outage", DateTime(2023, 1, 1), Minute(5), ones(12))
        IS.add_time_series!(sys.data, outage, minutes)
        return sys
    end
    series = _decide(outage_system(); horizon = Hour(48), interval = Hour(24))
    parameters = IOM.get_time_series_parameters(series)
    @test (parameters.horizon, parameters.count) == (_ms(Hour(48)), 2)

    settings = IOM.Settings(nothing)
    IOM.resolve_time_series(IOM.EmulationModel, outage_system(), settings)
    @test IOM.get_resolution(settings) == _ms(Hour(1))
    @test IOM.get_initial_time(settings) == DateTime(2024, 1, 1)
end

@testset "A decision model takes forecasts beside stored transforms" begin
    sys = _transform!(_static_system(), Hour(24), Hour(12))
    _add_forecast!(sys, _add_component!(sys, "forecast"); name = "other")
    parameters = IOM.get_time_series_parameters(_decide(sys))
    @test (parameters.horizon, parameters.count) == (_ms(Hour(24)), 3)
end

@testset "The stored interval of forecast windows is the model interval" begin
    time_series = _decide(_forecast_system(Hour(12)))
    @test IOM._store_interval(time_series, IOM.Settings(nothing)) == _ms(Hour(12))
end

# A template with no component models, on a System of this file.
IOM.finalize_template!(::MockInvestTemplate, ::DataSystem) = nothing
IOM.get_device_models(::MockInvestTemplate) = Dict{Symbol, Any}()
IOM.get_service_models(::MockInvestTemplate) = Dict{Symbol, Any}()

@testset "A model constructor does not change the Settings of the caller" begin
    for (model_type, sys) in (
        (IOM.DecisionModel, _forecast_system(Hour(12))),
        (IOM.EmulationModel, _static_system()),
    )
        settings = IOM.Settings(nothing)
        model = model_type{MockInvestProblem}(
            build_mock_invest_template(),
            sys,
            settings;
            global_normalization_constant = 100.0,
            system_uuid = MOCK_SYSTEM_UUID,
        )
        resolved = IOM.get_settings(model)
        @test IOM.get_resolution(resolved) == _ms(Hour(1))
        @test IOM.get_horizon(resolved) != IOM.UNSET_HORIZON
        @test IOM.get_initial_time(resolved) == DateTime(2024, 1, 1)
        @test IOM.get_resolution(settings) == IOM.UNSET_RESOLUTION
        @test IOM.get_horizon(settings) == IOM.UNSET_HORIZON
        @test IOM.get_initial_time(settings) == IOM.UNSET_INI_TIME
    end
end

struct MockSeriesParameter <: IOM.TimeSeriesParameter end

# A library template with one device model. It has no branches.
struct NamedTemplate <: IOM.AbstractProblemTemplate
    devices::Dict{Symbol, Any}
end
struct NamedFormulation <: IOM.AbstractDeviceFormulation end
IOM.finalize_template!(::NamedTemplate, ::DataSystem) = nothing
IOM.get_network_model(::NamedTemplate) = nothing
IOM.get_device_models(template::NamedTemplate) = template.devices
IOM.get_service_models(::NamedTemplate) = Dict{Symbol, Any}()
IOM.get_available_components(
    ::IOM.DeviceModel{IS.TestComponent, NamedFormulation},
    sys::DataSystem,
) = collect(IS.get_components(IS.TestComponent, sys.data))

function _named_template(name)
    device_model = IOM.DeviceModel(
        IS.TestComponent,
        NamedFormulation;
        time_series_names = Dict{DataType, String}(MockSeriesParameter => name),
        attributes = Dict{String, Any}(),
    )
    return NamedTemplate(Dict{Symbol, Any}(:TestComponent => device_model))
end

_named_model(model_type, sys, name = "ts"; kwargs...) = model_type{MockInvestProblem}(
    _named_template(name),
    sys,
    IOM.Settings(nothing; kwargs...);
    global_normalization_constant = 100.0,
    system_uuid = MOCK_SYSTEM_UUID,
)

const _NAMED_KWARGS = Dict(
    IOM.DecisionModel =>
        (; horizon = Hour(24), interval = Hour(12), resolution = Hour(1)),
    IOM.EmulationModel => (; resolution = Hour(1)),
)

@testset "A model of either type checks the names of its template" begin
    sys = _static_system()
    component = _add_component!(sys, "other")
    _add_static!(sys, component; resolution = Minute(30))
    for model_type in (IOM.DecisionModel, IOM.EmulationModel)
        kwargs = _NAMED_KWARGS[model_type]
        @test_conflict ["other", "ts", "Stored"] _named_model(model_type, sys; kwargs...)
        # The model reads no series of this name.
        model = _named_model(model_type, sys, "absent"; kwargs...)
        @test !IOM.has_model_series(
            IOM.get_optimization_container(model), component, "absent")
    end
end

@testset "A model with a single window has the horizon as its interval" begin
    stored = _empty_system()
    data = IS.SortedDict(DateTime(2024, 1, 1) => collect(1.0:24.0))
    IS.add_time_series!(
        stored.data,
        _add_component!(stored, "c"),
        IS.Deterministic(; name = "ts", resolution = Hour(1), data = data),
    )
    transformed = _transform!(_static_system(; len = 24), Hour(24), Hour(24))
    from_static = _static_system(; len = 24)
    several = _empty_system()
    _add_forecast!(several, _add_component!(several, "c"))
    for (sys, kwargs, interval, output_interval) in (
        (stored, (;), Hour(24), Hour(24)),
        (stored, (; horizon = Hour(12)), Hour(12), Hour(12)),
        (transformed, (;), Hour(24), Hour(24)),
        (from_static, (; horizon = Hour(24), interval = Hour(24)), Hour(24), Hour(24)),
        # Several windows: the outputs keep the interval of the settings.
        (several, (;), Hour(12), Hour(0)),
    )
        model = _named_model(IOM.DecisionModel, sys; resolution = Hour(1), kwargs...)
        IOM.init_model_store_params!(model)
        settings = IOM.get_settings(model)
        @test IOM.get_interval(model) == _ms(interval)
        @test IOM._output_interval(model, settings) == _ms(output_interval)
        # The settings keep the interval of the user: it selects the stored forecasts.
        @test IOM.get_interval(settings) == _ms(get(kwargs, :interval, Hour(0)))
        container = IOM.get_optimization_container(model)
        IOM.set_time_steps!(container, 1:12)
        component = IS.get_component(IS.TestComponent, sys.data, "c")
        @test length(IOM.read_model_window!(container, component, "ts")) == 12
    end
end

@testset "A copy of a model reads the copy of its System" begin
    sys = _static_system()
    model = _named_model(IOM.EmulationModel, sys; resolution = Hour(1))
    copied = deepcopy(model)
    IOM.refresh_time_series!(copied)
    container = IOM.get_optimization_container(copied)
    cache = IOM.get_time_series_reader_cache(container)
    @test IOM.get_system(cache) === IOM.get_system(copied)
    @test IOM.get_system(cache) !== sys
end

# The model does not read the series of an owner with a name that starts with "unread".
const ASKED_OWNERS = String[]
function IOM.reads_series(
    ::NamedTemplate,
    ::Type{MockSeriesParameter},
    component::IS.TestComponent,
    ::IOM.DeviceModel,
)
    push!(ASKED_OWNERS, IS.get_name(component))
    return !startswith(IS.get_name(component), "unread")
end

_two_types!(sys, component) =
    (_add_forecast!(sys, component); _add_static!(sys, component))
_other_interval!(sys, component) = _add_forecast!(sys, component; interval = Hour(6))
_other_resolution!(sys, component) =
    _add_static!(sys, component; resolution = Minute(30))
_too_short!(sys, component) = _add_static!(sys, component; len = 30)

@testset "A series with a problem stops only a model that reads it: $problem!" for problem! in
                                                                                   (
    _two_types!,
    _other_interval!,
    _other_resolution!,
    _too_short!,
    _two_features!,
)
    function system(name)
        sys = _empty_system()
        _add_forecast!(sys, _add_component!(sys, "good"))
        problem!(sys, _add_component!(sys, name))
        return sys
    end
    model(sys) = _named_model(
        IOM.DecisionModel, sys; resolution = Hour(1), horizon = Hour(24),
        interval = Hour(12))

    @test_throws ["read_me", "ts"] model(system("read_me"))
    sys = system("unread_owner")
    empty!(ASKED_OWNERS)
    unread = model(sys)
    @test !isempty(ASKED_OWNERS)
    @test all(==("unread_owner"), ASKED_OWNERS)
    good = IS.get_component(IS.TestComponent, sys.data, "good")
    container = IOM.get_optimization_container(unread)
    IOM.set_time_steps!(container, 1:24)
    @test length(IOM.read_model_window!(container, good, "ts")) == 24
    @test IOM.can_read_series(container, good, "ts")
    bad = IS.get_component(IS.TestComponent, sys.data, "unread_owner")
    @test !IOM.can_read_series(container, bad, "ts")
    @test !IOM.can_read_series(container, good, "no_series")
    @test isnothing(IOM.check_model_series(container, good, "ts"))
    @test isnothing(IOM.check_model_series(container, good, "no_series"))
    @test_throws ["unread_owner", "ts"] IOM.check_model_series(container, bad, "ts")
end

@testset "Good data does not ask if the model reads it" begin
    sys = _empty_system()
    _add_forecast!(sys, _add_component!(sys, "unread_good"))
    empty!(ASKED_OWNERS)
    _named_model(
        IOM.DecisionModel, sys; resolution = Hour(1), horizon = Hour(24),
        interval = Hour(12))
    @test isempty(ASKED_OWNERS)
end

# A library template with fixed names: the model reads them from each owner.
struct FixedTemplate <: IOM.AbstractProblemTemplate
    devices::Dict{Symbol, Any}
end
FixedTemplate() = FixedTemplate(Dict{Symbol, Any}())
IOM.finalize_template!(::FixedTemplate, ::DataSystem) = nothing
IOM.get_network_model(::FixedTemplate) = nothing
IOM.get_device_models(template::FixedTemplate) = template.devices
IOM.get_service_models(::FixedTemplate) = IOM.ServicesModelContainer()
IOM.fixed_series(::FixedTemplate, ::DataSystem) = (
    IOM.FixedSeries("status", Returns(true)),
    IOM.FixedSeries("zone", Returns(true); mappable = false),
)

_fixed_model(
    model_type,
    sys;
    names = Dict{String, String}(),
    template = FixedTemplate(),
) =
    model_type{MockInvestProblem}(
        template,
        sys,
        IOM.Settings(nothing; time_series_names = names, _NAMED_KWARGS[model_type]...);
        global_normalization_constant = 100.0,
        system_uuid = MOCK_SYSTEM_UUID,
    )

@testset "The fixed names of a template and their map" begin
    sys = _static_system()
    owner = _add_component!(sys, "x")
    _add_forecast!(sys, owner; name = "status")
    _add_count!(sys, owner; name = "status_actual")
    names = Dict("status" => "status_actual")

    decision = IOM.get_optimization_container(_fixed_model(IOM.DecisionModel, sys))
    @test IOM.get_series_owners(decision, "status") == [owner]
    md = IOM.get_model_series_metadata(decision, owner, "status")
    @test nameof(IS.get_time_series_type(md)) == :Deterministic
    # The same map gives each model the series that it can read.
    @test_conflict ["x", "status", "Stored"] _fixed_model(IOM.EmulationModel, sys)
    emulation = IOM.get_optimization_container(
        _fixed_model(IOM.EmulationModel, sys; names = names))
    IOM.set_time_steps!(emulation, 1:1)
    @test IOM.get_series_owners(emulation, "status") == [owner]
    @test IOM.get_series_name(
        emulation,
        owner,
        IS.get_time_series_key(
            IOM.get_model_series_metadata(emulation, owner, "status")),
    ) == "status_actual"
    @test only(IOM.read_model_window!(emulation, owner, "status")) == 1.0

    for (bad, words) in (
        Dict("stat" => "status_actual") => ["stat", "does not read", "status"],
        Dict("zone" => "status_actual") => ["zone", "does not read"],
        Dict("status" => "nothing") => ["no component has a series", "nothing"],
    )
        @test_conflict words _fixed_model(IOM.DecisionModel, sys; names = bad)
    end

    # A series that changed after the constructor is checked at the refresh. The check
    # fails again at the next refresh: `test_conflict` evaluates the refresh two times.
    late = _fixed_model(IOM.DecisionModel, sys)
    _add_forecast!(sys, _add_component!(sys, "late"); name = "status", interval = Hour(6))
    @test_conflict ["late", "status", "Stored"] IOM.refresh_time_series!(late)
    IS.remove_time_series!(
        sys.data, IS.Deterministic, IS.get_component(IS.TestComponent, sys.data, "late"),
        "status")

    _add_forecast!(sys, owner; name = "status_actual")
    @test_conflict ["mutually exclusive", "set the model keyword", "Dict("] _fixed_model(
        IOM.DecisionModel, sys; names = names)
end

struct CheckedTemplate <: IOM.AbstractProblemTemplate end
IOM.finalize_template!(::CheckedTemplate, ::DataSystem) = nothing
IOM.get_network_model(::CheckedTemplate) = nothing
IOM.get_device_models(::CheckedTemplate) = Dict{Symbol, Any}()
IOM.get_service_models(::CheckedTemplate) = IOM.ServicesModelContainer()
const CHECKED_NAMES = Tuple{String, String}[]
IOM.fixed_series(::CheckedTemplate, ::DataSystem) = (
    IOM.FixedSeries(
        "status",
        owner -> false;
        check = (owner, name) -> push!(CHECKED_NAMES, (IS.get_name(owner), name)),
    ),
)

@testset "A type rule gets each owner of the stored name" begin
    sys = _static_system()
    _add_count!(sys, _add_component!(sys, "x"); name = "status_actual")
    empty!(CHECKED_NAMES)
    # The model does not read the series, and the rule still sees the owner.
    _fixed_model(
        IOM.EmulationModel, sys;
        names = Dict("status" => "status_actual"), template = CheckedTemplate())
    @test CHECKED_NAMES == [("x", "status_actual")]
end

@testset "A refresh reads the series that changed after the model read them" begin
    sys = _empty_system()
    a, b = (_add_component!(sys, name) for name in ("a", "b"))
    _add_forecast!(sys, a)
    model = IOM.DecisionModel{MockInvestProblem}(
        build_mock_invest_template(),
        sys,
        IOM.Settings(nothing);
        global_normalization_constant = 100.0,
        system_uuid = MOCK_SYSTEM_UUID,
    )
    container = IOM.get_optimization_container(model)
    IOM.set_time_steps!(container, 1:24)
    IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
    function refreshed(owner)
        IOM.refresh_time_series!(model)
        return IOM.has_model_series(container, owner, "ts")
    end

    @test !IOM.has_model_series(container, b, "ts")
    empty!(CATALOG_QUERIES)
    @test !refreshed(b)
    @test isempty(CATALOG_QUERIES)
    # Added.
    _add_forecast!(sys, b)
    @test refreshed(b)
    # Removed.
    IS.remove_time_series!(sys.data, IS.Deterministic, b, "ts")
    @test !refreshed(b)
    # A new owner id.
    @test refreshed(a)
    IS.assign_new_id!(sys.data, a)
    @test refreshed(a)
    # Moved: the counts of the System stay the same.
    IS.remove_time_series!(sys.data, IS.Deterministic, a, "ts")
    _add_forecast!(sys, b)
    @test refreshed(b)
    @test !refreshed(a)
    # Replaced: the series differs only in its values.
    function replace!(value)
        IS.remove_time_series!(sys.data, IS.Deterministic, b, "ts")
        data = IS.SortedDict(
            DateTime(2024, 1, 1) + Hour(12 * k) => fill(value, 24) for k in 0:2
        )
        series = IS.Deterministic(; name = "ts", resolution = Hour(1), data = data)
        IS.add_time_series!(sys.data, b, series)
        IOM.refresh_time_series!(model)
        return first(IOM.read_model_window!(container, b, "ts"))
    end
    @test refreshed(b)
    @test replace!(7.0) == 7.0
    # The refresh left no catalog row, only the reader of the read above.
    @test replace!(8.0) == 8.0
    @test refreshed(b)
    # The model keeps its settings, so it cannot read a series of another interval.
    IS.remove_time_series!(sys.data, IS.Deterministic, b, "ts")
    _add_forecast!(sys, b; interval = Hour(6))
    IOM.refresh_time_series!(model)
    @test_conflict ["b: the Deterministic forecast ts has the grid"] IOM.read_model_window!(
        container, b, "ts")
end

@testset "A refresh finds the first series of a fixed name after another read" begin
    sys = _empty_system()
    owner = _add_component!(sys, "x")
    _add_count!(sys, _add_component!(sys, "y"); name = "other")
    model = _fixed_model(IOM.EmulationModel, sys)
    container = IOM.get_optimization_container(model)
    @test isempty(IOM.get_series_owners(container, "status"))
    _add_count!(sys, owner; name = "status")
    # This read gives the cache its change count, after the series was added.
    IOM.has_model_series(container, owner, "status")
    IOM.refresh_time_series!(model)
    @test IS.get_name.(IOM.get_series_owners(container, "status")) == ["x"]
end

@testset "A name that a DeviceModel reads is not a key of the map" begin
    sys = _static_system()
    owner = _add_component!(sys, "x")
    _add_forecast!(sys, owner; name = "status")
    _add_forecast!(sys, owner; name = "status_actual")
    template = FixedTemplate(_named_template("status").devices)
    @test_conflict ["status", "DeviceModel", "also reads"] _fixed_model(
        IOM.DecisionModel, sys; names = Dict("status" => "status_actual"),
        template = template)
end

@testset "A component without the mapped name does not lose its data" begin
    sys = _static_system()
    both = _add_component!(sys, "both")
    _add_forecast!(sys, both; name = "status")
    _add_forecast!(sys, both; name = "status_actual")
    _add_forecast!(sys, _add_component!(sys, "lost"); name = "status")
    names = Dict("status" => "status_actual")
    @test_conflict ["lost", "status_actual"] _fixed_model(
        IOM.DecisionModel, sys; names = names)
    _add_forecast!(
        sys, IS.get_component(IS.TestComponent, sys.data, "lost");
        name = "status_actual")
    model = _fixed_model(IOM.DecisionModel, sys; names = names)
    container = IOM.get_optimization_container(model)
    @test length(IOM.get_series_owners(container, "status")) == 2
end

# A library outside of IOM adds its parameters with public names only.
struct MockSourceParameter <: IOM.VariableValueParameter end

@testset "A library adds its parameters" begin
    sys = _empty_system()
    owners = [_add_component!(sys, name) for name in ("a", "b")]
    # Both owners have the same data, so they share one row of the parameter array.
    foreach(owner -> _add_forecast!(sys, owner), owners)
    for recurrent in (false, true)
        container = _series_container(sys)
        container.built_for_recurrent_solves = recurrent
        IOM.set_time_steps!(container, 1:24)
        IOM.set_initial_time!(IOM.get_settings(container), DateTime(2024, 1, 1))
        IOM.add_time_series_parameters!(
            container, MockSeriesParameter, IS.TestComponent, "ts", owners, [2.0, 3.0];
            names = ["x", "y"])
        series = IOM.get_parameter(container, MockSeriesParameter, IS.TestComponent)
        values = IOM.get_parameter_array(series)
        @test length(axes(values, 1)) == 1
        @test IOM.jump_value.(values.data) == ones(1, 24)
        @test IOM.get_multiplier_array(series).data == repeat([2.0, 3.0], 1, 24)
        @test IOM.get_component_names(IOM.get_attributes(series)) == Set(["x", "y"])

        source = IOM.add_variable_value_parameter_container!(
            container, MockSourceParameter, IS.TestComponent,
            IOM.VariableKey(MockVoltageVariable, IS.TestComponent), ["a", "b"], 1:24)
        IOM.set_parameter_row!(container, MockSourceParameter, source, 1, 4.0, 1.0)
        IOM.set_parameter_row!(
            container, MockSourceParameter, source, 2, collect(1.0:24.0), -1.0)
        values = IOM.get_parameter_array(source)
        @test IOM.jump_value.(values["a", :].data) == fill(4.0, 24)
        @test IOM.jump_value.(values["b", :].data) == 1.0:24.0
        @test IOM.get_multiplier_array(source).data == repeat([1.0, -1.0], 1, 24)
    end
end

# The number of catalog rows that `f` decodes. Each query decodes each of its rows one time.
function _decoded_catalog_rows(f)
    row_type = typeof(IS.InfraStore.JSON.parse("{}"))
    count = Ref(0)
    @eval IS.InfraStore function _decode_metadata(r::$row_type)
        $count[] += 1
        return invoke(_decode_metadata, Tuple{AbstractDict}, r)
    end
    try
        Base.invokelatest(f)
    finally
        Base.delete_method(which(IS.InfraStore._decode_metadata, (row_type,)))
    end
    return count[]
end

@testset "A constructor reads each series name one time for the reader and for IOM" begin
    sys = _empty_system()
    for name in ("a", "b", "c")
        _add_forecast!(sys, _add_component!(sys, name); name = "status")
    end
    empty!(CATALOG_QUERIES)
    rows = _decoded_catalog_rows() do
        _fixed_model(IOM.DecisionModel, sys)
    end
    @test CATALOG_QUERIES == ["status", "zone"]
    @test rows == 2 * 3
end
