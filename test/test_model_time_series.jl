struct DataSystem <: IS.InfrastructureSystemsContainer
    data::IS.SystemData
end

for f in (
    :get_forecast_summary_table,
    :derive_forecast_parameters,
    :build_forecast_window_reader,
    :get_static_time_series_summary_table,
    :list_time_series_metadata,
)
    @eval IS.$f(sys::DataSystem, args...; kwargs...) = IS.$f(sys.data, args...; kwargs...)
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

    # A single window has a stored interval of zero.
    single = _transform!(_static_system(), Hour(48), Hour(48))
    parameters = IOM.get_time_series_parameters(_decide(single))
    @test (parameters.interval, parameters.count) == (_ms(Hour(0)), 1)

    # The rows of the model interval win over the zero-interval rows.
    both = _transform!(single, Hour(12), Hour(12))
    parameters = IOM.get_time_series_parameters(_decide(both; interval = Hour(12)))
    @test (parameters.horizon, parameters.count) == (_ms(Hour(12)), 4)
end

function _series_container(; resolution = Hour(1), interval = Hour(12))
    mock = MockSystem(100.0)
    settings = IOM.Settings(mock; resolution = resolution, interval = interval)
    return IOM.OptimizationContainer(
        settings, JuMP.Model(), _decide(_forecast_system(Hour(12)));
        mock_model_kwargs(mock)...)
end

@testset "Catalog helpers follow the stored data of each owner" begin
    sys = _empty_system()
    forecast, static, both, mixed =
        (_add_component!(sys, n) for n in ("forecast", "static", "both", "mixed"))
    _add_forecast!(sys, forecast)
    _add_static!(sys, static)
    _add_forecast!(sys, both)
    _add_static!(sys, both)
    _add_forecast!(sys, mixed)
    _add_static!(sys, mixed; resolution = Minute(30))
    container = _series_container()
    IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
    one(owner) =
        IOM.get_model_series_metadata(container, owner, IOM.DecisionSeriesType, "ts")
    all_of(owners) =
        IOM.get_model_series_metadata(container, owners, IOM.DecisionSeriesType, "ts")
    type_of(md) = nameof(IS.get_time_series_type(md))
    key_of(md) = IOM.get_model_series_key(container, md)

    absent = _add_component!(sys, "absent")
    rows = all_of([forecast, static, mixed, absent])
    @test type_of(rows[IS.get_id(forecast)]) == :Deterministic
    @test type_of(rows[IS.get_id(static)]) == :SingleTimeSeries
    @test type_of(rows[IS.get_id(mixed)]) == :Deterministic
    @test !haskey(rows, IS.get_id(absent))
    @test isempty(all_of(IS.TestComponent[]))
    @test_throws r"mutually exclusive" all_of([forecast, both])
    @test_throws r"mutually exclusive" one(both)

    # An emulation model reads the static series of each owner.
    rows = IOM.get_model_series_metadata(
        container, [forecast, static, both], IS.SingleTimeSeries, "ts")
    @test sort(collect(keys(rows))) == sort(IS.get_id.([static, both]))

    # The rows of another resolution give no series.
    wrong = _series_container(; resolution = Minute(5))
    IOM.set_system!(IOM.get_time_series_reader_cache(wrong), sys)
    @test isempty(
        IOM.get_model_series_metadata(
            wrong, [forecast, static], IOM.DecisionSeriesType, "ts"),
    )

    # Two owners that share data have one row key.
    twin = _add_component!(sys, "twin")
    _add_static!(sys, twin)
    rows = all_of([static, twin])
    @test key_of(rows[IS.get_id(static)]) == key_of(rows[IS.get_id(twin)])
    @test key_of(rows[IS.get_id(static)]) == IS.get_data_hash(rows[IS.get_id(static)])

    # One static array at two starts gives two row keys: the values differ at each step.
    early = _add_component!(sys, "early")
    _add_static!(sys, early; start = DateTime(2023, 12, 31))
    rows = all_of([static, early])
    @test key_of(rows[IS.get_id(early)]) != key_of(rows[IS.get_id(static)])
    @test endswith(key_of(rows[IS.get_id(early)]), "@2023-12-31T00:00:00")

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
    @test_throws ArgumentError all_of([featured])

    short = _add_component!(sys, "short")
    _add_static!(sys, short; len = 30)
    empty!(IOM.get_readers(IOM.get_time_series_reader_cache(container)))
    check(owners, name) = IOM.check_series_coverage(container, owners, name)
    @test isnothing(check([static, absent], "ts"))
    @test isnothing(check([static], "no_series"))
    @test_throws r"does not cover" check([static, short], "ts")

    # A name that only other components have builds no reader.
    empty!(IOM.get_readers(IOM.get_time_series_reader_cache(container)))
    _add_static!(sys, _add_component!(sys, "outsider"); name = "outside", len = 30)
    @test isnothing(check([static, absent], "outside"))
    @test isempty(IOM.get_readers(IOM.get_time_series_reader_cache(container)))
end

@testset "A model reads the stored series of each owner" begin
    sys = _empty_system()
    forecast = _add_component!(sys, "forecast")
    _add_forecast!(sys, forecast)
    static = _add_component!(sys, "static")
    _add_static!(sys, static)
    container = _series_container()
    IOM.set_system!(IOM.get_time_series_reader_cache(container), sys)
    for (owner, series_type) in
        ((forecast, IS.Deterministic), (static, IS.SingleTimeSeries))
        series = IOM.get_model_series(container, owner, IOM.DecisionSeriesType, "ts")
        @test nameof(typeof(series)) == nameof(series_type)
        md = IOM.get_model_series_metadata(
            container, owner, IOM.DecisionSeriesType, "ts")
        @test nameof(IS.get_time_series_type(md)) == nameof(series_type)
        wrong = _series_container(; resolution = Minute(5))
        @test_throws ArgumentError IOM.get_model_series(
            wrong, owner, IOM.DecisionSeriesType, "ts")
        @test_throws ArgumentError IOM.get_model_series_metadata(
            wrong, owner, IOM.DecisionSeriesType, "ts")
    end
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
    container = _series_container(; resolution = Minute(5))
    @test_throws ["load", "ts", "Available", "Probabilistic"] IOM.list_model_series_metadata(
        container, owner, IOM.DecisionSeriesType, "ts")
    @test isempty(
        IOM.list_model_series_metadata(
            container, owner, IOM.DecisionSeriesType, "absent"),
    )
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
IOM.get_branch_models(::MockInvestTemplate) = Dict{Symbol, Any}()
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
