using DataStructures: SortedDict

struct TSInterfaceTemplate <: IOM.AbstractProblemTemplate end
IOM.finalize_template!(::TSInterfaceTemplate, args...) = nothing
IOM.get_network_model(::TSInterfaceTemplate) = nothing
IOM.get_device_models(::TSInterfaceTemplate) = IOM.DevicesModelContainer()
IOM.get_service_models(::TSInterfaceTemplate) = IOM.ServicesModelContainer()

struct TSInterfaceProblem <: IOM.AbstractOptimizationProblem end

@testset "A DecisionModel reader reads at the model resolution" begin
    # The same forecast name exists at two resolutions.
    data = IS.SystemData()
    component = IS.TestComponent("c", 5)
    IS.add_component!(data, component)
    t0 = Dates.DateTime("2020-01-01")
    make(resolution, values) = IS.Deterministic(;
        name = "ts",
        resolution = resolution,
        data = SortedDict(
            t0 => values,
            t0 + Dates.Hour(1) => values,
        ),
    )
    IS.add_time_series!(data, component, make(Dates.Hour(1), [1.0, 2.0, 3.0, 4.0]))
    IS.add_time_series!(
        data,
        component,
        make(Dates.Minute(30), [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]),
    )

    sys = MockSystem(100.0, false)
    sys.time_series[:data] = data
    model = IOM.DecisionModel{TSInterfaceProblem}(
        TSInterfaceTemplate(),
        sys;
        resolution = Dates.Hour(1), mock_model_kwargs(sys)...,
    )
    reader = IOM.get_time_series_reader!(model, IS.Deterministic, "ts")
    IS.read_forecast_window!(reader, t0)
    index = IS.get_forecast_entry_index(reader, component)
    @test IS.get_forecast_window(reader, index) == [1.0, 2.0, 3.0, 4.0]
end

function _reader_model(series::IS.SingleTimeSeries)
    data = IS.SystemData()
    component = IS.TestComponent("c", 5)
    IS.add_component!(data, component)
    IS.add_time_series!(data, component, series)
    IS.transform_single_time_series!(
        data,
        IS.DeterministicSingleTimeSeries,
        Dates.Hour(4),
        Dates.Hour(1),
    )
    sys = MockSystem(100.0, false)
    sys.time_series[:data] = data
    return IOM.DecisionModel{TSInterfaceProblem}(
        TSInterfaceTemplate(),
        sys;
        resolution = Dates.Hour(1), mock_model_kwargs(sys)...,
    )
end

_is_lazy_view(::PermutedDimsArray) = true
_is_lazy_view(::AbstractArray) = false

@testset "A model builds each time series reader once and drops it with the cache" begin
    t0 = Dates.DateTime("2020-01-01")
    model = _reader_model(
        IS.SingleTimeSeries(;
            name = "ts",
            data = IOM.TS.TimeArray(t0 .+ Dates.Hour.(0:5), collect(1.0:6.0)),
        ),
    )

    reader = @inferred IOM.get_time_series_reader!(
        model,
        IS.DeterministicSingleTimeSeries,
        "ts",
    )
    @test IOM.get_time_series_reader!(model, IS.DeterministicSingleTimeSeries, "ts") ===
          reader
    IS.read_forecast_window!(reader, t0 + Dates.Hour(1))
    @test IS.get_forecast_window(reader, 1) == [2.0, 3.0, 4.0, 5.0]

    static = @inferred IOM.get_time_series_reader!(model, IS.SingleTimeSeries, "ts")
    IS.read_static_time_series_values!(static, t0 + Dates.Hour(2))
    @test IS.get_static_time_series_value(static, 1) == 3.0

    IOM.empty_time_series_cache!(model)
    @test IOM.get_time_series_reader!(model, IS.DeterministicSingleTimeSeries, "ts") !==
          reader
end

@testset "A model's readers hand back multi-dimensional values as lazy views" begin
    t0 = Dates.DateTime("2020-01-01")
    m = reshape(collect(1.0:18.0), 6, 3)
    model = _reader_model(
        IS.SingleTimeSeries(
            "m",
            t0,
            Dates.Hour(1),
            m;
            value_axes = [IS.TimeSeriesAxis("bus", [1, 2, 3])],
        ),
    )

    reader = IOM.get_time_series_reader!(model, IS.DeterministicSingleTimeSeries, "m")
    for t in 1:2
        IS.read_forecast_window!(reader, t0 + Dates.Hour(t))
        window = IS.get_forecast_window(reader, 1)
        @test _is_lazy_view(window)
        @test window == m[(t + 1):(t + 4), :]
    end

    static = IOM.get_time_series_reader!(model, IS.SingleTimeSeries, "m")
    for t in 2:3
        IS.read_static_time_series_values!(static, t0 + Dates.Hour(t))
        values = IS.get_static_time_series_group_values(static, 1)
        @test _is_lazy_view(values)
        @test values == m[(t + 1):(t + 1), :]
    end
end

@testset "A model's forecast reader follows the model interval" begin
    t0 = Dates.DateTime("2020-01-01")
    values = collect(1.0:24.0)
    data = IS.SystemData()
    component = IS.TestComponent("c", 5)
    IS.add_component!(data, component)
    IS.add_time_series!(
        data,
        component,
        IS.SingleTimeSeries(;
            name = "ts",
            data = IOM.TS.TimeArray(t0 .+ Dates.Hour.(0:23), values),
        ),
    )
    # One series at two intervals, as the auto-transform leaves it.
    for interval in (Dates.Hour(1), Dates.Hour(2))
        IS.transform_single_time_series!(
            data,
            IS.DeterministicSingleTimeSeries,
            Dates.Hour(4),
            interval;
            delete_existing = false,
        )
    end
    sys = MockSystem(100.0, false)
    sys.time_series[:data] = data

    for (interval, count) in ((Dates.Hour(1), 21), (Dates.Hour(2), 11))
        model = IOM.DecisionModel{TSInterfaceProblem}(
            TSInterfaceTemplate(),
            sys;
            resolution = Dates.Hour(1),
            interval = interval,
            mock_model_kwargs(sys)...,
        )
        reader = IOM.get_time_series_reader!(model, IS.DeterministicSingleTimeSeries, "ts")
        timeline = IS.get_forecast_reader_timeline(reader)
        @test timeline.interval == interval
        @test timeline.count == count
        IS.read_forecast_window!(reader, t0 + Dates.Hour(2))
        @test IS.get_forecast_window(reader, 1) == values[3:6]
    end

    # Without an interval the reader cannot pick one of the two timelines.
    unset = IOM.DecisionModel{TSInterfaceProblem}(
        TSInterfaceTemplate(),
        sys;
        resolution = Dates.Hour(1),
        mock_model_kwargs(sys)...,
    )
    @test_throws Exception IOM.get_time_series_reader!(
        unset,
        IS.DeterministicSingleTimeSeries,
        "ts",
    )
end

@testset "A copied container starts with an empty time series reader cache" begin
    t0 = Dates.DateTime("2020-01-01")
    model = _reader_model(
        IS.SingleTimeSeries(;
            name = "ts",
            data = IOM.TS.TimeArray(t0 .+ Dates.Hour.(0:5), collect(1.0:6.0)),
        ),
    )
    IOM.get_time_series_reader!(model, IS.SingleTimeSeries, "ts")
    container = IOM.get_optimization_container(model)
    cache = IOM.get_time_series_reader_cache(container)
    @test IOM.has_system(cache)
    @test !isempty(IOM.get_readers(cache))
    copied = IOM.get_time_series_reader_cache(deepcopy(container))
    @test !IOM.has_system(copied)
    @test isempty(IOM.get_readers(copied))
    # the original keeps its system and readers
    @test IOM.has_system(cache)
    @test !isempty(IOM.get_readers(cache))
end
