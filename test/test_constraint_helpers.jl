@testset "get_minutes_per_period reads the container resolution in minutes" begin
    mock_sys = MockSystem(100.0)
    function minutes_container(resolution)
        settings = IOM.Settings(
            mock_sys;
            horizon = Dates.Hour(2),
            resolution = resolution,
            time_series_cache_size = 0,
        )
        return IOM.OptimizationContainer(
            settings, nothing, MockDeterministic; mock_model_kwargs(mock_sys)...)
    end
    for (resolution, minutes) in
        ((Dates.Hour(1), 60.0), (Dates.Minute(5), 5.0), (Dates.Minute(1), 1.0))
        container = minutes_container(resolution)
        @test_logs IOM.get_minutes_per_period(container)
        result = IOM.get_minutes_per_period(container)
        @test result isa Float64
        @test result ≈ minutes
    end
    container = minutes_container(Dates.Second(30))
    result = @test_logs (:warn, r"under 1-minute resolutions") IOM.get_minutes_per_period(
        container,
    )
    @test result isa Float64
    @test result ≈ 0.5
    @test Base.isexported(IOM, :get_minutes_per_period)
    @test Base.Docs.hasdoc(IOM, :get_minutes_per_period)
end

@testset "Row helpers" begin
    jump_model = JuMP.Model()
    x = JuMP.@variable(jump_model)
    y = JuMP.@variable(jump_model)
    z = JuMP.@variable(jump_model)
    names, time_steps = ["A"], 1:2
    new_rows() = DenseAxisArray{JuMP.ConstraintRef}(undef, names, time_steps)
    coefficient = JuMP.normalized_coefficient

    @testset "range rows" begin
        for (dir, bound, set) in (
            (IOM.LowerBound(), 1.0, MOI.GreaterThan(1.0)),
            (IOM.UpperBound(), 3.0, MOI.LessThan(3.0)),
        )
            rows = new_rows()
            IOM.add_range_bound_constraint!(dir, jump_model, rows, "A", 1, x, bound)
            @test JuMP.constraint_object(rows["A", 1]).set == set
            IOM.add_range_bound_constraint!(dir, jump_model, rows, "A", 2, x, bound, z)
            @test coefficient(rows["A", 2], x) == 1.0
            @test coefficient(rows["A", 2], z) == -bound
            @test JuMP.normalized_rhs(rows["A", 2]) == 0.0
        end
    end

    @testset "ramp rows" begin
        limits = (up = 0.5, down = 0.25)
        slack = (up = 0.0, down = 0.0)
        current = (up = x, down = x)
        cons = (up = new_rows(), down = new_rows())
        IOM.add_ramp_constraint_pair!(
            jump_model, cons, "A", 1, current, y, limits, 60.0, slack)
        IOM.add_ramp_constraint_startstop_pair!(
            jump_model, cons, "A", 2, current, y, limits, 60.0,
            (up = 2.0 * z, down = 4.0 * z), slack)
        for t in time_steps
            @test coefficient(cons.up["A", t], x) == 1.0
            @test coefficient(cons.up["A", t], y) == -1.0
            @test JuMP.normalized_rhs(cons.up["A", t]) == 30.0
            @test coefficient(cons.down["A", t], x) == -1.0
            @test coefficient(cons.down["A", t], y) == 1.0
            @test JuMP.normalized_rhs(cons.down["A", t]) == 15.0
        end
        @test coefficient(cons.up["A", 1], z) == 0.0
        @test coefficient(cons.up["A", 2], z) == -2.0
        @test coefficient(cons.down["A", 2], z) == -4.0
    end
end
