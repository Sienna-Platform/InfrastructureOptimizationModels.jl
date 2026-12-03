"""
Unit tests for duration constraints: each constraint container must be keyed by
the devices that have an initial condition in its own column (Task 2.14).
Previously both containers shared the up-column axis, causing KeyErrors or
permanently-#undef rows for asymmetric up/down ICs.
"""

function _make_duration_test_container(names, time_steps)
    mock_sys = MockSystem(100.0)
    settings = IOM.Settings(
        mock_sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = Dates.Hour(1),
        time_series_cache_size = 0,
    )
    container = IOM.OptimizationContainer(
        mock_sys,
        settings,
        nothing,
        MockDeterministic;
        mock_model_kwargs(mock_sys)...,
    )
    IOM.set_time_steps!(container, time_steps)
    jump_model = IOM.get_jump_model(container)
    for T in (IOM.OnVariable, IOM.StartVariable, IOM.StopVariable)
        var = IOM.add_variable_container!(container, T, MockThermalGen, names, time_steps)
        for name in names, t in time_steps
            var[name, t] = JuMP.@variable(jump_model, binary = true)
        end
    end
    return container
end

@testset "Duration constraints with asymmetric up/down ICs (Task 2.14)" begin
    time_steps = 1:4
    names = ["A", "B"]
    dev_a = make_mock_thermal("A")
    dev_b = make_mock_thermal("B")
    # A has only an up IC; B has only a down IC. The element type must be the
    # abstract InitialCondition to match the builders' Matrix{InitialCondition} signature.
    ics = IOM.InitialCondition[
        IOM.InitialCondition(MockInitialCondition, dev_a, 2.0) IOM.InitialCondition{
        MockInitialCondition,
        Nothing
    }(
        dev_a,
        nothing
    )
        IOM.InitialCondition{MockInitialCondition, Nothing}(dev_b, nothing) IOM.InitialCondition(
        MockInitialCondition,
        dev_b,
        3.0
    )
    ]
    duration_data = [(up = 2.0, down = 2.0), (up = 2.0, down = 2.0)]

    container = _make_duration_test_container(names, time_steps)
    IOM.device_duration_retrospective!(
        container,
        duration_data,
        ics,
        TestConstraintType,
        MockThermalGen,
    )
    con_up = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "up")
    con_down = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "dn")
    @test axes(con_up)[1] == ["A"]
    @test axes(con_down)[1] == ["B"]
    # Every container slot must be written — no #undef rows.
    @test all(i -> isassigned(con_up.data, i), eachindex(con_up.data))
    @test all(i -> isassigned(con_down.data, i), eachindex(con_down.data))

    container = _make_duration_test_container(names, time_steps)
    IOM.device_duration_look_ahead!(
        container,
        duration_data,
        ics,
        TestConstraintType,
        TestCostConstraint,
        MockThermalGen,
    )
    con_up = IOM.get_constraint(container, TestConstraintType, MockThermalGen)
    con_down = IOM.get_constraint(container, TestCostConstraint, MockThermalGen)
    @test axes(con_up)[1] == ["A"]
    @test axes(con_down)[1] == ["B"]
    @test all(i -> isassigned(con_up.data, i), eachindex(con_up.data))
    @test all(i -> isassigned(con_down.data, i), eachindex(con_down.data))

    container = _make_duration_test_container(names, time_steps)
    IOM.device_duration_parameters!(
        container,
        duration_data,
        ics,
        TestConstraintType,
        MockThermalGen,
    )
    con_up = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "up")
    con_down = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "dn")
    @test axes(con_up)[1] == ["A"]
    @test axes(con_down)[1] == ["B"]
    @test all(i -> isassigned(con_up.data, i), eachindex(con_up.data))
    @test all(i -> isassigned(con_down.data, i), eachindex(con_down.data))
end

@testset "Compact retrospective duration keeps the initial-condition term at t = T" begin
    time_steps = 1:4
    dev_a = make_mock_thermal("A")
    dev_b = make_mock_thermal("B")
    # A: on for 2 steps. B: off for 2 steps. Both need 10 steps; the horizon is 4.
    ics = IOM.InitialCondition[
        IOM.InitialCondition(MockInitialCondition, dev_a, 2.0) IOM.InitialCondition(
        MockInitialCondition,
        dev_a,
        0.0
    )
        IOM.InitialCondition(MockInitialCondition, dev_b, 0.0) IOM.InitialCondition(
        MockInitialCondition,
        dev_b,
        2.0
    )
    ]
    duration_data = [(up = 10.0, down = 10.0), (up = 10.0, down = 10.0)]
    container = _make_duration_test_container(["A", "B"], time_steps)
    IOM.device_duration_compact_retrospective!(
        container, duration_data, ics, TestConstraintType, MockThermalGen,
    )
    con_up = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "up")
    con_down = IOM.get_constraint(container, TestConstraintType, MockThermalGen, "dn")
    for t in time_steps
        # 1 + Σ v - u_t <= 0
        @test JuMP.normalized_rhs(con_up["A", t]) ≈ -1.0
        # 1 + Σ w + u_t <= 1
        @test JuMP.normalized_rhs(con_down["B", t]) ≈ 0.0
    end
end
