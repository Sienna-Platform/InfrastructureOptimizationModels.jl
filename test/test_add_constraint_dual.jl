"""
Unit tests for `add_constraint_dual!` and the `dual_assigned_later` trait.
"""

struct LaterDualConstraint <: IOM.ConstraintType end
IOM.dual_assigned_later(::Type{LaterDualConstraint}) = true

function _make_dual_container(sys, time_steps)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = Dates.Hour(1),
        time_series_cache_size = 0,
    )
    container = IOM.OptimizationContainer(
        settings,
        nothing,
        MockDeterministic;
        mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(container, time_steps)
    return container
end

function _fill_constraints!(container, ::Type{C}, names, time_steps) where {C}
    jump_model = IOM.get_jump_model(container)
    cons = IOM.add_constraints_container!(container, C, MockThermalGen, names, time_steps)
    for name in names, t in time_steps
        x = JuMP.@variable(jump_model)
        cons[name, t] = JuMP.@constraint(jump_model, x <= 1.0)
    end
    return
end

struct StepDualConstraint <: IOM.ConstraintType end
struct HorizonDualConstraint <: IOM.ConstraintType end
struct WindowDualConstraint <: IOM.ConstraintType end

@testset "add_constraint_dual! with dual_assigned_later" begin
    time_steps = 1:2
    bus = MockBus("bus1", 1, :PV)
    gen = MockThermalGen("A", true, bus, (min = 0.0, max = 1.0))
    sys = MockSystem(100.0)
    add_component!(sys, gen)
    names = [get_name(gen)]

    @testset "The device hook skips a later-assigned type" begin
        container = _make_dual_container(sys, time_steps)
        _fill_constraints!(container, TestConstraintType, names, time_steps)
        model = IOM.DeviceModel(
            MockThermalGen,
            TestDeviceFormulation;
            duals = [TestConstraintType, LaterDualConstraint],
        )
        IOM.add_constraint_dual!(container, sys, model)
        duals = IOM.get_duals(container)
        @test haskey(duals, IOM.ConstraintKey(TestConstraintType, MockThermalGen))
        @test !haskey(duals, IOM.ConstraintKey(LaterDualConstraint, MockThermalGen))
        @test (LaterDualConstraint, MockThermalGen) in IOM.get_deferred_duals(container)

        # The build check errors while no pass assigned the deferred dual.
        @test_throws ErrorException IOM.check_optimization_container(container)

        # The later pass assigns the dual once the rows exist.
        _fill_constraints!(container, LaterDualConstraint, names, time_steps)
        IOM.assign_dual_variable!(
            container,
            LaterDualConstraint,
            [gen],
            TestDeviceFormulation,
        )
        @test haskey(duals, IOM.ConstraintKey(LaterDualConstraint, MockThermalGen))
        IOM.check_optimization_container(container)
        @test true
    end

    @testset "A dual has every axis of its dense constraint" begin
        container = _make_dual_container(sys, time_steps)
        jump_model = IOM.get_jump_model(container)
        cons = IOM.add_constraints_container!(
            container, StepDualConstraint, MockThermalGen, names, time_steps, 1:3,
        )
        for name in names, t in time_steps, j in 1:3
            x = JuMP.@variable(jump_model)
            cons[name, t, j] = JuMP.@constraint(jump_model, x <= 1.0)
        end
        model = IOM.DeviceModel(
            MockThermalGen,
            TestDeviceFormulation;
            duals = [StepDualConstraint],
        )
        IOM.add_constraint_dual!(container, sys, model)
        dual =
            IOM.get_duals(container)[IOM.ConstraintKey(StepDualConstraint, MockThermalGen)]
        @test axes(dual) == axes(cons)
    end

    # A container with `last_axis` as its last axis and one constraint per cell.
    function container_with_last_axis(
        ::Type{C},
        last_axis;
        component = MockThermalGen,
    ) where {C}
        container = _make_dual_container(sys, time_steps)
        jump_model = IOM.get_jump_model(container)
        cons = IOM.add_constraints_container!(container, C, component, names, last_axis)
        for name in names, w in last_axis
            x = JuMP.@variable(jump_model)
            cons[name, w] = JuMP.@constraint(jump_model, x <= 1.0)
        end
        return (container, cons)
    end

    @testset "A dual with no axis equal to the time steps is rejected" begin
        key = IOM.ConstraintKey(HorizonDualConstraint, MockThermalGen)
        device_model = IOM.DeviceModel(
            MockThermalGen,
            TestDeviceFormulation;
            duals = [HorizonDualConstraint],
        )
        for (last_axis, shown) in (
            (["horizon"], "[\"horizon\"]"),
            (1:1, "[1]"),
            ([1], "[1]"),
            (1:3, "[1, 2, 3]"),
        )
            (container, _) = container_with_last_axis(HorizonDualConstraint, last_axis)
            for assign in (
                () -> IOM.add_constraint_dual!(container, sys, device_model),
                () -> IOM.assign_dual_variable!(
                    container,
                    HorizonDualConstraint,
                    [gen],
                    TestDeviceFormulation,
                ),
            )
                thrown = @test_throws ArgumentError assign()
                message = sprint(showerror, thrown.value)
                @test occursin(
                    "DeviceModel{MockThermalGen, TestDeviceFormulation}",
                    message,
                )
                @test occursin(IOM.encode_key_as_string(key), message)
                @test occursin("axes after its rows are $shown", message)
                @test occursin("The model has 2 time steps", message)
                @test occursin("writes a dual per model time step", message)
                @test occursin("Remove HorizonDualConstraint from `duals`", message)
            end
            @test !haskey(IOM.get_duals(container), key)
        end
    end

    @testset "A long last axis is summarized" begin
        (container, _) = container_with_last_axis(HorizonDualConstraint, 1:10)
        thrown = @test_throws ArgumentError IOM.assign_dual_variable!(
            container,
            HorizonDualConstraint,
            [gen],
            TestDeviceFormulation,
        )
        @test occursin(
            "axes after its rows are 10 values starting [1, 2, 3]",
            sprint(showerror, thrown.value),
        )
    end

    @testset "The network and service labels name the model" begin
        (container, _) = container_with_last_axis(HorizonDualConstraint, ["horizon"])
        thrown = @test_throws ArgumentError IOM.assign_dual_variable!(
            container,
            HorizonDualConstraint,
            [gen],
            MockNetworkContainer(TestPowerModel),
        )
        @test startswith(
            sprint(showerror, thrown.value),
            "ArgumentError: MockNetworkContainer{TestPowerModel}: a dual was requested",
        )

        (container, _) = container_with_last_axis(
            HorizonDualConstraint,
            ["horizon"];
            component = MockReserve{MockUp},
        )
        service_model = IOM.ServiceModel(
            MockReserve{MockUp},
            MockReserveFormulation;
            duals = [HorizonDualConstraint],
        )
        thrown = @test_throws ArgumentError IOM.add_constraint_dual!(
            container,
            sys,
            service_model,
        )
        @test startswith(
            sprint(showerror, thrown.value),
            "ArgumentError: ServiceModel{MockReserve, MockReserveFormulation}: a dual " *
            "was requested",
        )
    end

    @testset "A dual with an axis equal to the time steps keeps its axes" begin
        for last_axis in (1:2, [1, 2])
            (container, cons) = container_with_last_axis(WindowDualConstraint, last_axis)
            model = IOM.DeviceModel(
                MockThermalGen,
                TestDeviceFormulation;
                duals = [WindowDualConstraint],
            )
            IOM.add_constraint_dual!(container, sys, model)
            dual = IOM.get_duals(container)[IOM.ConstraintKey(
                WindowDualConstraint,
                MockThermalGen,
            )]
            @test axes(dual) == axes(cons)
        end
    end

    @testset "The default trait still fails on a missing container" begin
        container = _make_dual_container(sys, time_steps)
        model = IOM.DeviceModel(
            MockThermalGen,
            TestDeviceFormulation;
            duals = [TestConstraintType],
        )
        @test_throws IS.InvalidValue IOM.add_constraint_dual!(container, sys, model)
    end
end
