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

    @testset "A constraint with no time axis has no per-step dual" begin
        container = _make_dual_container(sys, time_steps)
        jump_model = IOM.get_jump_model(container)
        cons = IOM.add_constraints_container!(
            container, HorizonDualConstraint, MockThermalGen, names, ["horizon"],
        )
        for name in names
            x = JuMP.@variable(jump_model)
            cons[name, "horizon"] = JuMP.@constraint(jump_model, x <= 1.0)
        end
        model = IOM.DeviceModel(
            MockThermalGen,
            TestDeviceFormulation;
            duals = [HorizonDualConstraint],
        )
        key = IOM.ConstraintKey(HorizonDualConstraint, MockThermalGen)
        for assign in (
            () -> IOM.add_constraint_dual!(container, sys, model),
            () -> IOM.assign_dual_variable!(
                container,
                HorizonDualConstraint,
                [gen],
                TestDeviceFormulation,
            ),
        )
            thrown = @test_throws ArgumentError assign()
            message = sprint(showerror, thrown.value)
            @test occursin("DeviceModel{MockThermalGen, TestDeviceFormulation}", message)
            @test occursin(IOM.encode_key_as_string(key), message)
            @test occursin("no time axis", message)
            @test occursin("per-step dual", message)
        end
        @test !haskey(IOM.get_duals(container), key)
    end

    @testset "A constraint with an integer window axis keeps its dual" begin
        for window_axis in (1:2, [1, 2])
            container = _make_dual_container(sys, time_steps)
            jump_model = IOM.get_jump_model(container)
            cons = IOM.add_constraints_container!(
                container, WindowDualConstraint, MockThermalGen, names, window_axis,
            )
            for name in names, w in window_axis
                x = JuMP.@variable(jump_model)
                cons[name, w] = JuMP.@constraint(jump_model, x <= 1.0)
            end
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
