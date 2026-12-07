"""
Unit tests for proportional cost objective function construction.
Tests the functions in src/objective_function/proportional.jl using mock components.
"""

# Test-specific variable type
struct TestProportionalVariable <: InfrastructureOptimizationModels.VariableType end

# Test-specific formulation
struct TestProportionalFormulation <:
       InfrastructureOptimizationModels.AbstractDeviceFormulation end

# Stub: objective_function_multiplier returns 1.0 for test types
InfrastructureOptimizationModels.objective_function_multiplier(
    ::Type{TestProportionalVariable},
    ::Type{TestProportionalFormulation},
) = 1.0

# Interface implementations for mock types

# Non-time-varying proportional_cost: return the proportional_term from MockOperationCost
InfrastructureOptimizationModels.proportional_cost(
    op_cost::MockOperationCost,
    ::Type{TestProportionalVariable},
    d::MockThermalGen,
    ::Type{TestProportionalFormulation},
) = op_cost.proportional_term

# Time-varying proportional_cost: same value for all time steps (could vary if needed)
InfrastructureOptimizationModels.proportional_cost(
    ::InfrastructureOptimizationModels.OptimizationContainer,
    op_cost::MockOperationCost,
    ::Type{TestProportionalVariable},
    d::MockThermalGen,
    ::Type{TestProportionalFormulation},
    ::Int,
) = op_cost.proportional_term

# is_time_variant_proportional: return the is_time_variant flag from MockOperationCost
InfrastructureOptimizationModels.is_time_variant_proportional(op_cost::MockOperationCost) =
    op_cost.is_time_variant

# Helper to set up container with variables for devices
function setup_proportional_test_container(
    time_steps::UnitRange{Int},
    devices::Vector{MockThermalGen};
    resolution = Dates.Hour(1),
)
    sys = MockSystem(100.0)
    settings = InfrastructureOptimizationModels.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = resolution,
    )
    container = InfrastructureOptimizationModels.OptimizationContainer(
        settings,
        JuMP.Model(),
        MockDeterministic; mock_model_kwargs(sys)...,
    )
    InfrastructureOptimizationModels.set_time_steps!(container, time_steps)

    # Add variable container for all devices
    device_names = [get_name(d) for d in devices]
    var_container = InfrastructureOptimizationModels.add_variable_container!(
        container,
        TestProportionalVariable,
        MockThermalGen,
        device_names,
        time_steps,
    )

    # Populate with actual JuMP variables
    jump_model = InfrastructureOptimizationModels.get_jump_model(container)
    for name in device_names, t in time_steps
        var_container[name, t] = JuMP.@variable(
            jump_model,
            base_name = "TestProportional_$(name)_$(t)",
        )
    end

    return container
end

# Create a FlattenIteratorWrapper from a vector of devices
function make_device_iterator(devices::Vector{MockThermalGen})
    return IS.FlattenIteratorWrapper(MockThermalGen, Vector[devices])
end

# Mock that skips by the one-argument form but prices TestPricedVariable per variable type
struct MockSkipGen <: AbstractMockGenerator
    name::String
    operation_cost::MockOperationCost
end

struct TestPricedVariable <: InfrastructureOptimizationModels.VariableType end

get_name(g::MockSkipGen) = g.name
function IOM.add_proportional_cost_per_device!(
    container::IOM.OptimizationContainer,
    ::Type{U},
    g::MockSkipGen,
    ::Type{V},
) where {U <: IOM.VariableType, V <: IOM.AbstractDeviceFormulation}
    IOM.add_proportional_cost_to_objective!(container, U, g, g.operation_cost, V)
    return
end
function IOM.add_proportional_cost_maybe_time_variant_per_device!(
    container::IOM.OptimizationContainer,
    ::Type{U},
    g::MockSkipGen,
    ::Type{V},
) where {U <: IOM.VariableType, V <: IOM.AbstractDeviceFormulation}
    IOM.add_proportional_cost_maybe_time_variant_to_objective!(
        container, U, g, g.operation_cost, V)
    return
end
IOM.skip_proportional_cost(::MockSkipGen) = true
IOM.skip_proportional_cost(::MockSkipGen, ::Type{TestPricedVariable}) = false

IOM.objective_function_multiplier(
    ::Type{<:Union{TestProportionalVariable, TestPricedVariable}},
    ::Type{TestProportionalFormulation},
) = 1.0
IOM.proportional_cost(
    op_cost::MockOperationCost,
    ::Type{<:Union{TestProportionalVariable, TestPricedVariable}},
    ::MockSkipGen,
    ::Type{TestProportionalFormulation},
) = op_cost.proportional_term
IOM.proportional_cost(
    ::IOM.OptimizationContainer,
    op_cost::MockOperationCost,
    ::Type{<:Union{TestProportionalVariable, TestPricedVariable}},
    ::MockSkipGen,
    ::Type{TestProportionalFormulation},
    ::Int,
) = op_cost.proportional_term

function setup_skip_gen_container(time_steps::UnitRange{Int})
    sys = MockSystem(100.0)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = Dates.Hour(1),
    )
    container = IOM.OptimizationContainer(
        settings,
        JuMP.Model(),
        MockDeterministic;
        mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(container, time_steps)
    jump_model = IOM.get_jump_model(container)
    for V in (TestProportionalVariable, TestPricedVariable)
        var_container = IOM.add_variable_container!(
            container, V, MockSkipGen, ["gen1"], time_steps)
        for t in time_steps
            var_container["gen1", t] = JuMP.@variable(jump_model)
        end
    end
    add_test_expression!(
        container, IOM.ProductionCostExpression, MockSkipGen, ["gen1"], time_steps)
    return container
end

# Ramp slacks priced on mock thermals, to check they skip the step-length factor.
const _RAMP_SLACKS =
    (IOM.RateofChangeConstraintSlackUp, IOM.RateofChangeConstraintSlackDown)
IOM.proportional_cost(
    op_cost::MockOperationCost,
    ::Type{<:Union{_RAMP_SLACKS...}},
    ::MockThermalGen,
    ::Type{TestProportionalFormulation},
) = op_cost.proportional_term
IOM.objective_function_multiplier(
    ::Type{<:Union{_RAMP_SLACKS...}},
    ::Type{TestProportionalFormulation},
) = 1.0
IOM.proportional_cost(
    op_cost::MockOperationCost,
    ::Type{<:Union{_RAMP_SLACKS...}},
    ::MockSkipGen,
    ::Type{TestProportionalFormulation},
) = op_cost.proportional_term

@testset "Proportional Cost Objective Functions" begin
    @testset "add_proportional_cost! adds to invariant objective" begin
        time_steps = 1:3
        cost_value = 15.0
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost_value, false),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Verify costs are in invariant expression (not variant)
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            cost_value;
            variant = false,
        )

        # Verify variant expression has no terms
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            0.0;
            variant = true,
        )
    end

    @testset "add_proportional_cost! with zero cost skips device" begin
        time_steps = 1:2
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(0.0, false),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Both invariant and variant should have zero coefficients
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            0.0;
            variant = false,
        )
        @test count_objective_terms(container; variant = false) == 0
    end

    @testset "add_proportional_cost! with multiple devices" begin
        time_steps = 1:2
        cost1 = 10.0
        cost2 = 20.0
        device1 = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost1, false),
        )
        device2 = make_mock_thermal(
            "gen2";
            operation_cost = MockOperationCost(cost2, false),
        )
        devices = [device1, device2]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Verify each device has correct coefficients
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            cost1;
            variant = false,
        )
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen2",
            cost2;
            variant = false,
        )
    end

    @testset "add_proportional_cost_maybe_time_variant! - not time variant" begin
        time_steps = 1:3
        cost_value = 25.0
        # is_time_variant = false
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost_value, false),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost_maybe_time_variant!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Costs should be in invariant expression
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            cost_value;
            variant = false,
        )

        # Variant expression should have zero
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            0.0;
            variant = true,
        )
    end

    @testset "add_proportional_cost_maybe_time_variant! - time variant" begin
        time_steps = 1:3
        cost_value = 30.0
        # is_time_variant = true
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost_value, true),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost_maybe_time_variant!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Costs should be in variant expression (not invariant)
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            cost_value;
            variant = true,
        )

        # Invariant expression should have zero
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen1",
            0.0;
            variant = false,
        )
    end

    @testset "add_proportional_cost_maybe_time_variant! - mixed devices" begin
        time_steps = 1:2
        cost_invariant = 10.0
        cost_variant = 20.0

        device_invariant = make_mock_thermal(
            "gen_inv";
            operation_cost = MockOperationCost(cost_invariant, false),
        )
        device_variant = make_mock_thermal(
            "gen_var";
            operation_cost = MockOperationCost(cost_variant, true),
        )
        devices = [device_invariant, device_variant]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost_maybe_time_variant!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # device_invariant costs in invariant expression
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen_inv",
            cost_invariant;
            variant = false,
        )
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen_inv",
            0.0;
            variant = true,
        )

        # device_variant costs in variant expression
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen_var",
            cost_variant;
            variant = true,
        )
        @test verify_objective_coefficients(
            container,
            TestProportionalVariable,
            MockThermalGen,
            "gen_var",
            0.0;
            variant = false,
        )
    end

    @testset "add_proportional_cost_maybe_time_variant! with zero cost skips" begin
        time_steps = 1:2
        # Zero cost, even if marked as time variant
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(0.0, true),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost_maybe_time_variant!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Both should be zero - device was skipped
        @test count_objective_terms(container; variant = false) == 0
        @test count_objective_terms(container; variant = true) == 0
    end

    @testset "add_proportional_cost_maybe_time_variant! with skip_proportional_cost" begin
        # Override skip_proportional_cost for MockThermalGen
        IOM.skip_proportional_cost(::MockThermalGen) = true

        time_steps = 1:2
        cost_value = 15.0
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost_value, true),
        )
        devices = [device]
        container = setup_proportional_test_container(time_steps, devices)

        # Add ProductionCostExpression so add_cost_to_expression! has somewhere to write
        device_names = [get_name(d) for d in devices]
        add_test_expression!(
            container,
            IOM.ProductionCostExpression,
            MockThermalGen,
            device_names,
            time_steps,
        )

        devices_iter = make_device_iterator(devices)

        InfrastructureOptimizationModels.add_proportional_cost_maybe_time_variant!(
            container,
            TestProportionalVariable,
            devices_iter,
            TestProportionalFormulation,
        )

        # Cost should NOT be in the objective (skip_proportional_cost = true)
        @test count_objective_terms(container; variant = false) == 0
        @test count_objective_terms(container; variant = true) == 0

        # But should be in the ProductionCostExpression
        expr = IOM.get_expression(
            container, IOM.ProductionCostExpression, MockThermalGen)
        for t in time_steps
            @test JuMP.constant(expr["gen1", t]) ≈ cost_value
        end

        # A time-variant cost is variant in the expressions too, so a reset removes it.
        IOM.reset_variant_terms(IOM.get_objective_expression(container))
        for t in time_steps
            @test JuMP.constant(expr["gen1", t]) ≈ 0.0
        end

        # Reset to default
        IOM.skip_proportional_cost(::MockThermalGen) = false
    end

    @testset "skip_proportional_cost per variable type" begin
        time_steps = 1:2
        cost_value = 15.0
        device = MockSkipGen("gen1", MockOperationCost(cost_value, false))
        devices = IS.FlattenIteratorWrapper(MockSkipGen, Vector[[device]])
        for adder! in (
            IOM.add_proportional_cost!,
            IOM.add_proportional_cost_maybe_time_variant!,
        )
            container = setup_skip_gen_container(time_steps)
            adder!(
                container,
                TestProportionalVariable,
                devices,
                TestProportionalFormulation,
            )
            @test count_objective_terms(container; variant = false) == 0
            adder!(container, TestPricedVariable, devices, TestProportionalFormulation)
            @test count_objective_terms(container; variant = false) == length(time_steps)
            @test verify_objective_coefficients(
                container, TestPricedVariable, MockSkipGen, "gen1", cost_value)
            expr = IOM.get_expression(container, IOM.ProductionCostExpression, MockSkipGen)
            for t in time_steps
                @test JuMP.constant(expr["gen1", t]) ≈ cost_value
            end
        end
    end

    @testset "ramp slacks stay priced on skipped components" begin
        time_steps = 1:2
        cost_value = 15.0
        device = MockSkipGen("gen1", MockOperationCost(cost_value, false))
        devices = IS.FlattenIteratorWrapper(MockSkipGen, Vector[[device]])
        for V in _RAMP_SLACKS
            container = setup_skip_gen_container(time_steps)
            slack = IOM.add_variable_container!(
                container, V, MockSkipGen, ["gen1"], time_steps)
            for t in time_steps
                slack["gen1", t] = JuMP.@variable(IOM.get_jump_model(container))
            end
            IOM.add_proportional_cost!(container, V, devices, TestProportionalFormulation)
            @test verify_objective_coefficients(
                container, V, MockSkipGen, "gen1", cost_value)
            expr = IOM.get_expression(container, IOM.ProductionCostExpression, MockSkipGen)
            for t in time_steps
                @test JuMP.constant(expr["gen1", t]) == 0.0
            end
        end
    end

    @testset "proportional costs scale by the step length, ramp slacks do not" begin
        time_steps = 1:2
        cost_value = 15.0
        device = make_mock_thermal(
            "gen1";
            operation_cost = MockOperationCost(cost_value, false),
        )
        for (step, hours) in
            ((Dates.Hour(1), 1.0), (Dates.Minute(5), 5 / 60), (Dates.Hour(2), 2.0))
            container =
                setup_proportional_test_container(time_steps, [device]; resolution = step)
            @test IOM.get_resolution_in_hours(container) ≈ hours
            IOM.add_proportional_cost!(
                container,
                TestProportionalVariable,
                make_device_iterator([device]),
                TestProportionalFormulation,
            )
            @test verify_objective_coefficients(
                container, TestProportionalVariable, MockThermalGen, "gen1",
                cost_value * hours)
            for V in _RAMP_SLACKS
                slack = IOM.add_variable_container!(
                    container, V, MockThermalGen, ["gen1"], time_steps)
                for t in time_steps
                    slack["gen1", t] = JuMP.@variable(IOM.get_jump_model(container))
                end
                IOM.add_proportional_cost!(
                    container, V, make_device_iterator([device]),
                    TestProportionalFormulation)
                @test verify_objective_coefficients(
                    container, V, MockThermalGen, "gen1", cost_value)
            end
        end
    end
end

@testset "Skipped proportional cost is booked at active steps only" begin
    time_steps = 1:3
    cost_value = 15.0
    statuses = [1.0 0.0 0.5]
    device = MockSkipGen("gen1", MockOperationCost(cost_value, false))
    devices = IS.FlattenIteratorWrapper(MockSkipGen, Vector[[device]])
    for adder! in (
        IOM.add_proportional_cost!,
        IOM.add_proportional_cost_maybe_time_variant!,
    )
        container = setup_skip_gen_container(time_steps)
        set_test_statuses!(container, MockSkipGen, ["gen1"], statuses)
        adder!(container, TestProportionalVariable, devices, TestProportionalFormulation)
        @test count_objective_terms(container; variant = false) == 0
        expr = IOM.get_expression(container, IOM.ProductionCostExpression, MockSkipGen)
        for t in time_steps
            @test JuMP.constant(expr["gen1", t]) ≈ cost_value * statuses[1, t]
        end
    end
end

@testset "Skipped time-variant proportional cost follows status flips in place" begin
    time_steps = 1:3
    cost_value = 15.0
    device = MockSkipGen("gen1", MockOperationCost(cost_value, true))
    devices = IS.FlattenIteratorWrapper(MockSkipGen, Vector[[device]])
    add_cost!(container) = IOM.add_proportional_cost_maybe_time_variant!(
        container, TestProportionalVariable, devices, TestProportionalFormulation)
    function build(statuses)
        container = setup_skip_gen_container(time_steps)
        set_test_statuses!(container, MockSkipGen, ["gen1"], statuses)
        add_cost!(container)
        return container
    end
    ledger(container) = IOM.get_objective_expression(container).variant_expression_terms
    costs(container) =
        IOM.get_expression(container, IOM.ProductionCostExpression, MockSkipGen)

    container = build([1.0 0.0 1.0])
    @test length(ledger(container)) == 2
    @test JuMP.constant(costs(container)["gen1", 2]) == 0.0

    flipped = [0.0 1.0 1.0]
    IOM.reset_variant_terms(IOM.get_objective_expression(container))
    set_test_statuses!(container, MockSkipGen, ["gen1"], flipped)
    add_cost!(container)
    fresh = build(flipped)
    @test length(ledger(container)) == length(ledger(fresh)) == 2
    for t in time_steps
        entry, expected = costs(container)["gen1", t], costs(fresh)["gen1", t]
        @test JuMP.constant(entry) == JuMP.constant(expected) == cost_value * flipped[1, t]
        @test isempty(entry.terms) && isempty(expected.terms)
    end
end
