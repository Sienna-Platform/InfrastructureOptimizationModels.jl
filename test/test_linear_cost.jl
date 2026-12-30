"""
Tests for `add_linear_cost!` and `add_unused_limit!` with mock devices and public names.
Each coefficient is computed by hand.
"""

struct TestLinearFormulation <: IOM.AbstractDeviceFormulation end
struct TestLimitParameter <: IOM.TimeSeriesParameter end

# A must-run device has no on variable.
IOM.skip_variable(
    ::Type{IOM.OnVariable},
    d::MockThermalGen,
    ::Type{TestLinearFormulation},
) = d.must_run

IOM.get_variable_upper_bound(
    ::Type{TestCostVariable},
    ::MockThermalGen,
    ::Type{TestLinearFormulation},
) = 50.0

# A device that has its variable and whose cost is fixed, except for `TestShutDownVariable`.
struct MockFixedCostGen <: AbstractMockGenerator
    name::String
end
get_name(g::MockFixedCostGen) = g.name
IOM.skip_proportional_cost(
    ::MockFixedCostGen, ::Type{<:Union{IOM.OnVariable, TestStartVariable}}) = true

# A container with the variable `U` of each device and the cost expressions.
function setup_linear_cost_container(
    devices::Vector{D},
    ::Type{U};
    time_steps = 1:3,
    expressions = (IOM.StartUpCostExpression, IOM.ProductionCostExpression),
) where {D, U <: IOM.VariableType}
    container = make_test_container(time_steps)
    names = [get_name(d) for d in devices]
    variable = IOM.add_variable_container!(container, U, D, names, time_steps)
    for name in names, t in time_steps
        variable[name, t] = JuMP.@variable(IOM.get_jump_model(container))
    end
    for E in expressions
        add_test_expression!(container, E, D, names, time_steps)
    end
    return container
end

invariant_coefficient(container, variable) = JuMP.coefficient(
    IOM.get_invariant_terms(IOM.get_objective_expression(container)), variable)
variant_coefficient(container, variable) = JuMP.coefficient(
    IOM.get_variant_terms(IOM.get_objective_expression(container)), variable)

function entry(container, ::Type{E}, ::Type{D}, name, t) where {E, D}
    return IOM.get_expression(container, E, D)[name, t]
end

@testset "add_linear_cost! with a constant rate" begin
    devices = [make_mock_thermal("gen1"), make_mock_thermal("gen2")]
    prices = Dict("gen1" => 10.0, "gen2" => -4.0)
    container = setup_linear_cost_container(devices, TestStartVariable)

    IOM.add_linear_cost!(
        container, TestStartVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression,
    ) do d
        return prices[get_name(d)]
    end

    variable = IOM.get_variable(container, TestStartVariable, MockThermalGen)
    for name in ("gen1", "gen2"), t in 1:3
        v = variable[name, t]
        @test invariant_coefficient(container, v) == prices[name]
        @test variant_coefficient(container, v) == 0.0
        # `StartUpCostExpression` is a part of the production cost.
        for E in (IOM.StartUpCostExpression, IOM.ProductionCostExpression)
            expression = entry(container, E, MockThermalGen, name, t)
            @test JuMP.coefficient(expression, v) == prices[name]
        end
    end
end

@testset "add_linear_cost! keeps a quadratic objective term" begin
    devices = [make_mock_thermal("gen1"), make_mock_thermal("gen2")]
    container = setup_linear_cost_container(devices, TestStartVariable)
    variable = IOM.get_variable(container, TestStartVariable, MockThermalGen)
    p = variable["gen1", 1]

    # The quadratic term replaces the objective object between the two devices.
    IOM.add_linear_cost!(
        container, TestStartVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression,
    ) do d
        get_name(d) == "gen2" &&
            IOM.add_to_objective_invariant_expression!(container, 1.0 * p^2)
        return 2.0
    end

    objective = IOM.get_invariant_terms(IOM.get_objective_expression(container))
    @test JuMP.coefficient(objective, p, p) == 1.0
    for name in ("gen1", "gen2"), t in 1:3
        @test JuMP.coefficient(objective, variable[name, t]) == 2.0
    end
end

@testset "add_linear_cost! leaves a zero rate out" begin
    devices = [make_mock_thermal("gen1")]
    container = setup_linear_cost_container(devices, TestStartVariable)
    IOM.add_linear_cost!(
        _ -> 0.0, container, TestStartVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression)
    @test count_objective_terms(container) == 0
    @test isempty(
        entry(container, IOM.StartUpCostExpression, MockThermalGen, "gen1", 1).terms)
end

@testset "add_linear_cost! with a rate from a parameter" begin
    devices = [make_mock_thermal("gen1"), make_mock_thermal("gen2")]
    container = setup_linear_cost_container(devices, TestStartVariable)
    parameter = add_test_parameter!(
        container, IOM.StartupCostParameter, MockThermalGen, ["gen1"], 1:3,
        [5.0 0.0 8.0])
    IOM.set_multiplier!(parameter, 2.0, "gen1", 3)

    # One call has a device with a series rate and a device with a constant rate.
    IOM.add_linear_cost!(
        container, TestStartVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression,
    ) do d
        get_name(d) == "gen2" && return 4.0
        return IOM.ParameterRate(IOM.StartupCostParameter, -2.0)
    end

    variable = IOM.get_variable(container, TestStartVariable, MockThermalGen)
    for (t, rate) in enumerate((-10.0, 0.0, -32.0))
        v = variable["gen1", t]
        @test variant_coefficient(container, v) == rate
        @test invariant_coefficient(container, v) == 0.0
        @test variant_coefficient(container, variable["gen2", t]) == 0.0
        @test invariant_coefficient(container, variable["gen2", t]) == 4.0
        for E in (IOM.StartUpCostExpression, IOM.ProductionCostExpression)
            expression = entry(container, E, MockThermalGen, "gen1", t)
            @test JuMP.coefficient(expression, v) == rate
        end
    end

    # A reset removes only the terms of the parameter from the expressions.
    IOM.reset_variant_terms(IOM.get_objective_expression(container))
    for E in (IOM.StartUpCostExpression, IOM.ProductionCostExpression)
        series = entry(container, E, MockThermalGen, "gen1", 1)
        @test JuMP.coefficient(series, variable["gen1", 1]) == 0.0
        constant = entry(container, E, MockThermalGen, "gen2", 1)
        @test JuMP.coefficient(constant, variable["gen2", 1]) == 4.0
    end
end

@testset "add_linear_cost! reads one stage of a tuple parameter" begin
    devices = [make_mock_thermal("gen1")]
    container = setup_linear_cost_container(devices, TestStartVariable; time_steps = 1:2)
    add_test_parameter!(
        container, IOM.StartupCostParameter, MockThermalGen, ["gen1"], 1:2, [0.0 0.0])
    key = IOM.ParameterKey(IOM.StartupCostParameter, MockThermalGen)
    delete!(IOM.get_parameters(container), key)
    attributes = IOM.CostFunctionAttributes{NTuple{3, Float64}}(
        (), IOM.SOSStatusVariable.NO_VARIABLE, false)
    parameter = IOM.add_param_container_shared_axes!(
        container, key, attributes, NTuple{3, Float64}, ["gen1"], 1:2)
    for t in 1:2
        IOM.get_parameter_array(parameter)["gen1", t] = (1.0t, 2.0t, 3.0t)
        IOM.get_multiplier_array(parameter)["gen1", t] = 1.0
    end

    IOM.add_linear_cost!(
        container, TestStartVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression,
    ) do _
        return IOM.ParameterRate(IOM.StartupCostParameter, 10.0, stages -> stages[2])
    end

    variable = IOM.get_variable(container, TestStartVariable, MockThermalGen)
    @test variant_coefficient(container, variable["gen1", 1]) == 20.0
    @test variant_coefficient(container, variable["gen1", 2]) == 40.0
end

@testset "add_linear_cost! books the cost of a device that is always on" begin
    devices = [make_mock_thermal("gen1"; must_run = true)]
    # No variable: `skip_variable` removes it.
    container = make_test_container(1:3)
    IOM.add_variable_container!(
        container, IOM.OnVariable, MockThermalGen, String[], 1:3)
    add_test_expression!(
        container, IOM.ProductionCostExpression, MockThermalGen, ["gen1"], 1:3)
    set_test_statuses!(container, MockThermalGen, ["gen1"], [1.0 0.0 0.5])

    IOM.add_linear_cost!(
        _ -> 30.0, container, IOM.OnVariable, devices, TestLinearFormulation,
        IOM.ProductionCostExpression)

    @test count_objective_terms(container) == 0
    for (t, cost) in enumerate((30.0, 0.0, 15.0))
        expression =
            entry(container, IOM.ProductionCostExpression, MockThermalGen, "gen1", t)
        @test JuMP.constant(expression) == cost
    end
end

@testset "add_linear_cost! books a fixed cost, priced by variable type" begin
    devices = [MockFixedCostGen("gen1")]
    container = setup_linear_cost_container(
        devices, TestStartVariable;
        expressions = (IOM.FixedCostExpression, IOM.ProductionCostExpression))
    add_test_parameter!(
        container, IOM.StartupCostParameter, MockFixedCostGen, ["gen1"], 1:3,
        [5.0 6.0 7.0])
    set_test_statuses!(container, MockFixedCostGen, ["gen1"], [1.0 0.0 1.0])
    add_cost!() =
        IOM.add_linear_cost!(
            container, TestStartVariable, devices, TestLinearFormulation,
            IOM.FixedCostExpression,
        ) do _
            return IOM.ParameterRate(IOM.StartupCostParameter, 1.0)
        end
    fixed(t) = entry(container, IOM.FixedCostExpression, MockFixedCostGen, "gen1", t)
    production(t) =
        entry(container, IOM.ProductionCostExpression, MockFixedCostGen, "gen1", t)
    objective = IOM.get_objective_expression(container)

    add_cost!()
    @test count_objective_terms(container; variant = true) == 0
    @test [JuMP.constant(fixed(t)) for t in 1:3] == [5.0, 0.0, 7.0]
    @test [JuMP.constant(production(t)) for t in 1:3] == [5.0, 0.0, 7.0]
    # A constant-only variant cost counts as a variant term.
    @test IOM.has_variant_terms(objective)

    # The booked cost of a parameter is variant: an update writes it again.
    IOM.reset_variant_terms(objective)
    @test [JuMP.constant(fixed(t)) for t in 1:3] == [0.0, 0.0, 0.0]
    @test [JuMP.constant(production(t)) for t in 1:3] == [0.0, 0.0, 0.0]
    @test !IOM.has_variant_terms(objective)
    set_test_statuses!(container, MockFixedCostGen, ["gen1"], [0.0 1.0 1.0])
    add_cost!()
    @test [JuMP.constant(fixed(t)) for t in 1:3] == [0.0, 6.0, 7.0]

    # The same device prices `TestShutDownVariable`.
    priced = setup_linear_cost_container(devices, TestShutDownVariable)
    IOM.add_linear_cost!(
        _ -> 3.0, priced, TestShutDownVariable, devices, TestLinearFormulation,
        IOM.StartUpCostExpression)
    @test count_objective_terms(priced) == 3
end

@testset "add_linear_cost! prices ramp slacks of an always-on device" begin
    devices = [MockFixedCostGen("gen1")]
    for U in (IOM.RateofChangeConstraintSlackUp, IOM.RateofChangeConstraintSlackDown)
        container = setup_linear_cost_container(devices, U)
        IOM.add_linear_cost!(
            _ -> 3.0, container, U, devices, TestLinearFormulation,
            IOM.ProductionCostExpression)
        @test count_objective_terms(container) == 3
    end
end

@testset "add_linear_cost! prices an expression at the given steps" begin
    devices = [make_mock_thermal("gen1")]
    container = setup_linear_cost_container(
        devices, TestCostVariable;
        expressions = (IOM.FuelConsumptionExpression, IOM.FuelCostExpression),
    )
    power = IOM.get_variable(container, TestCostVariable, MockThermalGen)
    consumption =
        IOM.get_expression(container, IOM.FuelConsumptionExpression, MockThermalGen)
    for t in 1:3
        JuMP.add_to_expression!(consumption["gen1", t], 6.0, power["gen1", t])
    end
    add_test_parameter!(
        container, IOM.FuelCostParameter, MockThermalGen, ["gen1"], 1:3, [4.0 8.0 2.0])

    IOM.add_linear_cost!(
        container, IOM.FuelConsumptionExpression, devices, TestLinearFormulation,
        IOM.FuelCostExpression; time_steps = 2:3,
    ) do _
        return IOM.ParameterRate(IOM.FuelCostParameter, 1.0)
    end

    @test variant_coefficient(container, power["gen1", 1]) == 0.0
    @test variant_coefficient(container, power["gen1", 2]) == 48.0
    @test variant_coefficient(container, power["gen1", 3]) == 12.0
    expression = entry(container, IOM.FuelCostExpression, MockThermalGen, "gen1", 2)
    @test JuMP.coefficient(expression, power["gen1", 2]) == 48.0
end

@testset "add_linear_cost! uses the steps of the variable" begin
    devices = [make_mock_thermal("gen1")]
    container = make_test_container(1:3)
    variable = IOM.add_variable_container!(
        container, TestCostVariable, MockThermalGen, ["gen1"], [3])
    variable["gen1", 3] = JuMP.@variable(IOM.get_jump_model(container))
    IOM.add_linear_cost!(
        _ -> 7.0, container, TestCostVariable, devices, TestLinearFormulation,
        IOM.ProductionCostExpression)
    @test invariant_coefficient(container, variable["gen1", 3]) == 7.0
end

@testset "add_linear_cost! of a service" begin
    devices = [make_mock_thermal("gen1"), make_mock_thermal("gen2")]
    service = MockReserve{MockUp}("reserve", 0.0, [])
    container = make_test_container(1:2)
    key_type = IOM.ComponentPairKey{MockThermalGen, MockReserve{MockUp}}
    variable = IOM.add_variable_container!(
        container, TestCostVariable, key_type, String[], String[], Int[]; sparse = true,
    )
    for d in devices, t in 1:2
        variable["reserve", get_name(d), t] = JuMP.@variable(IOM.get_jump_model(container))
    end

    IOM.add_linear_cost!(container, TestCostVariable, devices, service) do d
        get_name(d) == "gen2" && return 0.0
        return 2.5
    end

    for t in 1:2
        @test invariant_coefficient(container, variable[("reserve", "gen1", t)]) == 2.5
        @test invariant_coefficient(container, variable[("reserve", "gen2", t)]) == 0.0
    end
end

struct TestUnusedLimit <: IOM.ExpressionType end

@testset "add_unused_limit!" begin
    devices = [
        make_mock_thermal("series"),
        make_mock_thermal("static"),
        make_mock_thermal("free"),
    ]
    container = setup_linear_cost_container(
        devices, TestCostVariable; expressions = (IOM.CurtailmentCostExpression,))
    # Only one device has a row in the parameter.
    parameter = IOM.add_time_series_parameter_container!(
        container, TestLimitParameter, MockThermalGen, MockDeterministic, "limit",
        ["row"], ["series"], (), 1:3)
    IOM.add_component_name!(IOM.get_attributes(parameter), "series", "row")
    for (t, limit) in enumerate((20.0, 30.0, 40.0))
        IOM.get_parameter_array(parameter)["row", t] = limit
        IOM.get_multiplier_array(parameter)["series", t] = 1.0
    end
    set_test_statuses!(container, MockThermalGen, ["static"], [1.0 0.0 1.0])
    rates = Dict("series" => 2.0, "static" => 3.0, "free" => 0.0)

    IOM.add_unused_limit!(
        container, TestUnusedLimit, TestCostVariable, TestLimitParameter, devices,
        TestLinearFormulation)
    IOM.add_linear_cost!(
        container, TestUnusedLimit, devices, TestLinearFormulation,
        IOM.CurtailmentCostExpression,
    ) do d
        return rates[get_name(d)]
    end

    variable = IOM.get_variable(container, TestCostVariable, MockThermalGen)
    for (name, limits) in (("series", [20.0, 30.0, 40.0]), ("static", [50.0, 0.0, 50.0]))
        for t in 1:3
            expression = entry(
                container, IOM.CurtailmentCostExpression, MockThermalGen, name, t)
            @test JuMP.constant(expression) == rates[name] * limits[t]
            active = !iszero(limits[t])
            coefficient = -rates[name] * active
            @test JuMP.coefficient(expression, variable[name, t]) == coefficient
            @test invariant_coefficient(container, variable[name, t]) == coefficient
        end
    end
    objective = IOM.get_invariant_terms(IOM.get_objective_expression(container))
    @test JuMP.constant(objective) == 2.0 * 90.0 + 3.0 * 100.0
    @test invariant_coefficient(container, variable["free", 1]) == 0.0
end
