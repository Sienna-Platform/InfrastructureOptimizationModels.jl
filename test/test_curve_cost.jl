"""
Tests for `add_curve_cost!` with mock devices and public names. Each coefficient is
computed by hand.
"""

# A device with a minimum output of 0.2 p.u. and its own variables in commitment.
struct MockCurveGen <: AbstractMockGenerator
    name::String
end
get_name(g::MockCurveGen) = g.name

struct TestCurveCommitment <: IOM.AbstractDeviceFormulation end
struct MockNoInputAtZero <: IOM.AbstractDirectCostSense end
IOM.prices_input_at_zero(::MockNoInputAtZero) = false
struct MockNoMinimumVom <: IOM.AbstractDirectCostSense end
IOM.prices_vom_below_minimum(::MockNoMinimumVom) = false

IOM.uses_commitment_variables(::Type{MockCurveGen}) = true
IOM.uses_commitment_formulation(::Type{TestCurveCommitment}) = true
IOM.get_pwl_anchor_points(
    container::IOM.OptimizationContainer,
    ::MockCurveGen,
    ::Type{IOM.PowerAboveMinimumVariable},
) = fill(0.2, length(IOM.get_time_steps(container)))

# Blocks: the curve starts at zero output, so the link row has no offset.
IOM.has_pwl_offset(
    ::Type{MockCurveGen},
    ::Type{IOM.ActivePowerVariable},
    ::Type{TestCurveCommitment},
) = false
IOM.get_pwl_anchor_points(
    container::IOM.OptimizationContainer,
    ::MockCurveGen,
    ::Type{IOM.ActivePowerVariable},
) = zeros(length(IOM.get_time_steps(container)))
IOM.get_pwl_offset_multipliers(
    container::IOM.OptimizationContainer,
    ::MockCurveGen,
    ::Type{IOM.ActivePowerVariable},
    ::Type{TestCurveCommitment},
) = zeros(length(IOM.get_time_steps(container)))

# A container with the variable `U`, the on variable and the expressions of `device`.
function setup_curve_container(device, ::Type{U}; expressions) where {U}
    time_steps = 1:2
    container = make_test_container(time_steps)
    name = get_name(device)
    D = typeof(device)
    for V in (U, IOM.OnVariable)
        variable = IOM.add_variable_container!(container, V, D, [name], time_steps)
        for t in time_steps
            variable[name, t] = JuMP.@variable(IOM.get_jump_model(container))
        end
    end
    for E in expressions
        add_test_expression!(container, E, D, [name], time_steps)
    end
    return container
end

function add_mock_curve!(container, ::Type{U}, device, curve, sense, vom_rate) where {U}
    IOM.add_curve_cost!(container, U, [device], TestCurveCommitment) do _
        return IOM.CurveCost(sense, curve, 1.0, vom_rate)
    end
    return
end

linear_curve(proportional) = IS.CostCurve(
    IS.InputOutputCurve(IS.LinearFunctionData(proportional, 0.0)), IS.SystemBaseUnit())

# Fuel at 2 $/MMBtu.
fuel_curve(function_data) = IS.EnergyInputCurve(
    IS.InputOutputCurve(function_data), IS.SystemBaseUnit(), IS.CommodityUnits.MMBtu,
    2.0, IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL)

function var_of(container, ::Type{V}, t) where {V}
    return IOM.get_variable(container, V, MockCurveGen)["g", t]
end

function coefficient_in(container, ::Type{E}, variable, t) where {E}
    return JuMP.coefficient(
        IOM.get_expression(container, E, MockCurveGen)["g", t], variable)
end

objective_coefficient(container, variable) = JuMP.coefficient(
    IOM.get_invariant_terms(IOM.get_objective_expression(container)), variable)

@testset "add_curve_cost!: the VOM cost of a linear curve" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable;
        expressions = (
            IOM.FuelCostExpression, IOM.VOMCostExpression, IOM.ProductionCostExpression,
        ),
    )
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device, linear_curve(10.0),
        IOM.DirectCostSense(), 3.0)
    for t in 1:2
        p = var_of(container, IOM.ActivePowerVariable, t)
        @test coefficient_in(container, IOM.FuelCostExpression, p, t) == 10.0
        @test coefficient_in(container, IOM.VOMCostExpression, p, t) == 3.0
        @test coefficient_in(container, IOM.ProductionCostExpression, p, t) == 13.0
        @test objective_coefficient(container, p) == 13.0
    end
end

@testset "add_curve_cost!: the output below the minimum is priced on the status" begin
    device = MockCurveGen("g")
    for (sense, vom_on_minimum) in
        ((IOM.DirectCostSense(), 0.2 * 3.0), (MockNoMinimumVom(), 0.0))
        container = setup_curve_container(
            device, IOM.PowerAboveMinimumVariable;
            expressions = (IOM.FuelCostExpression, IOM.VOMCostExpression),
        )
        add_mock_curve!(
            container, IOM.PowerAboveMinimumVariable, device, linear_curve(10.0), sense,
            3.0)
        for t in 1:2
            on = var_of(container, IOM.OnVariable, t)
            # 10 $/p.u.h * 0.2 p.u. and, for the VOM, 3 * 0.2.
            @test coefficient_in(container, IOM.FuelCostExpression, on, t) == 2.0
            @test coefficient_in(container, IOM.VOMCostExpression, on, t) ≈ vom_on_minimum
            @test objective_coefficient(container, on) ≈ 2.0 + vom_on_minimum
        end
    end
end

@testset "add_curve_cost!: a quadratic term is not possible above the minimum" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.PowerAboveMinimumVariable; expressions = ())
    curve = IS.CostCurve(
        IS.InputOutputCurve(IS.QuadraticFunctionData(1.0, 2.0, 0.0)),
        IS.SystemBaseUnit())
    @test_throws IS.ConflictingInputsError add_mock_curve!(
        container, IOM.PowerAboveMinimumVariable, device, curve, IOM.DirectCostSense(),
        0.0)
end

@testset "add_curve_cost!: the input at zero output" begin
    device = MockCurveGen("g")
    expressions = (IOM.FuelConsumptionExpression, IOM.FuelCostExpression)
    curve = fuel_curve(IS.LinearFunctionData(4.0, 5.0))
    for (sense, at_zero) in ((IOM.DirectCostSense(), 5.0), (MockNoInputAtZero(), 0.0))
        container = setup_curve_container(device, IOM.ActivePowerVariable; expressions)
        add_mock_curve!(container, IOM.ActivePowerVariable, device, curve, sense, 0.0)
        for t in 1:2
            on = var_of(container, IOM.OnVariable, t)
            p = var_of(container, IOM.ActivePowerVariable, t)
            # Price 2: the input of 5 at zero output costs 10, the slope of 4 costs 8.
            @test coefficient_in(
                container, IOM.FuelConsumptionExpression, on, t) == at_zero
            @test coefficient_in(container, IOM.FuelCostExpression, on, t) == 2 * at_zero
            @test coefficient_in(container, IOM.FuelCostExpression, p, t) == 8.0
        end
    end
end

@testset "add_curve_cost!: the blocks of a device for a service" begin
    time_steps = 1:2
    container = make_test_container(time_steps)
    device = make_mock_thermal("gen1")
    service = MockReserve{MockUp}("svc", 0.0, [])
    key_type = IOM.ComponentPairKey{MockThermalGen, MockReserve{MockUp}}
    award = IOM.add_variable_container!(
        container, TestCostVariable, key_type, String[], String[], Int[]; sparse = true,
    )
    for t in time_steps
        award["svc", "gen1", t] = JuMP.@variable(IOM.get_jump_model(container))
    end
    # Two blocks of 10 MW and 20 MW at 3 and 5 $/MWh, then at 7 and 9 $/MWh.
    axes_ = (["gen1"], 1:3, time_steps)
    breakpoints = JuMP.Containers.DenseAxisArray(
        reshape([0.0, 10.0, 30.0, 0.0, 10.0, 30.0], 1, 3, 2), axes_...)
    slopes = JuMP.Containers.DenseAxisArray(
        reshape([3.0, 5.0, 7.0, 9.0], 1, 2, 2), ["gen1"], 1:2, time_steps)

    IOM.add_curve_cost!(container, TestCostVariable, [device], service) do _
        return IOM.CurveCost(
            PrefixedSense(), IOM.ParameterCurve(breakpoints, slopes), 100.0, 0.0)
    end

    blocks = IOM.get_variable(container, PrefixedBlockVariable, MockThermalGen)
    variant = IOM.get_variant_terms(IOM.get_objective_expression(container))
    # 100 MW system base: a slope of 3 $/MWh is 300 $/p.u.h.
    for (t, expected) in ((1, (300.0, 500.0)), (2, (700.0, 900.0))), k in 1:2
        @test JuMP.coefficient(variant, blocks["svc", "gen1", k, t]) == expected[k]
    end
end

function block_of(container, k, t)
    return IOM.get_variable(container, MockCostBlockVariable, MockCurveGen)["g", k, t]
end

function weight_of(container, i, t)
    return IOM.get_variable(
        container, IOM.PiecewiseLinearCostVariable, MockCurveGen)[
        "g",
        i,
        t,
    ]
end

variant_coefficient(container, variable) = JuMP.coefficient(
    IOM.get_variant_terms(IOM.get_objective_expression(container)), variable)

@testset "add_curve_cost!: constant blocks" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable; expressions = (IOM.ProductionCostExpression,))
    curve = IS.CostCurve(
        IS.PiecewiseIncrementalCurve(0.0, [0.0, 0.5, 1.0], [10.0, 20.0]),
        IS.SystemBaseUnit())
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device, curve, MockCostSense(), 0.0)
    for t in 1:2, (k, slope) in enumerate((10.0, 20.0))
        block = block_of(container, k, t)
        @test objective_coefficient(container, block) == slope
        @test coefficient_in(container, IOM.ProductionCostExpression, block, t) == slope
    end
end

@testset "add_curve_cost!: blocks from a series" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable; expressions = (IOM.ProductionCostExpression,))
    setup_delta_pwl_parameters!(
        container, MockCurveGen, ["g"], reshape([[3.0, 5.0], [7.0, 9.0]], 1, 2),
        reshape([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]], 1, 2), 1:2)
    curve = IS.CostCurve(
        IS.TimeSeriesPiecewiseIncrementalCurve(
            IS.TimeSeriesKey{IS.Deterministic{IS.PiecewiseStepData}}(1),
            IS.TimeSeriesKey{IS.Deterministic{Float64}}(2),
            IS.TimeSeriesKey{IS.Deterministic{Float64}}(3)),
        IS.SystemBaseUnit())
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device, curve, MockCostSense(), 0.0)
    for (t, slopes) in ((1, (3.0, 5.0)), (2, (7.0, 9.0))), k in 1:2
        @test variant_coefficient(container, block_of(container, k, t)) == slopes[k]
    end
end

@testset "add_curve_cost!: an empty curve adds nothing with skip_empty_curves" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable; expressions = (IOM.ProductionCostExpression,))
    curve = IS.CostCurve(
        IS.PiecewiseIncrementalCurve(0.0, [0.0, 0.0], [10.0]), IS.SystemBaseUnit())
    IOM.add_curve_cost!(
        container, IOM.ActivePowerVariable, [device], TestCurveCommitment;
        skip_empty_curves = true) do _
        return IOM.CurveCost(MockCostSense(), curve, 1.0, 0.0)
    end
    @test !IOM.has_container_key(container, MockCostBlockVariable, MockCurveGen)
    @test !IOM.has_container_key(container, MockCostBlockConstraint, MockCurveGen)
end

@testset "add_curve_cost!: an average rate curve is priced as its points" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable; expressions = (IOM.FuelCostExpression,))
    # 5 at 0.5 p.u., then average rates of 12 and 14: 12 at 1 p.u. and 28 at 2 p.u.
    curve = IS.CostCurve(
        IS.PiecewiseAverageCurve(5.0, [0.5, 1.0, 2.0], [12.0, 14.0]),
        IS.SystemBaseUnit())
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device, curve, IOM.DirectCostSense(), 0.0)
    for t in 1:2, (i, cost) in enumerate((5.0, 12.0, 28.0))
        weight = weight_of(container, i, t)
        @test objective_coefficient(container, weight) == cost
        @test coefficient_in(container, IOM.FuelCostExpression, weight, t) == cost
    end
end

@testset "add_curve_cost!: points with a price series" begin
    device = MockCurveGen("g")
    expressions = (
        IOM.FuelConsumptionExpression, IOM.FuelCostExpression,
        IOM.ProductionCostExpression,
    )
    container = setup_curve_container(device, IOM.ActivePowerVariable; expressions)
    add_test_parameter!(
        container, IOM.FuelCostParameter, MockCurveGen, ["g"], 1:2, [2.0 3.0])
    curve = IS.EnergyInputCurve(;
        value_curve = IS.InputOutputCurve(
            IS.PiecewiseLinearData([(0.0, 1.0), (1.0, 4.0), (2.0, 10.0)])),
        power_units = IS.SystemBaseUnit(),
        energy_input_units = IS.CommodityUnits.MMBtu,
        energy_input_cost_time_series = IS.TimeSeriesKey{IS.Deterministic{Float64}}(7),
        energy_input_cost_units = IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu,
        energy_input_type = IS.EnergyInputType.FUEL)
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device, curve, IOM.DirectCostSense(), 0.0)

    function check_prices(prices)
        for (t, price) in enumerate(prices), (i, input) in enumerate((1.0, 4.0, 10.0))
            weight = weight_of(container, i, t)
            @test coefficient_in(
                container, IOM.FuelConsumptionExpression, weight, t) == input
            @test variant_coefficient(container, weight) == input * price
            @test objective_coefficient(container, weight) == 0.0
            for E in (IOM.FuelCostExpression, IOM.ProductionCostExpression)
                @test coefficient_in(container, E, weight, t) == input * price
            end
        end
    end
    check_prices((2.0, 3.0))

    # An update resets the variant terms and prices the consumption again.
    prices = IOM.get_parameter_array(container, IOM.FuelCostParameter, MockCurveGen)
    prices["g", 1] = 5.0
    prices["g", 2] = 7.0
    IOM.reset_variant_terms(IOM.get_objective_expression(container))
    IOM.add_linear_cost!(
        _ -> IOM.ParameterRate(IOM.FuelCostParameter, 1.0), container,
        IOM.FuelConsumptionExpression, [device], TestCurveCommitment,
        IOM.FuelCostExpression)
    check_prices((5.0, 7.0))
end
