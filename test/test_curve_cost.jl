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

IOM.uses_commitment_variables(::Type{MockCurveGen}, ::Type{TestCurveCommitment}) = true
IOM.get_pwl_anchor_points(
    container::IOM.OptimizationContainer,
    ::MockCurveGen,
    ::Type{IOM.PowerAboveMinimumVariable},
) = fill(0.2, length(IOM.get_time_steps(container)))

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
    container = setup_curve_container(
        device, IOM.PowerAboveMinimumVariable;
        expressions = (IOM.FuelCostExpression, IOM.VOMCostExpression),
    )
    add_mock_curve!(
        container, IOM.PowerAboveMinimumVariable, device, linear_curve(10.0),
        IOM.DirectCostSense(), 3.0)
    for t in 1:2
        on = var_of(container, IOM.OnVariable, t)
        # 10 $/p.u.h * 0.2 p.u. and, for the VOM, 3 * 0.2.
        @test coefficient_in(container, IOM.FuelCostExpression, on, t) == 2.0
        @test coefficient_in(container, IOM.VOMCostExpression, on, t) ≈ 0.6
        @test objective_coefficient(container, on) ≈ 2.6
    end
end

@testset "add_curve_cost!: a quadratic term is not possible above the minimum" begin
    device = MockCurveGen("g")
    data = IS.QuadraticFunctionData(1.0, 2.0, 3.0)
    with_series = IS.EnergyInputCurve(
        IS.InputOutputCurve(data), IS.SystemBaseUnit(), IS.CommodityUnits.MMBtu,
        IS.TimeSeriesKey{IS.Deterministic{Float64}}(1),
        IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL)
    money = IS.CostCurve(IS.InputOutputCurve(data), IS.SystemBaseUnit())
    for curve in (money, fuel_curve(data), with_series)
        container = setup_curve_container(
            device, IOM.PowerAboveMinimumVariable;
            expressions = (IOM.FuelConsumptionExpression,))
        @test_throws IS.ConflictingInputsError add_mock_curve!(
            container, IOM.PowerAboveMinimumVariable, device, curve,
            IOM.DirectCostSense(), 0.0)
        # The check runs before the first write.
        on = var_of(container, IOM.OnVariable, 1)
        @test iszero(coefficient_in(container, IOM.FuelConsumptionExpression, on, 1))
    end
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

# The breakpoint and the slope parameters of `sense`, with room for two blocks.
function add_curve_parameters!(container, sense, ::Type{D}, names; meta = "") where {D}
    return map((
        (IOM.get_breakpoint_parameter(sense), 1:3), (IOM.get_slope_parameter(sense), 1:2),
    )) do (P, blocks)
        return IOM.add_cost_function_parameter_container!(
            container, P, D, (IOM.get_block_variable(sense),), names, blocks,
            IOM.get_time_steps(container); meta = meta)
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
    curves = [
        IS.PiecewiseStepData([0.0, 10.0, 30.0], [3.0, 5.0]),
        IS.PiecewiseStepData([0.0, 10.0, 30.0], [7.0, 9.0]),
    ]
    breakpoints, slopes =
        add_curve_parameters!(container, MockCostSense(), key_type, ["gen1"]; meta = "svc")
    for (P, parameter) in
        ((MockCostBreakpointParameter, breakpoints), (MockCostSlopeParameter, slopes))
        IOM.set_parameter_rows!(_ -> curves => 1.0, container, P, parameter, ["gen1"])
    end
    get_curve =
        _ -> IOM.CurveCost(
            PrefixedSense(), IOM.ParameterCurve(breakpoints, slopes), 100.0, 0.0)
    IOM.add_curve_cost!(get_curve, container, TestCostVariable, [device], service)

    blocks = IOM.get_variable(container, PrefixedBlockVariable, MockThermalGen)
    variant() = IOM.get_variant_terms(IOM.get_objective_expression(container))
    # 100 MW system base: a slope of 3 $/MWh is 300 $/p.u.h.
    for (t, expected) in ((1, (300.0, 500.0)), (2, (700.0, 900.0))), k in 1:2
        @test JuMP.coefficient(variant(), blocks["svc", "gen1", k, t]) == expected[k]
    end

    IOM.cost_function_unsynch(container)
    curves = fill(IS.PiecewiseStepData([0.0, 40.0, 50.0], [1.0, 2.0]), 2)
    IOM.set_parameter_rows!(
        _ -> curves, container, MockCostBreakpointParameter, breakpoints, ["gen1"])
    IOM.set_parameter_rows!(
        _ -> curves, container, MockCostSlopeParameter, slopes, ["gen1"])
    IOM.update_curve_cost!(get_curve, container, TestCostVariable, [device], service)
    widths = IOM.get_constraint(container, PrefixedWidthConstraint, MockThermalGen)
    for t in time_steps
        @test JuMP.coefficient(variant(), blocks["svc", "gen1", 1, t]) == 100.0
        @test JuMP.coefficient(variant(), blocks["svc", "gen1", 2, t]) == 200.0
        # Blocks of 40 MW and 10 MW.
        @test JuMP.normalized_rhs(widths["svc", "gen1", 1, t]) ≈ 0.4
        @test JuMP.normalized_rhs(widths["svc", "gen1", 2, t]) ≈ 0.1
    end
end

# A library whose pump bids blocks above a minimum of 0.2 p.u. Its link row holds the offset
# on the on variable.
struct MockBidPump <: AbstractMockDevice
    name::String
end
IOM.get_name(p::MockBidPump) = p.name
IOM.pwl_offset_kind(
    ::Type{MockBidPump}, ::Type{<:IOM.VariableType}, ::Type{TestCurveCommitment}) =
    IOM.OnVariablePWLOffset()
IOM.get_pwl_anchor_points(
    container::IOM.OptimizationContainer, ::MockBidPump, ::Type{<:IOM.VariableType}) =
    fill(0.2, length(IOM.get_time_steps(container)))

pump_curve(p::MockBidPump) = pump_curve(Val(Symbol(p.name)))
pump_curve(::Val{:series}) = IOM.CurveCost(
    MockBenefitSense(),
    IS.CostCurve(
        IS.TimeSeriesPiecewiseIncrementalCurve(
            IS.TimeSeriesKey{IS.Deterministic{IS.PiecewiseStepData}}(1), nothing,
            nothing),
        IS.NaturalUnit(),
    ),
    100.0,
    0.0,
)
pump_curve(::Val{:static}) = IOM.CurveCost(
    MockBenefitSense(),
    IS.CostCurve(
        IS.PiecewiseIncrementalCurve(0.0, [20.0, 40.0], [8.0]), IS.NaturalUnit()),
    100.0,
    0.0,
)

function write_pump_window!(container, row)
    for P in (MockBenefitBreakpointParameter, MockBenefitSlopeParameter)
        parameter = IOM.get_parameter(container, P, MockBidPump)
        IOM.set_parameter_rows!(
            _ -> row, container, P, parameter, [1])
    end
    return
end

function build_pump_bids(curves; set_statuses! = Returns(nothing))
    time_steps = 1:2
    container = make_test_container(time_steps; resolution = Dates.Minute(30))
    pumps = [MockBidPump("series"), MockBidPump("static")]
    names = [p.name for p in pumps]
    for U in (IOM.PowerAboveMinimumVariable, IOM.OnVariable)
        variable = IOM.add_variable_container!(container, U, MockBidPump, names, time_steps)
        for name in names, t in time_steps
            variable[name, t] = JuMP.@variable(
                IOM.get_jump_model(container), base_name = "$(nameof(U))_$(name)_$t")
        end
    end
    add_test_expression!(
        container, IOM.ProductionCostExpression, MockBidPump, names, time_steps)
    add_curve_parameters!(container, MockBenefitSense(), MockBidPump, ["series"])
    write_pump_window!(container, curves => 2.0)
    set_statuses!(container)
    IOM.add_curve_cost!(
        pump_curve, container, IOM.PowerAboveMinimumVariable, pumps, TestCurveCommitment)
    finish_objective!(container)
    return container, pumps
end

function finish_objective!(container)
    IOM.update_objective_function!(container)
    IOM.set_synchronized_status!(IOM.get_objective_expression(container), true)
    return
end

function update_pump_bids!(container, pumps, curves)
    IOM.cost_function_unsynch(container)
    write_pump_window!(container, curves)
    IOM.update_curve_cost!(
        pump_curve, container, IOM.PowerAboveMinimumVariable, pumps, TestCurveCommitment)
    finish_objective!(container)
    return
end

named_terms(expression) = sort!([
    (JuMP.name(v), c) for (c, v) in JuMP.linear_terms(expression) if !iszero(c)])

# The rows, the cost expressions and the objective by name.
function named_model(container, ::Type{D} = MockBidPump) where {D}
    model = IOM.get_jump_model(container)
    rows = [
        (named_terms(JuMP.constraint_object(c).func), JuMP.normalized_rhs(c)) for
        c in JuMP.all_constraints(model; include_variable_in_set_constraints = false)
    ]
    costs = IOM.get_expression(container, IOM.ProductionCostExpression, D)
    return sort!(rows), named_terms(JuMP.objective_function(model)),
    named_terms.(costs.data)
end

@testset "update_curve_cost!: component statuses do not change the offset of the on variable" begin
    first_window = fill(IS.PiecewiseStepData([20.0, 30.0, 50.0], [5.0, 3.0]), 2)
    second_window = fill(IS.PiecewiseStepData([15.0, 30.0, 60.0], [6.0, 4.0]), 2)
    # The pump with the series is out at step 2.
    set_statuses!(container) = set_test_statuses!(
        container, MockBidPump, ["series", "static"], [1.0 0.0; 1.0 1.0])
    container, pumps = build_pump_bids(first_window; set_statuses!)
    IOM.fix_inactive_variables!(container)
    update_pump_bids!(container, pumps, second_window)
    @test named_model(container) ==
          named_model(first(build_pump_bids(second_window; set_statuses!)))
    links = IOM.get_constraint(container, MockBenefitBlockConstraint, MockBidPump)
    on = IOM.get_variable(container, IOM.OnVariable, MockBidPump)
    # The parameter multiplier of 2 moves the start to 30 MW. The minimum is 0.2 p.u.
    @test JuMP.normalized_coefficient.(
        [links["series", t] for t in 1:2], [on["series", t] for t in 1:2]) ≈ [-0.1, -0.1]
    @test JuMP.is_fixed(on["series", 2])
end

struct TestNetOutput <: IOM.ExpressionType end

# The same static bid with an offset that no variable switches.
struct MockFlatPump <: AbstractMockGenerator
    name::String
end
get_name(p::MockFlatPump) = p.name
IOM.pwl_offset_kind(
    ::Type{MockFlatPump}, ::Type{IOM.ActivePowerVariable}, ::Type{TestCurveCommitment}) =
    IOM.ConstantPWLOffset()

@testset "add_curve_cost!: a constant offset puts the first breakpoint in the link row" begin
    pump = MockFlatPump("static")
    container = setup_curve_container(
        pump, IOM.ActivePowerVariable; expressions = (IOM.ProductionCostExpression,))
    IOM.add_curve_cost!(
        _ -> pump_curve(Val(:static)), container, IOM.ActivePowerVariable, [pump],
        TestCurveCommitment)
    links = IOM.get_constraint(container, MockBenefitBlockConstraint, MockFlatPump)
    # The curve starts at 20 MW and the system base is 100 MW.
    for t in 1:2
        @test JuMP.normalized_rhs(links["static", t]) == 0.2
    end
end

@testset "update_curve_cost!: an updated model is equal to a fresh build" begin
    # 100 MW system base. The second step of the first window has one block only.
    first_window = [
        IS.PiecewiseStepData([20.0, 30.0, 50.0], [5.0, 3.0]),
        IS.PiecewiseStepData([20.0, 40.0], [7.0]),
    ]
    second_window = [
        IS.PiecewiseStepData([10.0, 30.0, 60.0], [6.0, 4.0]),
        IS.PiecewiseStepData([0.0, 20.0, 30.0], [2.0, 1.0]),
    ]
    container, pumps = build_pump_bids(first_window)
    @test named_model(container) != named_model(first(build_pump_bids(second_window)))
    for window in (second_window, first_window, second_window)
        update_pump_bids!(container, pumps, window)
        @test named_model(container) == named_model(first(build_pump_bids(window)))
    end

    blocks = IOM.get_variable(container, MockBenefitBlockVariable, MockBidPump)
    links = IOM.get_constraint(container, MockBenefitBlockConstraint, MockBidPump)
    widths = IOM.get_constraint(container, MockBenefitWidthConstraint, MockBidPump)
    on = IOM.get_variable(container, IOM.OnVariable, MockBidPump)
    objective = JuMP.objective_function(IOM.get_jump_model(container))
    # Slope * parameter multiplier of 2 * 100 MW * 0.5 h, as a benefit.
    @test JuMP.coefficient(objective, blocks["series", 1, 1]) ≈ -600.0
    @test JuMP.coefficient(objective, blocks["series", 2, 2]) ≈ -100.0
    @test JuMP.coefficient(objective, blocks["static", 1, 1]) ≈ -400.0
    # The parameter multiplier of 2 also moves the breakpoints: 20, 60 and 120 MW.
    @test JuMP.normalized_rhs(widths["series", 1, 1]) ≈ 0.4
    @test JuMP.normalized_rhs(widths["series", 2, 1]) ≈ 0.6
    # The curve starts at 0.2 p.u. at step 1 and at 0 at step 2. The minimum is 0.2 p.u.
    @test JuMP.normalized_coefficient(links["series", 1], on["series", 1]) ≈ 0.0 atol =
        1e-12
    @test JuMP.normalized_coefficient(links["series", 2], on["series", 2]) ≈ 0.2
end

IOM.pwl_offset_kind(
    ::Type{MockFlatPump}, ::Type{TestNetOutput}, ::Type{TestCurveCommitment}) =
    IOM.ConstantPWLOffset()

# A bid from a series on `net = 5 - p`, with an offset in the right-hand side of the link row.
function build_net_bid(curves)
    pump = MockFlatPump("series")
    container = setup_curve_container(
        pump, IOM.ActivePowerVariable; expressions = (IOM.ProductionCostExpression,))
    net = IOM.add_expression_container!(
        container, TestNetOutput, MockFlatPump, ["series"], 1:2)
    for t in 1:2
        power = IOM.get_variable(container, IOM.ActivePowerVariable, MockFlatPump)
        JuMP.add_to_expression!(net["series", t], 5.0)
        JuMP.add_to_expression!(net["series", t], -1.0, power["series", t])
    end
    add_curve_parameters!(container, MockBenefitSense(), MockFlatPump, ["series"])
    write_net_window!(container, curves)
    IOM.add_curve_cost!(
        _ -> pump_curve(Val(:series)), container, TestNetOutput, [pump],
        TestCurveCommitment)
    finish_objective!(container)
    return container, pump
end

function write_net_window!(container, row)
    for P in (MockBenefitBreakpointParameter, MockBenefitSlopeParameter)
        parameter = IOM.get_parameter(container, P, MockFlatPump)
        IOM.set_parameter_rows!(_ -> row, container, P, parameter, [1])
    end
    return
end

@testset "update_curve_cost!: an update keeps the constant of a priced expression" begin
    first_window = fill(IS.PiecewiseStepData([20.0, 30.0, 50.0], [5.0, 3.0]), 2) => 1.0
    second_window = fill(IS.PiecewiseStepData([10.0, 30.0, 60.0], [6.0, 4.0]), 2) => 1.0
    container, pump = build_net_bid(first_window)
    links = IOM.get_constraint(container, MockBenefitBlockConstraint, MockFlatPump)
    for (window, start) in ((first_window, 0.2), (second_window, 0.1))
        IOM.cost_function_unsynch(container)
        write_net_window!(container, window)
        IOM.update_curve_cost!(
            _ -> pump_curve(Val(:series)), container, TestNetOutput, [pump],
            TestCurveCommitment)
        finish_objective!(container)
        # net = 5 - p, so the constant 5 moves to the right-hand side.
        @test [JuMP.normalized_rhs(links["series", t]) for t in 1:2] ≈ fill(start - 5.0, 2)
        @test named_model(container, MockFlatPump) ==
              named_model(first(build_net_bid(window)), MockFlatPump)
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

# A container with the variable `U` and the on variable of `names`, and the consumption and
# fuel cost expressions.
function setup_input_container(names, ::Type{U}; resolution = Dates.Hour(1)) where {U}
    time_steps = 1:2
    container = make_test_container(time_steps; resolution = resolution)
    for V in (U, IOM.OnVariable)
        variable =
            IOM.add_variable_container!(container, V, MockCurveGen, names, time_steps)
        for name in names, t in time_steps
            variable[name, t] = JuMP.@variable(IOM.get_jump_model(container))
        end
    end
    IOM.add_expression_container!(
        container, IOM.FuelConsumptionExpression, MockCurveGen, names, time_steps;
        expr_type = JuMP.QuadExpr)
    add_test_expression!(
        container, IOM.FuelCostExpression, MockCurveGen, names, time_steps)
    return container
end

input_cost(function_data) =
    IOM.CurveCost(IOM.DirectCostSense(), fuel_curve(function_data), 1.0, 0.0)

function add_inputs!(container, ::Type{U}, curves) where {U}
    devices = MockCurveGen.(first.(curves))
    by_name = Dict(curves)
    IOM.add_curve_to_expression!(
        container, IOM.FuelConsumptionExpression, U, devices, TestCurveCommitment,
    ) do d
        return by_name[d.name]
    end
    return
end

input_of(container, name, t) =
    IOM.get_expression(container, IOM.FuelConsumptionExpression, MockCurveGen)[name, t]

# Nothing goes to the objective or to the fuel cost.
function test_only_input(container, names)
    objective = IOM.get_objective_expression(container)
    @test IOM.get_invariant_terms(objective) == zero(JuMP.AffExpr)
    @test IOM.get_variant_terms(objective) == zero(JuMP.AffExpr)
    cost = IOM.get_expression(container, IOM.FuelCostExpression, MockCurveGen)
    for name in names, t in 1:2
        @test iszero(cost[name, t])
    end
    return
end

@testset "add_curve_to_expression!: a linear input above the minimum" begin
    container = setup_input_container(
        ["g"], IOM.PowerAboveMinimumVariable; resolution = Dates.Minute(30))
    # A slope of 5 and a constant term of 3, which this function does not add.
    add_inputs!(
        container, IOM.PowerAboveMinimumVariable,
        ["g" => input_cost(IS.LinearFunctionData(5.0, 3.0))])
    for t in 1:2
        input = input_of(container, "g", t)
        p = var_of(container, IOM.PowerAboveMinimumVariable, t)
        @test JuMP.coefficient(input, p) == 2.5
        # Half-hour steps: 5 * 0.5 h * 0.2 p.u. of minimum output.
        @test JuMP.coefficient(input, var_of(container, IOM.OnVariable, t)) == 0.5
        @test JuMP.constant(input) == 0.0
    end
    test_only_input(container, ["g"])
end

@testset "add_curve_to_expression!: linear, quadratic and zero curves together" begin
    # "none" is not in the variables: a zero curve reads no container.
    container = setup_input_container(
        ["lin", "quad"], IOM.ActivePowerVariable; resolution = Dates.Minute(30))
    zero_cost = IOM.CurveCost(IOM.DirectCostSense(), zero(IS.CostCurve), 1.0, 0.0)
    add_inputs!(
        container, IOM.ActivePowerVariable,
        [
            "lin" => input_cost(IS.LinearFunctionData(5.0, 0.0)),
            "none" => zero_cost,
            "quad" => input_cost(IS.QuadraticFunctionData(2.0, 6.0, 3.0)),
        ])
    variable = IOM.get_variable(container, IOM.ActivePowerVariable, MockCurveGen)
    for t in 1:2
        # Half-hour steps.
        linear = input_of(container, "lin", t)
        @test JuMP.coefficient(linear, variable["lin", t]) == 2.5
        quadratic = input_of(container, "quad", t)
        p = variable["quad", t]
        @test JuMP.coefficient(quadratic, p) == 3.0
        @test JuMP.coefficient(quadratic, p, p) == 1.0
        @test JuMP.constant(quadratic) == 0.0
    end
    test_only_input(container, ["lin", "quad"])
end

@testset "add_curve_to_expression!: no quadratic input above the minimum" begin
    above = IOM.PowerAboveMinimumVariable
    container = setup_input_container(["g"], above)
    curves = ["g" => input_cost(IS.QuadraticFunctionData(1.0, 2.0, 0.0))]
    @test_throws IS.ConflictingInputsError add_inputs!(container, above, curves)
    @test_throws "g has a nonzero quadratic term" add_inputs!(container, above, curves)

    # A term smaller than `eps()` is not zero.
    tiny = IS.QuadraticFunctionData(eps() / 2, 5.0, 3.0)
    @test_throws IS.ConflictingInputsError add_inputs!(
        setup_input_container(["g"], above), above, ["g" => input_cost(tiny)])
    @test_throws IS.ConflictingInputsError IOM._check_quadratic_term(above, "g", tiny)

    # A zero quadratic term gives the values of the linear curve.
    linear = setup_input_container(["g"], above)
    add_inputs!(linear, above, ["g" => input_cost(IS.LinearFunctionData(5.0, 3.0))])
    zero_term = setup_input_container(["g"], above)
    @test_logs (:warn, r"zero quadratic term") add_inputs!(
        zero_term, above, ["g" => input_cost(IS.QuadraticFunctionData(0.0, 5.0, 3.0))])
    for t in 1:2, U in (above, IOM.OnVariable)
        value = JuMP.coefficient(
            input_of(zero_term, "g", t), var_of(zero_term, U, t))
        @test value != 0.0
        @test value == JuMP.coefficient(input_of(linear, "g", t), var_of(linear, U, t))
    end
    @test isempty(input_of(zero_term, "g", 1).terms)
    test_only_input(zero_term, ["g"])
end

@testset "A zero quadratic term warns only above the minimum" begin
    data = IS.QuadraticFunctionData(0.0, 5.0, 3.0)
    message = "The cost curve of g is a QuadraticCurve with a zero quadratic term. The \
        compact formulation uses it as a linear curve. Use a LinearCurve for this unit."
    @test_logs (:warn, message) IOM._check_quadratic_term(
        IOM.PowerAboveMinimumVariable, "g", data)
    @test_logs IOM._check_quadratic_term(IOM.ActivePowerVariable, "g", data)
    @test_logs IOM._check_quadratic_term(
        IOM.PowerAboveMinimumVariable, "g", IS.LinearFunctionData(5.0, 3.0))
end

series_key(::Type{T}) where {T} = IS.TimeSeriesKey{IS.Deterministic{T}}(1)

@testset "add_curve_to_expression!: the curves that add nothing and the other curves" begin
    cost(value_curve) = IOM.CurveCost(
        IOM.DirectCostSense(),
        IS.EnergyInputCurve(
            value_curve, IS.NaturalUnit(), IS.CommodityUnits.MMBtu, 2.0,
            IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL),
        1.0, 0.0)
    nothing_added = (
        IS.PiecewisePointCurve([(0.0, 0.0), (1.0, 2.0)]),
        IS.IncrementalCurve(IS.LinearFunctionData(1.0, 2.0), 0.0),
        IS.AverageRateCurve(IS.LinearFunctionData(1.0, 2.0), 0.0),
        IS.TimeSeriesPiecewisePointCurve(series_key(IS.PiecewiseLinearData)),
        IS.TimeSeriesPiecewiseIncrementalCurve(
            series_key(IS.PiecewiseStepData), nothing),
        IS.TimeSeriesPiecewiseAverageCurve(series_key(IS.PiecewiseStepData), nothing),
    )
    for value_curve in nothing_added
        container = setup_input_container(["g"], IOM.ActivePowerVariable)
        add_inputs!(container, IOM.ActivePowerVariable, ["g" => cost(value_curve)])
        @test iszero(input_of(container, "g", 1))
    end
    container = setup_input_container(["g"], IOM.ActivePowerVariable)
    series = IS.TimeSeriesLinearCurve(series_key(IS.LinearFunctionData))
    @test_throws MethodError add_inputs!(
        container, IOM.ActivePowerVariable, ["g" => cost(series)])
    # A money curve does not fill the expression, also with a quadratic term.
    money = IS.CostCurve(
        IS.InputOutputCurve(IS.QuadraticFunctionData(1.0, 2.0, 0.0)), IS.NaturalUnit())
    container = setup_input_container(["g"], IOM.PowerAboveMinimumVariable)
    add_inputs!(
        container, IOM.PowerAboveMinimumVariable,
        ["g" => IOM.CurveCost(IOM.DirectCostSense(), money, 1.0, 0.0)])
    @test iszero(input_of(container, "g", 1))
end

# The cost of a point curve at `output` for the sign `multiplier`, and the number of SOS2 sets.
function solved_point_cost(points, output, multiplier)
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable; expressions = (IOM.FuelCostExpression,))
    curve = IS.CostCurve(
        IS.InputOutputCurve(IS.PiecewiseLinearData(points)), IS.SystemBaseUnit())
    IOM.add_curve_cost!(
        container, IOM.ActivePowerVariable, [device], TestCurveCommitment; multiplier,
    ) do _
        return IOM.CurveCost(IOM.DirectCostSense(), curve, 1.0, 0.0)
    end
    model = IOM.get_jump_model(container)
    for t in 1:2
        JuMP.fix(var_of(container, IOM.OnVariable, t), 1.0)
        JuMP.fix(var_of(container, IOM.ActivePowerVariable, t), output)
    end
    sos2 = JuMP.num_constraints(model, Vector{JuMP.VariableRef}, MOI.SOS2{Float64})
    IOM.update_objective_function!(container)
    JuMP.set_optimizer(model, HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.optimize!(model)
    cost = IOM.get_expression(container, IOM.FuelCostExpression, MockCurveGen)["g", 1]
    return JuMP.value(cost), sos2
end

@testset "add_curve_cost!: a point curve costs its own value for each sign" begin
    # Slopes 4 and 47: 2 at an output of 0.5. The line from end to end gives 12.75.
    rising = [(x = 0.0, y = 0.0), (x = 1.0, y = 4.0), (x = 2.0, y = 51.0)]
    # Slopes 47 and 4: 23.5 at an output of 0.5.
    falling = [(x = 0.0, y = 0.0), (x = 1.0, y = 47.0), (x = 2.0, y = 51.0)]
    for (points, multiplier, expected, n_sos2) in (
        (rising, 1.0, 2.0, 0),
        (rising, -1.0, -2.0, 2),
        (falling, 1.0, 23.5, 2),
        (falling, -1.0, -23.5, 0),
    )
        cost, sos2 = solved_point_cost(points, 0.5, multiplier)
        @test cost ≈ expected
        @test sos2 == n_sos2
    end
end

@testset "add_curve_cost!: a quadratic fuel curve with a price series" begin
    device = MockCurveGen("g")
    time_steps = 1:2
    container = setup_curve_container(
        device, IOM.ActivePowerVariable;
        expressions = (IOM.FuelCostExpression, IOM.ProductionCostExpression))
    # The caller writes the fuel use: 4 p^2 + 3 p.
    fuel_use = IOM.add_expression_container!(
        container, IOM.FuelConsumptionExpression, MockCurveGen, ["g"], time_steps;
        expr_type = JuMP.QuadExpr)
    for t in time_steps
        p = var_of(container, IOM.ActivePowerVariable, t)
        JuMP.add_to_expression!(fuel_use["g", t], 4.0 * p^2 + 3.0 * p)
    end
    price = add_test_parameter!(
        container, IOM.FuelCostParameter, MockCurveGen, ["g"], time_steps, [2.0 5.0])
    curve = IS.EnergyInputCurve(
        IS.InputOutputCurve(IS.QuadraticFunctionData(4.0, 3.0, 0.0)),
        IS.SystemBaseUnit(), IS.CommodityUnits.MMBtu,
        IS.TimeSeriesKey{IS.Deterministic{Float64}}(1),
        IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL)

    # A second pass is the update of a recurrent solve: the terms do not add up.
    for prices in ((2.0, 5.0), (7.0, 1.0))
        IOM.reset_variant_terms(IOM.get_objective_expression(container))
        for t in time_steps
            IOM.get_parameter_array(price)["g", t] = prices[t]
        end
        add_mock_curve!(
            container, IOM.ActivePowerVariable, device, curve, IOM.DirectCostSense(), 0.0)
        IOM.update_objective_function!(container)
        objective = JuMP.objective_function(IOM.get_jump_model(container))
        for t in time_steps
            p = var_of(container, IOM.ActivePowerVariable, t)
            for expression in (
                objective,
                IOM.get_expression(container, IOM.FuelCostExpression, MockCurveGen)["g", t],
                IOM.get_expression(
                    container, IOM.ProductionCostExpression, MockCurveGen)[
                    "g",
                    t,
                ],
            )
                @test JuMP.coefficient(expression, p, p) == 4.0 * prices[t]
                @test JuMP.coefficient(expression, p) == 3.0 * prices[t]
            end
        end
    end
end

@testset "get_point_data: average rates give points and one warning" begin
    average = IS.AverageRateCurve(
        IS.PiecewiseStepData([10.0, 50.0, 100.0], [8.0, 12.0]), 100.0)
    expected = IS.PiecewiseLinearData([(10.0, 100.0), (50.0, 400.0), (100.0, 1200.0)])
    message =
        "The cost curve of g gives average rates. The model uses a curve of points in " *
        "its place. The value at each breakpoint is the average rate times the power, " *
        "and a straight line joins the points: (10.0, 100.0), (50.0, 400.0), " *
        "(100.0, 1200.0). Between two breakpoints the average rate is not constant."
    @test (@test_logs (:warn, message) IOM.get_point_data("g", average)) == expected

    incremental = IS.IncrementalCurve(
        IS.PiecewiseStepData([10.0, 50.0, 100.0], [7.5, 16.0]), 100.0)
    @test (@test_logs IOM.get_point_data("g", incremental)) == expected
    points = IS.InputOutputCurve(expected)
    @test (@test_logs IOM.get_point_data("g", points)) == expected
end

@testset "add_curve_cost!: a curve with no cost form is an error" begin
    device = MockCurveGen("g")
    for value_curve in
        (IS.IncrementalCurve(IS.LinearFunctionData(1.0, 2.0), 0.0),
        IS.AverageRateCurve(IS.LinearFunctionData(1.0, 2.0), 0.0),
        IS.TimeSeriesLinearCurve(series_key(IS.LinearFunctionData)),
        IS.TimeSeriesQuadraticCurve(series_key(IS.QuadraticFunctionData)),
        IS.TimeSeriesPiecewisePointCurve(series_key(IS.PiecewiseLinearData)),
        IS.TimeSeriesPiecewiseIncrementalCurve(
            series_key(IS.PiecewiseStepData), nothing))
        for curve in (
            IS.CostCurve(value_curve, IS.SystemBaseUnit()),
            IS.EnergyInputCurve(
                value_curve, IS.SystemBaseUnit(), IS.CommodityUnits.MMBtu, 2.0,
                IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL),
        )
            container = setup_curve_container(
                device, IOM.ActivePowerVariable; expressions = (IOM.FuelCostExpression,))
            @test_throws "cost curve of g has no cost form" add_mock_curve!(
                container, IOM.ActivePowerVariable, device, curve, IOM.DirectCostSense(),
                0.0)
        end
    end
end

struct MockOtherSense <: IOM.AbstractDirectCostSense end
IOM.get_curve_cost_expression(::MockOtherSense) = IOM.CurtailmentCostExpression
IOM.get_variable_cost_bounds(
    ::Type{TestNetOutput}, ::MockCurveGen, ::Type{TestCurveCommitment}) =
    (min = 0.0, max = 10.0)

# The curve prices `net = 5 - x` with `x = 2`, so its cost is `C(3)`.
function solved_expression_cost(curve, sense)
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, TestCostVariable; expressions = (IOM.CurtailmentCostExpression,))
    model = IOM.get_jump_model(container)
    net = IOM.add_expression_container!(container, TestNetOutput, MockCurveGen, ["g"], 1:2)
    for t in 1:2
        JuMP.fix(var_of(container, TestCostVariable, t), 2.0)
        JuMP.fix(var_of(container, IOM.OnVariable, t), 1.0)
        net["g", t] = 5.0 - var_of(container, TestCostVariable, t)
    end
    add_mock_curve!(container, TestNetOutput, device, curve, sense, 0.0)
    cost = IOM.get_invariant_terms(IOM.get_objective_expression(container))
    JuMP.@objective(model, Min, cost)
    JuMP.set_optimizer(model, HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.optimize!(model)
    entry = IOM.get_expression(container, IOM.CurtailmentCostExpression, MockCurveGen)
    return JuMP.objective_value(model), JuMP.value(entry["g", 1])
end

@testset "add_curve_cost!: a curve on an expression, in the cost expression of its sense" begin
    points = [(x = 0.0, y = 0.0), (x = 2.0, y = 4.0), (x = 5.0, y = 13.0)]
    for (data, cost) in (
        (IS.LinearFunctionData(4.0, 0.0), 12.0),
        (IS.QuadraticFunctionData(1.0, 4.0, 0.0), 21.0),
        (IS.PiecewiseLinearData(points), 7.0),
    )
        curve = IS.CostCurve(IS.InputOutputCurve(data), IS.SystemBaseUnit())
        total, entry = solved_expression_cost(curve, MockOtherSense())
        @test total ≈ 2 * cost atol = 1e-5
        @test entry ≈ cost atol = 1e-5
    end
end

@testset "add_curve_cost!: two point curves on one device keep their own containers" begin
    device = MockCurveGen("g")
    container = setup_curve_container(
        device, IOM.ActivePowerVariable;
        expressions = (IOM.FuelCostExpression, IOM.CurtailmentCostExpression))
    model = IOM.get_jump_model(container)
    net = IOM.add_expression_container!(container, TestNetOutput, MockCurveGen, ["g"], 1:2)
    for t in 1:2
        power = var_of(container, IOM.ActivePowerVariable, t)
        JuMP.fix(power, 2.0)
        JuMP.fix(var_of(container, IOM.OnVariable, t), 1.0)
        net["g", t] = 5.0 - power
    end
    point_curve(points) = IS.CostCurve(
        IS.InputOutputCurve(IS.PiecewiseLinearData(points)), IS.SystemBaseUnit())
    add_mock_curve!(
        container, IOM.ActivePowerVariable, device,
        point_curve([(0.0, 0.0), (2.0, 4.0), (5.0, 13.0)]), IOM.DirectCostSense(), 0.0)
    add_mock_curve!(
        container, TestNetOutput, device,
        point_curve([(0.0, 0.0), (1.0, 1.0), (5.0, 9.0)]), MockOtherSense(), 0.0)

    for meta in ("", "CurtailmentCostExpression")
        weights = IOM.get_variable(
            container, IOM.PiecewiseLinearCostVariable, MockCurveGen, meta)
        @test length(weights) == 6
        for K in (
            IOM.PiecewiseLinearCostConstraint,
            IOM.PiecewiseLinearCostNormalizationConstraint,
        )
            @test length(IOM.get_constraint(container, K, MockCurveGen, meta)) == 2
        end
    end
    names = JuMP.name.(JuMP.all_variables(model))
    filter!(!isempty, names)
    @test length(names) == 12
    @test allunique(names)
    @test "PiecewiseLinearCostVariable_g_{pwl_1, 1}" in names
    @test "PiecewiseLinearCostVariable_CurtailmentCostExpression_g_{pwl_1, 1}" in names

    # 4 at an output of 2, and 5 at a net output of 3, for two steps.
    JuMP.@objective(
        model, Min, IOM.get_invariant_terms(IOM.get_objective_expression(container)))
    JuMP.set_optimizer(model, HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.optimize!(model)
    @test JuMP.objective_value(model) ≈ 18.0 atol = 1e-6
end

struct TestUnusedOutput <: IOM.ExpressionType end
struct TestUnusedOutputLimit <: IOM.TimeSeriesParameter end
IOM.get_variable_upper_bound(
    ::Type{IOM.ActivePowerVariable}, ::MockCurveGen, ::Type{TestCurveCommitment}) = 10.0

@testset "add_curve_cost!: points on an unused limit let the unit shut down" begin
    function solve_unused(statuses)
        device = MockCurveGen("g")
        container = setup_curve_container(
            device, IOM.ActivePowerVariable; expressions = (IOM.FuelCostExpression,))
        set_test_statuses!(container, MockCurveGen, ["g"], statuses)
        IOM.add_unused_limit!(
            container, TestUnusedOutput, IOM.ActivePowerVariable, TestUnusedOutputLimit,
            [device],
            TestCurveCommitment)
        add_mock_curve!(
            container, TestUnusedOutput, device,
            IS.CostCurve(
                IS.InputOutputCurve(IS.PiecewiseLinearData([(0.0, 0.0), (10.0, 100.0)])),
                IS.NaturalUnit()),
            IOM.DirectCostSense(), 0.0)
        model = IOM.get_jump_model(container)
        for t in 1:2, V in (IOM.ActivePowerVariable, IOM.OnVariable)
            JuMP.fix(var_of(container, V, t), 0.0)
        end
        JuMP.@objective(
            model, Min, IOM.get_invariant_terms(IOM.get_objective_expression(container)))
        JuMP.set_optimizer(model, HiGHS.Optimizer)
        JuMP.set_silent(model)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
        return JuMP.objective_value(model)
    end
    @test solve_unused([1.0 1.0]) ≈ 200.0 atol = 1e-6
    @test solve_unused([1.0 0.0]) ≈ 100.0 atol = 1e-6
end
