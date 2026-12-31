"""
A mock library with only its own types and the names of IOM without an underscore prices
each kind of curve. The cost data is on the system base and the resolution is one hour.

IOM does not export `AbstractDeviceFormulation`, `get_variable_cost_bounds` and
`OBJECTIVE_FUNCTION_POSITIVE`. A library writes them with the `IOM.` prefix.
"""

module MockPumpLibrary

using InfrastructureOptimizationModels
import InfrastructureOptimizationModels as IOM
import InfrastructureSystems as IS

struct Pump <: IS.InfrastructureSystemsComponent
    name::String
end
IS.get_name(pump::Pump) = pump.name

struct PumpDispatch <: IOM.AbstractDeviceFormulation end
struct PumpFlow <: VariableType end
IOM.get_variable_cost_bounds(::Type{PumpFlow}, ::Pump, ::Type{PumpDispatch}) =
    (min = 0.0, max = 2.0)

# The sense of the blocks. The library writes no offset method: a curve starts at zero.
struct PumpOffer <: AbstractPiecewiseLinearCostSense end
struct PumpSlope <: IOM.AbstractPiecewiseLinearSlopeParameter end
struct PumpBreakpoint <: IOM.AbstractPiecewiseLinearBreakpointParameter end
struct PumpBlock <: IOM.AbstractPiecewiseLinearBlockVariable end
struct PumpBlockLink <: IOM.AbstractPiecewiseLinearBlockConstraint end
struct PumpBlockWidth <: IOM.AbstractPiecewiseLinearBlockWidthConstraint end
IOM.get_slope_parameter(::PumpOffer) = PumpSlope
IOM.get_breakpoint_parameter(::PumpOffer) = PumpBreakpoint
IOM.get_block_variable(::PumpOffer) = PumpBlock
IOM.get_block_constraint(::PumpOffer) = PumpBlockLink
IOM.get_block_width_constraint(::Type{PumpBlockLink}) = PumpBlockWidth
IOM.get_objective_sign(::PumpOffer) = IOM.OBJECTIVE_FUNCTION_POSITIVE

price!(container, curve, sense) = add_curve_cost!(
    _ -> CurveCost(sense, curve, 1.0, 0.0), container, PumpFlow, [Pump("p")],
    PumpDispatch)

end

const MPL = MockPumpLibrary

function setup_pump_container()
    container = make_test_container(1:2)
    flow = IOM.add_variable_container!(container, MPL.PumpFlow, MPL.Pump, ["p"], 1:2)
    for t in 1:2
        flow["p", t] = JuMP.@variable(IOM.get_jump_model(container))
    end
    for E in (IOM.ProductionCostExpression, IOM.FuelCostExpression)
        IOM.add_expression_container!(container, E, MPL.Pump, ["p"], 1:2)
    end
    return container, flow
end

invariant(container) = IOM.get_invariant_terms(IOM.get_objective_expression(container))
variant(container) = IOM.get_variant_terms(IOM.get_objective_expression(container))

@testset "A mock library prices each kind of curve" begin
    su = IS.SystemBaseUnit()
    points = IS.PiecewiseLinearData([(0.0, 0.0), (1.0, 1.0), (2.0, 3.0)])
    steps = IS.PiecewiseStepData([0.0, 1.0, 2.0], [1.0, 2.0])

    container, flow = setup_pump_container()
    MPL.price!(container,
        IS.CostCurve(IS.InputOutputCurve(IS.LinearFunctionData(5.0, 1.0)), su),
        IOM.DirectCostSense())
    @test JuMP.coefficient(invariant(container), flow["p", 1]) == 5.0

    container, flow = setup_pump_container()
    MPL.price!(container,
        IS.CostCurve(
            IS.InputOutputCurve(IS.QuadraticFunctionData(1.0, 2.0, 3.0)), su),
        IOM.DirectCostSense())
    @test JuMP.coefficient(invariant(container), flow["p", 1]) == 2.0
    @test JuMP.coefficient(invariant(container), flow["p", 1], flow["p", 1]) == 1.0

    container, flow = setup_pump_container()
    fuel = IS.EnergyInputCurve(
        IS.InputOutputCurve(IS.LinearFunctionData(5.0, 0.0)), su,
        IS.CommodityUnits.MMBtu, 2.0,
        IS.CommodityUnits.USD / IS.CommodityUnits.MMBtu, IS.EnergyInputType.FUEL)
    MPL.price!(container, fuel, IOM.DirectCostSense())
    @test JuMP.coefficient(invariant(container), flow["p", 1]) == 10.0
    fuel_cost = IOM.get_expression(container, IOM.FuelCostExpression, MPL.Pump)
    @test JuMP.coefficient(fuel_cost["p", 1], flow["p", 1]) == 10.0

    # The cost at the points 0, 1 and 2. Average rates 1 and 2 give the costs 1 and 4.
    for (value_curve, costs) in (
        (IS.InputOutputCurve(points), (1.0, 3.0)),
        (IS.PiecewiseIncrementalCurve(0.0, [0.0, 1.0, 2.0], [1.0, 2.0]), (1.0, 3.0)),
        (IS.PiecewiseAverageCurve(steps, 0.0), (1.0, 4.0)),
    )
        container, _ = setup_pump_container()
        MPL.price!(container, IS.CostCurve(value_curve, su), IOM.DirectCostSense())
        weights =
            IOM.get_variable(container, IOM.PiecewiseLinearCostVariable, MPL.Pump)
        for t in 1:2, (i, cost) in zip(2:3, costs)
            @test JuMP.coefficient(invariant(container), weights["p", i, t]) == cost
        end
    end

    # Blocks of a constant curve.
    container, _ = setup_pump_container()
    MPL.price!(container,
        IS.CostCurve(IS.PiecewiseIncrementalCurve(0.0, [0.0, 1.0, 2.0], [1.0, 2.0]), su),
        MPL.PumpOffer())
    blocks = IOM.get_variable(container, MPL.PumpBlock, MPL.Pump)
    for t in 1:2, k in 1:2
        @test JuMP.coefficient(invariant(container), blocks["p", k, t]) == k
    end

    # Blocks of a time series curve, from the parameters of the library.
    container, _ = setup_pump_container()
    for (P, n, values) in
        ((MPL.PumpSlope, 2, [3.0, 4.0]), (MPL.PumpBreakpoint, 3, [0.0, 1.0, 2.0]))
        parameter = IOM.add_cost_function_parameter_container!(
            container, P, MPL.Pump, (MPL.PumpBlock,), ["p"], IOM.make_tranche_axis(n),
            1:2)
        IOM.set_parameter_rows!(container, P, parameter, ["p"]) do _
            return fill(values, 2) => 1.0
        end
    end
    key = IS.TimeSeriesKey{IS.Deterministic{IS.PiecewiseStepData}}(1)
    series = IS.CostCurve(IS.TimeSeriesPiecewiseIncrementalCurve(key, nothing), su)
    MPL.price!(container, series, MPL.PumpOffer())
    blocks = IOM.get_variable(container, MPL.PumpBlock, MPL.Pump)
    for t in 1:2
        @test JuMP.coefficient(variant(container), blocks["p", 1, t]) == 3.0
        @test JuMP.coefficient(variant(container), blocks["p", 2, t]) == 4.0
    end
end
