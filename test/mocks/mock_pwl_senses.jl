"""
Mock piecewise linear cost senses. `MockCostSense` has a positive objective sign and
`MockBenefitSense` has a negative one. Each sense has its own parameter, variable and
constraint types, so a test can tell the two apart.
"""

struct MockCostSense <: IOM.AbstractPiecewiseLinearCostSense end
struct MockBenefitSense <: IOM.AbstractPiecewiseLinearCostSense end

Base.string(::MockCostSense) = "cost"
Base.string(::MockBenefitSense) = "benefit"

struct MockCostSlopeParameter <: IOM.AbstractPiecewiseLinearSlopeParameter end
struct MockBenefitSlopeParameter <: IOM.AbstractPiecewiseLinearSlopeParameter end

struct MockCostBreakpointParameter <: IOM.AbstractPiecewiseLinearBreakpointParameter end
struct MockBenefitBreakpointParameter <: IOM.AbstractPiecewiseLinearBreakpointParameter end

struct MockCostBlockVariable <: IOM.AbstractPiecewiseLinearBlockVariable end
struct MockBenefitBlockVariable <: IOM.AbstractPiecewiseLinearBlockVariable end

struct MockCostBlockConstraint <: IOM.AbstractPiecewiseLinearBlockConstraint end
struct MockBenefitBlockConstraint <: IOM.AbstractPiecewiseLinearBlockConstraint end

struct MockCostWidthConstraint <: IOM.AbstractPiecewiseLinearBlockWidthConstraint end
struct MockBenefitWidthConstraint <: IOM.AbstractPiecewiseLinearBlockWidthConstraint end

IOM.get_slope_parameter(::MockCostSense) = MockCostSlopeParameter
IOM.get_slope_parameter(::MockBenefitSense) = MockBenefitSlopeParameter
IOM.get_breakpoint_parameter(::MockCostSense) = MockCostBreakpointParameter
IOM.get_breakpoint_parameter(::MockBenefitSense) = MockBenefitBreakpointParameter
IOM.get_block_variable(::MockCostSense) = MockCostBlockVariable
IOM.get_block_variable(::MockBenefitSense) = MockBenefitBlockVariable
IOM.get_block_constraint(::MockCostSense) = MockCostBlockConstraint
IOM.get_block_constraint(::MockBenefitSense) = MockBenefitBlockConstraint
IOM.get_block_width_constraint(::Type{MockCostBlockConstraint}) = MockCostWidthConstraint
IOM.get_block_width_constraint(::Type{MockBenefitBlockConstraint}) =
    MockBenefitWidthConstraint
IOM.get_objective_sign(::MockCostSense) = IOM.OBJECTIVE_FUNCTION_POSITIVE
IOM.get_objective_sign(::MockBenefitSense) = IOM.OBJECTIVE_FUNCTION_NEGATIVE
# The mock components have no required start.
IOM.validate_pwl_breakpoints(
    ::IOM.AbstractPiecewiseLinearCostSense,
    ::IOM.OptimizationContainer,
    ::AbstractMockDevice,
    ::Type,
    ::Type,
    ::Vector{Float64},
    ::Int,
) = nothing

"Cost curves read by the mock senses, keyed by component name."
const MOCK_PWL_CURVES = Dict{String, IS.CostCurve}()

IOM.get_pwl_cost_curve(::MockCostSense, c::MockThermalGen) = MOCK_PWL_CURVES[get_name(c)]
IOM.get_pwl_cost_curve(::MockBenefitSense, c::MockThermalGen) = MOCK_PWL_CURVES[get_name(c)]

"A sense whose link key has a prefix, to show that the key hooks are used."
struct PrefixedSense <: IOM.AbstractPiecewiseLinearCostSense end
struct PrefixedBlockVariable <: IOM.AbstractPiecewiseLinearBlockVariable end
struct PrefixedLinkConstraint <: IOM.AbstractPiecewiseLinearBlockConstraint end
struct PrefixedWidthConstraint <: IOM.AbstractPiecewiseLinearBlockWidthConstraint end

IOM.get_block_variable(::PrefixedSense) = PrefixedBlockVariable
IOM.get_block_constraint(::PrefixedSense) = PrefixedLinkConstraint
IOM.get_block_width_constraint(::Type{PrefixedLinkConstraint}) = PrefixedWidthConstraint
IOM.get_objective_sign(::PrefixedSense) = IOM.OBJECTIVE_FUNCTION_POSITIVE
IOM.get_pwl_block_key(::PrefixedSense, name::String, k::Int, t::Int) = ("svc", name, k, t)
IOM.get_pwl_link_key(::PrefixedSense, name::String, t::Int) = ("svc", name, t)
IOM.sparse_variable_key_type(::Type{PrefixedBlockVariable}) =
    Tuple{String, String, Int, Int}

"A cost sense whose `validate_pwl_breakpoints` hook always throws."
struct RejectingSense <: IOM.AbstractPiecewiseLinearCostSense end

IOM.get_slope_parameter(::RejectingSense) = MockCostSlopeParameter
IOM.get_breakpoint_parameter(::RejectingSense) = MockCostBreakpointParameter
IOM.get_block_variable(::RejectingSense) = MockCostBlockVariable
IOM.get_block_constraint(::RejectingSense) = MockCostBlockConstraint
IOM.get_objective_sign(::RejectingSense) = IOM.OBJECTIVE_FUNCTION_POSITIVE
IOM.get_pwl_cost_curve(::RejectingSense, c::MockThermalGen) = MOCK_PWL_CURVES[get_name(c)]
IOM.validate_pwl_breakpoints(
    ::RejectingSense,
    ::IOM.OptimizationContainer,
    ::AbstractMockDevice,
    ::Type,
    ::Type,
    ::Vector{Float64},
    ::Int,
) = error("bad start")

"A sense with no interface methods."
struct UnimplementedSense <: IOM.AbstractPiecewiseLinearCostSense end

"A formulation whose link row carries a constant minimum-power offset."
struct OffsetPwlFormulation <: IOM.AbstractDeviceFormulation end

IOM._include_constant_min_gen_power_in_constraint(
    ::Type{MockThermalGen},
    ::Type{<:IOM.VariableType},
    ::Type{OffsetPwlFormulation},
) = true
