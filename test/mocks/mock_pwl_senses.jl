"""
Mock piecewise linear cost senses. `MockCostSense` has a positive objective sign and
`MockBenefitSense` has a negative one. Each sense has its own parameter, variable and
constraint types, so a test can tell the two apart.
"""

struct MockCostSense <: IOM.AbstractPiecewiseLinearCostSense end
struct MockBenefitSense <: IOM.AbstractPiecewiseLinearCostSense end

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

"A sense with no interface methods."
struct UnimplementedSense <: IOM.AbstractPiecewiseLinearCostSense end

"A formulation whose linking row has no offset, so the curve must start at the anchor point."
struct NoOffsetPwlFormulation <: IOM.AbstractDeviceFormulation end

"Anchor points and offset multipliers of the linking row, keyed by mock component name."
const MOCK_PWL_OFFSET_DATA = Dict{String, Tuple{Vector{Float64}, Vector}}()
"Number of calls of each offset hook, to show that the driver reads them once."
const MOCK_PWL_HOOK_CALLS = Dict(:anchor_points => 0, :offset_multipliers => 0)

IOM.has_pwl_offset(
    ::Type{MockThermalGen},
    ::Type{<:IOM.VariableType},
    ::Type{<:IOM.AbstractDeviceFormulation},
) = true
IOM.has_pwl_offset(
    ::Type{MockThermalGen},
    ::Type{<:IOM.VariableType},
    ::Type{NoOffsetPwlFormulation},
) = false

# A name with no entry in MOCK_PWL_OFFSET_DATA has zero anchor points and multipliers.
function IOM.get_pwl_anchor_points(
    container::IOM.OptimizationContainer,
    g::MockThermalGen,
    ::Type{<:IOM.VariableType},
)
    MOCK_PWL_HOOK_CALLS[:anchor_points] += 1
    if haskey(MOCK_PWL_OFFSET_DATA, get_name(g))
        return first(MOCK_PWL_OFFSET_DATA[get_name(g)])
    end
    return zeros(length(IOM.get_time_steps(container)))
end

function IOM.get_pwl_offset_multipliers(
    container::IOM.OptimizationContainer,
    g::MockThermalGen,
    ::Type{<:IOM.VariableType},
    ::Type{<:IOM.AbstractDeviceFormulation},
)
    MOCK_PWL_HOOK_CALLS[:offset_multipliers] += 1
    if haskey(MOCK_PWL_OFFSET_DATA, get_name(g))
        return last(MOCK_PWL_OFFSET_DATA[get_name(g)])
    end
    return zeros(length(IOM.get_time_steps(container)))
end
