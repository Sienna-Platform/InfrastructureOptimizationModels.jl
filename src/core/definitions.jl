"""
Abstract supertype for feedforwards passed via `feedforwards` on [`DeviceModel`](@ref) and
[`ServiceModel`](@ref) to transfer values between models in a simulation.
"""
abstract type AbstractAffectFeedforward end

"""
Abstract supertype for [`VariableType`](@ref)s backed by sparse axis arrays rather than
dense axis arrays in an [`OptimizationContainer`](@ref), such as piecewise linear
interpolation variables.
"""
abstract type SparseVariableType <: VariableType end

"""
Abstract supertype for continuous piecewise linear interpolation variables.
"""
abstract type InterpolationVariableType <: SparseVariableType end

"""
Abstract supertype for binary piecewise linear interpolation variables (e.g., manual SOS2
segment indicators).
"""
abstract type BinaryInterpolationVariableType <: SparseVariableType end

#################################################################################
# SimulationInfo is defined in IS.Simulation and imported in the main module

#################################################################################
# Type Alias for long type signatures
const MinMax = NamedTuple{(:min, :max), NTuple{2, Float64}}
const NamedMinMax = Tuple{String, MinMax}
const UpDownPair{T} = NamedTuple{(:up, :down), NTuple{2, T}}
const UpDown = UpDownPair{Float64}  # backwards compatible alias
const InOut = NamedTuple{(:in, :out), NTuple{2, Float64}}

# Type alias for decision model indices - used for indexing into output stores
const DecisionModelIndexType = Dates.DateTime
const EmulationModelIndexType = Int

const BUILD_PROBLEMS_TIMER = TimerOutputs.TimerOutput()
const RUN_OPERATION_MODEL_TIMER = TimerOutputs.TimerOutput()
const RUN_SIMULATION_TIMER = TimerOutputs.TimerOutput()

# Type Alias for JuMP containers
"""
Union of `JuMP.AbstractJuMPScalar` and `Float64`, used for quantities that may be either a
JuMP decision variable/expression or a fixed numeric constant.
"""
const JuMPOrFloat = Union{JuMP.AbstractJuMPScalar, Float64}
const GAE = JuMP.GenericAffExpr{Float64, JuMP.VariableRef}
const JuMPAffineExpressionArray = Matrix{GAE}
const JuMPAffineExpressionVector = Vector{GAE}
const JuMPConstraintArray = DenseAxisArray{JuMP.ConstraintRef}
const JuMPAffineExpressionDArrayStringInt = JuMP.Containers.DenseAxisArray{
    JuMP.AffExpr,
    2,
    Tuple{Vector{String}, UnitRange{Int64}},
    Tuple{
        JuMP.Containers._AxisLookup{Dict{String, Int64}},
        JuMP.Containers._AxisLookup{Tuple{Int64, Int64}},
    },
}
const JuMPAffineExpressionDArrayIntInt = JuMP.Containers.DenseAxisArray{
    JuMP.AffExpr,
    2,
    Tuple{Vector{Int64}, UnitRange{Int64}},
    Tuple{
        JuMP.Containers._AxisLookup{Dict{Int64, Int64}},
        JuMP.Containers._AxisLookup{Tuple{Int64, Int64}},
    },
}

const JuMPVariableTensor{N} = DenseAxisArray{
    JuMP.VariableRef,
    N,
    <:Tuple{Vector{String}, Vararg{Any}},  # last element is always UnitRange{Int64} but we cannot specify anything after the Vararg
    <:Tuple{
        JuMP.Containers._AxisLookup{Dict{String, Int64}},
        Vararg{JuMP.Containers._AxisLookup{<:Any}},
        # last element is always JuMP.Containers._AxisLookup{Tuple{Int64, Int64}} but we cannot specify anything after the Vararg
    },
}

const JuMPFloatMatrix = DenseAxisArray{Float64, 2}
const JuMPFloatArray = DenseAxisArray{Float64}
const JuMPVariableArray = DenseAxisArray{JuMP.VariableRef}
# Concrete union for optimization container dict values. Enables union-splitting
# and avoids runtime dispatch on every container access.
const JuMPArray = Union{JuMP.Containers.DenseAxisArray, JuMP.Containers.SparseAxisArray}
# Concrete union for objective function scalar expressions. Enables union-splitting
# instead of dynamic dispatch through JuMP.AbstractJuMPScalar.
const JuMPScalarExpr = Union{
    JuMP.GenericAffExpr{Float64, JuMP.VariableRef},
    JuMP.GenericQuadExpr{Float64, JuMP.VariableRef},
}
const JumpSupportedLiterals =
    Union{Number, Vector{<:Tuple{Number, Number}}, Tuple{Vararg{Number}}}

# Settings constants
const UNSET_HORIZON = Dates.Millisecond(0)
const UNSET_RESOLUTION = Dates.Millisecond(0)
const UNSET_INTERVAL = Dates.Millisecond(0)
const UNSET_INI_TIME = Dates.DateTime(0)
const UNSET_FORECAST_INI_TIME = Dates.DateTime(1970)

# Tolerance of comparisons
# MIP gap tolerances in most solvers are set to 1e-4
const ABSOLUTE_TOLERANCE = 1.0e-3
const CONSTRAINT_VIOLATION_SLACK_COST = 2e5
const SERVICES_SLACK_COST = 1e5

"""
Throw an `ArgumentError` when a slack penalty is negative or not finite. A negative penalty
makes the slack profitable and the model unbounded. The [`DeviceModel`](@ref) and
[`ServiceModel`](@ref) constructors call it on their `slack_penalty` (see
[`get_slack_penalty`](@ref)).
"""
function check_slack_penalty(slack_penalty::Real)
    if !isfinite(slack_penalty) || slack_penalty < 0
        throw(
            ArgumentError(
                "slack_penalty must be finite and nonnegative, got $(slack_penalty)",
            ),
        )
    end
    return
end

"""
Minimum non-zero cost threshold (`1e-3`) below which objective cost coefficients are treated
as negligible.
"""
const COST_EPSILON = 1e-3
# Absolute tolerance for `round_to_zero_or_one!`: a summed affine-expression coefficient
# within this distance of 0, 1, or -1 is floating-point residue.
const EXPRESSION_ROUNDING_TOL = 1e-9
# Absolute tolerance (system base per unit) for the start of a PWL curve: the breakpoints and
# the anchor point are scaled in separate operations.
const PWL_START_TOLERANCE = 1e-9
const MISSING_INITIAL_CONDITIONS_TIME_COUNT = 999.0
const SECONDS_IN_MINUTE = 60.0
const MINUTES_IN_HOUR = 60.0
const SECONDS_IN_HOUR = 3600.0
const MILLISECONDS_IN_HOUR = 3600000.0
const HOURS_IN_WEEK = 168.0
const MAX_START_STAGES = 3
const OBJECTIVE_FUNCTION_POSITIVE = 1.0
const OBJECTIVE_FUNCTION_NEGATIVE = -1.0
"""
Default number of time steps (`3`) used when constructing an auxiliary initialization
optimization problem to compute initial conditions.
"""
const INITIALIZATION_PROBLEM_HORIZON_COUNT = 3
# The DEFAULT_RESERVE_COST value is used to avoid degeneracy of the solutions, reserve cost isn't provided.
const DEFAULT_RESERVE_COST = 1.0
const DEFAULT_INTERPOLATION_LENGTH = 4
const KiB = 1024
const MiB = KiB * KiB
const GiB = MiB * KiB

const PSI_NAME_DELIMITER = "__"

const M_VALUE = 1e6

# D-NMDT convex combination weight λ for splitting xy = λxy + (1−λ)xy.
# λ = 0.5 is optimal per Beach et al. (2024), Remark 1.
const DNMDT_LAMBDA = 0.5

const UPPER_BOUND = "ub"
const LOWER_BOUND = "lb"
const MAX_OPTIMIZE_TRIES = 2

# File Names definitions
const PROBLEM_LOG_FILENAME = "operation_problem.log"
const KNOWN_SIMULATION_PATHS = [
    "data_store",
    "logs",
    "models_json",
    "problems",
    "recorder",
    "outputs",
]
"If the name of an extraneous file that appears in simulation outputs matches one of these regexes, it is safe to ignore"
const IGNORABLE_FILES = [
    r"^\.DS_Store$",
    r"^\.Trashes$",
    r"^\.Trash-.*$",
    r"^\.nfs.*$",
    r"^[Dd]esktop.ini$",
]
const OUTPUTS_DIR = "outputs"

# Enums
@scoped_enum(ModelBuildStatus, IN_PROGRESS = -1, BUILT = 0, FAILED = 1, EMPTY = 2,)

@doc """
Build lifecycle status of an [`AbstractOptimizationModel`](@ref) (e.g., [`DecisionModel`](@ref)
or [`EmulationModel`](@ref)).

# Values
- `IN_PROGRESS`: Model build is currently executing.
- `BUILT`: Model has been built successfully and is ready to solve.
- `FAILED`: Model build encountered an error and did not complete.
- `EMPTY`: Model has been constructed or reset and has not yet been built.
""" ModelBuildStatus

const SimulationBuildStatus = IS.Simulation.SimulationBuildStatus

const RunStatus = IS.Simulation.RunStatus

IS.@scoped_enum(SOSStatusVariable, NO_VARIABLE = 1, PARAMETER = 2, VARIABLE = 3,)

@doc """
Mode controlling how piecewise linear (PWL) lambda variables are normalized against a
component's on/commitment status in SOS2-style cost formulations.

# Values
- `NO_VARIABLE`: No commitment variable or parameter is used; normalization uses only the
  component's availability status.
- `PARAMETER`: Normalization uses an [`OnStatusParameter`](@ref) (scaled by component status).
- `VARIABLE`: Normalization uses a commitment decision variable (e.g., [`OnVariable`](@ref)).
""" SOSStatusVariable

IS.@scoped_enum(COMPACT_PWL_STATUS, VALID = 1, INVALID = 2, UNDETERMINED = 3)

IS.@scoped_enum(OptimizationModelExportFormat, NONE = 0, LP = 1, MOF = 2,)

@doc """
Format used to export the optimization model to disk on each solve.

# Values
- `NONE`: Do not export the model.
- `LP`: Export to the LP file format (`.lp`).
- `MOF`: Export to MathOptFormat (`.json`).
""" OptimizationModelExportFormat

const ENUMS =
    (ModelBuildStatus.Value, SimulationBuildStatus.Value, RunStatus.Value,
        SOSStatusVariable.Value)

const ENUM_MAPPINGS = Dict{DataType, Dict{String, Any}}()

for enum in ENUMS
    ENUM_MAPPINGS[enum] = Dict{String, Any}()
    for value in instances(enum)
        ENUM_MAPPINGS[enum][lowercase(string(value))] = value
    end
end

# Special cases for backwards compatibility
ENUM_MAPPINGS[RunStatus.Value]["ready"] = RunStatus.INITIALIZED
ENUM_MAPPINGS[RunStatus.Value]["successful"] = RunStatus.SUCCESSFULLY_FINALIZED

"""
Get the enum value for the string. Case insensitive.
"""
function get_enum_value(enum, value::String)
    if !haskey(ENUM_MAPPINGS, enum)
        throw(ArgumentError("enum=$enum is not valid"))
    end

    val = lowercase(value)
    if !haskey(ENUM_MAPPINGS[enum], val)
        throw(ArgumentError("enum=$enum does not have value=$val"))
    end

    return ENUM_MAPPINGS[enum][val]
end

# Base.convert(::Type{SimulationBuildStatus.Value}, val::String) =
#     get_enum_value(SimulationBuildStatus, val)
Base.convert(::Type{ModelBuildStatus.Value}, val::String) = ModelBuildStatus.Value(val)
# Base.convert(::Type{RunStatus.Value}, val::String) = get_enum_value(RunStatus, val)
Base.convert(::Type{SOSStatusVariable.Value}, x::String) =
    get_enum_value(SOSStatusVariable.Value, x)

const SYSTEM_TYPE = IS.ComponentContainer
