module InfrastructureOptimizationModels

#################################################################################
# Imports

import DataStructures: Deque, SortedDict
import OrderedCollections: OrderedDict
import Logging
import Serialization
# Modeling Imports
import JuMP
# so that users do not need to import JuMP to use a solver with PowerModels
import JuMP: optimizer_with_attributes
import JuMP.Containers: DenseAxisArray, SparseAxisArray
import MathOptInterface
import LinearAlgebra
import JSON
import InfrastructureSystems
import InfrastructureSystems.InfrastructureMatrices:
    AbstractInfrastructureNetworkMatrix, AbstractInfrastructureNetworkReductionData
import InfrastructureSystems: @assert_op, TableFormat, list_recorder_events, get_name
import InfrastructureSystems:
    get_value_curve, get_power_units, get_function_data, get_proportional_term,
    get_quadratic_term

import InfrastructureSystems.Simulation:
    SimulationInfo,
    get_number,
    set_number!,
    get_sequence_uuid,
    set_sequence_uuid!,
    get_run_status,
    set_run_status!

# IS.Optimization imports: base types that remain in InfrastructureSystems
# TODO: some of these are device specific enough to belong in POM.
import InfrastructureSystems.Optimization:
    AbstractOptimizationContainer,
    OptimizationKeyType,
    AbstractModelStoreParams,
    # Key types - imported from IS.Optimization to avoid duplication
    VariableType,
    ConstraintType,
    AuxVariableType,
    ParameterType,
    InitialConditionType,
    ExpressionType,
    ObjectiveFunctionParameter,
    TimeSeriesParameter,
    ConstructStage,
    ArgumentConstructStage,
    ModelConstructStage,
    # Formulation abstract types
    AbstractDeviceFormulation,
    AbstractServiceFormulation,
    AbstractReservesFormulation,
    AbstractRenewableFormulation,
    AbstractStorageFormulation,
    AbstractLoadFormulation,
    AbstractHVDCNetworkModel

import InfrastructureSystems:
    @scoped_enum,
    TableFormat,
    get_variables,
    get_parameters,
    get_total_cost,
    get_optimizer_stats,
    get_timestamp,
    write_outputs,
    get_source_data,
    configure_logging,
    strip_module_name,
    to_namedtuple,
    compute_file_hash,
    convert_for_path,
    COMPONENT_NAME_DELIMITER,
    # Additional imports needed by core optimization files
    InfrastructureSystemsType,
    InfrastructureSystemsComponent,
    Outputs,
    TimeSeriesCacheKey,
    TimeSeriesCache,
    InvalidValue,
    ConflictingInputsError

# IS re-exports of generic component/time-series accessors
import InfrastructureSystems:
    get_components,
    get_component,
    get_available_components,
    get_available_component,
    get_groups,
    get_available_groups,
    stores_time_series_in_memory

# Timestamp-oriented time series readers over a whole system. Not exported: PSY exports
# its own functions of these names, and a package re-exporting both would leave them
# ambiguous.
# TODO TS refactor:
function build_forecast_reader end
# TODO TS refactor:
function build_static_time_series_reader end

# Operation-model lifecycle extension points — downstream (e.g. POM) supplies methods
# dispatched on concrete problem types.
function validate_time_series! end

import TimerOutputs

# Base Imports
import Base.getindex
import Base.isempty
import Base.length
import Base.first
import InteractiveUtils: methodswith

# TimeStamp Management Imports
import Dates
import TimeSeries
import TimeZones

# I/O Imports
import CSV
import DataFrames
import DataFrames: DataFrame, DataFrameRow, Not, innerjoin, select
import DataFramesMeta: @chain, @orderby, @rename, @select, @subset, @transform
import HDF5
import PrettyTables

################################################################################
# Type Aliases

const IS = InfrastructureSystems
const ISOPT = InfrastructureSystems.Optimization
const MOI = MathOptInterface
const MOIU = MathOptInterface.Utilities
const MOPFM = MOI.FileFormats.Model
const TS = TimeSeries

################################################################################

using DocStringExtensions

@template DEFAULT = """
                    $(TYPEDSIGNATURES)
                    $(DOCSTRING)
                    """

#################################################################################
# Exports

# Base Models
export DecisionModel
export EmulationModel
export AbstractProblemTemplate
export AbstractSolveContext
export make_solve_context
export ServicesModelContainer, DevicesModelContainer, BranchModelContainer
export InitialCondition

# Network Relevant Exports
export AbstractNetworkModel
export NetworkModel
export get_network_matrix, get_contingency_matrix
export get_network_source, get_irreducible_buses, get_network_data, set_network_data!
export get_outages
export get_selected_outage_ids
export get_duals, get_reference_buses, get_subnetworks, get_bus_area_map
export get_evaluations, set_evaluations!, has_subnetworks, get_subsystem
export set_subsystem!, add_dual!
export requires_all_branch_models,
    supports_branch_filtering, ignores_branch_filtering, branches_modeled
export supports_outages
export validate_network_model
export AbstractBranchReductionTracker
export set_reduced_branch_tracker!
export AbstractNetworkSource
export AbstractNetworkData
export DefaultNetworkSource
# Note: Concrete network model types (PTDFPowerModel, CopperPlatePowerModel, etc.)
# and the branch-reduction tracker machinery are defined in PowerOperationsModels, not IOM.

######## Model Container Types ########
export DeviceModel
export ServiceModel
export FixedOutput
export get_device_cache
export AbstractEventModel, AbstractEventKey
export get_events, set_event_model!

# Parameter Container Infrastructure
export ParameterContainer
export ParameterAttributes
export NoAttributes
export TimeSeriesAttributes
export VariableValueAttributes
export CostFunctionAttributes
export EventParametersAttributes
export ValidDataParamEltypes

# Functions
export validate_time_series!
export init_optimization_container!
## Op Model Exports
export get_initial_conditions
export serialize_outputs
export serialize_optimization_model

export get_device_models
export get_branch_models
export get_service_models
export set_device_model!
export set_service_model!
export set_network_model!
export get_network_formulation
export get_hvdc_network_model
export set_hvdc_network_model!

# Extension points for downstream packages (e.g., PowerOperationsModels)
# These functions have fallback implementations in IOM but are meant to be
# extended with device-specific methods in POM
export add_variables!
export add_to_expression!
export add_constant_to_jump_expression!
export add_proportional_to_jump_expression!
export add_linear_to_jump_expression!
# Cost term helpers (generic objective function building blocks)
export add_cost_term_to_expression!
export add_cost_term_invariant!
export add_cost_term_variant!
export add_pwl_variables_delta!
export add_pwl_linking_constraint!
export add_pwl_normalization_constraint!
export add_pwl_sos2_constraint!
export get_pwl_cost_expression_delta

## Outputs interfaces
export get_variable_values
export get_dual_values
export get_parameter_values
export get_aux_variable_values
export get_expression_values
export get_timestamps
export get_system
export list_variable_keys
export list_dual_keys
export list_parameter_keys
export list_aux_variable_keys
export list_expression_keys
export list_variable_names
export list_dual_names
export list_parameter_names
export list_aux_variable_names
export list_expression_names
export read_variable
export read_dual
export read_parameter
export read_aux_variable
export read_expression
export read_variables
export read_duals
export read_parameters
export read_aux_variables
export read_expressions
export get_realized_timestamps
export get_global_normalization_constant
export get_objective_value
export read_optimizer_stats

## Utils Exports
export OptimizationProblemOutputs
export OptimizationProblemOutputsExport
export OptimizerStats
export get_all_constraint_index
export get_all_variable_index
export get_constraint_index
export get_variable_index
export list_recorder_events
export jump_value
export ConstraintBounds
export VariableBounds

# Internal accessors needed by downstream packages
export get_network_model
export get_value
export get_initial_conditions_data
export get_initial_condition_value
export get_objective_expression
export get_formulation
export get_settings
export get_rebuild_model
export get_release_model
export is_released
export set_released!

# Expression infrastructure (needed by add_to_expression.jl implementations)
export get_parameter
export get_parameter_array
export get_network_reduction
export get_multiplier_array
export get_parameter_column_refs
export get_default_time_series_type
export add_expression_container!

# Initial condition infrastructure (extension points for POM)
export update_initial_conditions!

# Key Types (defined in IOM)
export OptimizationContainerKey
export VariableKey
export ConstraintKey
export ParameterKey
export ExpressionKey
export AuxVarKey
export ComponentPairKey

# Abstract Key Types (from InfrastructureSystems.Optimization)
export VariableType
export ConstraintType
export AuxVariableType
export ParameterType
export InitialConditionType
export ExpressionType

# objective_function folder exports
export StartupCostParameter
export ShutdownCostParameter
export OnStatusParameter

# core folder exports
# optimization_container.jl refactor
# parameter container builders
export LeftHandSideTimeSeriesParameter
export get_lhs_parameter_values, has_lhs_parameter_component, get_value_length
export set_rebuild_model!

# Per-step component statuses
export AbstractComponentStatuses, AllComponentsActive, ComponentStatusArray
export get_component_statuses, get_component_status, get_on_status
export get_component_status_array, scaled_by_component_status
export component_axis, component_axis_type, each_component_entry
export fixed_when_inactive, fix_inactive_variables!

# Schedule catalog
export ScheduleCatalog, schedule_candidates, get_candidates, get_catalog_system_uuid
export get_schedule_catalog!, reset_schedule_catalog!

# Rebuilds and per-step parameter refresh
export requires_rebuild, should_add_parameter, on_parameter_reused!
export reset_optimization_model!, rebuild_model!, update_model_parameters!
export add_time_series_parameter_container!,
    add_cost_function_parameter_container!,
    add_variable_value_parameter_container!,
    add_event_parameter_container!,
    add_param_container_split_axes!,
    add_param_container_shared_axes!
export remove_undef!

# Bulk-added: symbols used by POM but previously not exported
# Network reduction tracker access (the tracker machinery itself lives in POM)
export get_reduced_branch_tracker
export get_modeled_branch_types
# Container/variable helpers
export add_variable_container!, add_constraint_dual!
export add_to_objective_invariant_expression!, lazy_container_addition!
export get_parameter_multiplier_array, get_aux_variable, get_condition
export supports_milp, get_quadratic_cost_per_system_unit
export add_sparse_pwl_interpolation_variables!
export JuMPOrFloat
# Constraint helpers
export add_range_constraints!, add_parameterized_upper_bound_range_constraints
export add_parameterized_lower_bound_range_constraints
export add_reserve_bound_range_constraints!, add_commitment_bound_range_constraints!
export add_semicontinuous_range_constraints!, add_semicontinuous_ramp_constraints!
export add_slacked_range_constraints!, fill_slacked_range_constraints!
# Cost helpers
export add_shut_down_cost!, add_start_up_cost!
export add_shut_down_cost_per_device!, add_start_up_cost_per_device!
export add_shut_down_cost_to_objective!, add_shut_down_cost_time_series_to_objective!
export add_start_up_cost_to_objective!, add_start_up_cost_time_series_to_objective!
export add_variable_cost_per_device!
export add_proportional_cost_per_device!,
    add_proportional_cost_maybe_time_variant_per_device!
export add_proportional_cost_to_objective!
export add_proportional_cost_maybe_time_variant_to_objective!
export add_pwl_term_lambda!, _get_sos_value, _onvar_cost
export uses_commitment_variables
export add_cost_to_expression!, add_variant_cost_to_expression!
# Duration constraint helpers
export device_duration_compact_retrospective!
export device_duration_parameters!, device_duration_retrospective!
# Ramp helpers
export add_linear_ramp_constraints!, add_commitment_gated_linear_ramp_constraints!
export get_ramp_constraint_devices, default_ramp_constraint_devices
export get_minutes_per_period
export get_min_max_bounds
export get_min_max_bound_values
# Service/misc helpers
# NOTE: get_time_series NOT exported — conflicts with IS.get_time_series. Use IOM.get_time_series.
# Extension point functions
export add_service_variables!, requires_initialization
# End bulk-added

# more extension points
export write_outputs!
export write_model_outputs!, resolve_component_axis
export built_for_recurrent_solves
export get_incompatible_devices

# Bulk export: symbols POM needs that weren't previously exported
# Core types
export OptimizationContainer, AbstractOptimizationModel
export ArgumentConstructStage, ModelConstructStage
export EmulationModelStore, DeviceModelForBranches
export SOSStatusVariable
export OptimizationModelExportFormat
# Parameter types
export FuelCostParameter, VariableValueParameter, FixValueParameter
# Piecewise linear cost types and interface
export AbstractPiecewiseLinearCostSense
export AbstractCostAtMinParameter,
    AbstractPiecewiseLinearSlopeParameter,
    AbstractPiecewiseLinearBreakpointParameter,
    AbstractPiecewiseLinearBlockVariable,
    AbstractPiecewiseLinearBlockConstraint,
    AbstractPiecewiseLinearBlockWidthConstraint
export get_slope_parameter,
    get_breakpoint_parameter,
    get_block_variable,
    get_block_constraint,
    get_block_width_constraint,
    get_objective_sign,
    get_pwl_block_key,
    get_pwl_link_key,
    validate_pwl_cost_data,
    get_pwl_data,
    get_raw_pwl_data,
    is_nontrivial_curve,
    add_pwl_block_constraints!,
    add_pwl_cost_term!,
    add_pwl_cost_step!,
    validate_pwl_breakpoints_data,
    get_pwl_anchor_points,
    get_pwl_offset_multipliers,
    has_pwl_offset,
    add_pwl_term_to_objective!
# Logging
export LOG_GROUP_BUILD_INITIAL_CONDITIONS,
    LOG_GROUP_COST_FUNCTIONS,
    LOG_GROUP_BRANCH_CONSTRUCTIONS,
    LOG_GROUP_NETWORK_CONSTRUCTION,
    LOG_GROUP_FEEDFORWARDS_CONSTRUCTION,
    LOG_GROUP_SERVICE_CONSTUCTORS,
    LOG_GROUP_OPTIMIZATION_CONTAINER
# Container access
export get_available_components, get_attribute, get_time_steps, get_time_series_names
export get_initial_condition, get_expression, get_variable
export has_container_key, get_constraints, get_constraint, get_aux_variables
export get_optimization_container, get_internal
# Container creation
export add_constraints_container!, add_variable_cost!
# Initial conditions
export add_initial_condition_container!
export has_initial_condition_value, set_ic_quantity!, get_last_recorded_value
export set_initial_conditions_model_container!, get_initial_conditions_model_container
export get_component_type, get_component_name, add_jump_parameter
# Template/model access
export get_use_slacks, get_slack_penalty, get_template, get_model
export get_attributes, get_parameter_column_values
export get_services, get_contributing_devices, get_contributing_devices_map
export set_resolution!, finalize_template!
# JuMP access
export get_jump_model
export wait_for_serialization!
export _get_breakpoints_for_pwl_function, _add_generic_incremental_interpolation_constraint!
# Cost utilities
export get_proportional_cost_per_system_unit
# Output writing/conversion
export should_write_resulting_value, convert_output_to_natural_units
# End bulk export

export variable_cost

# Standard Expression Types (abstract and concrete)
export SystemBalanceExpressions
export RangeConstraintLBExpressions
export RangeConstraintUBExpressions
export CostExpressions
export PostContingencyExpressions
export ActivePowerBalance
export ReactivePowerBalance
export EmergencyUp
export EmergencyDown
export RawACE
export ProductionCostExpression
export ConstituentCostExpression
export FuelCostExpression
export StartUpCostExpression
export ShutDownCostExpression
export FixedCostExpression
export VOMCostExpression
export CurtailmentCostExpression
export FuelConsumptionExpression
export ActivePowerRangeExpressionLB
export ActivePowerRangeExpressionUB
export PostContingencyBranchFlow
export PostContingencyActivePowerGeneration
export NetActivePower
export DCCurrentBalance
export HVDCPowerBalance

# Standard Variable Types (used in IOM infrastructure code, consumed by POM)
export ActivePowerVariable, ActivePowerInVariable, ActivePowerOutVariable
export PowerAboveMinimumVariable
export OnVariable, StartVariable, StopVariable
export ReservationVariable
export PiecewiseLinearCostVariable
export RateofChangeConstraintSlackUp, RateofChangeConstraintSlackDown
export DCVoltage

# Abstract types needed by POM for type hierarchy
export SparseVariableType, InterpolationVariableType, BinaryInterpolationVariableType

# intended for these to stay internal, but needed for POM due to moving
# add_reserve_range_constraints! into POM (because it needs FooPowerVariableLimitsConstraint)
export UpperBound, LowerBound, BoundDirection, get_bound_direction
export FlowDirection, FromTo, ToFrom, DirectionalMinMax
export get_directional_value, reverse_directions, effective_limit
export add_directional_limit_constraints!
export validate_directional_limits, validate_directional_limit_values
export EventParameter

# External evaluation abstraction (replaces the PowerFlows-specific shims)
export AbstractEvaluator
export AbstractEvaluationData
export EvaluationContainer, EvaluationDataContainer
export initialize_evaluation_data
export evaluate!
export reset!
export is_solved
export get_evaluation_data
export get_inner_data
export get_evaluators
export get_evaluator
export add_evaluator!
export add_evaluation_data!
export reset_evaluations!
export is_from_evaluator
export bind_aux_variable!, get_bound_aux_var_keys, add_evaluator_aux_variables!
export lookup_value
export get_entry_type
export get_component_names

# Status Enums (from InfrastructureSystems)
export ModelBuildStatus
export RunStatus
export SimulationBuildStatus

# Problem Types
export AbstractOptimizationProblem

# Settings and Data Types
export Settings
export get_warm_start
export set_start_value!
export get_horizon, get_initial_time, get_optimizer, get_ext, get_interval
export get_check_components, get_initialize_model, get_initialization_file
export get_deserialize_initial_conditions, get_export_pwl_vars
export get_check_numerical_bounds, get_allow_fails
export get_optimizer_solve_log_print, get_calculate_conflict
export get_detailed_optimizer_stats, get_direct_mode_optimizer
export get_store_variable_names, get_export_optimization_model
export get_system_to_file
export use_time_series_cache
export set_horizon!, set_initial_time!, set_warm_start!
export log_values
export InitialConditionsData

# Time Mapping
export AbstractTimeMapping, NestedTimeMapping
export get_period_count, get_block_ranges, get_block_period_index
export get_periods, get_blocks, get_period_time_steps
export get_period_index, get_last_time_step, get_block_weights, validate_time_mapping
export get_time_mapping, set_time_mapping!, has_time_mapping

# Constants
export COST_EPSILON
export INITIALIZATION_PROBLEM_HORIZON_COUNT

# Re-exports from imports
export optimizer_with_attributes
export AbstractInfrastructureNetworkMatrix
export AbstractInfrastructureNetworkReductionData
export get_name
export get_optimizer_stats
export get_timestamps
export get_resolution

export get_contributing_devices
export get_contributing_devices_map
export add_contributing_device!
export contributing_device_types
export get_parameter_column_values
export update_container_parameter_values!
export export_outputs
export get_source_data
export set_source_data!

## Note: Concrete PowerModels types (ACPPowerModel, DCPPowerModel, etc.) are now
## defined and exported by PowerOperationsModels, not IOM.

#################################################################################
# Includes
# NOTE: all tracked files are either included here, or have a commented-out include.

# Core optimization types must come first
include("core/optimization_container_types.jl")       # Abstract types (VariableType, etc.)
include("core/definitions.jl")                        # Aliases and enums (needs VariableType)
# SimulationInfo is defined in IS.Simulation
include("core/optimization_container_keys.jl")        # Keys depend on types
include("core/optimization_container_utils.jl")       # key <-> type <-> field correspondences
include("core/parameter_container.jl")                # Parameter container infrastructure
include("core/abstract_model_store.jl")               # Store depends on keys
include("core/optimizer_stats.jl")                    # Stats standalone
include("core/optimization_container_metadata.jl")    # Metadata depends on keys
include("core/model_store_params.jl")                 # Store params depend on metadata
include("core/optimization_problem_outputs_export.jl") # Export config
include("core/optimization_problem_outputs.jl")       # Outputs depends on all above
include("core/schedule_catalog.jl")
include("core/model_internal.jl")                     # Internal state (needs ModelBuildStatus, ModelStoreParams)

include("core/time_series_parameter_types.jl")

# Core components
include("core/operation_model_abstract_types.jl")
include("core/service_model.jl")
include("core/device_model.jl")
include("core/external_evaluation.jl")
include("core/network_model.jl")
include("core/initial_conditions.jl")
include("core/settings.jl")
include("core/dataset.jl")
include("core/dataset_container.jl")
include("core/outputs_by_time.jl")

# Order Required
include("operation/problem_template.jl")
include("core/time_mapping.jl")
include("core/optimization_container.jl")
include("core/component_status.jl")
include("core/lhs_parameters.jl")
include("core/dual_processing.jl")

# Standard variable and expression types (after OptimizationContainer is defined)
include("core/standard_variables_expressions.jl")

# Common models - extension points for device formulations
include("common_models/interfaces.jl")
include("common_models/add_variable.jl")
include("common_models/add_auxiliary_variable.jl")
include("common_models/add_constraint_dual.jl")
include("common_models/add_jump_expressions.jl")
include("common_models/get_time_series.jl")
# PWL interpolation methods moved to quadratic_approximations/
include("common_models/constraint_helpers.jl")
include("common_models/directional_limits.jl")
include("common_models/range_constraint.jl")
include("common_models/duration_constraints.jl")
include("common_models/rateofchange_constraints.jl")

# Objective function implementations
include("objective_function/cost_term_helpers.jl") # generic helpers: add_cost_term_{invariant,variant}!
include("objective_function/common.jl")
include("objective_function/proportional.jl") # add_proportional_cost! and add_proportional_cost_maybe_time_variant!
include("objective_function/start_up_shut_down.jl") # add_{start_up, shut_down}_cost!
# add_variable_cost_to_objective! implementations and that's it (no other exported functions)
# same 5 arguments: container, variable, component, cost_curve, formulation.
include("objective_function/linear_curve.jl")
include("objective_function/quadratic_curve.jl")

# PWL cost types and interface (pure type definitions, no dependencies)
include("objective_function/pwl_cost_types.jl")

# Pure PWL formulation math (must come before cost-data-specific files)
include("objective_function/objective_function_pwl_lambda.jl") # lambda/convex combination PWL
include("objective_function/objective_function_pwl_delta.jl")  # delta/incremental block PWL

# Cost-data-specific mapping to PWL formulations
include("objective_function/piecewise_linear.jl")    # CostCurve/FuelCurve → lambda PWL
include("objective_function/value_curve_cost.jl")    # ValueCurve → delta PWL

# Quadratic approximations (PWL via SOS2)
include("quadratic_approximations/common.jl")
include("quadratic_approximations/no_approx.jl")
include("quadratic_approximations/pwl_utils.jl")
include("quadratic_approximations/incremental.jl")
include("quadratic_approximations/solver_sos2.jl")
include("quadratic_approximations/manual_sos2.jl")
include("quadratic_approximations/sawtooth.jl")
include("quadratic_approximations/epigraph.jl")
include("quadratic_approximations/nmdt_common.jl")
include("quadratic_approximations/nmdt.jl")
include("quadratic_approximations/pwmcc_cuts.jl")

# Bilinear approximations (x·y via Bin2/HybS decomposition)
include("bilinear_approximations/mccormick.jl")
include("bilinear_approximations/bin2.jl")
include("bilinear_approximations/no_approx.jl")
include("bilinear_approximations/hybs.jl")
include("bilinear_approximations/nmdt.jl")

# parameter container builders — must come after piecewise_linear.jl
# (which defines VariableValueParameter and FixValueParameter)
include("common_models/add_param_container.jl")

include("operation/optimization_model_interface.jl")
include("operation/decision_model_store.jl")
include("operation/emulation_model_store.jl")
include("operation/store_common.jl")
include("operation/initial_conditions_update_in_memory_store.jl")
include("operation/decision_model.jl")
include("operation/emulation_model.jl")
include("operation/problem_outputs.jl")
include("outputs/descriptors.jl")
include("outputs/key_traits.jl")
include("outputs/component_axes.jl")
include("outputs/store_writer.jl")
include("operation/time_series_interface.jl")
include("operation/optimization_debugging.jl")
include("operation/model_numerical_analysis_utils.jl")

include("initial_conditions/calculate_initial_condition.jl")

# Utils
include("utils/indexing.jl")
include("utils/print_pt_v3.jl")
include("utils/file_utils.jl")
include("utils/logging.jl")
include("utils/dataframes_utils.jl")
include("utils/jump_utils.jl")
include("utils/component_utils.jl")
include("utils/time_series_utils.jl")
include("utils/datetime_utils.jl")
end
