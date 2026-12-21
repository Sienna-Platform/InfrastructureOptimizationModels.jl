struct PrimalValuesCache
    variables_cache::Dict{VariableKey, JuMPArray}
    expressions_cache::Dict{ExpressionKey, JuMPArray}
end

function PrimalValuesCache()
    return PrimalValuesCache(
        Dict{VariableKey, JuMPArray}(),
        Dict{ExpressionKey, JuMPArray}(),
    )
end

function Base.empty!(pvc::PrimalValuesCache)
    empty!(pvc.variables_cache)
    empty!(pvc.expressions_cache)
    return pvc
end

mutable struct ObjectiveFunction
    invariant_terms::JuMPScalarExpr
    variant_terms::GAE
    # Variant costs added to cost expressions since the last reset, as (entry, cost) pairs.
    variant_expression_terms::Vector{Tuple{JuMP.AbstractJuMPScalar, JuMPOrFloat}}
    # Invariant part of each cost expression entry that holds variant costs.
    # `reset_variant_terms` restores the entries to it, so the variant writers can run again.
    variant_expression_baselines::IdDict{JuMP.AbstractJuMPScalar, JuMP.AbstractJuMPScalar}
    synchronized::Bool
    sense::MOI.OptimizationSense
    function ObjectiveFunction(invariant_terms::JuMPScalarExpr,
        variant_terms::GAE,
        synchronized::Bool,
        sense::MOI.OptimizationSense = MOI.MIN_SENSE)
        new(
            invariant_terms,
            variant_terms,
            Tuple{JuMP.AbstractJuMPScalar, JuMPOrFloat}[],
            IdDict{JuMP.AbstractJuMPScalar, JuMP.AbstractJuMPScalar}(),
            synchronized,
            sense,
        )
    end
end

get_invariant_terms(v::ObjectiveFunction) = v.invariant_terms
get_variant_terms(v::ObjectiveFunction) = v.variant_terms
function get_objective_expression(v::ObjectiveFunction)
    # Local binding lets inference narrow the 2-member union after the isa check
    # (a re-read of the mutable field would not be narrowed).
    invariant = v.invariant_terms
    if iszero(v.variant_terms)
        return invariant
    else
        # JuMP doesn't support expression conversion from Affn to QuadExpressions
        if isa(invariant, JuMP.GenericQuadExpr)
            # Avoid mutation of invariant term
            temp_expr = JuMP.QuadExpr()
            JuMP.add_to_expression!(temp_expr, invariant)
            return JuMP.add_to_expression!(temp_expr, v.variant_terms)
        else
            # Build a fresh expression so the getter is idempotent — mutating
            # variant_terms here would double-count the invariant terms on a
            # second call between variant resets.
            temp_expr = JuMP.AffExpr()
            JuMP.add_to_expression!(temp_expr, v.variant_terms)
            return JuMP.add_to_expression!(temp_expr, invariant)
        end
    end
end
get_sense(v::ObjectiveFunction) = v.sense
is_synchronized(v::ObjectiveFunction) = v.synchronized
set_synchronized_status!(v::ObjectiveFunction, value) = v.synchronized = value
# Overwrite `entry` in place with `value`, so references to `entry` stay valid.
function _restore_expression!(entry::JuMP.GenericAffExpr, value)
    empty!(entry.terms)
    entry.constant = zero(entry.constant)
    JuMP.add_to_expression!(entry, value)
    return
end
function _restore_expression!(entry::JuMP.GenericQuadExpr, value)
    empty!(entry.terms)
    _restore_expression!(entry.aff, zero(entry.aff))
    JuMP.add_to_expression!(entry, value)
    return
end
function reset_variant_terms(v::ObjectiveFunction)
    baselines = v.variant_expression_baselines
    # An entry's first reset saves its baseline: the entry minus its variant costs.
    new_baselines = IdDict{JuMP.AbstractJuMPScalar, JuMP.AbstractJuMPScalar}()
    for (entry, cost) in v.variant_expression_terms
        haskey(baselines, entry) && continue
        baseline = get!(() -> copy(entry), new_baselines, entry)
        JuMP.add_to_expression!(baseline, -1.0, cost)
    end
    for (entry, baseline) in new_baselines
        JuMP.drop_zeros!(baseline)
        baselines[entry] = baseline
    end
    for (entry, baseline) in baselines
        _restore_expression!(entry, baseline)
    end
    empty!(v.variant_expression_terms)
    v.variant_terms = zero(JuMP.AffExpr)
    return
end
has_variant_terms(v::ObjectiveFunction) =
    !iszero(v.variant_terms) || !isempty(v.variant_expression_terms)
set_sense!(v::ObjectiveFunction, sense::MOI.OptimizationSense) = v.sense = sense

function ObjectiveFunction()
    return ObjectiveFunction(
        zero(JuMP.GenericAffExpr{Float64, JuMP.VariableRef}),
        zero(JuMP.AffExpr),
        true,
    )
end

"""
Central mutable container holding the JuMP model, time horizon, [`Settings`](@ref),
[`AbstractTimeMapping`](@ref), decision variables, auxiliary variables, constraints, duals,
expressions, parameters, initial conditions, objective function, [`OptimizerStats`](@ref),
and [`EvaluationDataContainer`](@ref) for an optimization model.
"""
mutable struct OptimizationContainer <: AbstractOptimizationContainer
    JuMPmodel::JuMP.Model
    time_steps::UnitRange{Int}
    settings::Settings
    time_mapping::AbstractTimeMapping
    variables::OrderedDict{VariableKey, JuMPArray}
    aux_variables::OrderedDict{AuxVarKey, JuMPArray}
    duals::OrderedDict{ConstraintKey, JuMPArray}
    constraints::OrderedDict{ConstraintKey, JuMPArray}
    objective_function::ObjectiveFunction
    expressions::OrderedDict{ExpressionKey, JuMPArray}
    parameters::OrderedDict{ParameterKey, ParameterContainer}
    primal_values_cache::PrimalValuesCache
    initial_conditions::OrderedDict{InitialConditionKey, Vector{<:InitialCondition}}
    initial_conditions_data::InitialConditionsData
    infeasibility_conflict::Dict{Symbol, Array}
    global_normalization_constant::Float64
    system_uuid::Base.UUID
    optimizer_stats::OptimizerStats
    built_for_recurrent_solves::Bool
    evaluator_aux_var_keys::Vector{AuxVarKey}
    standalone_aux_var_keys::Vector{AuxVarKey}
    metadata::OptimizationContainerMetadata
    # Any non-abstract time series type — a plain `DataType` or, for a parametric
    # type named without its parameters (`DeterministicSingleTimeSeries`, i.e. a
    # `UnionAll`), the unparameterized name. The constructor rejects abstract
    # types; this covers IS time series types and duck-typed mocks alike.
    default_time_series_type::Type
    evaluation_data::EvaluationDataContainer
    serialization_task::Union{Nothing, Task}
    # Duals that `add_constraint_dual!` skipped because `dual_assigned_later` is true.
    # `check_optimization_container` errors for any entry that no later pass assigned.
    deferred_duals::Set{Tuple{DataType, DataType}}
    # The `ComponentStatusArray` of each status parameter, built once per container (see
    # `get_component_status_array`); entries are `ComponentStatusArray`s.
    component_status_cache::Dict{ParameterKey, Any}
    # The key of each key string in the container. Output dataset names are key strings, so two
    # distinct keys with one string must not coexist, whichever family they belong to.
    key_strings::Dict{String, OptimizationContainerKey}
end

"""
Construct an empty [`OptimizationContainer`](@ref) configured with `settings`, an optional
pre-existing `jump_model` (or `nothing` to create a new `JuMP.Model`), and concrete default
time-series type `T`.

# Keyword Arguments
- `global_normalization_constant::Float64`: Scaling factor dividing model quantities (e.g., system base power).
- `system_uuid::Base.UUID`: UUID of the associated system.

Throws [`InfrastructureSystems.ConflictingInputsError`](@extref) if both a custom `jump_model`
and `direct_mode_optimizer = true` in `settings` are provided.
"""
function OptimizationContainer(
    settings::Settings,
    jump_model::Union{Nothing, JuMP.Model},
    ::Type{T};
    global_normalization_constant::Float64,
    system_uuid::Base.UUID,
) where {T}
    # `T` may be a `UnionAll` (`DeterministicSingleTimeSeries`, whose IS definition
    # is parametric); unwrap it so the abstractness test sees the underlying type
    # instead of silently passing every unparameterized name.
    if isabstracttype(Base.unwrap_unionall(T))
        error("Default Time Series Type $T can't be abstract")
    end

    if !isnothing(jump_model) && get_direct_mode_optimizer(settings)
        throw(
            IS.ConflictingInputsError(
                "Externally provided JuMP models are not compatible with the direct model keyword argument. Use JuMP.direct_model before passing the custom model",
            ),
        )
    end

    return OptimizationContainer(
        isnothing(jump_model) ? JuMP.Model() : jump_model,
        1:1,
        settings,
        NoTimeMapping(),
        OrderedDict{VariableKey, JuMPArray}(),
        OrderedDict{AuxVarKey, JuMPArray}(),
        OrderedDict{ConstraintKey, JuMPArray}(),
        OrderedDict{ConstraintKey, JuMPArray}(),
        ObjectiveFunction(),
        OrderedDict{ExpressionKey, JuMPArray}(),
        OrderedDict{ParameterKey, ParameterContainer}(),
        PrimalValuesCache(),
        # Match the field's exact type (UnionAll value): stored IC vectors are
        # concretely union-typed and must be kept by reference (callers fill them
        # after assignment), so the value type cannot be narrowed.
        OrderedDict{InitialConditionKey, Vector{<:InitialCondition}}(),
        InitialConditionsData(),
        Dict{Symbol, Array}(),
        global_normalization_constant,
        system_uuid,
        OptimizerStats(),
        false,
        AuxVarKey[],
        AuxVarKey[],
        OptimizationContainerMetadata(),
        T,
        EvaluationDataContainer(),
        nothing,
        Set{Tuple{DataType, DataType}}(),
        Dict{ParameterKey, Any}(),
        Dict{String, OptimizationContainerKey}(),
    )
end

"""
Return `true` if `container` was built for recurrent (multi-step simulation) solves.
"""
built_for_recurrent_solves(container::OptimizationContainer) =
    container.built_for_recurrent_solves

"""
Return the dictionary of auxiliary variable containers stored in `container`, keyed by
[`AuxVarKey`](@ref).
"""
get_aux_variables(container::OptimizationContainer) = container.aux_variables
"""
    get_global_normalization_constant(container)

Return the global normalization constant of the model. The model divides its quantities by
this value, and the outputs multiply by it to give natural units. A power model gives the
system base power.

The [`OptimizationContainer`](@ref), the model, the model store parameters and the outputs
each have a method.
"""
get_global_normalization_constant(container::OptimizationContainer) =
    container.global_normalization_constant
get_system_uuid(container::OptimizationContainer) = container.system_uuid

"""
Return the dictionary of constraint containers stored in `container`, keyed by
[`ConstraintKey`](@ref).
"""
get_constraints(container::OptimizationContainer) = container.constraints

function cost_function_unsynch(container::OptimizationContainer)
    obj_func = get_objective_expression(container)
    if has_variant_terms(obj_func) && is_synchronized(container)
        set_synchronized_status!(obj_func, false)
        reset_variant_terms(obj_func)
    end
    return
end

function get_container_keys(container::OptimizationContainer)
    return Iterators.flatten(keys(getfield(container, f)) for f in STORE_CONTAINERS)
end

"""
Return the default [`InfrastructureSystems.TimeSeriesData`](@extref) subtype configured for
`container`.
"""
get_default_time_series_type(container::OptimizationContainer) =
    container.default_time_series_type

"""
Return the dictionary of dual variable containers stored in `container`, keyed by
[`ConstraintKey`](@ref).
"""
get_duals(container::OptimizationContainer) = container.duals
get_expressions(container::OptimizationContainer) = container.expressions
get_infeasibility_conflict(container::OptimizationContainer) =
    container.infeasibility_conflict

"""
Return the dictionary of [`InitialCondition`](@ref) vectors stored in `container`.
"""
get_initial_conditions(container::OptimizationContainer) = container.initial_conditions

"""
Return the [`InitialConditionsData`](@ref) stored in `container`.
"""
get_initial_conditions_data(container::OptimizationContainer) =
    container.initial_conditions_data

"""
Return the initial timestamp (`Dates.DateTime`) from `container`'s [`Settings`](@ref).
"""
get_initial_time(container::OptimizationContainer) = get_initial_time(container.settings)

"""
Return the underlying `JuMP.Model` of `container`.
"""
get_jump_model(container::OptimizationContainer) = container.JuMPmodel
get_metadata(container::OptimizationContainer) = container.metadata

"""
Return the [`OptimizerStats`](@ref) recorded for `container`.
"""
get_optimizer_stats(container::OptimizationContainer) = container.optimizer_stats
get_parameters(container::OptimizationContainer) = container.parameters

"""
Return the time-step resolution (`Dates.Millisecond`) from `container`'s [`Settings`](@ref).
"""
get_resolution(container::OptimizationContainer) = get_resolution(container.settings)
"""
Step length in hours. Costs and penalties given per hour multiply by it, and the outputs
writer divides a dual per model step by it (see `dual_scales_with_resolution`).
"""
get_resolution_in_hours(settings::Settings) =
    Dates.value(get_resolution(settings)) / MILLISECONDS_IN_HOUR
get_resolution_in_hours(container::OptimizationContainer) =
    get_resolution_in_hours(container.settings)

"""
Return the [`Settings`](@ref) of `container`.
"""
get_settings(container::OptimizationContainer) = container.settings

"""
Return the `UnitRange{Int}` of model time steps in `container`.
"""
get_time_steps(container::OptimizationContainer) = container.time_steps
get_variables(container::OptimizationContainer) = container.variables

set_initial_conditions_data!(container::OptimizationContainer, data) =
    container.initial_conditions_data = data

"""
Return the objective function object of `container`.
"""
get_objective_expression(container::OptimizationContainer) = container.objective_function

get_serialization_task(container::OptimizationContainer) = container.serialization_task

"""
Return `true` if [`set_time_mapping!`](@ref) attached an [`AbstractTimeMapping`](@ref) to `container`.
"""
has_time_mapping(container::OptimizationContainer) =
    _has_time_mapping(container.time_mapping)

_has_time_mapping(::NoTimeMapping) = false
_has_time_mapping(::AbstractTimeMapping) = true

"""
Return the [`AbstractTimeMapping`](@ref) attached to `container`. Errors if none has been
set via [`set_time_mapping!`](@ref).
"""
function get_time_mapping(container::OptimizationContainer)
    return _get_time_mapping(container.time_mapping)
end

function _get_time_mapping(::NoTimeMapping)
    error("The OptimizationContainer has no time mapping. Call set_time_mapping! first.")
end

_get_time_mapping(time_mapping::AbstractTimeMapping) = time_mapping

"""
Attach `time_mapping` to `container`.
"""
function set_time_mapping!(
    container::OptimizationContainer,
    time_mapping::AbstractTimeMapping,
)
    container.time_mapping = time_mapping
    return
end

function set_serialization_task!(container::OptimizationContainer, task::Task)
    container.serialization_task = task
    return
end

"""
Wait for any asynchronous serialization task attached to `container` to finish and clear the
task reference.
"""
function wait_for_serialization!(container::OptimizationContainer)
    task = container.serialization_task
    task === nothing && return
    wait(task)
    container.serialization_task = nothing
    return
end
is_synchronized(container::OptimizationContainer) =
    container.objective_function.synchronized
set_time_steps!(container::OptimizationContainer, time_steps::UnitRange{Int64}) =
    container.time_steps = time_steps

"""
    get_evaluation_data(container::OptimizationContainer)
    get_evaluation_data(container::OptimizationContainer, T::DataType)

Return the [`EvaluationDataContainer`](@ref) of the container, or the runtime data of the
evaluator type `T`.
"""
get_evaluation_data(container::OptimizationContainer) = container.evaluation_data
get_deferred_duals(container::OptimizationContainer) = container.deferred_duals
get_evaluation_data(container::OptimizationContainer, T::DataType) =
    container.evaluation_data[T]

"Store [`AbstractEvaluationData`](@ref) `data` in `container` under the evaluator type `T`."
add_evaluation_data!(
    container::OptimizationContainer,
    T::DataType,
    data::AbstractEvaluationData,
) = add_evaluation_data!(container.evaluation_data, T, data)

"""
    bind_aux_variable!(container, T::DataType, key::AuxVarKey)

Record that the evaluator registered under `T` produces the auxiliary variable
[`AuxVarKey`](@ref) `key` in `container`. After each solve, `calculate_aux_variables!` calls
`calculate_aux_variable_value!` for `key` with the runtime data of that evaluator.
Each auxiliary variable has exactly one evaluator: binding `key` to a second evaluator throws.
"""
function bind_aux_variable!(container::OptimizationContainer, T::DataType, key::AuxVarKey)
    data = get_evaluation_data(container)
    if !haskey(data, T)
        throw(
            ArgumentError(
                "No evaluation data is registered for $T. " *
                "Call add_evaluation_data! before bind_aux_variable!.",
            ),
        )
    end
    if !haskey(get_aux_variables(container), key)
        throw(
            ArgumentError(
                "The container has no aux variable $(encode_key_as_string(key)). " *
                "Add its container before binding it.",
            ),
        )
    end
    aux_type = get_entry_type(key)
    if !is_from_evaluator(aux_type)
        throw(
            ArgumentError(
                "$aux_type is not an evaluator aux variable. " *
                "Define is_from_evaluator(::Type{$aux_type}) = true.",
            ),
        )
    end
    # After each solve, every evaluator bound to a key writes it, so a key bound to two
    # evaluators would have the later one silently overwrite the earlier one. Binding the
    # same evaluator to the same key again is a no-op.
    for (other, other_keys) in data.aux_var_keys
        if other != T && key in other_keys
            throw(
                ArgumentError(
                    "The aux variable $(encode_key_as_string(key)) is already bound to " *
                    "$other, so $T cannot also produce it. Each aux variable must " *
                    "come from exactly one evaluator.",
                ),
            )
        end
    end
    bound = get!(data.aux_var_keys, T, AuxVarKey[])
    key in bound || push!(bound, key)
    return
end

"Return the aux variable keys bound to the evaluator registered under `T`."
get_bound_aux_var_keys(container::OptimizationContainer, T::DataType) =
    get(get_evaluation_data(container).aux_var_keys, T, AuxVarKey[])

"""
Reset all [`AbstractEvaluationData`](@ref) entries registered in `container` via
[`reset!`](@ref).
"""
function reset_evaluations!(container::OptimizationContainer)
    for data in values(get_evaluation_data(container))
        reset!(data)
    end
    return
end

"""
Return `true` if `container` stores an entry of key type `T`, component type `U`, and
optional metadata string `meta`.
"""
@generated function has_container_key(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    # without the QuoteNode, we'd get <field_name> when interpolated, not :<field_name>
    # also, QuoteNode(foo) evaluates foo then quotes, whereas :(foo) quotes first.
    field = QuoteNode(field_for_type(T))
    K = key_for_type(T)
    return :(return haskey(getfield(container, $field), $K(T, U, meta)))
end

function is_milp(container::OptimizationContainer)::Bool
    !supports_milp(container) && return false
    # `num_constraints` just reads a count; `all_constraints` materializes the full
    # index vector on every call (also invoked per `add_dual_container!`).
    jump_model = get_jump_model(container)
    return JuMP.num_constraints(jump_model, JuMP.VariableRef, JuMP.MOI.ZeroOne) > 0 ||
           JuMP.num_constraints(jump_model, JuMP.VariableRef, JuMP.MOI.Integer) > 0
end

"""
Return `true` if the optimizer attached to `container`'s JuMP model supports binary and
integer variables (MILP).
"""
function supports_milp(container::OptimizationContainer)
    jump_model = get_jump_model(container)
    return supports_milp(jump_model)
end

function validate_warm_start_support(JuMPmodel::JuMP.Model, warm_start_enabled::Bool)
    !warm_start_enabled && return warm_start_enabled
    solver_supports_warm_start =
        MOI.supports(JuMP.backend(JuMPmodel), MOI.VariablePrimalStart(), MOI.VariableIndex)
    if !solver_supports_warm_start
        solver_name = JuMP.solver_name(JuMPmodel)
        @warn("$(solver_name) does not support warm start")
    end
    return solver_supports_warm_start
end

function make_empty_jump_model_with_settings(ic_settings::Settings)
    optimizer = get_optimizer(ic_settings)
    JuMPmodel = JuMP.Model(optimizer)
    warm_start_enabled = get_warm_start(ic_settings)
    solver_supports_warm_start = validate_warm_start_support(JuMPmodel, warm_start_enabled)
    set_warm_start!(ic_settings, solver_supports_warm_start)
    if get_optimizer_solve_log_print(ic_settings)
        JuMP.unset_silent(JuMPmodel)
        @debug "optimizer unset to silent" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
    else
        JuMP.set_silent(JuMPmodel)
        @debug "optimizer set to silent" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
    end
    return JuMPmodel
end

function finalize_jump_model!(container::OptimizationContainer, settings::Settings)
    @debug "Instantiating the JuMP model" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
    if built_for_recurrent_solves(container) && isnothing(get_optimizer(settings))
        throw(
            IS.ConflictingInputsError(
                "Optimizer can not be nothing when building for recurrent solves",
            ),
        )
    end

    if get_direct_mode_optimizer(settings)
        optimizer = () -> MOI.instantiate(get_optimizer(settings))
        container.JuMPmodel = JuMP.direct_model(optimizer())
    elseif isnothing(get_optimizer(settings))
        @debug "The optimization model has no optimizer attached" _group =
            LOG_GROUP_OPTIMIZATION_CONTAINER
    else
        JuMP.set_optimizer(get_jump_model(container), get_optimizer(settings))
    end

    JuMPmodel = get_jump_model(container)
    warm_start_enabled = get_warm_start(settings)
    solver_supports_warm_start = validate_warm_start_support(JuMPmodel, warm_start_enabled)
    set_warm_start!(settings, solver_supports_warm_start)

    JuMP.set_string_names_on_creation(JuMPmodel, get_store_variable_names(settings))

    @debug begin
        JuMP.set_string_names_on_creation(JuMPmodel, true)
    end
    if get_optimizer_solve_log_print(settings)
        JuMP.unset_silent(JuMPmodel)
        @debug "optimizer unset to silent" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
    else
        JuMP.set_silent(JuMPmodel)
        @debug "optimizer set to silent" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
    end
    return
end

# TODO TS refactor:
temp_get_forecast_initial_timestamp(::IS.InfrastructureSystemsContainer) =
    UNSET_FORECAST_INI_TIME

"""
Initialize `container` before model construction: resolve the initial timestamp from `sys`
if unset, compute `container.time_steps` from horizon and resolution in [`Settings`](@ref),
warn on very large estimated variable counts, and finalize the JuMP model and
[`OptimizerStats`](@ref).

The three-argument method `(container, template, sys)` finalizes the JuMP model and
optimizer statistics directly.
"""
function init_optimization_container!(
    container::OptimizationContainer,
    network_model::NetworkModel{T},
    sys::IS.InfrastructureSystemsContainer,
    device_count::Int,
) where {T <: AbstractNetworkModel}
    # The order of operations matter
    # stateful unit system is being phased out; POM should no longer need this.
    # temp_set_units_base_system!(sys, "SYSTEM_BASE")
    settings = get_settings(container)

    if get_initial_time(settings) == UNSET_INI_TIME
        if get_default_time_series_type(container) <: IS.AbstractDeterministic
            # set_initial_time!(settings, IS.get_forecast_initial_timestamp(sys))
            set_initial_time!(settings, temp_get_forecast_initial_timestamp(sys))
        elseif get_default_time_series_type(container) <: IS.SingleTimeSeries
            # TODO TS refactor:
            ini_time, _ = IS.check_time_series_consistency(sys.data, IS.SingleTimeSeries)
            set_initial_time!(settings, ini_time)
        end
    end

    if get_resolution(settings) == UNSET_RESOLUTION
        error("Resolution not set in the model. Can't continue with the build.")
    end

    horizon_count = (get_horizon(settings) ÷ get_resolution(settings))
    @assert horizon_count > 0
    container.time_steps = 1:horizon_count

    # The 10e6 limit is based on the sizes of the lp benchmark problems http://plato.asu.edu/ftp/lpcom.html
    # The maximum numbers of constraints and variables in the benchmark problems is 1,918,399 and 1,259,121,
    # respectively. See also https://prod-ng.sandia.gov/techlib-noauth/access-control.cgi/2013/138847.pdf
    variable_count_estimate = length(container.time_steps) * device_count

    if variable_count_estimate > 10e6
        @warn(
            "The lower estimate of total number of variables that will be created in the model is $(variable_count_estimate). \\
            The total number of variables might be larger than 10e6 and could lead to large build or solve times."
        )
    end

    _finalize_optimization_container!(container)
    return
end

function init_optimization_container!(
    container::OptimizationContainer,
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
)
    _finalize_optimization_container!(container)
    return
end

function _finalize_optimization_container!(container::OptimizationContainer)
    settings = get_settings(container)
    stats = get_optimizer_stats(container)
    stats.detailed_stats = get_detailed_optimizer_stats(settings)
    finalize_jump_model!(container, settings)
    return
end

"""
    reset_optimization_model!(container)

Empty the container for a rebuild: its variables, auxiliary variables, constraints,
expressions, duals, objective function, initial-condition data and the JuMP model itself.

The parameter containers (`container.parameters`) and initial conditions are kept unchanged,
with the values and multipliers written for the current step, so a rebuild reuses them (see
[`should_add_parameter`](@ref)). A model that rebuilds holds them as `Float64` (see
[`get_param_eltype`](@ref)); entries held as JuMP parameters would refer to the emptied JuMP
model.
"""
function reset_optimization_model!(container::OptimizationContainer)
    for field in [:variables, :aux_variables, :constraints, :expressions, :duals]
        empty!(getfield(container, field))
    end
    empty!(container.evaluator_aux_var_keys)
    empty!(container.standalone_aux_var_keys)
    empty!(get_evaluation_data(container))
    container.initial_conditions_data = InitialConditionsData()
    container.objective_function = ObjectiveFunction()
    container.primal_values_cache = PrimalValuesCache()
    empty!(container.component_status_cache)
    empty!(container.deferred_duals)
    empty!(container.key_strings)
    for key in keys(container.parameters)
        _register_key_string!(container, key)
    end
    for key in keys(container.initial_conditions)
        _register_key_string!(container, key)
    end
    JuMP.empty!(get_jump_model(container))
    return
end

function check_parameter_multiplier_values(multiplier_array::DenseAxisArray)
    return !all(isnan, multiplier_array.data)
end

function check_parameter_multiplier_values(multiplier_array::SparseAxisArray)
    return !all(isnan, values(multiplier_array.data))
end

function check_optimization_container(container::OptimizationContainer)
    for (k, param_container) in container.parameters
        valid = check_parameter_multiplier_values(param_container.multiplier_array)
        if !valid
            error("The model container has invalid values in $(encode_key_as_string(k))")
        end
    end
    _check_evaluator_aux_var_bindings(container)
    _check_deferred_duals(container)
    return
end

function _check_deferred_duals(container::OptimizationContainer)
    dual_keys = keys(get_duals(container))
    for (constraint_type, component_type) in get_deferred_duals(container)
        assigned = any(
            key ->
                get_entry_type(key) === constraint_type &&
                    get_component_type(key) === component_type,
            dual_keys,
        )
        if !assigned
            error(
                "The dual of $constraint_type for $component_type was requested, but no " *
                "build pass assigned it. dual_assigned_later is true for this type, so " *
                "the pass that adds its rows must call assign_dual_variable!. That pass " *
                "did not run.",
            )
        end
    end
    return
end

function _check_evaluator_aux_var_bindings(container::OptimizationContainer)
    data = get_evaluation_data(container)
    bound = Set{AuxVarKey}()
    for (T, keys_T) in data.aux_var_keys
        haskey(data, T) ||
            error("Aux variables are bound to $T, which has no evaluation data.")
        union!(bound, keys_T)
    end
    for key in keys(get_aux_variables(container))
        if is_from_evaluator(get_entry_type(key)) && key ∉ bound
            error(
                "The aux variable $(encode_key_as_string(key)) comes from an evaluator, " *
                "but no evaluator binds it. The code that adds it must call " *
                "bind_aux_variable!.",
            )
        end
    end
    return
end

function get_problem_size(container::OptimizationContainer)
    model = get_jump_model(container)
    vars = JuMP.num_variables(model)
    cons = 0
    for (exp, c_type) in JuMP.list_of_constraint_types(model)
        cons += JuMP.num_constraints(model, exp, c_type)
    end
    return "The current total number of variables is $(vars) and total number of constraints is $(cons)"
end

function update_objective_function!(container::OptimizationContainer)
    JuMP.@objective(
        get_jump_model(container),
        get_sense(container.objective_function),
        get_objective_expression(container.objective_function)
    )
    return
end

"""
Execute the optimizer on the container's JuMP model, compute aux/dual variables,
and return the run status.
`context` is the [`AbstractSolveContext`](@ref) of this solve. The standalone aux
variables get it.
"""
function execute_optimizer!(
    container::OptimizationContainer,
    system::IS.InfrastructureSystemsContainer,
    context::AbstractSolveContext,
)
    optimizer_stats = get_optimizer_stats(container)
    empty!(container.primal_values_cache)

    jump_model = get_jump_model(container)

    model_status = MOI.NO_SOLUTION::MOI.ResultStatusCode
    conflict_status = MOI.COMPUTE_CONFLICT_NOT_CALLED

    try_count = 0
    while model_status != MOI.FEASIBLE_POINT::MOI.ResultStatusCode
        _,
        optimizer_stats.timed_solve_time,
        optimizer_stats.solve_bytes_alloc,
        optimizer_stats.sec_in_gc = @timed JuMP.optimize!(jump_model)
        model_status = JuMP.primal_status(jump_model)

        if model_status != MOI.FEASIBLE_POINT::MOI.ResultStatusCode
            if get_calculate_conflict(get_settings(container))
                @warn "Optimizer returned $model_status computing conflict"
                conflict_status = compute_conflict!(container)
                if conflict_status == MOI.CONFLICT_FOUND
                    return RunStatus.FAILED
                end
            else
                @warn "Optimizer returned $model_status trying optimize! again"
            end

            try_count += 1
            if try_count > MAX_OPTIMIZE_TRIES
                @error "Optimizer returned $model_status after $MAX_OPTIMIZE_TRIES optimize! attempts"
                return RunStatus.FAILED
            end
        end
    end

    # The optimizer stats read the objective value, which the MILP dual computation makes
    # unreadable, so they are written first. Aux variables are computed last so they can
    # read dual values; primal values must be read through `lookup_value`.
    write_optimizer_stats!(container)

    dual_status, optimizer_stats.timed_calculate_dual_variables =
        @timed calculate_dual_variables!(container, system, is_milp(container))
    dual_status == RunStatus.FAILED && return RunStatus.FAILED

    _, optimizer_stats.timed_calculate_aux_variables =
        @timed calculate_aux_variables!(container, system, context)

    return RunStatus.SUCCESSFULLY_FINALIZED
end

function compute_conflict!(container::OptimizationContainer)
    jump_model = get_jump_model(container)
    settings = get_settings(container)
    JuMP.unset_silent(jump_model)
    jump_model.is_model_dirty = false
    conflict = container.infeasibility_conflict
    # Only the `JuMP.compute_conflict!` call itself signals whether the optimizer
    # supports IIS/conflict refining. Keep its `try` narrow so that a failure to
    # *read back* the conflict of a single constraint container (below) is not
    # misreported as "optimizer doesn't support IIS" and does not discard the
    # conflict that was successfully computed.
    try
        JuMP.compute_conflict!(jump_model)
    catch e
        jump_model.is_model_dirty = true
        if isa(e, MethodError)
            @info "Can't compute conflict, check that your optimizer supports conflict refining/IIS"
        else
            @error "Can't compute conflict" exception = (e, catch_backtrace())
        end
        return MOI.NO_CONFLICT_EXISTS
    end

    conflict_status = MOI.get(jump_model, MOI.ConflictStatus())
    if conflict_status != MOI.CONFLICT_FOUND
        @error "No conflict could be found for the model. Status: $conflict_status"
        if !get_optimizer_solve_log_print(settings)
            JuMP.set_silent(jump_model)
        end
        return conflict_status
    end

    # Label each constraint container independently: a failure to read the
    # conflict status of one container (e.g. an unsupported constraint type)
    # must not abort the loop and hide the conflict found for the others.
    for (key, field_container) in get_constraints(container)
        conflict_indices = try
            check_conflict_status(jump_model, field_container)
        catch e
            @warn "Could not read conflict status for $key; skipping" exception =
                (e, catch_backtrace())
            continue
        end
        if isempty(conflict_indices)
            @info "Conflict Index returned empty for $key"
        else
            conflict[encode_key(key)] = conflict_indices
        end
    end

    msg = IOBuffer()
    for (k, v) in conflict
        PrettyTables.pretty_table(msg, v; column_labels = [k])
    end
    @error "Constraints participating in conflict basis (IIS) \n\n$(String(take!(msg)))"

    if !get_optimizer_solve_log_print(settings)
        JuMP.set_silent(jump_model)
    end
    return conflict_status
end

function write_optimizer_stats!(container::OptimizationContainer)
    write_optimizer_stats!(get_optimizer_stats(container), get_jump_model(container))
    return
end

"""
Export the `JuMP.Model` stored in `container` to `save_path` in MathOptFormat (or another
format inferred from the file extension by JuMP).
"""
function serialize_optimization_model(container::OptimizationContainer, save_path::String)
    serialize_jump_optimization_model(get_jump_model(container), save_path)
    return
end

function serialize_metadata!(container::OptimizationContainer, output_dir::String)
    for key in Iterators.flatten((
        keys(container.constraints),
        keys(container.duals),
        keys(container.parameters),
        keys(container.variables),
        keys(container.aux_variables),
        keys(container.expressions),
    ))
        encoded_key = encode_key_as_string(key)
        if has_container_key(container.metadata, encoded_key)
            # Constraints and Duals can store the same key.
            IS.@assert_op key ==
                          get_container_key(container.metadata, encoded_key)
        end
        add_container_key!(container.metadata, encoded_key, key)
    end

    filename = _make_metadata_filename(output_dir)
    Serialization.serialize(filename, container.metadata)
    @debug "Serialized container keys to $filename" _group = IS.LOG_GROUP_SERIALIZATION
end

function deserialize_metadata!(
    container::OptimizationContainer,
    output_dir::String,
    model_name,
)
    merge!(
        container.metadata.container_key_lookup,
        deserialize_metadata(
            OptimizationContainerMetadata,
            output_dir,
            model_name,
        ),
    )
    return
end

"""
Reject 1D dense/sparse JuMP containers (issue #15): variable/constraint/expression/dual
containers must always be indexable as `x[i, j]`, never as a bare vector `x[i]`. Containers
with 3+ dimensions (e.g. PWL sparse containers keyed on `(name, segment, time)`) are fine.
"""
function _check_container_dims(key::OptimizationContainerKey, value)
    if value isa Union{JuMP.Containers.DenseAxisArray, JuMP.Containers.SparseAxisArray}
        IS.@assert_op ndims(value) >= 2
    end
    return
end

"""
Record `key` under its `encode_key_as_string`. Throw an `ArgumentError` when a different key of
any family has the same string. The same key passes, as a constraint and its dual share a key.
"""
function _register_key_string!(
    container::OptimizationContainer,
    key::OptimizationContainerKey,
)
    key_string = encode_key_as_string(key)
    other = get!(container.key_strings, key_string, key)
    if other != key
        throw(
            ArgumentError(
                "The keys $(_key_description(key)) and $(_key_description(other)) " *
                "have the same key string \"$key_string\". Rename one entry type " *
                "or component type.",
            ),
        )
    end
    return
end

function _key_description(key::OptimizationContainerKey{T, U}) where {T, U}
    return "$(nameof(typeof(key))){$(parentmodule(T)).$(nameof(T)), $(parentmodule(U)).$(nameof(U))}"
end

# PERF: compilation hotspot. from string conversion at the container[key] = value line?
function _assign_container!(
    opt_container::OptimizationContainer,
    container::OrderedDict,
    key::OptimizationContainerKey,
    value,
)
    if haskey(container, key)
        @error "$(encode_key(key)) is already stored" sort!(
            encode_key.(keys(container)),
        )
        throw(IS.InvalidValue("$key is already stored"))
    end
    _check_container_dims(key, value)
    _register_key_string!(opt_container, key)
    container[key] = value
    @debug "Added container entry $(typeof(key)) $(encode_key(key))" _group =
        LOG_GROUP_OPTIMIZATION_CONTAINER
    return
end

########################### Generic Container Access ########################################

"""
Generic container entry getter. Dispatches on key type to access the correct field.
Replaces per-type get_variable, get_aux_variable, get_constraint, etc. by key.
"""
@generated function _get_entry(
    container::OptimizationContainer,
    key::OptimizationContainerKey{T, U},
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    field = QuoteNode(field_for_type(T))
    return quote
        val = get(getfield(container, $field), key, nothing)
        if isnothing(val)
            throw(
                IS.InvalidValue(
                    "$(encode_key(key)) is not stored. $(encode_key.(collect(keys(getfield(container, $field)))))",
                ),
            )
        end
        return val
    end
end

"""
Generic container entry getter by entry type and component type.
Constructs the appropriate key and delegates to the key-based _get_entry.
"""
@generated function _get_entry(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    K = key_for_type(T)
    return :(return _get_entry(container, $K(T, U, meta)))
end

########################### Generic Container Creation ######################################

@generated function _add_container!(
    opt_container::OptimizationContainer,
    key::OptimizationContainerKey{T, U},
    ::Type{E},
    sparse::Bool,
    axs::Vararg{Any, N},
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
    E,
    N,
}
    field = QuoteNode(field_for_type(T))
    return quote
        if sparse
            value = sparse_container_spec(E, axs...)
        else
            value = container_spec(E, axs...)
        end
        _assign_container!(opt_container, getfield(opt_container, $field), key, value)
        return value
    end
end

"""
Key-constructing overload: builds the key from (T, U, meta) then delegates.
"""
@generated function _add_container!(
    opt_container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    ::Type{E},
    sparse::Bool,
    axs::Vararg{Any, N};
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
    E,
    N,
}
    K = key_for_type(T)
    return :(return _add_container!(opt_container, $K(T, U, meta), E, sparse, axs...))
end

####################################### Variable Container #################################
"""
Allocate and register a `JuMP.VariableRef` container in `container` under
[`VariableKey`](@ref)`(T, U, meta)` with axes `axs...`.

Pass `sparse = true` to allocate a `SparseAxisArray` instead of a `DenseAxisArray`.
Overloads also accept `meta::String` positionally before `axs...`, or omit `axs...` when
`T <: `[`SparseVariableType`](@ref) (allocating an empty `SparseAxisArray` keyed by
`sparse_variable_key_type(T)`).
"""
function add_variable_container!(
    container::OptimizationContainer, ::Type{T}, ::Type{U}, axs::Vararg{Any, N};
    sparse = false, meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: VariableType,
    U <: InfrastructureSystemsType,
    N,
}
    return _add_container!(container, T, U, JuMP.VariableRef, sparse, axs...; meta = meta)
end

function add_variable_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta::String,
    axs::Vararg{Any, N};
    sparse = false,
) where {
    T <: VariableType,
    U <: InfrastructureSystemsType,
    N,
}
    return _add_container!(container, T, U, JuMP.VariableRef, sparse, axs...; meta = meta)
end

"""
Key tuple type for the empty `SparseAxisArray` auto-created for a [`SparseVariableType`](@ref).

Defaults to the 3D device PWL shape `(device_name, segment, time)`. A variable type
that needs an extra axis - e.g. a per-service reserve block keyed
`(service_name, device_name, segment, time)` - overrides this method to widen the key. Downstream
packages extend it for their own sparse variable types.
"""
sparse_variable_key_type(::Type{<:SparseVariableType}) = Tuple{String, Int, Int}

function _get_pwl_variables_container(::Type{T}) where {T <: SparseVariableType}
    return SparseAxisArray(Dict{sparse_variable_key_type(T), JuMP.VariableRef}())
end

function add_variable_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U};
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: SparseVariableType,
    U <: InfrastructureSystemsType,
}
    var_key = VariableKey(T, U, meta)
    _assign_container!(
        container,
        container.variables,
        var_key,
        _get_pwl_variables_container(T),
    )
    return container.variables[var_key]
end

function get_variable_keys(container::OptimizationContainer)
    return collect(keys(container.variables))
end

"""
Return the variable container stored in `container` under [`VariableKey`](@ref) `key` (or
under `VariableKey(T, U, meta)`). Throws [`InfrastructureSystems.InvalidValue`](@extref) if
not found.
"""
get_variable(container::OptimizationContainer, key::VariableKey) =
    _get_entry(container, key)

get_variable(
    container::OptimizationContainer, ::Type{T}, ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    T <: VariableType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

##################################### AuxVariable Container ################################
add_aux_variable_container!(
    container::OptimizationContainer, ::Type{T}, ::Type{U}, axs::Vararg{Any, N};
    sparse = false, meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: AuxVariableType,
    U <: InfrastructureSystemsType,
    N,
} = _add_container!(container, T, U, Float64, sparse, axs...; meta = meta)

function get_aux_variable_keys(container::OptimizationContainer)
    return collect(keys(container.aux_variables))
end

"""
Return the auxiliary variable container stored in `container` under [`AuxVarKey`](@ref)
`key` (or under `AuxVarKey(T, U, meta)`). Throws
[`InfrastructureSystems.InvalidValue`](@extref) if not found.
"""
get_aux_variable(container::OptimizationContainer, key::AuxVarKey) =
    _get_entry(container, key)

get_aux_variable(
    container::OptimizationContainer, ::Type{T}, ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    T <: AuxVariableType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

##################################### DualVariable Container ################################
function add_dual_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs::Vararg{Any, N};
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ConstraintType,
    U <: InfrastructureSystemsType,
    N,
}
    if is_milp(container)
        @warn("The model has resulted in a MILP, \\
              dual value retrieval requires solving an additional Linear Program \\
              which increases simulation time and the outputs could be innacurate.")
    end
    const_key = ConstraintKey(T, U, meta)
    if sparse
        dual_container = sparse_container_spec(Float64, axs...)
    else
        dual_container = container_spec(Float64, axs...)
    end
    _assign_container!(container, container.duals, const_key, dual_container)
    return dual_container
end

function get_dual_keys(container::OptimizationContainer)
    return collect(keys(container.duals))
end

##################################### Constraint Container #################################
"""
Allocate and register a `JuMP.ConstraintRef` container in `container` under
[`ConstraintKey`](@ref)`(T, U, meta)` with axes `axs...`.

Pass `sparse = true` to allocate a `SparseAxisArray` instead of a `DenseAxisArray`.
"""
function add_constraints_container!(
    container::OptimizationContainer, ::Type{T}, ::Type{U}, axs::Vararg{Any, N};
    sparse = false, meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ConstraintType,
    U <: InfrastructureSystemsType,
    N,
}
    return _add_container!(container, T, U, JuMP.ConstraintRef, sparse, axs...; meta = meta)
end

function get_constraint_keys(container::OptimizationContainer)
    return collect(keys(container.constraints))
end

"""
Return the constraint container stored in `container` under [`ConstraintKey`](@ref) `key`
(or under `ConstraintKey(T, U, meta)`). Throws
[`InfrastructureSystems.InvalidValue`](@extref) if not found.
"""
get_constraint(container::OptimizationContainer, key::ConstraintKey) =
    _get_entry(container, key)

get_constraint(
    container::OptimizationContainer, ::Type{T}, ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ConstraintType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

# TODO: deprecate once POM is migrated to pass types (issue #18)
get_constraint(
    container::OptimizationContainer, ::T, ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ConstraintType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

"""
Return a `Dict` mapping each [`ConstraintKey`](@ref) in `container`'s duals to a
`DataFrame` of its solved dual values.
"""
function read_duals(container::OptimizationContainer)
    time_steps = get_time_steps(container)
    return Dict(
        k => to_dataframe(_to_dense_output(jump_value.(v), time_steps), k) for
        (k, v) in get_duals(container)
    )
end

##################################### Parameter Container ##################################

"""
    get_param_eltype(container)
    get_param_eltype(container, ::Type{P})

Determine the element type for parameter arrays: `JuMP.VariableRef` for a model built for
recurrent solves without rebuilds, `Float64` otherwise. With a parameter type, `Float64` for a
parameter that [`requires_rebuild`](@ref).
"""
function get_param_eltype(container::OptimizationContainer)
    if built_for_recurrent_solves(container) && !get_rebuild_model(get_settings(container))
        return JuMP.VariableRef
    else
        return Float64
    end
end

get_param_eltype(container::OptimizationContainer, ::Type{P}) where {P <: ParameterType} =
    requires_rebuild(P) ? Float64 : get_param_eltype(container)

"""
    requires_rebuild(::Type{<:ParameterType}) -> Bool

Extension point: whether the values of a parameter type enter the model as fixed numbers
(constraint coefficients, the model's structure) rather than as JuMP parameters, so that a
model holding it must be rebuilt at every step of a recurrent solve to read refreshed
values. Default `false`; `true` for [`LeftHandSideTimeSeriesParameter`](@ref).

Such a parameter is stored as `Float64` (see [`get_param_eltype`](@ref)). Allocating one in a
container built for recurrent solves while `rebuild_model` is off throws an
[`InfrastructureSystems.ConflictingInputsError`](@extref): the formulation package sets
`rebuild_model = true` before the build, typically at template validation, so that every
parameter and initial condition is allocated as a number.
"""
requires_rebuild(::Type{<:ParameterType}) = false
requires_rebuild(::Type{<:LeftHandSideTimeSeriesParameter}) = true

function _check_rebuild_required(container::OptimizationContainer, key::ParameterKey)
    P = get_entry_type(key)
    requires_rebuild(P) || return
    built_for_recurrent_solves(container) || return
    get_rebuild_model(get_settings(container)) && return
    throw(
        IS.ConflictingInputsError(
            "$(nameof(P)) requires a rebuild at every step of a recurrent solve: set \
             rebuild_model = true in the model settings before the build (formulation \
             packages set it at template validation).",
        ),
    )
end

"""
    should_add_parameter(container, key) -> Bool
    should_add_parameter(container, key, devices, model) -> Bool

Whether a build adds the [`ParameterContainer`](@ref) `key`. A model that rebuilds every step (see
[`get_rebuild_model`](@ref)) keeps its parameter containers across rebuilds, with the values
written for the current step (see [`reset_optimization_model!`](@ref)), so an existing
container is reused rather than added again.

The four-argument form calls [`on_parameter_reused!`](@ref)`(container, key, devices, model)`
when it returns `false`, so per-build values derived from the parameter can be recomputed.
"""
should_add_parameter(container::OptimizationContainer, key::ParameterKey) =
    !(get_rebuild_model(get_settings(container)) && haskey(container.parameters, key))

function should_add_parameter(
    container::OptimizationContainer,
    key::ParameterKey,
    devices,
    model,
)
    should_add_parameter(container, key) && return true
    on_parameter_reused!(container, key, devices, model)
    return false
end

"""
    on_parameter_reused!(container, key, devices, model)

Extension point called by [`should_add_parameter`](@ref) when a rebuild reuses the [`ParameterContainer`](@ref)
`key` instead of adding it. A method recomputes what a build derives from the
parameter, such as its multipliers, for `devices` under `model`. Default: no-op.
"""
on_parameter_reused!(::OptimizationContainer, ::ParameterKey, devices, model) = nothing

"""
Allocate and register a [`ParameterContainer`](@ref) in `container` under
[`ParameterKey`](@ref) `key` with [`ParameterAttributes`](@ref) `attribute`, where the
parameter and multiplier arrays share the same axes `axs...`.

Covers [`VariableValueAttributes`](@ref), [`EventParametersAttributes`](@ref), and
[`CostFunctionAttributes`](@ref) parameter types.
"""
function add_param_container_shared_axes!(
    container::OptimizationContainer,
    key::ParameterKey,
    attribute::ParameterAttributes,
    param_type::DataType,
    axs::Vararg{Any, N};
    sparse = false,
) where {N}
    if sparse
        param_array = sparse_container_spec(param_type, axs...)
        multiplier_array = sparse_container_spec(Float64, axs...)
    else
        param_array = DenseAxisArray{param_type}(undef, axs...)
        multiplier_array = fill!(DenseAxisArray{Float64}(undef, axs...), NaN)
    end
    _check_container_dims(key, param_array)
    _check_container_dims(key, multiplier_array)
    param_container = ParameterContainer(attribute, param_array, multiplier_array)
    _check_rebuild_required(container, key)
    _assign_container!(container, container.parameters, key, param_container)
    return param_container
end

"""
Allocate and register a [`ParameterContainer`](@ref) in `container` under
[`ParameterKey`](@ref) `key` with [`ParameterAttributes`](@ref) `attribute`, where the
parameter array uses `param_axs` and the multiplier array uses `multiplier_axs`.

Used for time-series parameters ([`TimeSeriesAttributes`](@ref)) where component and
time-series axes may differ.
"""
function add_param_container_split_axes!(
    container::OptimizationContainer,
    key::ParameterKey,
    attribute::ParameterAttributes,
    param_type::DataType,
    param_axs,
    multiplier_axs,
    additional_axs,
    time_steps::UnitRange{Int};
    sparse = false,
)
    if sparse
        param_array =
            sparse_container_spec(param_type, param_axs, additional_axs..., time_steps)
        multiplier_array =
            sparse_container_spec(Float64, multiplier_axs, additional_axs..., time_steps)
    else
        param_array =
            DenseAxisArray{param_type}(undef, param_axs, additional_axs..., time_steps)
        multiplier_array =
            fill!(
                DenseAxisArray{Float64}(
                    undef,
                    multiplier_axs,
                    additional_axs...,
                    time_steps,
                ),
                NaN,
            )
    end
    param_container = ParameterContainer(attribute, param_array, multiplier_array)
    _check_rebuild_required(container, key)
    _assign_container!(container, container.parameters, key, param_container)
    return param_container
end

function get_parameter_keys(container::OptimizationContainer)
    return collect(keys(container.parameters))
end

"""
Return the [`ParameterContainer`](@ref) stored in `container` under [`ParameterKey`](@ref)
`key` (or under `ParameterKey(T, U, meta)`). Throws
[`InfrastructureSystems.InvalidValue`](@extref) if not found.
"""
get_parameter(container::OptimizationContainer, key::ParameterKey) =
    _get_entry(container, key)

get_parameter(
    container::OptimizationContainer, ::Type{T}, ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

"""
Return the underlying parameter array from the [`ParameterContainer`](@ref) stored in
`container` under `key` (or under [`ParameterKey`](@ref)`(T, U, meta)`).
"""
function get_parameter_array(container::OptimizationContainer, key)
    return get_parameter_array(get_parameter(container, key))
end

function get_parameter_array(
    container::OptimizationContainer,
    key::ParameterKey{T, U},
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_parameter_array(get_parameter(container, key))
end

"""
Return the multiplier array from the [`ParameterContainer`](@ref) stored in `container`
under [`ParameterKey`](@ref) `key` (or under `ParameterKey(T, U, meta)`).
"""
function get_parameter_multiplier_array(
    container::OptimizationContainer,
    key::ParameterKey{T, U},
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_multiplier_array(get_parameter(container, key))
end

function get_parameter_attributes(
    container::OptimizationContainer,
    key::ParameterKey{T, U},
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_attributes(get_parameter(container, key))
end

function get_parameter_array(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_parameter_array(container, ParameterKey(T, U, meta))
end

# TODO: deprecate once POM is migrated to pass types (issue #18)
get_parameter_array(
    container::OptimizationContainer, ::T, ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
} = get_parameter_array(container, T, U, meta)

function get_parameter_multiplier_array(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_multiplier_array(get_parameter(container, ParameterKey(T, U, meta)))
end

# TODO: deprecate once POM is migrated to pass types (issue #18)
get_parameter_multiplier_array(
    container::OptimizationContainer, ::T, ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
} = get_parameter_multiplier_array(container, T, U, meta)

function get_parameter_attributes(
    container::OptimizationContainer,
    ::T,
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ParameterType,
    U <: InfrastructureSystemsType,
}
    return get_attributes(get_parameter(container, ParameterKey(T, U, meta)))
end

# Slow implementation not to be used in hot loops
"""
Return a `Dict` mapping each [`ParameterKey`](@ref) in `container` to its evaluated
`DenseAxisArray` of effective parameter values (scaled by multipliers and component
statuses where applicable).
"""
function read_parameters(container::OptimizationContainer)
    params_dict = Dict{ParameterKey, DenseAxisArray}()
    parameters = get_parameters(container)
    (isnothing(parameters) || isempty(parameters)) && return params_dict
    for (k, v) in parameters
        # TODO: all functions similar to calculate_parameter_values should be in one
        # place and be consistent in behavior.
        #params_dict[k] = to_dataframe(calculate_parameter_values(v))
        param_array = get_parameter_values(v)
        multiplier_array = _status_scaled_multiplier(container, k, get_multiplier_array(v))
        params_dict[k] = _calculate_parameter_values(k, param_array, multiplier_array)
    end
    return params_dict
end

function _calculate_parameter_values(
    ::ParameterKey{<:ParameterType},
    param_array,
    multiplier_array,
)
    return param_array .* multiplier_array
end

function _calculate_parameter_values(
    ::ParameterKey{<:ObjectiveFunctionParameter},
    param_array,
    multiplier_array,
)
    return param_array
end
##################################### Expression Container #################################
"""
Allocate, zero-initialize, and register an expression container in `container` under
[`ExpressionKey`](@ref)`(T, U, meta)` with axes `axs...`.

# Keyword Arguments
- `expr_type = GAE`: Element type of the expression array (defaults to `JuMP.GenericAffExpr{Float64, JuMP.VariableRef}`).
- `sparse = false`: Allocate a `SparseAxisArray` instead of a `DenseAxisArray` when `true`.
- `meta = CONTAINER_KEY_EMPTY_META`: Optional metadata string distinguishing keys with the same `(T, U)`.
"""
function add_expression_container!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs::Vararg{Any, N};
    expr_type = GAE,
    sparse = false,
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ExpressionType,
    U <: InfrastructureSystemsType,
    N,
}
    expr_container =
        _add_container!(container, T, U, expr_type, sparse, axs...; meta = meta)
    remove_undef!(expr_container)
    return expr_container
end

# NOTE: add_expression_container! for ProductionCostExpression is in standard_variables_expressions.jl
# because it requires the type to be defined first

function get_expression_keys(container::OptimizationContainer)
    return collect(keys(container.expressions))
end

"""
Return the expression container stored in `container` under [`ExpressionKey`](@ref) `key`
(or under `ExpressionKey(T, U, meta)`). Throws
[`InfrastructureSystems.InvalidValue`](@extref) if not found.
"""
get_expression(container::OptimizationContainer, key::ExpressionKey) =
    _get_entry(container, key)

get_expression(
    container::OptimizationContainer, ::Type{T}, ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: ExpressionType,
    U <: InfrastructureSystemsType,
} = _get_entry(container, T, U, meta)

"""
Return a `Dict` mapping each non-balance [`ExpressionKey`](@ref) in `container` (excluding
[`SystemBalanceExpressions`](@ref)) to a `DataFrame` of its solved expression values.
"""
function read_expressions(container::OptimizationContainer)
    time_steps = get_time_steps(container)
    return Dict(
        k => to_dataframe(_to_dense_output(lookup_value(container, k), time_steps), k) for
        k in keys(get_expressions(container)) if
        !(get_entry_type(k) <: SystemBalanceExpressions)
    )
end

###################################Initial Conditions Containers############################
function _add_initial_condition_container!(
    container::OptimizationContainer,
    ic_key::InitialConditionKey{T, U},
    length_devices::Int,
) where {
    T <: InitialConditionType,
    U <: InfrastructureSystemsType,
}
    if built_for_recurrent_solves(container) && !get_rebuild_model(get_settings(container))
        ini_conds = Vector{
            Union{InitialCondition{T, JuMP.VariableRef}, InitialCondition{T, Nothing}},
        }(
            undef,
            length_devices,
        )
    else
        ini_conds =
            Vector{Union{InitialCondition{T, Float64}, InitialCondition{T, Nothing}}}(
                undef,
                length_devices,
            )
    end
    _assign_container!(container, container.initial_conditions, ic_key, ini_conds)
    return ini_conds
end

"""
Allocate and register a vector of [`InitialCondition`](@ref) entries of length `length(axs)`
in `container` for [`InitialConditionType`](@ref) `T`, component type `U`, and optional
metadata string `meta`.
"""
function add_initial_condition_container!(
    container::OptimizationContainer,
    ::T,
    ::Type{U},
    axs;
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    T <: InitialConditionType,
    U <: InfrastructureSystemsType,
}
    ic_key = InitialConditionKey(T, U, meta)
    @debug "add_initial_condition_container" ic_key _group = LOG_GROUP_SERVICE_CONSTUCTORS
    return _add_initial_condition_container!(container, ic_key, length(axs))
end

"""
Return the vector of [`InitialCondition`](@ref) entries stored in `container` for
[`InitialConditionType`](@ref) `T` and component type `D` (or for an `InitialConditionKey`).
Throws [`InfrastructureSystems.InvalidValue`](@extref) if not found.
"""
get_initial_condition(
    container::OptimizationContainer, ::Type{T}, ::Type{D},
) where {T <: InitialConditionType, D} = _get_entry(container, T, D)

# TODO: deprecate once POM is migrated to pass types (issue #18)
get_initial_condition(
    container::OptimizationContainer, ::T, ::Type{D},
) where {T <: InitialConditionType, D} = _get_entry(container, T, D)

get_initial_condition(container::OptimizationContainer, key::InitialConditionKey) =
    _get_entry(container, key)

function get_initial_conditions_keys(container::OptimizationContainer)
    return collect(keys(container.initial_conditions))
end

function write_initial_conditions_data!(
    container::OptimizationContainer,
    ic_container::OptimizationContainer,
)
    for field in STORE_CONTAINERS
        ic_container_dict = getfield(ic_container, field)
        if field == STORE_CONTAINER_PARAMETERS
            ic_container_dict = read_parameters(ic_container)
        end
        if field == STORE_CONTAINER_EXPRESSIONS
            continue
        end
        isempty(ic_container_dict) && continue
        ic_data_dict = getfield(get_initial_conditions_data(container), field)
        for (key, field_container) in ic_container_dict
            @debug "Adding $(encode_key_as_string(key)) to InitialConditionsData" _group =
                LOG_GROUP_SERVICE_CONSTUCTORS
            if field == STORE_CONTAINER_PARAMETERS
                ic_data_dict[key] = ic_container_dict[key]
            elseif field == STORE_CONTAINER_VARIABLES
                ic_data_dict[key] = lookup_value(ic_container, key)
            else
                ic_data_dict[key] = jump_value.(field_container)
            end
        end
    end
    return
end

# Note: These methods aren't passing the potential meta fields in the keys
function get_initial_conditions_variable(
    container::OptimizationContainer,
    type::VariableType,
    ::Type{T},
) where {
    T <: InfrastructureSystemsType,
}
    return get_initial_conditions_variable(get_initial_conditions_data(container), type, T)
end

function get_initial_conditions_aux_variable(
    container::OptimizationContainer,
    type::AuxVariableType,
    ::Type{T},
) where {
    T <: InfrastructureSystemsType,
}
    return get_initial_conditions_aux_variable(
        get_initial_conditions_data(container),
        type,
        T,
    )
end

function get_initial_conditions_dual(
    container::OptimizationContainer,
    type::ConstraintType,
    ::Type{T},
) where {
    T <: InfrastructureSystemsType,
}
    return get_initial_conditions_dual(get_initial_conditions_data(container), type, T)
end

function get_initial_conditions_parameter(
    container::OptimizationContainer,
    type::ParameterType,
    ::Type{T},
) where {
    T <: InfrastructureSystemsType,
}
    return get_initial_conditions_parameter(get_initial_conditions_data(container), type, T)
end

# Promote the union-typed invariant field to QuadExpr once, then accumulate in place.
# The old `+=` copied the whole accumulated expression per call (O(N²) build). The `isa`
# guards a one-time promotion of a 2-member concrete union (compile-time union split).
"""
Add `cost_expr` (a `JuMP.GenericQuadExpr`, `JuMP.AbstractJuMPScalar`, or `Float64`) to the
invariant objective expression of `container`.

Invariant terms are built once during model construction and preserved across simulation
steps without being cleared when time-varying parameters are refreshed.

See also [`add_to_objective_variant_expression!`](@ref) and
[`add_cost_term_invariant!`](@ref).
"""
function add_to_objective_invariant_expression!(
    container::OptimizationContainer,
    cost_expr::JuMP.GenericQuadExpr,
)
    obj = container.objective_function
    invariant = obj.invariant_terms
    if invariant isa JuMP.GenericAffExpr
        promoted = JuMP.GenericQuadExpr{Float64, JuMP.VariableRef}()
        JuMP.add_to_expression!(promoted, invariant)
        obj.invariant_terms = promoted
        invariant = promoted
    end
    JuMP.add_to_expression!(invariant, cost_expr)
    return
end

function add_to_objective_invariant_expression!(
    container::OptimizationContainer,
    cost_expr::JuMP.AbstractJuMPScalar,
)
    JuMP.add_to_expression!(container.objective_function.invariant_terms, cost_expr)
    return
end

function add_to_objective_invariant_expression!(
    container::OptimizationContainer,
    cost::Float64,
)
    JuMP.add_to_expression!(container.objective_function.invariant_terms, cost)
    return
end

"""
Add `cost_expr` to the time-varying (variant) objective expression of `container`.

Variant terms depend on time-varying parameters and are cleared and rebuilt at each
simulation step when parameter values are updated.

See also [`add_to_objective_invariant_expression!`](@ref) and
[`add_cost_term_variant!`](@ref).
"""
function add_to_objective_variant_expression!(
    container::OptimizationContainer,
    cost_expr::JuMP.AffExpr,
)
    JuMP.add_to_expression!(container.objective_function.variant_terms, cost_expr)
    return
end

function deserialize_key(container::OptimizationContainer, name::AbstractString)
    return deserialize_key(container.metadata, name)
end

function _cache_aux_variable_key_partitions!(container::OptimizationContainer)
    _check_evaluator_aux_var_bindings(container)
    aux_var_keys = keys(get_aux_variables(container))
    evaluator_keys = filter(is_from_evaluator ∘ get_entry_type, aux_var_keys)
    container.evaluator_aux_var_keys = collect(evaluator_keys)
    container.standalone_aux_var_keys = collect(setdiff(aux_var_keys, evaluator_keys))
    return
end

function calculate_aux_variables!(
    container::OptimizationContainer,
    system::IS.InfrastructureSystemsContainer,
    context::AbstractSolveContext,
)
    if isempty(container.evaluator_aux_var_keys) &&
       isempty(container.standalone_aux_var_keys)
        _cache_aux_variable_key_partitions!(container)
    end
    standalone_aux_var_keys = container.standalone_aux_var_keys

    TimerOutputs.@timeit RUN_SIMULATION_TIMER "External Evaluation" begin
        reset_evaluations!(container)
        for (T, data) in get_evaluation_data(container)
            @debug "Processing evaluator $(T)"
            evaluate!(data, container, system)
            for key in get_bound_aux_var_keys(container, T)
                calculate_aux_variable_value!(container, key, system, data)
            end
        end
    end

    # Other aux vars get calculated once at the end
    for key in standalone_aux_var_keys
        calculate_aux_variable_value!(container, key, system, context)
    end
    return RunStatus.SUCCESSFULLY_FINALIZED
end

# NOTE: Commented out because it references CopperPlateBalanceConstraint concrete type
# This should be defined in PowerSimulations if needed
# function _calculate_dual_variable_value!(
#     container::OptimizationContainer,
#     key::ConstraintKey{CopperPlateBalanceConstraint, IS.InfrastructureSystemsContainer},
#     ::IS.InfrastructureSystemsContainer,
# )
#     constraint_container = get_constraint(container, key)
#     dual_variable_container = get_duals(container)[key]
#
#     for subnet in axes(constraint_container)[1], t in axes(constraint_container)[2]
#         # See https://jump.dev/JuMP.jl/stable/manual/solutions/#Dual-solution-values
#         dual_variable_container[subnet, t] = jump_value(constraint_container[subnet, t])
#     end
#     return
# end

function _calculate_dual_variable_value!(
    container::OptimizationContainer,
    key::ConstraintKey{T, D},
    ::IS.InfrastructureSystemsContainer,
) where {
    T <: ConstraintType,
    D <: InfrastructureSystemsType,
}
    constraint_container = get_constraint(container, key)
    dual_variable_container = get_duals(container)[key]
    _copy_dual_values!(dual_variable_container, constraint_container)
    return
end

function _calculate_dual_variables_continous_model!(
    container::OptimizationContainer,
    system::IS.InfrastructureSystemsContainer,
)
    duals_vars = get_duals(container)
    for key in keys(duals_vars)
        _calculate_dual_variable_value!(container, key, system)
    end
    return RunStatus.SUCCESSFULLY_FINALIZED
end

function _calculate_dual_variables_discrete_model!(
    container::OptimizationContainer,
    ::IS.InfrastructureSystemsContainer,
)
    return process_duals(container, container.settings.optimizer)
end

function calculate_dual_variables!(
    container::OptimizationContainer,
    sys::IS.InfrastructureSystemsContainer,
    is_milp::Bool,
)
    isempty(get_duals(container)) && return RunStatus.SUCCESSFULLY_FINALIZED
    if is_milp
        return _calculate_dual_variables_discrete_model!(container, sys)
    else
        return _calculate_dual_variables_continous_model!(container, sys)
    end
end

########################### Helper Functions to get keys ###################################
# FIXME this 3-arg version is only called from POM. move it?
@generated function get_optimization_container_key(
    ::Type{T},
    ::Type{U},
    meta::String,
) where {
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    K = key_for_type(T)
    return :($K(T, U, meta))
end

# note these 3 lazy_container_addition! definitions have different adder functions, else we'd
# collapse into one generated function.
"""
Return the existing container for `(T, U, meta)` in `container` if already registered, or
allocate and register it with axes `axs...` and keyword arguments `kwargs...` otherwise.

Dispatches on `T` to [`add_variable_container!`](@ref) (`T <: `[`VariableType`](@ref)),
[`add_constraints_container!`](@ref) (`T <: `[`ConstraintType`](@ref)), or
[`add_expression_container!`](@ref) (`T <: `[`ExpressionType`](@ref)).
"""
function lazy_container_addition!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs::Vararg{Any, N};
    kwargs...,
) where {
    T <: VariableType,
    U <: InfrastructureSystemsType,
    N,
}
    meta = get(kwargs, :meta, CONTAINER_KEY_EMPTY_META)
    if !has_container_key(container, T, U, meta)
        var_container = add_variable_container!(container, T, U, axs...; kwargs...)
    else
        var_container = get_variable(container, T, U, meta)
    end
    return var_container
end

function lazy_container_addition!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs::Vararg{Any, N};
    kwargs...,
) where {
    T <: ConstraintType,
    U <: InfrastructureSystemsType,
    N,
}
    meta = get(kwargs, :meta, CONTAINER_KEY_EMPTY_META)
    if !has_container_key(container, T, U, meta)
        cons_container =
            add_constraints_container!(container, T, U, axs...; kwargs...)
    else
        cons_container = get_constraint(container, T, U, meta)
    end
    return cons_container
end

function lazy_container_addition!(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    axs::Vararg{Any, N};
    kwargs...,
) where {
    T <: ExpressionType,
    U <: InfrastructureSystemsType,
    N,
}
    meta = get(kwargs, :meta, CONTAINER_KEY_EMPTY_META)
    if !has_container_key(container, T, U, meta)
        expr_container =
            add_expression_container!(container, T, U, axs...; kwargs...)
    else
        expr_container = get_expression(container, T, U, meta)
    end
    return expr_container
end

function get_time_series_initial_values!(
    container::OptimizationContainer,
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    time_series_name::AbstractString;
    interval::Dates.Millisecond = UNSET_INTERVAL,
    resolution::Dates.Millisecond = UNSET_RESOLUTION,
) where {T <: IS.TimeSeriesData}
    return get_time_series_window(
        T,
        component,
        time_series_name,
        get_initial_time(container),
        length(get_time_steps(container));
        interval = interval,
        resolution = resolution,
    )
end

"""
Read `len` time steps of the time series `time_series_name` of `component`, starting at
`initial_time`. A series with value axes gives one flattened (column-major) vector per step.
"""
function get_time_series_window(
    ::Type{T},
    component::IS.InfrastructureSystemsComponent,
    time_series_name::AbstractString,
    initial_time::Dates.DateTime,
    len::Int;
    interval::Dates.Millisecond = UNSET_INTERVAL,
    resolution::Dates.Millisecond = UNSET_RESOLUTION,
) where {T <: IS.TimeSeriesData}
    forecast = IS.get_time_series(
        T,
        component,
        time_series_name;
        start_time = initial_time,
        len = len,
        count = 1,
        interval = _to_is_interval(interval),
        resolution = _to_is_resolution(resolution),
    )
    return _initial_values(component, forecast, _value_axes(forecast), initial_time, len)
end

# Only these two series types carry value axes; any other forecast keeps the TimeArray read.
_value_axes(::Any) = nothing
_value_axes(series::Union{IS.Deterministic, IS.SingleTimeSeries}) =
    IS.get_value_axes(series)

_initial_values(component, forecast, ::Nothing, initial_time, len) =
    IS.get_time_series_values(component, forecast; start_time = initial_time, len = len)

# A series with value axes gives one flattened (column-major) vector per time step, so a
# series of any rank fills a 3-D (owner, position, time) container and reuses the 3-D
# parameter code. IS's TimeArray read holds 2 dims at most.
function _initial_values(
    ::IS.InfrastructureSystemsComponent,
    forecast::IS.Deterministic,
    ::Vector{IS.TimeSeriesAxis},
    ::Dates.DateTime,
    len::Int,
)
    window = only(values(IS.get_data(forecast)))
    return [vec(collect(selectdim(window, 1, t))) for t in 1:len]
end

function _initial_values(
    ::IS.InfrastructureSystemsComponent,
    series::IS.SingleTimeSeries,
    ::Vector{IS.TimeSeriesAxis},
    initial_time::Dates.DateTime,
    len::Int,
)
    first_row =
        length(IS.get_initial_timestamp(series):IS.get_resolution(series):initial_time)
    array = IS.get_array(series)
    return [vec(collect(selectdim(array, 1, first_row + t - 1))) for t in 1:len]
end

"""
Get the column names for the specified container in the [`OptimizationContainer`](@ref).

# Arguments
- `container::OptimizationContainer`: The [`OptimizationContainer`](@ref).
- `field::Symbol`: The field for which to retrieve the column names.
- `key::OptimizationContainerKey`: The [`OptimizationContainerKey`](@ref) for which to retrieve the column names.

# Returns
- `Tuple`: Tuple of `Vector{String}`.
"""
function get_column_names(
    ::OptimizationContainer,
    field::Symbol,
    subcontainer,
    key::OptimizationContainerKey,
)
    return if field == :parameters
        # Parameters are stored in ParameterContainer.
        get_column_names(key, subcontainer)
    else
        # The others are in DenseAxisArrays.
        get_column_names_from_axis_array(key, subcontainer)
    end
end

"""
    lookup_value(container, key)
    lookup_value(container, T, U, meta = CONTAINER_KEY_EMPTY_META)

Return the solved values of the variable, expression, aux variable, or parameter stored
under `key` as a `Float64` array with the same axes as the stored container.

Post-solve code must read primal values through this function rather than calling
[`jump_value`](@ref) on the JuMP objects. Computing duals for a MILP fixes the discrete variables,
re-solves, and restores the model, after which JuMP no longer reports primal values; the
values from the original solve remain available here.

Constraint primal values are not available after that dual computation.
"""
function lookup_value(container::OptimizationContainer, key::VariableKey)
    cache = container.primal_values_cache.variables_cache
    haskey(cache, key) && return cache[key]
    return jump_value.(get_variable(container, key))
end

function lookup_value(container::OptimizationContainer, key::ExpressionKey)
    cache = container.primal_values_cache.expressions_cache
    haskey(cache, key) && return cache[key]
    return jump_value.(get_expression(container, key))
end

lookup_value(container::OptimizationContainer, key::AuxVarKey) =
    get_aux_variable(container, key)

lookup_value(container::OptimizationContainer, key::ParameterKey) =
    calculate_parameter_values(container, key)

lookup_value(
    container::OptimizationContainer,
    ::Type{T},
    ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    T <: Union{VariableType, ExpressionType, AuxVariableType, ParameterType},
    U <: InfrastructureSystemsType,
} = lookup_value(container, key_for_type(T)(T, U, meta))
