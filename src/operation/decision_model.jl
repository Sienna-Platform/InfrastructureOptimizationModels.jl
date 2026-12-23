function get_deterministic_time_series_type(sys::IS.InfrastructureSystemsContainer)
    time_series_types = get_time_series_counts_by_type(sys)
    existing_types = Set(d["type"] for d in time_series_types)
    if ("Deterministic" in existing_types) &&
       ("DeterministicSingleTimeSeries" in existing_types)
        error(
            "The System contains a combination of forecast data and transformed time series data. Currently this is not supported.",
        )
    end
    if "Deterministic" ∈ existing_types
        return IS.Deterministic
    elseif "DeterministicSingleTimeSeries" ∈ existing_types
        return IS.DeterministicSingleTimeSeries
    else
        error(
            "The System does not contain any forecast data or transformed time series data.",
        )
    end
end

"""
    prepare_time_series!(
        ::Type{M},
        sys::IS.InfrastructureSystemsContainer,
        settings::Settings,
    ) where {M <: AbstractOptimizationProblem} -> Type{<:IS.TimeSeriesData}

Extension point called by the [`DecisionModel`](@ref) constructor before the
[`OptimizationContainer`](@ref) is built. Prepares the time series in `sys` for a problem of
type `M` and returns the time series type the container reads.

The default transforms [`InfrastructureSystems.SingleTimeSeries`](@extref) into
[`InfrastructureSystems.DeterministicSingleTimeSeries`](@extref) when the settings call for
it (see `auto_transform_time_series!`) and returns the system's deterministic forecast type.
Downstream packages can add their own methods that are specific to their problem type.
"""
function prepare_time_series!(
    ::Type{<:AbstractOptimizationProblem},
    sys::IS.InfrastructureSystemsContainer,
    settings::Settings,
)
    auto_transform_time_series!(sys, settings)
    return get_deterministic_time_series_type(sys)
end

"""
    DecisionModel{M <: AbstractOptimizationProblem} <: AbstractOptimizationModel

A multi-period look-ahead optimization model that solves an optimization problem over a
finite `horizon` using deterministic forecast time series
([`InfrastructureSystems.Deterministic`](@extref) or
[`InfrastructureSystems.DeterministicSingleTimeSeries`](@extref)) from an
[`InfrastructureSystems.InfrastructureSystemsContainer`](@extref).

A `DecisionModel` can be built and solved once for a single horizon, or run repeatedly in a
rolling-horizon sequence advancing by `interval` between solves and passing results to
downstream models through feedforwards.

# Problem Type Parameter `M`
`M <: AbstractOptimizationProblem` tags the domain-specific problem type. Downstream domain
packages define concrete subtypes of [`AbstractOptimizationProblem`](@ref), supply defaulting
constructors that fill in `global_normalization_constant` and `system_uuid`, and extend the
lifecycle hooks [`prepare_time_series!`](@ref), [`finalize_template!`](@ref), and
[`validate_time_series!`](@ref).

See also [`EmulationModel`](@ref) for single-step execution against realized data, and
[`Settings`](@ref) for the solver and horizon keyword arguments.
"""
mutable struct DecisionModel{M <: AbstractOptimizationProblem} <: AbstractOptimizationModel
    name::Symbol
    template::AbstractProblemTemplate
    sys::IS.InfrastructureSystemsContainer
    internal::Union{Nothing, ModelInternal}
    simulation_info::Union{Nothing, SimulationInfo}
    store::DecisionModelStore
    ext::Dict{String, Any}
end

"""
    DecisionModel{M}(
        template::AbstractProblemTemplate,
        sys::IS.InfrastructureSystemsContainer,
        settings::Settings,
        jump_model::Union{Nothing, JuMP.Model}=nothing;
        name = nothing,
        global_normalization_constant::Float64,
        system_uuid::Base.UUID) where {M<:AbstractOptimizationProblem}

Construct a [`DecisionModel`](@ref) from an explicit [`Settings`](@ref) object. Prepares
time series, builds the [`OptimizationContainer`](@ref), finalizes the template, and
validates time series. [`prepare_time_series!`](@ref), [`finalize_template!`](@ref), and
[`validate_time_series!`](@ref) are extension points: downstream packages provide methods
for their [`AbstractOptimizationProblem`](@ref), [`AbstractProblemTemplate`](@ref), and
model types.

See [`DecisionModel`](@ref) for a description of the model structure and type parameter `M`.
"""
function DecisionModel{M}(
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
    settings::Settings,
    jump_model::Union{Nothing, JuMP.Model} = nothing;
    name = nothing,
    global_normalization_constant::Float64,
    system_uuid::Base.UUID,
) where {M <: AbstractOptimizationProblem}
    if isnothing(name)
        name = nameof(M)
    elseif name isa String
        name = Symbol(name)
    end
    ts_type = prepare_time_series!(M, sys, settings)
    internal = ModelInternal(
        OptimizationContainer(
            settings,
            jump_model,
            ts_type;
            global_normalization_constant = global_normalization_constant,
            system_uuid = system_uuid,
        ),
    )

    template_ = _deepcopy_template(template)
    finalize_template!(template_, sys)
    model = DecisionModel{M}(
        name,
        template_,
        sys,
        internal,
        SimulationInfo(),
        DecisionModelStore(),
        Dict{String, Any}(),
    )
    validate_time_series!(model)
    return model
end

"""
    DecisionModel{M}(
        template::AbstractProblemTemplate,
        sys::IS.InfrastructureSystemsContainer,
        jump_model::Union{Nothing, JuMP.Model}=nothing;
        kwargs...) where {M<:AbstractOptimizationProblem}

Construct a [`DecisionModel`](@ref) from keyword arguments. Builds a [`Settings`](@ref)
instance and delegates to the `Settings`-taking [`DecisionModel`](@ref) constructor.

# Arguments
- `template::AbstractProblemTemplate`: problem template specifying the mathematical
  formulation.
- `sys::IS.InfrastructureSystemsContainer`: system container supplying components and
  deterministic forecast time series.
- `jump_model::Union{Nothing, JuMP.Model} = nothing`: optional pre-constructed `JuMP.Model`.

# Keyword Arguments
- `global_normalization_constant::Float64`: required global scaling factor stored on the
  [`OptimizationContainer`](@ref).
- `system_uuid::Base.UUID`: required unique identifier of `sys`.
- `name = nothing`: model identifier (`Symbol` or `String`); defaults to `nameof(M)`.
- `optimizer = nothing`: optimizer constructor or `MOI.OptimizerWithAttributes`.
- `horizon = UNSET_HORIZON`: optimization horizon duration.
- `resolution = UNSET_RESOLUTION`: model time-step resolution.
- `interval = UNSET_INTERVAL`: interval between successive solves in a rolling-horizon
  sequence.
- `initial_time = UNSET_INI_TIME`: initial timestamp of the optimization horizon.
- `warm_start = true`: enable warm-starting the optimizer with previous primal values when
  supported.

Additional solver, initialization, and export keyword arguments are forwarded to
[`Settings`](@ref); see [`Settings`](@ref) for the full option set.

See [`DecisionModel`](@ref) for a description of the model structure and type parameter `M`.
"""
function DecisionModel{M}(
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
    jump_model::Union{Nothing, JuMP.Model} = nothing;
    global_normalization_constant::Float64,
    system_uuid::Base.UUID,
    name = nothing,
    optimizer = nothing,
    horizon = UNSET_HORIZON,
    resolution = UNSET_RESOLUTION,
    interval = UNSET_INTERVAL,
    warm_start = true,
    check_components = true,
    initialize_model = true,
    initialization_file = "",
    deserialize_initial_conditions = false,
    export_pwl_vars = false,
    allow_fails = false,
    optimizer_solve_log_print = false,
    detailed_optimizer_stats = false,
    calculate_conflict = false,
    direct_mode_optimizer = false,
    store_variable_names = false,
    system_to_file = true,
    rebuild_model = false,
    release_model = false,
    export_optimization_model = OptimizationModelExportFormat.NONE,
    check_numerical_bounds = true,
    initial_time = UNSET_INI_TIME,
    time_series_cache_size::Int = IS.TIME_SERIES_CACHE_SIZE_BYTES,
) where {M <: AbstractOptimizationProblem}
    settings = Settings(
        sys;
        horizon = horizon,
        resolution = resolution,
        interval = interval,
        initial_time = initial_time,
        optimizer = optimizer,
        time_series_cache_size = time_series_cache_size,
        warm_start = warm_start,
        check_components = check_components,
        initialize_model = initialize_model,
        initialization_file = initialization_file,
        deserialize_initial_conditions = deserialize_initial_conditions,
        export_pwl_vars = export_pwl_vars,
        allow_fails = allow_fails,
        calculate_conflict = calculate_conflict,
        optimizer_solve_log_print = optimizer_solve_log_print,
        detailed_optimizer_stats = detailed_optimizer_stats,
        direct_mode_optimizer = direct_mode_optimizer,
        check_numerical_bounds = check_numerical_bounds,
        store_variable_names = store_variable_names,
        system_to_file = system_to_file,
        rebuild_model = rebuild_model,
        release_model = release_model,
        export_optimization_model = export_optimization_model,
    )
    return DecisionModel{M}(
        template,
        sys,
        settings,
        jump_model;
        name = name,
        global_normalization_constant = global_normalization_constant,
        system_uuid = system_uuid,
    )
end

"""
    DecisionModel(::Type{M}, template, sys, jump_model=nothing; kwargs...)
        where {M <: AbstractOptimizationProblem}

Type-first dispatch variant of [`DecisionModel`](@ref) that delegates to the kwargs
constructor for problem type `M`.
"""
function DecisionModel(
    ::Type{M},
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
    jump_model::Union{Nothing, JuMP.Model} = nothing;
    kwargs...,
) where {M <: AbstractOptimizationProblem}
    return DecisionModel{M}(template, sys, jump_model; kwargs...)
end

get_problem_type(::DecisionModel{M}) where {M <: AbstractOptimizationProblem} = M

function validate_template(::DecisionModel{M}) where {M <: AbstractOptimizationProblem}
    error("validate_template is not implemented for DecisionModel{$M}")
end

# Probably could be more efficient by storing the info in the internal
function get_current_time(model::DecisionModel)
    execution_count = get_execution_count(model)
    initial_time = get_initial_time(model)
    interval = get_interval(model)
    return initial_time + interval * execution_count
end

function init_model_store_params!(model::DecisionModel)
    num_executions = get_executions(model)
    horizon = get_horizon(model)
    system = get_system(model)
    settings = get_settings(model)
    model_interval = get_interval(settings)
    if model_interval != UNSET_INTERVAL
        interval = model_interval
    else
        interval = get_forecast_interval(system)
    end
    resolution = get_resolution(model)
    container = get_optimization_container(model)
    global_normalization_constant = get_global_normalization_constant(container)
    sys_uuid = get_system_uuid(container)
    store_params = ModelStoreParams(
        num_executions,
        horizon,
        iszero(interval) ? resolution : interval,
        resolution,
        global_normalization_constant,
        sys_uuid,
        get_metadata(get_optimization_container(model)),
    )
    set_store_params!(get_internal(model), store_params)
    return
end

get_horizon(model::DecisionModel) = get_horizon(get_settings(model))
