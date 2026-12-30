"""
    DecisionModel{M <: AbstractOptimizationProblem} <: AbstractOptimizationModel

A multi-period look-ahead optimization model that solves an optimization problem over a
finite `horizon` using deterministic forecast or static time series from an
[`InfrastructureSystems.InfrastructureSystemsContainer`](@extref).

A `DecisionModel` can be built and solved once for a single horizon, or run repeatedly in a
rolling-horizon sequence advancing by `interval` between solves and passing results to
downstream models through feedforwards.

# Problem Type Parameter `M`
`M <: AbstractOptimizationProblem` tags the domain-specific problem type. Downstream domain
packages define concrete subtypes of [`AbstractOptimizationProblem`](@ref), supply defaulting
constructors that fill in `global_normalization_constant` and `system_uuid`, and extend the
lifecycle hooks [`resolve_time_series`](@ref) and [`finalize_template!`](@ref).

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

Construct a [`DecisionModel`](@ref) from an explicit [`Settings`](@ref) object. Copies
`settings`, resolves the time series, builds the [`OptimizationContainer`](@ref), and
finalizes the template. [`resolve_time_series`](@ref) and [`finalize_template!`](@ref) are
extension points: downstream packages provide methods for their
[`AbstractOptimizationProblem`](@ref), [`AbstractProblemTemplate`](@ref), and model types.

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
    settings = copy(settings)
    time_series = resolve_time_series(DecisionModel{M}, sys, settings)
    internal = ModelInternal(
        OptimizationContainer(
            settings,
            jump_model,
            time_series,
            sys;
            global_normalization_constant = global_normalization_constant,
            system_uuid = system_uuid,
        ),
    )

    template_ = copy_template(template)
    finalize_template!(template_, sys)
    _check_time_series_names(template_, get_time_series_names(settings))
    model = DecisionModel{M}(
        name,
        template_,
        sys,
        internal,
        SimulationInfo(),
        DecisionModelStore(),
        Dict{String, Any}(),
    )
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
  time series.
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
- `time_series_names = Dict{String, String}()`: maps a name of
  [`get_mappable_series_names`](@ref) to the name that this model reads, for example
  `Dict("available" => "available_actual")`.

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
    time_series_names = Dict{String, String}(),
) where {M <: AbstractOptimizationProblem}
    settings = Settings(
        sys;
        horizon = horizon,
        resolution = resolution,
        interval = interval,
        initial_time = initial_time,
        time_series_names = time_series_names,
        optimizer = optimizer,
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

_store_interval(time_series::ModelTimeSeries{<:Any, IS.ForecastParameters}, ::Settings) =
    Dates.Millisecond(time_series.parameters.interval)
# A model without windows has no grid. Without an interval, it advances one resolution.
function _store_interval(
    ::ModelTimeSeries{<:Any, IS.StaticTimeSeriesParameters},
    settings::Settings,
)
    interval = get_interval(settings)
    if iszero(interval)
        return get_resolution(settings)
    end
    return interval
end

# The interval that the outputs settings give. The settings of a model have no interval for a
# stored single window, so the outputs take the interval of the grid.
_output_interval(::AbstractOptimizationModel, settings::Settings) = get_interval(settings)
function _output_interval(model::DecisionModel, settings::Settings)
    time_series = get_model_time_series(get_optimization_container(model))
    return _output_interval(get_time_series_parameters(time_series), settings)
end

_output_interval(::IS.StaticTimeSeriesParameters, settings::Settings) =
    get_interval(settings)
function _output_interval(parameters::IS.ForecastParameters, settings::Settings)
    interval = get_interval(settings)
    if parameters.count == 1 && interval == UNSET_INTERVAL
        return Dates.Millisecond(parameters.interval)
    end
    return interval
end

function init_model_store_params!(model::DecisionModel)
    num_executions = get_executions(model)
    horizon = get_horizon(model)
    container = get_optimization_container(model)
    interval = _store_interval(get_model_time_series(container), get_settings(model))
    resolution = get_resolution(model)
    global_normalization_constant = get_global_normalization_constant(container)
    sys_uuid = get_system_uuid(container)
    store_params = ModelStoreParams(
        num_executions,
        horizon,
        interval,
        resolution,
        global_normalization_constant,
        sys_uuid,
        get_metadata(get_optimization_container(model)),
    )
    set_store_params!(get_internal(model), store_params)
    return
end

get_horizon(model::DecisionModel) = get_horizon(get_settings(model))
