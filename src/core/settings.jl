"""
Configuration container holding build, solver, time-horizon, initialization, and export
options for an optimization model and its [`OptimizationContainer`](@ref).
"""
struct Settings
    horizon::Base.RefValue{Dates.Millisecond}
    resolution::Base.RefValue{Dates.Millisecond}
    interval::Base.RefValue{Dates.Millisecond}
    warm_start::Base.RefValue{Bool}
    initial_time::Base.RefValue{Dates.DateTime}
    optimizer::Union{Nothing, MOI.OptimizerWithAttributes}
    direct_mode_optimizer::Bool
    optimizer_solve_log_print::Bool
    detailed_optimizer_stats::Bool
    calculate_conflict::Bool
    check_components::Bool
    initialize_model::Bool
    initialization_file::String
    deserialize_initial_conditions::Bool
    export_pwl_vars::Bool
    allow_fails::Bool
    rebuild_model::Base.RefValue{Bool}
    release_model::Bool
    export_optimization_model::OptimizationModelExportFormat.Value
    store_variable_names::Bool
    system_to_file::Bool
    check_numerical_bounds::Bool
    ext::Dict{String, Any}
    # The name of the series that the model reads for a mappable name (see
    # `get_mappable_series_names`).
    time_series_names::Dict{String, String}
end

_wrap_optimizer(::Nothing) = nothing
_wrap_optimizer(opt::MOI.OptimizerWithAttributes) = opt
_wrap_optimizer(opt::DataType) = MOI.OptimizerWithAttributes(opt)
function _wrap_optimizer(opt)
    throw(
        ArgumentError(
            "optimizer must be nothing, a DataType, or MOI.OptimizerWithAttributes; got $(typeof(opt))",
        ),
    )
end

_validate_export_optimization_model(value::OptimizationModelExportFormat.Value) = value

function _validate_export_optimization_model(value::AbstractString)
    name = uppercase(strip(value))
    isempty(name) && return OptimizationModelExportFormat.NONE
    for fmt in instances(OptimizationModelExportFormat.Value)
        string(fmt) == name && return fmt
    end
    throw(
        IS.ConflictingInputsError(
            "export_optimization_model must be one of " *
            join(string.(instances(OptimizationModelExportFormat.Value)), ", ") *
            "; got \"$(value)\".",
        ),
    )
end

function _validate_export_optimization_model(value)
    throw(
        IS.ConflictingInputsError(
            "export_optimization_model must be an OptimizationModelExportFormat or a " *
            "matching string. The boolean form is no longer accepted.",
        ),
    )
end

"""
Construct a [`Settings`](@ref) instance for system `sys`.

# Keyword Arguments
- `initial_time::Dates.DateTime = UNSET_INI_TIME`: Initial timestamp of the optimization horizon.
- `warm_start::Bool = true`: Enable warm-starting the optimizer with previous primal values when supported.
- `horizon::Dates.Period = UNSET_HORIZON`: Optimization horizon duration.
- `resolution::Dates.Period = UNSET_RESOLUTION`: Model time-step resolution.
- `interval::Dates.Period = UNSET_INTERVAL`: Interval between successive solves in a simulation.
- `optimizer = nothing`: Optimizer constructor, `MOI.OptimizerWithAttributes`, or `nothing`.
- `direct_mode_optimizer::Bool = false`: Construct the JuMP model using `JuMP.direct_model`.
- `optimizer_solve_log_print::Bool = false`: Print optimizer solver logs during `optimize!`.
- `detailed_optimizer_stats::Bool = false`: Collect detailed [`OptimizerStats`](@ref) after each solve.
- `calculate_conflict::Bool = false`: Compute an infeasibility conflict (IIS) when the solver fails to find a feasible solution.
- `check_components::Bool = true`: Validate system components before building the model.
- `initialize_model::Bool = true`: Build and solve an initialization problem for initial conditions.
- `initialization_file = ""`: Path to a file from which initial conditions can be deserialized.
- `deserialize_initial_conditions::Bool = false`: Deserialize initial conditions from `initialization_file` instead of solving an initialization problem.
- `export_pwl_vars::Bool = false`: Export piecewise linear interpolation variables to outputs.
- `allow_fails::Bool = false`: Allow the model to continue without throwing when a solve fails.
- `check_numerical_bounds = true`: Check numerical coefficient bounds on the constructed model.
- `rebuild_model::Bool = false`: Rebuild the optimization model from scratch at every simulation step instead of updating parameters in place.
- `release_model::Bool = false`: Release the internal [`OptimizationContainer`](@ref) from memory after solving.
- `export_optimization_model = OptimizationModelExportFormat.NONE`: Export format ([`OptimizationModelExportFormat`](@ref) or matching string) for writing the JuMP model to disk.
- `store_variable_names = false`: Attach string names to JuMP variables on creation.
- `system_to_file = true`: Serialize the system alongside model outputs.
- `ext = Dict{String, Any}()`: Arbitrary user extension dictionary.
- `time_series_names = Dict{String, String}()`: Map from a mappable series name (see [`get_mappable_series_names`](@ref)) to the stored series name that the model reads.
"""
function Settings(
    sys;
    initial_time::Dates.DateTime = UNSET_INI_TIME,
    warm_start::Bool = true,
    horizon::Dates.Period = UNSET_HORIZON,
    resolution::Dates.Period = UNSET_RESOLUTION,
    interval::Dates.Period = UNSET_INTERVAL,
    optimizer = nothing,
    direct_mode_optimizer::Bool = false,
    optimizer_solve_log_print::Bool = false,
    detailed_optimizer_stats::Bool = false,
    calculate_conflict::Bool = false,
    check_components::Bool = true,
    initialize_model::Bool = true,
    initialization_file = "",
    deserialize_initial_conditions::Bool = false,
    export_pwl_vars::Bool = false,
    allow_fails::Bool = false,
    check_numerical_bounds = true,
    rebuild_model::Bool = false,
    release_model::Bool = false,
    export_optimization_model = OptimizationModelExportFormat.NONE,
    store_variable_names = false,
    system_to_file = true,
    ext = Dict{String, Any}(),
    time_series_names = Dict{String, String}(),
)
    optimizer_ = _wrap_optimizer(optimizer)
    export_optimization_model_ =
        _validate_export_optimization_model(export_optimization_model)

    return Settings(
        Ref(IS.time_period_conversion(horizon)),
        Ref(IS.time_period_conversion(resolution)),
        Ref(IS.time_period_conversion(interval)),
        Ref(warm_start),
        Ref(initial_time),
        optimizer_,
        direct_mode_optimizer,
        optimizer_solve_log_print,
        detailed_optimizer_stats,
        calculate_conflict,
        check_components,
        initialize_model,
        initialization_file,
        deserialize_initial_conditions,
        export_pwl_vars,
        allow_fails,
        Ref(rebuild_model),
        release_model,
        export_optimization_model_,
        store_variable_names,
        system_to_file,
        check_numerical_bounds,
        ext,
        time_series_names,
    )
end

_copy_setting(value) = value
_copy_setting(value::Base.RefValue) = Ref(value[])
_copy_setting(value::Dict) = copy(value)

# Not `deepcopy`: an optimizer can hold a solver environment.
function Base.copy(settings::Settings)
    values = (_copy_setting(getfield(settings, f)) for f in fieldnames(Settings))
    return Settings(values...)
end

"""
Log all field names and current values of `settings` at debug level under
[`LOG_GROUP_OPTIMIZATION_CONTAINER`](@ref).
"""
function log_values(settings::Settings)
    text = Vector{String}()
    for (name, type) in zip(fieldnames(Settings), fieldtypes(Settings))
        val = getfield(settings, name)
        if type <: Base.RefValue
            val = val[]
        end
        push!(text, "$name = $val")
    end

    @debug "Settings: $(join(text, ", "))" _group = LOG_GROUP_OPTIMIZATION_CONTAINER
end

"""
Return the optimization horizon (`Dates.Millisecond`) configured in `settings`.
"""
get_horizon(settings::Settings) = settings.horizon[]

"""
Return the time-step resolution (`Dates.Millisecond`) configured in `settings`.
"""
get_resolution(settings::Settings) = settings.resolution[]

"""
Return the step interval (`Dates.Millisecond`) configured in `settings`.
"""
get_interval(settings::Settings) = settings.interval[]

"""
Return the initial timestamp (`Dates.DateTime`) configured in `settings`.
"""
get_initial_time(settings::Settings)::Dates.DateTime = settings.initial_time[]

"""
Return the configured optimizer (`MOI.OptimizerWithAttributes` or `nothing`) in `settings`.
"""
get_optimizer(settings::Settings) = settings.optimizer

"""
Return the user extension dictionary (`Dict{String, Any}`) stored in `settings`.
"""
get_ext(settings::Settings) = settings.ext
"""
Return the series-name map (`Dict{String, String}`) stored in `settings`.
"""
get_time_series_names(settings::Settings) = settings.time_series_names

"""
Return `true` if optimizer warm-starting is enabled in `settings`.
"""
get_warm_start(settings::Settings) = settings.warm_start[]

"""
Return `true` if component validation is enabled before model construction in `settings`.
"""
get_check_components(settings::Settings) = settings.check_components

"""
Return `true` if model initialization for initial conditions is enabled in `settings`.
"""
get_initialize_model(settings::Settings) = settings.initialize_model

"""
Return the path to the initial-conditions file configured in `settings`.
"""
get_initialization_file(settings::Settings) = settings.initialization_file

"""
Return `true` if initial conditions should be deserialized from file rather than solved.
"""
get_deserialize_initial_conditions(settings::Settings) =
    settings.deserialize_initial_conditions

"""
Return `true` if piecewise linear interpolation variables should be exported to outputs.
"""
get_export_pwl_vars(settings::Settings) = settings.export_pwl_vars

"""
Return `true` if numerical bound checking on the optimization model is enabled in `settings`.
"""
get_check_numerical_bounds(settings::Settings) = settings.check_numerical_bounds

"""
Return `true` if solver failures are allowed without throwing an error in `settings`.
"""
get_allow_fails(settings::Settings) = settings.allow_fails

"""
Return `true` if optimizer solver log output is enabled in `settings`.
"""
get_optimizer_solve_log_print(settings::Settings) = settings.optimizer_solve_log_print

"""
Return `true` if infeasibility conflict (IIS) calculation is enabled on solve failure.
"""
get_calculate_conflict(settings::Settings) = settings.calculate_conflict

"""
Return `true` if detailed [`OptimizerStats`](@ref) collection is enabled in `settings`.
"""
get_detailed_optimizer_stats(settings::Settings) = settings.detailed_optimizer_stats

"""
Return `true` if the JuMP model should be created in direct mode (`JuMP.direct_model`).
"""
get_direct_mode_optimizer(settings::Settings) = settings.direct_mode_optimizer

"""
Return `true` if JuMP variable string names are stored on creation in `settings`.
"""
get_store_variable_names(settings::Settings) = settings.store_variable_names

"""
Return `true` if the optimization model is rebuilt from scratch at every simulation step.
"""
get_rebuild_model(settings::Settings) = settings.rebuild_model[]

"""
Return `true` if the internal [`OptimizationContainer`](@ref) is released after solving.
"""
get_release_model(settings::Settings) = settings.release_model

"""
Set whether the optimization model is rebuilt from scratch at every simulation step.
"""
function set_rebuild_model!(settings::Settings, rebuild_model::Bool)
    settings.rebuild_model[] = rebuild_model
    return
end

"""
Return the [`OptimizationModelExportFormat`](@ref) configured for exporting the JuMP model.
"""
get_export_optimization_model(settings::Settings) = settings.export_optimization_model

"""
Return `true` if the system should be serialized to file alongside model outputs.
"""
get_system_to_file(settings::Settings) = settings.system_to_file
get_portfolio_to_file(settings::Settings) = get_system_to_file(settings)

"""
Set the optimization horizon in `settings`, converting `horizon` to `Dates.Millisecond`.
"""
function set_horizon!(settings::Settings, horizon::Dates.TimePeriod)
    settings.horizon[] = IS.time_period_conversion(horizon)
    return
end

"""
Set the time-step resolution in `settings`, converting `resolution` to `Dates.Millisecond`.
"""
function set_resolution!(settings::Settings, resolution::Dates.TimePeriod)
    settings.resolution[] = IS.time_period_conversion(resolution)
    return
end

"""
Set the initial timestamp (`Dates.DateTime`) of the optimization horizon in `settings`.
"""
function set_initial_time!(settings::Settings, initial_time::Dates.DateTime)
    settings.initial_time[] = initial_time
    return
end

"""
Enable or disable optimizer warm-starting in `settings`.
"""
function set_warm_start!(settings::Settings, warm_start::Bool)
    settings.warm_start[] = warm_start
    return
end
