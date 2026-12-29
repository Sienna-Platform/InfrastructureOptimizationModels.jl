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

get_horizon(settings::Settings) = settings.horizon[]
get_resolution(settings::Settings) = settings.resolution[]
get_interval(settings::Settings) = settings.interval[]
get_initial_time(settings::Settings)::Dates.DateTime = settings.initial_time[]
get_optimizer(settings::Settings) = settings.optimizer
get_ext(settings::Settings) = settings.ext
get_time_series_names(settings::Settings) = settings.time_series_names
get_warm_start(settings::Settings) = settings.warm_start[]
get_check_components(settings::Settings) = settings.check_components
get_initialize_model(settings::Settings) = settings.initialize_model
get_initialization_file(settings::Settings) = settings.initialization_file
get_deserialize_initial_conditions(settings::Settings) =
    settings.deserialize_initial_conditions
get_export_pwl_vars(settings::Settings) = settings.export_pwl_vars
get_check_numerical_bounds(settings::Settings) = settings.check_numerical_bounds
get_allow_fails(settings::Settings) = settings.allow_fails
get_optimizer_solve_log_print(settings::Settings) = settings.optimizer_solve_log_print
get_calculate_conflict(settings::Settings) = settings.calculate_conflict
get_detailed_optimizer_stats(settings::Settings) = settings.detailed_optimizer_stats
get_direct_mode_optimizer(settings::Settings) = settings.direct_mode_optimizer
get_store_variable_names(settings::Settings) = settings.store_variable_names
get_rebuild_model(settings::Settings) = settings.rebuild_model[]
get_release_model(settings::Settings) = settings.release_model

function set_rebuild_model!(settings::Settings, rebuild_model::Bool)
    settings.rebuild_model[] = rebuild_model
    return
end
get_export_optimization_model(settings::Settings) = settings.export_optimization_model
get_system_to_file(settings::Settings) = settings.system_to_file
get_portfolio_to_file(settings::Settings) = get_system_to_file(settings)

function set_horizon!(settings::Settings, horizon::Dates.TimePeriod)
    settings.horizon[] = IS.time_period_conversion(horizon)
    return
end

function set_resolution!(settings::Settings, resolution::Dates.TimePeriod)
    settings.resolution[] = IS.time_period_conversion(resolution)
    return
end

function set_initial_time!(settings::Settings, initial_time::Dates.DateTime)
    settings.initial_time[] = initial_time
    return
end

function set_warm_start!(settings::Settings, warm_start::Bool)
    settings.warm_start[] = warm_start
    return
end
