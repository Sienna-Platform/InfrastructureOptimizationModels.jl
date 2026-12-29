mutable struct EmulationModel{M <: AbstractOptimizationProblem} <: AbstractOptimizationModel
    name::Symbol
    template::AbstractProblemTemplate
    sys::IS.InfrastructureSystemsContainer
    internal::ModelInternal
    simulation_info::SimulationInfo
    store::EmulationModelStore # might be extended to other stores for simulation
    ext::Dict{String, Any}
end

"""
    EmulationModel{M}(
        template::AbstractProblemTemplate,
        sys::IS.InfrastructureSystemsContainer,
        settings::Settings,
        jump_model::Union{Nothing, JuMP.Model}=nothing;
        name = nothing,
        global_normalization_constant::Float64,
        system_uuid::Base.UUID) where {M<:AbstractOptimizationProblem}

Settings-taking constructor — copies `settings`, resolves the time series, finalizes the
template and builds the `OptimizationContainer`. `resolve_time_series` and
`finalize_template!` are extension points: downstream packages provide methods for their
model and template types.
"""
function EmulationModel{M}(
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
    time_series = resolve_time_series(EmulationModel{M}, sys, settings)
    template_ = copy_template(template)
    finalize_template!(template_, sys)
    _check_time_series_names(template_, get_time_series_names(settings))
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
    model = EmulationModel{M}(
        name,
        template_,
        sys,
        internal,
        SimulationInfo(),
        EmulationModelStore(),
        Dict{String, Any}(),
    )
    return model
end

"""
    EmulationModel{M}(
        template::AbstractProblemTemplate,
        sys::IS.InfrastructureSystemsContainer,
        jump_model::Union{Nothing, JuMP.Model}=nothing;
        kwargs...) where {M<:AbstractOptimizationProblem}

Kwargs constructor — builds a `Settings` (with `horizon == resolution`, since
emulation models solve one step at a time) and delegates to the Settings-taking
constructor.

`time_series_names` maps a name of [`get_mappable_series_names`](@ref) to the name that this model
reads, for example `Dict("available" => "available_actual")`.
"""
function EmulationModel{M}(
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
    jump_model::Union{Nothing, JuMP.Model} = nothing;
    global_normalization_constant::Float64,
    system_uuid::Base.UUID,
    resolution = UNSET_RESOLUTION,
    name = nothing,
    optimizer = nothing,
    warm_start = true,
    initialize_model = true,
    initialization_file = "",
    deserialize_initial_conditions = false,
    export_pwl_vars = false,
    allow_fails = false,
    calculate_conflict = false,
    optimizer_solve_log_print = false,
    detailed_optimizer_stats = false,
    direct_mode_optimizer = false,
    check_numerical_bounds = true,
    store_variable_names = false,
    system_to_file = true,
    rebuild_model = false,
    release_model = false,
    initial_time = UNSET_INI_TIME,
    time_series_names = Dict{String, String}(),
) where {M <: AbstractOptimizationProblem}
    settings = Settings(
        sys;
        initial_time = initial_time,
        time_series_names = time_series_names,
        optimizer = optimizer,
        warm_start = warm_start,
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
        horizon = resolution,
        resolution = resolution,
    )
    return EmulationModel{M}(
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
    EmulationModel(::Type{M}, template, sys, jump_model=nothing; kwargs...)
        where {M <: AbstractOptimizationProblem}

Type-first dispatch variant.
"""
function EmulationModel(
    ::Type{M},
    template::AbstractProblemTemplate,
    sys::IS.InfrastructureSystemsContainer,
    jump_model::Union{Nothing, JuMP.Model} = nothing;
    kwargs...,
) where {M <: AbstractOptimizationProblem}
    return EmulationModel{M}(template, sys, jump_model; kwargs...)
end

get_problem_type(::EmulationModel{M}) where {M <: AbstractOptimizationProblem} = M

function validate_template(::EmulationModel{M}) where {M <: AbstractOptimizationProblem}
    error("validate_template is not implemented for EmulationModel{$M}")
end

function get_current_time(model::EmulationModel)
    execution_count = get_execution_count(model)
    initial_time = get_initial_time(model)
    resolution = get_resolution(model)
    return initial_time + resolution * execution_count
end

function init_model_store_params!(model::EmulationModel)
    num_executions = get_executions(model)
    settings = get_settings(model)
    horizon = interval = resolution = get_resolution(settings)
    container = get_optimization_container(model)
    global_normalization_constant = get_global_normalization_constant(container)
    sys_uuid = get_system_uuid(container)
    set_store_params!(
        get_internal(model),
        ModelStoreParams(
            num_executions,
            horizon,
            interval,
            resolution,
            global_normalization_constant,
            sys_uuid,
            get_metadata(get_optimization_container(model)),
        ),
    )
    return
end
