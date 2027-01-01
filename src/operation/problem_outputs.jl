"""
Construct [`OptimizationProblemOutputs`](@ref) from a solved [`DecisionModel`](@ref).
"""
function OptimizationProblemOutputs(model::DecisionModel)
    status = get_run_status(model)
    status != RunStatus.SUCCESSFULLY_FINALIZED &&
        error("problem was not solved successfully: $status")

    model_store = get_store(model)

    if isempty(model_store)
        error("Model Solved as part of a Simulation.")
    end

    timestamps = get_timestamps(model)
    optimizer_stats = to_dataframe(get_optimizer_stats(model))

    aux_variable_values =
        Dict(x => read_aux_variable(model, x) for x in list_aux_variable_keys(model))
    variable_values = Dict(x => read_variable(model, x) for x in list_variable_keys(model))
    dual_values = Dict(x => read_dual(model, x) for x in list_dual_keys(model))
    parameter_values =
        Dict(x => read_parameter(model, x) for x in list_parameter_keys(model))
    expression_values =
        Dict(x => read_expression(model, x) for x in list_expression_keys(model))

    sys = get_system(model)

    return OptimizationProblemOutputs(
        get_global_normalization_constant(model),
        timestamps,
        sys,
        get_system_uuid(get_optimization_container(model)),
        aux_variable_values,
        variable_values,
        dual_values,
        parameter_values,
        expression_values,
        optimizer_stats,
        get_metadata(get_optimization_container(model)),
        IS.strip_module_name(typeof(model)),
        get_output_dir(model),
        mkpath(joinpath(get_output_dir(model), "outputs")),
    )
end

"""
Construct [`OptimizationProblemOutputs`](@ref) from a solved [`EmulationModel`](@ref).
"""
function OptimizationProblemOutputs(model::EmulationModel)
    status = get_run_status(model)
    status != RunStatus.SUCCESSFULLY_FINALIZED &&
        error("problem was not solved successfully: $status")

    model_store = get_store(model)

    if isempty(model_store)
        error("Model Solved as part of a Simulation.")
    end

    aux_variables =
        Dict(x => read_aux_variable(model, x) for x in list_aux_variable_keys(model))
    variables = Dict(x => read_variable(model, x) for x in list_variable_keys(model))
    duals = Dict(x => read_dual(model, x) for x in list_dual_keys(model))
    parameters = Dict(x => read_parameter(model, x) for x in list_parameter_keys(model))
    expression = Dict(x => read_expression(model, x) for x in list_expression_keys(model))
    optimizer_stats = read_optimizer_stats(model)
    initial_time = get_initial_time(model)
    container = get_optimization_container(model)
    sys = get_system(model)

    # One timestamp per solved execution (= nrow(optimizer_stats)). The old single-element
    # range collapsed every execution row to `initial_time`.
    resolution = Dates.Millisecond(get_resolution(model))
    num_executions = DataFrames.nrow(optimizer_stats)
    emulation_timestamps = StepRange(
        initial_time,
        resolution,
        initial_time + (num_executions - 1) * resolution,
    )

    return OptimizationProblemOutputs(
        get_global_normalization_constant(model),
        emulation_timestamps,
        sys,
        get_system_uuid(get_optimization_container(model)),
        aux_variables,
        variables,
        duals,
        parameters,
        expression,
        optimizer_stats,
        get_metadata(container),
        IS.strip_module_name(typeof(model)),
        get_output_dir(model),
        mkpath(joinpath(get_output_dir(model), "outputs")),
    )
end
