abstract type AbstractProblemTemplate end

function get_branch_models(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_branch_models is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_branch_models(::YourTemplateType)` " *
            "returning the branch models for the template.",
        ),
    )
end

function get_service_models(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_service_models is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_service_models(::YourTemplateType)` " *
            "returning the service models for the template.",
        ),
    )
end

function get_network_model(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_network_model is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_network_model(::YourTemplateType)` " *
            "returning the network model for the template.",
        ),
    )
end

function get_network_formulation(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_network_formulation is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_network_formulation(::YourTemplateType)` " *
            "returning the network formulation.",
        ),
    )
end

"""
    get_evaluations(template::AbstractProblemTemplate) -> EvaluationContainer

Return the evaluator configurations of `template`.
Downstream packages implement it for their template type.
"""
function get_evaluations(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_evaluations is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_evaluations(::YourTemplateType)` " *
            "returning an `EvaluationContainer`.",
        ),
    )
end

"""
    set_evaluations!(template::AbstractProblemTemplate, evaluations::EvaluationContainer)

Replace the evaluator configurations of `template`.
Downstream packages implement it for their template type.
"""
function set_evaluations!(template::AbstractProblemTemplate, ::EvaluationContainer)
    throw(
        ArgumentError(
            "set_evaluations! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement " *
            "`set_evaluations!(::YourTemplateType, ::EvaluationContainer)`.",
        ),
    )
end

function get_component_types(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_component_types is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_component_types(::YourTemplateType)` " *
            "returning the collection of component types used by the template.",
        ),
    )
end

function get_model(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_model is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_model(::YourTemplateType)` " *
            "returning the underlying optimization or simulation model.",
        ),
    )
end

function set_network_model!(template::AbstractProblemTemplate, args...)
    throw(
        ArgumentError(
            "set_network_model! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `set_network_model!(::YourTemplateType, network_model)` " *
            "to attach the network model to the template.",
        ),
    )
end

function finalize_template!(template::AbstractProblemTemplate, args...)
    throw(
        ArgumentError(
            "finalize_template! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `finalize_template!(::YourTemplateType, ...)` " *
            "to finalize and validate the problem template before use.",
        ),
    )
end

"""
    make_solve_context(template::AbstractProblemTemplate) -> AbstractSolveContext

Make the [`AbstractSolveContext`](@ref) for one solve from `template`.
`solve_model!` calls this function before each solve.
Downstream packages must implement it for their template type.
"""
function make_solve_context(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "make_solve_context is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `make_solve_context(::YourTemplateType)` " *
            "returning an `AbstractSolveContext`.",
        ),
    )
end

"""
Copy a template for a model build. The default is a `deepcopy`. A template implements a
method when the copy must share data with the original, such as data that cannot be
deep-copied or objects that callers inspect after the build.
"""
copy_template(template::AbstractProblemTemplate) = deepcopy(template)
