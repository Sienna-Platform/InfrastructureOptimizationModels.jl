
"""
Dictionary mapping component type names (`Symbol`) to [`DeviceModel`](@ref) instances in an
[`AbstractProblemTemplate`](@ref).
"""
const DevicesModelContainer = Dict{Symbol, DeviceModel}

"""
Dictionary mapping service type names (`Symbol`) to [`ServiceModel`](@ref) instances in an
[`AbstractProblemTemplate`](@ref).
"""
const ServicesModelContainer = Dict{Symbol, ServiceModel}

"""
Abstract supertype for optimization problem templates that define the network, device,
branch, and service formulations used to construct an [`AbstractOptimizationModel`](@ref).

Downstream packages (such as `PowerOperationsModels`) define concrete subtypes and implement
the template interface: [`get_device_models`](@ref), [`get_branch_models`](@ref),
[`get_service_models`](@ref), [`get_network_model`](@ref), [`get_network_formulation`](@ref),
[`set_device_model!`](@ref), [`set_service_model!`](@ref), [`set_network_model!`](@ref),
[`finalize_template!`](@ref), and [`make_solve_context`](@ref).
"""
abstract type AbstractProblemTemplate end

# Interface defaults — concrete implementations provided by downstream packages
"""
Return the [`DevicesModelContainer`](@ref) of device models registered in `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function get_device_models(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_device_models is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_device_models(::YourTemplateType)` " *
            "returning a `DevicesModelContainer`.",
        ),
    )
end

"""
Return the [`BranchModelContainer`](@ref) of branch models registered in `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function get_branch_models(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_branch_models is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_branch_models(::YourTemplateType)` " *
            "returning the branch models for the template.",
        ),
    )
end

"""
Return the [`ServicesModelContainer`](@ref) of service models registered in `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function get_service_models(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_service_models is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_service_models(::YourTemplateType)` " *
            "returning a `ServicesModelContainer`.",
        ),
    )
end

"""
Return the [`AbstractNetworkModel`](@ref) configured for `template`, or `nothing` when the
template has no network model.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function get_network_model(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_network_model is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_network_model(::YourTemplateType)` " *
            "returning the network model for the template.",
        ),
    )
end

"""
Return the [`AbstractNetworkFormulation`](@ref) type configured for `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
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

Return the [`EvaluationContainer`](@ref) of evaluator configurations for `template`.
Downstream packages implement it for their [`AbstractProblemTemplate`](@ref) subtype.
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

Replace the [`EvaluationContainer`](@ref) of evaluator configurations in `template`.
Downstream packages implement it for their [`AbstractProblemTemplate`](@ref) subtype.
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

"""
Return the underlying model associated with `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function get_model(template::AbstractProblemTemplate)
    throw(
        ArgumentError(
            "get_model is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `get_model(::YourTemplateType)` " *
            "returning the underlying optimization or simulation model.",
        ),
    )
end

"""
Set the [`AbstractNetworkModel`](@ref) on `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function set_network_model!(template::AbstractProblemTemplate, args...)
    throw(
        ArgumentError(
            "set_network_model! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `set_network_model!(::YourTemplateType, network_model)` " *
            "to attach the network model to the template.",
        ),
    )
end

"""
Attach or update a [`DeviceModel`](@ref) in `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function set_device_model!(template::AbstractProblemTemplate, args...)
    throw(
        ArgumentError(
            "set_device_model! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `set_device_model!(::YourTemplateType, device_model)` " *
            "to attach or update a device model for the template.",
        ),
    )
end

"""
Attach or update a [`ServiceModel`](@ref) in `template`.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
function set_service_model!(template::AbstractProblemTemplate, args...)
    throw(
        ArgumentError(
            "set_service_model! is not implemented for $(typeof(template)). " *
            "Downstream packages must implement `set_service_model!(::YourTemplateType, service_model)` " *
            "to attach or update a service model for the template.",
        ),
    )
end

"""
Finalize and validate `template` before constructing an optimization model.

Downstream packages must implement this method for their concrete
[`AbstractProblemTemplate`](@ref) subtype.
"""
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
Downstream packages must implement it for their [`AbstractProblemTemplate`](@ref) subtype.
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
Copy an [`AbstractProblemTemplate`](@ref) for a model build, before
[`finalize_template!`](@ref) runs on the copy. The default is a `deepcopy`. A template
implements a method when the copy must share data with the original, such as data that cannot
be deep-copied or objects that callers inspect after the build.
"""
copy_template(template::AbstractProblemTemplate) = deepcopy(template)

"""
Return the set of device types whose formulation is [`FixedOutput`](@ref) (incompatible with
service provision).
"""
function get_incompatible_devices(devices_template::Dict)
    incompatible_device_types = Set{DataType}()
    for model in values(devices_template)
        formulation = get_formulation(model)
        if formulation == FixedOutput
            if !isempty(get_services(model))
                @info "$(formulation) for $(get_component_type(model)) is not compatible with the provision of reserve services"
            end
            push!(incompatible_device_types, get_component_type(model))
        end
    end
    return incompatible_device_types
end
