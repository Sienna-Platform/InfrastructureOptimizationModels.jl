"""
Container for a single component's initial condition of [`InitialConditionType`](@ref) `T`,
holding an [`InfrastructureSystems.InfrastructureSystemsType`](@extref) component and its
initial value (`JuMP.VariableRef`, `Float64`, or `nothing`).
"""
mutable struct InitialCondition{
    T <: InitialConditionType,
    U <: Union{JuMP.VariableRef, Float64, Nothing},
}
    component::InfrastructureSystemsType
    value::U
end

function InitialCondition(
    ::Type{T},
    component::InfrastructureSystemsType,
    value::U,
) where {T <: InitialConditionType, U <: Union{JuMP.VariableRef, Float64}}
    return InitialCondition{T, U}(component, value)
end

function InitialCondition(
    ::InitialConditionKey{T, U},
    component::U,
    value::V,
) where {
    T <: InitialConditionType,
    U <: InfrastructureSystemsType,
    V <: Union{JuMP.VariableRef, Float64},
}
    return InitialCondition{T, V}(component, value)
end

"""
Return the numeric value of a `Float64`-valued [`InitialCondition`](@ref).
"""
function get_condition(p::InitialCondition{T, Float64}) where {T <: InitialConditionType}
    return p.value
end

"""
Return the numeric value of a `JuMP.VariableRef`-valued [`InitialCondition`](@ref) via
[`jump_value`](@ref).
"""
function get_condition(
    p::InitialCondition{T, JuMP.VariableRef},
) where {T <: InitialConditionType}
    return jump_value(p.value)
end

"""
Return `nothing` for an unset (`Nothing`-valued) [`InitialCondition`](@ref).
"""
function get_condition(
    ::InitialCondition{T, Nothing},
) where {T <: InitialConditionType}
    return
end

get_component(ic::InitialCondition) = ic.component

"""
Return the raw stored value (`JuMP.VariableRef`, `Float64`, or `nothing`) of the
[`InitialCondition`](@ref) `ic`.
"""
get_value(ic::InitialCondition) = ic.value

"""
Return the name of the component associated with the [`InitialCondition`](@ref) `ic`.
"""
get_component_name(ic::InitialCondition) = IS.get_name(ic.component)

"""
Return the concrete type of the component associated with the [`InitialCondition`](@ref) `ic`.
"""
get_component_type(ic::InitialCondition) = typeof(ic.component)
get_ic_type(
    ::Type{InitialCondition{T, U}},
) where {T <: InitialConditionType, U <: Union{JuMP.VariableRef, Float64, Nothing}} = T
get_ic_type(
    ::InitialCondition{T, U},
) where {T <: InitialConditionType, U <: Union{JuMP.VariableRef, Float64, Nothing}} = T

"""
Stores dual, parameter, variable, and auxiliary variable arrays (indexed by
[`ConstraintKey`](@ref), [`ParameterKey`](@ref), [`VariableKey`](@ref), and
[`AuxVarKey`](@ref)) used to populate [`InitialCondition`](@ref) values before the build
call.
"""
mutable struct InitialConditionsData
    duals::Dict{ConstraintKey, JuMPArray}
    parameters::Dict{ParameterKey, JuMPArray}
    variables::Dict{VariableKey, JuMPArray}
    aux_variables::Dict{AuxVarKey, JuMPArray}
end

function InitialConditionsData()
    return InitialConditionsData(
        Dict{ConstraintKey, JuMPArray}(),
        Dict{ParameterKey, JuMPArray}(),
        Dict{VariableKey, JuMPArray}(),
        Dict{AuxVarKey, JuMPArray}(),
    )
end

"""
Return the array stored in [`InitialConditionsData`](@ref) `ic_data` for entry type `T`
([`VariableType`](@ref), [`AuxVariableType`](@ref), [`ConstraintType`](@ref), or
[`ParameterType`](@ref)) and component type `U`.
"""
@generated function get_initial_condition_value(
    ic_data::InitialConditionsData,
    ::Type{T},
    ::Type{U},
) where {
    T <: Union{VariableType, AuxVariableType, ConstraintType, ParameterType},
    U <: InfrastructureSystemsType,
}
    field = QuoteNode(store_field_for_type(T))
    K = key_for_type(T)
    return :(return getfield(ic_data, $field)[$K(T, U)])
end

# TODO: deprecate once POM is migrated to pass types (issue #18)
get_initial_condition_value(
    ic_data::InitialConditionsData, ::T, ::Type{U},
) where {
    T <: Union{VariableType, AuxVariableType, ConstraintType, ParameterType},
    U <: InfrastructureSystemsType,
} =
    get_initial_condition_value(ic_data, T, U)

"""
Return `true` if [`InitialConditionsData`](@ref) `ic_data` contains an entry for entry type
`T` ([`VariableType`](@ref), [`AuxVariableType`](@ref), [`ConstraintType`](@ref), or
[`ParameterType`](@ref)) and component type `U`.
"""
@generated function has_initial_condition_value(
    ic_data::InitialConditionsData,
    ::Type{T},
    ::Type{U},
) where {
    T <: Union{VariableType, AuxVariableType, ConstraintType, ParameterType},
    U <: InfrastructureSystemsType,
}
    field = QuoteNode(store_field_for_type(T))
    K = key_for_type(T)
    return :(return haskey(getfield(ic_data, $field), $K(T, U)))
end

# TODO: deprecate once POM is migrated to pass types (issue #18)
has_initial_condition_value(
    ic_data::InitialConditionsData, ::T, ::Type{U},
) where {
    T <: Union{VariableType, AuxVariableType, ConstraintType, ParameterType},
    U <: InfrastructureSystemsType,
} =
    has_initial_condition_value(ic_data, T, U)
