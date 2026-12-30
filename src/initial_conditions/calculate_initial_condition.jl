"""
Set the numeric quantity of [`InitialCondition`](@ref) `ic` to `var_value`.

- For `InitialCondition{T, JuMP.VariableRef}`, updates the fixed JuMP parameter value in-place.
- For `InitialCondition{T, Float64}`, updates `ic.value` directly (effective upon model rebuild).
- For `InitialCondition{T, Nothing}`, this is a no-op.
"""
function set_ic_quantity!(
    ic::InitialCondition{T, JuMP.VariableRef},
    var_value::Float64,
) where {T <: InitialConditionType}
    @assert isfinite(var_value) ic
    fix_parameter_value(ic.value, var_value)
    return
end

function set_ic_quantity!(
    ic::InitialCondition{T, Float64},
    var_value::Float64,
) where {T <: InitialConditionType}
    @assert isfinite(var_value) ic
    @debug "Initial condition value set with Float64. Won't update the model until rebuild" _group =
        LOG_GROUP_BUILD_INITIAL_CONDITIONS
    ic.value = var_value
    return
end

function set_ic_quantity!(
    ::InitialCondition{T, Nothing},
    ::Float64,
) where {T <: InitialConditionType}
    return
end
