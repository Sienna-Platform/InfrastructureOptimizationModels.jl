"""
Abstract supertype for keys indexing variables, constraints, parameters, expressions,
auxiliary variables, and initial conditions in an [`OptimizationContainer`](@ref).

Type parameters:
- `T <: OptimizationKeyType`: entry type (e.g., a [`VariableType`](@ref) or [`ConstraintType`](@ref)).
- `U <: `[`InfrastructureSystems.InfrastructureSystemsType`](@extref): component type associated with the entry.
"""
abstract type OptimizationContainerKey{
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
} end

# These functions define the column names of DataFrames in all read-output functions.
# The function get_second_dimension_output_column_name is only used if the output data
# has three or more dimensions.
# Parent packages can override these functions to provide their own column names.
# We could consider making the time dimension ("DateTime") customizable, but it's probably
# better not to.
get_first_dimension_output_column_name(::OptimizationContainerKey) = "name"
get_second_dimension_output_column_name(::OptimizationContainerKey) = "name2"

"""
Key indexing a variable container in an [`OptimizationContainer`](@ref) by
[`VariableType`](@ref) `T`, component type `U`, and optional metadata string `meta`.
"""
struct VariableKey{T <: VariableType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

"""
Key indexing a constraint container in an [`OptimizationContainer`](@ref) by
[`ConstraintType`](@ref) `T`, component type `U`, and optional metadata string `meta`.
"""
struct ConstraintKey{T <: ConstraintType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

"""
Key indexing an auxiliary variable container in an [`OptimizationContainer`](@ref) by
[`AuxVariableType`](@ref) `T`, component type `U`, and optional metadata string `meta`.
"""
struct AuxVarKey{T <: AuxVariableType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

"""
Key indexing a [`ParameterContainer`](@ref) in an [`OptimizationContainer`](@ref) by
[`ParameterType`](@ref) `T`, component type `U`, and optional metadata string `meta`.
"""
struct ParameterKey{T <: ParameterType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

struct InitialConditionKey{T <: InitialConditionType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

"""
Key indexing an expression container in an [`OptimizationContainer`](@ref) by
[`ExpressionType`](@ref) `T`, component type `U`, and optional metadata string `meta`.
"""
struct ExpressionKey{T <: ExpressionType, U <: InfrastructureSystemsType} <:
       OptimizationContainerKey{T, U}
    meta::String
end

"""
Return the entry type parameter `T` of an [`OptimizationContainerKey`](@ref).
"""
get_entry_type(
    ::OptimizationContainerKey{T, <:InfrastructureSystemsType},
) where {T <: OptimizationKeyType} = T

"""
Return the component type parameter `U` of an [`OptimizationContainerKey`](@ref).
"""
get_component_type(
    ::OptimizationContainerKey{<:OptimizationKeyType, U},
) where {U <: InfrastructureSystemsType} = U

# okay to construct AuxVarKey with abstract component type, but not others.
maybe_throw_if_abstract(::Type{T}, ::Type{U}) where {T <: OptimizationKeyType, U} =
    _is_abstract_component(U) && throw(ArgumentError("Type $U can't be abstract"))

maybe_throw_if_abstract(::Type{<:ConstraintType}, ::Type{U}) where {U} = nothing

const CONTAINER_KEY_EMPTY_META = ""

"""
Component type for keying a container on two component types. Used downstream to disambiguate
service variables where the contributing devices on a service can have the same name, or one device
can contribute to multiple services with the same name.
"""
struct ComponentPairKey{
    A <: IS.InfrastructureSystemsComponent,
    B <: IS.InfrastructureSystemsComponent,
} <: IS.InfrastructureSystemsComponent end

_is_abstract_component(::Type{U}) where {U} = isabstracttype(U)
_is_abstract_component(::Type{ComponentPairKey{A, B}}) where {A, B} =
    isabstracttype(A) || isabstracttype(B)

# The type parameters of `U` without the trailing ones that are a free `TypeVar` or a unit
# system. A key and a dataset meta both name a type by these parameters.
function _canonical_params(::Type{U}) where {U}
    base = U isa UnionAll ? Base.unwrap_unionall(U) : U
    base isa DataType || return Any[]
    params = collect(Any, base.parameters)
    n = length(params)
    while n > 0 && (
        params[n] isa TypeVar ||
        (params[n] isa Type && params[n] <: IS.AbstractUnitSystem)
    )
        n -= 1
    end
    return params[1:n]
end

function _canonical_type(::Type{U}) where {U <: InfrastructureSystemsType}
    base = U isa UnionAll ? Base.unwrap_unionall(U) : U
    base isa DataType || return U
    kept = _canonical_params(U)
    length(kept) == length(base.parameters) && return U
    return isempty(kept) ? base.name.wrapper : base.name.wrapper{kept...}
end

_canonical_type(::Type{ComponentPairKey{A, B}}) where {A, B} =
    ComponentPairKey{_canonical_type(A), _canonical_type(B)}

# Strip units before making keys for parametric structs
@generated function canonical_component_type(
    ::Type{U},
) where {U <: InfrastructureSystemsType}
    return :($(_canonical_type(U)))
end

# `S` is a static parameter so that Julia specializes on the key type and infers the result.
function (::Type{S})(
    ::Type{T},
    ::Type{U},
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    S <: OptimizationContainerKey,
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    check_meta_chars(meta)
    K = canonical_component_type(U)
    maybe_throw_if_abstract(T, K)
    return S{T, K}(meta)
end

function make_key(
    ::Type{S},
    ::Type{T},
    ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {
    S <: OptimizationContainerKey,
    T <: OptimizationKeyType,
    U <: InfrastructureSystemsType,
}
    check_meta_chars(meta)
    return S{T, canonical_component_type(U)}(meta)
end

### Encoding keys ###

_encode_type_str(::Type{U}) where {U <: InfrastructureSystemsType} =
    replace(replace(strip_module_name(U), "{" => COMPONENT_NAME_DELIMITER), "}" => "")

_encode_type_str(
    ::Type{ComponentPairKey{A, B}},
) where {A <: InfrastructureSystemsType, B <: InfrastructureSystemsType} =
    _encode_type_str(A) * COMPONENT_NAME_DELIMITER * _encode_type_str(B)

@generated function encode_symbol(
    ::Type{T},
    ::Type{U},
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {T <: OptimizationKeyType, U <: InfrastructureSystemsType}
    meta_str = :meta
    U_str = _encode_type_str(U)
    T_str = strip_module_name(T)

    :(Symbol(
        $T_str * COMPONENT_NAME_DELIMITER * $U_str *
        (isempty($meta_str) ? "" : COMPONENT_NAME_DELIMITER * $meta_str),
    ))
end

function encode_key(
    key::OptimizationContainerKey{T, U},
) where {T <: OptimizationKeyType, U <: InfrastructureSystemsType}
    return encode_symbol(T, U, key.meta)
end

encode_key_as_string(key::OptimizationContainerKey) = string(encode_key(key))
encode_keys_as_strings(container_keys) = [encode_key_as_string(k) for k in container_keys]

function check_meta_chars(meta::String)
    # Underscores in this field will prevent us from being able to decode keys.
    if occursin(COMPONENT_NAME_DELIMITER, meta)
        throw(InvalidValue("'$COMPONENT_NAME_DELIMITER' is not allowed in meta"))
    end
end

function should_write_resulting_value(
    ::OptimizationContainerKey{T, <:InfrastructureSystemsType},
) where {T <: OptimizationKeyType}
    return should_write_resulting_value(T)
end

function convert_output_to_natural_units(
    ::OptimizationContainerKey{T, <:InfrastructureSystemsType},
) where {T <: OptimizationKeyType}
    return convert_output_to_natural_units(T)
end
