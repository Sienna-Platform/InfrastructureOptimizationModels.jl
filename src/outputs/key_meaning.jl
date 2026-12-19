"""
What an output key holds beyond its entry type name and its component type: the qualifiers of
its dataset and, for some keys, one entity that every row of the dataset is about.
`output_key_meaning` returns a concrete subtype, and the outputs writer dispatches on it.
"""
abstract type OutputKeyMeaning end

"""
The meaning of a key that is about no single entity. `qualifiers` maps lower snake case keys to
string values that hold for the whole dataset, for example `"bound" => "lower"`.
"""
struct KeyQualifiers <: OutputKeyMeaning
    qualifiers::Dict{String, String}
end

"""
The meaning of a key that is about one entity throughout, such as one service. The outputs
writer adds `entity` as the first column of the key's component axis, with the entity's id in
every row. `qualifiers` is as in `KeyQualifiers`.
"""
struct KeyEntityQualifiers{E <: IS.InfrastructureSystemsType} <: OutputKeyMeaning
    entity::E
    qualifiers::Dict{String, String}
end

"""
The qualifiers of each `meta` whose meaning is the same for every entry type: the bounds of
`constraint_meta(::BoundDirection)` and the flow directions of
`constraint_meta(::FlowDirection)`. The default `output_key_meaning` reads it.
"""
const OUTPUT_META_QUALIFIERS = Dict{String, Dict{String, String}}(
    constraint_meta(LowerBound()) => Dict("bound" => "lower"),
    constraint_meta(UpperBound()) => Dict("bound" => "upper"),
    constraint_meta(FromTo()) => Dict("flow_direction" => "from_to"),
    constraint_meta(ToFrom()) => Dict("flow_direction" => "to_from"),
)

"""
Return the `OutputKeyMeaning` of `key` in the model `model`: a `KeyQualifiers` or a
`KeyEntityQualifiers`. The default accepts an entry type without type parameters and a `meta`
that is empty or in `OUTPUT_META_QUALIFIERS`. The type parameters of the component type are
entity facts and never qualifiers. A domain package adds a method for each key it writes with
another `meta` or with a parametric entry type; the method maps the whole `meta` string, never
a part of it. The default throws an `ArgumentError` for any other key.
"""
function output_key_meaning(model, key::OptimizationContainerKey{T}) where {T}
    meta = key.meta
    if isempty(_canonical_params(T))
        if isempty(meta)
            return KeyQualifiers(Dict{String, String}())
        end
        if haskey(OUTPUT_META_QUALIFIERS, meta)
            return KeyQualifiers(copy(OUTPUT_META_QUALIFIERS[meta]))
        end
    end
    throw(
        ArgumentError(
            "Model $(get_name(model)), key $(encode_key_as_string(key)): no " *
            "output_key_meaning method for entry type $T, meta \"$meta\". Define " *
            "IOM.output_key_meaning for the key to give its qualifiers or its entity.",
        ),
    )
end
