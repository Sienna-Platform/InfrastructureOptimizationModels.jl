"""
Return one concrete type per label of an abstract index position of `key`: the type that
resolves the label to an id. `position` indexes `output_index(key).positions`, and `labels`
are the labels at that position, one per row of the sparse array that is present. Each type
must be a concrete subtype of the position's abstract type. The writer writes one dataset
per combination of the concrete types of the abstract positions of a key. A domain package
adds a method for each key with an abstract position.
"""
function output_concrete_types(
    model,
    key::OptimizationContainerKey,
    position::Int,
    labels::Vector{String},
)
    abstract_type = output_index(key).positions[position]
    throw(
        ArgumentError(
            "Key $(encode_key_as_string(key)): index position $position is the abstract " *
            "type $abstract_type, so its labels have no concrete type. Define " *
            "IOM.output_concrete_types for the key.",
        ),
    )
end

"An index position whose type is concrete: it names the type of its labels."
struct ConcretePosition end

"An index position whose type is abstract: its labels name their own concrete types."
struct AbstractPosition end

function _position_kind(::Type{T}) where {T}
    if isconcretetype(T)
        return ConcretePosition()
    end
    return AbstractPosition()
end

_position_kind(::Any) = ConcretePosition()

"""
Return the concrete type of each of `labels` at the component position `position` of `index`.
`model_label` names the model in errors.
"""
function position_concrete_types(
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    return _position_concrete_types(
        _position_kind(index.positions[position]),
        model,
        model_label,
        key,
        index,
        position,
        labels,
    )
end

function _position_concrete_types(
    ::ConcretePosition,
    ::Any,
    ::String,
    ::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    return fill(index.positions[position], length(labels))
end

function _position_concrete_types(
    ::AbstractPosition,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
    position::Int,
    labels::Vector{String},
)
    abstract_type = index.positions[position]
    types = output_concrete_types(model, key, position, labels)
    if length(types) != length(labels)
        throw(
            ArgumentError(
                "Model $model_label, key $(encode_key_as_string(key)): " *
                "output_concrete_types returned $(length(types)) types for " *
                "$(length(labels)) labels at index position $position.",
            ),
        )
    end
    for T in types
        if !(isconcretetype(T) && T <: abstract_type)
            throw(
                ArgumentError(
                    "Model $model_label, key $(encode_key_as_string(key)): " *
                    "output_concrete_types returned $T at index position $position, which " *
                    "is not a concrete subtype of $abstract_type.",
                ),
            )
        end
    end
    return Vector{DataType}(types)
end

"Return the dataset name suffix parts that a concrete type `T` at a position adds."
_suffix_parts(::ConcretePosition, ::Type) = String[]
_suffix_parts(::AbstractPosition, ::Type{T}) where {T} = String[string(nameof(T))]

"Return `name` with the `parts` joined to it by the name delimiter."
function dataset_name_with_suffix(name::String, parts::Vector{String})
    return join(vcat(name, parts), "__")
end
