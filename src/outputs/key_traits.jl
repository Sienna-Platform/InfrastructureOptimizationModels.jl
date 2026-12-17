"""
Return the unit system (`IS.SU`, `IS.CU`, or `IS.NU`) of the values of an output key type.
There is no default: each key type must define it.
"""
function output_unit_system(::Type{T}) where {T <: OptimizationKeyType}
    throw(ArgumentError("No `output_unit_system` method for $T."))
end

"""
Return the `units.json` quantity kind name of the values of an output key type.
There is no default: each key type must define it.
"""
function quantity_kind(::Type{T}) where {T <: OptimizationKeyType}
    throw(ArgumentError("No `quantity_kind` method for $T."))
end

"""
Return the `allowed_units` entry (for example `"rad"`) of an output key type.
Define it only for key types with `output_unit_system` equal to `IS.NU`.
"""
function natural_units(::Type{T}) where {T <: OptimizationKeyType}
    throw(ArgumentError("No `natural_units` method for $T."))
end

"""
Return `output_unit_system(T)` for the key `key` of the entry type `T` and the model `model`.
A domain package adds a method to change the unit system with the whole key (entry type,
component type, and meta) or with the model, for example with the formulation of a device.
"""
function output_unit_system(
    ::OptimizationContainerKey{T, U},
    model,
) where {T <: OptimizationKeyType, U}
    return output_unit_system(T)
end

"""
Return `quantity_kind(T)` for the key `key` of the entry type `T` and the model `model`. See
`output_unit_system(key, model)`.
"""
function quantity_kind(
    ::OptimizationContainerKey{T, U},
    model,
) where {T <: OptimizationKeyType, U}
    return quantity_kind(T)
end

"""
Return `natural_units(T)` for the key `key` of the entry type `T` and the model `model`. See
`output_unit_system(key, model)`. The descriptor calls it only when the unit system is `IS.NU`.
"""
function natural_units(
    ::OptimizationContainerKey{T, U},
    model,
) where {T <: OptimizationKeyType, U}
    return natural_units(T)
end

"""
Return the name of the output container that stores values of an output key type.
"""
function container_name end

container_name(::Type{<:VariableType}) = "variables"
container_name(::Type{<:AuxVariableType}) = "aux_variables"
container_name(::Type{<:ParameterType}) = "parameters"
container_name(::Type{<:ExpressionType}) = "expressions"
container_name(::Type{<:ConstraintType}) = "duals"
function container_name(::Type{T}) where {T <: InitialConditionType}
    throw(ArgumentError("$T is an initial condition: it has no output container."))
end

function _natural_units(::IS.NaturalUnit, key::OptimizationContainerKey, model)
    return natural_units(key, model)
end
_natural_units(::Any, ::OptimizationContainerKey, ::Any) = ""

"""
Check the output traits and the `output_key_meaning` of every key in `keys` that writes a
dataset, for the model `model`. Return `nothing` when none is missing. Otherwise throw one
`ArgumentError` that lists each key type with each trait it lacks and each key string whose
`output_key_meaning` fails, with its error. `natural_units` is checked only for keys whose
unit system is `IS.NU`. With a `container`, also list each key whose `output_index` does not
fit the number of index positions of its array in `container`, and each key, dense or
sparse, whose index positions do not split into datasets: `output_aggregate_rows`,
`output_part_rows`, or `output_concrete_types` fails on the labels of its array, or gives
results that the writer rejects. The check plans the axes of the datasets with a component
or aggregate axis of each entry type that has a dataset of two or more such axes, of cells
that hold the fill value (a sparse entry, or part rows), or of a label axis, resolving
labels with `get_system(model)`: it lists each key whose rows do not resolve to axes, and
each key that shares rows with an earlier key, in order of key string, that the writer
cannot leave out (see `_leave_out_shared_rows`).
"""
function check_output_traits(keys, model)
    (missing_traits, missing_meanings) = _trait_failures(keys, model)
    return _throw_output_failures(
        missing_traits,
        ["These output keys fail output_key_meaning:" => missing_meanings],
    )
end

function check_output_traits(keys, model, container::OptimizationContainer)
    (missing_traits, missing_meanings) = _trait_failures(keys, model)
    (position_failures, axis_failures, shared_failures) =
        _position_failures(keys, model, container, missing_meanings)
    return _throw_output_failures(
        missing_traits,
        [
            "These output keys fail output_key_meaning:" => missing_meanings,
            "These output keys fail output_index:" =>
                _index_failures(keys, model, container),
            "These output keys fail output_aggregate_rows, output_part_rows, or " *
            "output_concrete_types:" => position_failures,
            "These output keys have rows that do not resolve to dataset axes:" =>
                axis_failures,
            "These output keys hold rows of an earlier key that the outputs file cannot " *
            "leave out:" => shared_failures,
        ],
    )
end

function _trait_failures(keys, model)
    missing_traits = Dict{String, Vector{String}}()
    missing_meanings = Dict{String, String}()
    for key in keys
        writes_output_dataset(key) || continue
        T = get_entry_type(key)
        unit_system = nothing
        for (trait, check) in (
            ("output_unit_system", () -> (unit_system = output_unit_system(key, model))),
            ("quantity_kind", () -> quantity_kind(key, model)),
            ("natural_units", () -> unit_system == IS.NU && natural_units(key, model)),
        )
            try
                check()
            catch e
                e isa ArgumentError || rethrow()
                traits = get!(missing_traits, string(nameof(T)), String[])
                trait in traits || push!(traits, trait)
            end
        end
        try
            output_key_meaning(model, key)
        catch e
            e isa ArgumentError || rethrow()
            missing_meanings[encode_key_as_string(key)] = e.msg
        end
    end
    return (missing_traits, missing_meanings)
end

function _index_failures(keys, model, container::OptimizationContainer)
    failures = Dict{String, String}()
    for key in keys
        writes_output_dataset(key) || continue
        array = _container_array(container, key)
        is_componentless(key, array) && continue
        index = output_index(model, key)
        count = _index_dims(array)
        if !index_fits(index, count)
            failures[encode_key_as_string(key)] = index_mismatch_message(key, index, count)
        end
    end
    return failures
end

_container_array(container::OptimizationContainer, key::OptimizationContainerKey) =
    _array_of(getfield(container, get_store_container_type(key))[key])
# The multiplier array labels its rows by component, as the store does; the parameter array
# of a time-series parameter labels them by time-series hash.
_array_of(c::ParameterContainer) = get_multiplier_array(c)
_array_of(array) = array

"""
Return why the index positions of a key do not split into datasets, for each key of `keys`
whose `output_index` fits its array in `container`: the writer's aggregate rows, part rows,
and concrete types fail on the labels of the array. Also return why datasets do not get
their axes, and why one holds rows of an earlier key that the writer cannot leave out (see
`_shared_row_failures`). Only a dataset of two or more component or aggregate axes, of cells
that hold the fill value, or of a label axis holds rows that the writer cannot leave out,
and only a dataset of its entry type can share them, so the check plans the datasets of
those entry types.
"""
function _position_failures(
    keys,
    model,
    container::OptimizationContainer,
    missing_meanings::Dict{String, String},
)
    failures = Dict{String, String}()
    model_label = string(nameof(typeof(model)))
    candidates = PlannedKey[]
    for key in keys
        writes_output_dataset(key) || continue
        array = _container_array(container, key)
        is_componentless(key, array) && continue
        index = output_index(model, key)
        index_fits(index, _index_dims(array)) || continue
        try
            (source, splits) = _check_position_types(array, model, model_label, key, index)
            entity = filter(split -> _entity_axis_count(split[2], split[3]) > 0, splits)
            if !isempty(entity)
                steps = _step_count(array, index)
                push!(candidates, PlannedKey(key, index, steps, source, entity))
            end
        catch e
            e isa ArgumentError || rethrow()
            failures[encode_key_as_string(key)] = e.msg
        end
    end
    clashing = Set{String}(
        entry_type_name(c.key) for c in candidates if any(_may_clash, c.splits)
    )
    planned = filter(c -> entry_type_name(c.key) in clashing, candidates)
    (axis_failures, shared_failures) =
        _shared_row_failures(planned, model, model_label, missing_meanings)
    return (failures, axis_failures, shared_failures)
end

"""
Return whether the dataset of a split, whose positions are `split[2]`, may hold rows that
the writer cannot leave out: it has two or more component or aggregate axes, cells that hold
the fill value, or a label axis, whose cells a dataset that holds its rows may lack.
"""
function _may_clash(split::Tuple)
    return _entity_axis_count(split[2], split[3]) > 1 ||
           _may_hold_fill(split[2], split[3]) ||
           any(_gives_label_axis, split[2])
end

_gives_label_axis(::LabelPosition) = true
_gives_label_axis(::RenamedLabelPosition) = true
_gives_label_axis(::PartGroup) = true
_gives_label_axis(::Any) = false

_may_hold_fill(positions::Vector{Any}, ::Vector{Union{Colon, Vector{Int}}}) =
    any(_is_part_group, positions)
_may_hold_fill(::Vector{Any}, ::SparseEntry) = true

"""
Return what the splits of the container array `array` of `key` take their labels from, and
the splits, as the writer makes them: the labels of each position and `_dense_splits` for a
dense array, and the layout and `_sparse_splits` for a sparse one.
"""
function _check_position_types(
    array::DenseAxisArray,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
)
    labels = column_labels(array, index)
    return (labels, _dense_splits(model, model_label, key, index, labels))
end

function _check_position_types(
    array::SparseAxisArray,
    model,
    model_label::String,
    key::OptimizationContainerKey,
    index::OutputIndex,
)
    layout = entry_layout(array, model_label, key, index)
    return (layout, _sparse_splits(model, model_label, key, index, layout))
end

"Return the number of time steps of the container array `array`, whose index is `index`."
_step_count(array::DenseAxisArray, index::OutputIndex) = length(axes(array, index.time))

_step_count(array::SparseAxisArray, index::OutputIndex) =
    length(unique(k[index.time] for k in keys(array.data)))

_index_dims(array::DenseAxisArray) = ndims(array)
_index_dims(::SparseAxisArray{T, N}) where {T, N} = N

"""
Throw one `ArgumentError` that lists the key types of `missing_traits` with the traits each
lacks, and then each section of `failures` that is not empty: its heading, then each key
string with its error. Return `nothing` when there is nothing to list.
"""
function _throw_output_failures(
    missing_traits::Dict{String, Vector{String}},
    failures::Vector{Pair{String, Dict{String, String}}},
)
    if isempty(missing_traits) && all(section -> isempty(last(section)), failures)
        return nothing
    end
    sections = String[]
    if !isempty(missing_traits)
        lines = [
            "  $type: $(join(traits, ", "))" for
            (type, traits) in sort!(collect(missing_traits))
        ]
        push!(sections, "These output key types lack output traits:\n" * join(lines, "\n"))
    end
    for (heading, messages) in failures
        if isempty(messages)
            continue
        end
        lines = ["  $key: $message" for (key, message) in sort!(collect(messages))]
        push!(sections, heading * "\n" * join(lines, "\n"))
    end
    throw(ArgumentError(join(sections, "\n")))
end

"""
Check the output traits of every key of the model's container. Call it before a solve whose
results are written as an outputs artifact; a model that writes none need not have the traits.
"""
function check_output_traits(model::AbstractOptimizationModel)
    container = get_optimization_container(model)
    return check_output_traits(get_container_keys(container), model, container)
end

# Output unit traits of the key types that IOM defines.
# Allowed natural units: SiennaSchemas/Core/units.json.

# Variables

output_unit_system(::Type{ActivePowerInVariable}) = IS.SU
quantity_kind(::Type{ActivePowerInVariable}) = "ActivePower"
output_unit_system(::Type{ActivePowerOutVariable}) = IS.SU
quantity_kind(::Type{ActivePowerOutVariable}) = "ActivePower"
output_unit_system(::Type{ActivePowerVariable}) = IS.SU
quantity_kind(::Type{ActivePowerVariable}) = "ActivePower"
output_unit_system(::Type{PowerAboveMinimumVariable}) = IS.SU
quantity_kind(::Type{PowerAboveMinimumVariable}) = "ActivePower"
output_unit_system(::Type{RateofChangeConstraintSlackDown}) = IS.SU
quantity_kind(::Type{RateofChangeConstraintSlackDown}) = "ActivePower"
output_unit_system(::Type{RateofChangeConstraintSlackUp}) = IS.SU
quantity_kind(::Type{RateofChangeConstraintSlackUp}) = "ActivePower"
output_unit_system(::Type{DCVoltage}) = IS.CU
quantity_kind(::Type{DCVoltage}) = "Voltage"
output_unit_system(::Type{BilinearProductVariable}) = IS.NU
quantity_kind(::Type{BilinearProductVariable}) = "Dimensionless"
natural_units(::Type{BilinearProductVariable}) = "1"
output_unit_system(::Type{EpigraphVariable}) = IS.NU
quantity_kind(::Type{EpigraphVariable}) = "Dimensionless"
natural_units(::Type{EpigraphVariable}) = "1"
output_unit_system(::Type{ManualSOS2BinaryVariable}) = IS.NU
quantity_kind(::Type{ManualSOS2BinaryVariable}) = "Dimensionless"
natural_units(::Type{ManualSOS2BinaryVariable}) = "1"
output_unit_system(::Type{NMDTBinaryContinuousProductVariable}) = IS.NU
quantity_kind(::Type{NMDTBinaryContinuousProductVariable}) =
    "Dimensionless"
natural_units(::Type{NMDTBinaryContinuousProductVariable}) = "1"
output_unit_system(::Type{NMDTBinaryVariable}) = IS.NU
quantity_kind(::Type{NMDTBinaryVariable}) = "Dimensionless"
natural_units(::Type{NMDTBinaryVariable}) = "1"
output_unit_system(::Type{NMDTResidualProductVariable}) = IS.NU
quantity_kind(::Type{NMDTResidualProductVariable}) = "Dimensionless"
natural_units(::Type{NMDTResidualProductVariable}) = "1"
output_unit_system(::Type{NMDTResidualVariable}) = IS.NU
quantity_kind(::Type{NMDTResidualVariable}) = "Dimensionless"
natural_units(::Type{NMDTResidualVariable}) = "1"
output_unit_system(::Type{OnVariable}) = IS.NU
quantity_kind(::Type{OnVariable}) = "Dimensionless"
natural_units(::Type{OnVariable}) = "1"
output_unit_system(::Type{PiecewiseMcCormickBinary}) = IS.NU
quantity_kind(::Type{PiecewiseMcCormickBinary}) = "Dimensionless"
natural_units(::Type{PiecewiseMcCormickBinary}) = "1"
output_unit_system(::Type{PiecewiseMcCormickDisaggregated}) = IS.NU
quantity_kind(::Type{PiecewiseMcCormickDisaggregated}) = "Dimensionless"
natural_units(::Type{PiecewiseMcCormickDisaggregated}) = "1"
output_unit_system(::Type{QuadraticVariable}) = IS.NU
quantity_kind(::Type{QuadraticVariable}) = "Dimensionless"
natural_units(::Type{QuadraticVariable}) = "1"
output_unit_system(::Type{ReservationVariable}) = IS.NU
quantity_kind(::Type{ReservationVariable}) = "Dimensionless"
natural_units(::Type{ReservationVariable}) = "1"
output_unit_system(::Type{SawtoothAuxVariable}) = IS.NU
quantity_kind(::Type{SawtoothAuxVariable}) = "Dimensionless"
natural_units(::Type{SawtoothAuxVariable}) = "1"
output_unit_system(::Type{SawtoothBinaryVariable}) = IS.NU
quantity_kind(::Type{SawtoothBinaryVariable}) = "Dimensionless"
natural_units(::Type{SawtoothBinaryVariable}) = "1"
output_unit_system(::Type{SawtoothTightenedVariable}) = IS.NU
quantity_kind(::Type{SawtoothTightenedVariable}) = "Dimensionless"
natural_units(::Type{SawtoothTightenedVariable}) = "1"
output_unit_system(::Type{StartVariable}) = IS.NU
quantity_kind(::Type{StartVariable}) = "Dimensionless"
natural_units(::Type{StartVariable}) = "1"
output_unit_system(::Type{StopVariable}) = IS.NU
quantity_kind(::Type{StopVariable}) = "Dimensionless"
natural_units(::Type{StopVariable}) = "1"

# Parameters

output_unit_system(::Type{ActivePowerInTimeSeriesParameter}) = IS.SU
quantity_kind(::Type{ActivePowerInTimeSeriesParameter}) = "ActivePower"
output_unit_system(::Type{ActivePowerOutTimeSeriesParameter}) = IS.SU
quantity_kind(::Type{ActivePowerOutTimeSeriesParameter}) = "ActivePower"
output_unit_system(::Type{ActivePowerTimeSeriesParameter}) = IS.SU
quantity_kind(::Type{ActivePowerTimeSeriesParameter}) = "ActivePower"
output_unit_system(
    ::Type{<:AbstractPiecewiseLinearBreakpointParameter},
) = IS.SU
quantity_kind(::Type{<:AbstractPiecewiseLinearBreakpointParameter}) =
    "ActivePower"
output_unit_system(::Type{RequirementTimeSeriesParameter}) = IS.SU
quantity_kind(::Type{RequirementTimeSeriesParameter}) = "ActivePower"
output_unit_system(::Type{ReactivePowerTimeSeriesParameter}) = IS.SU
quantity_kind(::Type{ReactivePowerTimeSeriesParameter}) =
    "ReactivePower"
output_unit_system(::Type{FixValueParameter}) = IS.NU
quantity_kind(::Type{FixValueParameter}) = "Dimensionless"
natural_units(::Type{FixValueParameter}) = "1"
output_unit_system(::Type{OnStatusParameter}) = IS.NU
quantity_kind(::Type{OnStatusParameter}) = "Dimensionless"
natural_units(::Type{OnStatusParameter}) = "1"
output_unit_system(::Type{<:AbstractCostAtMinParameter}) = IS.NU
quantity_kind(::Type{<:AbstractCostAtMinParameter}) = "Money"
natural_units(::Type{<:AbstractCostAtMinParameter}) = "USD"
output_unit_system(::Type{FuelCostParameter}) = IS.NU
quantity_kind(::Type{FuelCostParameter}) = "Money"
natural_units(::Type{FuelCostParameter}) = "USD"
output_unit_system(::Type{ShutdownCostParameter}) = IS.NU
quantity_kind(::Type{ShutdownCostParameter}) = "Money"
natural_units(::Type{ShutdownCostParameter}) = "USD"
output_unit_system(::Type{<:AbstractPiecewiseLinearSlopeParameter}) =
    IS.NU
quantity_kind(::Type{<:AbstractPiecewiseLinearSlopeParameter}) =
    "CostPerEnergy"
natural_units(::Type{<:AbstractPiecewiseLinearSlopeParameter}) =
    "USD/MWh"

# Expressions

output_unit_system(::Type{ActivePowerBalance}) = IS.SU
quantity_kind(::Type{ActivePowerBalance}) = "ActivePower"
output_unit_system(::Type{PostContingencyBranchFlow}) = IS.SU
quantity_kind(::Type{PostContingencyBranchFlow}) = "ActivePower"
output_unit_system(::Type{RawACE}) = IS.SU
quantity_kind(::Type{RawACE}) = "ActivePower"
output_unit_system(::Type{ReactivePowerBalance}) = IS.SU
quantity_kind(::Type{ReactivePowerBalance}) = "ReactivePower"
output_unit_system(::Type{DCCurrentBalance}) = IS.SU
quantity_kind(::Type{DCCurrentBalance}) = "CurrentFlow"
output_unit_system(::Type{CurtailmentCostExpression}) = IS.NU
quantity_kind(::Type{CurtailmentCostExpression}) = "Money"
natural_units(::Type{CurtailmentCostExpression}) = "USD"
output_unit_system(::Type{FixedCostExpression}) = IS.NU
quantity_kind(::Type{FixedCostExpression}) = "Money"
natural_units(::Type{FixedCostExpression}) = "USD"
output_unit_system(::Type{FuelCostExpression}) = IS.NU
quantity_kind(::Type{FuelCostExpression}) = "Money"
natural_units(::Type{FuelCostExpression}) = "USD"
output_unit_system(::Type{ProductionCostExpression}) = IS.NU
quantity_kind(::Type{ProductionCostExpression}) = "Money"
natural_units(::Type{ProductionCostExpression}) = "USD"
output_unit_system(::Type{ShutDownCostExpression}) = IS.NU
quantity_kind(::Type{ShutDownCostExpression}) = "Money"
natural_units(::Type{ShutDownCostExpression}) = "USD"
output_unit_system(::Type{StartUpCostExpression}) = IS.NU
quantity_kind(::Type{StartUpCostExpression}) = "Money"
natural_units(::Type{StartUpCostExpression}) = "USD"
output_unit_system(::Type{VOMCostExpression}) = IS.NU
quantity_kind(::Type{VOMCostExpression}) = "Money"
natural_units(::Type{VOMCostExpression}) = "USD"

# The outputs artifact skips a key when this is false. SiennaSchemas has no fuel quantity kind.
writes_output_dataset(::Type{T}) where {T} = should_write_resulting_value(T)
writes_output_dataset(::Type{FuelConsumptionExpression}) = false
writes_output_dataset(::Type{<:ApproximationVariableType}) = false
writes_output_dataset(key::OptimizationContainerKey) =
    writes_output_dataset(get_entry_type(key))
