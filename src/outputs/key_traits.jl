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
Return the factor that turns a store value of an output key type into a value in the unit of
its dataset's label: the label says m3, and the store holds km3, so the factor is 1e9. The
outputs writer multiplies every value of the dataset by it (and divides a dual per model step
by the step length in hours, see `dual_scales_with_resolution`). The model store,
`read_variable`, `read_dual`, and the outputs that read the store keep the store values.
There is no default: each key type that writes a dataset must define it, and
`check_output_traits` lists each written key type that does not.
"""
function output_value_factor(::Type{T}) where {T <: OptimizationKeyType}
    throw(ArgumentError("No `output_value_factor` method for $T."))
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
Return `output_value_factor(T)` for the key `key` of the entry type `T` and the model
`model`. See `output_unit_system(key, model)`. A domain package adds a method when the label
of the dataset, and so the factor, depends on the whole key.
"""
function output_value_factor(
    ::OptimizationContainerKey{T, U},
    model,
) where {T <: OptimizationKeyType, U}
    return output_value_factor(T)
end

"""
Return whether the dual of a constraint type is per model step. A row in power is: the
objective weighs a cost per hour by the step length in hours (`get_resolution_in_hours`), so
its dual is a cost per unit power per step. The outputs writer divides such a dual by the
step length in hours of the model's settings, so the outputs file holds a cost per unit
energy at any resolution. A row that multiplies power by the step length, such as an energy
balance, has a dual per unit energy already: return `false` for it. The model store,
`read_dual`, and the outputs that read the store keep the raw JuMP dual.

There is no default: the package that defines a constraint type whose dual can be written
must define it, and `check_output_traits` lists each written dual whose type does not.
"""
function dual_scales_with_resolution(::Type{T}) where {T <: ConstraintType}
    throw(ArgumentError("No `dual_scales_with_resolution` method for $T."))
end

"""
Return `dual_scales_with_resolution(T)` for the key `key` of the constraint type `T` and the
model `model`. See `output_unit_system(key, model)`.
"""
function dual_scales_with_resolution(
    ::ConstraintKey{T, U},
    model,
) where {T <: ConstraintType, U}
    return dual_scales_with_resolution(T)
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
`ArgumentError` that names the model by `get_name(model)` and lists each key type with each
trait it lacks, each key string whose `output_key_meaning` fails, and each dual key whose
`dual_scales_with_resolution` fails, with its error, and each key whose `output_value_factor`
is not a positive finite `Float64`, as the writer requires. With a `container`, also list each
dual key whose axis at the time position of its `output_index` is not the model's time steps, as
the store requires. `natural_units` is checked only
for keys whose unit system is `IS.NU`. With a `container`, also list each key whose
`output_index` throws or does not fit the number of index positions of its array in
`container`, and each key, dense or sparse, whose index positions do not split into
datasets: `output_aggregate_rows`, `output_part_rows`, or `output_concrete_types` fails on
the labels of its array, or gives results that the writer rejects. The check plans the axes
of the datasets with a component or aggregate axis of each entry type that has a dataset of
two or more such axes, of cells that hold the fill value (a sparse entry, or part rows), or
of a label axis, resolving labels with `get_system(model)`: it lists each key whose rows do
not resolve to axes, and each key that shares rows with an earlier key, in order of key
string, that the writer cannot leave out (see `_leave_out_shared_rows`).
"""
function check_output_traits(keys, model)
    (missing_traits, missing_meanings, missing_dual_scaling, invalid_factors) =
        _trait_failures(keys, model)
    return _throw_output_failures(
        string(get_name(model)),
        missing_traits,
        [
            "These output keys fail output_key_meaning:" => missing_meanings,
            _DUAL_SCALING_HEADING => missing_dual_scaling,
            _VALUE_FACTOR_HEADING => invalid_factors,
        ],
    )
end

function check_output_traits(keys, model, container::OptimizationContainer)
    model_label = string(get_name(model))
    (missing_traits, missing_meanings, missing_dual_scaling, invalid_factors) =
        _trait_failures(keys, model)
    (indexed, index_failures) =
        _key_indices(keys, model, model_label, container, missing_meanings)
    time_axis_failures = _time_axis_failures(indexed, container)
    (position_failures, axis_failures, shared_failures) =
        _position_failures(indexed, model, model_label, container, missing_meanings)
    return _throw_output_failures(
        model_label,
        missing_traits,
        [
            "These output keys fail output_key_meaning:" => missing_meanings,
            _DUAL_SCALING_HEADING => missing_dual_scaling,
            _VALUE_FACTOR_HEADING => invalid_factors,
            "These output keys fail output_index:" => index_failures,
            _TIME_AXIS_HEADING => time_axis_failures,
            "These output keys fail output_aggregate_rows, output_part_rows, or " *
            "output_concrete_types:" => position_failures,
            "These output keys have rows that do not resolve to dataset axes:" =>
                axis_failures,
            "These output keys hold rows of an earlier key that the outputs file cannot " *
            "leave out:" => shared_failures,
        ],
    )
end

const _TIME_AXIS_HEADING = "These dual keys have no time steps at the time position of their output_index:"
const _DUAL_SCALING_HEADING = "These output keys fail dual_scales_with_resolution:"
const _VALUE_FACTOR_HEADING = "These output keys have an output_value_factor that is not a positive finite Float64:"

function _trait_failures(keys, model)
    missing_traits = Dict{String, Vector{String}}()
    missing_meanings = Dict{String, String}()
    missing_dual_scaling = Dict{String, String}()
    invalid_factors = Dict{String, String}()
    for key in keys
        writes_output_dataset(key) || continue
        T = get_entry_type(key)
        unit_system = nothing
        for (trait, check) in (
            ("output_unit_system", () -> (unit_system = output_unit_system(key, model))),
            ("quantity_kind", () -> quantity_kind(key, model)),
            ("natural_units", () -> unit_system == IS.NU && natural_units(key, model)),
            (
                "output_value_factor",
                () -> _check_value_factor!(
                    invalid_factors,
                    key,
                    output_value_factor(key, model),
                ),
            ),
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
        _check_dual_scaling!(missing_dual_scaling, key, model)
    end
    return (missing_traits, missing_meanings, missing_dual_scaling, invalid_factors)
end

# The writer scales every written value by `output_value_factor(key, model)::Float64` and
# rejects a factor that is not a positive finite number. `_check_value_factor!` and the writer
# share this predicate.
_valid_value_factor(factor::Float64) = isfinite(factor) && factor > 0.0
_valid_value_factor(::Any) = false

function _check_value_factor!(
    failures::Dict{String, String},
    key::OptimizationContainerKey,
    factor,
)
    if !_valid_value_factor(factor)
        failures[encode_key_as_string(key)] = _invalid_value_factor_message(factor)
    end
    return
end

_invalid_value_factor_message(factor::Float64) = "output_value_factor is $factor."
_invalid_value_factor_message(factor) =
    "output_value_factor is $factor, of type $(typeof(factor)), expected a Float64."

_check_dual_scaling!(::Dict{String, String}, ::OptimizationContainerKey, ::Any) = nothing

function _check_dual_scaling!(failures::Dict{String, String}, key::ConstraintKey, model)
    try
        dual_scales_with_resolution(key, model)::Bool
    catch e
        e isa ArgumentError || rethrow()
        failures[encode_key_as_string(key)] = e.msg
    end
    return
end

# Return `(key, index)` for each key of `keys` that writes a dataset, has a component axis,
# and whose `output_index` fits its array in `container`, and why `output_index` fails for
# each other such key. A key of `missing_meanings` is left to that report: a domain
# `output_index` may read the same meta that its `output_key_meaning` rejects.
function _key_indices(
    keys,
    model,
    model_label::String,
    container::OptimizationContainer,
    missing_meanings::Dict{String, String},
)
    indexed = Tuple{OptimizationContainerKey, OutputIndex}[]
    failures = Dict{String, String}()
    for key in keys
        writes_output_dataset(key) || continue
        name = encode_key_as_string(key)
        haskey(missing_meanings, name) && continue
        array = _container_array(container, key)
        is_componentless(key, array) && continue
        index = try
            output_index(model, key)
        catch e
            (e isa ArgumentError || e isa KeyError) || rethrow()
            failures[name] = _failure_text(e)
            continue
        end
        count = _index_dims(array)
        if index_fits(index, count)
            push!(indexed, (key, index))
        else
            failures[name] = index_mismatch_message(model_label, key, index, count)
        end
    end
    return (indexed, failures)
end

# The store sizes the time axis of a dual array as the model's time steps and copies the solved
# duals into it by position, so the axis at the declared time position of a dual key must be
# the time steps. A key of another family, or a sparse array, has no such axis to check.
function _time_axis_failures(
    indexed::Vector{Tuple{OptimizationContainerKey, OutputIndex}},
    container::OptimizationContainer,
)
    failures = Dict{String, String}()
    time_steps = get_time_steps(container)
    for (key, index) in indexed
        _check_time_axis!(
            failures,
            key,
            _container_array(container, key),
            index,
            time_steps,
        )
    end
    return failures
end

_check_time_axis!(
    ::Dict{String, String},
    ::OptimizationContainerKey,
    ::Any,
    ::OutputIndex,
    ::Any,
) =
    nothing

function _check_time_axis!(
    failures::Dict{String, String},
    key::ConstraintKey,
    array::DenseAxisArray,
    index::OutputIndex,
    time_steps,
)
    axis = axes(array, index.time)
    if collect(axis) != collect(time_steps)
        failures[encode_key_as_string(key)] =
            "time is declared at position $(index.time), whose axis is " *
            "$(_axis_summary(axis)); the model has $(length(time_steps)) time steps."
    end
    return
end

_failure_text(e::ArgumentError) = e.msg
_failure_text(e::KeyError) = sprint(showerror, e)

_container_array(container::OptimizationContainer, key::OptimizationContainerKey) =
    _array_of(getfield(container, get_store_container_type(key))[key])
# The multiplier array labels its rows by component, as the store does; the parameter array
# of a time-series parameter labels them by time-series hash.
_array_of(c::ParameterContainer) = get_multiplier_array(c)
_array_of(array) = array

# Only a dataset of two or more component or aggregate axes, of fill cells, or of a label
# axis can hold rows that the writer cannot leave out, and only datasets of one entry type
# share rows, so the check plans only the datasets of those entry types.
function _position_failures(
    indexed::Vector{Tuple{OptimizationContainerKey, OutputIndex}},
    model,
    model_label::String,
    container::OptimizationContainer,
    missing_meanings::Dict{String, String},
)
    failures = Dict{String, String}()
    candidates = PlannedKey[]
    for (key, index) in indexed
        array = _container_array(container, key)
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

# Split the array as the writer does, so the check reports the writer's failures.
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

_step_count(array::DenseAxisArray, index::OutputIndex) = length(axes(array, index.time))

_step_count(array::SparseAxisArray, index::OutputIndex) =
    length(unique(k[index.time] for k in keys(array.data)))

_index_dims(array::DenseAxisArray) = ndims(array)
_index_dims(::SparseAxisArray{T, N}) where {T, N} = N

function _throw_output_failures(
    model_label::String,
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
    throw(ArgumentError("Model $model_label:\n" * join(sections, "\n")))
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
output_unit_system(::Type{HeatCostExpression}) = IS.NU
quantity_kind(::Type{HeatCostExpression}) = "Money"
natural_units(::Type{HeatCostExpression}) = "USD"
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

# Value factors: every IOM key type stores values in the unit of its label.

output_value_factor(::Type{ActivePowerInVariable}) = 1.0
output_value_factor(::Type{ActivePowerOutVariable}) = 1.0
output_value_factor(::Type{ActivePowerVariable}) = 1.0
output_value_factor(::Type{PowerAboveMinimumVariable}) = 1.0
output_value_factor(::Type{RateofChangeConstraintSlackDown}) = 1.0
output_value_factor(::Type{RateofChangeConstraintSlackUp}) = 1.0
output_value_factor(::Type{DCVoltage}) = 1.0
output_value_factor(::Type{BilinearProductVariable}) = 1.0
output_value_factor(::Type{EpigraphVariable}) = 1.0
output_value_factor(::Type{ManualSOS2BinaryVariable}) = 1.0
output_value_factor(::Type{NMDTBinaryContinuousProductVariable}) = 1.0
output_value_factor(::Type{NMDTBinaryVariable}) = 1.0
output_value_factor(::Type{NMDTResidualProductVariable}) = 1.0
output_value_factor(::Type{NMDTResidualVariable}) = 1.0
output_value_factor(::Type{OnVariable}) = 1.0
output_value_factor(::Type{PiecewiseMcCormickBinary}) = 1.0
output_value_factor(::Type{PiecewiseMcCormickDisaggregated}) = 1.0
output_value_factor(::Type{QuadraticVariable}) = 1.0
output_value_factor(::Type{ReservationVariable}) = 1.0
output_value_factor(::Type{SawtoothAuxVariable}) = 1.0
output_value_factor(::Type{SawtoothBinaryVariable}) = 1.0
output_value_factor(::Type{SawtoothTightenedVariable}) = 1.0
output_value_factor(::Type{StartVariable}) = 1.0
output_value_factor(::Type{StopVariable}) = 1.0
output_value_factor(::Type{ActivePowerInTimeSeriesParameter}) = 1.0
output_value_factor(::Type{ActivePowerOutTimeSeriesParameter}) = 1.0
output_value_factor(::Type{ActivePowerTimeSeriesParameter}) = 1.0
output_value_factor(::Type{<:AbstractPiecewiseLinearBreakpointParameter}) = 1.0
output_value_factor(::Type{RequirementTimeSeriesParameter}) = 1.0
output_value_factor(::Type{ReactivePowerTimeSeriesParameter}) = 1.0
output_value_factor(::Type{FixValueParameter}) = 1.0
output_value_factor(::Type{OnStatusParameter}) = 1.0
output_value_factor(::Type{<:AbstractCostAtMinParameter}) = 1.0
output_value_factor(::Type{FuelCostParameter}) = 1.0
output_value_factor(::Type{ShutdownCostParameter}) = 1.0
output_value_factor(::Type{<:AbstractPiecewiseLinearSlopeParameter}) = 1.0
output_value_factor(::Type{ActivePowerBalance}) = 1.0
output_value_factor(::Type{PostContingencyBranchFlow}) = 1.0
output_value_factor(::Type{RawACE}) = 1.0
output_value_factor(::Type{ReactivePowerBalance}) = 1.0
output_value_factor(::Type{DCCurrentBalance}) = 1.0
output_value_factor(::Type{CurtailmentCostExpression}) = 1.0
output_value_factor(::Type{FixedCostExpression}) = 1.0
output_value_factor(::Type{FuelCostExpression}) = 1.0
output_value_factor(::Type{HeatCostExpression}) = 1.0
output_value_factor(::Type{ProductionCostExpression}) = 1.0
output_value_factor(::Type{ShutDownCostExpression}) = 1.0
output_value_factor(::Type{StartUpCostExpression}) = 1.0
output_value_factor(::Type{VOMCostExpression}) = 1.0

# The outputs artifact skips a key when this is false. SiennaSchemas has no fuel or heat
# quantity kind.
writes_output_dataset(::Type{T}) where {T} = should_write_resulting_value(T)
writes_output_dataset(::Type{FuelConsumptionExpression}) = false
writes_output_dataset(::Type{HeatConsumptionExpression}) = false
writes_output_dataset(::Type{<:ApproximationVariableType}) = false
writes_output_dataset(::Type{ManualSOS2BinaryVariable}) = false
writes_output_dataset(key::OptimizationContainerKey) =
    writes_output_dataset(get_entry_type(key))
