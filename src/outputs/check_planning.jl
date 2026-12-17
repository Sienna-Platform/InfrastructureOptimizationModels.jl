"""
A key whose datasets with a component or aggregate axis `check_output_traits` plans: its
index, its number of time steps, what its splits take their labels from (the labels of each
position of a dense entry, or the layout of a sparse entry), and the splits of those
datasets.
"""
struct PlannedKey{S, T}
    key::OptimizationContainerKey
    index::OutputIndex
    steps::Int
    source::S
    splits::Vector{T}
end

function _planned_split_axes(
    reg::AxisRegistry,
    sys,
    entry::PlannedKey,
    meaning::OutputKeyMeaning,
)
    name = encode_key_as_string(entry.key)
    planned = Tuple{String, Vector{PlannedAxis}, BitArray}[]
    for (suffix, positions, rows) in entry.splits
        dataset_name = dataset_name_with_suffix(name, suffix)
        split_plan = _split_axes(
            reg, sys, entry.index, meaning, entry.source, dataset_name, positions, rows,
        )
        _check_distinct_labels(reg.model, entry.key, dataset_name, split_plan.axes)
        push!(planned, (dataset_name, split_plan.axes, split_plan.held))
    end
    return planned
end

# Datasets are grouped by their number of time steps, as the writer groups them, since the
# trailing model axes follow from it.
function _shared_row_failures(
    planned::Vector{PlannedKey},
    model,
    model_label::String,
    missing_meanings::Dict{String, String},
)
    axis_failures = Dict{String, String}()
    shared_failures = Dict{String, String}()
    if isempty(planned)
        return (axis_failures, shared_failures)
    end
    sys = get_system(model)
    reg = AxisRegistry(model_label, IS.OutputAxis[])
    groups = Dict{
        Tuple{String, Dict{String, String}, Vector{String}, Int},
        SharedRowGroup{CheckedDataset},
    }()
    for entry in sort(planned; by = e -> encode_key_as_string(e.key))
        name = encode_key_as_string(entry.key)
        if haskey(missing_meanings, name)
            continue
        end
        meaning = output_key_meaning(model, entry.key)
        datasets = try
            _planned_split_axes(reg, sys, entry, meaning)
        catch e
            e isa ArgumentError || rethrow()
            axis_failures[name] = e.msg
            continue
        end
        for (dataset_name, axes, held) in datasets
            signature = String[_signature_part(axis) for axis in axes]
            group = get!(
                groups,
                (entry_type_name(entry.key), meaning.qualifiers, signature, entry.steps),
            ) do
                return SharedRowGroup{CheckedDataset}()
            end
            kept = try
                first(
                    _leave_out_shared_rows(
                        group, axes, held, model_label, entry.key, dataset_name,
                    ),
                )
            catch e
                e isa ArgumentError || rethrow()
                shared_failures[name] = e.msg
                break
            end
            if !any(isempty, kept)
                entity_at = findall(_is_entity_axis, axes)
                (at, rows) = _rows_to_keep(axes, held, entity_at, kept)
                (kept_axes, kept_held) = _keep_axis_rows(axes, held, at, rows)
                _record_rows!(
                    group, CheckedDataset(entry.key, dataset_name), kept_axes, kept_held,
                )
            end
        end
    end
    return (axis_failures, shared_failures)
end
