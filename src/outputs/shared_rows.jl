"A dataset written so far, and the dimension of each of its axes in its values."
struct WrittenDataset
    dataset::KeyDataset
    dims::Vector{Int}
end

_written_key(written::WrittenDataset) = written.dataset.source.key
_written_name(written::WrittenDataset) = IS.get_name(written.dataset.dataset)

"A dataset that `check_output_traits` plans: its key and its name."
struct CheckedDataset
    key::OptimizationContainerKey
    name::String
end

_written_key(dataset::CheckedDataset) = dataset.key
_written_name(dataset::CheckedDataset) = dataset.name

"""
The datasets so far that share an entry type, qualifiers, and axis signature, with label
axes named by their label positions: for each one, what the caller keeps of it, the cells
of its axes that its key has values at (see `_held_cells`), and, for each of its axes, the
place of each row key (see `_row_key`). No two of their grids share a tuple of component and
aggregate rows.
"""
struct SharedRowGroup{W}
    written::Vector{W}
    held::Vector{BitArray}
    rows::Vector{Vector{Dict}}
end

SharedRowGroup{W}() where {W} = SharedRowGroup{W}(W[], BitArray[], Vector{Vector{Dict}}())

function _record_rows!(
    group::SharedRowGroup{W},
    written::W,
    axes::Vector{PlannedAxis},
    held::BitArray,
) where {W}
    push!(group.written, written)
    push!(group.held, held)
    push!(
        group.rows,
        Dict[Dict(_row_key(axis, k) => k for k in 1:_row_count(axis)) for axis in axes],
    )
    return
end

"""
The cells of a later dataset that the grid of the dataset `written` of a group also has: for
each axis, the rows or labels of the later dataset that `written` has, and the same rows or
labels in `written`. The cells are every combination of those rows and labels.
"""
struct SharedTuples
    written::Int
    rows::Vector{Vector{Int}}
    held::Vector{Vector{Int}}
end

# A row of the later dataset is left out when the datasets of `group` hold each of its
# cells where `key` has a value. A cell is a tuple of component and aggregate rows and one
# label per label axis, matched by label text. A grid of `group` with a cell where `key`
# has a value and its own key has none (`_check_fill_cells`), or with a tuple whose rows
# are all kept (`_check_left_out`), throws.
function _leave_out_shared_rows(
    group::SharedRowGroup,
    axes::Vector{PlannedAxis},
    held::BitArray,
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    entity_at = findall(_is_entity_axis, axes)
    shared = SharedTuples[]
    for w in eachindex(group.written)
        tuples = _shared_tuples(w, group.rows[w], axes)
        if all(d -> !isempty(tuples.rows[d]), entity_at)
            push!(shared, tuples)
        end
    end
    if isempty(shared)
        return ([collect(1:_row_count(axes[d])) for d in entity_at], shared)
    end
    covered = falses(size(held))
    for tuples in shared
        _check_fill_cells(group, tuples, axes, held, model_label, key, dataset_name)
        covered[tuples.rows...] .|= group.held[tuples.written][tuples.held...]
    end
    uncovered = held .& .!covered
    kept = [_rows_with_cells(uncovered, d) for d in entity_at]
    for tuples in shared
        _check_left_out(
            group, tuples, axes, uncovered, entity_at, kept, model_label, key, dataset_name,
        )
    end
    return (kept, shared)
end

_in_tuples(c::CartesianIndex, entity_at::Vector{Int}, rows::Vector{Vector{Int}}) =
    all(p -> c[entity_at[p]] in rows[p], eachindex(entity_at))

_rows_with_cells(cells::BitArray, d::Int) =
    findall(r -> any(selectdim(cells, d, r)), 1:size(cells, d))

# The later dataset keeps every row of a tuple that an earlier dataset holds, so both
# would write its cells.
function _check_left_out(
    group::SharedRowGroup,
    tuples::SharedTuples,
    axes::Vector{PlannedAxis},
    uncovered::BitArray,
    entity_at::Vector{Int},
    kept::Vector{Vector{Int}},
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    remaining = [intersect(tuples.rows[d], kept[p]) for (p, d) in enumerate(entity_at)]
    if any(isempty, remaining)
        return
    end
    cells = CartesianIndices(uncovered)
    at = findfirst(c -> uncovered[c] && _in_tuples(c, entity_at, remaining), cells)
    if isnothing(at)
        tuple_rows = Int[first(r) for r in remaining]
        (d, row) = (first(entity_at), first(tuple_rows))
        # `row` is kept, so it has a cell in `uncovered`.
        at = findfirst(c -> uncovered[c] && c[d] == row, cells)::CartesianIndex
    else
        tuple_rows = Int[at[d] for d in entity_at]
    end
    written = group.written[tuples.written]
    later_key = encode_key_as_string(key)
    throw(
        ArgumentError(
            "Model $model_label: dataset $(_written_name(written)) of key " *
            "$(encode_key_as_string(_written_key(written))) and dataset $dataset_name of " *
            "key $later_key both hold $(_tuple_text(axes[entity_at], tuple_rows)), and " *
            "key $later_key has a value at $(_cell_text(axes, collect(Tuple(at)))), " *
            "which no earlier key holds. The outputs file leaves out a row of the later " *
            "key only when the earlier keys hold each cell of the row where the later key " *
            "has a value.",
        ),
    )
end

# The later dataset can neither leave out its value at a cell where the earlier key has
# none nor write a row that the earlier dataset holds.
function _check_fill_cells(
    group::SharedRowGroup,
    tuples::SharedTuples,
    axes::Vector{PlannedAxis},
    held::BitArray,
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    earlier_held = group.held[tuples.written]
    if all(earlier_held)
        return
    end
    unwritable = held[tuples.rows...] .& .!earlier_held[tuples.held...]
    if !any(unwritable)
        return
    end
    at = findfirst(unwritable)::CartesianIndex
    text = _tuple_text(axes, Int[tuples.rows[d][at[d]] for d in eachindex(axes)])
    written = group.written[tuples.written]
    throw(
        ArgumentError(
            "Model $model_label: dataset $dataset_name of key " *
            "$(encode_key_as_string(key)) holds $text, which the grid of dataset " *
            "$(_written_name(written)) of key " *
            "$(encode_key_as_string(_written_key(written))) covers without a row there. " *
            "The outputs file can neither leave out the value nor write in dataset " *
            "$dataset_name a row that an earlier dataset holds.",
        ),
    )
end

function _shared_tuples(w::Int, places::Vector{Dict}, axes::Vector{PlannedAxis})
    rows = [Int[] for _ in axes]
    held = [Int[] for _ in axes]
    for (d, axis) in enumerate(axes)
        for k in 1:_row_count(axis)
            row = _row_key(axis, k)
            if haskey(places[d], row)
                push!(rows[d], k)
                push!(held[d], places[d][row])
            end
        end
    end
    return SharedTuples(w, rows, held)
end

function _tuple_text(axes::Vector{PlannedAxis}, rows::Vector{Int})
    return _tuple_text(String[_row_text(axis, k) for (axis, k) in zip(axes, rows)])
end

function _tuple_text(parts::Vector{String})
    if isone(length(parts))
        return "the row $(only(parts))"
    end
    return "the tuple [$(join(parts, "; "))]"
end

_cell_text(axes::Vector{PlannedAxis}, rows::Vector{Int}) =
    "the cell [$(join(String[_row_text(axis, k) for (axis, k) in zip(axes, rows)], "; "))]"

# The rows of a dataset that `_leave_out_shared_rows` keeps: `keep` is false when an entity
# axis keeps none, `at` are the axes that lose rows, `rows` the rows they keep, and `axes` and
# `held` what remains. A `held_only` label axis keeps the labels with a held cell in the kept
# rows; another label axis keeps every label. No axis loses rows unless a component or
# aggregate axis does.
function _kept_rows(
    group::SharedRowGroup,
    axes::Vector{PlannedAxis},
    held::BitArray,
    model_label::String,
    key::OptimizationContainerKey,
    dataset_name::String,
)
    (kept, shared) =
        _leave_out_shared_rows(group, axes, held, model_label, key, dataset_name)
    entity_at = findall(_is_entity_axis, axes)
    lost = findall(p -> length(kept[p]) < _row_count(axes[entity_at[p]]), eachindex(kept))
    at = entity_at[lost]
    rows = kept[lost]
    keep = !any(isempty, kept)
    if keep && !isempty(at)
        kept_held = _take_cells(held, at, rows)
        for d in findall(_held_only, axes)
            labels = _rows_with_cells(kept_held, d)
            if length(labels) < _row_count(axes[d])
                push!(at, d)
                push!(rows, labels)
            end
        end
        (axes, held) = _keep_axis_rows(axes, held, at, rows)
    end
    return (; shared, keep, at, rows, axes, held)
end

function _register_dataset!(
    reg::AxisRegistry,
    store::AbstractModelStore,
    model,
    plan::DatasetPlan,
    filters::Vector{String},
)
    names = String[register_planned_axis!(reg, axis, plan.name) for axis in plan.axes]
    dataset = dataset_descriptor(
        plan.source.key,
        model;
        name = plan.name,
        axes = _data_axes_of(reg, store, names, plan.trailing),
        qualifiers = plan.qualifiers,
        filters = filters,
    )
    return KeyDataset(dataset, plan.source, SharedRowCheck[])
end

# Datasets with the same entry type, qualifiers, and axis signature write each cell once.
# A later dataset leaves out the rows that `_leave_out_shared_rows` gives, and each
# earlier dataset whose grid has some of the left-out cells gets a `SharedRowCheck` of
# them. A dataset left with no rows is not added.
function _add_dataset!(
    datasets::Vector{KeyDataset},
    groups::Dict{
        Tuple{String, Dict{String, String}, Vector{String}},
        SharedRowGroup{WrittenDataset},
    },
    reg::AxisRegistry,
    store::AbstractModelStore,
    model,
    plan::DatasetPlan,
    filters::Vector{String},
)
    entity_at = findall(_is_entity_axis, plan.axes)
    if isempty(entity_at)
        push!(datasets, _register_dataset!(reg, store, model, plan, filters))
        return
    end
    signature =
        _data_axes(store, String[_signature_part(a) for a in plan.axes], plan.trailing)
    group = get!(groups, (entry_type_name(plan.source.key), plan.qualifiers, signature)) do
        return SharedRowGroup{WrittenDataset}()
    end
    dims = _value_dims(plan.source)
    IS.@assert_op length(dims) == length(plan.axes)
    kept = _kept_rows(group, plan.axes, plan.held, reg.model, plan.source.key, plan.name)
    for tuples in kept.shared
        written = group.written[tuples.written]
        push!(
            written.dataset.shared,
            SharedRowCheck(
                _take_rows(written.dataset.source, written.dims, tuples.held),
                _take_rows(plan.source, dims, tuples.rows),
                IS.get_name(written.dataset.dataset),
                plan.name,
                [
                    String[_row_text(axis, k) for k in rows] for
                    (axis, rows) in zip(plan.axes, tuples.rows)
                ],
                Int[_slice_dim(plan.source, d) for d in dims],
                _slice_cells(plan.held[tuples.rows...]),
            ),
        )
    end
    if !kept.keep
        return
    end
    plan = DatasetPlan(
        plan.name,
        plan.qualifiers,
        kept.axes,
        kept.held,
        plan.trailing,
        _take_rows(plan.source, dims[kept.at], kept.rows),
    )
    kd = _register_dataset!(reg, store, model, plan, filters)
    push!(datasets, kd)
    _record_rows!(group, WrittenDataset(kd, dims), plan.axes, plan.held)
    return
end

# `_source_values` puts the dimensions except time in reverse order.
_slice_cells(held::BitArray) = permutedims(held, reverse(ntuple(identity, ndims(held))))

function _slice_dim(source::ValueSource, dim::Int)
    others = _value_dims(source)
    return 1 + length(others) - findfirst(==(dim), others)::Int + 1
end

function _check_shared_rows(model::String, store::AbstractModelStore, kd::KeyDataset)
    for check in kd.shared
        kept = store_arrays(store, check.kept.key)
        dropped = store_arrays(store, check.dropped.key)
        for i in eachindex(kept, dropped)
            _check_shared_values(
                model, check, kept[i], dropped[i], _execution_rule(store, i),
            )
        end
    end
    return
end

# NaN is the fill value and a solver value, so two NaN are the same value.
_same_value(a::Real, b::Real) = a == b || (isnan(a) && isnan(b))

# A cell where the later key has no value holds the fill value there and is not compared.
# `held` has the dimensions of the values without time, which comes first.
_differs(a::AbstractArray, b::AbstractArray, held::BitArray, at::CartesianIndex) =
    held[CartesianIndex(Base.tail(Tuple(at)))] && !_same_value(a[at], b[at])

function _check_shared_values(
    model::String,
    check::SharedRowCheck,
    kept::DenseAxisArray,
    dropped::DenseAxisArray,
    execution,
)
    a = _source_values(check.kept, kept)
    b = _source_values(check.dropped, dropped)
    IS.@assert_op size(a) == size(b)
    at = findfirst(c -> _differs(a, b, check.held, c), CartesianIndices(a))
    if isnothing(at)
        return
    end
    throw(
        ArgumentError(
            "Model $model: keys $(encode_key_as_string(check.kept.key)) and " *
            "$(encode_key_as_string(check.dropped.key)) both hold " *
            "$(_tuple_text(String[r[at[d]] for (r, d) in zip(check.rows, check.dims)])), " *
            "which the outputs file writes in dataset $(check.dataset) and leaves out of " *
            "dataset $(check.left_out), but their values differ in execution " *
            "$(_execution(execution, at)): $(a[at]) and $(b[at]).",
        ),
    )
end

"Each value array of a shared-row check is the execution `index`."
struct FixedExecution
    index::Int
end

"The first dimension of each value array of a shared-row check, time, is the execution."
struct TimeRowExecution end

_execution(e::FixedExecution, ::CartesianIndex) = e.index
_execution(::TimeRowExecution, at::CartesianIndex) = at[1]

_execution_rule(::DecisionModelStore, i::Int) = FixedExecution(i)
_execution_rule(::EmulationModelStore, ::Int) = TimeRowExecution()
