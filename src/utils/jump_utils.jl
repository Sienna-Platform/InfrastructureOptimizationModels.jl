const IntegerAxis = Union{Vector{Int}, UnitRange{Int}}

#Given the changes in syntax in ParameterJuMP and the new format to create anonymous parameters
function add_jump_parameter(jump_model::JuMP.Model, val::Number)
    param = JuMP.@variable(jump_model, base_name = "param")
    JuMP.fix(param, val; force = true)
    return param
end

function get_hinted_aff_expr(size::Int)
    expr = JuMP.AffExpr(0.0)
    sizehint!(expr.terms, size)
    return expr
end

"""
Drop the terms of `expr` with a coefficient within `EXPRESSION_ROUNDING_TOL` of zero. Set the
coefficients within that tolerance of 1 or -1 to exactly 1 or -1. Leave the other
coefficients and the constant unchanged. Call it once, after all additions into `expr` are
complete.

The function drops zero coefficients to keep dense matrix rows sparse. Some coefficients are
exactly 1 or -1 by construction, but a matrix inversion can return a value that differs from
1 or -1 by a rounding error, so the function rounds it.

The tolerance is absolute and assumes per-unit coefficients of order 1. A NaN coefficient stays
in `expr`, so JuMP rejects it when it builds a constraint.
"""
function round_to_zero_or_one!(
    expr::JuMP.GenericAffExpr{C, V},
) where {C <: AbstractFloat, V}
    atol = C(EXPRESSION_ROUNDING_TOL)
    terms = expr.terms
    drop = V[]
    for (x, c) in terms
        if abs(c - one(C)) <= atol
            terms[x] = one(C)
        elseif abs(c + one(C)) <= atol
            terms[x] = -one(C)
        elseif abs(c) <= atol
            push!(drop, x)
        end
    end
    for x in drop
        delete!(terms, x)
    end
    return expr
end

function write_data(global_normalization_constant::Float64, save_path::String)
    open(joinpath(save_path, "base_power.json"), "w") do io
        JSON.json(io, global_normalization_constant)
    end
    return
end

function jump_value(input::JuMP.VariableRef)::Float64
    if JuMP.is_fixed(input)
        return JuMP.fix_value(input)
    elseif JuMP.has_values(input.model)
        return JuMP.value(input)
    else
        return NaN
    end
end

function jump_value(input::T)::Float64 where {T <: JuMP.AbstractJuMPScalar}
    return JuMP.value(input)
end

function jump_value(input::JuMP.ConstraintRef)::Float64
    return JuMP.dual(input)
end

function jump_value(input::JumpSupportedLiterals)
    return input
end

# Like jump_value but for certain special cases before optimize! is called
jump_fixed_value(input::Number) = input
jump_fixed_value(input::JuMP.VariableRef) = JuMP.fix_value(input)
jump_fixed_value(input::JuMP.AffExpr) =
    sum([coeff * jump_fixed_value(param) for (coeff, param) in JuMP.linear_terms(input)]) +
    JuMP.constant(input)

function fix_parameter_value(input::JuMP.VariableRef, value::Float64)
    JuMP.fix(input, value; force = true)
    return
end

"""
Convert Vectors, DenseAxisArrays, and SparkAxisArrays to a matrix.

- If the input is a 1d array or DenseAxisArray, the returned matrix will have
  a number of rows equal to the length of the input and one column.
- If the input is a 2d DenseAxisArray, the dimensions are transposed, due to the way we
  store outputs in JuMP.
"""
function to_matrix(vec::Vector)
    data = vec[:]
    return reshape(data, length(data), 1)
end

to_matrix(array::Matrix) = array

function to_matrix(array::DenseAxisArray{T, 1}) where {T}
    data = array.data[:]
    return reshape(data, length(data), 1)
end

function to_matrix(array::DenseAxisArray{T, 2}) where {T}
    return permutedims(array.data)
end

function to_matrix(array::DenseAxisArray)
    error("Converting type = $(typeof(array)) to a matrix is not supported.")
end

# The steps from 1 to the latest step with an entry. A step after the latest entry has no
# trace in the array; callers that know the model's time steps pass them instead.
_sparse_time_steps(array::SparseAxisArray{T, N}) where {T, N} =
    1:maximum(k -> k[N], keys(array.data); init = 0)

# One row per step of `time_steps` and one column per entry of `columns`; a missing
# (column, step) entry is NaN, so each value stays on the row of its own step.
function _to_matrix(
    array::SparseAxisArray{T, N, K},
    columns,
    time_steps::UnitRange{Int},
) where {T, N, K <: NTuple{N, Any}}
    for k in keys(array.data)
        k[N] in time_steps || throw(
            ArgumentError("Entry $k has a time step outside the time steps $time_steps."),
        )
    end
    data = Matrix{Float64}(undef, length(time_steps), length(columns))
    for (ix, col) in enumerate(columns), (row, t) in enumerate(time_steps)
        data[row, ix] = get(array.data, (col..., t), NaN)
    end
    return data
end

function to_matrix(array::SparseAxisArray{T, N, K}) where {T, N, K <: NTuple{N, Any}}
    # Don't use get_column_names_from_axis_array to avoid additional string conversion
    # TODO: I don't understand why we have two mechanisms of creating columns.
    # Why does get_column_names_from_axis_array rely on encode_tuple_to_column?
    columns = sort!(unique!([k[1:(N - 1)] for k in keys(array.data)]))
    return _to_matrix(array, columns, _sparse_time_steps(array))
end

_to_dense_output(array, ::UnitRange{Int}) = array

# The stores and the output readers hold a sparse result as a 2D dense array: one column
# per label `get_column_names_from_axis_array` gives it, which are the labels and order
# `initialize_storage!` allocates, and one row per step of `time_steps`.
function _to_dense_output(
    array::SparseAxisArray{T, N, K},
    time_steps::UnitRange{Int},
) where {T, N, K <: NTuple{N, Any}}
    labels = Vector{String}(only(get_column_names_from_axis_array(array)))
    column_of_label = Dict{String, Tuple}()
    for k in keys(array.data)
        column = k[1:(N - 1)]
        label = encode_tuple_to_column(column)
        existing = get!(column_of_label, label, column)
        if existing != column
            throw(
                ArgumentError(
                    "Entries $existing and $column share the column label \"$label\".",
                ),
            )
        end
    end
    columns = [column_of_label[label] for label in labels]
    matrix = _to_matrix(array, columns, time_steps)
    return DenseAxisArray(permutedims(matrix), labels, time_steps)
end

"""
Return column names from the axes of a JuMP DenseAxisArray or SparseAxisArray.
The columns are returned as a tuple of vector of strings.
1d and 2d arrays will return a tuple of length 1.
3d arrays will return a tuple of length 2.

There are two variants of this function:
  - get_column_names_from_axis_array(array)
  - get_column_names_from_axis_array(::OptimizationContainerKey, array)
  
When the variant with the key is called:
  In cases where the array has one dimension, retrieve the column names from the key.
  In cases where the array has two or more dimensions, retrieve the column names from the
  axes.
"""
# TODO: the docstring describes what the code does.
# The behavior of key vs axes seems suspect to me.
function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 1, <:Tuple{Vector{String}}},
) where {T}
    return (axes(array, 1),)
end

function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 1, <:Tuple{IntegerAxis}},
) where {T}
    # Integer-labelled axes are written as string labels.
    return (string.(axes(array, 1)),)
end

function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 2, <:Tuple{Vector{String}, IntegerAxis}},
) where {T}
    return (axes(array, 1),)
end

function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 2, <:Tuple{IntegerAxis, IntegerAxis}},
) where {T}
    return (string.(axes(array, 1)),)
end

function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 3, <:Tuple{Vector{String}, Vector{String}, IntegerAxis}},
) where {T}
    return (axes(array, 1), axes(array, 2))
end

function get_column_names_from_axis_array(
    array::DenseAxisArray{T, 3, <:Tuple{Vector{String}, IntegerAxis, IntegerAxis}},
) where {T}
    return (axes(array, 1), string.(axes(array, 2)))
end

function get_column_names_from_axis_array(
    key::OptimizationContainerKey,
    ::DenseAxisArray{T, 1},
) where {T}
    return get_column_names_from_key(key)
end

function get_column_names_from_axis_array(::OptimizationContainerKey, array::DenseAxisArray)
    return get_column_names_from_axis_array(array)
end

function get_column_names_from_axis_array(
    ::OptimizationContainerKey,
    array::SparseAxisArray,
)
    return get_column_names_from_axis_array(array)
end

function get_column_names_from_axis_array(
    array::SparseAxisArray{T, N, K},
) where {T, N, K <: NTuple{N, Any}}
    return (
        sort!(
            collect(Set(encode_tuple_to_column(k[1:(N - 1)]) for k in keys(array.data))),
        ),
    )
end

"""
Return the column names from a key as a tuple of vector of strings.
Only useful for 1d DenseAxisArrays.
"""
function get_column_names_from_key(key::OptimizationContainerKey)
    return ([encode_key_as_string(key)],)
end

function encode_tuple_to_column(val::NTuple{N, <:AbstractString}) where {N}
    return join(val, PSI_NAME_DELIMITER)
end

# Generic fallback for mixed-type keys of any arity (e.g. the 4-tuple sparse
# constraint containers).
function encode_tuple_to_column(val::Tuple)
    return join(string.(val), PSI_NAME_DELIMITER)
end

"""
Create a DataFrame from a JuMP DenseAxisArray or SparseAxisArray.

# Arguments

  - `array`: JuMP DenseAxisArray or SparseAxisArray to convert
  - `key::OptimizationContainerKey`:
"""
function to_dataframe(
    array::DenseAxisArray{T, 2},
    key::OptimizationContainerKey,
) where {T <: JumpSupportedLiterals}
    return DataFrame(to_matrix(array), get_column_names_from_axis_array(key, array)[1])
end

function to_dataframe(
    array::DenseAxisArray{T, 2, <:Tuple{Vector{String}, UnitRange{Int}}},
) where {T <: JumpSupportedLiterals}
    return DataFrame(to_matrix(array), get_column_names_from_axis_array(array)[1])
end

function to_dataframe(
    array::DenseAxisArray{T, 1},
    key::OptimizationContainerKey,
) where {T <: JumpSupportedLiterals}
    cols = get_column_names_from_axis_array(key, array)[1]
    if length(cols) != 1
        error("Expected a single column, got $(length(cols))")
    end
    return DataFrame(Symbol(cols[1]) => array.data)
end

function to_dataframe(
    array::SparseAxisArray{T, N, K},
    key::OptimizationContainerKey,
) where {T, N, K <: NTuple{N, Any}}
    # Order raw tuples once for both matrix columns and labels; sorting encoded strings
    # separately diverges for mixed-type keys (`("a",2)<("a",10)` but `"a__10"<"a__2"`).
    tuple_columns = sort!(unique!([k[1:(N - 1)] for k in keys(array.data)]))
    return DataFrame(
        _to_matrix(array, tuple_columns, _sparse_time_steps(array)),
        encode_tuple_to_column.(tuple_columns),
    )
end

"""
Convert a DenseAxisArray containing components to a outputs DataFrame consumable by users.

# Arguments
- `array: DenseAxisArray`: JuMP DenseAxisArray to convert
- `timestamps`: Iterable of timestamps for each component or nothing if time is not known.
  The resulting DataFrame will have the column "DateTime" if timestamps is not nothing.
  Otherwise, it will have the column "time_index", representing the index of the time
  dimension.
- `::Val{TableFormat.Value}`: Format of the table to create.
  If it is TableFormat.LONG, the DataFrame will have the column "name", and, if
  the data has three dimensions, "name2."
  If it is TableFormat.WIDE, the DataFrame will have columns for each component. Wide
  format does not support arrays with more than two dimensions.
"""
function to_outputs_dataframe(array::DenseAxisArray, timestamps)
    return to_outputs_dataframe(array, timestamps, Val(TableFormat.LONG))
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 1, <:Tuple{Vector{String}}},
    timestamps,
    ::Val{TableFormat.LONG},
)
    return DataFrames.DataFrame(
        :DateTime => fill(only(timestamps), length(array)),
        :name => axes(array, 1),
        :value => array.data,
    )
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 1, <:Tuple{Vector{String}}},
    ::Nothing,
    ::Val{TableFormat.LONG},
)
    return DataFrames.DataFrame(
        :time_index => fill(1, length(array)),
        :name => axes(array, 1),
        :value => array.data,
    )
end

# Time-only (1-D) variables — e.g. `ReserveRequirementSlack` — are indexed by the
# time axis alone. The name column is a constant placeholder so the frame layout
# matches the name-indexed variants.
function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 1, <:Tuple{IntegerAxis}},
    timestamps,
    ::Val{TableFormat.LONG},
)
    if length(timestamps) != length(array)
        error(
            "The number of timestamps must match the number of rows. " *
            "timestamps = $(length(timestamps)) " *
            "num_rows = $(length(array))",
        )
    end
    return DataFrames.DataFrame(
        :DateTime => _collect_timestamps(timestamps),
        :name => fill("Result", length(array)),
        :value => array.data,
    )
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 1, <:Tuple{IntegerAxis}},
    ::Nothing,
    ::Val{TableFormat.LONG},
)
    return DataFrames.DataFrame(
        :time_index => collect(axes(array, 1)),
        :name => fill("Result", length(array)),
        :value => array.data,
    )
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 2, <:Tuple{Vector{String}, IntegerAxis}},
    timestamps,
    ::Val{TableFormat.LONG},
)
    num_timestamps = size(array, 2)
    if length(timestamps) != num_timestamps
        error(
            "The number of timestamps must match the number of rows per component. " *
            "timestamps = $(length(timestamps)) " *
            "num_timestamps = $num_timestamps",
        )
    end
    num_rows = length(array.data)
    timestamps_arr = _collect_timestamps(timestamps)
    time_col = Vector{Dates.DateTime}(undef, num_rows)
    name_col = Vector{String}(undef, num_rows)

    row_index = 1
    for name in axes(array, 1)
        # Index timestamps positionally — the time axis may be e.g. `0:23` or `2:25`,
        # so the axis value is not a valid index into `timestamps_arr`.
        for (j, _) in enumerate(axes(array, 2))
            time_col[row_index] = timestamps_arr[j]
            name_col[row_index] = name
            row_index += 1
        end
    end

    return DataFrame(
        :DateTime => time_col,
        :name => name_col,
        :value => reshape(permutedims(array.data), num_rows),
    )
end

_collect_timestamps(timestamps::Vector{Dates.DateTime}) = timestamps
_collect_timestamps(timestamps) = collect(timestamps)

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 2, <:Tuple{Vector{String}, IntegerAxis}},
    ::Nothing,
    ::Val{TableFormat.LONG},
)
    num_rows = length(array.data)
    time_col = Vector{Int}(undef, num_rows)
    name_col = Vector{String}(undef, num_rows)

    row_index = 1
    for name in axes(array, 1)
        for time_index in axes(array, 2)
            time_col[row_index] = time_index
            name_col[row_index] = name
            row_index += 1
        end
    end

    return DataFrame(
        :time_index => time_col,
        :name => name_col,
        :value => reshape(permutedims(array.data), num_rows),
    )
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 2, <:Tuple{Vector{String}, IntegerAxis}},
    timestamps,
    ::Val{TableFormat.WIDE},
)
    df = DataFrame(to_matrix(array), axes(array, 1))
    DataFrames.insertcols!(df, 1, :DateTime => timestamps)
    return df
end

function to_outputs_dataframe(
    array::DenseAxisArray{Float64, 2, <:Tuple{Vector{String}, IntegerAxis}},
    ::Nothing,
    ::Val{TableFormat.WIDE},
)
    df = DataFrame(to_matrix(array), axes(array, 1))
    DataFrames.insertcols!(df, 1, :time_index => axes(array, 2))
    return df
end

function to_outputs_dataframe(
    array::DenseAxisArray{
        Float64,
        3,
        <:Tuple{Vector{String}, T, UnitRange{Int}},
    },
    timestamps,
    ::Val{TableFormat.LONG},
) where {T <: Union{Vector{String}, UnitRange{Int}}}
    num_timestamps = size(array, 3)
    if length(timestamps) != num_timestamps
        error(
            "The number of timestamps must match the number of rows per component. " *
            "timestamps = $(length(timestamps)) " *
            "num_timestamps = $num_timestamps",
        )
    end
    num_rows = length(array.data)
    timestamps_arr = _collect_timestamps(timestamps)
    time_col = Vector{Dates.DateTime}(undef, num_rows)
    name_col = Vector{String}(undef, num_rows)
    name2_col = Vector{eltype(T)}(undef, num_rows)
    vals = Vector{Float64}(undef, num_rows)

    row_index = 1
    for (i, name) in enumerate(axes(array, 1))
        for (k, name2) in enumerate(axes(array, 2))
            # Index timestamps and data positionally; axes need not start at 1.
            for (j, _) in enumerate(axes(array, 3))
                time_col[row_index] = timestamps_arr[j]
                name_col[row_index] = name
                name2_col[row_index] = name2
                vals[row_index] = array.data[i, k, j]
                row_index += 1
            end
        end
    end

    return DataFrame(
        :DateTime => time_col,
        :name => name_col,
        :name2 => name2_col,
        :value => vals,
    )
end

function to_outputs_dataframe(
    array::DenseAxisArray{
        Float64,
        3,
        <:Tuple{Vector{String}, T, UnitRange{Int}},
    },
    ::Nothing,
    ::Val{TableFormat.LONG},
) where {T <: Union{Vector{String}, UnitRange{Int}}}
    num_rows = length(array.data)
    time_col = Vector{Int}(undef, num_rows)
    name_col = Vector{String}(undef, num_rows)
    name2_col = Vector{eltype(T)}(undef, num_rows)
    vals = Vector{Float64}(undef, num_rows)

    row_index = 1
    for (i, name) in enumerate(axes(array, 1))
        for (k, name2) in enumerate(axes(array, 2))
            for (j, time_index) in enumerate(axes(array, 3))
                time_col[row_index] = time_index
                name_col[row_index] = name
                name2_col[row_index] = name2
                vals[row_index] = array.data[i, k, j]
                row_index += 1
            end
        end
    end

    return DataFrame(
        :time_index => time_col,
        :name => name_col,
        :name2 => name2_col,
        :value => vals,
    )
end

"""
Returns the correct container specification for the selected type of JuMP Model
"""
function container_spec(::Type{T}, axs::Vararg{Any, N}) where {T <: Any, N}
    return DenseAxisArray{T}(undef, axs...)
end

"""
Returns the correct container specification for the selected type of JuMP Model
"""
function container_spec(::Type{Float64}, axs::Vararg{Any, N}) where {N}
    cont = DenseAxisArray{Float64}(undef, axs...)
    fill!(cont.data, NaN)
    return cont
end

"""
Returns the correct container specification for the selected type of JuMP Model
"""
# Empty sparse container; the key tuple type is inferred from the axis types, so
# the axes only have to carry the right element types — callers fill the
# (possibly ragged) populated keys by assignment.
function sparse_container_spec(::Type{T}, axs::Vararg{Any, N}) where {T, N}
    K = eltype(Base.Iterators.product(axs...))
    return SparseAxisArray(Dict{K, T}())
end

function remove_undef!(expression_array::AbstractArray)
    # iteration is deliberately unsupported for CartesianIndex
    # Makes this code a bit hacky to be able to use isassigned with an array of arbitrary size.
    for i in CartesianIndices(expression_array.data)
        if !isassigned(expression_array.data, i.I...)
            expression_array.data[i] = zero(eltype(expression_array))
        end
    end

    return expression_array
end

remove_undef!(expression_array::SparseAxisArray) = expression_array

"""
Run this function only when getting detailed solver stats
"""
function _summary_to_dict!(optimizer_stats::OptimizerStats, jump_model::JuMP.Model)
    # JuMP.solution_summary uses a lot of try-catch so it has a performance hit and should be opt-in
    jump_summary = JuMP.solution_summary(jump_model; verbose = false)
    # Note we don't grab all the fields from the summary because not all can be encoded as Float for HDF store
    for field in _SUMMARY_STATS_FIELDS
        setfield!(optimizer_stats, field, getfield(jump_summary, field))
    end
    return
end

const _SUMMARY_STATS_FIELDS = (
    :has_values, # Bool
    :has_duals, # Bool
    # Candidate solution
    :objective_bound, # Union{Missing,Float64}
    :dual_objective_value, # Union{Missing,Float64}
    # Work counters
    :relative_gap, # Union{Missing,Float64}
    :barrier_iterations, # Union{Missing,Int}
    :simplex_iterations, # Union{Missing,Int}
    :node_count, # Union{Missing,Int}
)

function supports_milp(jump_model::JuMP.Model)
    optimizer_backend = JuMP.backend(jump_model)
    return MOI.supports_constraint(optimizer_backend, MOI.VariableIndex, MOI.ZeroOne)
end

function _probe_solver_time!(jump_model::JuMP.Model)
    try
        solver_solve_time = MOI.get(jump_model, MOI.SolveTimeSec())
        jump_model.ext[:try_supports_solvetime] = (trycatch = false, supports = true)
        return solver_solve_time
    catch
        @debug "SolveTimeSec() property not supported by the Solver"
        jump_model.ext[:try_supports_solvetime] = (trycatch = false, supports = false)
        return NaN
    end
end

function _get_solver_time(jump_model::JuMP.Model)
    try_s =
        get!(jump_model.ext, :try_supports_solvetime, (trycatch = true, supports = true))
    if try_s.trycatch
        return _probe_solver_time!(jump_model)
    elseif try_s.supports
        return MOI.get(jump_model, MOI.SolveTimeSec())
    else
        return NaN
    end
end

function write_optimizer_stats!(optimizer_stats::OptimizerStats, jump_model::JuMP.Model)
    if JuMP.primal_status(jump_model) == MOI.FEASIBLE_POINT::MOI.ResultStatusCode
        optimizer_stats.objective_value = JuMP.objective_value(jump_model)
    else
        optimizer_stats.objective_value = Inf
    end

    optimizer_stats.termination_status = Int(JuMP.termination_status(jump_model))
    optimizer_stats.primal_status = Int(JuMP.primal_status(jump_model))
    optimizer_stats.dual_status = Int(JuMP.dual_status(jump_model))
    optimizer_stats.result_count = JuMP.result_count(jump_model)
    optimizer_stats.solve_time = _get_solver_time(jump_model)
    if optimizer_stats.detailed_stats
        _summary_to_dict!(optimizer_stats, jump_model)
    end
    return
end

function _copy_jump_model_for_export(
    jump_model::JuMP.Model,
    fmt::OptimizationModelExportFormat.Value,
)
    file_format =
        if fmt == OptimizationModelExportFormat.LP
            MOI.FileFormats.FORMAT_LP
        else
            MOI.FileFormats.FORMAT_MOF
        end
    dest = MOPFM(; format = file_format)
    MOI.copy_to(dest, JuMP.backend(jump_model))
    _delete_unbounded_rows!(dest)
    return dest
end

_is_unbounded(set::MOI.LessThan) = set.upper == Inf
_is_unbounded(set::MOI.GreaterThan) = set.lower == -Inf

# A row with an infinite limit has no effect, and the file formats cannot hold it.
function _delete_unbounded_rows!(dest)
    for F in (MOI.ScalarAffineFunction{Float64}, MOI.ScalarQuadraticFunction{Float64}),
        S in (MOI.LessThan{Float64}, MOI.GreaterThan{Float64})

        for index in MOI.get(dest, MOI.ListOfConstraintIndices{F, S}())
            if _is_unbounded(MOI.get(dest, MOI.ConstraintSet(), index))
                MOI.delete(dest, index)
            end
        end
    end
    return
end

_write_export_model(dest, save_path::String) = MOI.write_to_file(dest, save_path)

"""
Exports the JuMP object in MathOptFormat
"""
function serialize_jump_optimization_model(jump_model::JuMP.Model, save_path::String)
    _write_export_model(
        _copy_jump_model_for_export(jump_model, OptimizationModelExportFormat.MOF),
        save_path,
    )
    return
end

function write_lp_file(jump_model::JuMP.Model, save_path::String)
    _write_export_model(
        _copy_jump_model_for_export(jump_model, OptimizationModelExportFormat.LP),
        save_path,
    )
    return
end

# check_conflict_status functions can't be tested on CI because free solvers don't support IIS.
# The element type is matched covariantly (`<:JuMP.ConstraintRef`) so containers whose eltype is
# a concrete `ConstraintRef{...}` parametrization dispatch here too; an invariant `JuMP.ConstraintRef`
# signature silently misses them and raises a MethodError that aborts the whole conflict report.
function check_conflict_status(
    jump_model::JuMP.Model,
    constraint_container::DenseAxisArray{<:JuMP.ConstraintRef},
)
    dims = axes(constraint_container)
    conflict_indices = Vector{Tuple{eltype.(dims)...}}()
    for index in Iterators.product(dims...)
        if isassigned(constraint_container, index...) &&
           MOI.get(
            jump_model,
            MOI.ConstraintConflictStatus(),
            constraint_container[index...],
        ) != MOI.NOT_IN_CONFLICT
            push!(conflict_indices, index)
        end
    end
    return conflict_indices
end

# Sparse constraint containers have eltype `Union{Nothing, ConstraintRef}`; dispatch on the
# bare `SparseAxisArray` and skip `nothing` entries (a typed signature would never match).
function check_conflict_status(
    jump_model::JuMP.Model,
    constraint_container::SparseAxisArray,
)
    conflict_indices = Vector{eltype(keys(constraint_container.data))}()
    for (index, constraint) in pairs(constraint_container.data)
        constraint === nothing && continue
        if MOI.get(jump_model, MOI.ConstraintConflictStatus(), constraint) !=
           MOI.NOT_IN_CONFLICT
            push!(conflict_indices, index)
        end
    end
    return conflict_indices
end

const _InequalitySet = Union{MOI.LessThan{Float64}, MOI.GreaterThan{Float64}}

"""
    add_bound_constraint!(model, expression, set_type, bound, terms...)

Add the row `expression + sum(c * v for (v, c) in terms)` in `set_type(bound)`, and return
its `ConstraintRef`. The row is equal to the row of `JuMP.@constraint`: the constant of
`expression` moves into the set, and the variables of an `AffExpr` `bound` move into the
row. `set_type` is `MOI.LessThan{Float64}` or `MOI.GreaterThan{Float64}`.

A later change of `expression` does not change the row. With a number `bound` and without
`terms`, the function does not copy the terms of an `AffExpr`: use it for a long expression
that has more than one row. An infinite `bound` gives a row with an infinite set.
"""
function add_bound_constraint!(
    model::JuMP.Model,
    expression::JuMP.AffExpr,
    ::Type{S},
    bound::Real,
) where {S <: _InequalitySet}
    # `JuMP.add_constraint` copies the terms into the model, thus the row can share them.
    row = JuMP.AffExpr(0.0, expression.terms)
    return _add_row!(model, row, S, bound - JuMP.constant(expression))
end

function add_bound_constraint!(
    model::JuMP.Model,
    expression::Union{JuMP.AffExpr, JuMP.VariableRef},
    ::Type{S},
    bound::Union{Real, JuMP.AffExpr},
    terms::Vararg{Pair{JuMP.VariableRef, Float64}, N},
) where {S <: _InequalitySet, N}
    row, constant = _split_constant(expression)
    for (variable, coefficient) in terms
        JuMP.add_to_expression!(row, coefficient, variable)
    end
    return _add_row!(model, row, S, _move_bound!(row, bound) - constant)
end

# A copy of the terms of `expression`, and its constant.
_split_constant(expression::JuMP.AffExpr) =
    (JuMP.AffExpr(0.0, copy(expression.terms)), JuMP.constant(expression))
_split_constant(variable::JuMP.VariableRef) = (JuMP.AffExpr(0.0, variable => 1.0), 0.0)

# Move the variables of `bound` into `row`, and return the number that stays in the set.
_move_bound!(::JuMP.AffExpr, bound::Real) = bound
function _move_bound!(row::JuMP.AffExpr, bound::JuMP.AffExpr)
    for (variable, coefficient) in bound.terms
        JuMP.add_to_expression!(row, -coefficient, variable)
    end
    return JuMP.constant(bound)
end

function _add_row!(model::JuMP.Model, row::JuMP.AffExpr, ::Type{S}, value) where {S}
    isnan(value) && error("The bound of a $S row is NaN. The row terms are $row.")
    return JuMP.add_constraint(model, JuMP.ScalarConstraint(row, S(value)))
end
