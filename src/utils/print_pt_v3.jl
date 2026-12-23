# The predefined HTML table format recipe was removed in PrettyTables v3.
# This CSS recipe mirrors PT v2 for simple HTML tables.
const tf_html_simple = PrettyTables.HtmlTableFormat(;
    css = """
    table, td, th {
        border-collapse: collapse;
        font-family: sans-serif;
    }

    td, th {
        border-bottom: 0;
        padding: 4px
    }

    tr:nth-child(odd) {
        background: #eee;
    }

    tr:nth-child(even) {
        background: #fff;
    }

    tr.header {
        background: #fff !important;
        font-weight: bold;
    }

    tr.subheader {
        background: #fff !important;
        color: dimgray;
    }

    tr.headerLastRow {
        border-bottom: 2px solid black;
    }

    th.rowNumber, td.rowNumber {
        text-align: right;
    }
    """,
)

function Base.show(io::IO, container::OptimizationContainer)
    show(io, get_jump_model(container))
end

function Base.show(io::IO, ::MIME"text/plain", input::AbstractNetworkModel)
    _show_method(io, input, :auto)
end

function Base.show(io::IO, ::MIME"text/html", input::AbstractNetworkModel)
    # The tf_html_simple format was eliminated from PrettyTables and it was added to PowerSystems
    _show_method(io, input, :html; stand_alone = false, table_format = tf_html_simple)
end

function _show_method(
    io::IO,
    network_model::AbstractNetworkModel,
    backend::Symbol;
    kwargs...,
)
    table = [
        "Network Formulation" string(get_network_formulation(network_model))
        "Duals" join(string.(get_duals(network_model)), " ")
    ]

    PrettyTables.pretty_table(
        io,
        table;
        backend = backend,
        column_labels = ["Field", "Value"],
        title = "Network Model",
        alignment = :l,
        kwargs...,
    )
    return
end

function Base.show(io::IO, ::MIME"text/plain", input::AbstractOptimizationModel)
    _show_method(io, input, :auto)
end

function Base.show(io::IO, ::MIME"text/html", input::AbstractOptimizationModel)
    # The tf_html_simple format was eliminated from PrettyTables and it was added to PowerSystems
    _show_method(io, input, :html; stand_alone = false, table_format = tf_html_simple)
end

function _show_method(io::IO, model::AbstractOptimizationModel, backend::Symbol; kwargs...)
    _show_method(io, model.template, backend; kwargs...)
end

function Base.show(io::IO, ::MIME"text/plain", input::OptimizationProblemOutputs)
    _show_method(io, input, :auto)
end

function Base.show(io::IO, ::MIME"text/html", input::OptimizationProblemOutputs)
    # The tf_html_simple format was eliminated from PrettyTables and it was added to PowerSystems
    _show_method(io, input, :html; stand_alone = false, table_format = tf_html_simple)
end

function _show_method(
    io::IO,
    outputs::T,
    backend::Symbol;
    kwargs...,
) where {T <: OptimizationProblemOutputs}
    timestamps = get_timestamps(outputs)

    # `get_resolution` returns `nothing` when there is a single timestamp (no
    # interval to diff), so guard against `Dates.Minute(nothing)`.
    resolution = get_resolution(outputs)
    resolution_str =
        isnothing(resolution) ? "N/A (single period)" :
        string(Dates.Minute(resolution))

    if backend == :html
        println(io, "<p> Start: $(first(timestamps))</p>")
        println(io, "<p> End: $(last(timestamps))</p>")
        println(io, "<p> Resolution: $(resolution_str)</p>")
    else
        println(io, "Start: $(first(timestamps))")
        println(io, "End: $(last(timestamps))")
        println(io, "Resolution: $(resolution_str)")
    end

    values = Dict{String, Vector{String}}(
        "Variables" => list_variable_names(outputs),
        "Auxiliary variables" => list_aux_variable_names(outputs),
        "Duals" => list_dual_names(outputs),
        "Expressions" => list_expression_names(outputs),
        "Parameters" => list_parameter_names(outputs),
    )

    if hasfield(T, :problem)
        name = outputs.problem
    else
        name = "InfrastructureOptimizationModels"
    end

    for (k, val) in values
        if !isempty(val)
            println(io)
            PrettyTables.pretty_table(
                io,
                val;
                show_column_labels = false,
                backend = backend,
                title = "$name Problem $k Outputs",
                alignment = :l,
                kwargs...,
            )
        end
    end
end

function Base.show(io::IO, ::MIME"text/plain", bounds::ConstraintBounds)
    println(io, "ConstraintBounds:")
    println(io, "Constraint Coefficient")
    show(io, MIME"text/plain"(), bounds.coefficient)
    println(io, "Constraint RHS")
    show(io, MIME"text/plain"(), bounds.rhs)
end

function Base.show(io::IO, ::MIME"text/plain", bounds::VariableBounds)
    println(io, "VariableBounds:")
    show(io, MIME"text/plain"(), bounds.bounds)
end

function Base.show(io::IO, ::MIME"text/plain", bounds::NumericalBounds)
    println(io, rpad("  Minimum", 20), "Maximum")
    println(io, rpad("  $(bounds.min)", 20), "$(bounds.max)")
end
