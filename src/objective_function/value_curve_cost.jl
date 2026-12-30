#################################################################################
# Value Curve Objective Function: Delta PWL Formulation
#
# Objective function formulations for ValueCurve-based cost curves using the
# delta (block) PWL method. IOM owns the generic pieces:
#   * IS-only PWL predicates (`is_nontrivial_curve`)
#   * The delta PWL driver `add_pwl_cost_term!` for static and time series curves. It
#     reads the offset hooks once for each component.
#   * Abstract extension points (stubs) that downstream packages implement.
#
# Data access, validation and parameter processing for a component type live in the
# downstream packages.
#################################################################################

#################################################################################
# Section 1: IS-only predicates
#################################################################################

"""
Does this cost curve carry data, as opposed to the zero placeholder curve that a
downstream package assigns to an unused side of a cost?
"""
function is_nontrivial_curve(curve::IS.CostCurve{IS.PiecewiseIncrementalCurve})
    lo, hi = IS.get_domain(IS.get_function_data(IS.get_value_curve(curve)))
    return hi > lo
end
# A time series curve is the placeholder side of a one-sided participant when it carries
# the reserved zero association id. The store mints ids from 1, so a real key is never
# zero. Any store-minted key references a real forecast. This is the time series analog
# of the static placeholder check above.
function is_nontrivial_curve(curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve})
    return !iszero(IS.get_association_id(IS.get_time_series_key(curve)))
end

"""
    is_nontrivial_curve(container, component, curve)

Build-context form of the predicate: does this curve carry any quantity? A caller
holding the component and container can resolve a time series curve and test the
quantity it carries, instead of inferring presence from the key alone. Use this
form wherever both are in scope; the one-argument methods above answer from the key.
"""
is_nontrivial_curve(
    ::OptimizationContainer,
    ::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve,
) = is_nontrivial_curve(curve)

# A one-sided participant may store a real but inert series: every step function spans
# zero MW. The key is genuine, so the key-only check above says "present". Resolving the
# window and applying the static method's own `hi > lo` domain test separates an inert
# series from a real one.
function is_nontrivial_curve(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
)
    is_nontrivial_curve(curve) || return false
    found = find_series_by_key(container, [component], [IS.get_time_series_key(curve)])
    isempty(found) && return false
    return _has_nonzero_step(read_model_window!(container, only(found)))
end

"""
    has_nontrivial_window(container, component, curve)

Does this curve carry any quantity in any window of the run? A static curve answers from its
data. A time series curve is read one time for each model.

Throws `IS.ConflictingInputsError` if a static series has no value at or after the first
time that the model reads.
"""
has_nontrivial_window(
    ::OptimizationContainer,
    ::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve,
) = is_nontrivial_curve(curve)

function has_nontrivial_window(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
)
    is_nontrivial_curve(curve) || return false
    key = IS.get_time_series_key(curve)
    answers = get_time_series_reader_cache(container).nontrivial_curves
    return get!(answers, IS.get_association_id(key)) do
        # The model can read another series than the one of the key: an old transform has
        # windows that the parameters do not read.
        found = find_series_by_key(container, [component], [key])
        # Empty only if the key is of another component. This lookup then throws the error.
        isempty(found) && IS.get_time_series_metadata(component, key)
        md = get_metadata(only(found))
        series = IS.get_time_series(component, IS.get_time_series_key(md))
        start = get_time_series_start(container)
        return any(_has_nonzero_step, _values_from(component, series, start))
    end
end

_values_from(component, forecast::IS.Forecast, _) = (
    IS.get_time_series_values(component, forecast; start_time = it) for
    it in IS.get_initial_times(forecast)
)
# One read gives all the values of a static series. The model does not read the steps
# before `start`.
function _values_from(component, series::IS.StaticTimeSeries, start::Dates.DateTime)
    times = range(
        IS.get_initial_timestamp(series);
        step = IS.get_resolution(series),
        length = length(series),
    )
    if last(times) < start
        throw(
            IS.ConflictingInputsError(
                "$(_series_label(component, IS.get_name(series))) covers " *
                "$(first(times)) to $(last(times)), but the model reads from $start.",
            ),
        )
    end
    return (IS.get_time_series_values(component, series)[times .>= start],)
end

# `!iszero` keeps a NaN-first curve, so the build check rejects it.
_has_nonzero_step(window) = any(fd -> !iszero(_curve_step_span(fd)), window)

function _curve_step_span(fd::IS.PiecewiseStepData)
    x = IS.get_x_coords(fd)
    return last(x) - first(x)
end

# Unknown window element type: treat as genuine so callers keep their strict behavior.
_curve_step_span(::Any) = Inf

#################################################################################
# Section 2: PWL data retrieval (static and time series curves)
#################################################################################

# Where the blocks of `curve` are: a constant curve holds them, and a time series curve has
# them in the parameters of `sense`.
_block_curve(
    ::AbstractPiecewiseLinearCostSense,
    ::OptimizationContainer,
    ::Type,
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
) = curve
_block_curve(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{D},
    ::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
) where {D} = ParameterCurve(
    get_parameter(container, get_breakpoint_parameter(sense), D),
    get_parameter(container, get_slope_parameter(sense), D),
)

# Fill `out` with the values of `name` at `t` times their multipliers.
function _fill_scaled_parameter!(
    out::Vector{Float64},
    parameter::ParameterContainer,
    name::String,
    t::Int,
)
    values = get_parameter_array(parameter)
    multipliers = get_multiplier_array(parameter)
    row = values.lookup[1][name]
    for k in eachindex(out)
        out[k] = values.data[row, k, t] * multipliers.data[row, k, t]
    end
    return
end

# Call `write_step!(t, breakpoints, slopes)` with the curve of `name` at each time step, on
# the system base. The build and the update between solves read the parameters here.
function _each_curve_step(
    write_step!::G,
    curve::ParameterCurve,
    container::OptimizationContainer,
    name::String,
    scale::Float64,
) where {G}
    raw_breakpoints, raw_slopes = _curve_buffers(curve)
    for t in get_time_steps(container)
        breakpoints, slopes =
            _read_curve_step!(raw_breakpoints, raw_slopes, curve, name, t, scale)
        write_step!(t, breakpoints, slopes)
    end
    return
end

# Vectors for the raw values of one step of `curve`.
function _curve_buffers(curve::ParameterCurve)
    raw_breakpoints =
        Vector{Float64}(undef, size(get_parameter_array(curve.breakpoints), 2))
    raw_slopes = Vector{Float64}(undef, size(get_parameter_array(curve.slopes), 2))
    @assert_op length(raw_slopes) == length(raw_breakpoints) - 1
    return raw_breakpoints, raw_slopes
end

# `(breakpoints, slopes)` of `name` at `t` on the system base.
function _read_curve_step!(
    raw_breakpoints::Vector{Float64},
    raw_slopes::Vector{Float64},
    curve::ParameterCurve,
    name::String,
    t::Int,
    scale::Float64,
)
    _fill_scaled_parameter!(raw_breakpoints, curve.breakpoints, name, t)
    _fill_scaled_parameter!(raw_slopes, curve.slopes, name, t)
    return get_piecewise_curve_per_system_unit(raw_breakpoints, raw_slopes, scale)
end

# A constant curve has the same blocks at each step.
function _each_curve_step(
    write_step!::G,
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
    container::OptimizationContainer,
    ::String,
    scale::Float64,
) where {G}
    raw_breakpoints, raw_slopes, _ = get_raw_pwl_data(curve)
    breakpoints, slopes =
        get_piecewise_curve_per_system_unit(raw_breakpoints, raw_slopes, scale)
    for t in get_time_steps(container)
        write_step!(t, breakpoints, slopes)
    end
    return
end

"""
    get_raw_pwl_data(curve::InfrastructureSystems.CostCurve{InfrastructureSystems.PiecewiseIncrementalCurve})

Return `(breakpoints, slopes, unit_system)` read directly from a static
[`InfrastructureSystems.CostCurve`](@extref) wrapping an
[`InfrastructureSystems.PiecewiseIncrementalCurve`](@extref).
"""
function get_raw_pwl_data(curve::IS.CostCurve{IS.PiecewiseIncrementalCurve})
    function_data = IS.get_function_data(IS.get_value_curve(curve))
    return IS.get_x_coords(function_data),
    IS.get_y_coords(function_data),
    IS.get_power_units(curve)
end

"""
    get_pwl_data(sense, container, ::Type{C}, name, curve, units_scaling_multiplier, t)

Return `(breakpoints, slopes)` of `curve` for component `name` of type `C` at time step `t`,
on the system base. `units_scaling_multiplier` is the system base power in the power units
of `curve`.
A static curve gives the same data at each `t`. A time series curve reads the
[`ParameterContainer`](@ref)s.
"""
function get_pwl_data(
    ::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{C},
    ::String,
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
    units_scaling_multiplier::Float64,
    ::Int,
) where {C <: IS.InfrastructureSystemsComponent}
    breakpoints, slopes, _ = get_raw_pwl_data(curve)
    return get_piecewise_curve_per_system_unit(
        breakpoints,
        slopes,
        units_scaling_multiplier,
    )
end

function get_pwl_data(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
    units_scaling_multiplier::Float64,
    t::Int,
) where {C <: IS.InfrastructureSystemsComponent}
    parameters = _block_curve(sense, container, C, curve)
    raw_breakpoints, raw_slopes = _curve_buffers(parameters)
    return _read_curve_step!(
        raw_breakpoints, raw_slopes, parameters, name, t, units_scaling_multiplier)
end

#################################################################################
# Section 3: Curvature validation
#################################################################################

_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_POSITIVE}, data::IS.PiecewiseStepData) =
    IS.is_convex(data)
_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_NEGATIVE}, data::IS.PiecewiseStepData) =
    IS.is_concave(data)

"""
    validate_pwl_cost_data(sense, data::InfrastructureSystems.PiecewiseStepData) -> Bool

Return true when `data` (an [`InfrastructureSystems.PiecewiseStepData`](@extref)) has the
curvature that the objective needs: convex for a positive objective sign and concave for a
negative one. The caller throws the error, because only the caller knows the component.
"""
function validate_pwl_cost_data(
    sense::AbstractPiecewiseLinearCostSense,
    data::IS.PiecewiseStepData,
)::Bool
    return _has_expected_curvature(Val(get_objective_sign(sense)), data)
end

_expected_curvature(::Val{OBJECTIVE_FUNCTION_POSITIVE}) = "convex"
_expected_curvature(::Val{OBJECTIVE_FUNCTION_NEGATIVE}) = "concave"

_curvature_hint(::Val{OBJECTIVE_FUNCTION_POSITIVE}) = ""
_curvature_hint(::Val{OBJECTIVE_FUNCTION_NEGATIVE}) =
    ". The slopes of a benefit must not rise."

"""
    throw_pwl_curvature_error(sense, component, suffix)

Throw an `ArgumentError` for a PWL cost curve whose curvature does not fit `sense`. A sense
can have its own method for its error text.
"""
function throw_pwl_curvature_error(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
    suffix::String,
)
    throw(
        ArgumentError(
            "$(uppercasefirst(string(sense))) cost curve for " *
            "$(nameof(typeof(component))) $(get_name(component)) " *
            "is non-$(_expected_curvature(Val(get_objective_sign(sense))))$suffix" *
            _curvature_hint(Val(get_objective_sign(sense))),
        ),
    )
end

"""
    validate_pwl_cost_series(sense, component, series)

Check that each curve in `series` has the curvature that the objective needs for `sense`.
`series` has one curve for each time step. Throw `ArgumentError` for the first time step
with a wrong curvature.
"""
function validate_pwl_cost_series(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
    series::AbstractVector{IS.PiecewiseStepData},
)
    for (t, data) in enumerate(series)
        if !validate_pwl_cost_data(sense, data)
            throw_pwl_curvature_error(sense, component, " at time step $t")
        end
    end
    return
end

#################################################################################
# Section 4: Delta PWL driver
#################################################################################

"""
    add_pwl_cost_term!(sense, container, component, ::Type{V}, ::Type{F}, curve,
        units_scaling_multiplier)

Add the delta PWL cost term of `component` for each time step. `V` is the priced variable
type and `F` is the formulation type. `units_scaling_multiplier` is the system base power in
the power units of `curve`.
A static curve gives a term that does not change between solves. A time series curve reads
the [`ParameterContainer`](@ref)s and gives a term that changes between solves.

The driver reads [`get_pwl_anchor_points`](@ref) and [`get_pwl_offset_multipliers`](@ref)
once. The offset of the linking row at time step `t` is
`(first(breakpoints) - anchor_points[t]) * offset_multipliers[t]`. When
[`has_pwl_offset`](@ref) is false, the curve must start at `anchor_points[t]` at each time
step; the driver throws `ArgumentError` when it does not.

The driver allocates the row containers for the default keys of [`get_pwl_link_key`](@ref)
and [`get_pwl_block_key`](@ref). A sense with other key shapes must use the service method
of [`add_curve_cost!`](@ref).

See also [`add_pwl_cost_step!`](@ref) and [`update_pwl_offset!`](@ref).
"""
function add_pwl_cost_term!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    curve::IS.CostCurve,
    units_scaling_multiplier::Float64,
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: Union{VariableType, ExpressionType},
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    _check_pwl_default_keys(sense, container, component)
    variables = _get_entry(container, V, C)
    link_container, width_container =
        _lazy_pwl_constraint_containers!(
            container, get_block_constraint(sense), C, variables)
    anchor_points = get_pwl_anchor_points(container, component, V)
    offset_multipliers = get_pwl_offset_multipliers(container, component, V, F)
    name = get_name(component)
    cost_entries = _block_cost_entries(sense, container, C)
    variant = IS.is_time_series_backed(curve)
    _each_curve_step(
        _block_curve(sense, container, C, curve), container, name, units_scaling_multiplier,
    ) do t, breakpoints, slopes
        _validate_pwl_start(component, V, F, breakpoints, anchor_points[t], t)
        add_pwl_cost_step!(
            sense, container, C, name, t, variables[name, t], breakpoints, slopes,
            _pwl_offset(breakpoints, anchor_points[t], offset_multipliers[t]),
            link_container, width_container, variant, cost_entries)
    end
    return
end

# The driver allocates the row containers for the default keys only.
function _check_pwl_default_keys(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
)
    name = get_name(component)
    t = first(get_time_steps(container))
    if get_pwl_link_key(sense, name, t) != (name, t) ||
       get_pwl_block_key(sense, name, 1, t) != (name, 1, t)
        throw(
            ArgumentError(
                "$(nameof(typeof(sense))) uses custom PWL keys for $(summary(component)). " *
                "add_pwl_cost_term! supports only the default keys (name, t) and " *
                "(name, k, t). Use the service method of add_curve_cost!.",
            ),
        )
    end
    return
end

# The curve must start at the anchor point when the linking row has no offset.
function _validate_pwl_start(
    component::C,
    ::Type{V},
    ::Type{F},
    breakpoints::Vector{Float64},
    anchor_point::Float64,
    t::Int,
) where {C <: IS.InfrastructureSystemsComponent, V, F}
    isfinite(first(breakpoints)) || throw(
        ArgumentError(
            "The cost curve of $(summary(component)) with $(nameof(F)) has a " *
            "non-finite first breakpoint (time step $t).",
        ),
    )
    has_pwl_offset(C, V, F) ||
        validate_pwl_breakpoints_data(breakpoints, anchor_point) ||
        throw(
            ArgumentError(
                "The cost curve of $(summary(component)) with $(nameof(F)) starts at " *
                "$(first(breakpoints)). It must start at $(anchor_point) " *
                "(system base per unit, time step $t). Change the curve or define " *
                "`pwl_offset_kind`.",
            ),
        )
    return
end

"""
    add_pwl_cost_step!(sense, container, ::Type{C}, name, t, priced_var, breakpoints,
        slopes, offset, link_container, width_container, variant, cost_entries)

Add the delta PWL cost term of component `name` for time step `t`. This adds the block
variables, the row that links them to `priced_var` plus `offset`, one width row for each
block, and the cost term. `variant` selects the variant or the invariant objective.
The keys of the block variables and of the rows come from [`get_pwl_block_key`](@ref)
and [`get_pwl_link_key`](@ref).
"""
function add_pwl_cost_step!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    t::Int,
    priced_var::JuMP.AbstractJuMPScalar,
    breakpoints::Vector{Float64},
    slopes::Vector{Float64},
    offset::JuMPOrFloat,
    link_container::JuMPArray,
    width_container::SparseAxisArray,
    variant::Bool,
    cost_entries::Tuple,
) where {C <: IS.InfrastructureSystemsComponent}
    pwl_vars = add_pwl_variables_delta!(
        sense,
        container,
        get_block_variable(sense),
        C,
        name,
        t,
        length(slopes);
        upper_bound = Inf,
    )
    add_pwl_block_constraints!(
        sense,
        get_jump_model(container),
        link_container,
        width_container,
        name,
        t,
        priced_var,
        pwl_vars,
        breakpoints,
        offset,
    )
    _add_block_costs!(
        sense, container, cost_entries, name, t, pwl_vars, slopes, variant)
    return
end

# The entries of the cost expressions of `sense`.
_block_cost_entries(sense, container, ::Type{D}) where {D} = Tuple(
    Iterators.flatten(_cost_entries(container, E, D) for E in get_cost_expressions(sense)))

# The cost term of the blocks of one time step.
function _add_block_costs!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    entries::Tuple,
    name::String,
    t::Int,
    pwl_vars::Vector{JuMP.VariableRef},
    slopes::Vector{Float64},
    variant::Bool,
)
    objective = get_objective_expression(container)
    cost = get_pwl_cost_expression_delta(
        pwl_vars, slopes, get_objective_sign(sense) * get_resolution_in_hours(container))
    for expressions in entries
        entry = expressions[name, t]
        JuMP.add_to_expression!(entry, cost)
        variant && _log_variant_cost!(objective.variant_expression_terms, entry, cost)
    end
    if variant
        add_to_objective_variant_expression!(container, cost)
    else
        add_to_objective_invariant_expression!(container, cost)
    end
    return
end

#################################################################################
# Section 5: Tranche-axis helpers for time-varying PWL parameters
#
# Time-varying piecewise-linear cost curves are stored in 3-D parameter arrays
# `(component, tranche, time)`. These helpers size the tranche axis to the global
# maximum across all time steps and unwrap each time-series element (an
# `IS.PiecewiseStepData`) into the per-tranche slope/breakpoint vector that fills
# one column of the array. A downstream package resolves the time series of a
# component into raw data (`calc_additional_axes`) and calls these helpers.
#################################################################################

# It's nice for debugging to have meaningful labels on the tranche axis. These
# labels are never relied upon numerically.
make_tranche_axis(n_tranches::Int) = "tranche_" .* string.(1:n_tranches)

"""
Given a parameter array, return any additional axes, i.e. those that aren't the
first (component) or the last (time).
"""
lookup_additional_axes(parameter_array::AbstractArray) =
    Base.front(Base.tail(axes(parameter_array)))

# Layer of indirection so that parameters whose time series represents multiple
# things (e.g. both slopes and breakpoints come from the same `PiecewiseStepData`
# series) can unwrap each element into the per-tranche vector that fills the
# parameter array. The default is the identity used by scalar time-series
# parameters.
unwrap_for_param(::ParameterType, ts_elem, expected_axs::Tuple) = ts_elem

# Scalar-linear cost time series (shut-down / no-load and other scalar cost fields
# of a time series cost): the resolved per-hour
# element is an `IS.LinearFunctionData` whose proportional term carries the scalar
# cost. Return the scalar so the parameter container is filled with a
# `Float64` (its `size` is `()`, matching the empty additional-axes of a scalar
# parameter). Without this method the element falls through the identity above and
# `_size_wrapper` then calls `size(::LinearFunctionData)`, which has no method.
unwrap_for_param(::ParameterType, ts_elem::IS.LinearFunctionData, expected_axs::Tuple) =
    IS.get_proportional_term(ts_elem)

# For piecewise data the number of tranches can vary over time, so the parameter
# container is sized for the maximum number of tranches and shorter curves are
# padded. We pad with "degenerate" tranches at the top end of the curve with
# dx = 0 so their dispatch variables are constrained to 0. The slope of those
# segments shouldn't matter; we use slope = 0 so the term drops trivially from
# the objective.
function unwrap_for_param(
    ::AbstractPiecewiseLinearSlopeParameter,
    ts_elem::IS.PiecewiseStepData,
    expected_axs::Tuple{AbstractVector},
)
    max_len = length(only(expected_axs))
    y_coords = IS.get_y_coords(ts_elem)
    length(y_coords) <= max_len || error(
        "PiecewiseStepData y-coords ($(length(y_coords))) exceed expected axis length " *
        "($max_len) for slope parameter",
    )
    fill_value = 0.0  # pad with slope = 0 if necessary (see above)
    out = Vector{Float64}(undef, max_len)
    copyto!(out, y_coords)
    fill!(view(out, (length(y_coords) + 1):max_len), fill_value)
    return out
end

function unwrap_for_param(
    ::AbstractPiecewiseLinearBreakpointParameter,
    ts_elem::IS.PiecewiseStepData,
    expected_axs::Tuple{AbstractVector},
)
    max_len = length(only(expected_axs))
    x_coords = IS.get_x_coords(ts_elem)
    length(x_coords) <= max_len || error(
        "PiecewiseStepData x-coords ($(length(x_coords))) exceed expected axis length " *
        "($max_len) for breakpoint parameter",
    )
    fill_value = x_coords[end]  # repeat the last breakpoint so dx = 0 (see above)
    out = Vector{Float64}(undef, max_len)
    copyto!(out, x_coords)
    fill!(view(out, (length(x_coords) + 1):max_len), fill_value)
    return out
end
