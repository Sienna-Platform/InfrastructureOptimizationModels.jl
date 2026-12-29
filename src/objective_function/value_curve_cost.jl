#################################################################################
# Value Curve Objective Function: Delta PWL Formulation
#
# Objective function formulations for ValueCurve-based cost curves using the
# delta (block) PWL method. IOM owns the generic pieces:
#   * `_consider_parameter` generics
#   * IS-only PWL predicates (`is_nontrivial_curve`)
#   * The delta PWL driver `add_pwl_cost_term!` for static and time series curves. It
#     reads the offset hooks once for each component.
#   * Abstract extension points (stubs) that downstream packages implement.
#
# Data access, validation and parameter processing for a component type live in the
# downstream packages.
#################################################################################

#################################################################################
# Section 1: Time-series cost predicate. POM adds methods for its cost types.
#################################################################################

"Predicate: is this op_cost time-series-backed? POM extends for TS types."
_is_time_series_cost(::Any) = false

#################################################################################
# Section 2: _consider_parameter (generic versions)
# Whether a parameter should be added based on what's in the container.
# POM overrides for ThermalMultiStart startup (MULTI_START_VARIABLES).
#################################################################################

_consider_parameter(
    ::Type{<:StartupCostParameter},
    container::OptimizationContainer,
    ::DeviceModel{T, D},
) where {T, D} = has_container_key(container, StartVariable, T)

_consider_parameter(
    ::Type{<:ShutdownCostParameter},
    container::OptimizationContainer,
    ::DeviceModel{T, D},
) where {T, D} = has_container_key(container, StopVariable, T)

_consider_parameter(
    ::Type{<:AbstractCostAtMinParameter},
    container::OptimizationContainer,
    ::DeviceModel{T, D},
) where {T, D} = has_container_key(container, OnVariable, T)

_consider_parameter(
    ::Type{<:AbstractPiecewiseLinearSlopeParameter},
    ::OptimizationContainer,
    ::DeviceModel{T, D},
) where {T, D} = true

_consider_parameter(
    ::Type{<:AbstractPiecewiseLinearBreakpointParameter},
    ::OptimizationContainer,
    ::DeviceModel{T, D},
) where {T, D} = true

#################################################################################
# Section 3: IS-only predicates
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
# Section 4: PWL data retrieval (static and time series curves)
#################################################################################

# Fill `out` with `arr[name, k, t] * mult[name, k, t]` over the middle axis.
function _fill_scaled_parameter!(
    out::Vector{Float64},
    arr::JuMPFloatArray,
    mult::JuMPFloatArray,
    name::String,
    t::Int,
)
    for (i, k) in enumerate(axes(arr)[2])
        out[i] = arr[name, k, t] * mult[name, k, t]
    end
    return
end

function _scaled_parameter_arrays(
    container::OptimizationContainer,
    ::Type{P},
    ::Type{T},
) where {P <: ObjectiveFunctionParameter, T <: IS.InfrastructureSystemsComponent}
    arr = get_parameter_array(container, P, T)::JuMPFloatArray
    mult = get_parameter_multiplier_array(container, P, T)::JuMPFloatArray
    @assert size(arr) == size(mult)
    return arr, mult
end

# Time series PWL data retrieval. Parameter containers for Slope/Breakpoint are
# allocated with axes `(names, segments|points, times)`. The parameter values carry the
# units declared on the `CostCurve`, so we forward those through (don't hardcode).
function get_raw_pwl_data(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{T},
    name::String,
    cost_data::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
    time::Int,
) where {T <: IS.InfrastructureSystemsComponent}
    slope_arr, slope_mult =
        _scaled_parameter_arrays(container, get_slope_parameter(sense), T)
    slope_cost_component = Vector{Float64}(undef, size(slope_arr, 2))
    _fill_scaled_parameter!(slope_cost_component, slope_arr, slope_mult, name, time)

    bp_arr, bp_mult =
        _scaled_parameter_arrays(container, get_breakpoint_parameter(sense), T)
    breakpoint_cost_component = Vector{Float64}(undef, size(bp_arr, 2))
    _fill_scaled_parameter!(breakpoint_cost_component, bp_arr, bp_mult, name, time)

    @assert_op length(slope_cost_component) == length(breakpoint_cost_component) - 1
    return breakpoint_cost_component, slope_cost_component, IS.get_power_units(cost_data)
end

"""
    get_raw_pwl_data(curve::IS.CostCurve{IS.PiecewiseIncrementalCurve})

Return `(breakpoints, slopes, unit_system)` read directly from a static cost curve.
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
A static curve gives the same data at each `t`. A time series curve reads the parameter
containers.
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
    breakpoints, slopes, _ =
        get_raw_pwl_data(sense, container, C, name, curve, t)
    return get_piecewise_curve_per_system_unit(
        breakpoints,
        slopes,
        units_scaling_multiplier,
    )
end

#################################################################################
# Section 5: Curvature validation
#################################################################################

_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_POSITIVE}, data::IS.PiecewiseStepData) =
    IS.is_convex(data)
_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_NEGATIVE}, data::IS.PiecewiseStepData) =
    IS.is_concave(data)

"""
    validate_pwl_cost_data(sense, data::IS.PiecewiseStepData) -> Bool

Return true when `data` has the curvature that the objective needs: convex for a positive
objective sign and concave for a negative one. The caller throws the error, because only the
caller knows the component.
"""
function validate_pwl_cost_data(
    sense::AbstractPiecewiseLinearCostSense,
    data::IS.PiecewiseStepData,
)::Bool
    return _has_expected_curvature(Val(get_objective_sign(sense)), data)
end

#################################################################################
# Section 6: Delta PWL driver
#################################################################################

"""
    add_pwl_cost_term!(sense, container, component, ::Type{V}, ::Type{F}, curve,
        units_scaling_multiplier)

Add the delta PWL cost term of `component` for each time step. `V` is the priced variable
type and `F` is the formulation type. `units_scaling_multiplier` is the system base power in
the power units of `curve`.
A static curve gives a term that does not change between solves. A time series curve reads
the parameter containers and gives a term that changes between solves.

The driver reads [`get_pwl_anchor_points`](@ref) and [`get_pwl_offset_multipliers`](@ref)
once. The offset of the linking row at time step `t` is
`(first(breakpoints) - anchor_points[t]) * offset_multipliers[t]`. When
[`has_pwl_offset`](@ref) is false, the curve must start at `anchor_points[t]` at each time
step; the driver throws `ArgumentError` when it does not.

The driver allocates the row containers for the default keys of [`get_pwl_link_key`](@ref)
and [`get_pwl_block_key`](@ref). A sense with other key shapes must call
[`add_pwl_cost_step!`](@ref) with its own containers.

See also [`add_pwl_cost_step!`](@ref) and [`update_pwl_offset!`](@ref).
"""
function add_pwl_cost_term!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
    units_scaling_multiplier::Float64,
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    _check_pwl_default_keys(sense, container, component)
    variables = get_variable(container, V, C)
    link_container, width_container =
        _lazy_pwl_constraint_containers!(
            container, get_block_constraint(sense), C, variables)
    breakpoints, slopes = get_pwl_data(
        sense,
        container,
        C,
        get_name(component),
        curve,
        units_scaling_multiplier,
        first(get_time_steps(container)),
    )
    _add_pwl_cost_steps!(
        sense,
        container,
        component,
        V,
        F,
        variables,
        link_container,
        width_container,
        breakpoints,
        slopes,
        get_pwl_anchor_points(container, component, V),
        get_pwl_offset_multipliers(container, component, V, F),
    )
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
                "(name, k, t). Call add_pwl_cost_step! with your own containers.",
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
) where {C <: IS.InfrastructureSystemsComponent, V <: VariableType, F}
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
                "(system base per unit, time step $t).",
            ),
        )
    return
end

# Function barrier: the hooks give `offset_multipliers` with a type the caller cannot infer.
function _add_pwl_cost_steps!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    variables::JuMPVariableArray,
    link_container::JuMPConstraintArray,
    width_container::SparseAxisArray,
    breakpoints::Vector{Float64},
    slopes::Vector{Float64},
    anchor_points::Vector{Float64},
    offset_multipliers::Vector{M},
) where {C <: IS.InfrastructureSystemsComponent, V <: VariableType, F, M <: JuMPOrFloat}
    time_steps = get_time_steps(container)
    @assert_op length(anchor_points) == length(time_steps)
    @assert_op length(offset_multipliers) == length(time_steps)
    name = get_name(component)
    for t in time_steps
        _validate_pwl_start(component, V, F, breakpoints, anchor_points[t], t)
        add_pwl_cost_step!(
            sense,
            container,
            C,
            name,
            t,
            variables[name, t],
            breakpoints,
            slopes,
            _pwl_offset(breakpoints, anchor_points[t], offset_multipliers[t]),
            link_container,
            width_container,
            false,
        )
    end
    return
end

function add_pwl_cost_term!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
    units_scaling_multiplier::Float64,
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    _check_pwl_default_keys(sense, container, component)
    variables = get_variable(container, V, C)
    link_container, width_container =
        _lazy_pwl_constraint_containers!(
            container, get_block_constraint(sense), C, variables)
    slope_arr, slope_mult =
        _scaled_parameter_arrays(container, get_slope_parameter(sense), C)
    bp_arr, bp_mult =
        _scaled_parameter_arrays(container, get_breakpoint_parameter(sense), C)
    _add_pwl_cost_steps!(
        sense,
        container,
        component,
        V,
        F,
        variables,
        link_container,
        width_container,
        slope_arr,
        slope_mult,
        bp_arr,
        bp_mult,
        units_scaling_multiplier,
        get_pwl_anchor_points(container, component, V),
        get_pwl_offset_multipliers(container, component, V, F),
    )
    return
end

function _add_pwl_cost_steps!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    variables::JuMPVariableArray,
    link_container::JuMPConstraintArray,
    width_container::SparseAxisArray,
    slope_arr::JuMPFloatArray,
    slope_mult::JuMPFloatArray,
    bp_arr::JuMPFloatArray,
    bp_mult::JuMPFloatArray,
    units_scaling_multiplier::Float64,
    anchor_points::Vector{Float64},
    offset_multipliers::Vector{M},
) where {C <: IS.InfrastructureSystemsComponent, V <: VariableType, F, M <: JuMPOrFloat}
    time_steps = get_time_steps(container)
    @assert_op length(anchor_points) == length(time_steps)
    @assert_op length(offset_multipliers) == length(time_steps)
    name = get_name(component)
    n_segments = size(slope_arr, 2)
    n_points = size(bp_arr, 2)
    @assert_op n_segments == n_points - 1
    raw_slopes = Vector{Float64}(undef, n_segments)
    raw_breakpoints = Vector{Float64}(undef, n_points)

    for t in time_steps
        _fill_scaled_parameter!(raw_slopes, slope_arr, slope_mult, name, t)
        _fill_scaled_parameter!(raw_breakpoints, bp_arr, bp_mult, name, t)
        breakpoints, slopes = get_piecewise_curve_per_system_unit(
            raw_breakpoints, raw_slopes, units_scaling_multiplier)
        _validate_pwl_start(component, V, F, breakpoints, anchor_points[t], t)
        add_pwl_cost_step!(
            sense,
            container,
            C,
            name,
            t,
            variables[name, t],
            breakpoints,
            slopes,
            _pwl_offset(breakpoints, anchor_points[t], offset_multipliers[t]),
            link_container,
            width_container,
            true,
        )
    end
    return
end

"""
    add_pwl_cost_step!(sense, container, ::Type{C}, name, t, priced_var, breakpoints,
        slopes, offset, link_container, width_container, variant)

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
    priced_var::JuMP.VariableRef,
    breakpoints::Vector{Float64},
    slopes::Vector{Float64},
    offset::JuMPOrFloat,
    link_container::JuMPArray,
    width_container::SparseAxisArray,
    variant::Bool,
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
    dt = get_resolution_in_hours(container)
    cost_expr =
        get_pwl_cost_expression_delta(pwl_vars, slopes, get_objective_sign(sense) * dt)
    add_pwl_term_to_objective!(sense, container, C, name, t, cost_expr, variant)
    return
end

"""
    add_pwl_term_to_objective!(sense, container, ::Type{C}, name, t, cost, variant)

Add `cost` of a block curve to the expressions of [`get_cost_expressions`](@ref) and to the
objective. A true `variant` selects the variant objective.
"""
function add_pwl_term_to_objective!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    ::Type{C},
    name::String,
    t::Int,
    cost::JuMP.AffExpr,
    variant::Bool,
) where {C <: IS.InfrastructureSystemsComponent}
    if variant
        for E in get_cost_expressions(sense)
            add_variant_cost_to_expression!(container, E, cost, C, name, t)
        end
        add_to_objective_variant_expression!(container, cost)
    else
        for E in get_cost_expressions(sense)
            add_cost_to_expression!(container, E, cost, C, name, t)
        end
        add_to_objective_invariant_expression!(container, cost)
    end
    return
end

#################################################################################
# Section 7: Tranche-axis helpers for time-varying PWL parameters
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
