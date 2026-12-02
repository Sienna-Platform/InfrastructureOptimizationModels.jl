#################################################################################
# Value Curve Objective Function: Delta PWL Formulation
#
# Objective function formulations for ValueCurve-based cost curves using the
# delta (block) PWL method. IOM owns the generic pieces:
#   * `_consider_parameter` generics
#   * IS-only PWL predicates (`is_nontrivial_curve`)
#   * The PSY-free delta PWL driver `add_pwl_cost_term!` for static and time series curves
#   * Abstract extension points (stubs) for the PSY orchestration that lives in
#     downstream packages.
#
# PSY-specific orchestration (accessor wrappers, validation, parameter processing)
# lives in downstream packages.
#################################################################################

#################################################################################
# Section 1: Extension points
# Declared here so IOM can call them generically; downstream packages (POM)
# add methods for PSY-specific cost types.
#################################################################################

"""
    add_vom_cost_to_objective!(container, ::Type{VariableType}, component, op_cost, ::Type{Formulation})

Extension point. A downstream package implements this method to price the VOM
cost of a device formulation. Not exported. Extend it as
`IOM.add_vom_cost_to_objective!`.
"""
function add_vom_cost_to_objective! end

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
    ts_type = get_default_time_series_type(container)
    # A thin key carries only its association id; the name the window cache is keyed by
    # lives in the owner's metadata catalog.
    key = IS.get_time_series_key(curve)
    target = IS.get_association_id(key)
    for md in IS.list_time_series_metadata(component)
        IS.get_association_id(IS.get_time_series_key(md)) == target || continue
        ts_name = IS.get_name(md)
        IS.has_time_series(component, ts_type, ts_name) || return false
        window = get_time_series_initial_values!(container, ts_type, component, ts_name)
        # `!= 0`, not `> 0`: a NaN-first curve is legal ("undefined first breakpoint") and
        # must stay genuine.
        return any(_curve_step_span(fd) != 0.0 for fd in window)
    end
    return false
end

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
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {P <: ObjectiveFunctionParameter, T <: IS.InfrastructureSystemsComponent}
    arr = get_parameter_array(container, P, T, meta)::JuMPFloatArray
    mult = get_parameter_multiplier_array(container, P, T, meta)::JuMPFloatArray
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
    time::Int;
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {T <: IS.InfrastructureSystemsComponent}
    slope_arr, slope_mult =
        _scaled_parameter_arrays(container, get_slope_parameter(sense), T, meta)
    slope_cost_component = Vector{Float64}(undef, size(slope_arr, 2))
    _fill_scaled_parameter!(slope_cost_component, slope_arr, slope_mult, name, time)

    bp_arr, bp_mult =
        _scaled_parameter_arrays(container, get_breakpoint_parameter(sense), T, meta)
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

function _pwl_data_per_system_unit(
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    breakpoints::Vector{Float64},
    slopes::Vector{Float64},
    unit_system::IS.AbstractUnitSystem,
)
    return get_piecewise_curve_per_system_unit(
        breakpoints,
        slopes,
        unit_system,
        get_model_base_power(container),
        get_base_power(component),
    )
end

"""
    get_pwl_data(sense, container, component, t; meta)
    get_pwl_data(sense, container, component, curve, t; meta)

Return `(breakpoints, slopes)` of a cost curve for `component` at time step `t`, on the
system base. The first form reads the curve that `sense` selects. A static curve
gives the same data at each `t`. A time series curve reads the parameter containers.
"""
function get_pwl_data(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    t::Int;
    meta::String = CONTAINER_KEY_EMPTY_META,
)
    return get_pwl_data(
        sense,
        container,
        component,
        get_pwl_cost_curve(sense, component),
        t;
        meta = meta,
    )
end

function get_pwl_data(
    ::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
    ::Int;
    meta::String = CONTAINER_KEY_EMPTY_META,
)
    breakpoints, slopes, unit_system = get_raw_pwl_data(curve)
    return _pwl_data_per_system_unit(container, component, breakpoints, slopes, unit_system)
end

function get_pwl_data(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::T,
    curve::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
    t::Int;
    meta::String = CONTAINER_KEY_EMPTY_META,
) where {T <: IS.InfrastructureSystemsComponent}
    breakpoints, slopes, unit_system = get_raw_pwl_data(
        sense, container, T, IS.get_name(component), curve, t; meta = meta)
    return _pwl_data_per_system_unit(container, component, breakpoints, slopes, unit_system)
end

#################################################################################
# Section 5: Curvature validation
#################################################################################

_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_POSITIVE}, data::IS.PiecewiseStepData) =
    IS.is_convex(data)
_has_expected_curvature(::Val{OBJECTIVE_FUNCTION_NEGATIVE}, data::IS.PiecewiseStepData) =
    IS.is_concave(data)

_expected_curvature(::Val{OBJECTIVE_FUNCTION_POSITIVE}) = "convex"
_expected_curvature(::Val{OBJECTIVE_FUNCTION_NEGATIVE}) = "concave"

function _check_pwl_curvature(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
    data::IS.PiecewiseStepData,
    suffix::String = "",
)
    sign = Val(get_objective_sign(sense))
    if !_has_expected_curvature(sign, data)
        throw(
            ArgumentError(
                "$(uppercasefirst(string(sense))) cost curve for " *
                "$(nameof(typeof(component))) $(IS.get_name(component)) " *
                "is non-$(_expected_curvature(sign))$suffix",
            ),
        )
    end
    return
end

"""
    validate_pwl_cost_curve(sense, component)

Check that the cost curve that `sense` selects for `component` has the curvature the
objective needs: convex for a positive objective sign, concave for a negative one.
A time series curve has no data yet, so `validate_pwl_cost_data` checks it.
Throw `ArgumentError` on a wrong curvature.
"""
function validate_pwl_cost_curve(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
)
    return _validate_pwl_cost_curve(
        sense,
        component,
        get_pwl_cost_curve(sense, component),
    )
end

function _validate_pwl_cost_curve(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
)
    _check_pwl_curvature(
        sense,
        component,
        IS.get_function_data(IS.get_value_curve(curve)),
    )
    return
end

_validate_pwl_cost_curve(
    ::AbstractPiecewiseLinearCostSense,
    ::IS.InfrastructureSystemsComponent,
    ::IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve},
) = nothing

"""
    validate_pwl_cost_data(sense, component, data)

Check the curvature of each element of `data`. `data` holds one curve for each time
step. Throw `ArgumentError` that names the first time step with a wrong curvature.
"""
function validate_pwl_cost_data(
    sense::AbstractPiecewiseLinearCostSense,
    component::IS.InfrastructureSystemsComponent,
    data::AbstractVector,
)
    for (t, curve) in enumerate(data)
        _check_pwl_curvature(sense, component, curve, " at time step $t")
    end
    return
end

#################################################################################
# Section 6: Delta PWL driver
#################################################################################

"""
    add_pwl_cost_term!(sense, container, component, ::Type{V}, ::Type{F})
    add_pwl_cost_term!(sense, container, component, ::Type{V}, ::Type{F}, curve)

Add the delta PWL cost term of `component` for each time step. `V` is the priced variable
type and `F` is the formulation type. The first form reads the curve that
`get_pwl_cost_curve(sense, component)` returns. A static curve gives a term that does not
change between solves. A time series curve reads the parameter containers and gives a term
that changes between solves.

The driver allocates the row containers for the default keys of [`get_pwl_link_key`](@ref)
and [`get_pwl_block_key`](@ref). A sense with other key shapes must call
[`add_pwl_cost_step!`](@ref) with its own containers.

See also [`add_pwl_cost_step!`](@ref).
"""
function add_pwl_cost_term!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::IS.InfrastructureSystemsComponent,
    ::Type{V},
    ::Type{F},
) where {
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    add_pwl_cost_term!(
        sense,
        container,
        component,
        V,
        F,
        get_pwl_cost_curve(sense, component),
    )
    return
end

function add_pwl_cost_term!(
    sense::AbstractPiecewiseLinearCostSense,
    container::OptimizationContainer,
    component::C,
    ::Type{V},
    ::Type{F},
    curve::IS.CostCurve{IS.PiecewiseIncrementalCurve},
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    variables = get_variable(container, V, C)
    link_container, width_container =
        _lazy_pwl_constraint_containers!(
            container, get_block_constraint(sense), C, variables)
    breakpoints, slopes =
        get_pwl_data(sense, container, component, curve, first(get_time_steps(container)))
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
    breakpoints::Vector{Float64},
    slopes::Vector{Float64},
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    name = get_name(component)
    dt = get_resolution_in_hours(container)
    for t in get_time_steps(container)
        validate_pwl_breakpoints(sense, container, component, V, F, breakpoints, t)
        add_pwl_cost_step!(
            sense,
            container,
            C,
            name,
            t,
            variables[name, t],
            breakpoints,
            slopes,
            _pwl_offset(container, component, V, F, breakpoints, t),
            dt,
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
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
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
        IS.get_power_units(curve),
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
    unit_system::IS.AbstractUnitSystem,
) where {
    C <: IS.InfrastructureSystemsComponent,
    V <: VariableType,
    F <: Union{AbstractDeviceFormulation, AbstractServiceFormulation},
}
    name = get_name(component)
    dt = get_resolution_in_hours(container)
    n_segments = size(slope_arr, 2)
    n_points = size(bp_arr, 2)
    @assert_op n_segments == n_points - 1
    raw_slopes = Vector{Float64}(undef, n_segments)
    raw_breakpoints = Vector{Float64}(undef, n_points)

    for t in get_time_steps(container)
        _fill_scaled_parameter!(raw_slopes, slope_arr, slope_mult, name, t)
        _fill_scaled_parameter!(raw_breakpoints, bp_arr, bp_mult, name, t)
        breakpoints, slopes = _pwl_data_per_system_unit(
            container, component, raw_breakpoints, raw_slopes, unit_system)
        validate_pwl_breakpoints(sense, container, component, V, F, breakpoints, t)
        add_pwl_cost_step!(
            sense,
            container,
            C,
            name,
            t,
            variables[name, t],
            breakpoints,
            slopes,
            _pwl_offset(container, component, V, F, breakpoints, t),
            dt,
            link_container,
            width_container,
            true,
        )
    end
    return
end

"""
    add_pwl_cost_step!(sense, container, ::Type{C}, name, t, priced_var, breakpoints,
        slopes, offset, dt, link_container, width_container, variant)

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
    dt::Float64,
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
    cost_expr =
        get_pwl_cost_expression_delta(pwl_vars, slopes, get_objective_sign(sense) * dt)
    add_pwl_term_to_objective!(sense, container, C, name, t, cost_expr, variant)
    return
end

#################################################################################
# Section 7: Tranche-axis helpers for time-varying PWL parameters (PSY-free)
#
# Time-varying piecewise-linear cost curves are stored in 3-D parameter arrays
# `(component, tranche, time)`. These helpers size the tranche axis to the global
# maximum across all time steps and unwrap each time-series element (an
# `IS.PiecewiseStepData`) into the per-tranche slope/breakpoint vector that fills
# one column of the array. The PSY-touching orchestration (resolving a service's
# time series into raw data, `calc_additional_axes`) lives in the downstream
# package (POM) and calls down into these data-level helpers.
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

# Maximum number of tranches (segments) across a piecewise time series.
get_max_tranches(data::Vector{IS.PiecewiseStepData}) = maximum(length, data)
get_max_tranches(data::TS.TimeArray) = get_max_tranches(TS.values(data))
get_max_tranches(data::AbstractDict) = maximum(get_max_tranches.(values(data)))

# Layer of indirection so that parameters whose time series represents multiple
# things (e.g. both slopes and breakpoints come from the same `PiecewiseStepData`
# series) can unwrap each element into the per-tranche vector that fills the
# parameter array. The default is the identity used by scalar time-series
# parameters.
unwrap_for_param(::ParameterType, ts_elem, expected_axs) = ts_elem

# Scalar-linear cost time series (shut-down / no-load and other scalar cost fields
# of a time series cost): the resolved per-hour
# element is an `IS.LinearFunctionData` whose proportional term carries the scalar
# cost. This mirrors the static path's `_shutdown_cost_value(::IS.LinearCurve)`
# extraction. Return the scalar so the parameter container is filled with a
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
