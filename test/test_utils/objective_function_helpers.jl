"""
Helper functions for testing objective function construction.
Provides utilities for inspecting and verifying objective function coefficients.
"""

using JuMP

# Test types are defined in test_utils/test_types.jl

#######################################
######## Container Setup Helpers ######
#######################################

"""
Create an OptimizationContainer configured for testing.
Returns container with time_steps already set.
"""
function make_test_container(
    time_steps::UnitRange{Int};
    global_normalization_constant = 100.0,
    resolution = Dates.Hour(1),
)
    sys = MockSystem(global_normalization_constant)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = resolution,
    )
    container = IOM.OptimizationContainer(
        settings,
        JuMP.Model(),
        MockDeterministic;
        mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(container, time_steps)
    return container
end

"""
Add a JuMP variable to the container and return it.
Creates the variable container with proper axes if it doesn't exist.
"""
function add_test_variable!(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{C},
    name::String,
    t::Int,
) where {V <: IOM.VariableType, C}
    # Create container with proper axes if it doesn't exist
    if !IOM.has_container_key(container, V, C)
        time_steps = IOM.get_time_steps(container)
        IOM.add_variable_container!(container, V, C, [name], time_steps)
    end
    var_container = IOM.get_variable(container, V, C)
    jump_model = IOM.get_jump_model(container)
    var = JuMP.@variable(jump_model, base_name = "$(V)_$(name)_$(t)")
    var_container[name, t] = var
    return var
end

"""
Add an expression container for given names and time steps.
"""
function add_test_expression!(
    container::IOM.OptimizationContainer,
    ::Type{E},
    ::Type{C},
    names,
    time_steps,
) where {E <: IOM.ExpressionType, C}
    IOM.add_expression_container!(container, E, C, names, time_steps)
end

"""
Add a parameter container with specified values.
`values` should be a Matrix{Float64} of size (length(names), length(time_steps)).
Pass `eltype = JuMP.VariableRef` to store JuMP parameters, as recurrent builds do.
"""
function add_test_parameter!(
    container::IOM.OptimizationContainer,
    ::Type{P},
    ::Type{C},
    names,
    time_steps,
    values::Matrix{Float64};
    eltype::Type = Float64,
) where {P <: IOM.ParameterType, C}
    param_key = IOM.ParameterKey(P, C)
    attributes = IOM.CostFunctionAttributes{Float64}(
        (), IOM.SOSStatusVariable.NO_VARIABLE, false)
    param_container = IOM.add_param_container_shared_axes!(
        container, param_key, attributes, eltype, names, time_steps)
    jump_model = IOM.get_jump_model(container)
    for (i, name) in enumerate(names)
        for t in time_steps
            IOM.set_parameter!(param_container, jump_model, values[i, t], name, t)
            IOM.set_multiplier!(param_container, 1.0, name, t)
        end
    end
    return param_container
end

"""
Add a 3D parameter container with specified values.
`values` should be an Array{Float64, 3} of size
(length(names), length(segments), length(time_steps)).
"""
function add_test_parameter!(
    container::IOM.OptimizationContainer,
    ::Type{P},
    ::Type{C},
    names::Vector{String},
    segments::UnitRange{Int},
    time_steps::UnitRange{Int},
    values::Array{Float64, 3},
) where {P <: IOM.ParameterType, C <: IS.InfrastructureSystemsComponent}
    param_key = IOM.ParameterKey(P, C)
    attributes = IOM.CostFunctionAttributes{Float64}(
        (), IOM.SOSStatusVariable.NO_VARIABLE, false)
    param_container = IOM.add_param_container_shared_axes!(
        container, param_key, attributes, Float64, names, segments, time_steps)
    jump_model = IOM.get_jump_model(container)
    for (i, name) in enumerate(names)
        for (j, seg) in enumerate(segments)
            for t in time_steps
                IOM.set_parameter!(
                    param_container,
                    jump_model,
                    values[i, j, t],
                    name,
                    seg,
                    t,
                )
                IOM.set_multiplier!(param_container, 1.0, name, seg, t)
            end
        end
    end
    return param_container
end

"""
Build a container with a `TestVariableType` variable and a `ProductionCostExpression`
container for one `MockThermalGen`. Returns `(container, component)`. Base power is 100.
"""
function setup_pwl_driver_container(name::String; steps::Int = 3)
    time_steps = 1:steps
    container = make_test_container(time_steps; global_normalization_constant = 100.0)
    for t in time_steps
        add_test_variable!(container, TestVariableType, MockThermalGen, name, t)
    end
    add_test_expression!(
        container, IOM.ProductionCostExpression, MockThermalGen, [name], time_steps)
    return container, make_mock_thermal(name)
end

"""
A static incremental cost curve with two blocks of 50 MW. Slopes are `[10, 20]` when
`convex` and `[20, 10]` otherwise. The first breakpoint is `start` MW.
"""
function make_pwl_test_curve(; convex::Bool = true, start::Float64 = 0.0)
    slopes = [10.0, 20.0]
    if !convex
        reverse!(slopes)
    end
    return IS.CostCurve(
        IS.PiecewiseIncrementalCurve(0.0, [start, start + 50.0, start + 100.0], slopes),
    )
end

"""
Add the delta PWL cost term of a mock component under the formulation `F`. The mock hooks
give the anchor points and the offset multipliers. The default formulation has an offset in
the linking row, and a component with no offset data has zero multipliers.
"""
function add_mock_pwl_cost_term!(
    sense::IOM.AbstractPiecewiseLinearCostSense,
    container::IOM.OptimizationContainer,
    component::C,
    ::Type{V},
    curve::IS.CostCurve,
    ::Type{F} = TestDeviceFormulation,
) where {C <: AbstractMockDevice, V <: IOM.VariableType, F <: IOM.AbstractDeviceFormulation}
    m = mock_units_scaling_multiplier(container, component, IS.get_power_units(curve))
    IOM.add_pwl_cost_term!(sense, container, component, V, F, curve, m)
    return
end

"""
Add the delta PWL cost term of a mock component with the given offset data of the linking
row. The function removes the offset data after the build.
"""
function add_mock_pwl_cost_term!(
    sense::IOM.AbstractPiecewiseLinearCostSense,
    container::IOM.OptimizationContainer,
    component::C,
    ::Type{V},
    curve::IS.CostCurve,
    anchor_points::Vector{Float64},
    offset_multipliers::Vector,
    ::Type{F} = TestDeviceFormulation,
) where {C <: AbstractMockDevice, V <: IOM.VariableType, F <: IOM.AbstractDeviceFormulation}
    MOCK_PWL_OFFSET_DATA[get_name(component)] = (anchor_points, offset_multipliers)
    try
        add_mock_pwl_cost_term!(sense, container, component, V, curve, F)
    finally
        delete!(MOCK_PWL_OFFSET_DATA, get_name(component))
    end
    return
end

# The system base power in the units of a cost curve, as a downstream package computes it.
mock_units_scaling_multiplier(::IOM.OptimizationContainer, ::Any, ::IS.SystemBaseUnit) =
    1.0
mock_units_scaling_multiplier(
    container::IOM.OptimizationContainer,
    component::Any,
    ::IS.ComponentBaseUnit,
) = IOM.get_global_normalization_constant(container) / get_base_power(component)
mock_units_scaling_multiplier(
    container::IOM.OptimizationContainer,
    ::Any,
    ::IS.NaturalUnit,
) = IOM.get_global_normalization_constant(container)

"""
Populate slope + breakpoint parameter containers for delta PWL testing.

# Arguments
- `container`: OptimizationContainer
- `C`: component type
- `names`: device names
- `slopes`: Matrix of slope Vectors, size (n_devices × n_times)
- `breakpoints`: Matrix of breakpoint Vectors, size (n_devices × n_times)
- `time_steps`: time step range
- `sense`: piecewise linear cost sense (default `MockCostSense()`)
"""
# NOTE: assumes time_steps starts at 1 (slopes/breakpoints matrices are indexed directly by t)
function setup_delta_pwl_parameters!(
    container::IOM.OptimizationContainer,
    ::Type{C},
    names::Vector{String},
    slopes::Matrix{Vector{Float64}},
    breakpoints::Matrix{Vector{Float64}},
    time_steps::UnitRange{Int};
    sense::IOM.AbstractPiecewiseLinearCostSense = MockCostSense(),
) where {C <: IS.InfrastructureSystemsComponent}
    # Handle varying tranche counts: pad to the maximum across all devices and times.
    # Slopes are padded with 0.0, breakpoints with the last value (so dx = 0),
    # creating degenerate zero-width tranches — same convention as IOM.
    n_segments = maximum(length, slopes)
    n_points = n_segments + 1
    @assert maximum(length, breakpoints) == n_points ||
            maximum(length, breakpoints) == n_segments + 1

    SlopeParam = IOM.get_slope_parameter(sense)
    BPParam = IOM.get_breakpoint_parameter(sense)

    # Build 3D slope array: (names × segments × time)
    slope_vals = zeros(Float64, length(names), n_segments, length(time_steps))
    for i in axes(slopes, 1)
        for (ti, t) in enumerate(time_steps)
            s = slopes[i, t]
            for k in eachindex(s)
                slope_vals[i, k, ti] = s[k]
            end
        end
    end
    add_test_parameter!(
        container,
        SlopeParam,
        C,
        names,
        1:n_segments,
        time_steps,
        slope_vals,
    )

    # Build 3D breakpoint array: (names × points × time)
    bp_vals = Array{Float64, 3}(undef, length(names), n_points, length(time_steps))
    for i in axes(breakpoints, 1)
        for (ti, t) in enumerate(time_steps)
            bp = breakpoints[i, t]
            for k in eachindex(bp)
                bp_vals[i, k, ti] = bp[k]
            end
            # Pad with last breakpoint value (zero-width tranches)
            for k in (length(bp) + 1):n_points
                bp_vals[i, k, ti] = bp[end]
            end
        end
    end
    add_test_parameter!(container, BPParam, C, names, 1:n_points, time_steps, bp_vals)

    return
end

"""
Get the coefficient of a variable in the objective function's invariant terms.
Returns 0.0 if the variable is not present.
"""
function get_objective_coefficient(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{T},
    name::String,
    t::Int,
) where {V, T}
    obj = IOM.get_objective_expression(container)
    invariant = IOM.get_invariant_terms(obj)
    var = IOM.get_variable(container, V, T)[name, t]
    return JuMP.coefficient(invariant, var)
end

"""
Get the coefficient of a variable in the objective function's variant terms.
Returns 0.0 if the variable is not present.
"""
function get_objective_variant_coefficient(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{T},
    name::String,
    t::Int,
) where {V, T}
    obj = IOM.get_objective_expression(container)
    variant = IOM.get_variant_terms(obj)
    var = IOM.get_variable(container, V, T)[name, t]
    return JuMP.coefficient(variant, var)
end

"""
Verify that objective coefficients match expected values for all time steps.
Checks invariant terms by default.

# Arguments
- `container`: OptimizationContainer to check
- `var_type`: Variable type instance
- `T`: Component type
- `name`: Device name
- `expected`: Either a scalar (same for all time steps) or vector of expected values
- `atol`: Absolute tolerance for comparison (default 1e-10)
- `variant`: If true, check variant terms instead of invariant (default false)

Returns true if all coefficients match within tolerance.
"""
function verify_objective_coefficients(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{T},
    name::String,
    expected::Union{Float64, Vector{Float64}};
    atol = 1e-10,
    variant = false,
) where {V, T}
    time_steps = IOM.get_time_steps(container)
    get_coef = variant ? get_objective_variant_coefficient : get_objective_coefficient

    for t in time_steps
        exp_val = expected isa Vector ? expected[t] : expected
        actual = get_coef(container, V, T, name, t)
        if !isapprox(actual, exp_val; atol = atol)
            @warn "Coefficient mismatch at t=$t: expected $exp_val, got $actual"
            return false
        end
    end
    return true
end

"""
Get the total number of terms in the objective function's invariant expression.
Useful for verifying that the expected number of cost terms were added.
"""
function count_objective_terms(container::IOM.OptimizationContainer; variant = false)
    obj = IOM.get_objective_expression(container)
    expr = variant ? IOM.get_variant_terms(obj) : IOM.get_invariant_terms(obj)
    if expr isa JuMP.GenericAffExpr
        return length(expr.terms)
    elseif expr isa JuMP.GenericQuadExpr
        return length(expr.aff.terms) + length(expr.terms)
    else
        return 0
    end
end

"""
Get the quadratic coefficient of a variable (coefficient of var^2) in the objective.
Returns 0.0 if the variable is not present in quadratic terms.
"""
function get_objective_quadratic_coefficient(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{T},
    name::String,
    t::Int,
) where {V, T}
    obj = IOM.get_objective_expression(container)
    invariant = IOM.get_invariant_terms(obj)
    var = IOM.get_variable(container, V, T)[name, t]
    # JuMP.coefficient(expr, var, var) gets the coefficient of var^2
    return JuMP.coefficient(invariant, var, var)
end

"""
Verify that quadratic objective coefficients match expected values for all time steps.
Checks both linear and quadratic coefficients.

# Arguments
- `container`: OptimizationContainer to check
- `var_type`: Variable type instance
- `T`: Component type
- `name`: Device name
- `expected_linear`: Either a scalar or vector of expected linear coefficients
- `expected_quadratic`: Either a scalar or vector of expected quadratic coefficients
- `atol`: Absolute tolerance for comparison (default 1e-10)

Returns true if all coefficients match within tolerance.
"""
function verify_quadratic_objective_coefficients(
    container::IOM.OptimizationContainer,
    ::Type{V},
    ::Type{T},
    name::String,
    expected_linear::Union{Float64, Vector{Float64}},
    expected_quadratic::Union{Float64, Vector{Float64}};
    atol = 1e-10,
) where {V, T}
    time_steps = IOM.get_time_steps(container)

    for t in time_steps
        exp_lin = expected_linear isa Vector ? expected_linear[t] : expected_linear
        exp_quad =
            expected_quadratic isa Vector ? expected_quadratic[t] : expected_quadratic

        actual_lin = get_objective_coefficient(container, V, T, name, t)
        actual_quad = get_objective_quadratic_coefficient(container, V, T, name, t)

        if !isapprox(actual_lin, exp_lin; atol = atol)
            @warn "Linear coefficient mismatch at t=$t: expected $exp_lin, got $actual_lin"
            return false
        end
        if !isapprox(actual_quad, exp_quad; atol = atol)
            @warn "Quadratic coefficient mismatch at t=$t: expected $exp_quad, got $actual_quad"
            return false
        end
    end
    return true
end

# Price the variable `V` of `device` with `curve`, as a library does. `scale` is the system
# base power in the power units of `curve`.
function add_test_curve!(container, ::Type{V}, device, curve, ::Type{F}, scale) where {V, F}
    multiplier = IOM.objective_function_multiplier(V, F)
    IOM.add_curve_cost!(container, V, [device], F; multiplier = multiplier) do _
        return IOM.CurveCost(IOM.DirectCostSense(), curve, scale, 0.0)
    end
    return
end
