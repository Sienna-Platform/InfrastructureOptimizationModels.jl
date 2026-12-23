# Incremental piecewise linear (PWL) formulation.
#
# This implements the incremental method for PWL approximation using δ (interpolation)
# and z (binary ordering) variables. Retained for downstream compatibility (POM HVDC models).
#
# The same mathematical problem (PWL approximation of nonlinear functions) is also solved by
# `_add_sos2_quadratic_approx!` (convex combination + SOS2) and
# `_add_sawtooth_quadratic_approx!` (sawtooth relaxation), which use different formulations.

"""
    add_sparse_pwl_interpolation_variables!(container, ::Type{T}, devices, model, num_segments = DEFAULT_INTERPOLATION_LENGTH)

Add piecewise linear interpolation variables to an [`OptimizationContainer`](@ref).

This function creates the necessary variables for piecewise linear (PWL) approximation in optimization models.
It adds either continuous interpolation variables (δ) or binary interpolation variables (z) depending on the
variable type `T`. These variables are used in the incremental method for PWL approximation where:

- **Interpolation variables (δ)**: Continuous variables ∈ [0,1] that represent weights for each segment
- **Binary interpolation variables (z)**: Binary variables that enforce ordering constraints in incremental method

The function creates a 3-dimensional variable structure indexed by (device_name, segment_index, time_step).
For binary variables, the number of variables is one less than for continuous variables since they control
transitions between segments.

# Arguments
- `container::OptimizationContainer`: The [`OptimizationContainer`](@ref) to add variables to
- `::Type{T}`: Type parameter specifying the variable type ([`InterpolationVariableType`](@ref) or [`BinaryInterpolationVariableType`](@ref))
- `devices`: Collection of devices for which to create PWL variables
- `model::DeviceModel{U, V}`: [`DeviceModel`](@ref) containing formulation information for bounds
- `num_segments::Int`: Number of linear segments in the PWL approximation (default: `DEFAULT_INTERPOLATION_LENGTH`)

# Type Parameters
- `T <: Union{InterpolationVariableType, BinaryInterpolationVariableType}`: Variable type to create
- `U <: InfrastructureSystems.InfrastructureSystemsComponent`: Component type for devices (see [`InfrastructureSystems.InfrastructureSystemsComponent`](@extref))
- `V <: AbstractDeviceFormulation`: Device formulation type for bounds

# Notes
- Binary variables have `num_segments - 1` variables (control transitions between segments)
- Continuous variables have `num_segments` variables (one per segment)
- Variable bounds are set based on the device formulation if available
- Variables are created for all devices and time steps in the optimization horizon

# See Also
- [`_add_generic_incremental_interpolation_constraint!`](@ref): Function that uses these variables in constraints
"""
function add_sparse_pwl_interpolation_variables!(
    container::OptimizationContainer,
    ::Type{T},
    devices,
    model::DeviceModel{U, V},
    num_segments = DEFAULT_INTERPOLATION_LENGTH,
) where {
    T <: Union{InterpolationVariableType, BinaryInterpolationVariableType},
    U <: IS.InfrastructureSystemsComponent,
    V <: AbstractDeviceFormulation,
}
    # TODO: Implement approach for deciding segment length
    # Extract time steps from the optimization container
    time_steps = get_time_steps(container)

    # Create variable container using lazy initialization
    var_container = lazy_container_addition!(container, T, U)
    # Determine if this variable type should be binary based on type, component, and formulation
    binary_flag = get_variable_binary(T, U, V)
    # Calculate number of segments based on variable type:
    # - Binary variables: (num_segments - 1) to control transitions between segments
    # - Continuous variables: num_segments (one per segment)
    len_segs = binary_flag ? (num_segments - 1) : num_segments

    jump_model = get_jump_model(container)
    # Iterate over all devices to create PWL variables
    for d in devices
        name = get_name(d)
        # Bounds depend only on the device, not on the segment or time step.
        # The ordering constraints δ_{i+1} ≤ z_i ≤ δ_i do not bound δ by themselves,
        # so default to δ ∈ [0, 1] when the formulation hooks return nothing — an
        # unbounded δ would silently leave the PWL curve.
        ub = something(get_variable_upper_bound(T, d, V), 1.0)
        lb = something(get_variable_lower_bound(T, d, V), 0.0)
        for t in time_steps
            for i in 1:len_segs
                v =
                    var_container[(name, i, t)] = JuMP.@variable(
                        jump_model,
                        base_name = "$(T)_$(name)_{pwl_$(i), $(t)}",
                        binary = binary_flag,
                    )
                JuMP.set_upper_bound(v, ub)
                JuMP.set_lower_bound(v, lb)
            end
        end
    end
    return
end

"""
    _add_generic_incremental_interpolation_constraint!(container, ::Type{R}, ::Type{S}, ::Type{T}, ::Type{U}, ::Type{V}, devices, dic_var_bkpts, dic_function_bkpts; meta)

Add incremental piecewise linear interpolation constraints to an [`OptimizationContainer`](@ref).

This function implements the incremental method for piecewise linear approximation in optimization models.
It creates constraints that relate the original variable (x) to its piecewise linear approximation (y = f(x))
using interpolation variables (δ) and binary variables (z) to ensure proper ordering.

The incremental method represents each segment of the PWL function as:
- x = x₁ + Σᵢ δᵢ(xᵢ₊₁ - xᵢ) where δᵢ ∈ [0,1]
- y = y₁ + Σᵢ δᵢ(yᵢ₊₁ - yᵢ) where yᵢ = f(xᵢ)

Binary variables z ensure the incremental property: δᵢ₊₁ ≤ zᵢ ≤ δᵢ for adjacent segments.

# Arguments
- `container::OptimizationContainer`: The [`OptimizationContainer`](@ref) to add constraints to
- `::Type{R}`: Type parameter for the original variable (x)
- `::Type{S}`: Type parameter for the approximated variable (y = f(x))
- `::Type{T}`: Type parameter for the interpolation variables (δ)
- `::Type{U}`: Type parameter for the binary interpolation variables (z)
- `::Type{V}`: Type parameter for the constraint type
- `devices`: Collection of devices (`Vector{W}` or [`InfrastructureSystems.FlattenIteratorWrapper`](@extref)`{W}`) to apply constraints to
- `dic_var_bkpts::Dict{String, Vector{Float64}}`: Breakpoints in the domain (x-coordinates) for each device
- `dic_function_bkpts::Dict{String, Vector{Float64}}`: Function values at breakpoints (y-coordinates) for each device
- `meta`: Metadata for constraint naming (default: empty)

# Type Parameters
- `R <: VariableType`: Original [`VariableType`](@ref)
- `S <: VariableType`: Approximated [`VariableType`](@ref)
- `T <: VariableType`: Interpolation [`VariableType`](@ref)
- `U <: VariableType`: Binary interpolation [`VariableType`](@ref)
- `V <: ConstraintType`: [`ConstraintType`](@ref)
- `W <: InfrastructureSystems.InfrastructureSystemsComponent`: Component type for devices (see [`InfrastructureSystems.InfrastructureSystemsComponent`](@extref))

# Notes
- Creates two types of constraints: variable interpolation and function interpolation
- Adds ordering constraints for binary variables to ensure incremental property
- All constraints are applied for each device and time step
"""
function _add_generic_incremental_interpolation_constraint!(
    container::OptimizationContainer,
    ::Type{R}, # original var : x
    ::Type{S}, # approximated var : y = f(x)
    ::Type{T}, # interpolation var : δ
    ::Type{U}, # binary interpolation var : z
    ::Type{V}, # constraint
    devices::Union{Vector{W}, IS.FlattenIteratorWrapper{W}},
    dic_var_bkpts::Dict{String, Vector{Float64}},
    dic_function_bkpts::Dict{String, Vector{Float64}};
    meta = CONTAINER_KEY_EMPTY_META,
) where {
    R <: VariableType,
    S <: VariableType,
    T <: VariableType,
    U <: VariableType,
    V <: ConstraintType,
    W <: IS.InfrastructureSystemsComponent,
}
    # Extract time steps and device names for constraint indexing
    time_steps = get_time_steps(container)
    names = [get_name(d) for d in devices]
    JuMPmodel = get_jump_model(container)

    # Retrieve all required variables from the optimization container
    x_var = get_variable(container, R, W)  # Original variable (domain of function)
    y_var = get_variable(container, S, W)  # Approximated variable (range of function)
    δ_var = get_variable(container, T, W)  # Interpolation variables (weights for segments)
    z_var = get_variable(container, U, W)  # Binary variables (ordering constraints)

    # Create containers for the two main constraint types
    # Container for variable interpolation constraints: x = x₁ + Σᵢ δᵢ(xᵢ₊₁ - xᵢ)
    const_container_var = add_constraints_container!(
        container,
        V,
        W,
        names,
        time_steps;
        meta = "$(meta)pwl_variable",
    )

    # Container for function interpolation constraints: y = y₁ + Σᵢ δᵢ(yᵢ₊₁ - yᵢ)
    const_container_function = add_constraints_container!(
        container,
        V,
        W,
        names,
        time_steps;
        meta = "$(meta)pwl_function",
    )

    # Containers for the incremental ordering constraints δᵢ₊₁ ≤ zᵢ ≤ δᵢ. These were
    # previously anonymous (built but never stored); store them so container reads
    # don't crash. The number of ordering rows varies per device, so use sparse axes.
    max_segments = isempty(names) ? 0 :
                   maximum(length(dic_var_bkpts[n]) - 1 for n in names)
    const_container_order_lb = add_constraints_container!(
        container,
        V,
        W,
        names,
        1:max(max_segments - 1, 1),
        time_steps;
        meta = "$(meta)pwl_order_lb",
        sparse = true,
    )
    const_container_order_ub = add_constraints_container!(
        container,
        V,
        W,
        names,
        1:max(max_segments - 1, 1),
        time_steps;
        meta = "$(meta)pwl_order_ub",
        sparse = true,
    )

    # Iterate over all devices to add constraints for each device and time step
    for d in devices
        name = get_name(d)
        var_bkpts = dic_var_bkpts[name]        # Breakpoints in domain (x-values)
        function_bkpts = dic_function_bkpts[name]  # Function values at breakpoints (y-values)
        num_segments = length(var_bkpts) - 1   # Number of linear segments

        for t in time_steps
            # Variable interpolation constraint: x = x₁ + Σᵢ δᵢ(xᵢ₊₁ - xᵢ)
            # This ensures the original variable is expressed as a convex combination
            # of breakpoint intervals weighted by interpolation variables
            const_container_var[name, t] = JuMP.@constraint(
                JuMPmodel,
                x_var[name, t] ==
                var_bkpts[1] + sum(
                    δ_var[name, i, t] * (var_bkpts[i + 1] - var_bkpts[i]) for
                    i in 1:num_segments
                )
            )

            # Function interpolation constraint: y = y₁ + Σᵢ δᵢ(yᵢ₊₁ - yᵢ)
            # This defines the piecewise linear approximation of the function
            const_container_function[name, t] = JuMP.@constraint(
                JuMPmodel,
                y_var[name, t] ==
                function_bkpts[1] + sum(
                    δ_var[name, i, t] * (function_bkpts[i + 1] - function_bkpts[i]) for
                    i in 1:num_segments
                )
            )

            # Incremental ordering constraints using binary variables (SOS2)
            # These ensure that δᵢ₊₁ ≤ zᵢ ≤ δᵢ, which maintains the incremental property:
            # segments must be filled in order (δ₁ before δ₂, δ₂ before δ₃, etc.)
            for i in 1:(num_segments - 1)
                # z[i] must be >= δ[i+1]: can't activate later segment without current one
                const_container_order_lb[name, i, t] =
                    JuMP.@constraint(JuMPmodel, z_var[name, i, t] >= δ_var[name, i + 1, t])
                # z[i] must be <= δ[i]: can't be more activated than current segment
                const_container_order_ub[name, i, t] =
                    JuMP.@constraint(JuMPmodel, z_var[name, i, t] <= δ_var[name, i, t])
            end
        end
    end
    # Devices have heterogeneous segment counts, so the sparse spec's nothing
    # placeholders survive for unwritten (name, i, t) combos; drop them so container
    # scans (e.g. get_constraint_numerical_bounds) don't hit JuMP.constraint_object(nothing).
    for c in (const_container_order_lb, const_container_order_ub)
        filter!(x -> x.second !== nothing, c.data)
    end
    return
end
