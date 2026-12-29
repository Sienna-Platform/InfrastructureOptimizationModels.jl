"""
Convert the internal `Dates.Millisecond` interval (where `UNSET_INTERVAL` means
unset) to the `Union{Nothing, Dates.Period}` form the IS / PSY time-series API
expects.
"""
_to_is_interval(interval::Dates.Millisecond) =
    interval == UNSET_INTERVAL ? nothing : interval

"""
Convert the internal `Dates.Millisecond` resolution (where `UNSET_RESOLUTION`
means unset) to the `Union{Nothing, Dates.Period}` form the IS / PSY
time-series API expects.
"""
_to_is_resolution(resolution::Dates.Millisecond) =
    resolution == UNSET_RESOLUTION ? nothing : resolution

function get_available_components(
    model::AbstractNetworkModel,
    ::Type{T},
    sys::IS.InfrastructureSystemsContainer,
) where {T <: IS.InfrastructureSystemsComponent}
    subsystem = get_subsystem(model)
    return get_subsystem_components(T, sys; subsystem_name = subsystem)
end

# Error defaults. A downstream package implements these methods for its system type.
function get_available_components(
    ::DeviceModel{T, F},
    sys::IS.InfrastructureSystemsContainer,
) where {T <: IS.InfrastructureSystemsComponent, F <: AbstractDeviceFormulation}
    error(
        "`get_available_components` not implemented for device model $T, formulation $F " *
        "and system $(typeof(sys)). Implement it in the downstream package (e.g. POM).",
    )
end

function get_available_components(
    ::ServiceModel{T, F},
    sys::IS.InfrastructureSystemsContainer,
) where {T <: IS.InfrastructureSystemsComponent, F}
    error(
        "`get_available_components` not implemented for service model $T, formulation $F " *
        "and system $(typeof(sys)). Implement it in the downstream package (e.g. POM).",
    )
end

##################################################
########### Cost Function Utilities ##############
##################################################

"""
Proportional (slope) cost coefficient normalized to system base. `units_scaling_multiplier`
is the system base power expressed in the power units of the cost curve.
"""
get_proportional_cost_per_system_unit(
    cost_term::Float64,
    units_scaling_multiplier::Float64,
) = IS.convert_cost_coefficient(cost_term, units_scaling_multiplier)

"""
Quadratic cost coefficient normalized to system base. `units_scaling_multiplier` is the
system base power expressed in the power units of the cost curve.
"""
get_quadratic_cost_per_system_unit(
    cost_term::Float64,
    units_scaling_multiplier::Float64,
) = IS.convert_cost_coefficient(cost_term, units_scaling_multiplier, 2)

"""
[`InfrastructureSystems.PiecewiseLinearData`](@extref) normalized to system base. x-coords
(power) rescale as power values; y-coords (`\$/h`) are invariant under power-base changes.
"""
function get_piecewise_pointcurve_per_system_unit(
    cost_component::IS.PiecewiseLinearData,
    units_scaling_multiplier::Float64,
)
    if isone(units_scaling_multiplier)
        return cost_component
    end
    x_ratio = IS.convert_cost_coefficient(1.0, units_scaling_multiplier, -1)
    points = cost_component.points
    points_normalized = similar(points)
    for (ix, point) in enumerate(points)
        points_normalized[ix] = (x = point.x * x_ratio, y = point.y)
    end
    return IS.PiecewiseLinearData(points_normalized)
end

"""
[`InfrastructureSystems.PiecewiseStepData`](@extref) normalized to system base. x-coords
rescale as power values; y-coords are \$ per unit of x and rescale by the inverse ratio.
"""
function get_piecewise_curve_per_system_unit(
    cost_component::IS.PiecewiseStepData,
    units_scaling_multiplier::Float64,
)
    if isone(units_scaling_multiplier)
        return cost_component
    end
    return IS.PiecewiseStepData(
        get_piecewise_curve_per_system_unit(
            IS.get_x_coords(cost_component),
            IS.get_y_coords(cost_component),
            units_scaling_multiplier,
        )...,
    )
end

function get_piecewise_curve_per_system_unit(
    x_coords::AbstractVector,
    y_coords::AbstractVector,
    units_scaling_multiplier::Float64,
)
    # A curve on the system base needs no copy. The result shares memory with the input.
    if isone(units_scaling_multiplier)
        return x_coords, y_coords
    end
    x_ratio = IS.convert_cost_coefficient(1.0, units_scaling_multiplier, -1)
    y_ratio = IS.convert_cost_coefficient(1.0, units_scaling_multiplier, 1)
    return x_coords .* x_ratio, y_coords .* y_ratio
end

is_time_variant(x) = IS.is_time_series_backed(x)

function get_forecast_intervals(sys::IS.InfrastructureSystemsContainer)
    table = get_forecast_summary_table(sys)
    return Set(row.interval for row in eachrow(table) if row.interval !== nothing)
end

function auto_transform_time_series!(
    sys::IS.InfrastructureSystemsContainer,
    settings::Settings,
)
    model_interval = get_interval(settings)
    model_horizon = get_horizon(settings)
    if model_interval == UNSET_INTERVAL || model_horizon == UNSET_HORIZON
        return
    end

    counts = get_time_series_counts(sys)
    if counts.static_time_series_count < 1
        return
    end
    if counts.forecast_count > 0 && model_interval in get_forecast_intervals(sys)
        return
    end

    model_resolution = get_resolution(settings)
    resolution_kwarg =
        model_resolution == UNSET_RESOLUTION ? (;) : (; resolution = model_resolution)

    @info "Auto-transforming SingleTimeSeries to DeterministicSingleTimeSeries" horizon =
        Dates.canonicalize(model_horizon) interval = Dates.canonicalize(model_interval)
    transform_single_time_series!(
        sys,
        model_horizon,
        model_interval;
        delete_existing = false,
        resolution_kwarg...,
    )
    return
end
