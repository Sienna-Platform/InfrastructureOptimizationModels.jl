function _make_dual_container(sys, time_steps)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = Dates.Hour(1),
        time_series_cache_size = 0,
    )
    container = IOM.OptimizationContainer(
        settings,
        nothing,
        MockDeterministic;
        mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(container, time_steps)
    return container
end

function _fill_constraints!(
    container,
    ::Type{C},
    names,
    time_steps;
    component = MockThermalGen,
) where {C}
    jump_model = IOM.get_jump_model(container)
    cons = IOM.add_constraints_container!(container, C, component, names, time_steps)
    for name in names, t in time_steps
        x = JuMP.@variable(jump_model)
        cons[name, t] = JuMP.@constraint(jump_model, x <= 1.0)
    end
    return
end
