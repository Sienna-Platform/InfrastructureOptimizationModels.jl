period_index_allocs(tm, t) = @allocated IOM.get_period_index(tm, t)

expects_datetime_column(::IOM.AbstractModelStore) = true
expects_datetime_column(::IOM.EmulationModelStore) = false

function set_built_for_recurrent_solves!(container::IOM.OptimizationContainer, val::Bool)
    container.built_for_recurrent_solves = val
    return
end

# A model holding only an optimization container, for driving the store write loops
# without a template. `check_output_traits` resolves labels in its mock system.
struct MockOutputModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
end
IOM.get_optimization_container(model::MockOutputModel) = model.container
IOM.get_name(::MockOutputModel) = :mock_output_model
IOM.get_system(::MockOutputModel) = MockSystem(100.0)

function mock_output_container(time_steps::UnitRange{Int})
    sys = MockSystem(100.0)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(length(time_steps)),
        resolution = Dates.Hour(1),
        time_series_cache_size = 0,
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

# A sparse variable result with empty axes `axs` whose solved values are `values`.
function add_sparse_variable_result!(
    container::IOM.OptimizationContainer,
    values::Dict{<:Tuple, Float64},
    axs...,
)
    key = IOM.VariableKey(TestVariableType, MockThermalGen)
    variables = IOM.add_variable_container!(
        container, TestVariableType, MockThermalGen, axs...; sparse = true,
    )
    jump_model = IOM.get_jump_model(container)
    for k in keys(values)
        variables[k...] = JuMP.@variable(jump_model)
    end
    container.primal_values_cache.variables_cache[key] = SparseAxisArray(values)
    return key
end
