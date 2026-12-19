struct MockDefaultStoreProblem <: IOM.AbstractOptimizationProblem end
struct MockCustomStoreProblem <: IOM.AbstractOptimizationProblem end

IOM.prepare_time_series!(
    ::Type{<:Union{MockDefaultStoreProblem, MockCustomStoreProblem}},
    ::MockSystem,
    ::IOM.Settings,
) =
    IS.SingleTimeSeries
IOM.validate_time_series!(
    ::IOM.DecisionModel{<:Union{MockDefaultStoreProblem, MockCustomStoreProblem}},
) = nothing

function IOM.initialize_storage!(model::IOM.DecisionModel{MockCustomStoreProblem})
    model.ext["custom_storage"] = true
    return
end

function _build_store_test_model(::Type{M}) where {M}
    sys = MockSystem(100.0)
    settings = IOM.Settings(
        sys;
        horizon = Dates.Hour(1),
        resolution = Dates.Hour(1),
        time_series_cache_size = 0,
    )
    IOM.set_initial_time!(settings, Dates.DateTime(2030, 1, 1))
    model = IOM.DecisionModel{M}(
        build_mock_invest_template(),
        sys,
        settings;
        mock_model_kwargs(sys)...,
    )
    container = IOM.get_optimization_container(model)
    IOM.add_variable_container!(
        container,
        TestVariableType,
        MockThermalGen,
        ["a", "b"],
        1:1,
    )
    IOM.set_store_params!(
        IOM.get_internal(model),
        IOM.ModelStoreParams(
            1,
            1,
            Dates.Millisecond(Dates.Hour(1)),
            Dates.Millisecond(Dates.Hour(1)),
            1.0,
            IS.make_uuid(),
        ),
    )
    return model
end

@testset "initialize_storage!(model) dispatches on the problem type" begin
    key = IOM.VariableKey(TestVariableType, MockThermalGen)

    # Default: allocates through the store's own method.
    model = _build_store_test_model(MockDefaultStoreProblem)
    IOM.initialize_storage!(model)
    data = IOM.get_store(model).variables[key]
    @test collect(keys(data)) == [Dates.DateTime(2030, 1, 1)]
    @test size(data[Dates.DateTime(2030, 1, 1)]) == (2, 1)
    @test all(isnan, data[Dates.DateTime(2030, 1, 1)])

    # A problem type's method replaces the default.
    custom = _build_store_test_model(MockCustomStoreProblem)
    IOM.initialize_storage!(custom)
    @test custom.ext["custom_storage"]
    @test isempty(IOM.get_store(custom))
end

@testset "Test Model Store" begin
    @testset "DecisionModelStore round-trips a 1-D time-only result" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        index = Dates.DateTime(2024, 1, 1)
        store.variables[key] = valtype(store.variables)()

        # A result indexed only by time (no component axis) is a 1-D UnitRange
        # DenseAxisArray; write_output! must handle it without a MethodError.
        array = DenseAxisArray([1.0, 2.0, 3.0], 1:3)
        IOM.write_output!(store, :test, key, index, index, array)

        result = IOM.read_outputs(store, key; index = index)
        @test result == array
        @test axes(result) == axes(array)
    end

    @testset "DecisionModelStore stores a Vector{Int} second axis by position" begin
        store = IOM.DecisionModelStore()
        key = IOM.ExpressionKey(TestExpressionType, MockComponentType)
        index = Dates.DateTime(2024, 1, 1)
        store.expressions[key] = valtype(store.expressions)()

        array = DenseAxisArray([1.0 2.0 3.0; 4.0 5.0 6.0], ["a", "b"], [2, 5, 7])
        IOM.write_output!(store, :test, key, index, index, array)

        result = IOM.read_outputs(store, key; index = index)
        @test axes(result) == (["a", "b"], 1:3)
        @test result.data == array.data
    end

    @testset "DecisionModelStore keeps every time step of a sparse result" begin
        container = mock_output_container(1:4)
        # No entry at steps 2 and 4, so neither the gap nor the trailing step has a trace.
        key = add_sparse_variable_result!(
            container,
            Dict(("a", 1) => 1.0, ("b", 1) => 2.0, ("a", 3) => 3.0, ("b", 3) => 4.0),
            String[],
            Int[],
        )
        index = Dates.DateTime(2024, 1, 1)
        # A store that allocates only an empty slot per key, as PowerSimulations' does.
        store = IOM.DecisionModelStore()
        store.variables[key] = valtype(store.variables)()
        IOM.write_model_variable_outputs!(
            store, MockOutputModel(container), index, index, nothing,
        )

        result = IOM.read_outputs(store, key; index = index)
        @test axes(result) == (["a", "b"], 1:4)
        @test isequal(result["a", :].data, [1.0, NaN, 3.0, NaN])
        @test isequal(result["b", :].data, [2.0, NaN, 4.0, NaN])
    end

    @testset "EmulationModelStore writes a sparse result with no entry at the step" begin
        container = mock_output_container(1:1)
        key = add_sparse_variable_result!(
            container, Dict{Tuple{String, Int}, Float64}(), String[], Int[],
        )
        store = IOM.EmulationModelStore()
        params = IOM.ModelStoreParams(
            2, 1, Dates.Millisecond(Dates.Hour(1)), Dates.Millisecond(Dates.Hour(1)),
            100.0, Base.UUID(0),
        )
        IOM.initialize_storage!(store, container, params)
        IOM.write_model_variable_outputs!(
            store, MockOutputModel(container), 1, Dates.DateTime(2024, 1, 1), nothing,
        )
        @test size(IOM.read_outputs(store, key)) == (0, 2)
    end

    @testset "EmulationModelStore keeps mixed-type key columns on their labels" begin
        container = mock_output_container(1:1)
        # As tuples ("a", 2) < ("a", 10), but as encoded labels "a__10" < "a__2".
        key = add_sparse_variable_result!(
            container,
            Dict(("a", 2, 1) => 2.0, ("a", 10, 1) => 10.0),
            String[],
            Int[],
            Int[],
        )
        store = IOM.EmulationModelStore()
        params = IOM.ModelStoreParams(
            1, 1, Dates.Millisecond(Dates.Hour(1)), Dates.Millisecond(Dates.Hour(1)),
            100.0, Base.UUID(0),
        )
        IOM.initialize_storage!(store, container, params)
        IOM.write_model_variable_outputs!(
            store, MockOutputModel(container), 1, Dates.DateTime(2024, 1, 1), nothing,
        )
        result = IOM.read_outputs(store, key)
        @test result["a__2", 1] == 2.0
        @test result["a__10", 1] == 10.0
    end

    @testset "EmulationModelStore rejects columns that differ from its storage" begin
        store = IOM.EmulationModelStore()
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        storage = DenseAxisArray(fill(NaN, 2, 1), ["a", "b"], 1:1)
        IOM.set_dataset!(store.data_container, key, IOM.InMemoryDataset(storage))
        swapped = DenseAxisArray(reshape([2.0, 1.0], 2, 1), ["b", "a"], 1:1)
        @test_throws ArgumentError IOM.write_output!(
            store, :variables, key, 1, Dates.DateTime(2024, 1, 1), swapped,
        )
    end

    @testset "read_duals and read_expressions keep every time step of a sparse result" begin
        container = mock_output_container(1:3)
        jump_model = IOM.get_jump_model(container)
        x = IOM.add_variable_container!(
            container, TestVariableType, MockThermalGen, String[], Int[]; sparse = true,
        )
        floor = IOM.add_constraints_container!(
            container, TestConstraintType, MockThermalGen, String[], Int[];
            sparse = true,
        )
        total = IOM.add_expression_container!(
            container, TestExpressionType, MockThermalGen, String[], Int[];
            sparse = true,
        )
        # Only step 2 has a row; steps 1 and 3 read NaN.
        x["a", 2] = JuMP.@variable(jump_model)
        floor["a", 2] = JuMP.@constraint(jump_model, x["a", 2] >= 5.0)
        total["a", 2] = JuMP.AffExpr(0.0, x["a", 2] => 2.0)
        IOM.get_duals(container)[IOM.ConstraintKey(TestConstraintType, MockThermalGen)] =
            floor
        JuMP.@objective(jump_model, Min, x["a", 2])
        JuMP.set_optimizer(jump_model, HiGHS_optimizer)
        JuMP.optimize!(jump_model)

        duals = only(values(IOM.read_duals(container)))
        @test isequal(duals[!, "a"], [NaN, 1.0, NaN])
        expressions = only(values(IOM.read_expressions(container)))
        @test isequal(expressions[!, "a"], [NaN, 10.0, NaN])
    end

    @testset "optimizer stats are read and written the same way for every store" begin
        stats = IOM.OptimizerStats()
        for (store, index) in (
            (IOM.DecisionModelStore(), Dates.DateTime(2024, 1, 1)),
            (IOM.EmulationModelStore(), 1),
        )
            IOM.write_optimizer_stats!(store, stats, index)
            df = IOM.read_optimizer_stats(store)
            @test size(df, 1) == 1
            @test (:DateTime in propertynames(df)) == expects_datetime_column(store)
        end
    end

    @testset "optimizer stats: decision store warns and overwrites" begin
        store = IOM.DecisionModelStore()
        stats = IOM.OptimizerStats()
        t1 = Dates.DateTime(2024, 1, 1)
        t2 = Dates.DateTime(2024, 1, 2)
        IOM.write_optimizer_stats!(store, stats, t1)
        IOM.write_optimizer_stats!(store, stats, t2)
        @test IOM.read_optimizer_stats(store).DateTime ==
              collect(keys(store.optimizer_stats))
        @test_logs (:warn, r"Overwriting") IOM.write_optimizer_stats!(store, stats, t1)
        @test size(IOM.read_optimizer_stats(store), 1) == 2
    end

    @testset "optimizer stats: emulation store rejects a repeated index" begin
        store = IOM.EmulationModelStore()
        stats = IOM.OptimizerStats()
        IOM.write_optimizer_stats!(store, stats, 1)
        @test_throws ErrorException IOM.write_optimizer_stats!(store, stats, 1)
    end

    @testset "get_value does not infer Any on either store" begin
        decision_store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        decision_store.variables[key] = valtype(decision_store.variables)()
        @test (@inferred IOM.get_value(
            decision_store,
            TestVariableType,
            MockComponentType,
        )) ===
              decision_store.variables[key]

        emulation_store = IOM.EmulationModelStore()
        data = DenseAxisArray(zeros(2, 3), ["d1", "d2"], 1:3)
        IOM.set_dataset!(emulation_store.data_container, key, IOM.InMemoryDataset(data))
        @test (@inferred IOM.InMemoryDataset IOM.get_value(
            emulation_store,
            TestVariableType,
            MockComponentType,
        )).values ==
              data
    end
end

struct StepDualConstraint <: IOM.ConstraintType end

# Rows (device, time, step): time is at index position 2.
IOM.output_index(::IOM.ConstraintKey{StepDualConstraint, MockThermalGen}) =
    IOM.OutputIndex((MockThermalGen, IOM.LabelPosition("step")), 2)

struct StoreOutputModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
    store::IOM.DecisionModelStore
end
IOM.get_optimization_container(m::StoreOutputModel) = m.container
IOM.get_store(m::StoreOutputModel) = m.store
IOM.get_name(::StoreOutputModel) = :store_output_model

@testset "A dual with time at index position 2 reads back under its own labels" begin
    container = mock_output_container(1:3)
    key = IOM.ConstraintKey(StepDualConstraint, MockThermalGen)
    # The dual of row (g, t, s) is 100g + 10t + s.
    IOM.get_duals(container)[key] = DenseAxisArray(
        [100.0 * g + 10.0 * t + s for g in 1:2, t in 1:3, s in 1:2],
        ["g1", "g2"], 1:3, 1:2,
    )
    store = IOM.DecisionModelStore()
    store.duals[key] = valtype(store.duals)()
    model = StoreOutputModel(container, store)
    initial_time = DateTime(2024, 1, 1)
    IOM.write_model_dual_outputs!(store, model, initial_time, initial_time, nothing)

    # (name, step, time) => value
    expected = Dict(
        ("g1", 1, 1) => 111.0, ("g1", 1, 2) => 121.0, ("g1", 1, 3) => 131.0,
        ("g1", 2, 1) => 112.0, ("g1", 2, 2) => 122.0, ("g1", 2, 3) => 132.0,
        ("g2", 1, 1) => 211.0, ("g2", 1, 2) => 221.0, ("g2", 1, 3) => 231.0,
        ("g2", 2, 1) => 212.0, ("g2", 2, 2) => 222.0, ("g2", 2, 3) => 232.0,
    )
    df = IOM.read_dual(model, key)
    @test DataFrames.nrow(df) == 12
    @test Dict((r.name, r.name2, r.time_index) => r.value for r in eachrow(df)) ==
          expected

    timestamps = StepRange(initial_time, Dates.Millisecond(Dates.Hour(1)),
        initial_time + Dates.Hour(2))
    outputs = IOM.OptimizationProblemOutputs(
        1.0, timestamps, IS.SystemData(), IS.make_uuid(), Dict(), Dict(),
        Dict(key => df), Dict(), Dict(), DataFrames.DataFrame(),
        IOM.OptimizationContainerMetadata(), "test_model", mktempdir(), mktempdir(),
    )
    timed = @test_logs min_level = Logging.Warn IOM.read_dual(outputs, key)
    @test Dict(
        (r.name, r.name2, Dates.hour(r.DateTime) + 1) => r.value for r in eachrow(timed)
    ) == expected
end
