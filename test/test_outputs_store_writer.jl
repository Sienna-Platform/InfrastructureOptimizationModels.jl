function _test_stats(objective, gap)
    return IOM.OptimizerStats(
        true, objective, 1, 1, 1, 0.5, 1, true, false, missing, gap, missing,
        0.7, missing, missing, missing, 0.6, 0.0, 0.0, missing, missing,
    )
end

function _test_params(num_executions::Int; horizon::Int = 3, interval::Int = 1)
    return IOM.ModelStoreParams(
        num_executions,
        horizon,
        Millisecond(Hour(interval)),
        Millisecond(Hour(1)),
        100.0,
        Base.UUID(UInt128(1)),
        IOM.OptimizationContainerMetadata(),
    )
end

function _test_decision_store()
    store = IOM.DecisionModelStore()
    key = IOM.VariableKey(TestVariableType, MockComponentType)
    key2 = IOM.VariableKey(TestVariableType2, MockComponentType)
    data = IOM.OrderedDict{DateTime, DenseAxisArray{Float64, 2}}()
    data2 = IOM.OrderedDict{DateTime, DenseAxisArray{Float64, 2}}()
    for (i, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
        data[t] = DenseAxisArray(
            i * 10.0 .+ reshape(1.0:6.0, 2, 3), ["g1", "g2"], 1:3,
        )
        data2[t] = DenseAxisArray(
            i * 10.0 .+ reshape(1.0:3.0, 1, 3), [IOM.encode_key_as_string(key2)], 1:3,
        )
    end
    store.variables[key] = data
    store.variables[key2] = data2
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.5, 0.1)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.5, missing)
    return store
end

function _test_emulation_store()
    store = IOM.EmulationModelStore()
    key = IOM.VariableKey(TestVariableType, MockComponentType)
    values = DenseAxisArray(reshape(1.0:8.0, 2, 4), ["g1", "g2"], 1:4)
    IOM.set_dataset!(store.data_container, key, IOM.InMemoryDataset(values))
    for i in 1:4
        store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
    end
    return store
end

struct NoHookTestModel <: IOM.AbstractOptimizationModel end

struct SettingsHookTestModel <: IOM.AbstractOptimizationModel
    settings::Dict{String, Any}
end

IOM.output_settings(m::SettingsHookTestModel) = m.settings

struct NoCheckTestModel <: IOM.AbstractOptimizationModel end

_noop_check(::Dict{String, Any}) = nothing
const _CHECK_CALLS = Ref(0)
function _counting_check(::Dict{String, Any})
    _CHECK_CALLS[] += 1
    return
end
_failing_check(::Dict{String, Any}) = error("test convention check failed")

struct CheckHookTestModel <: IOM.AbstractOptimizationModel
    check::Function
end

IOM.output_document_check(::NoHookTestModel) = _noop_check
IOM.output_document_check(::SettingsHookTestModel) = _noop_check
IOM.output_document_check(m::CheckHookTestModel) = m.check

const GROUP_AXIS = "MockComponentType__testvariabletype__mockcomponenttype_groups"

struct GroupsTestModel <: IOM.AbstractOptimizationModel
    groups::Set{String}
end

IOM.output_document_check(::GroupsTestModel) = _noop_check
IOM.non_component_labels(m::GroupsTestModel, ::IOM.OptimizationContainerKey) = m.groups

const _TEST_PRODUCER = IS.ProducerInfo("Test", "0.0.0", string(VERSION))

function _test_write(
    dir,
    store,
    num_executions;
    horizon::Int = 3,
    interval::Int = 1,
    model::IOM.AbstractOptimizationModel = NoHookTestModel(),
)
    mkpath(joinpath(dir, IOM.make_system_dirname(Base.UUID(UInt128(1)))))
    return IOM.write_store_outputs!(
        model,
        dir,
        "m",
        store,
        _test_params(num_executions; horizon = horizon, interval = interval),
        MockSystem(),
        IOM.Settings(
            MockSystem();
            horizon = Hour(horizon),
            interval = Hour(interval),
            resolution = Hour(1),
        ),
        _TEST_PRODUCER,
        DateTime(2024, 1, 1),
    )
end

function _test_executions(labels, steps::Int)
    return IOM.OrderedDict(
        t => DenseAxisArray(
            e * 10.0 .+
            reshape(collect(1.0:(length(labels) * steps)), length(labels), steps),
            labels,
            1:steps,
        ) for (e, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
    )
end

function _test_executions(first_labels, second_labels, steps::Int)
    n = length(first_labels) * length(second_labels) * steps
    return IOM.OrderedDict(
        t => DenseAxisArray(
            e * 10.0 .+
            reshape(collect(1.0:n), length(first_labels), length(second_labels), steps),
            first_labels,
            second_labels,
            1:steps,
        ) for (e, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
    )
end

function _write_error_message(model::IOM.AbstractOptimizationModel)
    try
        _test_write(mktempdir(), _test_decision_store(), 2; model = model)
    catch e
        return sprint(showerror, e)
    end
    return ""
end

function _trait_error_message(store)
    try
        _test_write(mktempdir(), store, 2)
    catch e
        return sprint(showerror, e)
    end
    return ""
end

struct AttachmentHookTestModel <: IOM.AbstractOptimizationModel
    fail::Bool
    payload::Vector{Float64}
end

AttachmentHookTestModel(fail::Bool) = AttachmentHookTestModel(fail, [1.0, 2.0, 3.0])

struct NoWriterAttachmentTestModel <: IOM.AbstractOptimizationModel end

IOM.output_document_check(::AttachmentHookTestModel) = _noop_check
IOM.output_document_check(::NoWriterAttachmentTestModel) = _noop_check

const _TEST_ATTACHMENT = IS.OutputAttachment(;
    name = "test_blob",
    format = "test_format",
    format_version = 1,
)

IOM.output_attachments(::AttachmentHookTestModel) = [_TEST_ATTACHMENT]
IOM.output_attachments(::NoWriterAttachmentTestModel) = [_TEST_ATTACHMENT]

function IOM.write_output_attachment!(
    group::IOM.HDF5.Group,
    m::AttachmentHookTestModel,
    ::IS.OutputAttachment,
)
    if m.fail
        error("test attachment write failed")
    end
    group["values"] = m.payload
    IOM.HDF5.attributes(group)["answer"] = 42
    return
end

function _read_test_blob(group::IOM.HDF5.Group)
    return (read(group["values"]), read(IOM.HDF5.attributes(group)["answer"]))
end

function _written_status(dir)
    return IS.get_status(IS.read_outputs_document(joinpath(dir, "outputs.json")))
end

@testset "Outputs store writer" begin
    @testset "default hooks keep the IOM settings" begin
        dir = _test_write(mktempdir(), _test_decision_store(), 2)
        entry = IS.get_models(IS.read_outputs_document(joinpath(dir, "outputs.json")))[1]
        @test sort!(collect(keys(IS.get_settings(entry)))) ==
              ["base_power", "horizon", "interval", "resolution"]
        @test IS.get_settings(entry)["base_power"] == 100.0
    end

    @testset "output_document_check default throws and names the model" begin
        err = _write_error_message(NoCheckTestModel())
        @test occursin("NoCheckTestModel", err)
        @test occursin("output_document_check", err)
    end

    @testset "output_document_check runs on the written document" begin
        _CHECK_CALLS[] = 0
        _test_write(
            mktempdir(), _test_decision_store(), 2;
            model = CheckHookTestModel(_counting_check),
        )
        @test _CHECK_CALLS[] > 0
        err = _write_error_message(CheckHookTestModel(_failing_check))
        @test occursin("test convention check failed", err)
    end

    @testset "output_settings adds scalar settings" begin
        model = SettingsHookTestModel(
            Dict{String, Any}("test_flag" => "on", "test_count" => 3),
        )
        dir = _test_write(mktempdir(), _test_decision_store(), 2; model = model)
        settings = IS.get_settings(
            IS.get_models(IS.read_outputs_document(joinpath(dir, "outputs.json")))[1],
        )
        @test settings["test_flag"] == "on"
        @test settings["test_count"] == 3
        @test settings["base_power"] == 100.0
    end

    @testset "settings key collision fails before writing" begin
        for key in ("base_power", "optimizer")
            dir = mktempdir()
            model = SettingsHookTestModel(Dict{String, Any}(key => 1.0))
            @test_throws ArgumentError _test_write(
                dir, _test_decision_store(), 2; model = model,
            )
            msg = _write_error_message(model)
            @test occursin(key, msg)
            @test occursin("SettingsHookTestModel", msg)
            @test !isfile(joinpath(dir, "outputs.json"))
            @test !isfile(joinpath(dir, "outputs.h5"))
        end
    end

    @testset "non-scalar setting fails before writing" begin
        dir = mktempdir()
        model = SettingsHookTestModel(Dict{String, Any}("test_list" => [1, 2]))
        thrown = try
            _test_write(dir, _test_decision_store(), 2; model = model)
            nothing
        catch err
            nameof(typeof(err))
        end
        @test thrown === :SchemaValidationError
        @test !isfile(joinpath(dir, "outputs.json"))
        @test !isfile(joinpath(dir, "outputs.h5"))
    end

    @testset "stats table" begin
        (table, columns) = IOM.optimizer_stats_table(
            _test_decision_store().optimizer_stats,
        )
        @test IS.get_length(table) == 2
        @test IS.table_group("m", table) == "/m/tables/optimizer_stats"
        @test [IS.get_name(c) for c in IS.get_columns(table)] == [
            "execution", "objective_value", "termination_status", "primal_status",
            "dual_status", "solve_time", "solver_solve_time", "objective_bound",
            "relative_gap",
        ]
        @test columns.execution == [1, 2]
        @test columns.objective_value == [1.5, 2.5]
        @test !IS.has_units(IS.get_columns(table)[2])
        @test IS.has_units(IS.get_columns(table)[6])
        @test IS.get_units(IS.get_columns(table)[6]) == "s"
        @test IS.get_unit_system(IS.get_columns(table)[6]) == IS.NU
        @test isnan(columns.objective_bound[1])
        @test columns.relative_gap[1] == 0.1
        @test isnan(columns.relative_gap[2])
    end

    @testset "decision round trip" begin
        dir = _test_write(mktempdir(), _test_decision_store(), 2)
        a = IS.open_outputs_reader(dir)
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test size(vals) == (3, 2, 2)
        @test vals[:, :, 2] == permutedims(20.0 .+ reshape(1.0:6.0, 2, 3))
        @test axes == ["horizon", "MockComponentType", "execution"]
        (vals2, axes2) = IS.read_dataset(a, "m", "TestVariableType2", "")
        @test size(vals2) == (3, 2)
        @test vals2[:, 1] == [11.0, 12.0, 13.0]
        @test axes2 == ["horizon", "execution"]
        @test IS.read_table(a, "m", "optimizer_stats").execution == [1, 2]
        @test IS.get_status(IS.read_outputs_document(joinpath(dir, "outputs.json"))) ==
              IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    end

    @testset "single execution decision metadata" begin
        store = _test_decision_store()
        for data in values(store.variables)
            delete!(data, DateTime(2024, 1, 2))
        end
        delete!(store.optimizer_stats, DateTime(2024, 1, 2))
        dir = _test_write(mktempdir(), store, 1)
        entry = IS.get_models(IS.read_outputs_document(joinpath(dir, "outputs.json")))[1]
        @test IS.get_name(entry) == "m"
        @test IS.get_supports_realized_values_post_calculation(entry) == false
    end

    @testset "emulation round trip" begin
        dir = _test_write(mktempdir(), _test_emulation_store(), 4)
        a = IS.open_outputs_reader(dir)
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test size(vals) == (2, 4)
        @test vals == reshape(1.0:8.0, 2, 4)
        @test axes == ["MockComponentType", "time"]
        @test length(IS.read_table(a, "m", "optimizer_stats").execution) == 4
    end

    @testset "emulation 3-D round trip" begin
        store = IOM.EmulationModelStore()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        data = reshape(collect(1.0:24.0), 2, 3, 4)
        IOM.set_dataset!(
            store.data_container,
            key,
            IOM.InMemoryDataset(
                DenseAxisArray(data, ["g1", "g2"], ["h1", "h2", "h3"], 1:4),
            ),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4))
        (vals, axes) = IS.read_dataset(
            a, "m", "TestVariableType", "MockComponentType"; meta = "MockComponentType2",
        )
        @test axes == ["MockComponentType2", "MockComponentType", "time"]
        @test size(vals) == (3, 2, 4)
        @test vals == permutedims(data, (2, 1, 3))
    end

    @testset "decision 3-D round trip" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        arrays = [
            DenseAxisArray(
                e * 100.0 .+ reshape(collect(1.0:12.0), 2, 3, 2),
                ["g1", "g2"],
                ["h1", "h2", "h3"],
                1:2,
            ) for e in 1:2
        ]
        store.variables[key] = IOM.OrderedDict(
            DateTime(2024, 1, 1) => arrays[1], DateTime(2024, 1, 2) => arrays[2],
        )
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        dir = _test_write(mktempdir(), store, 2; horizon = 2)
        (vals, axes) = IS.read_dataset(
            IS.open_outputs_reader(dir), "m", "TestVariableType", "MockComponentType";
            meta = "MockComponentType2",
        )
        @test axes == ["horizon", "MockComponentType2", "MockComponentType", "execution"]
        @test size(vals) == (2, 3, 2, 2)
        @test vals[:, :, :, 2] == permutedims(arrays[2].data, (3, 2, 1))
    end

    @testset "label only axis round trip" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType, MockLabelOnlyType)
        store.variables[key] = _test_executions(["x", "y"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        data = IS.read_axis_data(a, "m", "MockLabelOnlyType")
        @test IS.get_labels(data) == ["x" "y"]
        @test isempty(IS.get_ids(data))
        @test !IS.get_has_ids(IS.get_columns(IS.get_axis(a, "m", "MockLabelOnlyType"))[1])
    end

    @testset "per-execution scalar has no horizon axis" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store.variables[key] = _test_executions(["g1", "g2"], 1)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType2", "MockComponentType")
        @test axes == ["MockComponentType", "execution"]
        @test vals == [11.0 21.0; 12.0 22.0]
        (normal, normal_axes) =
            IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test normal_axes == ["horizon", "MockComponentType", "execution"]
        @test size(normal) == (3, 2, 2)
    end

    @testset "componentless single step key" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store.variables[key] = IOM.OrderedDict(
            DateTime(2024, 1, 1) => DenseAxisArray([11.0], 1:1),
            DateTime(2024, 1, 2) => DenseAxisArray([21.0], 1:1),
        )
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType2", "")
        @test axes == ["execution"]
        @test vals == [11.0, 21.0]
    end

    @testset "time step count mismatch fails" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store.variables[key] = _test_executions(["g1", "g2"], 2)
        message = _trait_error_message(store)
        @test occursin("TestVariableType2", message)
        @test occursin("2 time steps", message)
        @test occursin("expected 3", message)
    end

    @testset "empty sparse key is skipped with a log" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType, MockLabelOnlyType)
        store.variables[key] = IOM.OrderedDict{DateTime, DenseAxisArray{Float64, 2}}()
        no_entries =
            JuMP.Containers.SparseAxisArray(Dict{Tuple{String, String, Int}, Float64}())
        for t in (DateTime(2024, 1, 1), DateTime(2024, 1, 2))
            IOM.write_output!(store, :x, key, t, t, IOM._to_dense_output(no_entries, 1:3))
        end
        dir = mktempdir()
        @test_logs (:info, r"no elements: TestVariableType__MockLabelOnlyType") _test_write(
            dir, store, 2,
        )
        metadata = IS.get_document(IS.open_outputs_reader(dir))
        names =
            [IS.get_entry_type(d) for d in IS.get_datasets(only(IS.get_models(metadata)))]
        @test sort!(names) == ["TestVariableType", "TestVariableType2"]
    end

    @testset "key empty in some executions throws" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType, MockLabelOnlyType)
        store.variables[key] = IOM.OrderedDict{DateTime, DenseAxisArray{Float64, 2}}(
            DateTime(2024, 1, 1) => DenseAxisArray(zeros(0, 3), String[], 1:3),
            DateTime(2024, 1, 2) => DenseAxisArray(ones(2, 3), ["g1", "g2"], 1:3),
        )
        message = _trait_error_message(store)
        @test occursin("TestVariableType__MockLabelOnlyType", message)
        @test occursin("[1]", message)
    end

    @testset "empty emulation key is skipped" begin
        store = _test_emulation_store()
        key = IOM.VariableKey(TestVariableType, MockLabelOnlyType)
        values = DenseAxisArray(zeros(0, 4), String[], 1:4)
        IOM.set_dataset!(store.data_container, key, IOM.InMemoryDataset(values))
        dir = mktempdir()
        _test_write(dir, store, 4)
        metadata = IS.get_document(IS.open_outputs_reader(dir))
        names =
            [IS.get_entry_type(d) for d in IS.get_datasets(only(IS.get_models(metadata)))]
        @test names == ["TestVariableType"]
    end

    @testset "quantity kind follows the whole key" begin
        store = IOM.DecisionModelStore()
        for meta in ("q", "p")
            key = IOM.VariableKey(TestVariableType, MockLabelOnlyType, meta)
            store.variables[key] = _test_executions(["x", "y"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        dir = mktempdir()
        _test_write(dir, store, 2)
        metadata = IS.get_document(IS.open_outputs_reader(dir))
        kinds = Dict(
            IS.get_meta(d) => IS.get_quantity_kind(d) for
            d in IS.get_datasets(only(IS.get_models(metadata)))
        )
        @test kinds == Dict("q" => "ReactivePower", "p" => "ActivePower")
    end

    @testset "keys with different meta" begin
        store = IOM.DecisionModelStore()
        for meta in ("a", "b")
            key = IOM.VariableKey(TestVariableType, MockComponentType, meta)
            store.variables[key] = _test_executions(["g1", "g2"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        for meta in ("a", "b")
            (vals, _) = IS.read_dataset(
                a, "m", "TestVariableType", "MockComponentType"; meta = meta,
            )
            @test size(vals) == (3, 2, 2)
        end
    end

    @testset "pair key with meta passes validation" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
            "x",
        )
        store.variables[key] = _test_executions(["g1", "g2"], ["h1", "h2", "h3"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        (metadata, _, datasets) = IOM.outputs_metadata(
            NoHookTestModel(), "m", store, _test_params(2), MockSystem(),
            IOM.Settings(
                MockSystem(); horizon = Hour(3), interval = Hour(1),
                resolution = Hour(1),
            ),
            _TEST_PRODUCER, DateTime(2024, 1, 1),
            first(IOM.optimizer_stats_table(store.optimizer_stats)),
        )
        @test IS.get_meta(only(datasets).dataset) == "MockComponentType2_x"
        model = only(IS.get_models(metadata))
        @test IS.get_settings(model)["base_power"] == 100.0
        @test IS.get_source_data_uuid(model) == string(Base.UUID(UInt128(1)))
        @test isnothing(IS.validate_document(metadata))
    end

    @testset "type parameters keep datasets apart" begin
        function metas(keys...)
            store = IOM.DecisionModelStore()
            for key in keys
                store.variables[key] = _test_executions(["g1", "g2"], 3)
            end
            store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
            store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
            table = first(IOM.optimizer_stats_table(store.optimizer_stats))
            (metadata, _, datasets) = IOM.outputs_metadata(
                NoHookTestModel(), "m", store, _test_params(2), MockSystem(),
                IOM.Settings(
                    MockSystem(); horizon = Hour(3), interval = Hour(1),
                    resolution = Hour(1),
                ),
                _TEST_PRODUCER, DateTime(2024, 1, 1), table,
            )
            return sort!([IS.get_meta(kd.dataset) for kd in datasets])
        end
        @test metas(
            IOM.VariableKey(ParamVar{ParamMarkerA}, MockComponentType),
            IOM.VariableKey(ParamVar{ParamMarkerB}, MockComponentType),
        ) == ["ParamMarkerA", "ParamMarkerB"]
        @test metas(
            IOM.VariableKey(TestVariableType, ParamComponent{ParamMarkerA}),
            IOM.VariableKey(TestVariableType, ParamComponent{ParamMarkerB}),
        ) == ["ParamMarkerA", "ParamMarkerB"]
        @test metas(
            IOM.VariableKey(
                TestVariableType,
                IOM.ComponentPairKey{ParamComponent{ParamMarkerA}, MockComponentType2},
            ),
        ) == ["ParamMarkerA_MockComponentType2"]
        @test metas(IOM.VariableKey(TestVariableType, MockComponentType, "x")) == ["x"]
        @test metas(IOM.VariableKey(TestVariableType, MockComponentType)) == [""]
    end

    @testset "tranche column is a label axis" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        key2 = IOM.VariableKey(TestVariableType2, MockComponentType)
        executions = _test_executions(["g1", "g2"], ["t1", "t2", "t3"], 3)
        store.variables[key] = executions
        store.variables[key2] = _test_executions(["g1", "g2"], ["u1", "u2", "u3"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        snake = "testvariabletype__mockcomponenttype"
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test axes == ["horizon", snake, "MockComponentType", "execution"]
        @test size(vals) == (3, 3, 2, 2)
        @test vals[:, :, :, 2] ==
              permutedims(last(collect(values(executions))).data, (3, 2, 1))
        for (name, labels) in (
            (snake, ["t1", "t2", "t3"]),
            ("testvariabletype2__mockcomponenttype", ["u1", "u2", "u3"]),
        )
            axis = IS.get_axis(a, "m", name)
            @test typeof(axis) == IS.LabelAxis
            @test IS.axis_name(axis) == name
            @test IS.get_labels(axis) == labels
            @test IS.axis_group("m", axis) == "/m/axes/$name"
        end
        @test size(IS.read_dataset(a, "m", "TestVariableType2", "MockComponentType")[1]) ==
              (3, 3, 2, 2)
    end

    @testset "pair keys with the same first type" begin
        store = IOM.DecisionModelStore()
        for B in (MockComponentType, MockComponentType2)
            key = IOM.VariableKey(
                TestVariableType,
                IOM.ComponentPairKey{MockComponentType, B},
            )
            store.variables[key] = _test_executions(["g1", "g2"], ["h1", "h2", "h3"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        for B in ("MockComponentType", "MockComponentType2")
            (vals, _) = IS.read_dataset(
                a, "m", "TestVariableType", "MockComponentType"; meta = B,
            )
            @test size(vals) == (3, 3, 2, 2)
        end
    end

    @testset "fuel consumption is skipped with a log, legacy store keeps it" begin
        store = _test_decision_store()
        key = IOM.ExpressionKey(IOM.FuelConsumptionExpression, MockComponentType)
        store.expressions[key] = _test_executions(["g1", "g2"], 3)
        @test IOM.should_write_resulting_value(key)
        @test haskey(store.expressions, key)
        dir = mktempdir()
        @test_logs (:info, r"FuelConsumptionExpression") _test_write(dir, store, 2)
        @test haskey(store.expressions, key)
        metadata = IS.get_document(IS.open_outputs_reader(dir))
        names =
            [IS.get_entry_type(d) for d in IS.get_datasets(only(IS.get_models(metadata)))]
        @test !any(occursin("Fuel", n) for n in names)
        @test "TestVariableType" in names
    end

    @testset "systems always declare the bundle" begin
        for system_to_file in (true, false)
            store = _test_decision_store()
            table = first(IOM.optimizer_stats_table(store.optimizer_stats))
            (metadata, _, _) = IOM.outputs_metadata(
                NoHookTestModel(), "m", store, _test_params(2), MockSystem(),
                IOM.Settings(
                    MockSystem(); horizon = Hour(3), interval = Hour(1),
                    resolution = Hour(1), system_to_file = system_to_file,
                ),
                _TEST_PRODUCER, DateTime(2024, 1, 1), table,
            )
            uuid = Base.UUID(UInt128(1))
            @test IS.get_systems(metadata) ==
                  Dict(string(uuid) => IOM.make_system_dirname(uuid))
        end
    end

    @testset "rerun overwrites" begin
        dir = mktempdir()
        store = _test_decision_store()
        _test_write(dir, store, 2)
        _test_write(dir, store, 2)
        a = IS.open_outputs_reader(dir)
        @test IS.get_status(IS.get_document(a)) ==
              IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    end

    @testset "missing trait fails" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestCostVariable, MockComponentType)
        store.variables[key] =
            store.variables[IOM.VariableKey(TestVariableType, MockComponentType)]
        @test_throws ArgumentError _test_write(mktempdir(), store, 2)
        @test occursin("TestCostVariable", _trait_error_message(store))
    end

    @testset "default hooks declare no attachment" begin
        dir = _test_write(mktempdir(), _test_decision_store(), 2)
        entry = IS.get_models(IS.read_outputs_document(joinpath(dir, "outputs.json")))[1]
        @test isempty(IS.get_attachments(entry))
    end

    @testset "attachment round trip" begin
        for (store, n) in ((_test_decision_store(), 2), (_test_emulation_store(), 4))
            dir = _test_write(mktempdir(), store, n; model = AttachmentHookTestModel(false))
            a = IS.open_outputs_reader(dir)
            entry = IS.get_models(IS.get_document(a))[1]
            @test [IS.get_name(x) for x in IS.get_attachments(entry)] == ["test_blob"]
            @test IS.get_format(only(IS.get_attachments(entry))) == "test_format"
            @test IS.open_attachment(_read_test_blob, a, "m", "test_blob") ==
                  ([1.0, 2.0, 3.0], 42)
            @test _written_status(dir) == IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
        end
    end

    @testset "attachment write error marks the run FAILED" begin
        dir = mktempdir()
        @test_throws ErrorException _test_write(
            dir, _test_decision_store(), 2; model = AttachmentHookTestModel(true),
        )
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "declared attachment without a writer fails" begin
        dir = mktempdir()
        model = NoWriterAttachmentTestModel()
        @test_throws ArgumentError _test_write(
            dir,
            _test_decision_store(),
            2;
            model = model,
        )
        msg = _write_error_message(model)
        @test occursin("test_blob", msg)
        @test occursin("NoWriterAttachmentTestModel", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "rerun with attachment overwrites" begin
        dir = mktempdir()
        model = AttachmentHookTestModel(false)
        _test_write(dir, _test_decision_store(), 2; model = model)
        second = AttachmentHookTestModel(false, [4.0, 5.0])
        _test_write(dir, _test_decision_store(), 2; model = second)
        a = IS.open_outputs_reader(dir)
        @test IS.open_attachment(_read_test_blob, a, "m", "test_blob") ==
              ([4.0, 5.0], 42)
        @test _written_status(dir) == IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    end

    @testset "non_component_labels default is empty" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        @test IOM.non_component_labels(NoHookTestModel(), key) == Set{String}()
        @test IOM.non_component_labels(nothing, key) == Set{String}()
    end

    @testset "a model with no matching labels keeps one dataset" begin
        for groups in (Set{String}(), Set(["other"]))
            store = _test_decision_store()
            dir = _test_write(
                mktempdir(), store, 2; model = GroupsTestModel(groups),
            )
            datasets = IS.get_datasets(
                only(IS.get_models(IS.get_document(IS.open_outputs_reader(dir)))),
            )
            @test length(datasets) == 2
            @test !any(endswith(IS.get_meta(d), "groups") for d in datasets)
        end
    end

    @testset "non-component rows go to a groups dataset" begin
        labels = ["g1", "grpA", "g2", "grpB"]
        model = GroupsTestModel(Set(["grpA", "grpB"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.DecisionModelStore()
        executions = _test_executions(labels, 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        entry = only(IS.get_models(IS.get_document(a)))
        @test length(IS.get_datasets(entry)) == 2
        arrays = collect(values(executions))
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test axes == ["horizon", "MockComponentType", "execution"]
        @test size(vals) == (3, 2, 2)
        (gvals, gaxes) = IS.read_dataset(
            a, "m", "TestVariableType", "MockComponentType"; meta = "groups",
        )
        @test gaxes == ["horizon", GROUP_AXIS, "execution"]
        @test size(gvals) == (3, 2, 2)
        for (e, array) in enumerate(arrays)
            @test vals[:, :, e] == permutedims(array.data[[1, 3], :])
            @test gvals[:, :, e] == permutedims(array.data[[2, 4], :])
        end
        component_data = IS.read_axis_data(a, "m", "MockComponentType")
        @test IS.get_labels(component_data) == ["g1" "g2"]
        @test IS.get_ids(component_data) == [1 2]
        group_data = IS.read_axis_data(a, "m", GROUP_AXIS)
        @test IS.get_labels(group_data) == ["grpA" "grpB"]
        @test isempty(IS.get_ids(group_data))
        group_axis = IS.get_axis(a, "m", GROUP_AXIS)
        @test typeof(group_axis) == IS.ComponentAxis
        @test !IS.get_has_ids(only(IS.get_columns(group_axis)))
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "groups meta joins with the key meta" begin
        labels = ["g1", "grpA"]
        model = GroupsTestModel(Set(["grpA"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType, "x")
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions(labels, 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        metas = sort!([
            IS.get_meta(d) for
            d in IS.get_datasets(only(IS.get_models(IS.get_document(a))))
        ])
        @test metas == ["x", "x_groups"]
    end

    @testset "groups dataset with a tranche axis" begin
        labels = ["g1", "grpA", "g2"]
        model = GroupsTestModel(Set(["grpA"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.DecisionModelStore()
        executions = _test_executions(labels, ["t1", "t2"], 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        snake = "testvariabletype__mockcomponenttype"
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test axes == ["horizon", snake, "MockComponentType", "execution"]
        (gvals, gaxes) = IS.read_dataset(
            a, "m", "TestVariableType", "MockComponentType"; meta = "groups",
        )
        @test gaxes == ["horizon", snake, GROUP_AXIS, "execution"]
        last_data = last(collect(values(executions))).data
        @test vals[:, :, :, 2] == permutedims(last_data[[1, 3], :, :], (3, 2, 1))
        @test gvals[:, :, :, 2] == permutedims(last_data[[2], :, :], (3, 2, 1))
    end

    @testset "emulation store splits the same way" begin
        labels = ["g1", "grpA", "g2"]
        model = GroupsTestModel(Set(["grpA"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.EmulationModelStore()
        data = reshape(collect(1.0:12.0), 3, 4)
        IOM.set_dataset!(
            store.data_container, key,
            IOM.InMemoryDataset(DenseAxisArray(data, labels, 1:4)),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4; model = model))
        (vals, axes) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test axes == ["MockComponentType", "time"]
        @test vals == data[[1, 3], :]
        (gvals, gaxes) = IS.read_dataset(
            a, "m", "TestVariableType", "MockComponentType"; meta = "groups",
        )
        @test gaxes == [GROUP_AXIS, "time"]
        @test gvals == data[[2], :]
    end

    @testset "emulation 3-D slices the first component axis" begin
        model = GroupsTestModel(Set(["grpA"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.EmulationModelStore()
        data = reshape(collect(1.0:36.0), 3, 3, 4)
        IOM.set_dataset!(
            store.data_container,
            key,
            IOM.InMemoryDataset(
                DenseAxisArray(data, ["g1", "grpA", "g2"], ["t1", "t2", "t3"], 1:4),
            ),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4; model = model))
        (vals, _) = IS.read_dataset(a, "m", "TestVariableType", "MockComponentType")
        @test vals == permutedims(data[[1, 3], :, :], (2, 1, 3))
        (gvals, _) = IS.read_dataset(
            a, "m", "TestVariableType", "MockComponentType"; meta = "groups",
        )
        @test gvals == permutedims(data[[2], :, :], (2, 1, 3))
    end

    @testset "only group rows leaves the groups dataset" begin
        model = GroupsTestModel(Set(["grpA", "grpB"]))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions(["grpA", "grpB"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        datasets = IS.get_datasets(only(IS.get_models(IS.get_document(a))))
        @test [IS.get_meta(d) for d in datasets] == ["groups"]
    end

    @testset "pair key with non-component labels throws" begin
        model = GroupsTestModel(Set(["grpA"]))
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        store = IOM.DecisionModelStore()
        store.variables[key] =
            _test_executions(["g1", "grpA"], ["h1", "h2", "h3"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        err = try
            _test_write(mktempdir(), store, 2; model = model)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("pair key", err)
        @test occursin("TestVariableType", err)
    end
end
