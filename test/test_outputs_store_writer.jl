function _test_stats(objective, gap)
    return IOM.OptimizerStats(
        true, objective, 1, 1, 1, 0.5, 1, true, false, missing, gap, missing,
        0.7, missing, missing, missing, 0.6, 0.0, 0.0, missing, missing,
    )
end

function _test_params(
    num_executions::Int;
    horizon::Int = 3,
    interval::Int = 1,
    resolution::Dates.Period = Hour(1),
)
    return IOM.ModelStoreParams(
        num_executions,
        horizon,
        Millisecond(Hour(interval)),
        Millisecond(resolution),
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

struct WriterBoundConstraint <: IOM.ConstraintType end
IOM.output_unit_system(::Type{WriterBoundConstraint}) = IS.SU
IOM.quantity_kind(::Type{WriterBoundConstraint}) = "ActivePower"
IOM.output_value_factor(::Type{WriterBoundConstraint}) = 1.0
IOM.dual_scales_with_resolution(::Type{WriterBoundConstraint}) = false

struct EntityTestVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{EntityTestVariable}) = IS.SU
IOM.quantity_kind(::Type{EntityTestVariable}) = "ActivePower"
IOM.output_value_factor(::Type{EntityTestVariable}) = 1.0

const _TEST_SERVICE = MockReserve{MockUp}(
    "Reg_Up",
    1.0,
    Any[],
    IS.InfrastructureSystemsInternal(; id = 42),
)

function IOM.output_key_meaning(
    ::Any,
    ::IOM.VariableKey{EntityTestVariable, MockComponentType},
)
    return IOM.KeyEntityQualifiers(_TEST_SERVICE, Dict{String, String}())
end

function IOM.output_key_meaning(
    ::Any,
    ::IOM.VariableKey{ParamVar{D}, MockComponentType},
) where {D}
    return IOM.KeyQualifiers(Dict("marker" => lowercase(string(nameof(D)))))
end

struct TrancheVariable <: IOM.VariableType end
struct TrancheVariable2 <: IOM.VariableType end
for T in (TrancheVariable, TrancheVariable2)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
IOM.output_index(::IOM.VariableKey{TrancheVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
IOM.output_index(::IOM.VariableKey{TrancheVariable2, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche_2")), 3)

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

"""
A model whose `output_aggregate_rows` gives `rows[position]` and whose `output_part_rows`
gives `parts[position]`, and the defaults elsewhere.
"""
struct AggregateTestModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
    rows::Dict{Int, IOM.AggregateRows}
    parts::Dict{Int, IOM.PartRows}
end

AggregateTestModel(
    container::IOM.OptimizationContainer,
    rows::Dict{Int, IOM.AggregateRows},
) =
    AggregateTestModel(container, rows, Dict{Int, IOM.PartRows}())

AggregateTestModel(rows::Dict{Int, IOM.AggregateRows}) =
    AggregateTestModel(mock_output_container(1:3), rows)
IOM.get_name(::AggregateTestModel) = :aggregate_test_model

AggregateTestModel(rows::Dict{Int, IOM.AggregateRows}, parts::Dict{Int, IOM.PartRows}) =
    AggregateTestModel(mock_output_container(1:3), rows, parts)

IOM.get_optimization_container(m::AggregateTestModel) = m.container
IOM.output_document_check(::AggregateTestModel) = _noop_check
IOM.get_system(::AggregateTestModel) = MockSystem()

function IOM.output_aggregate_rows(
    m::AggregateTestModel,
    key::IOM.OptimizationContainerKey,
    position::Int,
)
    if haskey(m.rows, position)
        return m.rows[position]
    end
    return IOM.output_aggregate_rows(nothing, key, position)
end

function IOM.output_part_rows(
    m::AggregateTestModel,
    key::IOM.OptimizationContainerKey,
    position::Int,
)
    if haskey(m.parts, position)
        return m.parts[position]
    end
    return IOM.output_part_rows(nothing, key, position)
end

_aggregate_rows(axis::String, members::Pair...) = IOM.AggregateRows(
    axis,
    Dict{String, Vector{IS.InfrastructureSystemsType}}(members...),
)

const _GROUP_MEMBERS = Dict(
    "grpA" => IS.InfrastructureSystemsType[
        MockAggregateMember(501),
        MockAggregateMember(502),
    ],
    "grpB" => IS.InfrastructureSystemsType[MockAggregateMember(503)],
)

"A model whose first index position has the aggregate rows `labels` on `branch_aggregates`."
function _groups_model(labels::String...)
    return AggregateTestModel(
        Dict(
            1 => _aggregate_rows(
                "branch_aggregates",
                (l => _GROUP_MEMBERS[l] for l in labels)...,
            ),
        ),
    )
end

const _TEST_PRODUCER = IS.ProducerInfo("Test", "0.0.0", string(VERSION))

function _test_write(
    dir,
    store,
    num_executions;
    horizon::Int = 3,
    interval::Int = 1,
    model::IOM.AbstractOptimizationModel = NoHookTestModel(),
    resolution::Dates.Period = Hour(1),
)
    mkpath(joinpath(dir, IOM.make_system_dirname(Base.UUID(UInt128(1)))))
    _register_dense_keys!(model, store)
    return IOM.write_store_outputs!(
        model,
        dir,
        "m",
        store,
        _test_params(
            num_executions;
            horizon = horizon,
            interval = interval,
            resolution = resolution,
        ),
        MockSystem(),
        IOM.Settings(
            MockSystem();
            horizon = resolution * horizon,
            interval = Hour(interval),
            resolution = resolution,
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

"Return the `ArgumentError` message of writing `store` for `model`, or an empty string."
function _argument_error_message(dir, store, num_executions, model)
    try
        _test_write(dir, store, num_executions; model = model)
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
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

# These models share one container. `_test_write` adds a dense array for each key of the
# store that it does not hold, so every key of the store is in the container of its model.
const _EMPTY_CONTAINER = mock_output_container(1:3)
const _BARE_TEST_MODELS = Union{
    NoHookTestModel,
    SettingsHookTestModel,
    NoCheckTestModel,
    CheckHookTestModel,
    AttachmentHookTestModel,
    NoWriterAttachmentTestModel,
}
IOM.get_optimization_container(::_BARE_TEST_MODELS) = _EMPTY_CONTAINER
IOM.get_name(::_BARE_TEST_MODELS) = :bare_test_model

_container_entry(::IOM.ParameterKey, array) = IOM.ParameterContainer(array, array)
_container_entry(::IOM.OptimizationContainerKey, array) = array

_register_dense_keys!(::IOM.AbstractOptimizationModel, ::Any) = nothing
_register_dense_keys!(::_BARE_TEST_MODELS, store) =
    _add_store_keys!(_EMPTY_CONTAINER, store)
_register_dense_keys!(m::AggregateTestModel, store) = _add_store_keys!(m.container, store)

function _add_store_keys!(container::IOM.OptimizationContainer, store)
    for field in IOM.STORE_CONTAINERS
        entries = getfield(container, field)
        for key in Base.keys(IOM.get_data_field(store, field))
            arrays = IOM.store_arrays(store, key)
            if !haskey(entries, key) && !isempty(arrays)
                entries[key] = _container_entry(key, first(arrays))
            end
        end
    end
    return
end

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

"Read the dataset that the key `key` writes in the model `m`."
_read_key(reader, key::IOM.OptimizationContainerKey) =
    IS.read_dataset(reader, "m", IOM.encode_key_as_string(key))

"Return the names of the datasets of the model `m`, in document order."
_dataset_names(a) = String[
    IS.get_name(d) for d in IS.get_datasets(only(IS.get_models(IS.get_document(a))))
]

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
        name =
            IOM.encode_key_as_string(IOM.VariableKey(TestVariableType, MockComponentType))
        @test name == "TestVariableType__MockComponentType"
        d = IS.get_dataset(IS.get_model(a, "m"), name)
        @test IS.get_entry_type(d) == "TestVariableType"
        @test IS.get_annotations(d) == Dict("container" => "variables")
        @test isempty(IS.get_qualifiers(d))
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test size(vals) == (3, 2, 2)
        @test vals[:, :, 2] == permutedims(20.0 .+ reshape(1.0:6.0, 2, 3))
        @test axes == ["horizon", "MockComponentType", "execution"]
        axis_data = IS.read_axis_data(a, "m", "MockComponentType")
        @test IS.get_labels(axis_data) == ["g1" "g2"]
        @test vec(IS.get_ids(axis_data)) ==
              first(IS.resolve_ids_and_names(MockSystem(), MockComponentType, ["g1", "g2"]))
        (vals2, axes2) = IS.read_dataset(a, "m", "TestVariableType2__MockComponentType")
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
        (vals, axes) = _read_key(a, IOM.VariableKey(TestVariableType, MockComponentType))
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
        (vals, axes) = _read_key(a, key)
        @test axes == ["MockComponentType", "MockComponentType2", "time"]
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
        (vals, axes) = _read_key(IS.open_outputs_reader(dir), key)
        @test axes == ["horizon", "MockComponentType", "MockComponentType2", "execution"]
        @test size(vals) == (2, 3, 2, 2)
        @test vals[:, :, :, 2] == permutedims(arrays[2].data, (3, 2, 1))
    end

    @testset "a key whose rows have no ids fails" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TestVariableType, MockLabelOnlyType)
        store.variables[key] = _test_executions(["x", "y"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        dir = mktempdir()
        @test_throws ArgumentError _test_write(dir, store, 2)
        message = _trait_error_message(store)
        @test occursin("Model m, dataset $(IOM.encode_key_as_string(key))", message)
        @test occursin("MockLabelOnlyType", message)
        @test !isfile(joinpath(dir, "outputs.json"))
    end

    @testset "per-execution scalar has no horizon axis" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store.variables[key] = _test_executions(["g1", "g2"], 1)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        (vals, axes) = _read_key(a, key)
        @test axes == ["MockComponentType", "execution"]
        @test vals == [11.0 21.0; 12.0 22.0]
        (normal, normal_axes) =
            _read_key(a, IOM.VariableKey(TestVariableType, MockComponentType))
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
        (vals, axes) = _read_key(a, key)
        @test axes == ["execution"]
        @test vals == [11.0, 21.0]
    end

    @testset "time step count mismatch fails" begin
        store = _test_decision_store()
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store.variables[key] = _test_executions(["g1", "g2"], 2)
        message = _trait_error_message(store)
        @test occursin("Model m, key $(IOM.encode_key_as_string(key))", message)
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
        @test occursin("Model m, key TestVariableType__MockLabelOnlyType", message)
        @test occursin("[1]", message)
    end

    @testset "a componentless key with an entity fails naming the model" begin
        store = _test_decision_store()
        key = IOM.VariableKey(EntityTestVariable, MockComponentType)
        store.variables[key] = IOM.OrderedDict(
            DateTime(2024, 1, 1) => DenseAxisArray([1.0, 2.0, 3.0], 1:3),
            DateTime(2024, 1, 2) => DenseAxisArray([4.0, 5.0, 6.0], 1:3),
        )
        message = _trait_error_message(store)
        @test occursin("Model m, key $(IOM.encode_key_as_string(key))", message)
        @test occursin("no component axis", message)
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
            key = IOM.VariableKey(TestVariableType, MockComponentType2, meta)
            store.variables[key] = _test_executions(["x1", "x2"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        dir = mktempdir()
        _test_write(dir, store, 2)
        metadata = IS.get_document(IS.open_outputs_reader(dir))
        kinds = Dict(
            IS.get_qualifiers(d)["power"] => IS.get_quantity_kind(d) for
            d in IS.get_datasets(only(IS.get_models(metadata)))
        )
        @test kinds == Dict("reactive" => "ReactivePower", "active" => "ActivePower")
    end

    @testset "keys with different meta" begin
        store = IOM.DecisionModelStore()
        bound_keys = [
            IOM.ConstraintKey(WriterBoundConstraint, MockComponentType, meta) for
            meta in ("lb", "ub")
        ]
        for key in bound_keys
            store.duals[key] = _test_executions(["g1", "g2"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        entry = only(IS.get_models(IS.get_document(a)))
        qualifiers = Dict(
            IS.get_name(d) => IS.get_qualifiers(d) for d in IS.get_datasets(entry)
        )
        @test qualifiers == Dict(
            IOM.encode_key_as_string(bound_keys[1]) => Dict("bound" => "lower"),
            IOM.encode_key_as_string(bound_keys[2]) => Dict("bound" => "upper"),
        )
        for key in bound_keys
            (vals, _) = IS.read_dataset(a, "m", IOM.encode_key_as_string(key))
            @test size(vals) == (3, 2, 2)
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "an entity key adds a column" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(EntityTestVariable, MockComponentType)
        executions = _test_executions(["g1", "g2"], 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        service_type = string(nameof(typeof(_TEST_SERVICE)))
        axis_name = service_type * "__MockComponentType"
        axis = IS.get_axis(a, "m", axis_name)
        @test [IS.get_component_type(c) for c in IS.get_columns(axis)] ==
              [service_type, "MockComponentType"]
        axis_data = IS.read_axis_data(a, "m", axis_name)
        @test all(==(IS.get_id(_TEST_SERVICE)), IS.get_ids(axis_data)[1, :])
        @test IS.get_ids(axis_data)[2, :] == [1, 2]
        @test IS.get_labels(axis_data) == ["Reg_Up" "Reg_Up"; "g1" "g2"]
        name = IOM.encode_key_as_string(key)
        @test isempty(IS.get_qualifiers(IS.get_dataset(IS.get_model(a, "m"), name)))
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["horizon", axis_name, "execution"]
        @test vals[:, :, 2] == permutedims(last(collect(values(executions))).data)
    end

    @testset "an undeclared meta fails before the solve" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType, "zz")
        err = try
            IOM.check_output_traits([key], MockOutputModel(mock_output_container(1:1)))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test startswith(err.msg, "Model mock_output_model:")
        @test occursin(IOM.encode_key_as_string(key), err.msg)
        @test occursin("output_key_meaning", err.msg)
        store = _test_decision_store()
        store.variables[key] = _test_executions(["g1", "g2"], 3)
        @test occursin(
            "Model bare_test_model, key $(IOM.encode_key_as_string(key))",
            _trait_error_message(store),
        )
    end

    @testset "pair key with meta passes validation" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
            "lb",
        )
        store.variables[key] = _test_executions(["g1", "g2"], ["h1", "h2", "h3"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        _register_dense_keys!(NoHookTestModel(), store)
        (metadata, _, datasets) = IOM.outputs_metadata(
            NoHookTestModel(), "m", store, _test_params(2), MockSystem(),
            IOM.Settings(
                MockSystem(); horizon = Hour(3), interval = Hour(1),
                resolution = Hour(1),
            ),
            _TEST_PRODUCER, DateTime(2024, 1, 1),
            first(IOM.optimizer_stats_table(store.optimizer_stats)),
        )
        dataset = only(datasets).dataset
        @test IS.get_name(dataset) == IOM.encode_key_as_string(key)
        @test IS.get_qualifiers(dataset) == Dict("bound" => "lower")
        model = only(IS.get_models(metadata))
        @test IS.get_settings(model)["base_power"] == 100.0
        @test IS.get_source_data_uuid(model) == string(Base.UUID(UInt128(1)))
        @test isnothing(IS.validate_document(metadata))
    end

    @testset "type parameters keep datasets apart" begin
        function written(keys...)
            store = IOM.DecisionModelStore()
            for key in keys
                store.variables[key] = _test_executions(["g1", "g2"], 3)
            end
            return _written_datasets(store)
        end
        function written_pair(key)
            store = IOM.DecisionModelStore()
            store.variables[key] = _test_executions(["g1", "g2"], ["h1", "h2", "h3"], 3)
            return _written_datasets(store)
        end
        function _written_datasets(store)
            store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
            store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
            table = first(IOM.optimizer_stats_table(store.optimizer_stats))
            _register_dense_keys!(NoHookTestModel(), store)
            (metadata, _, datasets) = IOM.outputs_metadata(
                NoHookTestModel(), "m", store, _test_params(2), MockSystem(),
                IOM.Settings(
                    MockSystem(); horizon = Hour(3), interval = Hour(1),
                    resolution = Hour(1),
                ),
                _TEST_PRODUCER, DateTime(2024, 1, 1), table,
            )
            return Dict(
                IS.get_name(kd.dataset) => IS.get_qualifiers(kd.dataset) for kd in datasets
            )
        end
        named(pairs...) =
            Dict(IOM.encode_key_as_string(key) => q for (key, q) in pairs)
        entry_a = IOM.VariableKey(ParamVar{ParamMarkerA}, MockComponentType)
        entry_b = IOM.VariableKey(ParamVar{ParamMarkerB}, MockComponentType)
        @test written(entry_a, entry_b) == named(
            entry_a => Dict("marker" => "parammarkera"),
            entry_b => Dict("marker" => "parammarkerb"),
        )
        component_a = IOM.VariableKey(TestVariableType, SameNameComponent{ParamMarkerA})
        component_b = IOM.VariableKey(TestVariableType, SameNameComponent{ParamMarkerB})
        @test written(component_a, component_b) == named(
            component_a => Dict{String, String}(),
            component_b => Dict{String, String}(),
        )
        pair = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{ParamComponent{ParamMarkerA}, MockComponentType2},
        )
        @test written_pair(pair) == named(pair => Dict{String, String}())
        upper = IOM.VariableKey(TestVariableType, MockComponentType, "ub")
        @test written(upper) == named(upper => Dict("bound" => "upper"))
        plain = IOM.VariableKey(TestVariableType, MockComponentType)
        @test written(plain) == named(plain => Dict{String, String}())
        @test_throws ArgumentError written(
            IOM.VariableKey(ParamVar{ParamMarkerA}, MockComponentType2),
        )
    end

    @testset "tranche column is a label axis" begin
        store = IOM.DecisionModelStore()
        key = IOM.VariableKey(TrancheVariable, MockComponentType)
        key2 = IOM.VariableKey(TrancheVariable2, MockComponentType)
        executions = _test_executions(["g1", "g2"], ["t1", "t2", "t3"], 3)
        store.variables[key] = executions
        store.variables[key2] = _test_executions(["g1", "g2"], ["u1", "u2", "u3"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        snake = "tranche"
        (vals, axes) = _read_key(a, key)
        @test axes == ["horizon", snake, "MockComponentType", "execution"]
        @test size(vals) == (3, 3, 2, 2)
        @test vals[:, :, :, 2] ==
              permutedims(last(collect(values(executions))).data, (3, 2, 1))
        for (name, labels) in (
            (snake, ["t1", "t2", "t3"]),
            ("tranche_2", ["u1", "u2", "u3"]),
        )
            axis = IS.get_axis(a, "m", name)
            @test typeof(axis) == IS.LabelAxis
            @test IS.axis_name(axis) == name
            @test IS.get_labels(axis) == labels
            @test IS.axis_group("m", axis) == "/m/axes/$name"
        end
        @test size(_read_key(a, key2)[1]) == (3, 3, 2, 2)
    end

    @testset "pair keys with the same first type" begin
        store = IOM.DecisionModelStore()
        pair_keys = [
            IOM.VariableKey(TestVariableType, IOM.ComponentPairKey{MockComponentType, B})
            for B in (MockComponentType, MockComponentType2)
        ]
        for key in pair_keys
            store.variables[key] = _test_executions(["g1", "g2"], ["h1", "h2", "h3"], 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2))
        for key in pair_keys
            (vals, _) = _read_key(a, key)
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

    @testset "approximation variables are left out, the store keeps them" begin
        store = _test_decision_store()
        key = IOM.VariableKey(IOM.SawtoothAuxVariable, MockComponentType, "x_sq")
        store.variables[key] = _test_executions(["g1", "g2"], 3)
        name = IOM.encode_key_as_string(key)
        dir = mktempdir()
        @test_logs (:info, Regex(name)) _test_write(dir, store, 2)
        @test haskey(store.variables, key)
        datasets = IS.get_datasets(
            only(IS.get_models(IS.get_document(IS.open_outputs_reader(dir)))),
        )
        names = [IS.get_name(d) for d in datasets]
        @test name ∉ names
        @test !any(IS.get_entry_type(d) == "SawtoothAuxVariable" for d in datasets)
        @test "TestVariableType__MockComponentType" in names
    end

    @testset "systems always declare the bundle" begin
        for system_to_file in (true, false)
            store = _test_decision_store()
            table = first(IOM.optimizer_stats_table(store.optimizer_stats))
            _register_dense_keys!(NoHookTestModel(), store)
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

    @testset "output_aggregate_rows default has no members" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        @test isempty(IOM.output_aggregate_rows(NoHookTestModel(), key, 1).members)
        @test isempty(IOM.output_aggregate_rows(nothing, key, 1).members)
    end

    @testset "a model with no matching labels keeps one dataset" begin
        for rows in (
            Dict{Int, IOM.AggregateRows}(),
            Dict(
                1 =>
                    _aggregate_rows("branch_aggregates", "other" => _GROUP_MEMBERS["grpA"]),
            ),
        )
            store = _test_decision_store()
            dir = _test_write(mktempdir(), store, 2; model = AggregateTestModel(rows))
            @test _dataset_names(IS.open_outputs_reader(dir)) == [
                "TestVariableType2__MockComponentType",
                "TestVariableType__MockComponentType",
            ]
        end
    end

    @testset "aggregate rows go to the aggregates dataset" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        name = IOM.encode_key_as_string(key)
        store = IOM.DecisionModelStore()
        executions = _test_executions(["g1", "grpA", "g2", "grpB"], 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        model = _groups_model("grpA", "grpB")
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, name * "__aggregates"]
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["horizon", "MockComponentType", "execution"]
        (gvals, gaxes) = IS.read_dataset(a, "m", name * "__aggregates")
        @test gaxes == ["horizon", "branch_aggregates", "execution"]
        for (e, array) in enumerate(values(executions))
            @test vals[:, :, e] == permutedims(array.data[[1, 3], :])
            @test gvals[:, :, e] == permutedims(array.data[[2, 4], :])
        end
        @test IS.get_labels(IS.read_axis_data(a, "m", "MockComponentType")) == ["g1" "g2"]
        group_data = IS.read_axis_data(a, "m", "branch_aggregates")
        @test IS.get_labels(group_data) == ["grpA", "grpB"]
        @test IS.get_member_ids(group_data, 1) == [501, 502]
        @test IS.get_member_ids(group_data, 2) == [503]
        @test IS.get_member_types(group_data, 2) == ["MockAggregateMember"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "the aggregates dataset of a key with meta" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType, "lb")
        name = IOM.encode_key_as_string(key)
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions(["g1", "grpA"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = _groups_model("grpA")),
        )
        @test _dataset_names(a) == [name, name * "__aggregates"]
        entry = IS.get_model(a, "m")
        for dataset_name in (name, name * "__aggregates")
            @test IS.get_qualifiers(IS.get_dataset(entry, dataset_name)) ==
                  Dict("bound" => "lower")
        end
    end

    @testset "aggregates dataset with a tranche axis" begin
        key = IOM.VariableKey(TrancheVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        store = IOM.DecisionModelStore()
        executions = _test_executions(["g1", "grpA", "g2"], ["t1", "t2"], 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = _groups_model("grpA")),
        )
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["horizon", "tranche", "MockComponentType", "execution"]
        (gvals, gaxes) = IS.read_dataset(a, "m", name * "__aggregates")
        @test gaxes == ["horizon", "tranche", "branch_aggregates", "execution"]
        last_data = last(collect(values(executions))).data
        @test vals[:, :, :, 2] == permutedims(last_data[[1, 3], :, :], (3, 2, 1))
        @test gvals[:, :, :, 2] == permutedims(last_data[[2], :, :], (3, 2, 1))
    end

    @testset "an emulation store splits aggregate rows the same way" begin
        function write_emulation(key, array)
            store = IOM.EmulationModelStore()
            IOM.set_dataset!(store.data_container, key, IOM.InMemoryDataset(array))
            for i in 1:4
                store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
            end
            dir = _test_write(mktempdir(), store, 4; model = _groups_model("grpA"))
            return IS.open_outputs_reader(dir)
        end
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        name = IOM.encode_key_as_string(key)
        data = reshape(collect(1.0:12.0), 3, 4)
        a = write_emulation(key, DenseAxisArray(data, ["g1", "grpA", "g2"], 1:4))
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["MockComponentType", "time"]
        @test vals == data[[1, 3], :]
        (gvals, gaxes) = IS.read_dataset(a, "m", name * "__aggregates")
        @test gaxes == ["branch_aggregates", "time"]
        @test gvals == data[[2], :]

        key = IOM.VariableKey(TrancheVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        data = reshape(collect(1.0:36.0), 3, 3, 4)
        a = write_emulation(
            key,
            DenseAxisArray(data, ["g1", "grpA", "g2"], ["t1", "t2", "t3"], 1:4),
        )
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals == permutedims(data[[1, 3], :, :], (2, 1, 3))
        (gvals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test gvals == permutedims(data[[2], :, :], (2, 1, 3))
    end

    @testset "only aggregate rows leave the aggregates dataset" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions(["grpA", "grpB"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = _groups_model("grpA", "grpB")),
        )
        @test _dataset_names(a) == [IOM.encode_key_as_string(key) * "__aggregates"]
    end

    @testset "a pair key splits aggregate rows at its first position" begin
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        name = IOM.encode_key_as_string(key)
        store = IOM.DecisionModelStore()
        executions = _test_executions(["g1", "grpA"], ["h1", "h2", "h3"], 3)
        store.variables[key] = executions
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = _groups_model("grpA")),
        )
        @test _dataset_names(a) == [name, name * "__aggregates"]
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["horizon", "MockComponentType", "MockComponentType2", "execution"]
        (gvals, gaxes) = IS.read_dataset(a, "m", name * "__aggregates")
        @test gaxes == ["horizon", "MockComponentType", "branch_aggregates", "execution"]
        last_data = last(collect(values(executions))).data
        @test vals[:, :, :, 2] == permutedims(last_data[[1], :, :], (3, 2, 1))
        @test gvals[:, :, :, 2] == permutedims(last_data[[2], :, :], (3, 2, 1))
    end
end

struct SparseTrancheVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{SparseTrancheVariable}) = IS.SU
IOM.quantity_kind(::Type{SparseTrancheVariable}) = "ActivePower"
IOM.output_value_factor(::Type{SparseTrancheVariable}) = 1.0
IOM.output_index(::IOM.VariableKey{SparseTrancheVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)

struct SparseFamilyAux <: IOM.AuxVariableType end
struct SparseFamilyConstraint <: IOM.ConstraintType end
struct SparseFamilyExpression <: IOM.ExpressionType end
struct SparseFamilyParameter <: IOM.ParameterType end
struct SparseFamilyDense <: IOM.VariableType end

struct SparseOutputTestModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
end
IOM.get_optimization_container(model::SparseOutputTestModel) = model.container
IOM.get_name(::SparseOutputTestModel) = :sparse_output_test_model
IOM.output_document_check(::SparseOutputTestModel) = _noop_check

# Add a sparse `key` over `tuples` (index tuples without time) to `container`. Return the
# store column labels of the key, in store order.
function _add_sparse_key!(
    container::IOM.OptimizationContainer,
    key::IOM.OptimizationContainerKey,
    tuples::Vector{<:Tuple},
)
    jump_model = IOM.get_jump_model(container)
    variables = IOM.add_variable_container!(
        container,
        IOM.get_entry_type(key),
        IOM.get_component_type(key),
        [unique(getindex.(tuples, j)) for j in 1:length(first(tuples))]...,
        1:3;
        sparse = true,
    )
    for tuple in tuples, t in 1:3
        variables[tuple..., t] = JuMP.@variable(jump_model)
    end
    return sort!(String[join(tuple, "__") for tuple in tuples])
end

# A model whose container holds a sparse `key` over `tuples` (index tuples without time) and
# a decision store holding the flattened arrays that the stores keep for it.
function _sparse_fixture(key::IOM.OptimizationContainerKey, tuples::Vector{<:Tuple})
    container = mock_output_container(1:3)
    labels = _add_sparse_key!(container, key, tuples)
    store = IOM.DecisionModelStore()
    store.variables[key] = _test_executions(labels, 3)
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return (SparseOutputTestModel(container), store, labels)
end

@testset "Outputs writer sparse entries" begin
    @testset "sparse pair entry writes a two-column axis" begin
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockService},
        )
        (model, store, labels) = _sparse_fixture(
            key, [("s1", "g1"), ("s1", "g2"), ("s2", "g1")],
        )
        @test labels == ["s1__g1", "s1__g2", "s2__g1"]
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        axis_name = string(nameof(MockService)) * "__MockComponentType"
        axis = IS.get_axis(a, "m", axis_name)
        @test [IS.get_component_type(c) for c in IS.get_columns(axis)] ==
              [string(nameof(MockService)), "MockComponentType"]
        @test IS.axis_length(axis) == 3
        axis_data = IS.read_axis_data(a, "m", axis_name)
        @test IS.get_labels(axis_data) == ["s1" "s1" "s2"; "g1" "g2" "g1"]
        @test IS.get_ids(axis_data) == [101 101 102; 1 2 1]
        (vals, axes) = _read_key(a, key)
        @test axes == ["horizon", axis_name, "execution"]
        written = last(collect(values(store.variables[key])))
        for (row, label) in enumerate(labels)
            @test vals[:, row, 2] == collect(written[label, :])
        end
    end

    @testset "sparse entry with a label position" begin
        key = IOM.VariableKey(SparseTrancheVariable, MockComponentType)
        (model, store, _) = _sparse_fixture(key, [("g1", "1"), ("g1", "2"), ("g2", "1")])
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        (vals, axes) = _read_key(a, key)
        @test axes == ["horizon", "tranche", "MockComponentType", "execution"]
        @test size(vals) == (3, 2, 2, 2)
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1", "2"]
        axis_data = IS.read_axis_data(a, "m", "MockComponentType")
        @test IS.get_labels(axis_data) == ["g1" "g2"]
        written = last(collect(values(store.variables[key])))
        @test vals[:, 1, 1, 2] == collect(written["g1__1", :])
        @test vals[:, 2, 1, 2] == collect(written["g1__2", :])
        @test vals[:, 1, 2, 2] == collect(written["g2__1", :])
        @test all(isnan, vals[:, 2, 2, :])
    end

    @testset "a component name with the delimiter" begin
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockDelimitedType, MockService},
        )
        (model, store, labels) = _sparse_fixture(key, [("s1", "a__b"), ("s1", "c")])
        @test labels == ["s1__a__b", "s1__c"]
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        axis_name = string(nameof(MockService)) * "__MockDelimitedType"
        axis_data = IS.read_axis_data(a, "m", axis_name)
        @test IS.get_ids(axis_data) == [101 101; 7 8]
        @test IS.get_labels(axis_data) == ["s1" "s1"; "a__b" "c"]
    end

    @testset "emulation sparse entry" begin
        key = IOM.VariableKey(SparseTrancheVariable, MockComponentType)
        (model, _, labels) = _sparse_fixture(key, [("g1", "1"), ("g1", "2"), ("g2", "1")])
        store = IOM.EmulationModelStore()
        values = DenseAxisArray(reshape(collect(1.0:12.0), 3, 4), labels, 1:4)
        IOM.set_dataset!(store.data_container, key, IOM.InMemoryDataset(values))
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4; model = model))
        (vals, axes) = _read_key(a, key)
        @test axes == ["tranche", "MockComponentType", "time"]
        @test size(vals) == (2, 2, 4)
        @test vals[:, 1, :] == values.data[1:2, :]
        @test vals[1, 2, :] == values.data[3, :]
        @test all(isnan, vals[2, 2, :])
    end

    @testset "a store key that the container lacks fails" begin
        model = SparseOutputTestModel(mock_output_container(1:3))
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions(["g1", "g2"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        err = try
            _test_write(mktempdir(), store, 2; model = model)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Model m", err.msg)
        @test occursin(IOM.encode_key_as_string(key), err.msg)
    end

    @testset "a componentless store key that the container lacks fails" begin
        model = SparseOutputTestModel(mock_output_container(1:3))
        key = IOM.VariableKey(TestVariableType2, MockComponentType)
        store = IOM.DecisionModelStore()
        store.variables[key] = _test_executions([IOM.encode_key_as_string(key)], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        err = try
            _test_write(mktempdir(), store, 2; model = model)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Model m", err.msg)
        @test occursin(IOM.encode_key_as_string(key), err.msg)
    end

    @testset "a sparse container with time first fails" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        array = JuMP.Containers.SparseAxisArray(Dict((1, "g1") => 1.0))
        err = try
            IOM.entry_layout(array, "m", key, IOM.OutputIndex((MockComponentType,), 1))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Model m", err.msg)
        @test occursin(IOM.encode_key_as_string(key), err.msg)
    end

    @testset "every store family reads its array from the container" begin
        container = mock_output_container(1:3)
        axs = (["s1"], ["g1"], 1:3)
        U = IOM.ComponentPairKey{MockComponentType, MockService}
        keys_by_family = [
            IOM.VariableKey(TestVariableType, U),
            IOM.AuxVarKey(SparseFamilyAux, U),
            IOM.ConstraintKey(SparseFamilyConstraint, U),
            IOM.ExpressionKey(SparseFamilyExpression, U),
            IOM.ParameterKey(SparseFamilyParameter, U),
        ]
        IOM.add_variable_container!(container, TestVariableType, U, axs...; sparse = true)
        IOM.add_aux_variable_container!(
            container,
            SparseFamilyAux,
            U,
            axs...;
            sparse = true,
        )
        IOM.add_dual_container!(container, SparseFamilyConstraint, U, axs...; sparse = true)
        IOM.add_expression_container!(
            container, SparseFamilyExpression, U, axs...; sparse = true,
        )
        IOM.add_param_container_shared_axes!(
            container,
            keys_by_family[5],
            IOM.NoAttributes(),
            Float64,
            axs...;
            sparse = true,
        )
        jump_model = IOM.get_jump_model(container)
        container.variables[keys_by_family[1]][("s1", "g1", 1)] = JuMP.@variable(jump_model)
        container.aux_variables[keys_by_family[2]][("s1", "g1", 1)] = 0.0
        container.duals[keys_by_family[3]][("s1", "g1", 1)] = 0.0
        container.expressions[keys_by_family[4]][("s1", "g1", 1)] = JuMP.AffExpr(0.0)
        IOM.get_parameter_array(container.parameters[keys_by_family[5]])[("s1", "g1", 1)] =
            0.0
        IOM.get_multiplier_array(container.parameters[keys_by_family[5]])[("s1", "g1", 1)] =
            1.0
        model = SparseOutputTestModel(container)
        reg = IOM.AxisRegistry("m", IS.OutputAxis[])
        for key in keys_by_family
            layout = IOM.entry_layout(
                IOM._checked_container_array(reg, model, key),
                "m",
                key,
                IOM.output_index(key),
            )
            @test layout isa IOM.SparseEntry
            @test layout.columns == ["s1__g1"]
        end
        dense = IOM.VariableKey(SparseFamilyDense, MockComponentType)
        IOM.add_variable_container!(
            container,
            SparseFamilyDense,
            MockComponentType,
            ["g1"],
            1:3,
        )
        @test IOM.entry_layout(
            IOM._checked_container_array(reg, model, dense),
            "m",
            dense,
            IOM.output_index(dense),
        ) isa IOM.DenseEntry
    end
end

abstract type AbstractMockOutage <: IS.SupplementalAttribute end
struct MockOutageA <: AbstractMockOutage end
struct MockOutageB <: AbstractMockOutage end
for T in (MockOutageA, MockOutageB)
    @eval IOM.resolve_ids_and_names(
        ::MockSystem,
        ::Type{$T},
        labels::Vector{String},
    ) = (
        [parse(Int, l[end:end]) + ($T === MockOutageA ? 200 : 300) for l in labels],
        labels,
    )
end

struct OutageTestVariable <: IOM.VariableType end
struct OutageNoHookVariable <: IOM.VariableType end
struct OutageDenseVariable <: IOM.VariableType end
struct OutageLabelVariable <: IOM.VariableType end
struct OutageDenseTwiceVariable <: IOM.VariableType end
for T in (OutageTestVariable, OutageNoHookVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
    @eval IOM.output_index(::IOM.VariableKey{$T, MockComponentType}) = IOM.OutputIndex(
        (MockService, MockComponentType, AbstractMockOutage),
        4,
    )
end

IOM.output_index(::IOM.VariableKey{OutageLabelVariable, MockComponentType}) =
    IOM.OutputIndex((AbstractMockOutage, IOM.LabelPosition("segment")), 3)
for T in (OutageDenseVariable, OutageDenseTwiceVariable, OutageLabelVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
IOM.output_index(::IOM.VariableKey{OutageDenseVariable, MockComponentType}) =
    IOM.OutputIndex((AbstractMockOutage, MockComponentType), 3)
IOM.output_index(::IOM.VariableKey{OutageDenseTwiceVariable, MockComponentType}) =
    IOM.OutputIndex((AbstractMockOutage, AbstractMockOutage), 3)

for T in (
    OutageTestVariable,
    OutageDenseVariable,
    OutageDenseTwiceVariable,
    OutageLabelVariable,
)
    @eval function IOM.output_concrete_types(
        ::SparseOutputTestModel,
        ::IOM.VariableKey{$T, MockComponentType},
        ::Int,
        labels::Vector{String},
    )
        return DataType[startswith(l, "a") ? MockOutageA : MockOutageB for l in labels]
    end
end

# A model whose container holds the dense `key` over the labels `first_labels` and
# `second_labels`.
function _dense_fixture(key::IOM.OptimizationContainerKey, first_labels, second_labels)
    container = mock_output_container(1:3)
    IOM.add_variable_container!(
        container,
        IOM.get_entry_type(key),
        IOM.get_component_type(key),
        first_labels,
        second_labels,
        1:3,
    )
    store = IOM.DecisionModelStore()
    store.variables[key] = _test_executions(first_labels, second_labels, 3)
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return (SparseOutputTestModel(container), store)
end

@testset "Outputs writer abstract positions" begin
    key = IOM.VariableKey(OutageTestVariable, MockComponentType)
    name = IOM.encode_key_as_string(key)

    @testset "one dataset per concrete type" begin
        (model, store, labels) = _sparse_fixture(
            key,
            [
                ("s1", "g1", "a1"),
                ("s1", "g2", "b1"),
                ("s2", "g1", "a2"),
                ("s2", "g1", "b1"),
            ],
        )
        dir = _test_write(mktempdir(), store, 2; model = model)
        a = IS.open_outputs_reader(dir)
        written = last(collect(values(store.variables[key])))
        for (type, rows) in (("MockOutageA", [1, 3]), ("MockOutageB", [2, 4]))
            (vals, axes) = IS.read_dataset(a, "m", name * "__" * type)
            @test length(axes) == 3
            axis = IS.get_axis(a, "m", axes[2])
            @test [IS.get_component_type(c) for c in IS.get_columns(axis)] ==
                  ["MockService", "MockComponentType", type]
            @test IS.axis_length(axis) == 2
            @test size(vals) == (3, 2, 2)
            for (r, row) in enumerate(rows)
                @test vals[:, r, 2] == collect(written[labels[row], :])
            end
        end
        @test sort!(_dataset_names(a)) == [name * "__MockOutageA", name * "__MockOutageB"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "one concrete type keeps the suffix" begin
        (model, store, _) =
            _sparse_fixture(key, [("s1", "g1", "a1"), ("s2", "g1", "a2")])
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name * "__MockOutageA"]
    end

    @testset "a missing hook fails before the solve" begin
        missing_key = IOM.VariableKey(OutageNoHookVariable, MockComponentType)
        (model, store, _) = _sparse_fixture(missing_key, [("s1", "g1", "a1")])
        err = try
            IOM.check_output_traits(model)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test startswith(err.msg, "Model sparse_output_test_model:")
        @test occursin(IOM.encode_key_as_string(missing_key), err.msg)
        @test occursin("AbstractMockOutage", err.msg)
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin(
            "Model sparse_output_test_model, key $(IOM.encode_key_as_string(missing_key))",
            write_msg,
        )
        @test occursin("AbstractMockOutage", write_msg)
    end

    @testset "a dense key splits by the concrete type of its outage" begin
        dense_key = IOM.VariableKey(OutageDenseVariable, MockComponentType)
        dense_name = IOM.encode_key_as_string(dense_key)
        outages = ["a1", "b2", "a3", "b4"]
        (model, store) = _dense_fixture(dense_key, outages, ["g1", "g2"])
        dir = _test_write(mktempdir(), store, 2; model = model)
        a = IS.open_outputs_reader(dir)
        @test sort!(_dataset_names(a)) ==
              [dense_name * "__MockOutageA", dense_name * "__MockOutageB"]
        written = last(collect(values(store.variables[dense_key])))
        for (type, base, rows) in (
            ("MockOutageA", 200, ["a1", "a3"]),
            ("MockOutageB", 300, ["b2", "b4"]),
        )
            (vals, axes) = IS.read_dataset(a, "m", dense_name * "__" * type)
            @test axes == ["horizon", "MockComponentType", type, "execution"]
            data = IS.read_axis_data(a, "m", type)
            @test IS.get_labels(data) == permutedims(rows)
            @test IS.get_ids(data) ==
                  permutedims([base + parse(Int, r[end:end]) for r in rows])
            @test size(vals) == (3, 2, 2, 2)
            for (i, outage) in enumerate(rows), (j, g) in enumerate(["g1", "g2"])
                @test vals[:, j, i, 2] == collect(written[outage, g, :])
            end
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "a dense key with two abstract positions splits by each combination" begin
        twice = IOM.VariableKey(OutageDenseTwiceVariable, MockComponentType)
        twice_name = IOM.encode_key_as_string(twice)
        (model, store) = _dense_fixture(twice, ["a1", "b2", "a3"], ["b1", "a2"])
        dir = _test_write(mktempdir(), store, 2; model = model)
        a = IS.open_outputs_reader(dir)
        @test sort!(_dataset_names(a)) == [
            twice_name * "__MockOutageA__MockOutageA",
            twice_name * "__MockOutageA__MockOutageB",
            twice_name * "__MockOutageB__MockOutageA",
            twice_name * "__MockOutageB__MockOutageB",
        ]
        written = last(collect(values(store.variables[twice])))
        (vals, _) = IS.read_dataset(a, "m", twice_name * "__MockOutageA__MockOutageB")
        @test size(vals) == (3, 1, 2, 2)
        @test vals[:, 1, 1, 2] == collect(written["a1", "b1", :])
        @test vals[:, 1, 2, 2] == collect(written["a3", "b1", :])
        (vals, _) = IS.read_dataset(a, "m", twice_name * "__MockOutageB__MockOutageA")
        @test size(vals) == (3, 1, 1, 2)
        @test vals[:, 1, 1, 2] == collect(written["b2", "a2", :])
    end

    @testset "an emulation dense key splits by the concrete type" begin
        dense_key = IOM.VariableKey(OutageDenseVariable, MockComponentType)
        dense_name = IOM.encode_key_as_string(dense_key)
        (model, _) = _dense_fixture(dense_key, ["a1", "b2", "a3"], ["g1", "g2"])
        values_array = DenseAxisArray(
            reshape(collect(1.0:24.0), 3, 2, 4), ["a1", "b2", "a3"], ["g1", "g2"], 1:4,
        )
        store = IOM.EmulationModelStore()
        IOM.set_dataset!(store.data_container, dense_key, IOM.InMemoryDataset(values_array))
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4; model = model))
        (vals, axes) = IS.read_dataset(a, "m", dense_name * "__MockOutageA")
        @test axes == ["MockComponentType", "MockOutageA", "time"]
        @test vals == permutedims(values_array.data[[1, 3], :, :], (2, 1, 3))
        (vals, _) = IS.read_dataset(a, "m", dense_name * "__MockOutageB")
        @test vals == permutedims(values_array.data[[2], :, :], (2, 1, 3))
    end

    @testset "a label position holds the labels of its split" begin
        label_key = IOM.VariableKey(OutageLabelVariable, MockComponentType)
        label_name = IOM.encode_key_as_string(label_key)
        (model, store, _) = _sparse_fixture(
            label_key, [("a1", "s1"), ("b1", "s2"), ("a2", "s2")],
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test IS.get_labels(IS.get_axis(a, "m", "segment")) == ["s1", "s2"]
        written = last(collect(values(store.variables[label_key])))
        (vals, axes) = IS.read_dataset(a, "m", label_name * "__MockOutageA")
        @test axes == ["horizon", "segment", "MockOutageA", "execution"]
        @test size(vals) == (3, 2, 2, 2)
        @test vals[:, 1, 1, 2] == collect(written["a1__s1", :])
        @test vals[:, 2, 2, 2] == collect(written["a2__s2", :])
        @test all(isnan, vals[:, 2, 1, :])
        @test all(isnan, vals[:, 1, 2, :])
        renamed = "segment_outagelabelvariable__mockcomponenttype__mockoutageb"
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["s2"]
        (vals, axes) = IS.read_dataset(a, "m", label_name * "__MockOutageB")
        @test axes == ["horizon", renamed, "MockOutageB", "execution"]
        @test size(vals) == (3, 1, 1, 2)
        @test vals[:, 1, 1, 2] == collect(written["b1__s2", :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end
end

struct SubnetworkVariable <: IOM.VariableType end
struct SubnetworkBranchVariable <: IOM.VariableType end
struct AggregateOutageVariable <: IOM.VariableType end
for T in (SubnetworkVariable, SubnetworkBranchVariable, AggregateOutageVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
IOM.output_index(::IOM.VariableKey{SubnetworkVariable, MockComponentType}) =
    IOM.OutputIndex((IOM.AggregatePosition(),), 2)
IOM.output_index(::IOM.VariableKey{SubnetworkBranchVariable, MockComponentType}) =
    IOM.OutputIndex((IOM.AggregatePosition(), MockComponentType), 3)
IOM.output_index(::IOM.VariableKey{AggregateOutageVariable, MockComponentType}) =
    IOM.OutputIndex((AbstractMockOutage,), 2)

function _mock_outage_type(label::String)
    if startswith(label, "a")
        return MockOutageA
    end
    return MockOutageB
end

# The labels that the concrete types hook of `AggregateOutageVariable` was asked about.
const _CONCRETE_TYPE_LABELS = String[]

function IOM.output_concrete_types(
    ::AggregateTestModel,
    ::IOM.VariableKey{AggregateOutageVariable, MockComponentType},
    ::Int,
    labels::Vector{String},
)
    append!(_CONCRETE_TYPE_LABELS, labels)
    return DataType[_mock_outage_type(l) for l in labels]
end

function IOM.output_concrete_types(
    ::AggregateTestModel,
    ::IOM.VariableKey{OutageDenseVariable, MockComponentType},
    ::Int,
    labels::Vector{String},
)
    return DataType[_mock_outage_type(l) for l in labels]
end

"""
Return a model whose container holds the dense `key` over `labels`, one label vector per index
position except time, whose `output_aggregate_rows` gives `rows`, and whose `output_part_rows`
gives `parts`; and a decision store with the values of `key`.
"""
function _aggregate_fixture(
    key::IOM.OptimizationContainerKey,
    rows::Dict{Int, IOM.AggregateRows},
    labels::Vector{String}...;
    parts::Dict{Int, IOM.PartRows} = Dict{Int, IOM.PartRows}(),
)
    model = AggregateTestModel(rows, parts)
    IOM.add_variable_container!(
        IOM.get_optimization_container(model),
        IOM.get_entry_type(key),
        IOM.get_component_type(key),
        labels...,
        1:3,
    )
    store = IOM.DecisionModelStore()
    store.variables[key] = _test_executions(labels..., 3)
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return (model, store)
end

"Return the `ArgumentError` message of `check_output_traits(model)`, or an empty string."
function _check_error_message(model)
    try
        IOM.check_output_traits(model)
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return ""
end

@testset "Outputs writer aggregate rows" begin
    # The component labelled "g3", which `resolve_ids_and_names` gives the id 3.
    g3 = MockComponentType(3)
    h1 = MockAggregateMember(601)
    group_rows = _aggregate_rows("branch_aggregates", "grp" => [g3, h1])
    pair_key = IOM.VariableKey(
        TestVariableType,
        IOM.ComponentPairKey{MockComponentType, MockComponentType2},
    )

    @testset "aggregate rows split from a single-type key" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        name = IOM.encode_key_as_string(key)
        (model, store) = _aggregate_fixture(key, Dict(1 => group_rows), ["g1", "g2", "grp"])
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, name * "__aggregates"]
        entry = IS.get_model(a, "m")
        @test IS.get_axis_names(IS.get_dataset(entry, name)) ==
              ["execution", "MockComponentType", "horizon"]
        @test IS.get_labels(IS.read_axis_data(a, "m", "MockComponentType")) == ["g1" "g2"]
        @test IS.get_axis_names(IS.get_dataset(entry, name * "__aggregates")) ==
              ["execution", "branch_aggregates", "horizon"]
        data = IS.read_axis_data(a, "m", "branch_aggregates")
        @test IS.get_labels(data) == ["grp"]
        @test IS.get_member_ids(data, 1) == [IS.get_id(g3), IS.get_id(h1)]
        @test IS.get_member_types(data, 1) == ["MockComponentType", "MockAggregateMember"]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals[:, :, 2] == permutedims(written.data[1:2, :])
        (vals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test vals[:, 1, 2] == collect(written["grp", :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "aggregate position" begin
        key = IOM.VariableKey(SubnetworkVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        rows = _aggregate_rows(
            "subnetworks",
            "101" => [MockAggregateMember(101), MockAggregateMember(102)],
            "201" => [MockAggregateMember(201)],
        )
        (model, store) = _aggregate_fixture(key, Dict(1 => rows), ["101", "201"])
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name]
        @test IS.get_axis_names(IS.get_dataset(IS.get_model(a, "m"), name)) ==
              ["execution", "subnetworks", "horizon"]
        data = IS.read_axis_data(a, "m", "subnetworks")
        @test IS.get_labels(data) == ["101", "201"]
        @test IS.get_member_ids(data, 1) == [101, 102]
        @test IS.get_member_ids(data, 2) == [201]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals[:, :, 2] == permutedims(written.data)
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "aggregate position without members" begin
        key = IOM.VariableKey(SubnetworkVariable, MockComponentType)
        rows = _aggregate_rows("subnetworks", "101" => [MockAggregateMember(101)])
        (model, store) = _aggregate_fixture(key, Dict(1 => rows), ["101", "201"])
        dir = mktempdir()
        msg = _argument_error_message(dir, store, 2, model)
        @test occursin("Model m", msg)
        @test occursin(IOM.encode_key_as_string(key), msg)
        @test occursin("\"201\"", msg)
        @test !isfile(joinpath(dir, "outputs.json"))
        msg = _check_error_message(model)
        @test occursin(IOM.encode_key_as_string(key), msg)
        @test occursin("\"201\"", msg)
    end

    @testset "aggregate rows at the second position" begin
        name = IOM.encode_key_as_string(pair_key)
        (model, store) = _aggregate_fixture(
            pair_key, Dict(2 => group_rows), ["h1", "h2"], ["g1", "grp"],
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, name * "__aggregates"]
        entry = IS.get_model(a, "m")
        @test IS.get_axis_names(IS.get_dataset(entry, name)) ==
              ["execution", "MockComponentType2", "MockComponentType", "horizon"]
        @test IS.get_axis_names(IS.get_dataset(entry, name * "__aggregates")) ==
              ["execution", "MockComponentType2", "branch_aggregates", "horizon"]
        written = last(collect(values(store.variables[pair_key]))).data
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals[:, :, :, 2] == permutedims(written[:, [1], :], (3, 2, 1))
        (vals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test vals[:, :, :, 2] == permutedims(written[:, [2], :], (3, 2, 1))
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "the concrete types hook sees only entity rows" begin
        key = IOM.VariableKey(AggregateOutageVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        rows = _aggregate_rows("branch_aggregates", "grp" => _GROUP_MEMBERS["grpA"])
        (model, store) = _aggregate_fixture(key, Dict(1 => rows), ["a1", "grp", "b2"])
        empty!(_CONCRETE_TYPE_LABELS)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test sort!(unique(_CONCRETE_TYPE_LABELS)) == ["a1", "b2"]
        @test _dataset_names(a) ==
              [name * "__MockOutageA", name * "__MockOutageB", name * "__aggregates"]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", name * "__MockOutageB")
        @test vals[:, 1, 2] == collect(written["b2", :])
        (vals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test vals[:, 1, 2] == collect(written["grp", :])
        empty!(_CONCRETE_TYPE_LABELS)
        @test isnothing(IOM.check_output_traits(model))
        @test sort!(unique(_CONCRETE_TYPE_LABELS)) == ["a1", "b2"]
    end

    @testset "aggregate rows without members or an axis name fail naming the row" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        for (rows, why) in (
            (
                _aggregate_rows(
                    "branch_aggregates",
                    "grp" => IS.InfrastructureSystemsType[],
                ),
                "no members",
            ),
            (_aggregate_rows("", "grp" => [h1]), "no axis name"),
        )
            (model, store) = _aggregate_fixture(key, Dict(1 => rows), ["g1", "grp"])
            for msg in (
                _argument_error_message(mktempdir(), store, 2, model),
                _check_error_message(model),
            )
                @test occursin(IOM.encode_key_as_string(key), msg)
                @test occursin("\"grp\"", msg)
                @test occursin(why, msg)
            end
        end
    end

    @testset "aggregate rows at two positions fail" begin
        cases = (
            (
                "two concrete positions",
                pair_key,
                _aggregate_rows("branch_aggregates", "grpH" => _GROUP_MEMBERS["grpB"]),
                ["h1", "grpH"],
            ),
            (
                "an abstract and a concrete position",
                IOM.VariableKey(OutageDenseVariable, MockComponentType),
                _aggregate_rows("outage_aggregates", "grpO" => [h1]),
                ["a1", "b1", "grpO"],
            ),
            (
                "an aggregate position and a concrete position",
                IOM.VariableKey(SubnetworkBranchVariable, MockComponentType),
                _aggregate_rows("subnetworks", "101" => [MockAggregateMember(101)]),
                ["101"],
            ),
        )
        for (case, key, first_rows, first_labels) in cases
            @testset "$case" begin
                rows = Dict(1 => first_rows, 2 => group_rows)
                (model, store) =
                    _aggregate_fixture(key, rows, first_labels, ["g1", "grp"])
                for msg in (
                    _argument_error_message(mktempdir(), store, 2, model),
                    _check_error_message(model),
                )
                    @test occursin(IOM.encode_key_as_string(key), msg)
                    @test occursin("index positions [1, 2] have aggregate rows", msg)
                end
                @test occursin(
                    "Model m,",
                    _argument_error_message(mktempdir(), store, 2, model),
                )
            end
        end
    end

    @testset "aggregate rows of a sparse entry with a label position" begin
        key = IOM.VariableKey(SparseTrancheVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        (sparse_model, store, _) = _sparse_fixture(key, [("g1", "1"), ("grp", "2")])
        model = AggregateTestModel(
            IOM.get_optimization_container(sparse_model),
            Dict(1 => group_rows),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, name * "__aggregates"]
        entry = IS.get_model(a, "m")
        renamed = "tranche_sparsetranchevariable__mockcomponenttype__aggregates"
        @test IS.get_axis_names(IS.get_dataset(entry, name * "__aggregates")) ==
              ["execution", "branch_aggregates", renamed, "horizon"]
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1"]
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["2"]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test size(vals) == (3, 1, 1, 2)
        @test vals[:, 1, 1, 2] == collect(written["grp__2", :])
        (vals, _) = IS.read_dataset(a, "m", name)
        @test size(vals) == (3, 1, 1, 2)
        @test vals[:, 1, 1, 2] == collect(written["g1__1", :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "aggregate position of a sparse entry" begin
        key = IOM.VariableKey(SubnetworkVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        (sparse_model, store, _) = _sparse_fixture(key, [("101",), ("201",)])
        rows = _aggregate_rows(
            "subnetworks",
            "101" => [MockAggregateMember(101)],
            "201" => [MockAggregateMember(201)],
        )
        model = AggregateTestModel(
            IOM.get_optimization_container(sparse_model),
            Dict(1 => rows),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name]
        @test IS.get_axis_names(IS.get_dataset(IS.get_model(a, "m"), name)) ==
              ["execution", "subnetworks", "horizon"]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals[:, 1, 2] == collect(written["101", :])
        @test vals[:, 2, 2] == collect(written["201", :])
        @test isnothing(IOM.check_output_traits(model))
    end
end

# An entity with a name and an id, for the entities of part rows.
struct MockTransformer3W <: IS.InfrastructureSystemsComponent
    name::String
    internal::IS.InfrastructureSystemsInternal
end
MockTransformer3W(name::String, id::Int) =
    MockTransformer3W(name, IS.InfrastructureSystemsInternal(; id = id))

const _WINDINGS = ["primary", "secondary", "tertiary"]

_part_rows(axis::String, rows::Pair...) = IOM.PartRows(
    axis,
    _WINDINGS,
    Dict{String, Tuple{IS.InfrastructureSystemsType, Int}}(rows...),
)

struct TimeFirstPartVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{TimeFirstPartVariable}) = IS.SU
IOM.quantity_kind(::Type{TimeFirstPartVariable}) = "ActivePower"
IOM.output_value_factor(::Type{TimeFirstPartVariable}) = 1.0
IOM.output_index(::IOM.VariableKey{TimeFirstPartVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType,), 1)

"The part rows of the transformer `T1`, with three windings, and `T2`, with one."
function _winding_rows()
    t1 = MockTransformer3W("T1", 701)
    t2 = MockTransformer3W("T2", 702)
    return _part_rows(
        "winding",
        "T1_winding_1" => (t1, 1),
        "T1_winding_2" => (t1, 2),
        "T1_winding_3" => (t1, 3),
        "T2_winding_1" => (t2, 1),
    )
end

@testset "Outputs writer part rows" begin
    key = IOM.VariableKey(TestVariableType, MockComponentType)
    name = IOM.encode_key_as_string(key)
    part_name = name * "__MockTransformer3W"
    labels = ["T1_winding_1", "T1_winding_2", "T1_winding_3", "T2_winding_1", "L1"]
    no_rows = Dict{Int, IOM.AggregateRows}()

    @testset "output_part_rows default has no rows" begin
        @test isempty(IOM.output_part_rows(nothing, key, 1).rows)
    end

    @testset "part rows" begin
        (model, store) =
            _aggregate_fixture(key, no_rows, labels; parts = Dict(1 => _winding_rows()))
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, part_name]
        entry = IS.get_model(a, "m")
        part = IS.get_dataset(entry, part_name)
        @test IS.get_axis_names(part) ==
              ["execution", "MockTransformer3W", "winding", "horizon"]
        @test IS.component_column_types(entry, part) == [["MockTransformer3W"]]
        data = IS.read_axis_data(a, "m", "MockTransformer3W")
        @test IS.get_labels(data) == ["T1" "T2"]
        @test IS.get_ids(data) == [701 702]
        @test IS.get_labels(IS.get_axis(a, "m", "winding")) == _WINDINGS
        @test IS.get_labels(IS.read_axis_data(a, "m", "MockComponentType")) ==
              reshape(["L1"], 1, 1)
        written = last(collect(values(store.variables[key])))
        (vals, axes) = IS.read_dataset(a, "m", part_name)
        @test axes == ["horizon", "winding", "MockTransformer3W", "execution"]
        @test size(vals) == (3, 3, 2, 2)
        for k in 1:3
            @test vals[:, k, 1, 2] == collect(written["T1_winding_$k", :])
        end
        @test vals[:, 1, 2, 2] == collect(written["T2_winding_1", :])
        @test all(isnan, vals[:, 2:3, 2, :])
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals[:, 1, 2] == collect(written["L1", :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "an emulation store writes part rows the same way" begin
        model = AggregateTestModel(no_rows, Dict(1 => _winding_rows()))
        data = reshape(collect(1.0:20.0), 5, 4)
        store = IOM.EmulationModelStore()
        IOM.set_dataset!(
            store.data_container,
            key,
            IOM.InMemoryDataset(DenseAxisArray(data, labels, 1:4)),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4; model = model))
        (vals, axes) = IS.read_dataset(a, "m", part_name)
        @test axes == ["winding", "MockTransformer3W", "time"]
        @test vals[:, 1, :] == data[1:3, :]
        @test vals[1, 2, :] == data[4, :]
        @test all(isnan, vals[2:3, 2, :])
        (vals, _) = IS.read_dataset(a, "m", name)
        @test vals == data[[5], :]
    end

    @testset "part rows of a key whose time comes first" begin
        time_first = IOM.VariableKey(TimeFirstPartVariable, MockComponentType)
        time_first_name = IOM.encode_key_as_string(time_first)
        model = AggregateTestModel(no_rows, Dict(1 => _winding_rows()))
        container_arrays = [
            DenseAxisArray(e * 100.0 .+ reshape(collect(1.0:15.0), 3, 5), 1:3, labels)
            for e in 1:2
        ]
        IOM.get_variables(model.container)[time_first] = first(container_arrays)
        store = IOM.DecisionModelStore()
        store.variables[time_first] = IOM.OrderedDict(
            t => IOM._store_array(model, time_first, container_arrays[e], 1:3) for
            (e, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
        )
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) ==
              [time_first_name, time_first_name * "__MockTransformer3W"]
        written = last(container_arrays)
        (vals, _) = IS.read_dataset(a, "m", time_first_name * "__MockTransformer3W")
        for k in 1:3
            @test vals[:, k, 1, 2] == collect(written[:, "T1_winding_$k"])
        end
        @test vals[:, 1, 2, 2] == collect(written[:, "T2_winding_1"])
        @test all(isnan, vals[:, 2:3, 2, :])
        (vals, _) = IS.read_dataset(a, "m", time_first_name)
        @test vals[:, 1, 2] == collect(written[:, "L1"])
    end

    @testset "part rows and aggregate rows at one position give separate datasets" begin
        rows = Dict(
            1 => _aggregate_rows(
                "branch_aggregates",
                "grp" => [MockComponentType(3), MockAggregateMember(601)],
            ),
        )
        (model, store) = _aggregate_fixture(
            key, rows, ["T1_winding_2", "grp", "L1"]; parts = Dict(1 => _winding_rows()),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [name, part_name, name * "__aggregates"]
        written = last(collect(values(store.variables[key])))
        (vals, _) = IS.read_dataset(a, "m", part_name)
        @test size(vals) == (3, 3, 1, 2)
        @test vals[:, 2, 1, 2] == collect(written["T1_winding_2", :])
        @test all(isnan, vals[:, [1, 3], 1, :])
        (vals, _) = IS.read_dataset(a, "m", name * "__aggregates")
        @test vals[:, 1, 2] == collect(written["grp", :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "the concrete types hook sees no part rows" begin
        outage_key = IOM.VariableKey(AggregateOutageVariable, MockComponentType)
        outage_name = IOM.encode_key_as_string(outage_key)
        (model, store) = _aggregate_fixture(
            outage_key, no_rows, ["a1", "T2_winding_1", "b2"];
            parts = Dict(1 => _winding_rows()),
        )
        empty!(_CONCRETE_TYPE_LABELS)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test sort!(unique(_CONCRETE_TYPE_LABELS)) == ["a1", "b2"]
        @test _dataset_names(a) == [
            outage_name * "__MockOutageA",
            outage_name * "__MockOutageB",
            outage_name * "__MockTransformer3W",
        ]
        empty!(_CONCRETE_TYPE_LABELS)
        @test isnothing(IOM.check_output_traits(model))
        @test sort!(unique(_CONCRETE_TYPE_LABELS)) == ["a1", "b2"]
    end

    @testset "part rows that do not fit fail before the solve" begin
        t1 = MockTransformer3W("T1", 701)
        for (rows, why) in (
            (_part_rows("", "T1_winding_1" => (t1, 1)), "no axis name"),
            (_part_rows("winding", "T1_winding_1" => (t1, 4)), "part 4"),
            (
                _part_rows(
                    "winding",
                    "T1_winding_1" => (t1, 1),
                    "T1_winding_2" => (t1, 1),
                ),
                "the same part",
            ),
        )
            (model, store) = _aggregate_fixture(
                key, no_rows, ["T1_winding_1", "T1_winding_2", "L1"];
                parts = Dict(1 => rows),
            )
            write_msg = _argument_error_message(mktempdir(), store, 2, model)
            @test occursin("Model m,", write_msg)
            for msg in (write_msg, _check_error_message(model))
                @test occursin(name, msg)
                @test occursin("\"T1_winding_1\"", msg)
                @test occursin(why, msg)
            end
        end
    end

    @testset "a row that is an aggregate row and a part row fails" begin
        rows = Dict(
            1 => _aggregate_rows(
                "branch_aggregates",
                "T1_winding_1" => [MockAggregateMember(601)],
            ),
        )
        (model, store) = _aggregate_fixture(
            key, rows, ["T1_winding_1", "L1"]; parts = Dict(1 => _winding_rows()),
        )
        for msg in (
            _argument_error_message(mktempdir(), store, 2, model),
            _check_error_message(model),
        )
            @test occursin(name, msg)
            @test occursin("\"T1_winding_1\"", msg)
            @test occursin("aggregate row and a part row", msg)
        end
    end

    @testset "rows that split off at two positions fail" begin
        pair_key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        aggregate =
            _aggregate_rows("branch_aggregates", "grp" => [MockAggregateMember(601)])
        for (rows, parts, second_labels) in (
            (no_rows, Dict(1 => _winding_rows(), 2 => _winding_rows()), "T2_winding_1"),
            (Dict(2 => aggregate), Dict(1 => _winding_rows()), "grp"),
        )
            (model, store) = _aggregate_fixture(
                pair_key, rows, ["h1", "T1_winding_1"], ["g1", second_labels];
                parts = parts,
            )
            write_msg = _argument_error_message(mktempdir(), store, 2, model)
            @test occursin("Model m,", write_msg)
            for msg in (write_msg, _check_error_message(model))
                @test occursin(IOM.encode_key_as_string(pair_key), msg)
                @test occursin(
                    "index positions [1, 2] have aggregate rows or part rows",
                    msg,
                )
            end
        end
    end

    @testset "part rows of a sparse entry with a label position" begin
        sparse_key = IOM.VariableKey(SparseTrancheVariable, MockComponentType)
        sparse_name = IOM.encode_key_as_string(sparse_key)
        (sparse_model, store, _) =
            _sparse_fixture(sparse_key, [("g1", "1"), ("T1_winding_1", "2")])
        model = AggregateTestModel(
            IOM.get_optimization_container(sparse_model),
            no_rows,
            Dict(1 => _winding_rows()),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        part = sparse_name * "__MockTransformer3W"
        @test _dataset_names(a) == [sparse_name, part]
        renamed = "tranche_sparsetranchevariable__mockcomponenttype__mocktransformer3w"
        @test IS.get_axis_names(IS.get_dataset(IS.get_model(a, "m"), part)) ==
              ["execution", "MockTransformer3W", "winding", renamed, "horizon"]
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1"]
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["2"]
        @test IS.get_labels(IS.get_axis(a, "m", "winding")) == _WINDINGS
        written = last(collect(values(store.variables[sparse_key])))
        (vals, _) = IS.read_dataset(a, "m", part)
        @test size(vals) == (3, 1, 3, 1, 2)
        @test vals[:, 1, 1, 1, 2] == collect(written["T1_winding_1__2", :])
        @test count(!isnan, vals[1, :, :, 1, 2]) == 1
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end
end

struct SharedRowsVariable <: IOM.VariableType end
struct SharedRowsDenseVariable <: IOM.VariableType end
for T in (SharedRowsVariable, SharedRowsDenseVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end

# The component types of two keys of one entry type.
struct MockKeyU1 <: IS.InfrastructureSystemsComponent end
struct MockKeyU2 <: IS.InfrastructureSystemsComponent end
for U in (MockKeyU1, MockKeyU2)
    @eval IOM.output_index(::IOM.VariableKey{SharedRowsVariable, $U}) =
        IOM.OutputIndex((MockOutageAttribute, MockComponentType), 3)
    @eval IOM.output_index(::IOM.VariableKey{SharedRowsDenseVariable, $U}) =
        IOM.OutputIndex((MockComponentType,), 2)
end

IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockOutageAttribute},
    labels::Vector{String},
) = ([200 + parse(Int, l[end:end]) for l in labels], labels)

# The values of the store row `label` in execution `e`: the same in every key that holds it.
_row_values(label::String, e::Int) = [100.0 * e + 10.0 * t + sum(Int, label) for t in 1:3]

_same_row_values(::IOM.OptimizationContainerKey, label::String, e::Int) =
    _row_values(label, e)

"""
Return a decision store that holds each key of `labels_by_key` over its labels, with the
values `value(key, label, execution)` of each row.
"""
function _rows_store(labels_by_key::Vector{<:Pair}, value::Function = _same_row_values)
    store = IOM.DecisionModelStore()
    for (key, labels) in labels_by_key
        store.variables[key] = IOM.OrderedDict(
            t => DenseAxisArray(
                permutedims(reduce(hcat, [value(key, l, e) for l in labels])),
                labels,
                1:3,
            ) for (e, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
        )
    end
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return store
end

"Return `value(key, label, e)` with 1 added to the row `label` of `key` in execution `e`."
function _differing_values(differ_key, differ_label::String, differ_execution::Int)
    function value(key::IOM.OptimizationContainerKey, label::String, e::Int)
        if key == differ_key && label == differ_label && e == differ_execution
            return _row_values(label, e) .+ 1.0
        end
        return _row_values(label, e)
    end
    return value
end

"Return the name of the first component or aggregate axis of the dataset `name` of `entry`."
_entity_axis_name(entry, name::String) = IS.get_axis_names(IS.get_dataset(entry, name))[2]

# The values of the cell (`outage`, `component`) in execution `e`: the same in every key that
# holds it.
_cell_values(outage::String, component::String, e::Int) =
    [100.0 * e + 10.0 * t + sum(Int, outage) + 0.5 * sum(Int, component) for t in 1:3]

"""
Return a decision store that holds each key of `grids`, `key => (outages, components)`, over
those labels and three time steps, with the values of `_cell_values`. The cell `differ`,
`(key, outage, component, execution)`, gets 1 added.
"""
function _grid_store(grids::Vector{<:Pair}, differ::Tuple = ())
    store = IOM.DecisionModelStore()
    for (key, (outages, components)) in grids
        store.variables[key] = IOM.OrderedDict(
            t => _grid_array(key, outages, components, e, differ) for
            (e, t) in enumerate((DateTime(2024, 1, 1), DateTime(2024, 1, 2)))
        )
    end
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return store
end

function _grid_array(
    key,
    outages::Vector{String},
    components::Vector{String},
    e::Int,
    differ,
)
    data = Array{Float64}(undef, length(outages), length(components), 3)
    for (i, o) in enumerate(outages), (j, g) in enumerate(components)
        data[i, j, :] = _cell_values(o, g, e)
        if (key, o, g, e) == differ
            data[i, j, :] .+= 1.0
        end
    end
    return DenseAxisArray(data, outages, components, 1:3)
end

@testset "Outputs writer shared rows" begin
    u1 = IOM.VariableKey(SharedRowsVariable, MockKeyU1)
    u2 = IOM.VariableKey(SharedRowsVariable, MockKeyU2)
    (n1, n2) = (IOM.encode_key_as_string(u1), IOM.encode_key_as_string(u2))
    d1 = IOM.VariableKey(SharedRowsDenseVariable, MockKeyU1)
    d2 = IOM.VariableKey(SharedRowsDenseVariable, MockKeyU2)
    (m1, m2) = (IOM.encode_key_as_string(d1), IOM.encode_key_as_string(d2))
    no_rows = Dict{Int, IOM.AggregateRows}()

    # `u1` holds (o1, g1); `u2` holds (o1, g1) and (o2, g2). Both entries are sparse.
    function sparse_model()
        container = mock_output_container(1:3)
        _add_sparse_key!(container, u1, [("o1", "g1")])
        _add_sparse_key!(container, u2, [("o1", "g1"), ("o2", "g2")])
        return AggregateTestModel(container, no_rows)
    end
    sparse_labels = [u1 => ["o1__g1"], u2 => ["o1__g1", "o2__g2"]]

    @testset "shared rows are written once" begin
        store = _rows_store(sparse_labels)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = sparse_model()),
        )
        @test _dataset_names(a) == [n1, n2]
        entry = IS.get_model(a, "m")
        data = IS.read_axis_data(a, "m", _entity_axis_name(entry, n1))
        @test IS.get_labels(data) == reshape(["o1", "g1"], 2, 1)
        @test IS.get_ids(data) == reshape([201, 1], 2, 1)
        data = IS.read_axis_data(a, "m", _entity_axis_name(entry, n2))
        @test IS.get_labels(data) == reshape(["o2", "g2"], 2, 1)
        @test IS.get_ids(data) == reshape([202, 2], 2, 1)
        for e in 1:2
            @test IS.read_dataset(a, "m", n1)[1][:, 1, e] == _row_values("o1__g1", e)
            @test IS.read_dataset(a, "m", n2)[1][:, 1, e] == _row_values("o2__g2", e)
        end
        @test IS.axis_signature(entry, IS.get_dataset(entry, n1)) ==
              IS.axis_signature(entry, IS.get_dataset(entry, n2))
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "shared rows must agree" begin
        dir = mktempdir()
        store = _rows_store(sparse_labels, _differing_values(u2, "o1__g1", 2))
        msg = _argument_error_message(dir, store, 2, sparse_model())
        @test occursin("Model m", msg)
        @test occursin(n1, msg)
        @test occursin(n2, msg)
        @test occursin("(\"o1\", \"g1\")", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "a dense key leaves out the rows of an earlier key" begin
        store = _rows_store([d1 => ["g1", "g2"], d2 => ["g2", "g3"]])
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = AggregateTestModel(no_rows)),
        )
        @test _dataset_names(a) == [m1, m2]
        entry = IS.get_model(a, "m")
        @test IS.get_labels(IS.read_axis_data(a, "m", _entity_axis_name(entry, m1))) ==
              ["g1" "g2"]
        @test IS.get_labels(IS.read_axis_data(a, "m", _entity_axis_name(entry, m2))) ==
              reshape(["g3"], 1, 1)
        @test IS.read_dataset(a, "m", m2)[1][:, 1, 2] == _row_values("g3", 2)
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "a dataset left with no rows is left out, and its rows are checked" begin
        labels_by_key = [d1 => ["g1", "g2"], d2 => ["g2"]]
        a = IS.open_outputs_reader(
            _test_write(
                mktempdir(),
                _rows_store(labels_by_key),
                2;
                model = AggregateTestModel(no_rows),
            ),
        )
        @test _dataset_names(a) == [m1]
        store = _rows_store(labels_by_key, _differing_values(d2, "g2", 1))
        msg = _argument_error_message(mktempdir(), store, 2, AggregateTestModel(no_rows))
        @test occursin(m1, msg)
        @test occursin(m2, msg)
        @test occursin("(\"g2\")", msg)
        @test occursin("execution 1", msg)
    end

    @testset "an emulation store checks shared rows" begin
        # The row g2 holds NaN in execution 2 in both keys.
        first = [1.0 3.0 5.0 7.0; 2.0 NaN 6.0 8.0]
        function emulation_store(second::Matrix{Float64})
            store = IOM.EmulationModelStore()
            IOM.set_dataset!(
                store.data_container,
                d1,
                IOM.InMemoryDataset(DenseAxisArray(first, ["g1", "g2"], 1:4)),
            )
            IOM.set_dataset!(
                store.data_container,
                d2,
                IOM.InMemoryDataset(DenseAxisArray(second, ["g2", "g3"], 1:4)),
            )
            for i in 1:4
                store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
            end
            return store
        end
        same = [2.0 NaN 6.0 8.0; 9.0 10.0 11.0 12.0]
        a = IS.open_outputs_reader(
            _test_write(
                mktempdir(),
                emulation_store(same),
                4;
                model = AggregateTestModel(no_rows),
            ),
        )
        @test _dataset_names(a) == [m1, m2]
        @test IS.read_dataset(a, "m", m2)[1] == same[[2], :]
        differ = copy(same)
        differ[1, 3] = 0.0
        msg = _argument_error_message(
            mktempdir(), emulation_store(differ), 4, AggregateTestModel(no_rows),
        )
        @test occursin(m1, msg)
        @test occursin(m2, msg)
        @test occursin("(\"g2\")", msg)
        @test occursin("execution 3", msg)
    end

    @testset "shared aggregate rows are written once" begin
        rows = Dict(
            1 => _aggregate_rows(
                "branch_aggregates",
                "grp" => [MockComponentType(3), MockAggregateMember(601)],
            ),
        )
        store = _rows_store([d1 => ["g1", "grp"], d2 => ["g2", "grp"]])
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = AggregateTestModel(rows)),
        )
        @test _dataset_names(a) == [m1, m1 * "__aggregates", m2]
        data = IS.read_axis_data(a, "m", "branch_aggregates")
        @test IS.get_labels(data) == ["grp"]
        @test IS.get_member_ids(data, 1) == [3, 601]
        @test IS.read_dataset(a, "m", m1 * "__aggregates")[1][:, 1, 2] ==
              _row_values("grp", 2)
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "a dense part grid keeps every part when it leaves out rows" begin
        t1_windings = ["T1_winding_1", "T1_winding_2", "T1_winding_3"]
        store = _rows_store([d1 => t1_windings, d2 => vcat(t1_windings, "T2_winding_1")])
        model = AggregateTestModel(no_rows, Dict(1 => _winding_rows()))
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        (p1, p2) = (m1 * "__MockTransformer3W", m2 * "__MockTransformer3W")
        @test _dataset_names(a) == [p1, p2]
        entry = IS.get_model(a, "m")
        (_, transformers, winding, _) = IS.get_axis_names(IS.get_dataset(entry, p2))
        @test winding == "winding"
        @test IS.get_labels(IS.get_axis(a, "m", "winding")) == _WINDINGS
        @test IS.get_labels(IS.read_axis_data(a, "m", transformers)) ==
              reshape(["T2"], 1, 1)
        (vals, _) = IS.read_dataset(a, "m", p2)
        @test size(vals) == (3, 3, 1, 2)
        for e in 1:2
            @test vals[:, 1, 1, e] == _row_values("T2_winding_1", e)
        end
        @test all(isnan, vals[:, 2:3, 1, :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    # Dense keys over an outage axis and a component axis: the writer leaves out a row of the
    # later key when the earlier keys hold every tuple it forms with the other axis.
    @testset "a dense key leaves out an outage that an earlier key holds whole" begin
        store = _grid_store([
            u1 => (["o1"], ["g1", "g2"]),
            u2 => (["o1", "o2"], ["g1", "g2"]),
        ])
        model = AggregateTestModel(no_rows)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [n1, n2]
        entry = IS.get_model(a, "m")
        (outages, components) = IS.get_axis_names(IS.get_dataset(entry, n2))[2:3]
        @test IS.get_labels(IS.read_axis_data(a, "m", outages)) == reshape(["o2"], 1, 1)
        @test IS.get_labels(IS.read_axis_data(a, "m", components)) == ["g1" "g2"]
        (vals, _) = IS.read_dataset(a, "m", n2)
        @test size(vals) == (3, 2, 1, 2)
        for (j, g) in enumerate(["g1", "g2"]), e in 1:2
            @test vals[:, j, 1, e] == _cell_values("o2", g, e)
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
        store = _grid_store([u1 => (["o1"], ["g1"]), u2 => (["o1"], ["g2"])])
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = AggregateTestModel(no_rows)),
        )
        @test _dataset_names(a) == [n1, n2]
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "dense keys that share part of an outage fail before the solve" begin
        store = _grid_store([u1 => (["o1"], ["g1"]), u2 => (["o1", "o2"], ["g1", "g2"])])
        model = AggregateTestModel(no_rows)
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin("Model m:", write_msg)
        check_msg = _check_error_message(model)
        @test occursin("Model aggregate_test_model:", check_msg)
        for msg in (write_msg, check_msg)
            @test occursin(n1, msg)
            @test occursin(n2, msg)
            @test occursin(
                "the tuple [(\"o1\") with ids [201]; (\"g1\") with ids [1]]",
                msg,
            )
        end
    end

    @testset "the values of a left-out outage must agree" begin
        dir = mktempdir()
        store = _grid_store(
            [u1 => (["o1"], ["g1", "g2"]), u2 => (["o1", "o2"], ["g1", "g2"])],
            (u2, "o1", "g2", 2),
        )
        msg = _argument_error_message(dir, store, 2, AggregateTestModel(no_rows))
        @test occursin("Model m:", msg)
        @test occursin(n1, msg)
        @test occursin(n2, msg)
        @test occursin("the tuple [(\"o1\") with ids [201]; (\"g2\") with ids [2]]", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end
end

abstract type AbstractMockBranch <: IS.InfrastructureSystemsComponent end

# A branch with a name and an id, for the monitored rows and the aggregate members of a
# monitored position.
struct MockLine <: AbstractMockBranch
    name::String
    internal::IS.InfrastructureSystemsInternal
end
MockLine(name::String, id::Int) =
    MockLine(name, IS.InfrastructureSystemsInternal(; id = id))
IOM.resolve_ids_and_names(::MockSystem, ::Type{MockLine}, labels::Vector{String}) =
    ([800 + parse(Int, l[end:end]) for l in labels], labels)

# Indexed (outage, monitored branch, time), as POM's security-constrained branch entries
# are.
struct MonitoredFlowVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{MonitoredFlowVariable}) = IS.SU
IOM.quantity_kind(::Type{MonitoredFlowVariable}) = "ActivePower"
IOM.output_value_factor(::Type{MonitoredFlowVariable}) = 1.0
for U in (MockKeyU1, MockKeyU2)
    @eval IOM.output_index(::IOM.VariableKey{MonitoredFlowVariable, $U}) =
        IOM.OutputIndex((AbstractMockOutage, AbstractMockBranch), 3)
end

# An outage with an odd number is a `MockOutageA`, any other a `MockOutageB`.
function _numbered_outage_type(label::String)
    if isodd(parse(Int, label[end:end]))
        return MockOutageA
    end
    return MockOutageB
end

# A monitored label that starts with "L" is a line. Any other label gets a type that is not
# a branch, which the writer rejects.
function _monitored_type(label::String)
    if startswith(label, "L")
        return MockLine
    end
    return MockTransformer3W
end

function IOM.output_concrete_types(
    ::AggregateTestModel,
    ::IOM.VariableKey{MonitoredFlowVariable, U},
    position::Int,
    labels::Vector{String},
) where {U}
    if position == 1
        return DataType[_numbered_outage_type(l) for l in labels]
    end
    return DataType[_monitored_type(l) for l in labels]
end

"""
Return a model whose container holds each sparse key of `tuples_by_key` over its tuples, and
whose `output_aggregate_rows` and `output_part_rows` give `rows` and `parts`; and a decision
store with the values `value(key, store column, execution)`.
"""
function _monitored_fixture(
    tuples_by_key::Vector{<:Pair};
    rows::Dict{Int, IOM.AggregateRows} = Dict{Int, IOM.AggregateRows}(),
    parts::Dict{Int, IOM.PartRows} = Dict{Int, IOM.PartRows}(),
    value::Function = _same_row_values,
)
    container = mock_output_container(1:3)
    labels_by_key = [
        key => _add_sparse_key!(container, key, tuples) for (key, tuples) in tuples_by_key
    ]
    return (AggregateTestModel(container, rows, parts), _rows_store(labels_by_key, value))
end

@testset "Outputs writer sparse aggregate rows and part rows" begin
    k1 = IOM.VariableKey(MonitoredFlowVariable, MockKeyU1)
    k2 = IOM.VariableKey(MonitoredFlowVariable, MockKeyU2)
    (n1, n2) = (IOM.encode_key_as_string(k1), IOM.encode_key_as_string(k2))
    group = Dict(
        2 => _aggregate_rows(
            "branch_aggregates",
            "grp" => [MockLine("L2", 802), MockAggregateMember(902)],
        ),
    )
    two_groups = Dict(
        2 => _aggregate_rows(
            "branch_aggregates",
            "grp" => [MockLine("L2", 802), MockAggregateMember(902)],
            "grp2" => [MockAggregateMember(903)],
        ),
    )

    @testset "sparse part rows" begin
        (model, store) = _monitored_fixture(
            [
                k1 => [
                    ("o1", "T1_winding_1"),
                    ("o1", "T1_winding_2"),
                    ("o2", "T1_winding_3"),
                    ("o1", "L1"),
                ],
            ];
            parts = Dict(2 => _winding_rows()),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [
            n1 * "__MockOutageA__MockLine",
            n1 * "__MockOutageA__MockTransformer3W",
            n1 * "__MockOutageB__MockTransformer3W",
        ]
        entry = IS.get_model(a, "m")
        for (type, outage, id, present) in
            (("MockOutageA", "o1", 201, [1, 2]), ("MockOutageB", "o2", 302, [3]))
            name = n1 * "__" * type * "__MockTransformer3W"
            axis = type * "__MockTransformer3W"
            dataset = IS.get_dataset(entry, name)
            @test IS.get_axis_names(dataset) == ["execution", axis, "winding", "horizon"]
            @test IS.component_column_types(entry, dataset) == [[type, "MockTransformer3W"]]
            data = IS.read_axis_data(a, "m", axis)
            @test IS.get_labels(data) == reshape([outage, "T1"], 2, 1)
            @test IS.get_ids(data) == reshape([id, 701], 2, 1)
            (vals, _) = IS.read_dataset(a, "m", name)
            @test size(vals) == (3, 3, 1, 2)
            for k in 1:3, e in 1:2
                if k in present
                    @test vals[:, k, 1, e] == _row_values("$(outage)__T1_winding_$k", e)
                else
                    @test all(isnan, vals[:, k, 1, e])
                end
            end
        end
        @test IS.get_labels(IS.get_axis(a, "m", "winding")) == _WINDINGS
        (vals, _) = IS.read_dataset(a, "m", n1 * "__MockOutageA__MockLine")
        @test vals[:, 1, 2] == _row_values("o1__L1", 2)
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "sparse aggregate rows" begin
        (model, store) = _monitored_fixture(
            [k1 => [("o1", "grp"), ("o2", "grp"), ("o1", "L1")]];
            rows = group,
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [
            n1 * "__MockOutageA__MockLine",
            n1 * "__MockOutageA__aggregates",
            n1 * "__MockOutageB__aggregates",
        ]
        entry = IS.get_model(a, "m")
        for (type, outage, id) in (("MockOutageA", "o1", 201), ("MockOutageB", "o2", 302))
            name = n1 * "__" * type * "__aggregates"
            @test IS.get_axis_names(IS.get_dataset(entry, name)) ==
                  ["execution", type, "branch_aggregates", "horizon"]
            data = IS.read_axis_data(a, "m", type)
            @test IS.get_labels(data) == reshape([outage], 1, 1)
            @test IS.get_ids(data) == reshape([id], 1, 1)
            (vals, _) = IS.read_dataset(a, "m", name)
            @test size(vals) == (3, 1, 1, 2)
            for e in 1:2
                @test vals[:, 1, 1, e] == _row_values("$(outage)__grp", e)
            end
        end
        data = IS.read_axis_data(a, "m", "branch_aggregates")
        @test IS.get_labels(data) == ["grp"]
        @test IS.get_member_ids(data, 1) == [802, 902]
        @test IS.get_member_types(data, 1) == ["MockLine", "MockAggregateMember"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end

    @testset "a sparse aggregate dataset holds the fill value where a pair has no row" begin
        (model, store) =
            _monitored_fixture([k1 => [("o1", "grp"), ("o3", "grp2")]]; rows = two_groups)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        name = n1 * "__MockOutageA__aggregates"
        @test _dataset_names(a) == [name]
        @test IS.get_labels(IS.read_axis_data(a, "m", "MockOutageA")) == ["o1" "o3"]
        @test IS.get_labels(IS.read_axis_data(a, "m", "branch_aggregates")) ==
              ["grp", "grp2"]
        (vals, _) = IS.read_dataset(a, "m", name)
        @test size(vals) == (3, 2, 2, 2)
        for e in 1:2
            @test vals[:, 1, 1, e] == _row_values("o1__grp", e)
            @test vals[:, 2, 2, e] == _row_values("o3__grp2", e)
        end
        @test all(isnan, vals[:, 2, 1, :])
        @test all(isnan, vals[:, 1, 2, :])
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "aggregate rows and part rows at one position give separate datasets" begin
        (model, store) = _monitored_fixture(
            [k1 => [("o1", "grp"), ("o1", "T1_winding_2"), ("o1", "L1")]];
            rows = group,
            parts = Dict(2 => _winding_rows()),
        )
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [
            n1 * "__MockOutageA__MockLine",
            n1 * "__MockOutageA__MockTransformer3W",
            n1 * "__MockOutageA__aggregates",
        ]
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "sparse aggregate rows shared by two keys" begin
        tuples = [k1 => [("o1", "grp"), ("o1", "L1")], k2 => [("o1", "grp"), ("o2", "grp")]]
        (model, store) = _monitored_fixture(tuples; rows = group)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [
            n1 * "__MockOutageA__MockLine",
            n1 * "__MockOutageA__aggregates",
            n2 * "__MockOutageB__aggregates",
        ]
        (vals, _) = IS.read_dataset(a, "m", n1 * "__MockOutageA__aggregates")
        @test vals[:, 1, 1, 2] == _row_values("o1__grp", 2)
        (vals, _) = IS.read_dataset(a, "m", n2 * "__MockOutageB__aggregates")
        @test size(vals) == (3, 1, 1, 2)
        @test vals[:, 1, 1, 2] == _row_values("o2__grp", 2)
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))

        dir = mktempdir()
        (model, store) = _monitored_fixture(
            tuples;
            rows = group,
            value = _differing_values(k2, "o1__grp", 2),
        )
        msg = _argument_error_message(dir, store, 2, model)
        @test occursin(n1, msg)
        @test occursin(n2, msg)
        @test occursin(n1 * "__MockOutageA__aggregates", msg)
        @test occursin("(\"grp\") with member ids [802, 902]", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "sparse aggregate rows that two keys share in part fail before the solve" begin
        (model, store) = _monitored_fixture(
            [
                k1 => [("o1", "grp")],
                k2 => [("o1", "grp"), ("o1", "grp2"), ("o3", "grp")],
            ];
            rows = two_groups,
        )
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin("Model m:", write_msg)
        check_msg = _check_error_message(model)
        @test occursin("Model aggregate_test_model:", check_msg)
        for msg in (write_msg, check_msg)
            @test occursin("dataset $(n1)__MockOutageA__aggregates of key $n1", msg)
            @test occursin("dataset $(n2)__MockOutageA__aggregates of key $n2", msg)
            @test occursin(
                "the tuple [(\"o1\") with ids [201]; (\"grp\") with member ids [802, 902]]",
                msg,
            )
        end
    end

    @testset "rows that split off at two positions of a sparse entry fail" begin
        rows = Dict(
            1 => _aggregate_rows("outage_aggregates", "oagg" => [MockAggregateMember(904)]),
            2 => group[2],
        )
        (model, store) = _monitored_fixture([k1 => [("oagg", "grp"), ("o1", "L1")]]; rows)
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin("Model m,", write_msg)
        for msg in (write_msg, _check_error_message(model))
            @test occursin(n1, msg)
            @test occursin("index positions [1, 2] have aggregate rows or part rows", msg)
        end
    end

    @testset "check_output_traits reaches sparse splits" begin
        t1 = MockTransformer3W("T1", 701)
        parts = Dict(
            2 => _part_rows(
                "winding",
                "T1_winding_1" => (t1, 1),
                "T1_winding_2" => (t1, 2),
            ),
        )
        (model, store) = _monitored_fixture(
            [
                k1 => [
                    ("o1", "T1_winding_1"),
                    ("o1", "T1_winding_2"),
                    ("o1", "T1_winding_3"),
                    ("o1", "grp"),
                ],
            ];
            rows = group,
            parts = parts,
        )
        check_msg = _check_error_message(model)
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin("Model m,", write_msg)
        for msg in (check_msg, write_msg)
            @test occursin(n1, msg)
            @test occursin("\"T1_winding_3\"", msg)
            @test occursin("AbstractMockBranch", msg)
        end
    end

    @testset "a failing meaning is reported once and an unresolved label on its own" begin
        failing = IOM.VariableKey(SharedRowsVariable, MockKeyU1, "zz")
        model = AggregateTestModel(Dict{Int, IOM.AggregateRows}())
        _register_dense_keys!(model, _grid_store([failing => (["o1"], ["g1"])]))
        msg = _check_error_message(model)
        meaning = "key $(IOM.encode_key_as_string(failing)): no output_key_meaning method"
        @test length(findall(meaning, msg)) == 1
        @test !occursin("cannot leave out", msg)

        unresolved = IOM.VariableKey(SharedRowsVariable, MockKeyU1)
        model = AggregateTestModel(Dict{Int, IOM.AggregateRows}())
        _register_dense_keys!(model, _grid_store([unresolved => (["ox"], ["g1"])]))
        msg = _check_error_message(model)
        @test occursin(IOM.encode_key_as_string(unresolved), msg)
        @test occursin("cannot resolve the MockOutageAttribute labels", msg)
        @test !occursin("cannot leave out", msg)
    end

    @testset "a later row on a fill cell of an earlier aggregate grid fails" begin
        # The grid of `k1` covers (o3, grp) without a row there.
        (model, store) = _monitored_fixture(
            [k1 => [("o1", "grp"), ("o3", "grp2")], k2 => [("o3", "grp")]];
            rows = two_groups,
        )
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        @test occursin("Model m:", write_msg)
        check_msg = _check_error_message(model)
        @test occursin("Model aggregate_test_model:", check_msg)
        for msg in (write_msg, check_msg)
            @test occursin(
                "dataset $(n2)__MockOutageA__aggregates of key $n2 holds the tuple " *
                "[(\"o3\") with ids [203]; (\"grp\") with member ids [802, 902]]",
                msg,
            )
            @test occursin(
                "the grid of dataset $(n1)__MockOutageA__aggregates of key $n1 covers " *
                "without a row there",
                msg,
            )
            @test !occursin("values differ", msg)
        end
    end

    @testset "a later part on a fill cell of an earlier part grid fails" begin
        (model, store) = _monitored_fixture(
            [
                k1 => [("o1", "T1_winding_1"), ("o1", "T1_winding_2")],
                k2 => [("o1", "T1_winding_3")],
            ];
            parts = Dict(2 => _winding_rows()),
        )
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        check_msg = _check_error_message(model)
        for msg in (write_msg, check_msg)
            @test occursin(
                "dataset $(n2)__MockOutageA__MockTransformer3W of key $n2 holds the " *
                "tuple [(\"o1\", \"T1\") with ids [201, 701]; winding \"tertiary\"]",
                msg,
            )
            @test occursin(
                "the grid of dataset $(n1)__MockOutageA__MockTransformer3W of key $n1 " *
                "covers without a row there",
                msg,
            )
        end
    end

    @testset "a fill cell of a left-out row is not compared" begin
        tuples = [
            k1 => [("o1", "T1_winding_1"), ("o1", "T1_winding_2"), ("o1", "T1_winding_3")],
            k2 => [("o1", "T1_winding_1"), ("o1", "T1_winding_2")],
        ]
        parts = Dict(2 => _winding_rows())
        (model, store) = _monitored_fixture(tuples; parts = parts)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [n1 * "__MockOutageA__MockTransformer3W"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))

        dir = mktempdir()
        (model, store) = _monitored_fixture(
            tuples;
            parts = parts,
            value = _differing_values(k2, "o1__T1_winding_2", 2),
        )
        msg = _argument_error_message(dir, store, 2, model)
        @test occursin("(\"o1\", \"T1\") with ids [201, 701]", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "an emulation store writes a sparse aggregate dataset" begin
        tuples =
            [k1 => [("o1", "grp"), ("o3", "grp2"), ("o1", "L1")], k2 => [("o1", "grp")]]
        (model, _) = _monitored_fixture(tuples; rows = two_groups)
        emulation_row(label::String) = [sum(Int, label) + 10.0 * t for t in 1:4]
        function emulation_store(differ::Bool)
            store = IOM.EmulationModelStore()
            for (key, key_tuples) in tuples
                labels = sort!(String[join(t, "__") for t in key_tuples])
                data = permutedims(reduce(hcat, [emulation_row(l) for l in labels]))
                if differ && key == k2
                    data[1, 3] += 1.0
                end
                IOM.set_dataset!(
                    store.data_container,
                    key,
                    IOM.InMemoryDataset(DenseAxisArray(data, labels, 1:4)),
                )
            end
            for i in 1:4
                store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
            end
            return store
        end
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), emulation_store(false), 4; model = model),
        )
        name = n1 * "__MockOutageA__aggregates"
        @test _dataset_names(a) == [n1 * "__MockOutageA__MockLine", name]
        (vals, axes) = IS.read_dataset(a, "m", name)
        @test axes == ["branch_aggregates", "MockOutageA", "time"]
        @test size(vals) == (2, 2, 4)
        @test vals[1, 1, :] == emulation_row("o1__grp")
        @test vals[2, 2, :] == emulation_row("o3__grp2")
        @test all(isnan, vals[2, 1, :])
        @test all(isnan, vals[1, 2, :])
        @test isnothing(IS.validate_document(IS.get_document(a)))

        msg = _argument_error_message(mktempdir(), emulation_store(true), 4, model)
        @test occursin(name, msg)
        @test occursin("(\"grp\") with member ids [802, 902]", msg)
        @test occursin("execution 3", msg)
    end

    @testset "a later row is left out when an earlier key holds each of its rows" begin
        # The grid of `k2` covers (o1, grp2) and (o3, grp) without rows there.
        tuples = [k1 => [("o1", "grp")], k2 => [("o1", "grp"), ("o3", "grp2")]]
        (model, store) = _monitored_fixture(tuples; rows = two_groups)
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        later = n2 * "__MockOutageA__aggregates"
        @test _dataset_names(a) == [n1 * "__MockOutageA__aggregates", later]
        (vals, _) = IS.read_dataset(a, "m", later)
        @test size(vals) == (3, 1, 1, 2)
        for e in 1:2
            @test vals[:, 1, 1, e] == _row_values("o3__grp2", e)
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))

        dir = mktempdir()
        (model, store) = _monitored_fixture(
            tuples;
            rows = two_groups,
            value = _differing_values(k2, "o1__grp", 2),
        )
        msg = _argument_error_message(dir, store, 2, model)
        @test occursin("(\"o1\") with ids [201]; (\"grp\") with member ids [802, 902]", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end
end

struct SharedTrancheVariable <: IOM.VariableType end
struct OutageTrancheVariable <: IOM.VariableType end
struct RepeatedBoundVariable <: IOM.VariableType end
for T in (SharedTrancheVariable, OutageTrancheVariable, RepeatedBoundVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
for U in (MockKeyU1, MockKeyU2)
    @eval IOM.output_index(::IOM.VariableKey{SharedTrancheVariable, $U}) =
        IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
    @eval IOM.output_index(::IOM.VariableKey{OutageTrancheVariable, $U}) = IOM.OutputIndex(
        (MockOutageAttribute, MockComponentType, IOM.LabelPosition("tranche")),
        4,
    )
end
IOM.output_index(::IOM.VariableKey{RepeatedBoundVariable, MockComponentType}) =
    IOM.OutputIndex(
        (
            MockComponentType,
            IOM.RenamedLabelPosition("bound", Dict("lb" => "limit", "ub" => "limit")),
        ),
        3,
    )

@testset "Outputs writer label axes of shared rows" begin
    t1 = IOM.VariableKey(SharedTrancheVariable, MockKeyU1)
    t2 = IOM.VariableKey(SharedTrancheVariable, MockKeyU2)
    (n1, n2) = (IOM.encode_key_as_string(t1), IOM.encode_key_as_string(t2))
    same_values(::IOM.OptimizationContainerKey, ::String, e::Int) = [1.0, 2.0, 3.0] .+ e
    other_labels = [t1 => [("g1", "1")], t2 => [("g1", "2")]]
    # The label axis of `t2` when `tranche` holds other labels.
    renamed = "tranche_sharedtranchevariable__mockkeyu2"
    shared_row =
        "dataset $n1 of key $n1 and dataset $n2 of key $n2 both hold the row " *
        "(\"g1\") with ids [1]"
    uncovered_cell =
        "key $n2 has a value at the cell [(\"g1\") with ids [1]; tranche \"2\"], " *
        "which no earlier key holds"

    for (case, tuples, value) in (
        ("other labels", other_labels, _same_row_values),
        ("other labels and the same values", other_labels, same_values),
        (
            "more labels",
            [t1 => [("g1", "1")], t2 => [("g1", "1"), ("g1", "2")]],
            _same_row_values,
        ),
    )
        @testset "a shared row with $case fails before the solve" begin
            (model, store) = _monitored_fixture(tuples; value = value)
            write_msg = _argument_error_message(mktempdir(), store, 2, model)
            @test occursin("Model m:", write_msg)
            check_msg = _check_error_message(model)
            @test occursin("Model aggregate_test_model:", check_msg)
            for msg in (write_msg, check_msg)
                @test occursin(shared_row, msg)
                @test occursin(uncovered_cell, msg)
            end
        end
    end

    # A model and a decision store that hold each dense key of `grids`,
    # `key => (components, tranches)`.
    function dense_fixture(grids)
        model = AggregateTestModel(Dict{Int, IOM.AggregateRows}())
        store = IOM.DecisionModelStore()
        for (key, (components, tranches)) in grids
            IOM.add_variable_container!(
                IOM.get_optimization_container(model),
                IOM.get_entry_type(key),
                IOM.get_component_type(key),
                components,
                tranches,
                1:3,
            )
            store.variables[key] = _test_executions(components, tranches, 3)
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        return (model, store)
    end

    @testset "a shared row of dense keys with other labels fails before the solve" begin
        (model, store) = dense_fixture([t1 => (["g1"], ["1"]), t2 => (["g1"], ["2"])])
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        check_msg = _check_error_message(model)
        for msg in (write_msg, check_msg)
            @test occursin(shared_row, msg)
            @test occursin(uncovered_cell, msg)
        end
    end

    @testset "label axis renamed on a clash" begin
        (model, store) = _monitored_fixture([t1 => [("g1", "1")], t2 => [("g2", "2")]])
        @test isnothing(IOM.check_output_traits(model))
        dir = mktempdir()
        @test _argument_error_message(dir, store, 2, model) == ""
        a = IS.open_outputs_reader(dir)
        @test _dataset_names(a) == [n1, n2]
        entry = IS.get_model(a, "m")
        @test IS.get_axis_names(IS.get_dataset(entry, n1))[3] == "tranche"
        @test IS.get_axis_names(IS.get_dataset(entry, n2))[3] == renamed
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1"]
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["2"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
        for (name, label) in ((n1, "g1__1"), (n2, "g2__2")), e in 1:2
            (vals, _) = IS.read_dataset(a, "m", name)
            @test size(vals) == (3, 1, 1, 2)
            @test vals[:, 1, 1, e] == _row_values(label, e)
        end
    end

    @testset "dense label axis renamed on a clash" begin
        (model, store) = dense_fixture([t1 => (["g1"], ["1"]), t2 => (["g2"], ["2"])])
        @test isnothing(IOM.check_output_traits(model))
        dir = mktempdir()
        @test _argument_error_message(dir, store, 2, model) == ""
        a = IS.open_outputs_reader(dir)
        @test _dataset_names(a) == [n1, n2]
        entry = IS.get_model(a, "m")
        @test IS.get_axis_names(IS.get_dataset(entry, n1))[3] == "tranche"
        @test IS.get_axis_names(IS.get_dataset(entry, n2))[3] == renamed
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1"]
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["2"]
        @test isnothing(IS.validate_document(IS.get_document(a)))
        for key in (t1, t2)
            written = collect(values(store.variables[key]))
            (vals, _) = _read_key(a, key)
            @test size(vals) == (3, 1, 1, 2)
            for e in 1:2
                @test vals[:, 1, 1, e] == written[e].data[1, 1, :]
            end
        end
    end

    @testset "later key with fewer labels is left out" begin
        tuples = [t1 => [("g1", "1"), ("g1", "2")], t2 => [("g1", "1")]]
        (model, store) = _monitored_fixture(tuples)
        @test isnothing(IOM.check_output_traits(model))
        dir = mktempdir()
        @test _argument_error_message(dir, store, 2, model) == ""
        a = IS.open_outputs_reader(dir)
        @test _dataset_names(a) == [n1]
        @test isnothing(IS.validate_document(IS.get_document(a)))

        dir = mktempdir()
        (model, store) =
            _monitored_fixture(tuples; value = _differing_values(t2, "g1__1", 2))
        msg = _argument_error_message(dir, store, 2, model)
        @test occursin("Model m:", msg)
        @test occursin("the tuple [(\"g1\") with ids [1]; tranche \"1\"]", msg)
        @test occursin("execution 2", msg)
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "later key keeps rows outside the earlier cells" begin
        (model, store) = _monitored_fixture([
            t1 => [("g1", "1")],
            t2 => [("g1", "1"), ("g2", "3")],
        ])
        @test isnothing(IOM.check_output_traits(model))
        dir = mktempdir()
        @test _argument_error_message(dir, store, 2, model) == ""
        a = IS.open_outputs_reader(dir)
        @test _dataset_names(a) == [n1, n2]
        entry = IS.get_model(a, "m")
        (_, components, tranche, _) = IS.get_axis_names(IS.get_dataset(entry, n2))
        @test tranche == renamed
        @test IS.get_labels(IS.get_axis(a, "m", renamed)) == ["3"]
        @test IS.get_labels(IS.read_axis_data(a, "m", components)) == reshape(["g2"], 1, 1)
        (vals, _) = IS.read_dataset(a, "m", n2)
        @test size(vals) == (3, 1, 1, 2)
        for e in 1:2
            @test vals[:, 1, 1, e] == _row_values("g2__3", e)
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "values-differ error names the cell" begin
        # The label "2" is the first label of `t2` and the second of `t1`.
        tuples = [t1 => [("g1", "1"), ("g1", "2")], t2 => [("g1", "2")]]
        (model, store) =
            _monitored_fixture(tuples; value = _differing_values(t2, "g1__2", 1))
        dir = mktempdir()
        msg = _argument_error_message(dir, store, 2, model)
        kept = _row_values("g1__2", 1)[1]
        @test occursin(
            "Model m: keys $n1 and $n2 both hold the tuple " *
            "[(\"g1\") with ids [1]; tranche \"2\"], which the outputs file writes in " *
            "dataset $n1 and leaves out of dataset $n2, but their values differ in " *
            "execution 1: $kept and $(kept + 1.0)",
            msg,
        )
        @test _written_status(dir) == IS.Simulation.RunStatus.FAILED
    end

    @testset "the error names a cell of the tuple when the later key has one there" begin
        # The later key has a value at (o1, g1, "2"), in the tuple, and at (o1, g2, "1"),
        # off it.
        model = AggregateTestModel(Dict{Int, IOM.AggregateRows}())
        store = IOM.DecisionModelStore()
        for (U, labels) in (
            MockKeyU1 => (["o1"], ["g1"], ["1"]),
            MockKeyU2 => (["o1", "o2"], ["g1", "g2"], ["1", "2"]),
        )
            key = IOM.VariableKey(OutageTrancheVariable, U)
            IOM.add_variable_container!(
                IOM.get_optimization_container(model),
                OutageTrancheVariable,
                U,
                labels...,
                1:3,
            )
            store.variables[key] = IOM.OrderedDict(
                t => DenseAxisArray(fill(1.0, length.(labels)..., 3), labels..., 1:3)
                for
                t in (DateTime(2024, 1, 1), DateTime(2024, 1, 2))
            )
        end
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        write_msg = _argument_error_message(mktempdir(), store, 2, model)
        check_msg = _check_error_message(model)
        for msg in (write_msg, check_msg)
            @test occursin(
                "both hold the tuple [(\"o1\") with ids [201]; (\"g1\") with ids [1]]",
                msg,
            )
            @test occursin(
                "has a value at the cell [(\"o1\") with ids [201]; (\"g1\") with ids [1]; " *
                "tranche \"2\"]",
                msg,
            )
        end
    end

    @testset "a label axis that holds a label twice fails before the solve" begin
        key = IOM.VariableKey(RepeatedBoundVariable, MockComponentType)
        name = IOM.encode_key_as_string(key)
        dense =
            _aggregate_fixture(key, Dict{Int, IOM.AggregateRows}(), ["g1"], ["lb", "ub"])
        sparse = _monitored_fixture([key => [("g1", "lb"), ("g2", "ub"), ("g2", "lb")]])
        for (model, store) in (dense, sparse)
            write_msg = _argument_error_message(mktempdir(), store, 2, model)
            @test occursin("Model m, key $name, dataset $name: ", write_msg)
            check_msg = _check_error_message(model)
            @test occursin(
                "Model aggregate_test_model, key $name, dataset $name: ",
                check_msg,
            )
            for msg in (write_msg, check_msg)
                @test occursin(
                    "the label axis bound holds the label \"limit\" more than once",
                    msg,
                )
            end
        end
    end

    @testset "a shared row with the same labels is left out" begin
        # The grid of `t2` covers (g1, "2") without a row there.
        (model, store) = _monitored_fixture([
            t1 => [("g1", "1"), ("g1", "2")],
            t2 => [("g1", "1"), ("g2", "1"), ("g2", "2")],
        ])
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 2; model = model))
        @test _dataset_names(a) == [n1, n2]
        @test IS.get_labels(IS.get_axis(a, "m", "tranche")) == ["1", "2"]
        (vals, _) = IS.read_dataset(a, "m", n2)
        @test size(vals) == (3, 2, 1, 2)
        for k in 1:2, e in 1:2
            @test vals[:, k, 1, e] == _row_values("g2__$k", e)
        end
        @test isnothing(IS.validate_document(IS.get_document(a)))
        @test isnothing(IOM.check_output_traits(model))
    end
end

# A row in power, whose dual the objective's step weighting makes per step; a row in energy,
# where the step length cancels; and a constraint type that declares no dual scaling.
struct RateDualConstraint <: IOM.ConstraintType end
struct EnergyDualConstraint <: IOM.ConstraintType end
struct UndeclaredDualConstraint <: IOM.ConstraintType end
for T in (RateDualConstraint, EnergyDualConstraint, UndeclaredDualConstraint)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "CostPerEnergy"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
IOM.dual_scales_with_resolution(::Type{RateDualConstraint}) = true
IOM.dual_scales_with_resolution(::Type{EnergyDualConstraint}) = false

const _RATE_DUAL_KEY = IOM.ConstraintKey(RateDualConstraint, MockComponentType)
const _ENERGY_DUAL_KEY = IOM.ConstraintKey(EnergyDualConstraint, MockComponentType)

# A model with its own container, so the keys it writes stay out of `_EMPTY_CONTAINER`.
struct DualStepTestModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
end
DualStepTestModel() = DualStepTestModel(mock_output_container(1:3))
IOM.get_optimization_container(m::DualStepTestModel) = m.container
IOM.get_name(::DualStepTestModel) = :dual_step_test_model
IOM.output_document_check(::DualStepTestModel) = _noop_check
IOM.get_system(::DualStepTestModel) = MockSystem()
_register_dense_keys!(m::DualStepTestModel, store) = _add_store_keys!(m.container, store)

"Return the `ArgumentError` message that `f()` throws, or an empty string."
function _argument_error_message_of(f)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return ""
end

@testset "Outputs writer duals per model step" begin
    resolution = Minute(5)
    steps_per_hour = Hour(1) / resolution
    @test steps_per_hour == 12.0

    @testset "a decision dual per step is written per hour in every execution" begin
        # Twelve steps of five minutes fill the one-hour interval.
        store = IOM.DecisionModelStore()
        rate = _test_executions(["g1", "g2"], 12)
        energy = _test_executions(["g1", "g2"], 12)
        raw = deepcopy(rate)
        store.duals[_RATE_DUAL_KEY] = rate
        store.duals[_ENERGY_DUAL_KEY] = energy
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        dir = _test_write(
            mktempdir(), store, 2;
            horizon = 12, model = DualStepTestModel(), resolution = resolution,
        )
        a = IS.open_outputs_reader(dir)
        (vals, axes) = _read_key(a, _RATE_DUAL_KEY)
        @test axes == ["horizon", "MockComponentType", "execution"]
        # g1 at the first step of the first execution holds the raw dual 11.
        @test vals[1, 1, 1] ≈ 11.0 * 12
        for (e, array) in enumerate(values(raw))
            @test vals[:, :, e] ≈ permutedims(array.data) .* steps_per_hour
        end
        (vals, _) = _read_key(a, _ENERGY_DUAL_KEY)
        for (e, array) in enumerate(values(energy))
            @test vals[:, :, e] == permutedims(array.data)
        end
        # The store keeps the raw JuMP dual.
        @test [x.data for x in IOM.store_arrays(store, _RATE_DUAL_KEY)] ==
              [x.data for x in values(raw)]
        @test isnothing(IS.validate_document(IS.get_document(a)))
    end

    @testset "an emulation dual per step is written per hour" begin
        store = IOM.EmulationModelStore()
        rate = DenseAxisArray(reshape(1.0:8.0, 2, 4), ["g1", "g2"], 1:4)
        energy = DenseAxisArray(reshape(11.0:18.0, 2, 4), ["g1", "g2"], 1:4)
        IOM.set_dataset!(store.data_container, _RATE_DUAL_KEY, IOM.InMemoryDataset(rate))
        IOM.set_dataset!(
            store.data_container, _ENERGY_DUAL_KEY, IOM.InMemoryDataset(energy),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(
            _test_write(
                mktempdir(), store, 4; model = DualStepTestModel(),
                resolution = resolution,
            ),
        )
        (vals, axes) = _read_key(a, _RATE_DUAL_KEY)
        @test axes == ["MockComponentType", "time"]
        @test vals[2, 4] ≈ 8.0 * 12
        @test vals ≈ collect(reshape(1.0:8.0, 2, 4)) .* steps_per_hour
        (vals, _) = _read_key(a, _ENERGY_DUAL_KEY)
        @test vals == collect(reshape(11.0:18.0, 2, 4))
        @test only(IOM.store_arrays(store, _RATE_DUAL_KEY)).data ==
              collect(reshape(1.0:8.0, 2, 4))
    end

    @testset "a sparse dual per step is written per hour" begin
        U = IOM.ComponentPairKey{MockComponentType, MockService}
        key = IOM.ConstraintKey(RateDualConstraint, U)
        tuples = [("s1", "g1"), ("s1", "g2"), ("s2", "g1")]
        container = mock_output_container(1:12)
        IOM.add_dual_container!(
            container, RateDualConstraint, U, ["s1", "s2"], ["g1", "g2"], 1:12;
            sparse = true,
        )
        for tuple in tuples, t in 1:12
            container.duals[key][(tuple..., t)] = 0.0
        end
        labels = ["s1__g1", "s1__g2", "s2__g1"]
        store = IOM.DecisionModelStore()
        raw = _test_executions(labels, 12)
        store.duals[key] = deepcopy(raw)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(
                mktempdir(), store, 2;
                horizon = 12,
                model = SparseOutputTestModel(container),
                resolution = resolution,
            ),
        )
        (vals, axes) = _read_key(a, key)
        @test axes ==
              ["horizon", string(nameof(MockService)) * "__MockComponentType", "execution"]
        for (e, array) in enumerate(values(raw)), (row, label) in enumerate(labels)
            @test vals[:, row, e] ≈ collect(array[label, :]) .* steps_per_hour
        end
    end

    @testset "a dual per step at a one-hour resolution is written unchanged" begin
        store = IOM.DecisionModelStore()
        rate = _test_executions(["g1", "g2"], 3)
        store.duals[_RATE_DUAL_KEY] = rate
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = DualStepTestModel()),
        )
        (vals, _) = _read_key(a, _RATE_DUAL_KEY)
        for (e, array) in enumerate(values(rate))
            @test vals[:, :, e] == permutedims(array.data)
        end
    end

    @testset "a written dual without dual_scales_with_resolution fails before the solve" begin
        container = mock_output_container(1:2)
        undeclared = IOM.ConstraintKey(UndeclaredDualConstraint, MockComponentType)
        for key in (undeclared, _RATE_DUAL_KEY)
            IOM.get_duals(container)[key] =
                DenseAxisArray(zeros(2, 2), ["g1", "g2"], 1:2)
        end
        model = MockOutputModel(container)
        name = IOM.encode_key_as_string(undeclared)
        for msg in (
            _check_error_message(model),
            _argument_error_message_of(
                () -> IOM.check_output_traits([undeclared, _RATE_DUAL_KEY], model),
            ),
        )
            @test startswith(msg, "Model mock_output_model:")
            @test occursin(
                "These output keys fail dual_scales_with_resolution:\n  $name: ",
                msg,
            )
            @test occursin("UndeclaredDualConstraint", msg)
            @test !occursin(IOM.encode_key_as_string(_RATE_DUAL_KEY), msg)
        end
    end

    @testset "writing a dual without dual_scales_with_resolution fails naming the model" begin
        store = IOM.DecisionModelStore()
        undeclared = IOM.ConstraintKey(UndeclaredDualConstraint, MockComponentType)
        store.duals[undeclared] = _test_executions(["g1", "g2"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        msg = _argument_error_message(mktempdir(), store, 2, DualStepTestModel())
        @test startswith(
            msg,
            "Model m, key $(IOM.encode_key_as_string(undeclared)): ",
        )
        @test occursin("dual_scales_with_resolution", msg)
    end
end

# A variable whose store values the writer scales into the unit of its label, a per-step dual
# that it scales and divides by the step length, and a key type that declares no factor.
struct FactorVariable <: IOM.VariableType end
struct FactorRateDualConstraint <: IOM.ConstraintType end
struct UndeclaredFactorVariable <: IOM.VariableType end
for T in (FactorVariable, FactorRateDualConstraint, UndeclaredFactorVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "CostPerEnergy"
end
IOM.output_value_factor(::Type{FactorVariable}) = 1000.0
IOM.output_value_factor(::Type{FactorRateDualConstraint}) = 0.5
IOM.dual_scales_with_resolution(::Type{FactorRateDualConstraint}) = true

@testset "Outputs writer value factor" begin
    factor_variable = IOM.VariableKey(FactorVariable, MockComponentType)
    factor_dual = IOM.ConstraintKey(FactorRateDualConstraint, MockComponentType)
    undeclared = IOM.VariableKey(UndeclaredFactorVariable, MockComponentType)

    @testset "a variable is written times its factor, the store keeps the raw value" begin
        store = IOM.DecisionModelStore()
        raw = _test_executions(["g1", "g2"], 3)
        store.variables[factor_variable] = deepcopy(raw)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 2; model = DualStepTestModel()),
        )
        (vals, _) = _read_key(a, factor_variable)
        # g1 at the first step of the first execution holds the raw value 11.
        @test vals[1, 1, 1] == 11.0 * 1000.0
        for (e, array) in enumerate(values(raw))
            @test vals[:, :, e] == permutedims(array.data) .* 1000.0
        end
        @test [x.data for x in IOM.store_arrays(store, factor_variable)] ==
              [x.data for x in values(raw)]
    end

    @testset "a dual per step is written times its factor divided by the step hours" begin
        store = IOM.DecisionModelStore()
        raw = _test_executions(["g1", "g2"], 12)
        store.duals[factor_dual] = deepcopy(raw)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        a = IS.open_outputs_reader(
            _test_write(
                mktempdir(), store, 2;
                horizon = 12, model = DualStepTestModel(), resolution = Minute(5),
            ),
        )
        (vals, _) = _read_key(a, factor_dual)
        # 11 x 0.5 / (5 / 60 hours)
        @test vals[1, 1, 1] ≈ 11.0 * 0.5 * 12
        for (e, array) in enumerate(values(raw))
            @test vals[:, :, e] ≈ permutedims(array.data) .* (0.5 * 12)
        end
    end

    @testset "an emulation variable is written times its factor" begin
        store = IOM.EmulationModelStore()
        values_in = DenseAxisArray(reshape(1.0:8.0, 2, 4), ["g1", "g2"], 1:4)
        IOM.set_dataset!(
            store.data_container, factor_variable, IOM.InMemoryDataset(values_in),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(
            _test_write(mktempdir(), store, 4; model = DualStepTestModel()),
        )
        (vals, _) = _read_key(a, factor_variable)
        @test vals == collect(reshape(1.0:8.0, 2, 4)) .* 1000.0
    end

    @testset "a written key without a factor fails before the solve naming model and key" begin
        container = mock_output_container(1:2)
        IOM.get_variables(container)[undeclared] =
            DenseAxisArray(zeros(2, 2), ["g1", "g2"], 1:2)
        model = MockOutputModel(container)
        for msg in (
            _check_error_message(model),
            _argument_error_message_of(
                () -> IOM.check_output_traits([undeclared, factor_variable], model),
            ),
        )
            @test startswith(msg, "Model mock_output_model:")
            @test occursin("UndeclaredFactorVariable: output_value_factor", msg)
            @test !occursin("  FactorVariable", msg)
        end
    end

    @testset "writing a key without a factor fails naming the model and key" begin
        store = IOM.DecisionModelStore()
        store.variables[undeclared] = _test_executions(["g1", "g2"], 3)
        store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
        store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
        msg = _argument_error_message(mktempdir(), store, 2, DualStepTestModel())
        @test startswith(msg, "Model m, key $(IOM.encode_key_as_string(undeclared)): ")
        @test occursin("output_value_factor", msg)
    end

    @testset "the key-level factor defaults to the type-level one" begin
        @test IOM.output_value_factor(factor_variable, nothing) == 1000.0
    end
end
