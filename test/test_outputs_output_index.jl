struct IndexCountVariable <: IOM.VariableType end
struct IndexBoundVariable <: IOM.VariableType end
struct IndexRenamedVariable <: IOM.VariableType end
struct IndexBadRenamedVariable <: IOM.VariableType end
struct IndexMiddleVariable <: IOM.VariableType end
struct IndexTimeOutsideVariable <: IOM.VariableType end
struct IndexAggregateVariable <: IOM.VariableType end
struct IndexTimeFirstVariable <: IOM.VariableType end
for T in (
    IndexCountVariable, IndexBoundVariable, IndexRenamedVariable, IndexBadRenamedVariable,
    IndexMiddleVariable, IndexTimeOutsideVariable, IndexAggregateVariable,
    IndexTimeFirstVariable,
)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end

IOM.output_index(::IOM.VariableKey{IndexBoundVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("bound")), 3)
IOM.output_index(::IOM.VariableKey{IndexRenamedVariable, MockComponentType}) =
    IOM.OutputIndex(
        (
            MockComponentType,
            IOM.RenamedLabelPosition("bound", Dict("lb" => "lower", "ub" => "upper")),
        ),
        3,
    )
IOM.output_index(::IOM.VariableKey{IndexBadRenamedVariable, MockComponentType}) =
    IOM.OutputIndex(
        (
            MockComponentType,
            IOM.RenamedLabelPosition("bound", Dict("lb" => "lower")),
        ),
        3,
    )
IOM.output_index(::IOM.VariableKey{IndexMiddleVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("step")), 2)
IOM.output_index(::IOM.VariableKey{IndexTimeOutsideVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType,), 3)
IOM.output_index(::IOM.VariableKey{IndexAggregateVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.AggregatePosition()), 3)

IOM.output_index(::IOM.VariableKey{IndexTimeFirstVariable, MockComponentType}) =
    IOM.OutputIndex((MockComponentType,), 1)

function _index_error(f)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return ""
end

function _index_store(key, arrays)
    store = IOM.DecisionModelStore()
    store.variables[key] = IOM.OrderedDict(
        DateTime(2024, 1, 1) => arrays[1], DateTime(2024, 1, 2) => arrays[2],
    )
    store.optimizer_stats[DateTime(2024, 1, 1)] = _test_stats(1.0, 0.0)
    store.optimizer_stats[DateTime(2024, 1, 2)] = _test_stats(2.0, 0.0)
    return store
end

function _index_arrays(labels, second, steps::Int)
    n = length(labels) * length(second) * steps
    return [
        DenseAxisArray(
            e * 100.0 .+ reshape(collect(1.0:n), length(labels), length(second), steps),
            labels, second, 1:steps,
        ) for e in 1:2
    ]
end

function _index_metadata(store, steps::Int)
    _register_dense_keys!(NoHookTestModel(), store)
    return IOM.outputs_metadata(
        NoHookTestModel(), "m", store, _test_params(2; horizon = steps), MockSystem(),
        IOM.Settings(
            MockSystem(); horizon = Hour(steps), interval = Hour(1), resolution = Hour(1),
        ),
        _TEST_PRODUCER, DateTime(2024, 1, 1),
        first(IOM.optimizer_stats_table(store.optimizer_stats)),
    )
end

@testset "Output index" begin
    @testset "default index" begin
        @test IOM.output_index(IOM.VariableKey(TestVariableType, MockComponentType)) ==
              IOM.OutputIndex((MockComponentType,), 2)
        @test IOM.output_index(
            IOM.VariableKey(
                TestVariableType,
                IOM.ComponentPairKey{MockComponentType, MockReserve{MockUp}},
            ),
        ) == IOM.OutputIndex((MockReserve{MockUp}, MockComponentType), 3)
    end

    @testset "equality and hash follow the fields" begin
        a = IOM.RenamedLabelPosition("bound", Dict("lb" => "lower", "ub" => "upper"))
        b = IOM.RenamedLabelPosition("bound", Dict("ub" => "upper", "lb" => "lower"))
        @test a == b
        @test hash(a) == hash(b)
        @test a != IOM.RenamedLabelPosition("bound", Dict("lb" => "lower"))
        @test IOM.OutputIndex((MockComponentType, a), 3) ==
              IOM.OutputIndex((MockComponentType, b), 3)
        @test hash(IOM.OutputIndex((MockComponentType, a), 3)) ==
              hash(IOM.OutputIndex((MockComponentType, b), 3))
        @test IOM.OutputIndex((MockComponentType, a), 3) !=
              IOM.OutputIndex((MockComponentType, a), 2)
    end

    @testset "position count must match" begin
        key = IOM.VariableKey(IndexCountVariable, MockComponentType)
        container = mock_output_container(1:2)
        IOM.add_variable_container!(
            container, IndexCountVariable, MockComponentType,
            ["g1", "g2"], ["a", "b"], 1:2,
        )
        msg = _index_error(() -> IOM.check_output_traits(MockOutputModel(container)))
        @test occursin(
            "Model mock_output_model, key $(IOM.encode_key_as_string(key))",
            msg,
        )
        @test occursin("output_index", msg)

        store = _index_store(key, _index_arrays(["g1", "g2"], ["a", "b"], 3))
        msg = _index_error(() -> _test_write(mktempdir(), store, 2))
        @test occursin("Model m, key $(IOM.encode_key_as_string(key))", msg)
    end

    @testset "a matching container passes" begin
        container = mock_output_container(1:2)
        IOM.add_variable_container!(
            container, IndexBoundVariable, MockComponentType,
            ["g1", "g2"], ["lb", "ub"], 1:2,
        )
        @test IOM.check_output_traits(MockOutputModel(container)) === nothing
    end

    @testset "time outside the positions" begin
        key = IOM.VariableKey(IndexTimeOutsideVariable, MockComponentType)
        container = mock_output_container(1:2)
        IOM.add_variable_container!(
            container, IndexTimeOutsideVariable, MockComponentType, ["g1", "g2"], 1:2,
        )
        msg = _index_error(() -> IOM.check_output_traits(MockOutputModel(container)))
        @test occursin(IOM.encode_key_as_string(key), msg)
        @test occursin("time", msg)
    end

    @testset "dense label position" begin
        key = IOM.VariableKey(IndexBoundVariable, MockComponentType)
        arrays = _index_arrays(["g1", "g2"], ["lb", "ub"], 3)
        dir = _test_write(mktempdir(), _index_store(key, arrays), 2)
        a = IS.open_outputs_reader(dir)
        dataset = IS.get_dataset(IS.get_model(a, "m"), IOM.encode_key_as_string(key))
        @test IS.get_axis_names(dataset) ==
              ["execution", "MockComponentType", "bound", "horizon"]
        @test IS.get_labels(IS.get_axis(a, "m", "bound")) == ["lb", "ub"]
        (vals, axes) = _read_key(a, key)
        @test axes == ["horizon", "bound", "MockComponentType", "execution"]
        @test vals[:, :, :, 2] == permutedims(arrays[2].data, (3, 2, 1))
    end

    @testset "renamed label position" begin
        key = IOM.VariableKey(IndexRenamedVariable, MockComponentType)
        arrays = _index_arrays(["g1", "g2"], ["lb", "ub"], 3)
        dir = _test_write(mktempdir(), _index_store(key, arrays), 2)
        a = IS.open_outputs_reader(dir)
        @test IS.get_labels(IS.get_axis(a, "m", "bound")) == ["lower", "upper"]
        (vals, _) = _read_key(a, key)
        @test vals[:, :, :, 1] == permutedims(arrays[1].data, (3, 2, 1))

        bad = IOM.VariableKey(IndexBadRenamedVariable, MockComponentType)
        store = _index_store(bad, _index_arrays(["g1", "g2"], ["lb", "ub"], 3))
        msg = _index_error(() -> _test_write(mktempdir(), store, 2))
        @test occursin("ub", msg)
        @test occursin("Model m", msg)
        @test occursin(IOM.encode_key_as_string(bad), msg)
    end

    @testset "time in the middle" begin
        key = IOM.VariableKey(IndexMiddleVariable, MockComponentType)
        container_arrays = [
            DenseAxisArray(
                e * 100.0 .+ reshape(collect(1.0:12.0), 2, 3, 2),
                ["g1", "g2"], 1:3, ["s1", "s2"],
            ) for e in 1:2
        ]
        arrays =
            [IOM._store_array(NoHookTestModel(), key, a, 1:3) for a in container_arrays]
        @test axes(arrays[1]) == (["g1", "g2"], ["s1", "s2"], 1:3)
        dir = _test_write(mktempdir(), _index_store(key, arrays), 2)
        a = IS.open_outputs_reader(dir)
        dataset = IS.get_dataset(IS.get_model(a, "m"), IOM.encode_key_as_string(key))
        @test IS.get_axis_names(dataset) ==
              ["execution", "MockComponentType", "step", "horizon"]
        (vals, _) = _read_key(a, key)
        for e in 1:2
            @test vals[:, :, :, e] == permutedims(container_arrays[e].data, (2, 3, 1))
        end
    end

    @testset "time in the middle in an emulation store" begin
        key = IOM.VariableKey(IndexMiddleVariable, MockComponentType)
        # The values of execution t are data[:, t, :]; the store holds time last.
        data = reshape(collect(1.0:24.0), 2, 4, 3)
        store = IOM.EmulationModelStore()
        IOM.set_dataset!(
            store.data_container, key,
            IOM.InMemoryDataset(
                DenseAxisArray(
                    permutedims(data, (1, 3, 2)), ["g1", "g2"], ["s1", "s2", "s3"], 1:4,
                ),
            ),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4))
        (vals, axes) = _read_key(a, key)
        @test axes == ["step", "MockComponentType", "time"]
        @test vals == permutedims(data, (3, 1, 2))
    end

    @testset "dense pair entry has two component axes, service first" begin
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        arrays = _index_arrays(["s1", "s2"], ["g1", "g2", "g3"], 3)
        store = _index_store(key, arrays)
        (_, _, datasets) = _index_metadata(store, 3)
        @test IS.get_axis_names(only(datasets).dataset) ==
              ["execution", "MockComponentType2", "MockComponentType", "horizon"]
    end

    @testset "an aggregate position fails naming the key" begin
        key = IOM.VariableKey(IndexAggregateVariable, MockComponentType)
        store = _index_store(key, _index_arrays(["g1", "g2"], ["a", "b"], 3))
        msg = _index_error(() -> _test_write(mktempdir(), store, 2))
        @test occursin(IOM.encode_key_as_string(key), msg)
        @test occursin("Model m", msg)
    end

    @testset "time first in a decision store" begin
        key = IOM.VariableKey(IndexTimeFirstVariable, MockComponentType)
        container_arrays = [
            DenseAxisArray(
                e * 100.0 .+ reshape(collect(1.0:6.0), 3, 2), 1:3, ["g1", "g2"],
            ) for e in 1:2
        ]
        arrays =
            [IOM._store_array(NoHookTestModel(), key, a, 1:3) for a in container_arrays]
        @test Base.axes(arrays[1]) == (["g1", "g2"], 1:3)
        a = IS.open_outputs_reader(_test_write(mktempdir(), _index_store(key, arrays), 2))
        (vals, axes) = _read_key(a, key)
        @test axes == ["horizon", "MockComponentType", "execution"]
        for e in 1:2
            @test vals[:, :, e] == container_arrays[e].data
        end
    end

    @testset "time first in an emulation store" begin
        key = IOM.VariableKey(IndexTimeFirstVariable, MockComponentType)
        # The values of execution t are data[t, :]; the store holds time last.
        data = reshape(collect(1.0:8.0), 4, 2)
        store = IOM.EmulationModelStore()
        IOM.set_dataset!(
            store.data_container, key,
            IOM.InMemoryDataset(DenseAxisArray(permutedims(data), ["g1", "g2"], 1:4)),
        )
        for i in 1:4
            store.optimizer_stats[i] = _test_stats(Float64(i), 0.0)
        end
        a = IS.open_outputs_reader(_test_write(mktempdir(), store, 4))
        (vals, axes) = _read_key(a, key)
        @test axes == ["MockComponentType", "time"]
        @test vals == permutedims(data)
    end

    @testset "a selection takes rows of each position" begin
        array = DenseAxisArray(reshape(collect(1.0:6.0), 3, 2), 1:3, ["g1", "g2"])
        selection = IOM.PositionSelection(2, 1, [[2]])
        @test IOM.execution_slice(array, 1, selection) ==
              reshape([4.0, 5.0, 6.0], 3, 1)
        @test IOM.execution_slice(array, 1) == array.data
        array = DenseAxisArray(reshape(collect(1.0:6.0), 2, 3), ["g1", "g2"], 1:3)
        selection = IOM.PositionSelection(2, 2, [[2]])
        @test IOM.execution_slice(array, 2, selection) == reshape([2.0, 4.0, 6.0], 3, 1)
        data = reshape(collect(1.0:12.0), 2, 3, 2)
        selection = IOM.PositionSelection(3, 3, Union{Colon, Vector{Int}}[[2], [1, 3]])
        @test IOM.execution_slice(data, 3, selection) ==
              permutedims(data[[2], [1, 3], :], (3, 2, 1))
        @test_throws AssertionError IOM.PositionSelection(
            3, 3, Union{Colon, Vector{Int}}[[2]],
        )
    end
end

struct IndexModelVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{IndexModelVariable}) = IS.SU
IOM.quantity_kind(::Type{IndexModelVariable}) = "ActivePower"
IOM.output_value_factor(::Type{IndexModelVariable}) = 1.0

"A model whose `output_index` gives `IndexModelVariable` a label position."
struct IndexHookModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
end
IOM.get_optimization_container(m::IndexHookModel) = m.container
IOM.get_name(::IndexHookModel) = :index_hook_model
IOM.get_system(::IndexHookModel) = MockSystem()
IOM.output_document_check(::IndexHookModel) = _noop_check
_register_dense_keys!(m::IndexHookModel, store) = _add_store_keys!(m.container, store)
IOM.output_index(
    ::IndexHookModel,
    ::IOM.VariableKey{IndexModelVariable, MockComponentType},
) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("bound")), 3)

@testset "A model's output_index overrides the index of its key" begin
    key = IOM.VariableKey(IndexModelVariable, MockComponentType)
    @test IOM.output_index(key) == IOM.OutputIndex((MockComponentType,), 2)

    container = mock_output_container(1:2)
    IOM.add_variable_container!(
        container, IndexModelVariable, MockComponentType,
        ["g1", "g2"], ["lb", "ub"], 1:2,
    )
    @test IOM.check_output_traits(IndexHookModel(container)) === nothing
    msg = _index_error(() -> IOM.check_output_traits(MockOutputModel(container)))
    @test occursin(IOM.encode_key_as_string(key), msg)
    @test occursin("output_index", msg)

    arrays = _index_arrays(["g1", "g2"], ["lb", "ub"], 3)
    dir = _test_write(
        mktempdir(), _index_store(key, arrays), 2;
        model = IndexHookModel(mock_output_container(1:3)),
    )
    a = IS.open_outputs_reader(dir)
    dataset = IS.get_dataset(IS.get_model(a, "m"), IOM.encode_key_as_string(key))
    @test IS.get_axis_names(dataset) ==
          ["execution", "MockComponentType", "bound", "horizon"]
    (vals, _) = _read_key(a, key)
    for e in 1:2
        @test vals[:, :, :, e] == permutedims(arrays[e].data, (3, 2, 1))
    end

    store = _index_store(key, _index_arrays(["g1", "g2"], ["lb", "ub"], 3))
    msg = _index_error(() -> _test_write(mktempdir(), store, 2))
    @test occursin(IOM.encode_key_as_string(key), msg)
end

struct IndexThrowVariable <: IOM.VariableType end
struct IndexKeyErrorVariable <: IOM.VariableType end
for T in (IndexThrowVariable, IndexKeyErrorVariable)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end

"A model whose `output_index` fails for some keys, as a domain index that reads the meta does."
struct IndexThrowModel <: IOM.AbstractOptimizationModel
    container::IOM.OptimizationContainer
end
IOM.get_optimization_container(m::IndexThrowModel) = m.container
IOM.get_name(::IndexThrowModel) = :index_throw_model
IOM.get_system(::IndexThrowModel) = MockSystem()
IOM.output_index(
    ::IndexThrowModel,
    key::IOM.VariableKey{IndexThrowVariable, MockComponentType},
) = throw(ArgumentError("no index for the meta \"$(key.meta)\""))
IOM.output_index(
    ::IndexThrowModel,
    ::IOM.VariableKey{IndexKeyErrorVariable, MockComponentType},
) = Dict{String, IOM.OutputIndex}()["no-such-meta"]

@testset "A failing output_index joins the combined report" begin
    container = mock_output_container(1:2)
    for T in (IndexThrowVariable, IndexKeyErrorVariable)
        IOM.add_variable_container!(container, T, MockComponentType, ["g1"], 1:2)
    end
    IOM.add_variable_container!(
        container, IndexCountVariable, MockComponentType, ["g1"], ["a"], 1:2,
    )
    # Its meaning fails too, so the report lists it once, under output_key_meaning.
    IOM.add_variable_container!(
        container, IndexThrowVariable, MockComponentType, ["g1"], 1:2; meta = "zz",
    )
    msg = _index_error(() -> IOM.check_output_traits(IndexThrowModel(container)))
    @test startswith(msg, "Model index_throw_model:")
    index_section = last(split(msg, "These output keys fail output_index:"))
    for (T, text) in (
        (IndexThrowVariable, "no index for the meta \"\""),
        (IndexKeyErrorVariable, "KeyError"),
        (IndexCountVariable, "output_index has 1 positions"),
    )
        key = IOM.VariableKey(T, MockComponentType)
        @test occursin("  $(IOM.encode_key_as_string(key)): ", index_section)
        @test occursin(text, index_section)
    end
    zz = IOM.encode_key_as_string(
        IOM.VariableKey(IndexThrowVariable, MockComponentType, "zz"),
    )
    @test occursin("These output keys fail output_key_meaning:\n  $zz: ", msg)
    @test !occursin(zz, index_section)
    @test !occursin("no index for the meta \"zz\"", msg)
end

struct IndexSlopeParameter <: IOM.AbstractPiecewiseLinearSlopeParameter end
struct IndexBreakpointParameter <: IOM.AbstractPiecewiseLinearBreakpointParameter end
struct IndexWidthConstraint <: IOM.AbstractPiecewiseLinearBlockWidthConstraint end
IOM.should_write_resulting_value(::Type{IndexSlopeParameter}) = true
IOM.should_write_resulting_value(::Type{IndexBreakpointParameter}) = true
IOM.output_unit_system(::Type{IndexWidthConstraint}) = IS.NU
IOM.quantity_kind(::Type{IndexWidthConstraint}) = "CostPerEnergy"
IOM.output_value_factor(::Type{IndexWidthConstraint}) = 1.0
IOM.natural_units(::Type{IndexWidthConstraint}) = "USD/MWh"
IOM.dual_scales_with_resolution(::Type{IndexWidthConstraint}) = true

@testset "Piecewise linear entries index their blocks, tranches, and breakpoints" begin
    @test IOM.output_index(IOM.ParameterKey(IndexSlopeParameter, MockComponentType)) ==
          IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
    @test IOM.output_index(IOM.ParameterKey(IndexBreakpointParameter, MockComponentType)) ==
          IOM.OutputIndex((MockComponentType, IOM.LabelPosition("breakpoint")), 3)
    @test IOM.output_index(IOM.ConstraintKey(IndexWidthConstraint, MockComponentType)) ==
          IOM.OutputIndex((MockComponentType, IOM.LabelPosition("block")), 3)

    container = mock_output_container(1:2)
    for (T, labels) in (
        (IndexSlopeParameter, IOM.make_tranche_axis(2)),
        (IndexBreakpointParameter, IOM.make_tranche_axis(3)),
    )
        IOM.add_cost_function_parameter_container!(
            container, T, MockComponentType, (TestVariableType,), ["g1", "g2"], labels, 1:2,
        )
    end
    IOM.add_dual_container!(
        container, IndexWidthConstraint, MockComponentType, ["g1", "g2"], 1:2, 1:2;
        sparse = true,
    )
    @test IOM.check_output_traits(MockOutputModel(container)) === nothing
end
