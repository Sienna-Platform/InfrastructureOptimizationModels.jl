function _test_registry()
    return IOM.AxisRegistry("m", IS.OutputAxis[])
end

const _NO_QUALIFIERS = IOM.KeyQualifiers(Dict{String, String}())

# Plan the axes of a dataset and add them to `reg`, as the writer does.
function _register_axes!(reg, sys, index, meaning, labels::Vector{Vector{String}}, name)
    axes = IOM.plan_dataset_axes!(reg, sys, index, meaning, labels, name)
    return String[IOM.register_planned_axis!(reg, axis, name) for axis in axes]
end

function _register_axes!(
    reg,
    sys,
    index,
    meaning,
    layout::IOM.SparseEntry,
    name,
    whole = layout,
)
    (axes, scatter) = IOM.plan_dataset_axes!(reg, sys, index, meaning, layout, name, whole)
    return (String[IOM.register_planned_axis!(reg, axis, name) for axis in axes], scatter)
end

# The axis of a dataset with one position: a component type or an `AggregateRows`.
function _register_axis!(reg, sys, position, labels, name)
    index = IOM.OutputIndex((position,), 2)
    return only(_register_axes!(reg, sys, index, _NO_QUALIFIERS, [labels], name))
end

struct NoResolverComponent <: IS.InfrastructureSystemsComponent end

function _axis_error(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

@testset "Outputs component axes" begin
    sys = MockSystem()

    @testset "single axis with ids" begin
        reg = _test_registry()
        key = _register_axis!(reg, sys, MockComponentType, ["g1", "g2"], "d")
        @test key == "MockComponentType"
        axis = reg.axes[key]
        @test [IS.get_component_type(c) for c in IS.get_columns(axis)] ==
              ["MockComponentType"]
        @test IS.axis_length(axis) == 2
        data = reg.data[("m", key)]
        @test IS.get_ids(data) == [1 2]
        @test IS.get_labels(data) == ["g1" "g2"]
    end

    @testset "dedup identical" begin
        reg = _test_registry()
        k1 = _register_axis!(reg, sys, MockComponentType, ["g1", "g2"], "a")
        k2 = _register_axis!(reg, sys, MockComponentType, ["g1", "g2"], "b")
        @test k1 == k2
        @test length(reg.axes) == 1
    end

    @testset "subset on conflict" begin
        reg = _test_registry()
        _register_axis!(reg, sys, MockComponentType, ["g1", "g2"], "a")
        k = _register_axis!(
            reg, sys, MockComponentType, ["g1"],
            "TestVariableType__MockComponentType__x",
        )
        @test k == "MockComponentType__testvariabletype__mockcomponenttype__x"
        @test length(reg.axes) == 2
        @test_throws ArgumentError _register_axis!(
            reg, sys, MockComponentType, ["g2"],
            "TestVariableType__MockComponentType__x",
        )
    end

    @testset "an aggregate axis takes a subset when its name holds other rows" begin
        reg = _test_registry()
        rows = IOM.AggregateRows(
            "branch_aggregates",
            Dict{String, Vector{IS.InfrastructureSystemsType}}(
                "grp" => [MockAggregateMember(501), MockAggregateMember(502)],
                "other" => [MockAggregateMember(503)],
            ),
        )
        @test _register_axis!(reg, sys, rows, ["grp"], "A") == "branch_aggregates"
        @test _register_axis!(reg, sys, rows, ["grp"], "B") == "branch_aggregates"
        @test _register_axis!(reg, sys, rows, ["other"], "C") ==
              "branch_aggregates__c"
        @test length(reg.axes) == 2
        data = reg.data[("m", "branch_aggregates__c")]
        @test IS.get_labels(data) == ["other"]
        @test IS.get_member_ids(data, 1) == [503]
        @test IS.get_member_types(data, 1) == ["MockAggregateMember"]
        @test IS.axis_length(reg.axes["branch_aggregates__c"]) == 1
        repeated = IOM.AggregateRows(
            "branch_aggregates",
            Dict{String, Vector{IS.InfrastructureSystemsType}}(
                "grp" => [MockAggregateMember(501), MockAggregateMember(501)],
            ),
        )
        err = _axis_error(
            () ->
                _register_axis!(_test_registry(), sys, repeated, ["grp"], "D"),
        )
        @test err isa ArgumentError
        @test occursin("Model m, dataset D", err.msg)
        @test occursin("grp", err.msg)
    end

    @testset "equal labels with different ids do not share an axis" begin
        reg = _test_registry()
        k1 = _register_axis!(
            reg, sys, SameNameComponent{ParamMarkerA}, ["r1", "r2"], "a",
        )
        k2 = _register_axis!(
            reg, sys, SameNameComponent{ParamMarkerB}, ["r1", "r2"], "b",
        )
        @test k1 == "SameNameComponent"
        @test k2 == "SameNameComponent__b"
        @test IS.get_ids(reg.data[("m", k1)]) == [1 2]
        @test IS.get_ids(reg.data[("m", k2)]) == [11 12]
    end

    @testset "pair key of one component type after a conflict" begin
        reg = _test_registry()
        _register_axis!(reg, sys, MockComponentType, ["g1"], "other")
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType},
        )
        index = IOM.output_index(key)
        names = _register_axes!(reg, sys, index, _NO_QUALIFIERS, [["a1"], ["b2"]], "Pair")
        @test names == ["MockComponentType__pair", "MockComponentType__pair_2"]
        @test IS.get_labels(reg.data[("m", names[1])]) == reshape(["a1"], 1, 1)
        @test IS.get_labels(reg.data[("m", names[2])]) == reshape(["b2"], 1, 1)
    end

    @testset "canonical labels replace bus numbers" begin
        reg = _test_registry()
        k = _register_axis!(reg, sys, MockBusType, ["1", "2"], "d")
        @test IS.get_labels(reg.data[("m", k)]) == ["bus1" "bus2"]
        @test IS.get_ids(reg.data[("m", k)]) == [1 2]
        k2 = _register_axis!(reg, sys, MockBusType, ["1", "2"], "e")
        @test k2 == k
        @test length(reg.axes) == 1
    end

    @testset "a type without ids fails" begin
        reg = _test_registry()
        name = "TestVariableType__MockLabelOnlyType"
        err = _axis_error(
            () -> _register_axis!(
                reg,
                sys,
                MockLabelOnlyType,
                ["x", "y"],
                name,
            ),
        )
        @test err isa ArgumentError
        @test occursin("Model m, dataset $name", err.msg)
        @test occursin("MockLabelOnlyType", err.msg)
        @test occursin("0 ids", err.msg)
        @test isempty(reg.axes)
    end

    @testset "a type without a resolver fails" begin
        reg = _test_registry()
        name = "TestVariableType__NoResolverComponent"
        err = _axis_error(
            () -> _register_axis!(
                reg,
                sys,
                NoResolverComponent,
                ["x", "y"],
                name,
            ),
        )
        @test err isa ArgumentError
        @test occursin("Model m, dataset $name", err.msg)
        @test occursin("has no id resolution", err.msg)
        @test occursin("NoResolverComponent", err.msg)
        @test isempty(reg.axes)
        @test isempty(reg.resolved)
    end

    @testset "labels with the delimiter resolve by name" begin
        reg = _test_registry()
        k = _register_axis!(
            reg, sys, MockComponentType, ["s1__g1", "s1__g2"], "d",
        )
        @test IS.get_ids(reg.data[("m", k)]) == [1 2]
        @test IS.get_labels(reg.data[("m", k)]) == ["s1__g1" "s1__g2"]
        k = _register_axis!(
            _test_registry(), sys, MockComponentType, ["s1__g1", "g2"], "d",
        )
        @test k == "MockComponentType"
    end

    @testset "resolver result length mismatch fails" begin
        for T in (MockShortIdsType, MockShortNamesType)
            err = try
                _register_axis!(_test_registry(), sys, T, ["x", "y"], "d")
            catch e
                sprint(showerror, e)
            end
            @test occursin(string(nameof(T)), err)
            @test occursin("Model m, dataset d", err)
            @test occursin("for 2 labels", err)
        end
    end

    @testset "componentless" begin
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        name = IOM.encode_key_as_string(key)
        @test IOM.is_componentless(key, DenseAxisArray([1.0, 2.0], 1:2))
        @test IOM.is_componentless(key, DenseAxisArray(zeros(1, 2), [name], 1:2))
        @test !IOM.is_componentless(key, DenseAxisArray(zeros(1, 2), ["g1"], 1:2))
        @test !IOM.is_componentless(key, DenseAxisArray(zeros(1, 1, 2), [name], ["a"], 1:2))
    end

    @testset "label positions are label axes" begin
        reg = _test_registry()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        index = IOM.OutputIndex(
            (MockComponentType2, MockComponentType, IOM.LabelPosition("name_x")), 4,
        )
        names = _register_axes!(
            reg, sys, index, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t1", "t2", "t3"]],
            "Name__X",
        )
        @test names == ["MockComponentType2", "MockComponentType", "name_x"]
        @test IS.get_labels(reg.axes["name_x"]) == ["t1", "t2", "t3"]
        other = _register_axes!(
            reg, sys, index, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t9"]], "Other",
        )
        @test last(other) == "name_x_other"
        @test IS.get_labels(reg.axes["name_x_other"]) == ["t9"]
        @test last(
            _register_axes!(
                reg, sys, index, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t9"]], "Other",
            ),
        ) == "name_x_other"
        err = try
            _register_axes!(
                reg, sys, index, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t8"]], "Other",
            )
            ""
        catch e
            e isa ArgumentError || rethrow()
            e.msg
        end
        @test occursin(
            "Model m, dataset Other: the label axes name_x and name_x_other already exist " *
            "with other labels than [\"t8\"]",
            err,
        )
        @test_throws ArgumentError _register_axes!(
            reg, sys, index, _NO_QUALIFIERS, [["a1", "a2"], ["b1"]], "Other",
        )
    end

    @testset "three d two axes" begin
        reg = _test_registry()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        array = DenseAxisArray(zeros(2, 3, 4), ["s1", "s2"], ["g1", "g2", "g3"], 1:4)
        index = IOM.output_index(key)
        labels = IOM.column_labels(array, index)
        @test labels == [["s1", "s2"], ["g1", "g2", "g3"]]
        keys = _register_axes!(reg, sys, index, _NO_QUALIFIERS, labels, "d")
        @test keys == ["MockComponentType2", "MockComponentType"]
        @test length(reg.axes) == 2
    end

    @testset "labels skip the time position" begin
        array = DenseAxisArray(zeros(2, 4, 3), ["g1", "g2"], 1:4, ["s1", "s2", "s3"])
        index = IOM.OutputIndex((MockComponentType, IOM.LabelPosition("step")), 2)
        @test IOM.column_labels(array, index) == [["g1", "g2"], ["s1", "s2", "s3"]]
    end

    @testset "sparse entry axes" begin
        reg = _test_registry()
        pair = IOM.OutputIndex((MockService, MockComponentType), 3)
        layout = IOM.SparseEntry(
            3,
            ["s1__g1", "s1__g2", "s2__g1"],
            [["s1", "g1"], ["s1", "g2"], ["s2", "g1"]],
        )
        (names, scatter) = _register_axes!(reg, sys, pair, _NO_QUALIFIERS, layout, "d")
        @test names == ["MockService__MockComponentType"]
        @test scatter.shape == [3]
        @test scatter.cells == [1, 2, 3]
        data = reg.data[("m", only(names))]
        @test IS.get_ids(data) == [101 101 102; 1 2 1]

        labeled = IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
        layout = IOM.SparseEntry(
            3,
            ["g1__1", "g1__2", "g2__1"],
            [["g1", "1"], ["g1", "2"], ["g2", "1"]],
        )
        (names, scatter) =
            _register_axes!(reg, sys, labeled, _NO_QUALIFIERS, layout, "d2")
        @test names == ["MockComponentType", "tranche"]
        @test scatter.shape == [2, 2]
        @test scatter.cells == [1, 3, 2]

        part = IOM.SparseEntry(3, ["g1__2"], [["g1", "2"]])
        (names, scatter) =
            _register_axes!(reg, sys, labeled, _NO_QUALIFIERS, part, "D3", layout)
        @test last(names) == "tranche_d3"
        @test IS.get_labels(reg.axes["tranche_d3"]) == ["2"]
        @test scatter.shape == [1, 1]
        @test scatter.store_rows == [2]
    end

    @testset "sparse entry puts the entity first and needs a component position" begin
        reg = _test_registry()
        meaning = IOM.KeyEntityQualifiers(
            MockReserve{MockUp}(
                "r",
                1.0,
                Any[],
                IS.InfrastructureSystemsInternal(; id = 7),
            ),
            Dict{String, String}(),
        )
        layout = IOM.SparseEntry(3, ["g1__1"], [["g1", "1"]])
        index = IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
        (names, _) = _register_axes!(reg, sys, index, meaning, layout, "d")
        axis = reg.axes[first(names)]
        @test [IS.get_component_type(c) for c in IS.get_columns(axis)] ==
              ["MockReserve", "MockComponentType"]
        @test IS.get_ids(reg.data[("m", first(names))]) == reshape([7, 1], 2, 1)

        only_labels = IOM.OutputIndex((IOM.LabelPosition("a"), IOM.LabelPosition("b")), 3)
        err = _axis_error(
            () -> _register_axes!(
                _test_registry(), sys, only_labels, _NO_QUALIFIERS, layout,
                "Name__X",
            ),
        )
        @test err isa ArgumentError
        @test occursin("Model m, dataset Name__X", err.msg)
    end

    @testset "an entity needs a component position" begin
        reg = _test_registry()
        meaning = IOM.KeyEntityQualifiers(
            MockReserve{MockUp}(
                "r",
                1.0,
                Any[],
                IS.InfrastructureSystemsInternal(; id = 7),
            ),
            Dict{String, String}(),
        )
        index = IOM.OutputIndex((IOM.LabelPosition("only"),), 2)
        err = _axis_error(
            () -> _register_axes!(reg, sys, index, meaning, [["x"]], "D"),
        )
        @test err isa ArgumentError
        @test occursin("Model m, dataset D", err.msg)
    end
end
