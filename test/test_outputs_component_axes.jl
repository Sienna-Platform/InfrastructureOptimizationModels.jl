function _test_registry()
    return IOM.AxisRegistry("m", IS.OutputAxis[])
end

const _NO_QUALIFIERS = IOM.KeyQualifiers(Dict{String, String}())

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
        key = IOM.register_component_axis!(reg, sys, MockComponentType, ["g1", "g2"], "d")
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
        k1 = IOM.register_component_axis!(reg, sys, MockComponentType, ["g1", "g2"], "a")
        k2 = IOM.register_component_axis!(reg, sys, MockComponentType, ["g1", "g2"], "b")
        @test k1 == k2
        @test length(reg.axes) == 1
    end

    @testset "subset on conflict" begin
        reg = _test_registry()
        IOM.register_component_axis!(reg, sys, MockComponentType, ["g1", "g2"], "a")
        k = IOM.register_component_axis!(
            reg, sys, MockComponentType, ["g1"],
            "TestVariableType__MockComponentType__x",
        )
        @test k == "MockComponentType__testvariabletype__mockcomponenttype__x"
        @test length(reg.axes) == 2
        @test_throws ArgumentError IOM.register_component_axis!(
            reg, sys, MockComponentType, ["g2"],
            "TestVariableType__MockComponentType__x",
        )
    end

    @testset "equal labels with different ids do not share an axis" begin
        reg = _test_registry()
        k1 = IOM.register_component_axis!(
            reg, sys, SameNameComponent{ParamMarkerA}, ["r1", "r2"], "a",
        )
        k2 = IOM.register_component_axis!(
            reg, sys, SameNameComponent{ParamMarkerB}, ["r1", "r2"], "b",
        )
        @test k1 == "SameNameComponent"
        @test k2 == "SameNameComponent__b"
        @test IS.get_ids(reg.data[("m", k1)]) == [1 2]
        @test IS.get_ids(reg.data[("m", k2)]) == [11 12]
    end

    @testset "pair key of one component type after a conflict" begin
        reg = _test_registry()
        IOM.register_component_axis!(reg, sys, MockComponentType, ["g1"], "other")
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType},
        )
        names = IOM.dataset_axes!(reg, sys, key, _NO_QUALIFIERS, [["a1"], ["b2"]], "Pair")
        @test names == ["MockComponentType__pair", "MockComponentType__pair_2"]
        @test IS.get_labels(reg.data[("m", names[1])]) == reshape(["a1"], 1, 1)
        @test IS.get_labels(reg.data[("m", names[2])]) == reshape(["b2"], 1, 1)
    end

    @testset "canonical labels replace bus numbers" begin
        reg = _test_registry()
        k = IOM.register_component_axis!(reg, sys, MockBusType, ["1", "2"], "d")
        @test IS.get_labels(reg.data[("m", k)]) == ["bus1" "bus2"]
        @test IS.get_ids(reg.data[("m", k)]) == [1 2]
        k2 = IOM.register_component_axis!(reg, sys, MockBusType, ["1", "2"], "e")
        @test k2 == k
        @test length(reg.axes) == 1
    end

    @testset "a type without ids fails" begin
        reg = _test_registry()
        name = "TestVariableType__MockLabelOnlyType"
        err = _axis_error(
            () -> IOM.register_component_axis!(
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
            () -> IOM.register_component_axis!(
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

    @testset "encoded labels fail" begin
        reg = _test_registry()
        err = _axis_error(
            () -> IOM.register_component_axis!(
                reg, sys, MockComponentType, ["s1__g1", "s1__g2"],
                "TestVariableType__MockComponentType",
            ),
        )
        @test err isa ArgumentError
        @test occursin("TestVariableType__MockComponentType", err.msg)
        @test occursin("s1__g1", err.msg)
        @test isempty(reg.axes)
    end

    @testset "mixed labels resolve by name" begin
        @test IOM.is_encoded(["s1__g1", "s1__g2"])
        @test !IOM.is_encoded(["g1", "g2"])
        @test !IOM.is_encoded(["s1__g1", "g2"])
        reg = _test_registry()
        k = IOM.register_component_axis!(
            reg, sys, MockComponentType, ["s1__g1", "g2"], "d",
        )
        @test IS.get_ids(reg.data[("m", k)]) == [1 2]
        @test IS.get_labels(reg.data[("m", k)]) == ["s1__g1" "g2"]
    end

    @testset "resolver result length mismatch fails" begin
        for T in (MockShortIdsType, MockShortNamesType)
            err = try
                IOM.register_component_axis!(_test_registry(), sys, T, ["x", "y"], "d")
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
        @test IOM.is_componentless(key, [[IOM.encode_key_as_string(key)]])
        @test !IOM.is_componentless(key, [["g1"]])
    end

    @testset "extra columns are label axes" begin
        reg = _test_registry()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        keys = IOM.dataset_axes!(
            reg, sys, key, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t1", "t2", "t3"]],
            "Name__X",
        )
        @test keys == ["MockComponentType", "MockComponentType2", "name__x"]
        @test IS.axis_name(reg.axes["name__x"]) == "name__x"
        @test IS.get_labels(reg.axes["name__x"]) == ["t1", "t2", "t3"]
        keys = IOM.dataset_axes!(
            reg, sys, key, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t1"], ["u1", "u2"]],
            "Other",
        )
        @test keys[3:4] == ["other_3", "other_4"]
        @test_throws ArgumentError IOM.dataset_axes!(
            reg, sys, key, _NO_QUALIFIERS, [["a1", "a2"], ["b1"], ["t9"]], "Name__X",
        )
    end

    @testset "three d two axes" begin
        reg = _test_registry()
        key = IOM.VariableKey(
            TestVariableType,
            IOM.ComponentPairKey{MockComponentType, MockComponentType2},
        )
        array = DenseAxisArray(zeros(2, 3, 4), ["s1", "s2"], ["g1", "g2", "g3"], 1:4)
        labels = IOM.column_labels(key, array)
        @test labels == [["s1", "s2"], ["g1", "g2", "g3"]]
        keys = IOM.dataset_axes!(reg, sys, key, _NO_QUALIFIERS, labels, "d")
        @test keys == ["MockComponentType", "MockComponentType2"]
        @test length(reg.axes) == 2
    end
end
