struct ParamVariable{P} <: IOM.VariableType end

function _key_meaning_error(key)
    try
        IOM.output_key_meaning(MockOutputModel(mock_output_container(1:1)), key)
    catch e
        return e
    end
    return nothing
end

@testset "Output key meaning" begin
    @testset "default meaning" begin
        lb_key = IOM.ConstraintKey(TestConstraintType, MockComponentType, "lb")
        ub_key = IOM.ConstraintKey(TestConstraintType, MockComponentType, "ub")
        ft_key = IOM.ConstraintKey(TestConstraintType, MockComponentType, "ft")
        tf_key = IOM.ConstraintKey(TestConstraintType, MockComponentType, "tf")
        @test IOM.output_key_meaning(
            nothing,
            IOM.VariableKey(TestVariableType, MockComponentType),
        ).qualifiers == Dict{String, String}()
        @test IOM.output_key_meaning(nothing, lb_key).qualifiers ==
              Dict("bound" => "lower")
        @test IOM.output_key_meaning(nothing, ub_key).qualifiers ==
              Dict("bound" => "upper")
        @test IOM.output_key_meaning(nothing, ft_key).qualifiers ==
              Dict("flow_direction" => "from_to")
        @test IOM.output_key_meaning(nothing, tf_key).qualifiers ==
              Dict("flow_direction" => "to_from")
        @test IOM.output_key_meaning(
            nothing,
            IOM.VariableKey(TestVariableType, ParamComponent{ParamMarkerA}),
        ).qualifiers == Dict{String, String}()
    end

    @testset "an undeclared meta fails" begin
        key = IOM.ConstraintKey(TestConstraintType, MockComponentType, "zz")
        err = _key_meaning_error(key)
        @test err isa ArgumentError
        @test occursin(
            "Model mock_output_model, key $(IOM.encode_key_as_string(key))",
            err.msg,
        )
        @test occursin("output_key_meaning", err.msg)
        @test occursin("\"zz\"", err.msg)
    end

    @testset "an entry type with type parameters fails" begin
        key = IOM.VariableKey(ParamVariable{ParamMarkerA}, MockComponentType)
        err = _key_meaning_error(key)
        @test err isa ArgumentError
        @test occursin(IOM.encode_key_as_string(key), err.msg)
        @test occursin("output_key_meaning", err.msg)
        @test occursin("ParamMarkerA", err.msg)
    end

    @testset "a declared meta on an entry type with type parameters fails" begin
        key = IOM.VariableKey(ParamVariable{ParamMarkerA}, MockComponentType, "lb")
        @test _key_meaning_error(key) isa ArgumentError
    end

    @testset "an approximation variable with a composed meta passes the trait check" begin
        key = IOM.VariableKey(IOM.SawtoothAuxVariable, MockComponentType, "x_sq")
        container = mock_output_container(1:2)
        IOM.add_variable_container!(
            container, IOM.SawtoothAuxVariable, MockComponentType, ["g1", "g2"], 1:2;
            meta = "x_sq",
        )
        @test _key_meaning_error(key) isa ArgumentError
        @test IOM.should_write_resulting_value(key)
        @test !IOM.writes_output_dataset(key)
        @test IOM.check_output_traits(MockOutputModel(container)) === nothing
    end
end
