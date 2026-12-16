function _trait_failures(::Type{T}) where {T}
    failures = String[]
    for type in IS.get_all_concrete_subtypes(T)
        if parentmodule(type) !== IOM || !IOM.writes_output_dataset(type)
            continue
        end
        try
            system = IOM.output_unit_system(type)
            IOM.quantity_kind(type)
            if system == IS.NU
                IOM.natural_units(type)
            end
        catch
            push!(failures, string(nameof(type)))
        end
    end
    return failures
end

@testset "IOM key traits" begin
    for T in (IOM.VariableType, IOM.AuxVariableType, IOM.ParameterType, IOM.ExpressionType)
        @test isempty(_trait_failures(T))
    end
    @test IOM.should_write_resulting_value(IOM.QuadraticVariable)
    @test !IOM.writes_output_dataset(IOM.QuadraticVariable)
    @test !IOM.should_write_resulting_value(IOM.PiecewiseLinearCostVariable)
    @test IOM.should_write_resulting_value(IOM.FuelConsumptionExpression)
    @test !IOM.writes_output_dataset(IOM.FuelConsumptionExpression)
    @test !IOM.writes_output_dataset(
        IOM.ExpressionKey(IOM.FuelConsumptionExpression, MockComponentType),
    )
end

struct NoTraitVariableA <: IOM.VariableType end
struct NoTraitVariableB <: IOM.VariableType end
struct NoKindVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{NoKindVariable}) = IS.SU
struct NoNaturalUnitsVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{NoNaturalUnitsVariable}) = IS.NU
IOM.quantity_kind(::Type{NoNaturalUnitsVariable}) = "Money"
struct SuVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{SuVariable}) = IS.SU
IOM.quantity_kind(::Type{SuVariable}) = "ActivePower"

@testset "check_output_traits" begin
    key(T, U = MockComponentType) = IOM.VariableKey(T, U)
    @testset "all traits present returns nothing" begin
        @test IOM.check_output_traits([key(SuVariable)], nothing) === nothing
    end
    @testset "one error names every key type and trait that is missing" begin
        err = try
            IOM.check_output_traits(
                [key(NoTraitVariableA), key(NoKindVariable), key(SuVariable)],
                nothing,
            )
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = err.msg
        @test occursin("NoTraitVariableA", msg)
        @test occursin("NoKindVariable", msg)
        @test occursin("output_unit_system", msg)
        @test occursin("quantity_kind", msg)
        @test !occursin("SuVariable", msg)
    end
    @testset "natural_units is checked only for NU keys" begin
        err = try
            IOM.check_output_traits([key(NoNaturalUnitsVariable), key(SuVariable)], nothing)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("natural_units", err.msg)
        @test occursin("NoNaturalUnitsVariable", err.msg)
        @test IOM.check_output_traits([key(SuVariable)], nothing) === nothing
    end
    @testset "a key type under two keys appears once" begin
        err = try
            IOM.check_output_traits(
                [key(NoTraitVariableA), key(NoTraitVariableA, MockComponentType2)],
                nothing,
            )
            nothing
        catch e
            e
        end
        @test count("NoTraitVariableA", err.msg) == 1
    end
    @testset "keys that write no dataset are not checked" begin
        @test IOM.check_output_traits(
            [IOM.ExpressionKey(IOM.FuelConsumptionExpression, MockComponentType)],
            nothing,
        ) === nothing
    end
end

@testset "unit traits see the whole key" begin
    @test IOM.quantity_kind(
        IOM.VariableKey(TestVariableType, MockComponentType2, "q"),
        nothing,
    ) == "ReactivePower"
    @test IOM.quantity_kind(
        IOM.VariableKey(TestVariableType, MockComponentType2, "p"),
        nothing,
    ) == "ActivePower"
    @test IOM.quantity_kind(
        IOM.VariableKey(TestVariableType, MockComponentType),
        nothing,
    ) ==
          "ActivePower"
    @test IOM.output_unit_system(
        IOM.VariableKey(TestVariableType, MockComponentType2, "q"),
        nothing,
    ) == IS.SU
end

struct SparseIndexVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{SparseIndexVariable}) = IS.SU
IOM.quantity_kind(::Type{SparseIndexVariable}) = "ActivePower"

@testset "check_output_traits on sparse containers" begin
    container = mock_output_container(1:2)
    IOM.add_variable_container!(
        container, SparseIndexVariable, MockComponentType, ["g1", "g2"], 1:2;
        sparse = true,
    )
    @test IOM.check_output_traits(MockOutputModel(container)) === nothing

    key = IOM.VariableKey(SparseIndexVariable, MockComponentType2)
    container = mock_output_container(1:2)
    IOM.add_variable_container!(
        container, SparseIndexVariable, MockComponentType2, ["g1"], ["a"], 1:2;
        sparse = true,
    )
    err = try
        IOM.check_output_traits(MockOutputModel(container))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(IOM.encode_key_as_string(key), err.msg)
end
