# mostly a copy-paste from IS tests.
# Test types defined in test_utils/test_types.jl
import InfrastructureOptimizationModels:
    VariableKey,
    ConstraintKey,
    AuxVarKey,
    ExpressionKey,
    ParameterKey,
    InitialConditionKey
import InfrastructureSystems as IS

IOM.convert_output_to_natural_units(::Type{MockVariable2}) = true
IOM.should_write_resulting_value(::Type{MockVariable2}) = false
IOM.convert_output_to_natural_units(::Type{MockExpression2}) = true
IOM.should_write_resulting_value(::Type{MockExpression2}) = false
@testset "Test optimization container keys" begin
    var_key = VariableKey(MockVariable, IS.TestComponent)
    @test IOM.encode_key(var_key) == Symbol("MockVariable__TestComponent")
    constraint_key = ConstraintKey(MockConstraint, IS.TestComponent)
    @test IOM.encode_key(constraint_key) ==
          Symbol("MockConstraint__TestComponent")
    auxvar_key = AuxVarKey(MockAuxVariable, IS.TestComponent)
    @test IOM.encode_key(auxvar_key) == Symbol("MockAuxVariable__TestComponent")
    expression_key = ExpressionKey(MockExpression, IS.TestComponent)
    @test IOM.encode_key(expression_key) ==
          Symbol("MockExpression__TestComponent")
    parameter_key = ParameterKey(MockParameter, IS.TestComponent)
    @test IOM.encode_key(parameter_key) ==
          Symbol("MockParameter__TestComponent")
    ic_key = InitialConditionKey(MockInitialCondition, IS.TestComponent)
    @test IOM.encode_key(ic_key) ==
          Symbol("MockInitialCondition__TestComponent")
    @test @inferred(VariableKey(MockVariable, IS.TestComponent)) == var_key
    @test @inferred(ExpressionKey(MockExpression, IS.TestComponent, "meta")) ==
          ExpressionKey(MockExpression, IS.TestComponent, "meta")

    @test_throws ArgumentError ExpressionKey(
        MockExpression,
        IS.InfrastructureSystemsType,
    )

    @test_throws ArgumentError AuxVarKey(
        MockAuxVariable,
        IS.InfrastructureSystemsType,
    )

    # Not tested because it is allowed.
    #@test_throws ArgumentError ConstraintKey(
    #    MockConstraint,
    #    IS.InfrastructureSystemsType,
    #)

    @test_throws ArgumentError VariableKey(
        MockVariable,
        IS.InfrastructureSystemsType,
    )

    @test_throws ArgumentError ParameterKey(
        MockParameter,
        IS.InfrastructureSystemsType,
    )

    @test_throws IS.InvalidValue IOM.check_meta_chars("ZZ__CC")

    # Task 2.11: the key constructor and make_key must validate meta so that a
    # `__` (COMPONENT_NAME_DELIMITER) in meta can't silently corrupt encode/decode.
    @test_throws IS.InvalidValue ConstraintKey(
        MockConstraint,
        IS.TestComponent,
        "bad__meta",
    )
    @test_throws IS.InvalidValue IOM.make_key(
        VariableKey,
        MockVariable,
        IS.TestComponent,
        "bad__meta",
    )

    @test !IOM.convert_output_to_natural_units(var_key)
    @test !IOM.convert_output_to_natural_units(constraint_key)
    @test !IOM.convert_output_to_natural_units(auxvar_key)
    @test !IOM.convert_output_to_natural_units(expression_key)
    @test !IOM.convert_output_to_natural_units(parameter_key)

    @test IOM.should_write_resulting_value(var_key)
    @test IOM.should_write_resulting_value(constraint_key)
    @test IOM.should_write_resulting_value(auxvar_key)
    @test !IOM.should_write_resulting_value(expression_key)
    @test !IOM.should_write_resulting_value(parameter_key)

    var_key2 = VariableKey(MockVariable2, IS.TestComponent)
    @test IOM.convert_output_to_natural_units(var_key2)
    @test !IOM.should_write_resulting_value(var_key2)

    key_strings = IOM.encode_keys_as_strings([var_key, var_key2])
    @test isa(key_strings, Vector{String})

    made_key = IOM.make_key(
        VariableKey,
        MockVariable2,
        IS.TestComponent,
    )
    @test isa(made_key, VariableKey)
end

@testset "ComponentPairKey keys" begin
    up_pair = IOM.ComponentPairKey{MockThermalGen, MockReserve{MockUp}}
    down_pair = IOM.ComponentPairKey{MockThermalGen, MockReserve{MockDown}}

    up_key = VariableKey(MockVariable, up_pair, "spin")
    @test IOM.encode_key(up_key) ==
          Symbol("MockVariable__MockThermalGen__MockReserve__MockUp__spin")

    down_key = VariableKey(MockVariable, down_pair, "spin")
    @test up_key != down_key
    @test IOM.encode_key(up_key) != IOM.encode_key(down_key)

    swapped_key = VariableKey(
        MockVariable,
        IOM.ComponentPairKey{MockReserve{MockUp}, MockThermalGen},
        "spin",
    )
    @test swapped_key != up_key
    @test IOM.encode_key(swapped_key) != IOM.encode_key(up_key)

    @test IOM.make_key(VariableKey, MockVariable, up_pair, "spin") == up_key
end

@testset "Parameter attributes store their recorder strings" begin
    key = VariableKey(MockVariable, MockThermalGen)
    attributes = IOM.VariableValueAttributes(key)
    @test IOM.get_attribute_key_string(attributes) == IOM.encode_key_as_string(key)

    cost_attributes = IOM.CostFunctionAttributes{Float64}(
        (MockVariable, MockVariable),
        IOM.SOSStatusVariable.NO_VARIABLE,
        false,
    )
    @test IOM.get_variable_types_string(cost_attributes) == "MockVariable,MockVariable"
    empty_attributes =
        IOM.CostFunctionAttributes{Float64}((), IOM.SOSStatusVariable.NO_VARIABLE, false)
    @test IOM.get_variable_types_string(empty_attributes) == ""
end

module DupA
import InfrastructureOptimizationModels as IOM
struct DupVariable <: IOM.VariableType end
struct DupConstraint <: IOM.ConstraintType end
end

module DupB
import InfrastructureOptimizationModels as IOM
struct DupVariable <: IOM.VariableType end
end

module DupC
import InfrastructureOptimizationModels as IOM
struct DupVariable <: IOM.ExpressionType end
end

@testset "two keys with one key string fail" begin
    container = make_test_container(1:2)
    IOM.add_variable_container!(container, DupA.DupVariable, MockComponentType, ["a"], 1:2)
    err = @test_throws ArgumentError IOM.add_variable_container!(
        container,
        DupB.DupVariable,
        MockComponentType,
        ["a"],
        1:2,
    )
    @test occursin("DupVariable__MockComponentType", err.value.msg)
    @test occursin("DupA", err.value.msg)
    @test occursin("DupB", err.value.msg)

    @testset "keys of different families collide" begin
        container = make_test_container(1:2)
        IOM.add_variable_container!(
            container,
            DupA.DupVariable,
            MockComponentType,
            ["a"],
            1:2,
        )
        err = @test_throws ArgumentError IOM.add_expression_container!(
            container,
            DupC.DupVariable,
            MockComponentType,
            ["a"],
            1:2,
        )
        @test occursin("DupVariable__MockComponentType", err.value.msg)
        @test occursin("DupA", err.value.msg)
        @test occursin("DupC", err.value.msg)
    end

    @testset "a constraint and its dual share one key" begin
        container = make_test_container(1:2)
        IOM.add_constraints_container!(
            container,
            DupA.DupConstraint,
            MockComponentType,
            ["a"],
            1:2,
        )
        IOM.add_dual_container!(
            container,
            DupA.DupConstraint,
            MockComponentType,
            ["a"],
            1:2,
        )
        @test IOM.has_container_key(container, DupA.DupConstraint, MockComponentType)
        @test !isempty(IOM.get_duals(container))
    end

    @testset "reset releases the key strings" begin
        container = make_test_container(1:2)
        IOM.add_variable_container!(
            container,
            DupA.DupVariable,
            MockComponentType,
            ["a"],
            1:2,
        )
        IOM.reset_optimization_model!(container)
        IOM.add_variable_container!(
            container,
            DupB.DupVariable,
            MockComponentType,
            ["a"],
            1:2,
        )
        @test IOM.has_container_key(container, DupB.DupVariable, MockComponentType)
    end
end
