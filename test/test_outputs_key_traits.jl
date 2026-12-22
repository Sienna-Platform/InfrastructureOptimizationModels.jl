function _trait_failures(::Type{T}) where {T}
    failures = String[]
    for type in IS.get_all_concrete_subtypes(T)
        if parentmodule(type) !== IOM || !IOM.writes_output_dataset(type)
            continue
        end
        try
            system = IOM.output_unit_system(type)
            IOM.quantity_kind(type)
            IOM.output_value_factor(type)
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
    @test IOM.output_unit_system(IOM.StartupCostParameter) == IS.NU
    @test IOM.quantity_kind(IOM.StartupCostParameter) == "Money"
    @test IOM.natural_units(IOM.StartupCostParameter) == "USD"
    @test IOM.output_value_factor(IOM.StartupCostParameter) === 1.0
end

@testset "offer curve breakpoints are labelled in MW, as the curve gives them" begin
    T = IOM.AbstractPiecewiseLinearBreakpointParameter
    @test IOM.output_unit_system(T) == IS.NU
    @test IOM.quantity_kind(T) == "ActivePower"
    @test IOM.natural_units(T) == "MW"
end

struct NoTraitVariableA <: IOM.VariableType end
struct NoTraitVariableB <: IOM.VariableType end
struct NoKindVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{NoKindVariable}) = IS.SU
struct NoNaturalUnitsVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{NoNaturalUnitsVariable}) = IS.NU
IOM.quantity_kind(::Type{NoNaturalUnitsVariable}) = "Money"
IOM.output_value_factor(::Type{NoNaturalUnitsVariable}) = 1.0
struct SuVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{SuVariable}) = IS.SU
IOM.quantity_kind(::Type{SuVariable}) = "ActivePower"
IOM.output_value_factor(::Type{SuVariable}) = 1.0

@testset "check_output_traits" begin
    key(T, U = MockComponentType) = IOM.VariableKey(T, U)
    model = MockOutputModel(mock_output_container(1:1))
    @testset "all traits present returns nothing" begin
        @test IOM.check_output_traits([key(SuVariable)], model) === nothing
    end
    @testset "one error names every key type and trait that is missing" begin
        err = @test_throws ArgumentError IOM.check_output_traits(
            [key(NoTraitVariableA), key(NoKindVariable), key(SuVariable)],
            model,
        )
        msg = err.value.msg
        @test startswith(msg, "Model mock_output_model:")
        @test occursin("NoTraitVariableA", msg)
        @test occursin("NoKindVariable", msg)
        @test occursin("output_unit_system", msg)
        @test occursin("quantity_kind", msg)
        @test !occursin("SuVariable", msg)
    end
    @testset "natural_units is checked only for NU keys" begin
        err = @test_throws ArgumentError IOM.check_output_traits(
            [key(NoNaturalUnitsVariable), key(SuVariable)], model,
        )
        @test occursin("natural_units", err.value.msg)
        @test occursin("NoNaturalUnitsVariable", err.value.msg)
        @test IOM.check_output_traits([key(SuVariable)], model) === nothing
    end
    @testset "a key type under two keys appears once" begin
        err = @test_throws ArgumentError IOM.check_output_traits(
            [key(NoTraitVariableA), key(NoTraitVariableA, MockComponentType2)],
            model,
        )
        @test count("NoTraitVariableA", err.value.msg) == 1
    end
    @testset "keys that write no dataset are not checked" begin
        @test IOM.check_output_traits(
            [IOM.ExpressionKey(IOM.FuelConsumptionExpression, MockComponentType)],
            model,
        ) === nothing
    end
end

struct IntFactorVariable <: IOM.VariableType end
struct ZeroFactorVariable <: IOM.VariableType end
struct NaNFactorVariable <: IOM.VariableType end
struct InfFactorVariable <: IOM.VariableType end
struct NegativeFactorVariable <: IOM.VariableType end
for (T, factor) in (
    (IntFactorVariable, 1),
    (ZeroFactorVariable, 0.0),
    (NaNFactorVariable, NaN),
    (InfFactorVariable, Inf),
    (NegativeFactorVariable, -1.0),
)
    @eval begin
        IOM.output_unit_system(::Type{$T}) = IS.SU
        IOM.quantity_kind(::Type{$T}) = "ActivePower"
        IOM.output_value_factor(::Type{$T}) = $factor
    end
end

@testset "check_output_traits needs a positive finite Float64 output_value_factor" begin
    model = MockOutputModel(mock_output_container(1:1))
    for (T, detail) in (
        (
            IntFactorVariable,
            "output_value_factor is 1, of type Int64, expected a Float64.",
        ),
        (ZeroFactorVariable, "output_value_factor is 0.0."),
        (NaNFactorVariable, "output_value_factor is NaN."),
        (InfFactorVariable, "output_value_factor is Inf."),
        (NegativeFactorVariable, "output_value_factor is -1.0."),
    )
        key = IOM.VariableKey(T, MockComponentType)
        thrown = @test_throws ArgumentError IOM.check_output_traits([key], model)
        message = sprint(showerror, thrown.value)
        @test startswith(message, "ArgumentError: Model mock_output_model:")
        @test occursin("  $(IOM.encode_key_as_string(key)): $detail\n", message * "\n")
    end
    good = IOM.VariableKey(SuVariable, MockComponentType)
    bad = IOM.VariableKey(ZeroFactorVariable, MockComponentType)
    thrown = @test_throws ArgumentError IOM.check_output_traits([good, bad], model)
    @test !occursin(IOM.encode_key_as_string(good), sprint(showerror, thrown.value))
end

struct BlockDualConstraint <: IOM.ConstraintType end
IOM.output_unit_system(::Type{BlockDualConstraint}) = IS.SU
IOM.quantity_kind(::Type{BlockDualConstraint}) = "CostPerEnergy"
IOM.output_value_factor(::Type{BlockDualConstraint}) = 1.0
IOM.dual_scales_with_resolution(::Type{BlockDualConstraint}) = false
# Rows (device label, time, block label): time is declared at index position 2.
IOM.output_index(::IOM.ConstraintKey{BlockDualConstraint, MockThermalGen}) =
    IOM.OutputIndex((IOM.LabelPosition("device"), IOM.LabelPosition("block")), 2)

@testset "check_output_traits needs the time steps at the declared time position of a dual" begin
    key = IOM.ConstraintKey(BlockDualConstraint, MockThermalGen)
    container = mock_output_container(1:3)
    IOM.get_duals(container)[key] = DenseAxisArray(
        zeros(2, 3, 2), ["g1", "g2"], 1:3, 1:2,
    )
    @test IOM.check_output_traits(MockOutputModel(container)) === nothing

    container = mock_output_container(1:3)
    IOM.get_duals(container)[key] = DenseAxisArray(
        zeros(2, 2, 3), ["g1", "g2"], 1:2, 1:3,
    )
    thrown = @test_throws ArgumentError IOM.check_output_traits(MockOutputModel(container))
    message = sprint(showerror, thrown.value)
    @test startswith(message, "ArgumentError: Model mock_output_model:")
    @test occursin(
        "These dual keys have no time steps at the time position of their output_index:\n" *
        "  BlockDualConstraint__MockThermalGen: time is declared at position 2, whose " *
        "axis is [1, 2]; the model has 3 time steps.",
        message,
    )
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
IOM.output_value_factor(::Type{SparseIndexVariable}) = 1.0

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
    err = @test_throws ArgumentError IOM.check_output_traits(MockOutputModel(container))
    @test occursin(IOM.encode_key_as_string(key), err.value.msg)
end

struct LabelTimeSeriesParameter <: IOM.TimeSeriesParameter end
IOM.should_write_resulting_value(::Type{LabelTimeSeriesParameter}) = true
IOM.output_unit_system(::Type{LabelTimeSeriesParameter}) = IS.SU
IOM.quantity_kind(::Type{LabelTimeSeriesParameter}) = "ActivePower"
IOM.output_value_factor(::Type{LabelTimeSeriesParameter}) = 1.0

# The labels that the concrete types hook of `LabelTimeSeriesParameter` was asked about.
const _TIME_SERIES_PARAMETER_LABELS = String[]

function IOM.output_concrete_types(
    ::MockOutputModel,
    ::IOM.ParameterKey{LabelTimeSeriesParameter, ParamComponent},
    ::Int,
    labels::Vector{String},
)
    append!(_TIME_SERIES_PARAMETER_LABELS, labels)
    return DataType[ParamComponent{ParamMarkerA} for _ in labels]
end

# A model whose time-series parameter holds one series, "hash1", for the components "c1"
# and "c2".
function _label_parameter_model(sparse::Bool)
    container = mock_output_container(1:2)
    parameters = IOM.add_time_series_parameter_container!(
        container, LabelTimeSeriesParameter, ParamComponent, MockDeterministic,
        "profile", ["hash1"], ["c1", "c2"], (), 1:2; sparse = sparse,
    )
    for name in ("c1", "c2")
        IOM.add_component_name!(IOM.get_attributes(parameters), name, "hash1")
    end
    for t in 1:2
        IOM.get_parameter_array(parameters)["hash1", t] = 1.0
        for name in ("c1", "c2")
            IOM.get_multiplier_array(parameters)[name, t] = 1.0
        end
    end
    return MockOutputModel(container)
end

@testset "a time-series parameter's labels are its component names" begin
    for sparse in (false, true)
        empty!(_TIME_SERIES_PARAMETER_LABELS)
        @test IOM.check_output_traits(_label_parameter_model(sparse)) === nothing
        @test _TIME_SERIES_PARAMETER_LABELS == ["c1", "c2"]
    end
    key = IOM.ParameterKey(LabelTimeSeriesParameter, ParamComponent)
    reg = IOM.AxisRegistry("m", IS.OutputAxis[])
    array = IOM._checked_container_array(reg, _label_parameter_model(true), key)
    @test IOM.entry_layout(array, "m", key, IOM.output_index(key)).columns == ["c1", "c2"]
end
