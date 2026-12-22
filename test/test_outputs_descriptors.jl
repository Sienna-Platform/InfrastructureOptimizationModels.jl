struct LabelTestVariable <: IOM.VariableType end
IOM.output_unit_system(::Type{LabelTestVariable}) = IS.SU
IOM.quantity_kind(::Type{LabelTestVariable}) = "ActivePower"
IOM.output_value_factor(::Type{LabelTestVariable}) = 1.0

struct UnitParamTag end
struct UnitParamComponent{T, U <: IS.AbstractUnitSystem} <:
       IS.InfrastructureSystemsComponent end
struct TagOnlyComponent{T} <: IS.InfrastructureSystemsComponent end

struct LabelTestModel <: IOM.AbstractOptimizationModel end
struct NoLabelTestModel <: IOM.AbstractOptimizationModel end

IOM.output_unit_system(
    ::IOM.VariableKey{LabelTestVariable, MockComponentType},
    ::LabelTestModel,
) =
    IS.NU
IOM.quantity_kind(
    ::IOM.VariableKey{LabelTestVariable, MockComponentType},
    ::LabelTestModel,
) =
    "VolumeFlowRate"
IOM.natural_units(
    ::IOM.VariableKey{LabelTestVariable, MockComponentType},
    ::LabelTestModel,
) =
    "m3/s"

@testset "Outputs descriptors" begin
    @testset "dataset descriptor from key" begin
        d = IOM.dataset_descriptor(
            IOM.VariableKey(TestVariableType, MockComponentType),
            NoLabelTestModel();
            name = "TestVariableType__MockComponentType",
            axes = IS.OutputAxis[
                IS.ExecutionAxis(DateTime(2024, 1, 1), Day(1), 3),
                IS.ComponentAxis([IS.ComponentAxisColumn("MockComponentType")], 2),
                IS.HorizonAxis(Hour(1), 4),
            ],
            qualifiers = Dict("bound" => "lower"),
        )
        @test IS.get_name(d) == "TestVariableType__MockComponentType"
        @test IS.get_entry_type(d) == "TestVariableType"
        @test IS.get_annotations(d) == Dict("container" => "variables")
        @test IS.get_qualifiers(d) == Dict("bound" => "lower")
        @test IS.get_chunks(d) == [1, 2, 4]
        @test IS.get_axis_names(d) == ["execution", "MockComponentType", "horizon"]
    end

    @testset "dataset descriptor passes the filters" begin
        axes = IS.OutputAxis[IS.ExecutionAxis(DateTime(2024, 1, 1), Day(1), 3)]
        key = IOM.VariableKey(TestVariableType, MockComponentType)
        plain = IOM.dataset_descriptor(
            key, NoLabelTestModel();
            name = "plain", axes = axes, qualifiers = Dict{String, String}(),
        )
        compressed = IOM.dataset_descriptor(
            key, NoLabelTestModel();
            name = "compressed", axes = axes, qualifiers = Dict{String, String}(),
            filters = ["shuffle", "deflate:3"],
        )
        @test IS.get_filters(plain) == String[]
        @test IS.get_filters(compressed) == ["shuffle", "deflate:3"]
    end

    @testset "entry type name drops type parameters" begin
        d = IOM.dataset_descriptor(
            IOM.VariableKey(ParamVar{ParamMarkerA}, MockComponentType),
            NoLabelTestModel();
            name = "x",
            axes = IS.OutputAxis[IS.ExecutionAxis(DateTime(2024, 1, 1), Day(1), 3)],
            qualifiers = Dict{String, String}(),
        )
        @test IS.get_entry_type(d) == "ParamVar"
    end

    @testset "model trait arms override the key type traits" begin
        axes = IS.OutputAxis[
            IS.ExecutionAxis(DateTime(2024, 1, 1), Day(1), 3),
            IS.ComponentAxis([IS.ComponentAxisColumn("MockComponentType")], 2),
            IS.HorizonAxis(Hour(1), 4),
        ]
        none = Dict{String, String}()
        key = IOM.VariableKey(LabelTestVariable, MockComponentType)
        default = IOM.dataset_descriptor(
            key,
            NoLabelTestModel();
            name = "d",
            axes = axes,
            qualifiers = none,
        )
        @test IS.get_quantity_kind(default) == "ActivePower"
        @test IS.get_unit_system(default) == IS.SU
        d = IOM.dataset_descriptor(
            key,
            LabelTestModel();
            name = "d",
            axes = axes,
            qualifiers = none,
        )
        @test IS.get_quantity_kind(d) == "VolumeFlowRate"
        @test IS.get_unit_system(d) == IS.NU
        @test IS.get_units(d) == "m3/s"
        other = IOM.dataset_descriptor(
            IOM.VariableKey(LabelTestVariable, MockComponentType2),
            LabelTestModel();
            name = "d",
            axes = axes,
            qualifiers = none,
        )
        @test IS.get_quantity_kind(other) == "ActivePower"
        componentless = IOM.dataset_descriptor(
            key,
            LabelTestModel();
            name = "d",
            axes = IS.OutputAxis[IS.ExecutionAxis(DateTime(2024, 1, 1), Day(1), 3)],
            qualifiers = none,
        )
        @test IS.get_quantity_kind(componentless) == "VolumeFlowRate"
    end

    @testset "type parameters drop the unit-system parameter" begin
        @test IOM._canonical_params(UnitParamComponent{UnitParamTag}) == [UnitParamTag]
        @test IOM._canonical_params(UnitParamComponent{UnitParamTag, IS.SystemBaseUnit}) ==
              [UnitParamTag]
        @test IOM._canonical_params(TagOnlyComponent{UnitParamTag}) == [UnitParamTag]
        @test isempty(IOM._canonical_params(MockComponentType))
    end

    @testset "component type parameters are not qualifiers" begin
        for U in (
            UnitParamComponent{UnitParamTag},
            IOM.ComponentPairKey{UnitParamComponent{UnitParamTag}, MockComponentType},
        )
            meaning = IOM.output_key_meaning(nothing, IOM.VariableKey(TestVariableType, U))
            @test meaning.qualifiers == Dict{String, String}()
        end
    end

    params = IOM.ModelStoreParams(
        3,
        4,
        Millisecond(Hour(24)),
        Millisecond(Hour(1)),
        100.0,
        Base.UUID(UInt128(1)),
        IOM.OptimizationContainerMetadata(),
    )

    @testset "model axes decision" begin
        axes = IOM.model_axes(IOM.DecisionModelStore(), params, DateTime(2024, 1, 1))
        @test [IS.axis_name(a) for a in axes] == ["execution", "horizon"]
        @test IS.get_interval(axes[1]) == Millisecond(Day(1))
        @test IS.axis_length(axes[1]) == 3
        @test IS.axis_length(axes[2]) == 4
        @test IS.get_initial_timestamp(axes[1]) == DateTime(2024, 1, 1)
        @test IOM.model_type_name(IOM.DecisionModelStore()) == "decision"
    end

    @testset "model axes emulation" begin
        axes = IOM.model_axes(IOM.EmulationModelStore(), params, DateTime(2024, 1, 1))
        @test [IS.axis_name(a) for a in axes] == ["time"]
        @test IS.axis_length(axes[1]) == 3
        @test IS.get_resolution(axes[1]) == Millisecond(Hour(1))
        @test IS.get_initial_timestamp(axes[1]) == DateTime(2024, 1, 1)
        @test IOM.model_type_name(IOM.EmulationModelStore()) == "emulation"
    end

    @testset "settings dict" begin
        sys = MockSystem(100.0, false)
        s = IOM.Settings(sys; horizon = Hour(48), interval = Hour(24), resolution = Hour(1))
        d = IOM.settings_dict(s, 100.0)
        @test d["horizon"] == "P2D"
        @test d["interval"] == "P1D"
        @test d["resolution"] == "PT1H"
        @test d["base_power"] == 100.0
        @test !haskey(d, "optimizer")
        s2 = IOM.Settings(
            sys;
            horizon = Hour(48),
            interval = Hour(24),
            resolution = Hour(1),
            optimizer = HiGHS.Optimizer,
        )
        @test occursin("HiGHS", IOM.settings_dict(s2, 100.0)["optimizer"])
    end

    @testset "resolve component axis stub" begin
        @test_throws ArgumentError IOM.resolve_ids_and_names(
            nothing,
            MockComponentType,
            ["a"],
        )
    end

    @testset "lower snake" begin
        @test IOM._lower_snake("ThermalStandard") == "thermalstandard"
        @test IOM._lower_snake("a-b c") == "a_b_c"
        @test IOM._lower_snake("1x") == "k1x"
        @test IOM._lower_snake("_x") == "k_x"
    end
end
