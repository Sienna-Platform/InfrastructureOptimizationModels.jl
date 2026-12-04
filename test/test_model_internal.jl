import InfrastructureOptimizationModels: ModelInternal
@testset "Test Model Internal" begin
    internal = ModelInternal(
        MockContainer(),
    )
    @test IOM.get_status(internal) == IOM.ModelBuildStatus.EMPTY
    IOM.set_initial_conditions_model_container!(
        internal,
        MockContainer(),
    )
    @test isa(
        IOM.get_initial_conditions_model_container(internal),
        MockContainer,
    )
    IOM.add_recorder!(internal, :MockRecorder)
    @test IOM.get_recorders(internal)[1] == :MockRecorder
    IOM.set_status!(internal, IOM.ModelBuildStatus.BUILT)
    @test IOM.get_status(internal) == IOM.ModelBuildStatus.BUILT
    IOM.set_output_dir!(internal, mktempdir())
    log_config = IOM.configure_logging(internal, "test_log.log", "a")
    @test !isempty(log_config.loggers)
end

@testset "Released flag" begin
    internal = ModelInternal(MockContainer())
    @test IOM.is_released(internal) == false
    IOM.set_released!(internal, true)
    @test IOM.is_released(internal) == true
    IOM.set_released!(internal, false)
    @test IOM.is_released(internal) == false
end

struct ReleaseTestTemplate <: IOM.AbstractProblemTemplate end
IOM.finalize_template!(::ReleaseTestTemplate, args...) = nothing
IOM.get_network_model(::ReleaseTestTemplate) = nothing
struct ReleaseTestProblem <: IOM.AbstractOptimizationProblem end
IOM.validate_time_series!(::IOM.DecisionModel{ReleaseTestProblem}) = nothing

@testset "A released model refuses its JuMP model" begin
    model = IOM.DecisionModel{ReleaseTestProblem}(
        ReleaseTestTemplate(),
        MockSystem(100.0, false);
        name = "Released", mock_model_kwargs(MockSystem(100.0, false))...,
    )
    @test !IOM.is_released(model)
    @test IOM.get_jump_model(model) isa JuMP.Model
    IOM.set_released!(model, true)
    @test IOM.is_released(model)
    err = try
        IOM.get_jump_model(model)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Released", err.msg)
    @test occursin("release_model = true", err.msg)
    @test IOM.get_jump_model(IOM.get_optimization_container(model)) isa JuMP.Model
    @test_throws ArgumentError IOM.solve_model!(model)
    IOM.set_released!(model, false)
    @test IOM.get_jump_model(model) isa JuMP.Model
end

struct NoScheduleSystem <: IS.InfrastructureSystemsContainer end

const SCHEDULE_SCANS = Ref(0)
function IOM.schedule_candidates(sys::MockSystem)
    SCHEDULE_SCANS[] += 1
    return IS.InfrastructureSystemsComponent[get_components(IS.TestComponent, sys)...]
end

@testset "Schedule catalog" begin
    @testset "a system without schedules has no candidates" begin
        candidates = IOM.schedule_candidates(NoScheduleSystem())
        @test candidates isa Vector{IS.InfrastructureSystemsComponent}
        @test isempty(candidates)
    end

    sys = MockSystem(100.0, false)
    first_component = IS.TestComponent("first", 1)
    second_component = IS.TestComponent("second", 2)
    add_component!(sys, first_component)
    add_component!(sys, second_component)
    model = IOM.DecisionModel{ReleaseTestProblem}(
        ReleaseTestTemplate(),
        sys;
        name = "Catalog",
        mock_model_kwargs(sys)...,
    )

    @testset "a new model holds the empty catalog" begin
        catalog = IOM.get_schedule_catalog(IOM.get_internal(model))
        @test catalog isa IOM.ScheduleCatalog
        @test IOM.get_catalog_system_uuid(catalog) == Base.UUID(UInt128(0))
        @test isempty(IOM.get_candidates(catalog))
    end

    @testset "the first read scans the model's system" begin
        SCHEDULE_SCANS[] = 0
        catalog = IOM.get_schedule_catalog!(model)
        @test SCHEDULE_SCANS[] == 1
        @test IOM.get_catalog_system_uuid(catalog) == IOM.get_system_uuid(sys)
        candidates = IOM.get_candidates(catalog)
        @test candidates isa Vector{IS.InfrastructureSystemsComponent}
        @test length(candidates) == 2
        @test candidates[1] === first_component
        @test candidates[2] === second_component
    end

    @testset "later reads reuse the scan" begin
        SCHEDULE_SCANS[] = 0
        catalog = IOM.get_schedule_catalog!(model)
        @test SCHEDULE_SCANS[] == 0
        @test length(IOM.get_candidates(catalog)) == 2
    end

    @testset "a reset empties the catalog and the next read scans again" begin
        IOM.reset_schedule_catalog!(model)
        catalog = IOM.get_schedule_catalog(IOM.get_internal(model))
        @test IOM.get_catalog_system_uuid(catalog) == Base.UUID(UInt128(0))
        @test isempty(IOM.get_candidates(catalog))
        SCHEDULE_SCANS[] = 0
        IOM.get_schedule_catalog!(model)
        @test SCHEDULE_SCANS[] == 1
    end

    @testset "public names are documented" begin
        for name in (
            :ScheduleCatalog, :schedule_candidates, :get_schedule_catalog!,
            :reset_schedule_catalog!, :get_candidates, :get_catalog_system_uuid,
        )
            @test Base.Docs.hasdoc(IOM, name)
            @test Base.isexported(IOM, name)
        end
    end
end
