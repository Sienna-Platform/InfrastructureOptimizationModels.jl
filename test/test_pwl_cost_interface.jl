@testset "PWL cost sense interface" begin
    cost, benefit = MockCostSense(), MockBenefitSense()
    @test IOM.get_objective_sign(cost) == IOM.OBJECTIVE_FUNCTION_POSITIVE
    @test IOM.get_objective_sign(benefit) == IOM.OBJECTIVE_FUNCTION_NEGATIVE
    @test IOM.get_slope_parameter(cost) <: IOM.AbstractPiecewiseLinearSlopeParameter
    @test IOM.get_breakpoint_parameter(cost) <:
          IOM.AbstractPiecewiseLinearBreakpointParameter
    @test IOM.get_block_variable(cost) <: IOM.AbstractPiecewiseLinearBlockVariable
    @test IOM.get_block_constraint(cost) <: IOM.AbstractPiecewiseLinearBlockConstraint
    @test IOM.get_block_width_constraint(IOM.get_block_constraint(cost)) <:
          IOM.AbstractPiecewiseLinearBlockWidthConstraint
    @test IOM.get_slope_parameter(cost) != IOM.get_slope_parameter(benefit)
    @test IOM.get_pwl_block_key(cost, "g1", 2, 3) == ("g1", 2, 3)
    @test IOM.get_pwl_link_key(cost, "g1", 3) == ("g1", 3)
end

@testset "A sense with no methods fails loudly" begin
    @test_throws MethodError IOM.get_objective_sign(UnimplementedSense())
    @test_throws MethodError IOM.get_slope_parameter(UnimplementedSense())
end

@testset "validate_pwl_cost_curve" begin
    convex =
        IS.CostCurve(IS.PiecewiseIncrementalCurve(0.0, [0.0, 50.0, 100.0], [10.0, 20.0]))
    concave =
        IS.CostCurve(IS.PiecewiseIncrementalCurve(0.0, [0.0, 50.0, 100.0], [20.0, 10.0]))
    gen = make_mock_thermal("g1")
    try
        MOCK_PWL_CURVES["g1"] = convex
        @test isnothing(IOM.validate_pwl_cost_curve(MockCostSense(), gen))
        @test_throws "Benefit cost curve for MockThermalGen g1 is non-concave" IOM.validate_pwl_cost_curve(
            MockBenefitSense(), gen)
        MOCK_PWL_CURVES["g1"] = concave
        @test isnothing(IOM.validate_pwl_cost_curve(MockBenefitSense(), gen))
        @test_throws "Cost cost curve for MockThermalGen g1 is non-convex" IOM.validate_pwl_cost_curve(
            MockCostSense(), gen)
    finally
        delete!(MOCK_PWL_CURVES, "g1")
    end
end

@testset "validate_pwl_cost_data names the step" begin
    gen = make_mock_thermal("g1")
    good = IS.PiecewiseStepData([0.0, 50.0, 100.0], [10.0, 20.0])
    bad = IS.PiecewiseStepData([0.0, 50.0, 100.0], [20.0, 10.0])
    @test isnothing(IOM.validate_pwl_cost_data(MockCostSense(), gen, [good, good, good]))
    @test_throws "is non-convex at time step 2" IOM.validate_pwl_cost_data(
        MockCostSense(), gen, [good, bad, good])
end

@testset "get_raw_pwl_data static" begin
    curve =
        IS.CostCurve(IS.PiecewiseIncrementalCurve(0.0, [0.0, 50.0, 100.0], [10.0, 20.0]))
    bp, sl, units = IOM.get_raw_pwl_data(curve)
    @test bp == [0.0, 50.0, 100.0]
    @test sl == [10.0, 20.0]
    @test units == IS.get_power_units(curve)
end

@testset "get_pwl_data static" begin
    container = make_test_container(1:1; base_power = 100.0)
    gen = make_mock_thermal("g1")
    try
        MOCK_PWL_CURVES["g1"] = IS.CostCurve(
            IS.PiecewiseIncrementalCurve(0.0, [0.0, 50.0, 100.0], [10.0, 20.0]))
        bp, sl = IOM.get_pwl_data(MockCostSense(), container, gen, 1)
        @test bp ≈ [0.0, 0.5, 1.0]
        @test sl ≈ [1000.0, 2000.0]
    finally
        delete!(MOCK_PWL_CURVES, "g1")
    end
end

@testset "IOM src has no offer vocabulary" begin
    src = joinpath(dirname(@__DIR__), "src")
    hits = String[]
    for (root, _, files) in walkdir(src), f in files
        for line in eachline(joinpath(root, f))
            stripped = replace(line, "PiecewiseIncrementalCurve" => "")
            if occursin(r"Offer|Incremental|Decremental|_occ_|validate_occ", stripped)
                push!(hits, "$f: $line")
            end
        end
    end
    @test isempty(hits)
end
