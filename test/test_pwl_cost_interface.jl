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

@testset "get_pwl_data time series matches the driver rows" begin
    time_steps = 1:2
    container, gen = setup_pwl_driver_container("g1"; steps = 2)
    slopes = [[10.0, 20.0], [15.0, 25.0]]
    bps = [[0.0, 50.0, 100.0], [0.0, 40.0, 100.0]]
    setup_delta_pwl_parameters!(
        container, MockThermalGen, ["g1"],
        reshape(slopes, 1, 2), reshape(bps, 1, 2), time_steps)
    curve = _make_ts_incremental_cost_curve()
    IOM.add_pwl_cost_term!(
        MockCostSense(), container, gen, TestVariableType, TestDeviceFormulation, curve)
    ref_bps = [[0.0, 0.5, 1.0], [0.0, 0.4, 1.0]]
    ref_slopes = [[1000.0, 2000.0], [1500.0, 2500.0]]
    blocks = IOM.get_variable(container, MockCostBlockVariable, MockThermalGen)
    widths = IOM.get_constraint(container, MockCostWidthConstraint, MockThermalGen)
    variant = IOM.get_variant_terms(IOM.get_objective_expression(container))
    sign = IOM.get_objective_sign(MockCostSense())
    dt = IOM.get_resolution_in_hours(container)
    for t in time_steps
        bp, sl = IOM.get_pwl_data(MockCostSense(), container, gen, curve, t)
        @test bp ≈ ref_bps[t]
        @test sl ≈ ref_slopes[t]
        for k in 1:2
            @test JuMP.normalized_rhs(widths[("g1", k, t)]) ≈
                  ref_bps[t][k + 1] - ref_bps[t][k]
            @test JuMP.coefficient(variant, blocks[("g1", k, t)]) ≈
                  sign * dt * ref_slopes[t][k]
        end
    end
end

@testset "validate_pwl_breakpoints_data checks the anchor point" begin
    @test IOM.validate_pwl_breakpoints_data([0.5, 1.0, 2.0], 0.5)
    @test !IOM.validate_pwl_breakpoints_data([0.2, 1.0], 0.0)
end

@testset "IOM src has no offer vocabulary" begin
    src = joinpath(dirname(@__DIR__), "src")
    hits = String[]
    for (root, _, files) in walkdir(src), f in files
        for line in eachline(joinpath(root, f))
            stripped = replace(line, "PiecewiseIncrementalCurve" => "")
            if occursin(
                r"Offer|Incremental|Decremental|MarketBid|_occ_|validate_occ",
                stripped,
            )
                push!(hits, "$f: $line")
            end
        end
    end
    @test isempty(hits)
end
