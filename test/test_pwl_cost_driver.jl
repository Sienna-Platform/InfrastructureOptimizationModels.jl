@testset "PWL cost driver" begin
    @testset "static curve, cost sense" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        try
            MOCK_PWL_CURVES["g1"] = make_pwl_test_curve(; convex = true)
            IOM.add_pwl_cost_term!(
                MockCostSense(), container, gen, TestVariableType, TestDeviceFormulation)
        finally
            delete!(MOCK_PWL_CURVES, "g1")
        end
        blocks = IOM.get_variable(container, MockCostBlockVariable, MockThermalGen)
        invariant = IOM.get_invariant_terms(IOM.get_objective_expression(container))
        for t in 1:3
            @test JuMP.coefficient(invariant, blocks[("g1", 1, t)]) ≈ 1000.0
            @test JuMP.coefficient(invariant, blocks[("g1", 2, t)]) ≈ 2000.0
        end
        @test iszero(count_objective_terms(container; variant = true))
        @test !IOM.has_variant_terms(IOM.get_objective_expression(container))
        production =
            IOM.get_expression(container, IOM.ProductionCostExpression, MockThermalGen)
        for t in 1:3
            @test JuMP.coefficient(production["g1", t], blocks[("g1", 1, t)]) ≈ 1000.0
            @test JuMP.coefficient(production["g1", t], blocks[("g1", 2, t)]) ≈ 2000.0
        end
        widths = IOM.get_constraint(container, MockCostWidthConstraint, MockThermalGen)
        @test JuMP.normalized_rhs(widths[("g1", 1, 1)]) ≈ 0.5
        @test JuMP.normalized_rhs(widths[("g1", 2, 3)]) ≈ 0.5
        link = IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)
        @test JuMP.normalized_coefficient(link["g1", 1], blocks[("g1", 1, 1)]) ≈ -1.0
        @test occursin("g1, pwl_1, 1", JuMP.name(blocks[("g1", 1, 1)]))
    end

    @testset "static curve, benefit sense has negative coefficients" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        try
            MOCK_PWL_CURVES["g1"] = make_pwl_test_curve(; convex = false)
            IOM.add_pwl_cost_term!(
                MockBenefitSense(), container, gen, TestVariableType,
                TestDeviceFormulation)
        finally
            delete!(MOCK_PWL_CURVES, "g1")
        end
        blocks = IOM.get_variable(container, MockBenefitBlockVariable, MockThermalGen)
        invariant = IOM.get_invariant_terms(IOM.get_objective_expression(container))
        for t in 1:3
            @test JuMP.coefficient(invariant, blocks[("g1", 1, t)]) ≈ -2000.0
            @test JuMP.coefficient(invariant, blocks[("g1", 2, t)]) ≈ -1000.0
        end
    end

    @testset "time series curve, tranche count changes" begin
        time_steps = 1:3
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        full_bp = [0.0, 50.0, 100.0]
        short_bp = [0.0, 50.0]
        slopes_mat = Matrix{Vector{Float64}}(undef, 1, 3)
        bp_mat = Matrix{Vector{Float64}}(undef, 1, 3)
        for t in time_steps
            slopes_mat[1, t] = [10.0, 20.0]
            bp_mat[1, t] = full_bp
        end
        slopes_mat[1, 2] = [10.0]
        bp_mat[1, 2] = short_bp
        setup_delta_pwl_parameters!(
            container, MockThermalGen, ["g1"], slopes_mat, bp_mat, time_steps)
        IOM.add_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType, TestDeviceFormulation,
            _make_ts_incremental_cost_curve())
        blocks = IOM.get_variable(container, MockCostBlockVariable, MockThermalGen)
        variant = IOM.get_variant_terms(IOM.get_objective_expression(container))
        widths = IOM.get_constraint(container, MockCostWidthConstraint, MockThermalGen)
        @test JuMP.normalized_rhs(widths[("g1", 2, 2)]) ≈ 0.0
        @test JuMP.normalized_rhs(widths[("g1", 2, 1)]) ≈ 0.5
        @test iszero(JuMP.coefficient(variant, blocks[("g1", 2, 2)]))
        @test JuMP.coefficient(variant, blocks[("g1", 1, 2)]) ≈ 1000.0
        @test JuMP.coefficient(variant, blocks[("g1", 2, 3)]) ≈ 2000.0
        @test iszero(count_objective_terms(container; variant = false))
        @test IOM.has_variant_terms(IOM.get_objective_expression(container))
        production =
            IOM.get_expression(container, IOM.ProductionCostExpression, MockThermalGen)
        @test JuMP.coefficient(production["g1", 1], blocks[("g1", 1, 1)]) ≈ 1000.0
        @test iszero(JuMP.coefficient(production["g1", 2], blocks[("g1", 2, 2)]))
        @test JuMP.coefficient(production["g1", 3], blocks[("g1", 2, 3)]) ≈ 2000.0
    end

    @testset "static curve with a nonzero first breakpoint" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        direct, _ = setup_pwl_driver_container("g1"; steps = 2)
        IOM.add_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType, OffsetPwlFormulation,
            make_pwl_test_curve(; start = 20.0))
        link = IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)
        for t in 1:2
            vars = IOM.add_pwl_variables_delta!(
                direct, MockCostBlockVariable, MockThermalGen, "g1", t, 2;
                upper_bound = Inf)
            IOM.add_pwl_constraint_delta!(
                direct, gen, TestVariableType, OffsetPwlFormulation,
                [0.2, 0.7, 1.2], vars, t, MockCostBlockConstraint)
        end
        reference = IOM.get_constraint(direct, MockCostBlockConstraint, MockThermalGen)
        for t in 1:2
            @test JuMP.normalized_rhs(link["g1", t]) ≈ 0.2
            @test JuMP.normalized_rhs(reference["g1", t]) ≈ 0.2
        end
    end

    @testset "curve entry with an explicit curve" begin
        container, gen = setup_pwl_driver_container("g2"; steps = 3)
        @test !haskey(MOCK_PWL_CURVES, "g2")
        IOM.add_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType, TestDeviceFormulation,
            make_pwl_test_curve(; convex = true))
        blocks = IOM.get_variable(container, MockCostBlockVariable, MockThermalGen)
        invariant = IOM.get_invariant_terms(IOM.get_objective_expression(container))
        for t in 1:3
            @test JuMP.coefficient(invariant, blocks[("g2", 1, t)]) ≈ 1000.0
            @test JuMP.coefficient(invariant, blocks[("g2", 2, t)]) ≈ 2000.0
        end
    end

    @testset "key hooks are used" begin
        container, _ = setup_pwl_driver_container("g1"; steps = 2)
        sense = PrefixedSense()
        link = IOM.add_constraints_container!(
            container, PrefixedLinkConstraint, MockThermalGen,
            ["svc"], ["g1"], 1:2; sparse = true)
        width = IOM.add_constraints_container!(
            container, PrefixedWidthConstraint, MockThermalGen,
            ["svc"], ["g1"], 1:1, 1:2; sparse = true)
        power = IOM.get_variable(container, TestVariableType, MockThermalGen)
        for t in 1:2
            @test isnothing(
                IOM.add_pwl_cost_step!(
                    sense, container, MockThermalGen, "g1", t, power["g1", t],
                    [0.0, 0.5, 1.0], [10.0, 20.0], 0.0, 1.0, link, width, false),
            )
        end
        blocks = IOM.get_variable(container, PrefixedBlockVariable, MockThermalGen)
        for t in 1:2
            @test haskey(blocks.data, ("svc", "g1", 1, t))
            @test haskey(blocks.data, ("svc", "g1", 2, t))
            @test haskey(width.data, ("svc", "g1", 1, t))
            @test haskey(link.data, ("svc", "g1", t))
        end
        @test JuMP.normalized_rhs(width[("svc", "g1", 2, 2)]) ≈ 0.5
        @test occursin("svc, g1, 1, 1", JuMP.name(blocks[("svc", "g1", 1, 1)]))
    end

    @testset "validate_pwl_breakpoints hook runs at each step" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        try
            MOCK_PWL_CURVES["g1"] = make_pwl_test_curve(; convex = true)
            @test_throws "bad start" IOM.add_pwl_cost_term!(
                RejectingSense(), container, gen, TestVariableType,
                TestDeviceFormulation)
        finally
            delete!(MOCK_PWL_CURVES, "g1")
        end
    end
end
