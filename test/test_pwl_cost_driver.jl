@testset "PWL cost driver" begin
    @testset "static curve, cost sense" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; convex = true))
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
        add_mock_pwl_cost_term!(
            MockBenefitSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; convex = false))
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
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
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

    @testset "offset data of each time step, static curve" begin
        # The curve starts at 0.2 on the system base.
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; start = 20.0), [0.0, 0.0, 0.05], [1.0, 0.0, 1.0])
        link = IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)
        @test JuMP.normalized_rhs(link["g1", 1]) ≈ 0.2
        @test iszero(JuMP.normalized_rhs(link["g1", 2]))
        @test JuMP.normalized_rhs(link["g1", 3]) ≈ 0.15
    end

    @testset "offset follows the first breakpoint of each time step, time series curve" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        bp_mat = Matrix{Vector{Float64}}(undef, 1, 2)
        bp_mat[1, 1] = [20.0, 70.0, 120.0]
        bp_mat[1, 2] = [30.0, 80.0, 130.0]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, ["g1"], fill([10.0, 20.0], 1, 2), bp_mat, 1:2)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            _make_ts_incremental_cost_curve(), zeros(2), ones(2))
        link = IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)
        @test JuMP.normalized_rhs(link["g1", 1]) ≈ 0.2
        @test JuMP.normalized_rhs(link["g1", 2]) ≈ 0.3
    end

    @testset "driver validates the start in the step loop" begin
        # The curve starts at 20 MW, which is 0.2 on the system base.
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        @test_throws "It must start at 0.0 (system base per unit, time step 1)." add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; start = 20.0), zeros(2), ones(2),
            NoOffsetPwlFormulation)

        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; start = 20.0), zeros(2), ones(2))
        link = IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)
        @test JuMP.normalized_rhs(link["g1", 1]) ≈ 0.2
        @test JuMP.normalized_rhs(link["g1", 2]) ≈ 0.2
    end

    @testset "driver validates the start of each time series step" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        bp_mat = Matrix{Vector{Float64}}(undef, 1, 2)
        bp_mat[1, 1] = [0.0, 50.0, 100.0]
        bp_mat[1, 2] = [30.0, 80.0, 130.0]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, ["g1"], fill([10.0, 20.0], 1, 2), bp_mat, 1:2)
        @test_throws "starts at 0.3. It must start at 0.0 (system base per unit, time step 2)." add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            _make_ts_incremental_cost_curve(), zeros(2), zeros(2),
            NoOffsetPwlFormulation)
    end

    @testset "driver rejects a NaN first breakpoint, with an offset row" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        @test_throws ArgumentError add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType,
            make_pwl_test_curve(; start = NaN), zeros(2), ones(2))
    end

    @testset "driver reads the hooks once per component" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 3)
        MOCK_PWL_HOOK_CALLS[:anchor_points] = 0
        MOCK_PWL_HOOK_CALLS[:offset_multipliers] = 0
        add_mock_pwl_cost_term!(
            MockCostSense(), container, gen, TestVariableType, make_pwl_test_curve())
        @test MOCK_PWL_HOOK_CALLS[:anchor_points] == 1
        @test MOCK_PWL_HOOK_CALLS[:offset_multipliers] == 1
    end

    @testset "hook defaults throw" begin
        container, _ = setup_pwl_driver_container("g1"; steps = 1)
        component = MockComponentType()
        @test IOM.get_pwl_anchor_points(container, component, TestVariableType) == [0.0]
        @test_throws "not implemented" IOM.get_pwl_anchor_points(
            container, component, IOM.PowerAboveMinimumVariable)
        @test_throws "not implemented" IOM.get_pwl_offset_multipliers(
            container, component, TestVariableType, TestDeviceFormulation)
        @test_throws "not implemented" IOM.has_pwl_offset(
            MockComponentType, TestVariableType, TestDeviceFormulation)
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
                    [0.0, 0.5, 1.0], [10.0, 20.0], 0.0, link, width, false,
                    IOM._block_cost_entries(sense, container, MockThermalGen)),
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

    @testset "driver rejects custom keys" begin
        container, gen = setup_pwl_driver_container("g1"; steps = 2)
        @test_throws ArgumentError add_mock_pwl_cost_term!(
            PrefixedSense(), container, gen, TestVariableType, make_pwl_test_curve())
        @test !IOM.has_container_key(container, PrefixedLinkConstraint, MockThermalGen)
    end
end
