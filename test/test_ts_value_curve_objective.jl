"""
Tests for CostCurve{TimeSeriesPiecewiseIncrementalCurve} objective function dispatch.
Verifies the PSY-free delta formulation path added in value_curve_cost.jl.
"""

# Formulation dispatch: multiplier and sos_status for test types
IOM.objective_function_multiplier(
    ::Type{TestVariableType},
    ::Type{TestDeviceFormulation},
) = 1.0
IOM._sos_status(::Type, ::Type{TestDeviceFormulation}) = IOM.SOSStatusVariable.NO_VARIABLE

# Keys are store-minted in production; these tests never touch a store (the delta path
# reads from pre-populated parameter containers), so fabricate typed keys directly. The
# ids are arbitrary but distinct.
_make_pwl_forecast_key(id::Int) =
    IS.TimeSeriesKey{IS.Deterministic{IS.PiecewiseStepData}}(id)
_make_scalar_forecast_key(id::Int) = IS.TimeSeriesKey{IS.Deterministic{Float64}}(id)

# Helper to create a CostCurve{TimeSeriesPiecewiseIncrementalCurve}
function _make_ts_incremental_cost_curve(;
    power_units::IS.AbstractUnitSystem = IS.NaturalUnit(),
)
    key = _make_pwl_forecast_key(1)
    ii_key = _make_scalar_forecast_key(2)
    iaz_key = _make_scalar_forecast_key(3)
    vc = IS.TimeSeriesPiecewiseIncrementalCurve(key, ii_key, iaz_key)
    return IS.CostCurve(vc, power_units)
end

# Static curve on the system base, so its breakpoints reach the rows unscaled.
function _su_offset_pwl_curve()
    return IS.CostCurve(
        IS.PiecewiseIncrementalCurve(0.0, [10.0, 50.0, 100.0], [10.0, 20.0]),
        IS.SystemBaseUnit(),
    )
end

function _offset_pwl_container()
    container = make_test_container(1:1; global_normalization_constant = 100.0)
    add_test_variable!(container, TestVariableType, MockThermalGen, "gen1", 1)
    add_test_expression!(
        container, IOM.ProductionCostExpression, MockThermalGen, ["gen1"], 1:1)
    return container
end

function _offset_link_row(container::IOM.OptimizationContainer)
    return IOM.get_constraint(container, MockCostBlockConstraint, MockThermalGen)["gen1", 1]
end

@testset "TimeSeriesValueCurve Objective Functions" begin
    @testset "TS curve type construction and is_time_series_backed" begin
        key = _make_pwl_forecast_key(1)
        ii_key = _make_scalar_forecast_key(2)
        iaz_key = _make_scalar_forecast_key(3)

        # Construct TimeSeriesPiecewiseIncrementalCurve
        ts_pic = IS.TimeSeriesPiecewiseIncrementalCurve(key, ii_key, iaz_key)
        @test IS.is_time_series_backed(ts_pic)

        # Wrap in CostCurve
        cc = IS.CostCurve(ts_pic)
        @test IS.is_time_series_backed(cc)

        # Verify the type parameter (the alias is a UnionAll now that keys carry the
        # stored time series type, so match covariantly)
        @test cc isa IS.CostCurve{<:IS.TimeSeriesPiecewiseIncrementalCurve}
    end

    @testset "is_nontrivial_curve reads the association id" begin
        placeholder = IS.CostCurve(
            IS.TimeSeriesPiecewiseIncrementalCurve(
                _make_pwl_forecast_key(0),
                _make_scalar_forecast_key(0),
                _make_scalar_forecast_key(0),
            ),
        )
        @test !IOM.is_nontrivial_curve(placeholder)
        @test IOM.is_nontrivial_curve(_make_ts_incremental_cost_curve())
    end

    @testset "Delta formulation with static parameters" begin
        time_steps = 1:3
        names = ["gen1"]
        # 3 segments: breakpoints [0, 50, 100, 150], slopes [10.0, 20.0, 30.0]
        breakpoints = [0.0, 50.0, 100.0, 150.0]
        slopes = [10.0, 20.0, 30.0]

        container = make_test_container(time_steps; global_normalization_constant = 100.0)

        # Add power variable
        for t in time_steps
            add_test_variable!(container, TestVariableType, MockThermalGen, "gen1", t)
        end

        # Add expression container
        add_test_expression!(
            container, IOM.ProductionCostExpression, MockThermalGen, names, time_steps)

        # Populate slope/breakpoint parameters
        slopes_mat = [slopes for _ in 1:length(names), _ in time_steps]
        bp_mat = [breakpoints for _ in 1:length(names), _ in time_steps]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, names, slopes_mat, bp_mat, time_steps)

        cost_fn = _make_ts_incremental_cost_curve()
        device = make_mock_thermal("gen1")

        add_mock_pwl_cost_term!(
            MockCostSense(), container, device, TestVariableType, cost_fn)

        # Verify delta variables were created (MockCostBlockVariable)
        @test IOM.has_container_key(
            container,
            MockCostBlockVariable,
            MockThermalGen,
        )

        # Verify block constraints were created
        @test IOM.has_container_key(
            container,
            MockCostBlockConstraint,
            MockThermalGen,
        )

        # Verify cost is in variant objective (time-series-backed = always variant)
        @test count_objective_terms(container; variant = true) > 0

        # With global_normalization_constant=100, NATURAL_UNITS:
        # breakpoints normalized: bp / global_normalization_constant = [0, 0.5, 1.0, 1.5]
        # slopes normalized: slope * global_normalization_constant = [1000, 2000, 3000]
        # dt = 1.0 (hourly), sign = +1.0
        # Expected coefficients for each delta var: slope_normalized * dt
        expected_slopes_normalized = slopes .* 100.0  # [1000, 2000, 3000]
        dt = 1.0

        delta_var_container = IOM.get_variable(
            container, MockCostBlockVariable, MockThermalGen)
        for t in time_steps
            for (k, expected_slope) in enumerate(expected_slopes_normalized)
                delta_var = delta_var_container[("gen1", k, t)]
                obj = IOM.get_objective_expression(container)
                variant = IOM.get_variant_terms(obj)
                coeff = JuMP.coefficient(variant, delta_var)
                @test isapprox(coeff, expected_slope * dt; atol = 1e-10)
            end
        end
    end

    @testset "Time-varying slopes across time steps" begin
        time_steps = 1:2
        names = ["gen1"]
        breakpoints = [0.0, 50.0, 100.0]

        # Different slopes per time step
        slopes_t1 = [10.0, 20.0]
        slopes_t2 = [15.0, 25.0]
        time_varying_slopes = Matrix{Vector{Float64}}(undef, 1, 2)
        time_varying_slopes[1, 1] = slopes_t1
        time_varying_slopes[1, 2] = slopes_t2

        container = make_test_container(time_steps; global_normalization_constant = 100.0)

        for t in time_steps
            add_test_variable!(container, TestVariableType, MockThermalGen, "gen1", t)
        end
        add_test_expression!(
            container, IOM.ProductionCostExpression, MockThermalGen, names, time_steps)

        bp_mat = [breakpoints for _ in 1:length(names), _ in time_steps]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, names, time_varying_slopes, bp_mat, time_steps)

        cost_fn = _make_ts_incremental_cost_curve()
        device = make_mock_thermal("gen1")

        add_mock_pwl_cost_term!(
            MockCostSense(), container, device, TestVariableType, cost_fn)

        delta_var_container = IOM.get_variable(
            container, MockCostBlockVariable, MockThermalGen)
        obj = IOM.get_objective_expression(container)
        variant = IOM.get_variant_terms(obj)

        # t=1: slopes_t1 * global_normalization_constant * dt = [1000, 2000]
        # t=2: slopes_t2 * global_normalization_constant * dt = [1500, 2500]
        for (k, s) in enumerate(slopes_t1)
            coeff = JuMP.coefficient(variant, delta_var_container[("gen1", k, 1)])
            @test isapprox(coeff, s * 100.0; atol = 1e-10)
        end
        for (k, s) in enumerate(slopes_t2)
            coeff = JuMP.coefficient(variant, delta_var_container[("gen1", k, 2)])
            @test isapprox(coeff, s * 100.0; atol = 1e-10)
        end
    end

    # POM populates parameter arrays, not IOM: this is really a test of our test utils,
    # `setup_delta_pwl_parameters!` in test_utils/objective_function_helpers.jl
    @testset "Varying tranche counts across devices" begin
        # gen1 has 3 segments, gen2 has 2. Parameter arrays are padded to max (3).
        # Padded slopes = 0, padded breakpoints = last breakpoint (zero-width tranches).
        time_steps = 1:1
        names = ["gen1", "gen2"]
        global_normalization_constant = 100.0

        slopes_mat = Matrix{Vector{Float64}}(undef, 2, 1)
        slopes_mat[1, 1] = [10.0, 20.0, 30.0]  # gen1: 3 segments
        slopes_mat[2, 1] = [5.0, 15.0]           # gen2: 2 segments

        bp_mat = Matrix{Vector{Float64}}(undef, 2, 1)
        bp_mat[1, 1] = [0.0, 50.0, 100.0, 150.0]  # gen1: 4 breakpoints
        bp_mat[2, 1] = [0.0, 40.0, 80.0]            # gen2: 3 breakpoints

        container = make_test_container(
            time_steps;
            global_normalization_constant = global_normalization_constant,
        )
        # Create variable container with both names upfront (add_test_variable!
        # creates the axis from the first name only)
        IOM.add_variable_container!(
            container, TestVariableType, MockThermalGen, names, time_steps)
        jump_model = IOM.get_jump_model(container)
        var_container = IOM.get_variable(container, TestVariableType, MockThermalGen)
        for name in names, t in time_steps
            var_container[name, t] =
                JuMP.@variable(jump_model, base_name = "TestVar_$(name)_$(t)")
        end
        add_test_expression!(
            container, IOM.ProductionCostExpression, MockThermalGen, names, time_steps)

        setup_delta_pwl_parameters!(
            container, MockThermalGen, names, slopes_mat, bp_mat, time_steps)

        cost_fn = _make_ts_incremental_cost_curve()

        # Run objective for both devices
        for name in names
            device = make_mock_thermal(name)
            add_mock_pwl_cost_term!(
                MockCostSense(), container, device, TestVariableType, cost_fn)
        end

        delta_var_container = IOM.get_variable(
            container, MockCostBlockVariable, MockThermalGen)
        obj = IOM.get_objective_expression(container)
        variant = IOM.get_variant_terms(obj)

        # gen1: 3 real segments, coefficients = slopes * global_normalization_constant
        for (k, s) in enumerate([10.0, 20.0, 30.0])
            coeff = JuMP.coefficient(variant, delta_var_container[("gen1", k, 1)])
            @test isapprox(coeff, s * global_normalization_constant; atol = 1e-10)
        end

        # gen2: 2 real segments with correct costs, 3rd segment has zero cost (padded)
        for (k, s) in enumerate([5.0, 15.0])
            coeff = JuMP.coefficient(variant, delta_var_container[("gen2", k, 1)])
            @test isapprox(coeff, s * global_normalization_constant; atol = 1e-10)
        end
        # Padded segment: slope = 0 → zero objective coefficient
        padded_coeff = JuMP.coefficient(variant, delta_var_container[("gen2", 3, 1)])
        @test isapprox(padded_coeff, 0.0; atol = 1e-10)
    end

    @testset "Resolution scaling (15-min)" begin
        time_steps = 1:2
        names = ["gen1"]
        breakpoints = [0.0, 50.0, 100.0]
        slopes = [10.0, 20.0]

        container = make_test_container(
            time_steps; global_normalization_constant = 100.0,
            resolution = Dates.Minute(15))

        for t in time_steps
            add_test_variable!(container, TestVariableType, MockThermalGen, "gen1", t)
        end
        add_test_expression!(
            container, IOM.ProductionCostExpression, MockThermalGen, names, time_steps)

        slopes_mat = [slopes for _ in 1:length(names), _ in time_steps]
        bp_mat = [breakpoints for _ in 1:length(names), _ in time_steps]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, names, slopes_mat, bp_mat, time_steps)

        cost_fn = _make_ts_incremental_cost_curve()
        device = make_mock_thermal("gen1")

        add_mock_pwl_cost_term!(
            MockCostSense(), container, device, TestVariableType, cost_fn)

        # dt = 15min / 60min = 0.25
        dt = 0.25
        delta_var_container = IOM.get_variable(
            container, MockCostBlockVariable, MockThermalGen)
        obj = IOM.get_objective_expression(container)
        variant = IOM.get_variant_terms(obj)

        for t in time_steps
            for (k, s) in enumerate(slopes)
                coeff = JuMP.coefficient(variant, delta_var_container[("gen1", k, t)])
                @test isapprox(coeff, s * 100.0 * dt; atol = 1e-10)
            end
        end
    end

    @testset "Benefit sense" begin
        time_steps = 1:2
        names = ["gen1"]
        breakpoints = [0.0, 50.0, 100.0]
        slopes = [10.0, 20.0]

        container = make_test_container(time_steps; global_normalization_constant = 100.0)

        for t in time_steps
            add_test_variable!(container, TestVariableType, MockThermalGen, "gen1", t)
        end
        add_test_expression!(
            container, IOM.ProductionCostExpression, MockThermalGen, names, time_steps)

        slopes_mat = [slopes for _ in 1:length(names), _ in time_steps]
        bp_mat = [breakpoints for _ in 1:length(names), _ in time_steps]
        setup_delta_pwl_parameters!(
            container, MockThermalGen, names, slopes_mat, bp_mat, time_steps;
            sense = MockBenefitSense())

        cost_fn = _make_ts_incremental_cost_curve()
        device = make_mock_thermal("gen1")

        add_mock_pwl_cost_term!(
            MockBenefitSense(), container, device, TestVariableType, cost_fn)

        # Verify decremental variable and constraint types used
        @test IOM.has_container_key(
            container,
            MockBenefitBlockVariable,
            MockThermalGen,
        )
        @test IOM.has_container_key(
            container,
            MockBenefitBlockConstraint,
            MockThermalGen,
        )

        # Verify negative sign: OBJECTIVE_FUNCTION_NEGATIVE = -1.0
        dt = 1.0
        delta_var_container = IOM.get_variable(
            container, MockBenefitBlockVariable, MockThermalGen)
        obj = IOM.get_objective_expression(container)
        variant = IOM.get_variant_terms(obj)

        for t in time_steps
            for (k, s) in enumerate(slopes)
                coeff = JuMP.coefficient(variant, delta_var_container[("gen1", k, t)])
                expected = s * 100.0 * dt * IOM.OBJECTIVE_FUNCTION_NEGATIVE
                @test isapprox(coeff, expected; atol = 1e-10)
            end
        end
    end

    @testset "Unit system conversion" begin
        # Use system_base_power=100, device_base_power=50 to make conversions visible.
        # Input data (slopes and breakpoints) is in the given unit system.
        # Expected output is always in system per-unit.
        #
        # NATURAL_UNITS: breakpoints in MW, slopes in $/MW
        #   bp_pu = bp / system_base   slopes_pu = slopes * system_base
        # DEVICE_BASE: breakpoints in device p.u., slopes in $/device_p.u.
        #   ratio = device_base / system_base = 0.5
        #   bp_pu = bp * ratio          slopes_pu = slopes / ratio
        # SYSTEM_BASE: already in system p.u.
        #   bp_pu = bp                  slopes_pu = slopes

        system_base = 100.0
        device_base = 50.0
        time_steps = 1:1
        names = ["gen1"]
        raw_slopes = [10.0, 20.0]
        raw_breakpoints = [0.0, 50.0, 100.0]

        for (unit_system, expected_slope_factor, expected_bp_factor) in [
            (IS.NaturalUnit(), system_base, 1.0 / system_base),
            (
                IS.ComponentBaseUnit(),
                1.0 / (device_base / system_base),
                device_base / system_base,
            ),
            (IS.SystemBaseUnit(), 1.0, 1.0),
        ]
            @testset "$unit_system" begin
                container = make_test_container(
                    time_steps;
                    global_normalization_constant = system_base,
                )
                for t in time_steps
                    add_test_variable!(
                        container, TestVariableType, MockThermalGen, "gen1", t)
                end
                add_test_expression!(
                    container, IOM.ProductionCostExpression, MockThermalGen,
                    names, time_steps)

                slopes_mat = [raw_slopes for _ in 1:1, _ in time_steps]
                bp_mat = [raw_breakpoints for _ in 1:1, _ in time_steps]
                setup_delta_pwl_parameters!(
                    container, MockThermalGen, names, slopes_mat, bp_mat, time_steps)

                cost_fn = _make_ts_incremental_cost_curve(; power_units = unit_system)
                device = make_mock_thermal("gen1"; base_power = device_base)

                add_mock_pwl_cost_term!(
                    MockCostSense(), container, device, TestVariableType, cost_fn)

                # Check objective coefficients reflect the converted slopes
                dt = 1.0
                delta_var_container = IOM.get_variable(
                    container,
                    MockCostBlockVariable, MockThermalGen)
                obj = IOM.get_objective_expression(container)
                variant = IOM.get_variant_terms(obj)

                for (k, s) in enumerate(raw_slopes)
                    coeff = JuMP.coefficient(
                        variant, delta_var_container[("gen1", k, 1)])
                    expected = s * expected_slope_factor * dt
                    @test isapprox(coeff, expected; atol = 1e-10)
                end
            end
        end
    end

    @testset "add_pwl_cost_term! with a number multiplier" begin
        # The curve starts at 10, so the offset of the row is 10 * multiplier.
        for multiplier in (0.0, 1.0)
            container = _offset_pwl_container()
            add_mock_pwl_cost_term!(
                MockCostSense(), container, make_mock_thermal("gen1"), TestVariableType,
                _su_offset_pwl_curve(), [0.0], [multiplier])
            row = _offset_link_row(container)
            @test JuMP.normalized_rhs(row) == 10.0 * multiplier

            IOM.update_pwl_offset!(row, 30.0, 0.0, multiplier)
            @test JuMP.normalized_rhs(row) == 30.0 * multiplier
        end
    end

    @testset "add_pwl_cost_term! with a JuMP variable multiplier" begin
        container = _offset_pwl_container()
        on_var = JuMP.@variable(
            IOM.get_jump_model(container), base_name = "On_gen1_1", binary = true)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, make_mock_thermal("gen1"), TestVariableType,
            _su_offset_pwl_curve(), [0.0], [on_var])
        row = _offset_link_row(container)
        @test JuMP.normalized_coefficient(row, on_var) == -10.0
        @test iszero(JuMP.normalized_rhs(row))

        IOM.update_pwl_offset!(row, 30.0, 0.0, on_var)
        @test JuMP.normalized_coefficient(row, on_var) == -30.0
        @test iszero(JuMP.normalized_rhs(row))
    end

    @testset "add_pwl_cost_term! measures the first breakpoint from the anchor point" begin
        # The priced variable holds the power above 20: p̂ = p - 20·on. The row is
        # p̂ - Σδ - (P_0 - 20)·on == 0.
        container = _offset_pwl_container()
        on_var = JuMP.@variable(
            IOM.get_jump_model(container), base_name = "On_gen1_1", binary = true)
        add_mock_pwl_cost_term!(
            MockCostSense(), container, make_mock_thermal("gen1"), TestVariableType,
            _su_offset_pwl_curve(), [20.0], [on_var])
        row = _offset_link_row(container)
        @test JuMP.normalized_coefficient(row, on_var) == 10.0
        @test iszero(JuMP.normalized_rhs(row))

        IOM.update_pwl_offset!(row, 30.0, 20.0, on_var)
        @test JuMP.normalized_coefficient(row, on_var) == -10.0
    end
end
