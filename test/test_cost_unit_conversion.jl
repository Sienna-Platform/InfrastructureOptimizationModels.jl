"""
Unit tests for the cost-coefficient base conversions in src/utils/component_utils.jl.
The helpers take the units scaling multiplier `m`: the system-base power expressed in the
units of the curve. With system base 100 MVA and component base 20 MVA, `m` is 1.0 (SU),
5.0 (CU) and 100.0 (NU).
"""

@testset "per-system-unit helpers take the multiplier" begin
    @testset "proportional term scales with m" begin
        @test IOM.get_proportional_cost_per_system_unit(3.0, 1.0) == 3.0
        # \$/MW -> \$/(system pu MW): one system pu is 100 MW
        @test IOM.get_proportional_cost_per_system_unit(3.0, 100.0) == 300.0
        # \$/(component pu MW) -> \$/(system pu MW): one system pu is five component pu
        @test IOM.get_proportional_cost_per_system_unit(3.0, 5.0) == 15.0
    end

    @testset "quadratic term scales with m squared" begin
        @test IOM.get_quadratic_cost_per_system_unit(2.0, 1.0) == 2.0
        @test IOM.get_quadratic_cost_per_system_unit(2.0, 100.0) == 2.0e4
        @test IOM.get_quadratic_cost_per_system_unit(2.0, 5.0) == 50.0
    end

    @testset "point curve rescales x only" begin
        curve = IS.PiecewiseLinearData([(x = 0.0, y = 0.0), (x = 20.0, y = 100.0)])
        natural = IOM.get_piecewise_pointcurve_per_system_unit(curve, 100.0)
        @test IS.get_x_coords(natural) == [0.0, 0.2]
        @test IS.get_y_coords(natural) == [0.0, 100.0]
        device = IOM.get_piecewise_pointcurve_per_system_unit(curve, 5.0)
        @test IS.get_x_coords(device) == [0.0, 4.0]
        system = IOM.get_piecewise_pointcurve_per_system_unit(curve, 1.0)
        @test IS.get_x_coords(system) == IS.get_x_coords(curve)
        @test IS.get_y_coords(system) == IS.get_y_coords(curve)
    end

    @testset "step curve rescales x down and y up" begin
        curve = IS.PiecewiseStepData([0.0, 20.0], [5.0])
        natural = IOM.get_piecewise_curve_per_system_unit(curve, 100.0)
        @test IS.get_x_coords(natural) == [0.0, 0.2]
        @test IS.get_y_coords(natural) == [500.0]
        device = IOM.get_piecewise_curve_per_system_unit(curve, 5.0)
        @test IS.get_x_coords(device) == [0.0, 4.0]
        @test IS.get_y_coords(device) == [25.0]
        system = IOM.get_piecewise_curve_per_system_unit(curve, 1.0)
        @test IS.get_x_coords(system) == [0.0, 20.0]
        @test IS.get_y_coords(system) == [5.0]
    end

    @testset "coordinate vectors rescale x down and y up" begin
        x, y = IOM.get_piecewise_curve_per_system_unit([0.0, 20.0], [5.0], 100.0)
        @test x == [0.0, 0.2]
        @test y == [500.0]
    end
end
