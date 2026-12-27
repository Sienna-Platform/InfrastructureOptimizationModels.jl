"""
Unit tests for JuMP utility functions in jump_utils.jl.
Tests array conversions, DataFrame creation, and JuMP model utilities.
Written entirely by Claude Code, so fairly surface-level, but serves its purpose of 
confirming that the code runs without errors.
"""
# Mock types for testing
struct MockVariableType <: IOM.VariableType end

@testset "JuMP Utilities" begin
    @testset "add_jump_parameter" begin
        model = JuMP.Model()
        param = IOM.add_jump_parameter(model, 42.0)
        @test JuMP.is_fixed(param)
        @test JuMP.fix_value(param) == 42.0

        # Test with different values
        param2 = IOM.add_jump_parameter(model, -3.14)
        @test JuMP.fix_value(param2) == -3.14

        param3 = IOM.add_jump_parameter(model, 0.0)
        @test JuMP.fix_value(param3) == 0.0
    end

    @testset "jump_value" begin
        model = JuMP.Model()

        # Test fixed variable
        @variable(model, x)
        JuMP.fix(x, 5.0; force = true)
        @test IOM.jump_value(x) == 5.0

        # Test literal passthrough
        @test IOM.jump_value(3.14) == 3.14
        @test IOM.jump_value(42) == 42

        # Test unfixed variable without solution returns NaN
        @variable(model, y)
        @test isnan(IOM.jump_value(y))
    end

    @testset "jump_fixed_value" begin
        model = JuMP.Model()

        # Test number passthrough
        @test IOM.jump_fixed_value(5.0) == 5.0
        @test IOM.jump_fixed_value(42) == 42

        # Test fixed variable
        @variable(model, x)
        JuMP.fix(x, 3.0; force = true)
        @test IOM.jump_fixed_value(x) == 3.0

        # Test affine expression with fixed variables
        @variable(model, y)
        JuMP.fix(y, 2.0; force = true)
        expr = 2.0 * x + 3.0 * y + 1.0
        @test IOM.jump_fixed_value(expr) == 2.0 * 3.0 + 3.0 * 2.0 + 1.0  # = 13.0
    end

    @testset "fix_parameter_value" begin
        model = JuMP.Model()
        @variable(model, x)
        JuMP.fix(x, 1.0; force = true)

        IOM.fix_parameter_value(x, 99.0)
        @test JuMP.fix_value(x) == 99.0
    end

    @testset "to_matrix - Vector" begin
        vec = [1.0, 2.0, 3.0]
        mat = IOM.to_matrix(vec)
        @test size(mat) == (3, 1)
        @test mat[:, 1] == vec
    end

    @testset "to_matrix - Matrix passthrough" begin
        mat_in = [1.0 2.0; 3.0 4.0]
        mat_out = IOM.to_matrix(mat_in)
        @test mat_out === mat_in
    end

    @testset "to_matrix - DenseAxisArray 1D" begin
        data = DenseAxisArray([1.0, 2.0, 3.0], ["a", "b", "c"])
        mat = IOM.to_matrix(data)
        @test size(mat) == (3, 1)
        @test mat[:, 1] == [1.0, 2.0, 3.0]
    end

    @testset "to_matrix - DenseAxisArray 2D" begin
        data = DenseAxisArray(
            [1.0 2.0 3.0; 4.0 5.0 6.0],
            ["a", "b"],
            1:3,
        )
        mat = IOM.to_matrix(data)
        # permutedims transposes the data
        @test size(mat) == (3, 2)
        @test mat[1, :] == [1.0, 4.0]
        @test mat[2, :] == [2.0, 5.0]
    end

    @testset "to_matrix - SparseAxisArray" begin
        contents = Dict(
            ("gen1", 1) => 1.0,
            ("gen1", 2) => 2.0,
            ("gen2", 1) => 3.0,
            ("gen2", 2) => 4.0,
        )
        sparse = SparseAxisArray(contents)
        mat = IOM.to_matrix(sparse)
        @test size(mat) == (2, 2)
    end

    @testset "to_dataframe - SparseAxisArray mixed-type column labels" begin
        # Regression: matrix columns were ordered by raw tuple while labels were ordered
        # by encoded string. For mixed-type tuples these diverge — `("a",2) < ("a",10)`
        # as tuples but `"a__10" < "a__2"` lexically — silently mislabeling exports.
        key = IOM.ConstraintKey(TestConstraintType, IS.TestComponent)
        contents = Dict(
            ("a", 2, 1) => 10.0,
            ("a", 10, 1) => 20.0,
        )
        sparse = SparseAxisArray(contents)
        df = IOM.to_dataframe(sparse, key)
        # Each value must sit under the label encoding its own key.
        @test df[1, "a__2"] == 10.0
        @test df[1, "a__10"] == 20.0
    end

    @testset "to_dataframe - SparseAxisArray non-contiguous time keys" begin
        # Time keys {2, 4}: each value stays on the row of its own step, and the steps
        # without entries read NaN.
        key = IOM.ConstraintKey(TestConstraintType, IS.TestComponent)
        contents = Dict(
            ("g", 2) => 1.0,
            ("g", 4) => 2.0,
        )
        sparse = SparseAxisArray(contents)
        df = IOM.to_dataframe(sparse, key)
        @test size(df) == (4, 1)
        @test isequal(df[!, "g"], [NaN, 1.0, NaN, 2.0])
    end

    @testset "_to_dense_output - SparseAxisArray keeps a row for each step" begin
        contents = Dict(
            ("a", 1) => 1.0,
            ("b", 1) => 2.0,
            ("a", 3) => 3.0,
            ("b", 3) => 4.0,
        )
        dense = IOM._to_dense_output(SparseAxisArray(contents), 1:4)
        @test axes(dense) == (["a", "b"], 1:4)
        @test isequal(dense["a", :].data, [1.0, NaN, 3.0, NaN])
        @test isequal(dense["b", :].data, [2.0, NaN, 4.0, NaN])
    end

    @testset "_to_dense_output - SparseAxisArray columns follow the allocated labels" begin
        # As tuples ("a", 2) < ("a", 10), but as encoded labels "a__10" < "a__2".
        sparse = SparseAxisArray(Dict(("a", 2, 1) => 2.0, ("a", 10, 1) => 10.0))
        dense = IOM._to_dense_output(sparse, 1:1)
        @test axes(dense, 1) == only(IOM.get_column_names_from_axis_array(sparse))
        @test dense["a__2", 1] == 2.0
        @test dense["a__10", 1] == 10.0
    end

    @testset "_to_dense_output - SparseAxisArray with no entries" begin
        dense =
            IOM._to_dense_output(SparseAxisArray(Dict{Tuple{String, Int}, Float64}()), 1:1)
        @test axes(dense) == (String[], 1:1)
    end

    @testset "_to_dense_output - rejects keys that share a column label" begin
        # ("a__b", "c") and ("a", "b__c") both encode to "a__b__c".
        colliding = SparseAxisArray(
            Dict(("a__b", "c", 1) => 1.0, ("a", "b__c", 1) => 2.0),
        )
        @test_throws ArgumentError IOM._to_dense_output(colliding, 1:1)
        # One key at several time steps is one column, not a collision.
        repeated = SparseAxisArray(Dict(("a", "b", 1) => 1.0, ("a", "b", 2) => 2.0))
        @test axes(IOM._to_dense_output(repeated, 1:2)) == (["a__b"], 1:2)
    end

    @testset "_to_dense_output - rejects a key whose last element is not a time step" begin
        # Keyed (name, t, stage): the stage sits where the time step belongs.
        misordered = SparseAxisArray(Dict(("a", 1, 2) => 1.0))
        @test_throws ArgumentError IOM._to_dense_output(misordered, 1:1)
    end

    @testset "_to_dense_output - DenseAxisArray passes through" begin
        dense = DenseAxisArray([1.0 2.0; 3.0 4.0], ["a", "b"], 1:2)
        @test IOM._to_dense_output(dense, 1:2) === dense
    end

    @testset "get_column_names_from_axis_array - 1D String axis" begin
        data = DenseAxisArray([1.0, 2.0], ["gen1", "gen2"])
        cols = IOM.get_column_names_from_axis_array(data)
        @test cols == (["gen1", "gen2"],)
    end

    @testset "get_column_names_from_axis_array - 1D Int axis" begin
        data = DenseAxisArray([1.0, 2.0, 3.0], 1:3)
        cols = IOM.get_column_names_from_axis_array(data)
        @test cols == (["1", "2", "3"],)
    end

    @testset "get_column_names_from_axis_array - 2D" begin
        data = DenseAxisArray(
            [1.0 2.0; 3.0 4.0],
            ["gen1", "gen2"],
            1:2,
        )
        cols = IOM.get_column_names_from_axis_array(data)
        @test cols == (["gen1", "gen2"],)
    end

    @testset "encode_tuple_to_column" begin
        @test IOM.encode_tuple_to_column(("a", "b")) == "a__b"
        @test IOM.encode_tuple_to_column(("gen1", "area1")) == "gen1__area1"
        @test IOM.encode_tuple_to_column(("name", 42)) == "name__42"
    end

    @testset "container_spec" begin
        # Test Float64 container (should be NaN-filled)
        cont = IOM.container_spec(Float64, ["a", "b"], 1:3)
        @test size(cont) == (2, 3)
        @test all(isnan.(cont.data))

        # Test other type container
        cont2 = IOM.container_spec(Int, ["x", "y"], 1:2)
        @test size(cont2) == (2, 2)
    end

    @testset "sparse_container_spec - empty, type-inferred from axes" begin
        sparse = IOM.sparse_container_spec(Float64, ["a", "b"], 1:2)
        @test isempty(sparse.data)
        @test keytype(sparse.data) == Tuple{String, Int}
        @test valtype(sparse.data) == Float64
        # No prefill: keys appear only once assigned.
        sparse["a", 1] = 5.0
        @test sparse["a", 1] == 5.0
        @test length(sparse.data) == 1
    end

    @testset "remove_undef!" begin
        # Note: For Float64 arrays, isassigned() always returns true (even for garbage values).
        # The remove_undef! function is designed for arrays of reference types (e.g., JuMP.AffExpr)
        # where elements can actually be unassigned.
        #
        # This test verifies the function doesn't fail on Float64 arrays and preserves set values.
        data = DenseAxisArray{Float64}(undef, ["a", "b"], 1:2)
        data["a", 1] = 1.0
        data["a", 2] = 2.0
        data["b", 1] = 3.0
        data["b", 2] = 4.0

        IOM.remove_undef!(data)
        # Values should be preserved
        @test data["a", 1] == 1.0
        @test data["a", 2] == 2.0
        @test data["b", 1] == 3.0
        @test data["b", 2] == 4.0
    end

    @testset "remove_undef! - SparseAxisArray passthrough" begin
        contents = Dict(("a", 1) => 1.0)
        sparse = SparseAxisArray(contents)
        output = IOM.remove_undef!(sparse)
        @test output === sparse
    end

    @testset "supports_milp" begin
        # Create a model with a solver that supports MILP
        model = JuMP.Model()
        # Without optimizer, this should still work (returns based on backend)
        output = IOM.supports_milp(model)
        @test isa(output, Bool)
    end

    @testset "to_dataframe - DenseAxisArray 2D" begin
        data = DenseAxisArray(
            [1.0 2.0 3.0; 4.0 5.0 6.0],
            ["gen1", "gen2"],
            1:3,
        )
        df = IOM.to_dataframe(data)
        @test isa(df, DataFrame)
        @test size(df) == (3, 2)
        @test names(df) == ["gen1", "gen2"]
    end

    @testset "to_outputs_dataframe - 2D LONG format with timestamps" begin
        data = DenseAxisArray(
            [1.0 2.0; 3.0 4.0],
            ["gen1", "gen2"],
            1:2,
        )
        timestamps = [DateTime(2024, 1, 1, 0), DateTime(2024, 1, 1, 1)]
        df = IOM.to_outputs_dataframe(data, timestamps, Val(IOM.TableFormat.LONG))
        @test isa(df, DataFrame)
        @test :DateTime in propertynames(df)
        @test :name in propertynames(df)
        @test :value in propertynames(df)
        @test nrow(df) == 4
    end

    @testset "to_outputs_dataframe - 2D LONG format without timestamps" begin
        data = DenseAxisArray(
            [1.0 2.0; 3.0 4.0],
            ["gen1", "gen2"],
            1:2,
        )
        df = IOM.to_outputs_dataframe(data, nothing, Val(IOM.TableFormat.LONG))
        @test isa(df, DataFrame)
        @test :time_index in propertynames(df)
        @test :name in propertynames(df)
        @test :value in propertynames(df)
    end

    @testset "to_outputs_dataframe - 2D WIDE format with timestamps" begin
        data = DenseAxisArray(
            [1.0 2.0; 3.0 4.0],
            ["gen1", "gen2"],
            1:2,
        )
        timestamps = [DateTime(2024, 1, 1, 0), DateTime(2024, 1, 1, 1)]
        df = IOM.to_outputs_dataframe(data, timestamps, Val(IOM.TableFormat.WIDE))
        @test isa(df, DataFrame)
        @test :DateTime in propertynames(df)
        @test Symbol("gen1") in propertynames(df)
        @test Symbol("gen2") in propertynames(df)
        @test nrow(df) == 2
    end

    @testset "to_outputs_dataframe - 3D LONG format" begin
        data = DenseAxisArray(
            zeros(2, 2, 3),
            ["gen1", "gen2"],
            ["area1", "area2"],
            1:3,
        )
        data["gen1", "area1", 1] = 1.0
        data["gen2", "area2", 2] = 2.0

        timestamps = [DateTime(2024, 1, 1, i) for i in 0:2]
        df = IOM.to_outputs_dataframe(data, timestamps, Val(IOM.TableFormat.LONG))
        @test isa(df, DataFrame)
        @test :DateTime in propertynames(df)
        @test :name in propertynames(df)
        @test :name2 in propertynames(df)
        @test :value in propertynames(df)
        @test nrow(df) == 12  # 2 * 2 * 3
    end

    @testset "to_outputs_dataframe - 3D LONG format (String, Int, Int)" begin
        # Integer second axis — the DecisionModelStore (Vector{String}, UnitRange,
        # UnitRange) case that previously hit a MethodError with timestamps.
        data = DenseAxisArray(
            zeros(2, 2, 3),
            ["gen1", "gen2"],
            1:2,
            1:3,
        )
        data["gen1", 1, 1] = 1.0
        data["gen2", 2, 2] = 2.0

        timestamps = [DateTime(2024, 1, 1, i) for i in 0:2]
        df = IOM.to_outputs_dataframe(data, timestamps, Val(IOM.TableFormat.LONG))
        @test isa(df, DataFrame)
        @test :DateTime in propertynames(df)
        @test :name in propertynames(df)
        @test :name2 in propertynames(df)
        @test eltype(df.name2) == Int
        @test :value in propertynames(df)
        @test nrow(df) == 12  # 2 * 2 * 3
        @test sum(df.value) == 3.0
    end

    @testset "to_outputs_dataframe - 1D LONG (Task 2.2)" begin
        data = DenseAxisArray([10.0, 20.0, 30.0], ["g1", "g2", "g3"])
        # Without timestamps: one row per component, time_index column all 1.
        df = IOM.to_outputs_dataframe(data, nothing, Val(IOM.TableFormat.LONG))
        @test nrow(df) == 3
        @test :time_index in propertynames(df)
        @test df.value == [10.0, 20.0, 30.0]
        # With a single timestamp: DateTime column filled, multi-name no longer errors.
        ts = [DateTime(2024, 1, 1)]
        df2 = IOM.to_outputs_dataframe(data, ts, Val(IOM.TableFormat.LONG))
        @test nrow(df2) == 3
        @test all(df2.DateTime .== DateTime(2024, 1, 1))
        @test df2.name == ["g1", "g2", "g3"]
    end

    @testset "to_outputs_dataframe - 1D time-only LONG" begin
        # Time-only (1-D integer-indexed) array, e.g. ReserveRequirementSlack.
        data = DenseAxisArray([10.0, 20.0, 30.0], 1:3)
        # Without timestamps: time_index column carries the integer axis.
        df = IOM.to_outputs_dataframe(data, nothing, Val(IOM.TableFormat.LONG))
        @test nrow(df) == 3
        @test :time_index in propertynames(df)
        @test df.time_index == [1, 2, 3]
        @test df.name == fill("Result", 3)
        @test df.value == [10.0, 20.0, 30.0]
        # With timestamps: DateTime column filled, constant name placeholder.
        ts = [DateTime(2024, 1, 1, h) for h in 0:2]
        df2 = IOM.to_outputs_dataframe(data, ts, Val(IOM.TableFormat.LONG))
        @test nrow(df2) == 3
        @test df2.DateTime == ts
        @test df2.name == fill("Result", 3)
        @test df2.value == [10.0, 20.0, 30.0]
        # Mismatched timestamp length must error.
        @test_throws ErrorException IOM.to_outputs_dataframe(
            data,
            [DateTime(2024, 1, 1)],
            Val(IOM.TableFormat.LONG),
        )
    end

    @testset "to_outputs_dataframe - 2D LONG offset time axis (Task 2.2)" begin
        # Time axis 0:1 (not 1-based) must index timestamps positionally, not by value.
        data = DenseAxisArray([1.0 2.0; 3.0 4.0], ["g1", "g2"], 0:1)
        ts = [DateTime(2024, 1, 1, 0), DateTime(2024, 1, 1, 1)]
        df = IOM.to_outputs_dataframe(data, ts, Val(IOM.TableFormat.LONG))
        @test nrow(df) == 4
        @test sort(unique(df.DateTime)) == ts
    end

    @testset "find_timestamp_index (Task 2.18)" begin
        dates = [DateTime(2024, 1, 1, h) for h in 0:3]
        @test IOM.find_timestamp_index(dates, DateTime(2024, 1, 1, 0)) == 1
        @test IOM.find_timestamp_index(dates, DateTime(2024, 1, 1, 2)) == 3
        @test IOM.find_timestamp_index(dates, DateTime(2024, 1, 1, 3)) == 4
        # Off-grid timestamp (30 min past) must error, not silently floor.
        @test_throws ErrorException IOM.find_timestamp_index(
            dates,
            DateTime(2024, 1, 1, 1, 30),
        )
        # Length-1 vector with a non-matching date must error, not BoundsError.
        @test_throws ErrorException IOM.find_timestamp_index(
            [DateTime(2024, 1, 1)],
            DateTime(2024, 1, 2),
        )
    end
end

@testset "round_to_zero_or_one! snaps and drops coefficients" begin
    m = JuMP.Model()
    JuMP.@variable(m, x[1:6])
    expr = JuMP.AffExpr(3.5)
    for (v, c) in zip(x, [1e-12, 1 + 5e-10, -(1 + 5e-10), 0.25, -1e-12, NaN])
        JuMP.add_to_expression!(expr, c, v)
    end
    IOM.round_to_zero_or_one!(expr)
    @test !haskey(expr.terms, x[1])
    @test !haskey(expr.terms, x[5])
    @test expr.terms[x[2]] === 1.0
    @test expr.terms[x[3]] === -1.0
    @test expr.terms[x[4]] === 0.25
    @test isnan(expr.terms[x[6]])
    @test length(expr.terms) == 4
    @test JuMP.constant(expr) == 3.5
end

@testset "add_bound_constraint! gives the row of @constraint" begin
    UB = JuMP.MOI.LessThan{Float64}
    LB = JuMP.MOI.GreaterThan{Float64}
    # `repr` shows the order of the terms and the sign of zero.
    row(r) = repr((
        JuMP.MOI.get(JuMP.backend(r.model), JuMP.MOI.ConstraintFunction(), JuMP.index(r)),
        JuMP.MOI.get(JuMP.backend(r.model), JuMP.MOI.ConstraintSet(), JuMP.index(r)),
    ))
    for model in (JuMP.Model(), JuMP.direct_model(HiGHS.Optimizer()))
        x = JuMP.@variable(model, [1:4])
        s = JuMP.@variable(model)
        p = JuMP.@variable(model)
        expr = 2.0 * x[3] - x[1] + 0.0 * x[2] + 1.5
        original = copy(expr)

        # number bound
        r = IOM.add_bound_constraint!(model, expr, UB, 4.0)
        @test row(r) == row(JuMP.@constraint(model, expr <= 4.0))
        @test JuMP.normalized_rhs(r) == 2.5
        r_lb = IOM.add_bound_constraint!(model, expr, LB, -4)
        @test row(r_lb) == row(JuMP.@constraint(model, expr >= -4))
        # slack term
        r_slack = IOM.add_bound_constraint!(model, expr, UB, 4.0, s => -1.0)
        @test row(r_slack) == row(JuMP.@constraint(model, expr - s <= 4.0))
        # bound with variables
        bound = 3.0 * p
        r_param = IOM.add_bound_constraint!(model, expr, LB, -bound, s => 1.0)
        @test row(r_param) == row(JuMP.@constraint(model, expr + s >= -bound))
        # a variable
        r_var = IOM.add_bound_constraint!(model, x[4], UB, 1.0)
        @test row(r_var) == row(JuMP.@constraint(model, x[4] <= 1.0))
        r_var_slack = IOM.add_bound_constraint!(model, x[4], UB, bound, s => -1.0)
        @test row(r_var_slack) == row(JuMP.@constraint(model, x[4] - s <= bound))
        # infinite bound
        r_inf = IOM.add_bound_constraint!(model, expr, UB, Inf)
        @test JuMP.normalized_rhs(r_inf) == Inf
        @test_throws ErrorException IOM.add_bound_constraint!(model, expr, UB, NaN)

        # one row and the expression do not change with a change of the other
        @test isequal(expr, original)
        JuMP.set_normalized_coefficient(r, x[1], 9.0)
        @test JuMP.normalized_coefficient(r_lb, x[1]) == -1.0
        @test isequal(expr, original)
        JuMP.add_to_expression!(expr, 5.0, x[4])
        @test iszero(JuMP.normalized_coefficient(r_lb, x[4]))
    end

    model = JuMP.Model(HiGHS.Optimizer)
    x = JuMP.@variable(model)
    JuMP.set_silent(model)
    JuMP.optimize!(model)
    IOM.add_bound_constraint!(model, 1.0 * x, UB, 1.0)
    @test model.is_model_dirty
    other = JuMP.@variable(JuMP.Model())
    @test_throws JuMP.VariableNotOwned IOM.add_bound_constraint!(
        model,
        1.0 * other,
        UB,
        1.0,
    )
end

@testset "The model export leaves out the rows with an infinite limit" begin
    function make_model(; unbounded_rows)
        m = JuMP.Model()
        JuMP.@variable(m, 0.0 <= x <= 4.0)
        JuMP.@constraint(m, x <= 3.0)
        if unbounded_rows
            JuMP.@constraint(m, 1.0 * x in MOI.LessThan(Inf))
            JuMP.@constraint(m, 2.0 * x in MOI.GreaterThan(-Inf))
            JuMP.@constraint(m, x^2 in MOI.LessThan(Inf))
        end
        JuMP.@objective(m, Max, x)
        return m
    end
    num_rows(model) =
        JuMP.num_constraints(model; count_variable_in_set_constraints = false)

    model = make_model(; unbounded_rows = true)
    mktempdir() do dir
        for (write_model, file) in (
            (IOM.serialize_jump_optimization_model, "model.mof.json"),
            (IOM.write_lp_file, "model.lp"),
        )
            path = joinpath(dir, file)
            write_model(model, path)
            read_back = JuMP.read_from_file(path)
            @test num_rows(read_back) == 1
            JuMP.set_optimizer(read_back, HiGHS.Optimizer)
            JuMP.set_silent(read_back)
            JuMP.optimize!(read_back)
            @test JuMP.objective_value(read_back) == 3.0

            # Without such rows the file is the same as a plain MOI export.
            bounded = make_model(; unbounded_rows = false)
            write_model(bounded, path)
            plain = joinpath(dir, "plain_" * file)
            JuMP.write_to_file(bounded, plain)
            @test read(path, String) == read(plain, String)
        end
    end
    @test num_rows(model) == 4

    # A limit that is infinite on the wrong side makes the model infeasible: it stays.
    infeasible = JuMP.Model()
    JuMP.@variable(infeasible, y)
    JuMP.@constraint(infeasible, 1.0 * y in MOI.LessThan(-Inf))
    dest =
        IOM._copy_jump_model_for_export(infeasible, IOM.OptimizationModelExportFormat.MOF)
    @test MOI.get(
        dest,
        MOI.NumberOfConstraints{
            MOI.ScalarAffineFunction{Float64},
            MOI.LessThan{Float64},
        }(),
    ) == 1
end
