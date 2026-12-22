import JSON

abstract type AbstractPerSolveProblem <: IOM.AbstractOptimizationProblem end
struct PerSolveProblem <: AbstractPerSolveProblem end
struct PerSolveAttachProblem <: AbstractPerSolveProblem end

struct PerSolveTemplate <: IOM.AbstractProblemTemplate end
struct PerSolveContext <: IOM.AbstractSolveContext end
IOM.finalize_template!(::PerSolveTemplate, args...) = nothing
IOM.get_network_model(::PerSolveTemplate) = nothing

IOM.prepare_time_series!(::Type{<:AbstractPerSolveProblem}, ::MockSystem, ::IOM.Settings) =
    IS.SingleTimeSeries
IOM.validate_time_series!(::IOM.DecisionModel{<:AbstractPerSolveProblem}) = nothing
IOM.validate_time_series!(::IOM.EmulationModel{<:AbstractPerSolveProblem}) = nothing

_ps_noop_check(::Dict{String, Any}) = nothing
IOM.output_document_check(::IOM.DecisionModel{<:AbstractPerSolveProblem}) = _ps_noop_check
IOM.output_document_check(::IOM.EmulationModel{<:AbstractPerSolveProblem}) = _ps_noop_check

const _PS_PRODUCER = IS.ProducerInfo("Test", "0.0.0", string(VERSION))
const _PS_START = DateTime(2024, 1, 1)

struct PerSolveVariable <: IOM.VariableType end
struct PerSolveTotalVariable <: IOM.VariableType end
struct PerSolveTrancheVariable <: IOM.VariableType end
struct PerSolveStageVariable <: IOM.VariableType end
struct PerSolveSparseVariable <: IOM.VariableType end
struct PerSolveEmptyVariable <: IOM.VariableType end
struct PerSolveSharedVariable <: IOM.VariableType end
struct PerSolveFactorVariable <: IOM.VariableType end
struct PerSolveStateOnlyVariable <: IOM.VariableType end
struct PerSolveDual <: IOM.ConstraintType end
for T in (
    PerSolveVariable, PerSolveTotalVariable, PerSolveTrancheVariable,
    PerSolveStageVariable, PerSolveSparseVariable, PerSolveEmptyVariable,
    PerSolveSharedVariable, PerSolveStateOnlyVariable,
)
    @eval IOM.output_unit_system(::Type{$T}) = IS.SU
    @eval IOM.quantity_kind(::Type{$T}) = "ActivePower"
    @eval IOM.output_value_factor(::Type{$T}) = 1.0
end
IOM.output_unit_system(::Type{PerSolveFactorVariable}) = IS.SU
IOM.quantity_kind(::Type{PerSolveFactorVariable}) = "ActivePower"
IOM.output_value_factor(::Type{PerSolveFactorVariable}) = 1000.0
IOM.writes_output_dataset(::Type{PerSolveStateOnlyVariable}) = false
IOM.output_unit_system(::Type{PerSolveDual}) = IS.SU
IOM.quantity_kind(::Type{PerSolveDual}) = "CostPerEnergy"
IOM.output_value_factor(::Type{PerSolveDual}) = 1.0
IOM.dual_scales_with_resolution(::Type{PerSolveDual}) = false

# The component types of two keys of one entry type whose rows share g2.
struct PerSolveU1 <: IS.InfrastructureSystemsComponent end
struct PerSolveU2 <: IS.InfrastructureSystemsComponent end
for U in (PerSolveU1, PerSolveU2)
    @eval IOM.output_index(::IOM.VariableKey{PerSolveSharedVariable, $U}) =
        IOM.OutputIndex((MockComponentType,), 2)
end
for T in (PerSolveTrancheVariable, PerSolveSparseVariable, PerSolveEmptyVariable)
    @eval IOM.output_index(::IOM.VariableKey{$T, MockComponentType}) =
        IOM.OutputIndex((MockComponentType, IOM.LabelPosition("tranche")), 3)
end
# Time at the second dimension: the writer moves it last.
IOM.output_index(::IOM.VariableKey{PerSolveStageVariable, MockComponentType}) =
    IOM.OutputIndex(
        (MockComponentType, IOM.LabelPosition("stage"), IOM.LabelPosition("segment")),
        2,
    )

"A built decision model named `name` on `MockSystem`: `horizon` hourly steps, an hourly interval, store parameters for `executions` executions, and an output directory. The other keywords go to `Settings`."
function _ps_decision_model(
    ::Type{P} = PerSolveProblem;
    name::String = "m",
    horizon::Int = 3,
    executions::Int = 1,
    settings_kwargs...,
) where {P <: AbstractPerSolveProblem}
    sys = MockSystem(100.0)
    settings = IOM.Settings(
        sys;
        horizon = Hour(horizon), interval = Hour(1), resolution = Hour(1),
        time_series_cache_size = 0, settings_kwargs...,
    )
    IOM.set_initial_time!(settings, _PS_START)
    model = IOM.DecisionModel{P}(
        PerSolveTemplate(), sys, settings; name = name, mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(IOM.get_optimization_container(model), 1:horizon)
    IOM.set_store_params!(
        IOM.get_internal(model),
        IOM.ModelStoreParams(
            executions, horizon, Millisecond(Hour(1)), Millisecond(Hour(1)), 100.0,
            MOCK_SYSTEM_UUID,
        ),
    )
    IOM.set_output_dir!(model, mktempdir())
    return model
end

"A built emulation model named `m` on `MockSystem`: one hourly step per solve, store parameters for `executions` executions, and an output directory."
function _ps_emulation_model(; executions::Int = 1)
    sys = MockSystem(100.0)
    settings = IOM.Settings(
        sys;
        horizon = Hour(1), interval = Hour(1), resolution = Hour(1),
        time_series_cache_size = 0,
    )
    IOM.set_initial_time!(settings, _PS_START)
    model = IOM.EmulationModel{PerSolveProblem}(
        PerSolveTemplate(), sys, settings; name = "m", mock_model_kwargs(sys)...,
    )
    IOM.set_time_steps!(IOM.get_optimization_container(model), 1:1)
    IOM.set_store_params!(
        IOM.get_internal(model),
        IOM.ModelStoreParams(
            executions, 1, Millisecond(Hour(1)), Millisecond(Hour(1)), 100.0,
            MOCK_SYSTEM_UUID,
        ),
    )
    IOM.set_output_dir!(model, mktempdir())
    return model
end

"Set the solve values of the dense variable `key` over `axs`."
function _ps_set_values!(
    container::IOM.OptimizationContainer,
    key::IOM.VariableKey,
    values::Array{Float64},
    axs...,
)
    container.primal_values_cache.variables_cache[key] = DenseAxisArray(values, axs...)
    return
end

"Add the dense variable `key` over `axs` to `container`, with JuMP variables and the solve values `values`."
function _ps_add_dense!(
    container::IOM.OptimizationContainer,
    key::IOM.VariableKey,
    values::Array{Float64},
    axs...,
)
    variables = IOM.add_variable_container!(
        container, IOM.get_entry_type(key), IOM.get_component_type(key), axs...,
    )
    jump_model = IOM.get_jump_model(container)
    for i in eachindex(variables.data)
        variables.data[i] = JuMP.@variable(jump_model)
    end
    _ps_set_values!(container, key, values, axs...)
    return key
end

"Add the sparse variable `key` to `container` with one entry, and its solve value, per item of `values`."
function _ps_add_sparse!(
    container::IOM.OptimizationContainer,
    key::IOM.VariableKey,
    values::Dict{Tuple{String, String, Int}, Float64},
)
    entries = collect(keys(values))
    variables = IOM.add_variable_container!(
        container, IOM.get_entry_type(key), IOM.get_component_type(key),
        sort!(unique(getindex.(entries, 1))), sort!(unique(getindex.(entries, 2))),
        IOM.get_time_steps(container);
        sparse = true,
    )
    jump_model = IOM.get_jump_model(container)
    for entry in entries
        variables[entry...] = JuMP.@variable(jump_model)
    end
    container.primal_values_cache.variables_cache[key] = SparseAxisArray(values)
    return key
end

"Add the keys of the match fixture to the three-step `container`, with solve values. Return the keys."
function _ps_add_match_keys!(container::IOM.OptimizationContainer)
    dense = IOM.VariableKey(PerSolveVariable, MockComponentType)
    total = IOM.VariableKey(PerSolveTotalVariable, MockComponentType)
    tranche = IOM.VariableKey(PerSolveTrancheVariable, MockComponentType)
    sparse = IOM.VariableKey(PerSolveSparseVariable, MockComponentType)
    empty = IOM.VariableKey(PerSolveEmptyVariable, MockComponentType)
    dual = IOM.ConstraintKey(PerSolveDual, MockComponentType)
    shared1 = IOM.VariableKey(PerSolveSharedVariable, PerSolveU1)
    shared2 = IOM.VariableKey(PerSolveSharedVariable, PerSolveU2)
    _ps_add_dense!(container, dense, reshape(collect(1.0:6.0), 2, 3), ["g1", "g2"], 1:3)
    _ps_add_dense!(
        container, total, [7.0 8.0 9.0], [IOM.encode_key_as_string(total)], 1:3,
    )
    _ps_add_dense!(
        container, tranche, reshape(collect(11.0:22.0), 2, 2, 3),
        ["g1", "g2"], ["1", "2"], 1:3,
    )
    _ps_add_sparse!(
        container, sparse,
        Dict(
            (g, s, t) => 50.0 + 10.0 * i + t for
            (i, (g, s)) in enumerate((("g1", "1"), ("g1", "2"), ("g2", "1"))) for t in 1:3
        ),
    )
    _ps_add_sparse!(container, empty, Dict{Tuple{String, String, Int}, Float64}())
    IOM.get_duals(container)[dual] =
        DenseAxisArray(reshape(collect(61.0:66.0), 2, 3), ["g1", "g2"], 1:3)
    _ps_add_dense!(container, shared1, [71.0 73.0 75.0; 72.0 74.0 76.0], ["g1", "g2"], 1:3)
    _ps_add_dense!(container, shared2, [72.0 74.0 76.0; 81.0 82.0 83.0], ["g2", "g3"], 1:3)
    return (; dense, total, tranche, sparse, empty, dual, shared1, shared2)
end

"Return the single-model outputs document of `entry` on `MockSystem`."
_ps_document(entry::IS.OutputsModel) = IS.OutputsDocument(
    "single", _PS_PRODUCER,
    Dict(string(MOCK_SYSTEM_UUID) => IOM.make_system_dirname(MOCK_SYSTEM_UUID)),
    [entry],
)

"Return the JSON form of `entry` without the dataset layout fields `filters` and `status_axis`."
function _ps_model_json(entry::IS.OutputsModel)
    path = joinpath(mktempdir(), "outputs.json")
    IS.write_outputs_document(path, _ps_document(entry))
    model = only(JSON.parsefile(path; dicttype = Dict{String, Any})["models"])
    for dataset in model["datasets"]
        delete!(dataset["layout"], "filters")
        delete!(dataset["layout"], "status_axis")
    end
    return model
end

"Return true when `a` and `b` have the same keys and the same rows under each key."
function _ps_same_axis_data(a::AbstractDict, b::AbstractDict)
    return sort!(collect(keys(a))) == sort!(collect(keys(b))) &&
           all(IOM._same_rows(a[k], b[k]) for k in keys(a))
end

"Return the message of the `ArgumentError` that `f()` throws, or an empty string."
function _ps_argument_error(f::Function)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return ""
end

"Return the store-path outputs model and axis data of `model` after `write_outputs!` per position."
function _ps_store_path(model, positions, timestamps)
    store = IOM.get_store(model)
    IOM.initialize_storage!(model)
    for (position, timestamp) in zip(positions, timestamps)
        IOM.write_outputs!(store, model, position, timestamp)
        IOM.write_optimizer_stats!(store, IOM.OptimizerStats(), position)
    end
    (metadata, axis_data, _) = IOM.outputs_metadata(
        model, "m", store, IOM.get_store_params(model), IOM.get_system(model),
        IOM.get_settings(model), _PS_PRODUCER, _PS_START,
        first(IOM.optimizer_stats_table(store.optimizer_stats)),
    )
    return (only(IS.get_models(metadata)), axis_data)
end

@testset "Outputs per solve: describe" begin
    @testset "describe on a built, unsolved decision model matches the store path" begin
        model = _ps_decision_model(; executions = 2)
        container = IOM.get_optimization_container(model)
        _ps_add_match_keys!(container)
        @test JuMP.termination_status(IOM.get_jump_model(container)) ==
              JuMP.MOI.OPTIMIZE_NOT_CALLED
        desc = IOM.describe_model_outputs(model, 2)
        @test [IS.get_name(d) for d in IS.get_datasets(IOM.get_outputs_model(desc))] == [
            "PerSolveDual__MockComponentType",
            "PerSolveSharedVariable__PerSolveU1",
            "PerSolveSharedVariable__PerSolveU2",
            "PerSolveSparseVariable__MockComponentType",
            "PerSolveTotalVariable__MockComponentType",
            "PerSolveTrancheVariable__MockComponentType",
            "PerSolveVariable__MockComponentType",
        ]
        timestamps = (_PS_START, _PS_START + Hour(1))
        (entry, axis_data) = _ps_store_path(model, timestamps, timestamps)
        @test _ps_model_json(IOM.get_outputs_model(desc)) == _ps_model_json(entry)
        @test _ps_same_axis_data(IOM.get_axis_data(desc), axis_data)
    end

    @testset "describe on a built emulation model matches the store path" begin
        model = _ps_emulation_model(; executions = 3)
        container = IOM.get_optimization_container(model)
        total = IOM.VariableKey(PerSolveTotalVariable, MockComponentType)
        _ps_add_dense!(
            container, IOM.VariableKey(PerSolveVariable, MockComponentType),
            reshape([1.0, 2.0], 2, 1), ["g1", "g2"], 1:1,
        )
        _ps_add_dense!(
            container,
            total,
            fill(3.0, 1, 1),
            [IOM.encode_key_as_string(total)],
            1:1,
        )
        desc = IOM.describe_model_outputs(model, 3)
        (entry, axis_data) =
            _ps_store_path(model, 1:3, [_PS_START + Hour(i - 1) for i in 1:3])
        @test _ps_model_json(IOM.get_outputs_model(desc)) == _ps_model_json(entry)
        @test _ps_same_axis_data(IOM.get_axis_data(desc), axis_data)
        @test IS.get_model_type(IOM.get_outputs_model(desc)) == "emulation"
        @test IS.get_supports_realized_values_post_calculation(
            IOM.get_outputs_model(desc),
        ) ==
              false
        time_axis = only(
            a for
            a in IS.get_axes(IOM.get_outputs_model(desc)) if IS.axis_name(a) == "time"
        )
        @test IS.axis_length(time_axis) == 3
    end

    @testset "describe builds the decision axes, realized flag, filters and stats table" begin
        model = _ps_decision_model()
        _ps_add_dense!(
            IOM.get_optimization_container(model),
            IOM.VariableKey(PerSolveVariable, MockComponentType),
            zeros(2, 3), ["g1", "g2"], 1:3,
        )
        one = IOM.describe_model_outputs(model, 1)
        two = IOM.describe_model_outputs(model, 2; compress_outputs = true)
        @test IOM.get_model_name(one) == "m"
        for (desc, n) in ((one, 1), (two, 2))
            entry = IOM.get_outputs_model(desc)
            axes = Dict(IS.axis_name(a) => a for a in IS.get_axes(entry))
            @test IS.axis_length(axes["execution"]) == n
            @test IS.axis_length(axes["horizon"]) == 3
            @test IS.get_initial_timestamp(axes["execution"]) == _PS_START
            @test IS.get_interval(axes["execution"]) == Millisecond(Hour(1))
            @test IS.get_model_type(entry) == "decision"
            table = only(IS.get_tables(entry))
            @test IS.get_name(table) == "optimizer_stats"
            @test IS.get_length(table) == n
            @test length(IS.get_columns(table)) == 22
        end
        @test IS.get_supports_realized_values_post_calculation(
            IOM.get_outputs_model(one),
        ) ==
              false
        @test IS.get_supports_realized_values_post_calculation(
            IOM.get_outputs_model(two),
        ) ==
              true
        @test IS.get_filters(only(IS.get_datasets(IOM.get_outputs_model(one)))) == String[]
        @test IS.get_filters(only(IS.get_datasets(IOM.get_outputs_model(two)))) ==
              ["shuffle", "deflate:3"]
        @test collect(keys(IOM.get_axis_data(one))) == [("m", "MockComponentType")]
    end

    @testset "describe rejects a count below one and an unbuilt model" begin
        @test _ps_argument_error(
            () -> IOM.describe_model_outputs(_ps_decision_model(), 0),
        ) ==
              "Model m: num_executions is 0; it must be at least 1."
        sys = MockSystem(100.0)
        settings = IOM.Settings(
            sys;
            horizon = Hour(3), interval = Hour(1), resolution = Hour(1),
            time_series_cache_size = 0,
        )
        unbuilt = IOM.DecisionModel{PerSolveProblem}(
            PerSolveTemplate(), sys, settings; name = "u", mock_model_kwargs(sys)...,
        )
        @test _ps_argument_error(() -> IOM.describe_model_outputs(unbuilt, 1)) ==
              "Model u: describe_model_outputs needs a built model, and the model has no store parameters."
    end
end

struct PerSolveStageParameter <: IOM.VariableValueParameter end
struct PerSolveBusParameter <: IOM.VariableValueParameter end
struct PerSolvePlainParameter <: IOM.VariableValueParameter end
struct PerSolveUnwrittenParameter <: IOM.VariableValueParameter end
for P in (PerSolveStageParameter, PerSolveBusParameter)
    @eval IOM.should_write_resulting_value(::Type{$P}) = true
    @eval IOM.output_unit_system(::Type{$P}) = IS.NU
    @eval IOM.quantity_kind(::Type{$P}) = "Money"
    @eval IOM.natural_units(::Type{$P}) = "USD"
    @eval IOM.output_value_factor(::Type{$P}) = 1.0
end
IOM.output_index(::IOM.ParameterKey{PerSolveStageParameter, MockComponentType}) =
    IOM.OutputIndex((MockComponentType, IOM.LabelPosition("stage")), 3)

"The reported values of `PerSolveStageParameter`: a hot and a cold row per component, which the two-dimensional multiplier product cannot give."
function IOM.output_parameter_values(
    model::IOM.AbstractOptimizationModel,
    ::IOM.ParameterKey{PerSolveStageParameter, MockComponentType},
)
    steps = IOM.get_time_steps(IOM.get_optimization_container(model))
    values = [100.0 * t + 10.0 * s + g for g in 1:2, s in 1:2, t in steps]
    return DenseAxisArray(values, ["g1", "g2"], ["hot", "cold"], steps)
end

"The reported values of `PerSolveBusParameter`: one row per bus, where the multiplier array has one row per zone."
function IOM.output_parameter_values(
    model::IOM.AbstractOptimizationModel,
    ::IOM.ParameterKey{PerSolveBusParameter, MockComponentType},
)
    steps = IOM.get_time_steps(IOM.get_optimization_container(model))
    return DenseAxisArray(
        [10.0 * b + t for b in 1:3, t in steps],
        ["b1", "b2", "b3"],
        steps,
    )
end

# A parameter that writes no output and whose values cannot be computed, as a tuple-valued one.
IOM.output_parameter_values(
    ::IOM.AbstractOptimizationModel,
    ::IOM.ParameterKey{PerSolveUnwrittenParameter, MockComponentType},
) = error("PerSolveUnwrittenParameter has no reported values")

"Add the parameter `P` of `MockComponentType` over `rows` and the time steps of `container`, with value 5.0 and multiplier 1.0. Return its key."
function _ps_add_parameter!(
    container::IOM.OptimizationContainer,
    ::Type{P},
    rows::Vector{String},
) where {P <: IOM.VariableValueParameter}
    steps = IOM.get_time_steps(container)
    parameters = IOM.add_variable_value_parameter_container!(
        container, P, MockComponentType,
        IOM.VariableKey(PerSolveVariable, MockComponentType), rows, steps,
    )
    for row in rows, t in steps
        IOM.get_parameter_array(parameters)[row, t] = 5.0
        IOM.get_multiplier_array(parameters)[row, t] = 1.0
    end
    return IOM.ParameterKey(P, MockComponentType)
end

@testset "Outputs per solve: parameter values" begin
    @testset "the default hook gives the multiplier product" begin
        model = _ps_decision_model()
        key = _ps_add_parameter!(
            IOM.get_optimization_container(model), PerSolvePlainParameter, ["g1", "g2"],
        )
        values = IOM.output_parameter_values(model, key)
        @test axes(values) == (["g1", "g2"], 1:3)
        @test values.data == fill(5.0, 2, 3)
    end

    @testset "describe and the decision store path take a parameter through its hook" begin
        model = _ps_decision_model(; executions = 2)
        container = IOM.get_optimization_container(model)
        key = _ps_add_parameter!(container, PerSolveStageParameter, ["g1", "g2"])
        @test size(IOM.calculate_parameter_values(container, key)) == (2, 3)
        @test IOM.check_output_traits(model) === nothing
        desc = IOM.describe_model_outputs(model, 2)
        @test desc.labels[key] == [["g1", "g2"], ["hot", "cold"]]
        @test [IS.get_name(d) for d in IS.get_datasets(IOM.get_outputs_model(desc))] ==
              ["PerSolveStageParameter__MockComponentType"]
        timestamps = (_PS_START, _PS_START + Hour(1))
        (entry, axis_data) = _ps_store_path(model, timestamps, timestamps)
        @test _ps_model_json(IOM.get_outputs_model(desc)) == _ps_model_json(entry)
        @test _ps_same_axis_data(IOM.get_axis_data(desc), axis_data)
        stored = IOM.read_outputs(IOM.get_store(model), key; index = _PS_START)
        @test axes(stored) == (["g1", "g2"], ["hot", "cold"], 1:3)
        @test stored["g2", "cold", 3] == 322.0
    end

    @testset "the emulation store allocates and writes a parameter through its hook" begin
        model = _ps_emulation_model(; executions = 3)
        container = IOM.get_optimization_container(model)
        key = _ps_add_parameter!(container, PerSolveBusParameter, ["z1"])
        unwritten = _ps_add_parameter!(container, PerSolveUnwrittenParameter, ["z1"])
        @test axes(IOM.calculate_parameter_values(container, key), 1) == ["z1"]
        desc = IOM.describe_model_outputs(model, 3)
        @test desc.labels[key] == [["b1", "b2", "b3"]]
        @test !haskey(desc.labels, unwritten)
        (entry, axis_data) =
            _ps_store_path(model, 1:3, [_PS_START + Hour(i - 1) for i in 1:3])
        @test _ps_model_json(IOM.get_outputs_model(desc)) == _ps_model_json(entry)
        @test _ps_same_axis_data(IOM.get_axis_data(desc), axis_data)
        store = IOM.get_store(model)
        @test IOM.get_column_names(store, key) == (["b1", "b2", "b3"],)
        @test IOM.read_outputs(store, key).data == repeat([11.0, 21.0, 31.0], 1, 3)
        @test IOM.get_column_names(store, unwritten) == (["z1"],)
    end
end

const _PS_ATTACHMENT = IS.OutputAttachment(;
    name = "test_blob",
    format = "test_format",
    format_version = 1,
)
IOM.output_attachments(::IOM.DecisionModel{PerSolveAttachProblem}) = [_PS_ATTACHMENT]
function IOM.write_output_attachment!(
    group::IOM.HDF5.Group,
    ::IOM.DecisionModel{PerSolveAttachProblem},
    ::IS.OutputAttachment,
)
    group["values"] = [1.0, 2.0]
    return
end

"Write the stats row of position 1 and zeros for the dataset of `_ps_described`: the least that `finalize!` accepts."
function _ps_write_first!(w::IS.OutputsWriter)
    IS.write_table!(
        w, "m", "optimizer_stats",
        IOM._optimizer_stats_values([IOM.OptimizerStats()], [1]),
    )
    IS.write_execution!(w, "m", "PerSolveVariable__MockComponentType", zeros(3, 2), 1)
    return
end

"A decision model of problem `P` with one dense key, and its description for one execution."
function _ps_described(::Type{P} = PerSolveProblem) where {P}
    model = _ps_decision_model(P)
    _ps_add_dense!(
        IOM.get_optimization_container(model),
        IOM.VariableKey(PerSolveVariable, MockComponentType),
        zeros(2, 3), ["g1", "g2"], 1:3,
    )
    return (model, IOM.describe_model_outputs(model, 1))
end

_ps_status(dir) = IS.get_status(IS.read_outputs_document(joinpath(dir, "outputs.json")))
_ps_bundle(dir) = joinpath(dir, IOM.make_system_dirname(MOCK_SYSTEM_UUID))

"Open a writer for `desc` in the output directory of `model` as `open_model_outputs` does, without the bundle; the caller closes it."
function _ps_open_writer(model, desc::IOM.ModelOutputsDescription)
    return IS.open_outputs_writer(
        IOM.get_output_dir(model), _ps_document(IOM.get_outputs_model(desc));
        axis_data = IOM.get_axis_data(desc), check = _ps_noop_check,
    )
end

@testset "Outputs per solve: open_model_outputs" begin
    @testset "write_output_attachments! writes what the description declares" begin
        (model, desc) = _ps_described(PerSolveAttachProblem)
        other = _ps_decision_model(PerSolveAttachProblem; name = "n")
        w = _ps_open_writer(model, desc)
        @test _ps_argument_error(() -> IOM.write_output_attachments!(w, desc, other)) ==
              "Model n: the outputs description belongs to model m."
        @test IOM.write_output_attachments!(w, desc, model) === nothing
        _ps_write_first!(w)
        IS.write_system_bundle(IOM.get_system(model), _ps_bundle(IOM.get_output_dir(model)))
        IS.finalize!(w; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
        reader = IS.open_outputs_reader(IOM.get_output_dir(model))
        @test IS.open_attachment(g -> read(g["values"]), reader, "m", "test_blob") ==
              [1.0, 2.0]
    end

    @testset "a run writes the bundle and finalizes" begin
        (model, desc) = _ps_described()
        dir = IOM.open_model_outputs(_ps_write_first!, model, desc, _PS_PRODUCER)
        @test dir == IOM.get_output_dir(model)
        @test isfile(joinpath(_ps_bundle(dir), "system.json"))
        @test _ps_status(dir) == IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
        doc = IS.read_outputs_document(joinpath(dir, "outputs.json"))
        @test IS.get_systems(doc) ==
              Dict(string(MOCK_SYSTEM_UUID) => IOM.make_system_dirname(MOCK_SYSTEM_UUID))
        @test IS.get_name(only(IS.get_models(doc))) == "m"
    end

    @testset "a second run replaces the first artifact and bundle" begin
        (model, desc) = _ps_described()
        IOM.open_model_outputs(_ps_write_first!, model, desc, _PS_PRODUCER)
        write(joinpath(_ps_bundle(IOM.get_output_dir(model)), "stale.txt"), "x")
        dir = IOM.open_model_outputs(_ps_write_first!, model, desc, _PS_PRODUCER)
        @test _ps_status(dir) == IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
        @test readdir(_ps_bundle(dir)) == ["system.json"]
    end

    @testset "a failing run leaves a FAILED artifact with its bundle" begin
        (model, desc) = _ps_described()
        @test_throws ErrorException IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            error("solve failed")
        end
        dir = IOM.get_output_dir(model)
        @test _ps_status(dir) == IS.Simulation.RunStatus.FAILED
        @test isfile(joinpath(_ps_bundle(dir), "system.json"))
    end

    @testset "a run writes the declared attachments" begin
        (model, desc) = _ps_described(PerSolveAttachProblem)
        dir = IOM.open_model_outputs(_ps_write_first!, model, desc, _PS_PRODUCER)
        @test IS.open_attachment(
            g -> read(g["values"]),
            IS.open_outputs_reader(dir),
            "m",
            "test_blob",
        ) ==
              [1.0, 2.0]
    end

    @testset "a description of another model is rejected before any file" begin
        (_, desc) = _ps_described()
        other = _ps_decision_model(; name = "n")
        @test _ps_argument_error(
            () -> IOM.open_model_outputs(_ps_write_first!, other, desc, _PS_PRODUCER),
        ) == "Model n: the outputs description belongs to model m."
        @test !isfile(joinpath(IOM.get_output_dir(other), "outputs.json"))
    end
end

const _PS_DENSE = IOM.VariableKey(PerSolveVariable, MockComponentType)
const _PS_DENSE_NAME = "PerSolveVariable__MockComponentType"

"""
A decision model that HiGHS solves: minimize the sum of the dense key, each entry at least 1 by
the returned constraints and at most 5. The constraints have duals. The keywords go to `Settings`.
"""
function _ps_solvable_model(; settings_kwargs...)
    model = _ps_decision_model(; settings_kwargs...)
    container = IOM.get_optimization_container(model)
    jump_model = IOM.get_jump_model(container)
    JuMP.set_optimizer(jump_model, HiGHS_optimizer)
    axs = (["g1", "g2"], 1:3)
    _ps_add_dense!(container, _PS_DENSE, zeros(2, 3), axs...)
    variables = IOM.get_variable(container, _PS_DENSE)
    JuMP.set_upper_bound.(variables, 5.0)
    demand = IOM.add_constraints_container!(
        container, PerSolveDual, MockComponentType, axs...,
    )
    for name in axs[1], t in axs[2]
        demand[name, t] = JuMP.@constraint(jump_model, variables[name, t] >= 1.0)
    end
    IOM.add_dual_container!(container, PerSolveDual, MockComponentType, axs...)
    JuMP.@objective(jump_model, Min, sum(variables))
    return (model, demand)
end

_ps_execute!(model) = IOM.execute_optimizer!(
    IOM.get_optimization_container(model), IOM.get_system(model), PerSolveContext(),
)

"Check that the outputs file of `model` is final with execution 1 written and execution 2 skipped, and return its stats table."
function _ps_skipped_stats(model)
    dir = IOM.get_output_dir(model)
    @test _ps_status(dir) == IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    reader = IS.open_outputs_reader(dir)
    @test IS.read_part_status(reader, "m", _PS_DENSE_NAME) ==
          [IS.PartStatus.WRITTEN, IS.PartStatus.SKIPPED]
    row = IS.read_table(reader, "m", "optimizer_stats")
    @test row.execution == [1, 2]
    return row
end

@testset "Outputs per solve: write" begin
    @testset "a 3-D and a 4-D key round trip with time last" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        tranche = IOM.VariableKey(PerSolveTrancheVariable, MockComponentType)
        stage = IOM.VariableKey(PerSolveStageVariable, MockComponentType)
        v3 = reshape(collect(11.0:22.0), 2, 2, 3)
        v4 = reshape(collect(1.0:24.0), 2, 3, 2, 2)
        a3 = (["g1", "g2"], ["1", "2"], 1:3)
        a4 = (["g1", "g2"], 1:3, ["hot", "cold"], ["s1", "s2"])
        _ps_add_dense!(container, tranche, v3, a3...)
        _ps_add_dense!(container, stage, v4, a4...)
        desc = IOM.describe_model_outputs(model, 2)
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            for e in 1:2
                _ps_set_values!(container, tranche, v3 .+ 100.0 * e, a3...)
                _ps_set_values!(container, stage, v4 .+ 100.0 * e, a4...)
                arrays = IOM.write_solve_outputs!(w, desc, model, e)
                @test axes(arrays[stage]) ==
                      (["g1", "g2"], ["hot", "cold"], ["s1", "s2"], 1:3)
                @test arrays[stage].data == permutedims(v4 .+ 100.0 * e, (1, 3, 4, 2))
                @test arrays[tranche].data == v3 .+ 100.0 * e
            end
        end
        reader = IS.open_outputs_reader(IOM.get_output_dir(model))
        (vals3, axes3) =
            IS.read_dataset(reader, "m", "PerSolveTrancheVariable__MockComponentType")
        @test axes3 == ["horizon", "tranche", "MockComponentType", "execution"]
        (vals4, axes4) =
            IS.read_dataset(reader, "m", "PerSolveStageVariable__MockComponentType")
        @test axes4 == ["horizon", "segment", "stage", "MockComponentType", "execution"]
        for e in 1:2
            @test vals3[:, :, :, e] == permutedims(v3 .+ 100.0 * e, (3, 2, 1))
            @test vals4[:, :, :, :, e] == permutedims(v4 .+ 100.0 * e, (2, 4, 3, 1))
        end
        # g2, step 3, stage cold, segment s1 of execution 1: v4[2, 3, 2, 1] is 12.
        @test vals4[3, 1, 2, 2, 1] == 112.0
    end

    @testset "sparse, dual, shared and still-empty keys are written" begin
        model = _ps_decision_model()
        ks = _ps_add_match_keys!(IOM.get_optimization_container(model))
        desc = IOM.describe_model_outputs(model, 1)
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            arrays = IOM.write_solve_outputs!(w, desc, model, 1)
            @test Set(keys(arrays)) == Set(values(ks))
            @test axes(arrays[ks.sparse]) == (["g1__1", "g1__2", "g2__1"], 1:3)
            @test size(arrays[ks.empty], 1) == 0
        end
        reader = IS.open_outputs_reader(IOM.get_output_dir(model))
        (vals, _) = IS.read_dataset(reader, "m", "PerSolveDual__MockComponentType")
        @test vals[:, :, 1] == [61.0 62.0; 63.0 64.0; 65.0 66.0]
        (vals, axs) =
            IS.read_dataset(reader, "m", "PerSolveSparseVariable__MockComponentType")
        @test axs == ["horizon", "tranche", "MockComponentType", "execution"]
        @test vals[:, :, 1, 1] == [61.0 71.0; 62.0 72.0; 63.0 73.0]
        # g2 has no tranche 2, so its cells hold the fill value.
        @test isequal(vals[:, :, 2, 1], [81.0 NaN; 82.0 NaN; 83.0 NaN])
        # The first key holds the row g2 that both keys share, and the second leaves it out.
        (vals, _) = IS.read_dataset(reader, "m", "PerSolveSharedVariable__PerSolveU2")
        @test vals[:, :, 1] == reshape([81.0, 82.0, 83.0], 3, 1)
    end

    @testset "emulation execution i writes row i" begin
        model = _ps_emulation_model()
        container = IOM.get_optimization_container(model)
        total = IOM.VariableKey(PerSolveTotalVariable, MockComponentType)
        tranche = IOM.VariableKey(PerSolveTrancheVariable, MockComponentType)
        total_label = [IOM.encode_key_as_string(total)]
        _ps_add_dense!(container, _PS_DENSE, zeros(2, 1), ["g1", "g2"], 1:1)
        _ps_add_dense!(container, total, zeros(1, 1), total_label, 1:1)
        _ps_add_dense!(container, tranche, zeros(2, 2, 1), ["g1", "g2"], ["1", "2"], 1:1)
        desc = IOM.describe_model_outputs(model, 3)
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            for i in 1:3
                _ps_set_values!(
                    container, _PS_DENSE, reshape([10.0 * i + 1, 10.0 * i + 2], 2, 1),
                    ["g1", "g2"], 1:1,
                )
                _ps_set_values!(container, total, fill(10.0 * i, 1, 1), total_label, 1:1)
                _ps_set_values!(
                    container, tranche, reshape(10.0 * i .+ [1.0, 2.0, 3.0, 4.0], 2, 2, 1),
                    ["g1", "g2"], ["1", "2"], 1:1,
                )
                IOM.write_solve_outputs!(w, desc, model, i)
            end
        end
        reader = IS.open_outputs_reader(IOM.get_output_dir(model))
        (vals, axes) = IS.read_dataset(reader, "m", _PS_DENSE_NAME)
        @test axes == ["MockComponentType", "time"]
        @test vals == [11.0 21.0 31.0; 12.0 22.0 32.0]
        (vals, axes) =
            IS.read_dataset(reader, "m", "PerSolveTotalVariable__MockComponentType")
        @test axes == ["time"]
        @test vals == [10.0, 20.0, 30.0]
        (vals, axes) =
            IS.read_dataset(reader, "m", "PerSolveTrancheVariable__MockComponentType")
        @test axes == ["tranche", "MockComponentType", "time"]
        @test vals[:, :, 2] == [21.0 22.0; 23.0 24.0]
        @test IS.read_table(reader, "m", "optimizer_stats").execution == [1, 2, 3]
    end

    @testset "the returned arrays hold the values before output_value_factor" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        factor = IOM.VariableKey(PerSolveFactorVariable, MockComponentType)
        state_only = IOM.VariableKey(PerSolveStateOnlyVariable, MockComponentType)
        values = reshape(collect(1.0:6.0), 2, 3)
        _ps_add_dense!(container, factor, values, ["g1", "g2"], 1:3)
        _ps_add_dense!(container, state_only, values .+ 10.0, ["g1", "g2"], 1:3)
        desc = IOM.describe_model_outputs(model, 1)
        @test [IS.get_name(d) for d in IS.get_datasets(IOM.get_outputs_model(desc))] ==
              ["PerSolveFactorVariable__MockComponentType"]
        arrays = Dict{IOM.OptimizationContainerKey, DenseAxisArray}()
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            merge!(arrays, IOM.write_solve_outputs!(w, desc, model, 1))
        end
        @test arrays[factor].data == values
        @test arrays[state_only].data == values .+ 10.0
        (vals, _) = IS.read_dataset(
            IS.open_outputs_reader(IOM.get_output_dir(model)), "m",
            "PerSolveFactorVariable__MockComponentType",
        )
        @test vals[:, :, 1] == permutedims(values) .* 1000.0
    end

    @testset "a rebuilt model with a swapped component of the same count throws" begin
        model = _ps_decision_model()
        _ps_add_dense!(
            IOM.get_optimization_container(model), _PS_DENSE, zeros(2, 3), ["g1", "g2"], 1:3,
        )
        desc = IOM.describe_model_outputs(model, 1)
        rebuilt = _ps_decision_model()
        _ps_add_dense!(
            IOM.get_optimization_container(rebuilt), _PS_DENSE, zeros(2, 3),
            ["g1", "g3"], 1:3,
        )
        w = _ps_open_writer(model, desc)
        msg = _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, rebuilt, 1))
        close(w)
        @test msg ==
              "Model m, key $_PS_DENSE_NAME: the solve has the labels [[\"g1\", \"g3\"]], " *
              "but the description holds [[\"g1\", \"g2\"]]."
    end

    @testset "a described key missing from the solve throws" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        total = IOM.VariableKey(PerSolveTotalVariable, MockComponentType)
        _ps_add_dense!(container, _PS_DENSE, zeros(2, 3), ["g1", "g2"], 1:3)
        _ps_add_dense!(
            container,
            total,
            zeros(1, 3),
            [IOM.encode_key_as_string(total)],
            1:3,
        )
        desc = IOM.describe_model_outputs(model, 1)
        rebuilt = _ps_decision_model()
        _ps_add_dense!(
            IOM.get_optimization_container(rebuilt), _PS_DENSE, zeros(2, 3),
            ["g1", "g2"], 1:3,
        )
        w = _ps_open_writer(model, desc)
        msg = _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, rebuilt, 1))
        close(w)
        @test msg ==
              "Model m, key PerSolveTotalVariable__MockComponentType: the description " *
              "holds the key, but the solve does not."
    end

    @testset "a written key missing from the description throws" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        _ps_add_dense!(container, _PS_DENSE, zeros(2, 3), ["g1", "g2"], 1:3)
        desc = IOM.describe_model_outputs(model, 1)
        _ps_add_dense!(
            container, IOM.VariableKey(PerSolveTrancheVariable, MockComponentType),
            zeros(2, 2, 3), ["g1", "g2"], ["1", "2"], 1:3,
        )
        w = _ps_open_writer(model, desc)
        msg = _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, model, 1))
        close(w)
        @test msg ==
              "Model m, key PerSolveTrancheVariable__MockComponentType: the solve holds " *
              "the key, but the description does not."
    end

    @testset "a key empty at build that gains elements throws" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        empty = IOM.VariableKey(PerSolveEmptyVariable, MockComponentType)
        _ps_add_dense!(container, _PS_DENSE, zeros(2, 3), ["g1", "g2"], 1:3)
        _ps_add_sparse!(container, empty, Dict{Tuple{String, String, Int}, Float64}())
        desc = IOM.describe_model_outputs(model, 1)
        container.primal_values_cache.variables_cache[empty] =
            SparseAxisArray(Dict(("g1", "1", t) => 1.0 for t in 1:3))
        w = _ps_open_writer(model, desc)
        msg = _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, model, 1))
        close(w)
        @test msg ==
              "Model m, key PerSolveEmptyVariable__MockComponentType: the solve has the " *
              "labels [[\"g1__1\"]], but the description holds [String[]]."
    end

    @testset "a shared-row mismatch in one solve throws before any write" begin
        model = _ps_decision_model()
        container = IOM.get_optimization_container(model)
        s1 = IOM.VariableKey(PerSolveSharedVariable, PerSolveU1)
        s2 = IOM.VariableKey(PerSolveSharedVariable, PerSolveU2)
        (n1, n2) =
            ("PerSolveSharedVariable__PerSolveU1", "PerSolveSharedVariable__PerSolveU2")
        _ps_add_dense!(container, s1, [71.0 73.0 75.0; 72.0 74.0 76.0], ["g1", "g2"], 1:3)
        _ps_add_dense!(container, s2, [72.0 74.0 76.0; 81.0 82.0 83.0], ["g2", "g3"], 1:3)
        desc = IOM.describe_model_outputs(model, 2)
        @test [IS.get_name(d) for d in IS.get_datasets(IOM.get_outputs_model(desc))] ==
              [n1, n2]
        w = _ps_open_writer(model, desc)
        IOM.write_solve_outputs!(w, desc, model, 1)
        _ps_set_values!(container, s2, [72.0 74.0 99.0; 81.0 82.0 83.0], ["g2", "g3"], 1:3)
        msg = _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, model, 2))
        close(w)
        @test startswith(
            msg, "Model m: keys $n1 and $n2 both hold the row (\"g2\") with ids [2], ",
        )
        @test endswith(msg, "but their values differ in execution 2: 76.0 and 99.0.")
        # The reader needs the System bundle, which `_ps_open_writer` leaves out.
        IS.write_system_bundle(IOM.get_system(model), _ps_bundle(IOM.get_output_dir(model)))
        reader = IS.open_outputs_reader(IOM.get_output_dir(model))
        for name in (n1, n2)
            @test IS.read_part_status(reader, "m", name) ==
                  [IS.PartStatus.WRITTEN, IS.PartStatus.UNWRITTEN]
        end
        @test IS.read_table_status(reader, "m", "optimizer_stats") ==
              [IS.PartStatus.WRITTEN, IS.PartStatus.UNWRITTEN]
    end

    @testset "a skipped execution's stats row holds the infeasible solve" begin
        (model, demand) = _ps_solvable_model(; calculate_conflict = true)
        container = IOM.get_optimization_container(model)
        desc = IOM.describe_model_outputs(model, 2)
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            @test _ps_execute!(model) == IOM.RunStatus.SUCCESSFULLY_FINALIZED
            IOM.get_optimizer_stats(container).relative_gap = 0.5
            IOM.write_solve_outputs!(w, desc, model, 1)
            JuMP.set_normalized_rhs(demand["g1", 1], 6.0)
            status = @test_logs (:error, r"conflict basis") match_mode = :any _ps_execute!(
                model,
            )
            @test status == IOM.RunStatus.FAILED
            IOM.write_failed_solve_outputs!(w, desc, model, 2)
        end
        row = _ps_skipped_stats(model)
        @test row.objective_value[1] ≈ 6.0
        @test row.objective_value[2] == Inf
        @test row.termination_status == Int.([JuMP.MOI.OPTIMAL, JuMP.MOI.INFEASIBLE])
        @test row.primal_status[2] != Int(JuMP.MOI.FEASIBLE_POINT)
        @test row.solve_time[2] >= 0.0
        @test row.timed_solve_time[2] > 0.0
        # The failed solve computes no duals and no detailed stats.
        @test row.timed_calculate_dual_variables[1] > 0.0
        @test iszero(row.timed_calculate_dual_variables[2])
        @test row.relative_gap[1] == 0.5
        @test isnan(row.relative_gap[2])
    end

    @testset "a skipped execution's stats row holds the MILP solve before its failed duals" begin
        dual_solves = Ref(0)
        # The first dual re-solve succeeds, and the second is infeasible.
        optimizer = JuMP.optimizer_with_attributes() do
            dual_solves[] += 1
            if dual_solves[] == 1
                return JuMP.MOI.instantiate(HiGHS_optimizer)
            end
            mock = JuMP.MOI.Utilities.MockOptimizer(
                JuMP.MOI.Utilities.UniversalFallback(
                    JuMP.MOI.Utilities.Model{Float64}(),
                ),
            )
            JuMP.MOI.Utilities.set_mock_optimize!(
                mock,
                m -> JuMP.MOI.Utilities.mock_optimize!(m, JuMP.MOI.INFEASIBLE),
            )
            return mock
        end
        (model, demand) = _ps_solvable_model(; optimizer = optimizer)
        JuMP.@variable(
            IOM.get_jump_model(IOM.get_optimization_container(model)), binary = true,
        )
        desc = IOM.describe_model_outputs(model, 2)
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            @test _ps_execute!(model) == IOM.RunStatus.SUCCESSFULLY_FINALIZED
            IOM.write_solve_outputs!(w, desc, model, 1)
            JuMP.set_normalized_rhs(demand["g1", 1], 2.0)
            status =
                @test_logs (:error, r"during dual calculation") match_mode = :any _ps_execute!(
                    model,
                )
            @test status == IOM.RunStatus.FAILED
            IOM.write_failed_solve_outputs!(w, desc, model, 2)
        end
        row = _ps_skipped_stats(model)
        @test row.objective_value ≈ [6.0, 7.0]
        @test row.termination_status == fill(Int(JuMP.MOI.OPTIMAL), 2)
        @test row.primal_status == fill(Int(JuMP.MOI.FEASIBLE_POINT), 2)
        @test row.solve_time[2] >= 0.0
        @test row.timed_calculate_dual_variables[2] > 0.0
    end

    @testset "a parameter is written with its hook's labels and values" begin
        model = _ps_decision_model()
        key = _ps_add_parameter!(
            IOM.get_optimization_container(model), PerSolveStageParameter, ["g1", "g2"],
        )
        desc = IOM.describe_model_outputs(model, 1)
        arrays = Dict{IOM.OptimizationContainerKey, DenseAxisArray}()
        IOM.open_model_outputs(model, desc, _PS_PRODUCER) do w
            merge!(arrays, IOM.write_solve_outputs!(w, desc, model, 1))
        end
        @test axes(arrays[key]) == (["g1", "g2"], ["hot", "cold"], 1:3)
        @test arrays[key].data == IOM.output_parameter_values(model, key).data
        (vals, axs) = IS.read_dataset(
            IS.open_outputs_reader(IOM.get_output_dir(model)), "m",
            "PerSolveStageParameter__MockComponentType",
        )
        @test axs == ["horizon", "stage", "MockComponentType", "execution"]
        @test vals[:, :, :, 1] == permutedims(arrays[key].data, (3, 2, 1))
        # Step 2, stage cold, g1: 100 * 2 + 10 * 2 + 1.
        @test vals[2, 2, 1, 1] == 221.0
    end

    @testset "a description of another model or a non-dense solve value is rejected" begin
        (model, desc) = _ps_described()
        other = _ps_decision_model(; name = "n")
        w = _ps_open_writer(model, desc)
        @test _ps_argument_error(() -> IOM.write_solve_outputs!(w, desc, other, 1)) ==
              "Model n: the outputs description belongs to model m."
        @test _ps_argument_error(
            () -> IOM.write_failed_solve_outputs!(w, desc, other, 1),
        ) ==
              "Model n: the outputs description belongs to model m."
        close(w)
        @test _ps_argument_error(() -> IOM._solve_array("m", _PS_DENSE, zeros(2, 2))) ==
              "Model m, key $_PS_DENSE_NAME: the solve gives a Matrix{Float64}, and the " *
              "outputs file and the returned arrays take only a DenseAxisArray."
    end
end
