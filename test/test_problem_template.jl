"""
Unit tests for the default template copy and the template evaluator interface.
"""

using Test
using InfrastructureOptimizationModels

mutable struct CopyTestTemplate <: IOM.AbstractProblemTemplate
    data::Vector{Int}
end

@testset "copy_template shares nothing by default" begin
    template = CopyTestTemplate([1])
    copied = IOM.copy_template(template)
    @test copied.data == template.data
    @test copied.data !== template.data

    # A template with no network model also copies.
    invest_template = build_mock_invest_template()
    @test isnothing(IOM.get_network_model(invest_template))
    @test IOM.copy_template(invest_template) !== invest_template
end

mutable struct EvaluationsTestTemplate <: IOM.AbstractProblemTemplate
    evaluations::IOM.EvaluationContainer
end
IOM.get_evaluations(t::EvaluationsTestTemplate) = t.evaluations
function IOM.set_evaluations!(t::EvaluationsTestTemplate, ec::IOM.EvaluationContainer)
    t.evaluations = ec
    return
end

struct NoEvaluationsTestTemplate <: IOM.AbstractProblemTemplate end

@testset "Template evaluator interface" begin
    err = @test_throws ArgumentError IOM.get_evaluations(NoEvaluationsTestTemplate())
    @test occursin("NoEvaluationsTestTemplate", err.value.msg)
    @test_throws ArgumentError IOM.set_evaluations!(
        NoEvaluationsTestTemplate(),
        IOM.EvaluationContainer(),
    )

    template = EvaluationsTestTemplate(IOM.EvaluationContainer())
    ec = IOM.EvaluationContainer()
    IOM.set_evaluations!(template, ec)
    @test IOM.get_evaluations(template) === ec
end
