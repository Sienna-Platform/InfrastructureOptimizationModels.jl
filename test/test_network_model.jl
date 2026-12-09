"""
Unit tests for the network model contract. IOM holds only the abstract anchor;
`MockNetworkModel` stands in for the network model of an implementing package.
"""

IOM.component_for_network_dual(::MockNetworkModel) = MockThermalGen

@testset "Network model contract" begin
    network_model = MockNetworkModel(TestNetwork; use_slacks = true)
    @test IOM.get_network_formulation(network_model) === TestNetwork
    @test isempty(IOM.get_duals(network_model))
    @test isnothing(IOM.get_subsystem(network_model))
    @test IOM.get_use_slacks(network_model)

    bare = BareNetworkModel()
    @test IOM.get_network_formulation(bare) === TestNetwork
    @test_throws ArgumentError IOM.get_duals(bare)
    @test_throws ArgumentError IOM.get_subsystem(bare)
    @test_throws ArgumentError IOM.get_use_slacks(bare)
    @test_throws ArgumentError IOM.component_for_network_dual(bare)
end

@testset "Network model printing uses the contract" begin
    network_model = MockNetworkModel(TestNetwork; duals = [TestConstraintType])
    text = sprint(show, MIME"text/plain"(), network_model)
    @test occursin("TestNetwork", text)
    @test occursin("Slacks", text)
    @test occursin("Duals", text)
    @test_throws ArgumentError sprint(show, MIME"text/plain"(), BareNetworkModel())
end

@testset "Network duals follow the network model's dual component" begin
    time_steps = 1:2
    bus = MockBus("bus1", 1, :PV)
    gen = MockThermalGen("A", true, bus, (min = 0.0, max = 1.0))
    sys = MockSystem(100.0)
    add_component!(sys, gen)
    container = _make_dual_container(sys, time_steps)
    _fill_constraints!(container, TestConstraintType, [get_name(gen)], time_steps)
    network = MockNetworkModel(
        TestNetwork;
        duals = [TestConstraintType, LaterDualConstraint],
    )
    IOM.add_constraint_dual!(container, sys, network)
    duals = IOM.get_duals(container)
    key = IOM.ConstraintKey(TestConstraintType, MockThermalGen)
    @test axes(duals[key]) == axes(IOM.get_constraints(container)[key])
    @test (LaterDualConstraint, MockThermalGen) in IOM.get_deferred_duals(container)

    no_duals = _make_dual_container(sys, time_steps)
    IOM.add_constraint_dual!(no_duals, sys, MockNetworkModel(TestNetwork))
    @test isempty(IOM.get_duals(no_duals))
end

@testset "Template without a network copies" begin
    template = build_mock_invest_template()
    @test isnothing(IOM.get_network_model(template))
    @test IOM._deepcopy_template(template) !== template
end

mutable struct SharedDataTemplate <: IOM.AbstractProblemTemplate
    shared::Vector{Int}
    owned::Vector{Int}
end
IOM.copy_template(t::SharedDataTemplate) = SharedDataTemplate(t.shared, copy(t.owned))

@testset "The model build copies a template through copy_template" begin
    template = SharedDataTemplate([1], [2])
    copied = IOM._deepcopy_template(template)
    @test copied !== template
    @test copied.shared === template.shared
    @test copied.owned !== template.owned
end

@testset "Unimplemented add_to_expression! names the component type" begin
    sys = MockSystem(100.0)
    container = _make_dual_container(sys, 1:2)
    model = IOM.DeviceModel(MockThermalGen, TestDeviceFormulation)
    gen = MockThermalGen("A", true, MockBus("bus1", 1, :PV), (min = 0.0, max = 1.0))
    for devices in (MockThermalGen[], [gen])
        @test_throws r"add_to_expression! not implemented .*MockThermalGen" IOM.add_to_expression!(
            container,
            TestExpressionType,
            TestVariableType,
            devices,
            model,
            MockNetworkModel(TestNetwork),
        )
    end
end
