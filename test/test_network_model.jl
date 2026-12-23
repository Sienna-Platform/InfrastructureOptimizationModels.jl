"""
Unit tests for the network model contract. IOM holds only the abstract anchor;
`MockNetworkModel` stands in for the network model of an implementing package.
"""

@testset "Network model contract" begin
    network_model = MockNetworkModel(TestNetwork)
    @test IOM.get_network_formulation(network_model) === TestNetwork
    @test isempty(IOM.get_duals(network_model))
    @test isnothing(IOM.get_subsystem(network_model))

    bare = BareNetworkModel()
    @test IOM.get_network_formulation(bare) === TestNetwork
    @test_throws ArgumentError IOM.get_duals(bare)
    @test_throws ArgumentError IOM.get_subsystem(bare)
end

@testset "Network model printing uses the contract" begin
    network_model = MockNetworkModel(TestNetwork; duals = [TestConstraintType])
    text = sprint(show, MIME"text/plain"(), network_model)
    @test occursin("TestNetwork", text)
    @test occursin("Duals", text)
    @test_throws ArgumentError sprint(show, MIME"text/plain"(), BareNetworkModel())
end

@testset "Network duals cover every component type of a constraint" begin
    time_steps = 1:2
    sys = MockSystem(100.0)
    container = _make_dual_container(sys, time_steps)
    for (component, names) in ((MockThermalGen, ["A"]), (MockBusType, ["bus1", "bus2"]))
        _fill_constraints!(container, TestConstraintType, names, time_steps; component)
    end
    network = MockNetworkModel(TestNetwork; duals = [TestConstraintType])
    IOM.add_constraint_dual!(container, sys, network)
    duals = IOM.get_duals(container)
    @test length(duals) == 2
    for component in (MockThermalGen, MockBusType)
        key = IOM.ConstraintKey(TestConstraintType, component)
        @test axes(duals[key]) == axes(IOM.get_constraint(container, key))
    end

    missing_rows = MockNetworkModel(TestNetwork; duals = [LaterDualConstraint])
    @test_throws IS.InvalidValue IOM.add_constraint_dual!(container, sys, missing_rows)

    no_duals = _make_dual_container(sys, time_steps)
    IOM.add_constraint_dual!(no_duals, sys, MockNetworkModel(TestNetwork))
    @test isempty(IOM.get_duals(no_duals))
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
