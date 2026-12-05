"""
Unit tests for the network container contract. IOM holds only the abstract anchor;
`MockNetworkContainer` stands in for the container of an implementing package.
"""

IOM.component_for_network_dual(::MockNetworkContainer) = MockThermalGen

@testset "Network container contract" begin
    container = MockNetworkContainer(TestPowerModel; use_slacks = true)
    @test IOM.get_network_formulation(container) === TestPowerModel
    @test isempty(IOM.get_duals(container))
    @test isnothing(IOM.get_subsystem(container))
    @test IOM.get_use_slacks(container)

    bare = BareNetworkContainer()
    @test IOM.get_network_formulation(bare) === TestPowerModel
    @test_throws ArgumentError IOM.get_duals(bare)
    @test_throws ArgumentError IOM.get_subsystem(bare)
    @test_throws ArgumentError IOM.get_use_slacks(bare)
    @test_throws ArgumentError IOM.component_for_network_dual(bare)
end

@testset "IOM holds no concrete network model and no HVDC vocabulary" begin
    for name in (
        :get_hvdc_network_model,
        :set_hvdc_network_model!,
        :AbstractHVDCNetworkModel,
        :DCVoltage,
        :DCCurrentBalance,
        :HVDCPowerBalance,
        :PTDF_ZERO_TOL,
        :AbstractInfrastructureNetworkMatrix,
        :AbstractInfrastructureNetworkReductionData,
        :NetworkModel,
        :DefaultNetworkSource,
        :AbstractNetworkSource,
        :AbstractNetworkData,
        :AbstractBranchReductionTracker,
        :BALANCE_SLACK_COST,
        :get_network_matrix,
        :get_contingency_matrix,
        :get_network_reduction,
        :validate_network_model,
        :requires_all_branch_models,
        :supports_branch_filtering,
        :ignores_branch_filtering,
        :branches_modeled,
        :get_network_source,
        :get_irreducible_buses,
        :get_network_data,
        :set_network_data!,
        :get_reference_buses,
        :get_subnetworks,
        :get_bus_area_map,
        :has_subnetworks,
        :get_reduced_branch_tracker,
        :set_reduced_branch_tracker!,
        :get_modeled_branch_types,
        :add_dual!,
    )
        @test !isdefined(IOM, name)
    end
end

@testset "Network container printing uses the contract" begin
    container = MockNetworkContainer(TestPowerModel; duals = [TestConstraintType])
    text = sprint(show, MIME"text/plain"(), container)
    @test occursin("TestPowerModel", text)
    @test occursin("Slacks", text)
    @test occursin("Duals", text)
    @test_throws ArgumentError sprint(show, MIME"text/plain"(), BareNetworkContainer())
end

@testset "Network duals follow the container's dual component" begin
    time_steps = 1:2
    bus = MockBus("bus1", 1, :PV)
    gen = MockThermalGen("A", true, bus, (min = 0.0, max = 1.0))
    sys = MockSystem(100.0)
    add_component!(sys, gen)
    container = _make_dual_container(sys, time_steps)
    _fill_constraints!(container, TestConstraintType, [get_name(gen)], time_steps)
    network = MockNetworkContainer(
        TestPowerModel;
        duals = [TestConstraintType, LaterDualConstraint],
    )
    IOM.add_constraint_dual!(container, sys, network)
    duals = IOM.get_duals(container)
    key = IOM.ConstraintKey(TestConstraintType, MockThermalGen)
    @test axes(duals[key]) == axes(IOM.get_constraints(container)[key])
    @test (LaterDualConstraint, MockThermalGen) in IOM.get_deferred_duals(container)

    no_duals = _make_dual_container(sys, time_steps)
    IOM.add_constraint_dual!(no_duals, sys, MockNetworkContainer(TestPowerModel))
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
