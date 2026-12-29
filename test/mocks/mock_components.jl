"""
Minimal mock components that satisfy PowerSystems device interfaces.
Each mock is ~20 lines and implements only get_name, get_available, etc.

These types can be used:
1. As instance types (creating MockThermalGen instances)
2. As type parameters for DeviceModel{D, B} (replacing PSY.ThermalStandard etc.)
3. As type parameters for container keys (VariableKey, ConstraintKey, etc.)
"""

using InfrastructureOptimizationModels
using InfrastructureSystems
const IS = InfrastructureSystems

# Mock formulation type for testing DeviceModel
struct TestDeviceFormulation <: IOM.AbstractDeviceFormulation end
struct TestNetwork <: AbstractNetworkFormulation end

# Mock network model: the fields behind IOM's network model contract.
struct MockNetworkModel{T <: AbstractNetworkFormulation} <: IOM.AbstractNetworkModel{T}
    duals::Vector{DataType}
    subsystem::Union{Nothing, String}
end

function MockNetworkModel(
    ::Type{T};
    duals = DataType[],
    subsystem = nothing,
) where {T <: AbstractNetworkFormulation}
    return MockNetworkModel{T}(duals, subsystem)
end

IOM.get_duals(c::MockNetworkModel) = c.duals
IOM.get_subsystem(c::MockNetworkModel) = c.subsystem

# Implements none of the contract, to exercise the error defaults.
struct BareNetworkModel <: IOM.AbstractNetworkModel{TestNetwork} end

# Mock operation costs for testing objective function construction.

"Mock operation cost."
struct MockOperationCost <: IS.DeviceParameter
    fuel_cost::Float64
end

# Abstract mock device type for testing rejection of abstract types in DeviceModel
# Subtypes IS.InfrastructureSystemsComponent so they work with DeviceModel and container keys
abstract type AbstractMockDevice <: IS.InfrastructureSystemsComponent end
abstract type AbstractMockGenerator <: AbstractMockDevice end

# Mock Bus
struct MockBus
    name::String
    number::Int
    bustype::Symbol
end

get_name(b::MockBus) = b.name
get_number(b::MockBus) = b.number
get_bustype(b::MockBus) = b.bustype

# Mock Thermal Generator
struct MockThermalGen <: AbstractMockGenerator
    name::String
    available::Bool
    bus::MockBus
    active_power_limits::NamedTuple{(:min, :max), Tuple{Float64, Float64}}
    base_power::Float64
    operation_cost::MockOperationCost
    must_run::Bool
end

# Constructor with default base_power and no operation cost for backward compatibility
MockThermalGen(name, available, bus, limits) =
    MockThermalGen(name, available, bus, limits, 100.0, MockOperationCost(0.0), false)
MockThermalGen(name, available, bus, limits, base_power) =
    MockThermalGen(name, available, bus, limits, base_power, MockOperationCost(0.0), false)
MockThermalGen(name, available, bus, limits, base_power, operation_cost) =
    MockThermalGen(name, available, bus, limits, base_power, operation_cost, false)

get_name(g::MockThermalGen) = g.name
get_available(g::MockThermalGen) = g.available
get_bus(g::MockThermalGen) = g.bus
IOM.get_variable_cost_bounds(
    ::Type{<:IOM.VariableType},
    g::MockThermalGen,
    ::Type{<:IOM.AbstractDeviceFormulation},
) = g.active_power_limits
get_base_power(g::MockThermalGen) = g.base_power
get_operation_cost(g::MockThermalGen) = g.operation_cost
IS.get_energy_input_cost(g::MockThermalGen) = g.operation_cost.fuel_cost

IOM.get_pwl_anchor_points(
    c::IOM.OptimizationContainer,
    g::MockThermalGen,
    ::Type{IOM.PowerAboveMinimumVariable},
) = fill(g.active_power_limits.min, length(IOM.get_time_steps(c)))

# Mock Renewable Generator
struct MockRenewableGen <: AbstractMockGenerator
    name::String
    available::Bool
    bus::MockBus
    rating::Float64
end

get_name(r::MockRenewableGen) = r.name
get_available(r::MockRenewableGen) = r.available
get_bus(r::MockRenewableGen) = r.bus
get_rating(r::MockRenewableGen) = r.rating

# Mock Load
struct MockLoad <: AbstractMockDevice
    name::String
    available::Bool
    bus::MockBus
    max_active_power::Float64
end

get_name(l::MockLoad) = l.name
get_available(l::MockLoad) = l.available
get_bus(l::MockLoad) = l.bus
get_max_active_power(l::MockLoad) = l.max_active_power

# Mock Branch
struct MockBranch <: AbstractMockDevice
    name::String
    available::Bool
    from_bus::MockBus
    to_bus::MockBus
    rating::Float64
end

get_name(b::MockBranch) = b.name
get_available(b::MockBranch) = b.available
get_from_bus(b::MockBranch) = b.from_bus
get_to_bus(b::MockBranch) = b.to_bus
get_rate(b::MockBranch) = b.rating

# Mock supplemental attribute type for use as the event type parameter of event
# parameter containers. Real event types (e.g. PSY.FixedForcedOutage) are supplemental
# attributes, not components.
struct MockOutageAttribute <: IS.SupplementalAttribute end

# Mock attribute that groups components, used as the owner type of container keys.
struct MockGroupAttribute <: IS.SupplementalAttribute end

# Mock outage carrying an `IS.get_id`-readable id, for `DeviceModel` outage selection.
struct MockIdentifiedOutage <: IS.SupplementalAttribute
    internal::IS.InfrastructureSystemsInternal
end
MockIdentifiedOutage(id::Int) = MockIdentifiedOutage(IS.InfrastructureSystemsInternal(; id))
IS.get_internal(x::MockIdentifiedOutage) = x.internal

# Mock formulation that consumes `DeviceModel` outages.
struct MockSecurityConstrainedFormulation <: IOM.AbstractDeviceFormulation end
IOM.supports_outages(::Type{MockSecurityConstrainedFormulation}) = true

# Mock component type for use as type parameter in container keys
# This replaces PSY.ThermalStandard etc. in tests that don't need real PSY types
# Subtypes IS.InfrastructureSystemsComponent so it works with VariableKey, ConstraintKey, etc.
# Each instance carries its own id.
struct MockComponentType <: IS.InfrastructureSystemsComponent
    internal::IS.InfrastructureSystemsInternal
end
MockComponentType() = MockComponentType(IS.InfrastructureSystemsInternal())
MockComponentType(id::Int) = MockComponentType(IS.InfrastructureSystemsInternal(; id = id))
struct MockComponentType2 <: IS.InfrastructureSystemsComponent end

struct MockBusType <: IS.InfrastructureSystemsComponent end
struct ParamMarkerA end
struct ParamMarkerB end
struct ParamComponent{D} <: IS.InfrastructureSystemsComponent end
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{<:ParamComponent},
    labels::Vector{String},
) = ([parse(Int, l[end:end]) for l in labels], labels)
# Two types with one `nameof`. Their components have equal names and different ids.
struct SameNameComponent{D} <: IS.InfrastructureSystemsComponent end
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{SameNameComponent{ParamMarkerA}},
    labels::Vector{String},
) = (collect(1:length(labels)), labels)
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{SameNameComponent{ParamMarkerB}},
    labels::Vector{String},
) = (collect(11:(10 + length(labels))), labels)
# An entity with an id, for the members of aggregate rows.
struct MockAggregateMember <: IS.InfrastructureSystemsComponent
    internal::IS.InfrastructureSystemsInternal
end
MockAggregateMember(id::Int) =
    MockAggregateMember(IS.InfrastructureSystemsInternal(; id = id))
struct MockService <: IS.InfrastructureSystemsComponent end
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockService},
    labels::Vector{String},
) = ([100 + parse(Int, l[end:end]) for l in labels], labels)
# Names that hold the name delimiter, so ids come from a table, not from the name.
struct MockDelimitedType <: IS.InfrastructureSystemsComponent end
const MOCK_DELIMITED_IDS = Dict("a__b" => 7, "c" => 8)
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockDelimitedType},
    labels::Vector{String},
) = ([MOCK_DELIMITED_IDS[l] for l in labels], labels)
struct MockLabelOnlyType <: IS.InfrastructureSystemsComponent end
struct MockShortIdsType <: IS.InfrastructureSystemsComponent end
struct MockShortNamesType <: IS.InfrastructureSystemsComponent end
IOM.resolve_ids_and_names(::MockSystem, ::Type{MockShortIdsType}, labels::Vector{String}) =
    ([1], labels)
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockShortNamesType},
    labels::Vector{String},
) = ([1, 2], labels[1:1])

IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockComponentType},
    labels::Vector{String},
) =
    ([parse(Int, l[end:end]) for l in labels], labels)
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockComponentType2},
    labels::Vector{String},
) =
    ([parse(Int, l[end:end]) for l in labels], labels)
# Bus labels are numbers. The canonical labels are the bus names.
IOM.resolve_ids_and_names(::MockSystem, ::Type{MockBusType}, labels::Vector{String}) =
    ([parse(Int, l) for l in labels], ["bus" * l for l in labels])
IOM.resolve_ids_and_names(
    ::MockSystem,
    ::Type{MockLabelOnlyType},
    labels::Vector{String},
) =
    (Int[], labels)

# Structures for the network problem
struct MockNetworkNode <: IS.InfrastructureSystemsComponent
    name::String
    loss::Vector{Float64}
    i_min::Float64
    i_max::Float64
    v_min::Float64
    v_max::Float64
end
get_name(n::MockNetworkNode) = n.name

struct MockVoltageVariable <: IOM.VariableType end
struct MockCurrentVariable <: IOM.VariableType end

struct MockPowerRangeConstraint <: IOM.ConstraintType end

IOM.get_variable_binary(
    ::Type{ActivePowerVariable},
    ::Type{MockNetworkNode},
    ::Type{TestDeviceFormulation},
) = false
IOM.get_variable_binary(
    ::Type{MockVoltageVariable},
    ::Type{MockNetworkNode},
    ::Type{TestDeviceFormulation},
) = false
IOM.get_variable_binary(
    ::Type{MockCurrentVariable},
    ::Type{MockNetworkNode},
    ::Type{TestDeviceFormulation},
) = false

IOM.get_variable_lower_bound(
    ::Type{MockVoltageVariable},
    n::MockNetworkNode,
    ::Type{TestDeviceFormulation},
) = n.v_min
IOM.get_variable_upper_bound(
    ::Type{MockVoltageVariable},
    n::MockNetworkNode,
    ::Type{TestDeviceFormulation},
) = n.v_max

IOM.get_variable_lower_bound(
    ::Type{MockCurrentVariable},
    n::MockNetworkNode,
    ::Type{TestDeviceFormulation},
) = n.i_min
IOM.get_variable_upper_bound(
    ::Type{MockCurrentVariable},
    n::MockNetworkNode,
    ::Type{TestDeviceFormulation},
) = n.i_max

IOM.get_min_max_bounds(
    ::MockNetworkNode,
    ::Type{MockPowerRangeConstraint},
    ::Type{TestDeviceFormulation},
) = (min = 0.0, max = 1.5)
