# 0002 - Network model anchor and formulation names

Status: Proposed

## Context

ADR 0001 made the network vocabulary of InfrastructureOptimizationModels (IOM) neutral.
It left the concrete `NetworkModel{T}` struct in IOM.
That struct carries fields only a power network needs: a network source, derived matrices,
subnetworks, a bus-to-area map, modeled branch types and a branch reduction tracker.
IOM reads none of them.
IOM also stored an HVDC network model on the struct and never read it.

IOM code needs four things from the network of a template:

- its formulation type, to dispatch and to print;
- the constraint types whose duals are recorded;
- the subsystem that filters its components;
- whether it uses slacks, to print.

A package that models another kind of infrastructure had to build a struct shaped like a
power network to use IOM.

ADR 0001 named the root of network formulations `AbstractNetworkModel`, and the concrete
network formulations ended in `NetworkModel` (`PTDFNetworkModel`).
Devices name things the other way: `DeviceModel` wraps a formulation such as
`ThermalBasicDispatch`.

## Decision

IOM keeps one abstract anchor and a four-function contract.
The concrete network types live in the package that owns the domain.

- IOM defines `abstract type AbstractNetworkModel{T <: AbstractNetworkFormulation} end`.
  `AbstractNetworkFormulation` is the root of network formulations; it replaces the
  `AbstractNetworkModel` of ADR 0001, whose name now belongs to the abstract model.
- The contract is `get_network_formulation`, `get_duals`, `get_subsystem` and
  `get_use_slacks`.
  `get_network_formulation` reads the type parameter.
  The other three error by default.
- `component_for_network_dual(network_model)` names the component type that carries the
  duals of a network model.
  It errors by default.
- Every IOM signature that named `NetworkModel` takes `AbstractNetworkModel`.
- IOM copies a template through `copy_template`, a `deepcopy` by default.
  A template that holds data that cannot be deep-copied implements `copy_template` and
  shares that data with the copy.
- A template type whose `get_network_model` returns `nothing` still builds and copies.
- PowerOperationsModels (POM) defines `NetworkModel{T} <: IOM.AbstractNetworkModel{T}`
  with the same fields, keywords and accessors.
  POM also owns the network source and data anchors, the branch reduction tracker anchor,
  the matrix and reduction accessors, the branch validation and its traits, and
  `BALANCE_SLACK_COST`.
- POM stores the HVDC formulation on its problem template
  (`set_hvdc_network_formulation!`, `get_hvdc_network_formulation`) and defines
  `AbstractHVDCNetworkFormulation`.
- `Model` names the wrapper a template stores (`DeviceModel`, `ServiceModel`,
  `NetworkModel`), never a formulation.
  Family-level abstract formulations (the roots and their direct children) end in
  `Formulation`; below that level an abstract name only has to avoid `Model`.
  Concrete formulation types end in neither `Model` nor `Formulation`.
  So `AbstractNetworkModel` becomes `AbstractNetworkFormulation`,
  `AbstractPTDFNetworkModel` becomes `AbstractPTDFNetwork`, and `PTDFNetworkModel`
  becomes `PTDFNetwork`.
  The full list is in IOM issue #103.
- No deprecation alias.
  PowerSimulations re-exports IOM and POM, so two distinct bindings with one name become undefined there.

## Consequences

- IOM holds no HVDC name and no concrete network type.
- A package for another infrastructure subtypes `AbstractNetworkModel` and implements
  three accessors.
- Every network formulation name, and the abstract device formulations that lacked the
  suffix, change; there are no aliases.
- Code that wrote `IOM.NetworkModel`, or any other moved name qualified with `IOM.`,
  uses the POM name.
- `BranchModelContainer`, `get_branch_models` and the `instantiate_network_model!` entry
  point stay in IOM.
  They are template vocabulary and belong to the wider neutralization work.
