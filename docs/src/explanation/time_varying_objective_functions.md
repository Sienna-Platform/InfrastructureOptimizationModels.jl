# Time-Varying Objective Functions

```@meta
CurrentModule = InfrastructureOptimizationModels
```

## Overview

In power systems optimization, costs can be either **static** (constant for the entire
simulation) or **time-varying** (changing at each time step). For example:

  - A gas generator might have a **static** heat rate curve that never changes.
  - An electricity market might have **time-varying** offer prices that change every hour
    based on market conditions.

IOM supports both cases. The key difference is how the objective function terms are
stored and updated:

| Property          | Static (Invariant)                                               | Time-Varying (Variant)                                   |
|:----------------- |:---------------------------------------------------------------- |:-------------------------------------------------------- |
| Cost data source  | Directly from the component                                      | From parameter containers                                |
| Objective storage | Invariant expression                                             | Variant expression                                       |
| When computed     | Once at model build time                                         | Rebuilt at each simulation step                          |
| Typical use       | [`InfrastructureSystems.CostCurve`](@extref), `EnergyInputCurve` | [`PowerSystems.MarketBidCost`](@extref) with time series |

```mermaid
flowchart LR
    subgraph Static ["Static Path"]
        S1["Cost data on\ncomponent"] --> S2["Build JuMP\nexpression once"]
        S2 --> S3["Invariant\nObjective"]
    end

    subgraph TimeVarying ["Time-Varying Path"]
        T1["Time series\ndata"] --> T2["Store in\nparameter containers"]
        T2 --> T3["Read parameters\nat each time step"]
        T3 --> T4["Variant\nObjective"]
    end

    S3 --> Obj["Total Objective\n= Invariant + Variant"]
    T4 --> Obj
```

## How Parameters Enable Time-Varying Costs

When a cost is time-varying, the raw cost data (e.g., slopes and breakpoints of an offer
curve) changes at each time step. IOM stores this data in **parameter containers** — typed
arrays indexed by `[device, time]` or `[device, segment, time]`.

### The Parameter Decomposition Pipeline

Consider a generator with a [`PowerSystems.MarketBidCost`](@extref) whose offer curves come from a time series.
The data flows through three stages:

```mermaid
flowchart TD
    subgraph Stage1 ["Stage 1: Storage (PSY)"]
        TS["Time series of\nPiecewiseStepData objects"]
        TSK["TimeSeriesKey stored\non MarketBidCost field"]
        TS --- TSK
    end

    subgraph Stage2 ["Stage 2: Decomposition (IOM + POM)"]
        Slopes["Slope parameters\n[device, segment, time]"]
        BPs["Breakpoint parameters\n[device, point, time]"]
        CostMin["Cost-at-min parameters\n[device, time]"]
    end

    subgraph Stage3 ["Stage 3: Objective Construction (IOM)"]
        DeltaVars["Delta variables\nδ₁, δ₂, ..., δₙ"]
        Constraints["Linking + capacity\nconstraints"]
        CostExpr["Cost expression\nΣ mₖ × δₖ × dt"]
        VarObj["Variant objective"]
    end

    TSK -->|"POM add_parameters!"| Slopes
    TSK -->|"POM add_parameters!"| BPs
    TSK -->|"POM add_parameters!"| CostMin
    Slopes --> CostExpr
    BPs --> Constraints
    DeltaVars --> Constraints
    DeltaVars --> CostExpr
    CostExpr --> VarObj
```

**Stage 1 — Storage:** PSY stores each cost field independently. An offer curve is stored
as a time series of [`InfrastructureSystems.PiecewiseStepData`](@extref) objects, each containing slopes and breakpoints
for one time step.

**Stage 2 — Decomposition:** POM orchestrates the decomposition. For each parameter type,
it checks which devices have time series data, validates the data, and calls
[`add_parameters!`](@ref) to populate the containers. POM splits each [`InfrastructureSystems.PiecewiseStepData`](@extref) into
separate slope and breakpoint arrays for JuMP. [`validate_pwl_cost_data`](@ref) checks the
curvature of the data for a sense.

**Stage 3 — Objective Construction:** At each time step, [`add_pwl_cost_term!`](@ref)
reads the slopes and breakpoints from the parameter containers and builds the delta PWL
objective terms.
Because the data changes per step, the cost expression is added to the **variant**
objective.

## Parameter Types

IOM defines abstract parameter types. A domain package such as POM defines the concrete
types, one set for each cost sense (see [`AbstractPiecewiseLinearCostSense`](@ref)). The
sense returns its types from [`get_slope_parameter`](@ref) and
[`get_breakpoint_parameter`](@ref).

### Piecewise Linear Parameters

These store the decomposed PWL data of a time series curve:

| Parameter Type                                       | Stores                     | Array Axes             | Used For                |
|:---------------------------------------------------- |:-------------------------- |:---------------------- |:----------------------- |
| [`AbstractPiecewiseLinearSlopeParameter`](@ref)      | Marginal rates (slopes)    | `[device, segment, t]` | PWL cost expression     |
| [`AbstractPiecewiseLinearBreakpointParameter`](@ref) | Power levels (breakpoints) | `[device, point, t]`   | PWL linking constraints |

### Scalar Cost Parameters

These store single-valued costs that may vary over time:

| Parameter Type                       | Stores                | Array Axes    | Used For                      |
|:------------------------------------ |:--------------------- |:------------- |:----------------------------- |
| [`AbstractCostAtMinParameter`](@ref) | Cost at minimum power | `[device, t]` | On-variable proportional cost |
| [`StartupCostParameter`](@ref)       | Start-up cost         | `[device, t]` | Start-up cost term            |
| [`ShutdownCostParameter`](@ref)      | Shut-down cost        | `[device, t]` | Shut-down cost term           |
| [`FuelCostParameter`](@ref)          | Fuel price            | `[device, t]` | Fuel curve cost multiplier    |

### How Parameters Are Read

At each time step ``t``, the objective function reads from parameter containers. Each
parameter container has two arrays:

  - **`parameter_array`**: The raw value (e.g., slope in \$/MWh).
  - **`multiplier_array`**: A scaling factor (e.g., for unit conversion).

The effective value is: `parameter_array[name, t] * multiplier_array[name, t]`.

## Invariant vs Variant Objective

The optimization container maintains two separate objective expressions:

```mermaid
flowchart TD
    subgraph Build ["Model Build Time"]
        StaticCosts["Static costs\n(CostCurve, EnergyInputCurve)"]
        TVCosts["Time-varying costs\n(MarketBidCost with time series)"]
        StaticCosts --> InvExpr["Invariant Expression\n(fixed for all steps)"]
        TVCosts --> VarExpr["Variant Expression\n(rebuilt each step)"]
    end

    subgraph Solve ["Each Simulation Step"]
        Update["Update parameter\nvalues from new data"]
        Rebuild["Rebuild variant\nexpression"]
        Combine["Total Objective =\nInvariant + Variant"]
        Update --> Rebuild
        InvExpr --> Combine
        Rebuild --> Combine
    end
```

**Invariant expression:** Computed once during model construction. Contains cost terms
whose coefficients never change (e.g., a generator with a fixed heat rate curve). These
terms are added via [`add_cost_term_invariant!`](@ref) or
[`add_to_objective_invariant_expression!`](@ref).

**Variant expression:** Rebuilt at each simulation step when parameter values are updated.
Contains cost terms whose coefficients come from time-varying parameters. These terms are
added via [`add_cost_term_variant!`](@ref) or [`add_to_objective_variant_expression!`](@ref).

**Why the split?** In rolling-horizon simulations (e.g., [`EmulationModel`](@ref)), the model is
solved repeatedly with updated data. Invariant terms do not need to be recomputed, saving
time. Only variant terms are cleared and rebuilt with fresh parameter values.

## Time-Varying PWL: End-to-End Example

Consider a thermal generator `"gen1"` with a [`PowerSystems.MarketBidCost`](@extref) whose incremental offer
curves come from a time series. Here is the full flow:

### Step 1: Parameter Orchestration

POM runs this step during model construction. It is not part of IOM:

 1. Filters devices that have [`PowerSystems.MarketBidCost`](@extref).

 2. For each parameter type (slopes, breakpoints, cost-at-min, startup, shutdown):
    
      + Validates the cost data on each device.
      + Checks which devices have time series for that parameter.
      + Calls [`add_parameters!`](@ref) to create and populate the parameter container.

The slope and breakpoint containers are the types that the sense returns from
[`get_slope_parameter`](@ref) and [`get_breakpoint_parameter`](@ref).

### Step 2: Objective Function Construction

POM computes the units scaling multiplier of the curve. Then it calls
[`add_pwl_cost_term!`](@ref) with the multiplier, the sense, the device, the priced
variable type, the formulation type, and the time series curve. The driver reads the offset
data of the device once, from [`get_pwl_anchor_points`](@ref) and
[`get_pwl_offset_multipliers`](@ref). For each time step it checks the start of the curve
when [`has_pwl_offset`](@ref) is false, and calls [`add_pwl_cost_step!`](@ref):

 1. **Read data:** Fetches slopes and breakpoints from parameter arrays for device `"gen1"`
    at time ``t`` into preallocated buffers, and converts them to the system base.
 2. **Create variables:** Creates delta variables ``\delta_1, \delta_2, \ldots, \delta_n``
    of the type from [`get_block_variable`](@ref).
 3. **Add constraints:** Adds the linking constraint
    ``p = \sum \delta_k + P_{\min,\text{offset}}`` and the segment capacity constraints
    ``\delta_k \leq P_{k+1} - P_k`` through [`add_pwl_block_constraints!`](@ref).
 4. **Build cost:** Computes ``C = \sum m_k \cdot \delta_k \cdot \Delta t`` with the sign
    from [`get_objective_sign`](@ref).
 5. **Add to variant objective:** [`add_pwl_term_to_objective!`](@ref) adds the cost
    expression to the variant objective, because the slopes come from parameters.

### Step 3: Simulation Updates

In a rolling-horizon simulation:

 1. New time series data arrives (e.g., updated market prices).
 2. Parameter containers are updated with fresh slope and breakpoint values.
 3. The variant objective expression is cleared and rebuilt.
 4. The model is re-solved with the updated objective.

## Time-Varying Proportional Costs

Not all time-varying costs are piecewise linear. Some are simple proportional
(linear) costs that change over time. For example:

  - **Fuel cost:** A `EnergyInputCurve` with a time-varying fuel price.
  - **On-variable cost:** The cost at minimum generation from a [`PowerSystems.MarketBidCost`](@extref).
  - **Start-up / shut-down costs:** May vary by time step.

These use the scalar parameter types ([`FuelCostParameter`](@ref), a cost-at-min parameter type,
[`StartupCostParameter`](@ref), [`ShutdownCostParameter`](@ref)) and follow the same variant/invariant
pattern:

```mermaid
flowchart LR
    Check{"Is cost\ntime-varying?"}
    Check -->|"No"| Static["add_cost_term_invariant!\n(rate is a constant)"]
    Check -->|"Yes"| TV["add_cost_term_variant!\n(rate from parameter)"]
    Static --> InvObj["Invariant Objective"]
    TV --> VarObj["Variant Objective"]
```

For start-up and shut-down costs, the loops [`add_start_up_cost!`](@ref) and
[`add_shut_down_cost!`](@ref) call a per-device hook for each device. POM implements the
hook: it reads the operation cost of the device and selects the static function
([`add_start_up_cost_to_objective!`](@ref), [`add_shut_down_cost_to_objective!`](@ref)) or
the time-varying function ([`add_start_up_cost_time_series_to_objective!`](@ref),
[`add_shut_down_cost_time_series_to_objective!`](@ref)) by dispatch on the cost type.

For proportional costs (e.g., on-variable cost for thermal generators),
[`add_proportional_cost_maybe_time_variant!`](@ref) queries POM's [`proportional_cost`](@ref)
implementation at each time step and routes the result to the appropriate objective
expression.

## The IOM-POM Extension Pattern for Parameters

The parameter system follows an extension pattern where IOM orchestrates and POM
implements:

| Responsibility                         | IOM                                                            | POM                                                    |
|:-------------------------------------- |:-------------------------------------------------------------- |:------------------------------------------------------ |
| Define parameter types                 | Abstract parameter types, the sense interface                  | Concrete parameter types and cost senses               |
| Orchestrate parameter creation         | —                                                              | `process_cost_parameters!`                             |
| Validate device-specific constraints   | Generic validation                                             | Device-specific overloads (e.g., multi-start units)    |
| Populate parameter containers          | —                                                              | [`add_parameters!`](@ref) implementations              |
| Read parameters during objective build | [`add_pwl_cost_term!`](@ref), [`add_cost_term_variant!`](@ref) | PWL offset hooks                                       |
| Determine if cost is time-varying      | —                                                              | [`is_time_variant_proportional`](@ref) implementations |
| Extract proportional cost per step     | —                                                              | [`proportional_cost`](@ref) implementations            |

```mermaid
sequenceDiagram
    participant POM as POM
    participant IOM as IOM
    participant JuMP as JuMP Model

    Note over POM,JuMP: Model Construction
    POM->>POM: process_cost_parameters!(container, devices, model)
    POM->>POM: Validate cost data
    POM->>POM: Filter devices with time series
    POM->>IOM: Populate slope parameter container
    POM->>IOM: Populate breakpoint parameter container

    Note over POM,JuMP: Objective Construction
    POM->>IOM: add_pwl_cost_term!(sense, container, device, var, formulation, curve, multiplier)
    IOM->>POM: get_pwl_anchor_points, get_pwl_offset_multipliers (once)
    IOM->>IOM: add_pwl_cost_step! for each time step
    IOM->>IOM: Read slopes/breakpoints from parameters
    IOM->>JuMP: Create delta variables
    IOM->>JuMP: Add constraints
    IOM->>JuMP: Add cost to variant objective

    Note over POM,JuMP: Simulation Step Update
    POM->>IOM: Update parameter values
    IOM->>JuMP: Rebuild variant objective
```

This separation allows IOM to remain agnostic about specific device types while POM
provides the domain knowledge needed to populate parameters and route costs correctly.
