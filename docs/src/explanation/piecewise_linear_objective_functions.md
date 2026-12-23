# Piecewise Linear Cost Functions

```@meta
CurrentModule = InfrastructureOptimizationModels
```

## What Is a Piecewise Linear Cost Function?

In power systems, the cost to produce electricity from a generator is rarely a straight
line. As you push a generator harder, the marginal cost of each additional MW often
changes. A **piecewise linear (PWL)** cost function approximates this curve by connecting
a series of straight-line segments between breakpoints.

For example, a generator might have the following cost structure:

| Power Output (MW) | Marginal Cost (\$/MWh) |
|:-----------------:|:----------------------:|
| 50 (min)          | 20                     |
| 100               | 25                     |
| 150               | 35                     |
| 200 (max)         | 50                     |

This means the first 50 MW above minimum costs \$20/MWh, the next 50 MW costs \$25/MWh,
and so on. The total cost is the sum of the cost of each segment.

This package provides **two formulations** for encoding such curves into a JuMP
optimization model. Both express an operating point and its cost as a point on a piecewise
linear curve connecting breakpoints
``(P_0, C_0), (P_1, C_1), \ldots, (P_n, C_n)``, but they approach the problem differently.

## How IOM and POM Work Together

InfrastructureOptimizationModels (IOM) provides the **mathematical formulations** — the
variables, constraints, and expressions that encode a PWL curve into JuMP. It does not
decide which cost type applies to which device.

PowerOperationsModels (POM) provides the **device-specific routing** — it knows that a
[`PowerSystems.ThermalGen`](@extref) with [`PowerSystems.MarketBidCost`](@extref) should use the delta formulation, or that a
[`PowerSystems.RenewableDispatch`](@extref) with [`InfrastructureSystems.CostCurve`](@extref)`{`[`InfrastructureSystems.PiecewisePointCurve`](@extref)`}` should use the lambda
formulation.

```mermaid
flowchart LR
    subgraph PSY ["PowerSystems (PSY)"]
        CC["CostCurve / EnergyInputCurve"]
        MBC["MarketBidCost"]
        IEC["ImportExportCost"]
    end

    subgraph POM ["PowerOperationsModels (POM)"]
        Route["Route cost type\nto formulation"]
        Params["Populate parameters\n(device-specific)"]
    end

    subgraph IOM ["InfrastructureOptimizationModels (IOM)"]
        Lambda["Lambda Formulation\n(convex combination)"]
        Delta["Delta Formulation\n(block variables)"]
        Obj["JuMP Objective"]
    end

    CC --> Route
    MBC --> Route
    IEC --> Route
    Route --> Lambda
    Route --> Delta
    Route --> Params
    Params --> Delta
    Lambda --> Obj
    Delta --> Obj
```

**In short:**

  - **POM decides** which formulation to use for each device and cost type.
  - **IOM builds** the JuMP variables, constraints, and objective expressions.
  - Cost data comes from **PSY** ([`PowerSystems.jl`](@extref PowerSystems :doc:`index`)) components.

## Lambda Formulation (Convex Combination)

Used by [`InfrastructureSystems.CostCurve`](@extref) and `EnergyInputCurve` backed by [`InfrastructureSystems.PiecewisePointCurve`](@extref).

The lambda formulation assigns a weight ``\lambda_i`` to each **breakpoint**. The
operating point and cost are expressed as a weighted average of the breakpoint values.
Think of it as saying: "The generator is operating at a mix of these known cost points."

### Visual Intuition

```mermaid
graph TD
    subgraph "Lambda Formulation"
        direction TB
        A["Breakpoints: (P₀,C₀), (P₁,C₁), ..., (Pₙ,Cₙ)"]
        B["Weights: λ₀, λ₁, ..., λₙ"]
        C["Power: p = Σ λᵢ Pᵢ"]
        D["Cost: C(p) = Σ λᵢ C(Pᵢ)"]
        E["Constraint: Σ λᵢ = 1"]
        A --> B
        B --> C
        B --> D
        B --> E
    end
```

### Formulation

Given ``n + 1`` breakpoints with power levels ``P_0, \ldots, P_n`` and costs
``C(P_0), \ldots, C(P_n)``:

**Variables:**

```math
\lambda_i \in [0, 1], \quad i = 0, 1, \ldots, n
```

**Constraints:**

```math
\begin{aligned}
p &= \sum_{i=0}^{n} \lambda_i \, P_i && \text{(linking)} \\
C(p) &= \sum_{i=0}^{n} \lambda_i \, C(P_i) && \text{(cost)} \\
\sum_{i=0}^{n} \lambda_i &= u && \text{(normalization, } u \text{ = on-status)} \\
\text{at most two adjacent } &\lambda_i \text{ may be nonzero} && \text{(adjacency)}
\end{aligned}
```

### Adjacency Enforcement

The adjacency condition keeps the operating point on a single line segment. For
**convex** cost curves (where each segment is more expensive than the last), the
optimizer naturally satisfies this condition — no extra constraints are needed.

For **non-convex** cost curves, an
[SOS2 constraint](https://en.wikipedia.org/wiki/Special_ordered_set) is added to
enforce adjacency explicitly. This requires solver support for SOS2, and effectively
introduces additional branching in the solver.

### Compact Form

When the power variable represents output above minimum generation
([`PowerSimulations.PowerAboveMinimumVariable`](@extref)), a compact variant adjusts the linking constraint to
include a ``P_{\min}`` offset:

```math
\sum_{i=0}^{n} \lambda_i \, P_i = p + P_{\min} \cdot u
```

### Variables and Constraints

| Container Type                                       | Description                                  |
|:---------------------------------------------------- |:-------------------------------------------- |
| [`PiecewiseLinearCostVariable`](@ref)                | Lambda weights ``\lambda_i \in [0, 1]``      |
| [`PiecewiseLinearCostConstraint`](@ref)              | Links power variable to weighted breakpoints |
| [`PiecewiseLinearCostNormalizationConstraint`](@ref) | Ensures ``\sum \lambda_i = u``               |

### Public API

| Function                                    | Role                                                        |
|:------------------------------------------- |:----------------------------------------------------------- |
| [`add_pwl_linking_constraint!`](@ref)       | Links power variable to weighted breakpoints                |
| [`add_pwl_normalization_constraint!`](@ref) | Ensures ``\sum \lambda_i = u``                              |
| [`add_pwl_sos2_constraint!`](@ref)          | Adds SOS2 adjacency for non-convex curves                   |
| [`add_manual_sos2_constraint!`](@ref)       | Adds SOS2 adjacency with binaries, so MILP duals work       |
| [`add_variable_cost_to_objective!`](@ref)   | Entry point — orchestrates variables, constraints, and cost |

## Delta Formulation (Incremental / Block)

Used by POM for offer curves such as [`PowerSystems.MarketBidCost`](@extref) and [`PowerSystems.ImportExportCost`](@extref), and for
[`InfrastructureSystems.CostCurve`](@extref)`{TimeSeriesPiecewiseIncrementalCurve}`.

The delta formulation assigns a variable ``\delta_k`` to each **segment**, representing
how much of that segment has been used. Think of it as filling buckets: fill the cheapest
bucket first, then the next cheapest, and so on.

### Visual Intuition

```mermaid
graph TD
    subgraph "Delta Formulation"
        direction TB
        A["Segments with slopes: m₁, m₂, ..., mₙ"]
        B["Delta variables: δ₁, δ₂, ..., δₙ"]
        C["Power: p = Σ δₖ + Pmin"]
        D["Cost: C(p) = Σ mₖ × δₖ"]
        E["Capacity: δₖ ≤ Pₖ₊₁ - Pₖ"]
        A --> B
        B --> C
        B --> D
        B --> E
    end
```

### Formulation

Given ``n`` segments with breakpoints ``P_0, \ldots, P_n`` and marginal costs (slopes)
``m_k = \frac{C(P_k) - C(P_{k-1})}{P_k - P_{k-1}}``:

**Variables:**

```math
\delta_k \geq 0, \quad k = 1, \ldots, n
```

**Constraints:**

```math
\begin{aligned}
p &= \sum_{k=1}^{n} \delta_k + P_{\min,\text{offset}} && \text{(linking)} \\
\delta_k &\leq P_k - P_{k-1} && \text{(segment capacity)} \\
C(p) &= \sum_{k=1}^{n} m_k \, \delta_k && \text{(cost)}
\end{aligned}
```

### Convexity Advantage

For convex cost curves (``m_1 \leq m_2 \leq \cdots \leq m_n``), the fill-order
condition is automatically satisfied. A cost-minimizing optimizer fills cheap segments
before expensive ones, so no SOS2 constraints or binary variables are needed. This is
the common case in power systems, where generator marginal costs are typically
increasing.

### Cost Senses

IOM does not know whether a curve prices supply or demand. A **cost sense** carries that
difference. A sense is a subtype of [`AbstractPiecewiseLinearCostSense`](@ref). A domain
package such as POM defines the concrete senses and the concrete parameter, variable and
constraint types that go with them. For example, POM defines an incremental sense for
power produced, a decremental sense for power consumed, and a cost curve sense for a plain
cost curve that is not an offer. IOM defines only the abstract types and the interface below.

A sense implements six functions:

| Function                             | Returns                                                        |
|:------------------------------------ |:-------------------------------------------------------------- |
| [`get_slope_parameter`](@ref)        | The slope parameter type                                       |
| [`get_breakpoint_parameter`](@ref)   | The breakpoint parameter type                                  |
| [`get_block_variable`](@ref)         | The block (``\delta_k``) variable type                         |
| [`get_block_constraint`](@ref)       | The linking constraint type                                    |
| [`get_block_width_constraint`](@ref) | The width constraint type that pairs with a linking type       |
| [`get_objective_sign`](@ref)         | `OBJECTIVE_FUNCTION_POSITIVE` or `OBJECTIVE_FUNCTION_NEGATIVE` |

A positive sign marks a cost that the optimizer minimizes, so the curve must be convex.
A negative sign marks a benefit, so the curve must be concave.
[`validate_pwl_cost_data`](@ref) returns whether a curve has the curvature that its sense
needs. The domain package throws the error, because only it knows the component.

A linking row with no offset needs a curve that starts at the anchor point of the
component. The driver checks this at each time step. When [`has_pwl_offset`](@ref) is
false, it calls [`validate_pwl_breakpoints_data`](@ref) and throws `ArgumentError` for a
curve that does not start at the anchor point.

A sense can also override two hooks. Each has a default.

  - [`get_pwl_block_key`](@ref) and [`get_pwl_link_key`](@ref) set the container keys
    of the block variables and of the linking rows. A sense can add a prefix to the key.
  - [`add_pwl_term_to_objective!`](@ref) adds the cost term to the production cost
    expression and to the invariant or variant objective.

### Variables and Constraints

| Container Type                                        | Description                            |
|:----------------------------------------------------- |:-------------------------------------- |
| [`AbstractPiecewiseLinearSlopeParameter`](@ref)       | Slopes of the time-varying curve       |
| [`AbstractPiecewiseLinearBreakpointParameter`](@ref)  | Breakpoints of the time-varying curve  |
| [`AbstractPiecewiseLinearBlockVariable`](@ref)        | Delta variables of a sense             |
| [`AbstractPiecewiseLinearBlockConstraint`](@ref)      | Linking constraint of a sense          |
| [`AbstractPiecewiseLinearBlockWidthConstraint`](@ref) | Segment capacity constraint of a sense |

### Public API

| Function                                | Role                                                         |
|:--------------------------------------- |:------------------------------------------------------------ |
| [`add_pwl_cost_term!`](@ref)            | Driver. Adds the cost term of a component for each time step |
| [`add_pwl_cost_step!`](@ref)            | Adds the term of one component at one time step              |
| [`add_pwl_block_constraints!`](@ref)    | Low-level linking and width constraint builder               |
| [`get_pwl_data`](@ref)                  | Breakpoints and slopes on the system base                    |
| [`get_raw_pwl_data`](@ref)              | Breakpoints and slopes as stored                             |
| [`is_nontrivial_curve`](@ref)           | Tells a real curve from the zero placeholder curve           |
| [`add_pwl_variables_delta!`](@ref)      | Creates ``n`` delta variables per time step                  |
| [`get_pwl_cost_expression_delta`](@ref) | Builds ``\sum m_k \, \delta_k``                              |

[`add_pwl_cost_term!`](@ref) takes the component, the priced variable type, the formulation type,
the curve, and the units scaling multiplier. The domain package computes the multiplier: it
is the system base power in the power units of the curve. A static curve gives a term in
the invariant objective. A time series curve reads the slope and breakpoint parameters and
gives a term in the variant objective.

The driver reads the offset data of the linking row once for each component, from three
hooks that the domain package implements:

  - [`get_pwl_anchor_points`](@ref) gives one anchor point for each time step. The anchor
    point is the power that the priced variable measures from.
  - [`get_pwl_offset_multipliers`](@ref) gives one multiplier for each time step. A
    multiplier is a number, or a JuMP variable such as a commitment variable. A zero
    multiplier gives a row with no offset.
  - [`has_pwl_offset`](@ref) tells if the linking row carries the start of the curve.

The offset of the linking row is ``(P_0 - P_{\text{anchor}}) \cdot \text{multiplier}``. [`update_pwl_offset!`](@ref) moves a row to a new first breakpoint between solves;
it is not exported.

## Comparison

|                      | Lambda (``\lambda``)                                             | Delta (``\delta``)                                             |
|:-------------------- |:---------------------------------------------------------------- |:-------------------------------------------------------------- |
| **Thinks about**     | Breakpoints (the dots)                                           | Segments (the lines)                                           |
| **Variables**        | ``n + 1`` (one per breakpoint)                                   | ``n`` (one per segment)                                        |
| **Output equation**  | ``p = \sum \lambda_i \, P_i``                                    | ``p = \sum \delta_k + P_{\min}``                               |
| **Cost equation**    | ``C = \sum \lambda_i \, C(P_i)``                                 | ``C = \sum m_k \, \delta_k``                                   |
| **Adjacency rule**   | Must be enforced explicitly (SOS2)                               | Often automatic (convex case)                                  |
| **Binary variables** | Usually needed (non-convex)                                      | Often not needed (convex case)                                 |
| **Used by**          | [`InfrastructureSystems.CostCurve`](@extref), `EnergyInputCurve` | Static and time series incremental curves (market bids in POM) |

## When Does the Choice Matter?

For **convex** cost functions — where each segment costs more than the last — the delta
formulation is typically simpler and faster. The optimizer fills cheap segments first on
its own, so no extra adjacency constraints are needed. This is the common case in power
systems.

For **non-convex** cost functions — where a segment might be cheaper than the one before
it — both formulations need additional constraints (SOS2 or binary variables) to force
the correct ordering. In that case the lambda formulation is the traditional choice.

## Cost Type Routing

The following table summarizes which cost data types route to which PWL formulation:

| Cost Data Type                                                                                                 | Formulation        | Notes                                                                     |
|:-------------------------------------------------------------------------------------------------------------- |:------------------ |:------------------------------------------------------------------------- |
| [`InfrastructureSystems.CostCurve`](@extref)`{`[`InfrastructureSystems.PiecewisePointCurve`](@extref)`}`       | Lambda             | Direct (x, y) breakpoints                                                 |
| `EnergyInputCurve{`[`InfrastructureSystems.PiecewisePointCurve`](@extref)`}`                                   | Lambda             | Fuel consumption curve x fuel price                                       |
| [`InfrastructureSystems.CostCurve`](@extref)`{`[`InfrastructureSystems.PiecewiseIncrementalCurve`](@extref)`}` | Lambda (converted) | Converted to [`InfrastructureSystems.PiecewisePointCurve`](@extref) first |
| [`InfrastructureSystems.CostCurve`](@extref)`{`[`InfrastructureSystems.PiecewiseAverageCurve`](@extref)`}`     | Lambda (converted) | Converted to [`InfrastructureSystems.PiecewisePointCurve`](@extref) first |
| [`PowerSystems.MarketBidCost`](@extref) (offer curves)                                                         | Delta              | Routed by POM; supports time-varying                                      |
| [`PowerSystems.ImportExportCost`](@extref) (offer curves)                                                      | Delta              | Routed by POM                                                             |
| [`InfrastructureSystems.CostCurve`](@extref)`{TimeSeriesPiecewiseIncrementalCurve}`                            | Delta              | Time-series-backed; always time-varying; POM cost curve sense             |

```mermaid
flowchart TD
    CostType{"What type of\ncost data?"}

    CostType -->|"PiecewisePointCurve\n(breakpoints with costs)"| Lambda["Lambda Formulation"]
    CostType -->|"PiecewiseIncrementalCurve\n(slopes)"| Convert["Convert to\nPiecewisePointCurve"]
    CostType -->|"MarketBidCost /\nImportExportCost"| Delta["Delta Formulation"]
    CostType -->|"TimeSeriesPiecewise-\nIncrementalCurve"| DeltaTS["Delta Formulation\n(time-varying)"]

    Convert --> Lambda

    Lambda --> InvObj["Invariant Objective\n(computed once)"]
    Delta -->|"Static curves"| InvObj
    Delta -->|"Time-varying curves"| VarObj["Variant Objective\n(rebuilt each step)"]
    DeltaTS --> VarObj
```

## The IOM-POM Boundary

The following diagram shows where IOM's responsibility ends and POM's begins:

```mermaid
flowchart TB
    subgraph POM ["POM (PowerOperationsModels)"]
        A1["Detect cost type on device"]
        A2["Validate cost data and implement\nthe offset hooks of the device"]
        A3["Populate parameter containers\n(slopes, breakpoints per time step)"]
        A4["Define the cost senses\nand implement proportional_cost\nfor each device type"]
        A5["Override objective_function_multiplier\n(e.g., -1 for loads)"]
    end

    subgraph IOM ["IOM (InfrastructureOptimizationModels)"]
        B1["Create PWL variables\n(lambda or delta)"]
        B2["Add linking and capacity\nconstraints"]
        B3["Build cost expressions"]
        B4["Route to invariant or\nvariant objective"]
        B5["add_pwl_cost_term!\n(driver)"]
    end

    A1 --> B5
    A2 --> B5
    B5 --> B1
    A3 -. "time-varying curves only" .-> B5
    B1 --> B2
    B2 --> B3
    A4 --> B3
    A5 --> B3
    B3 --> B4
```

**IOM provides:**

  - Mathematical formulations (lambda, delta)
  - PWL variable and constraint creation
  - Objective expression building
  - The PWL driver [`add_pwl_cost_term!`](@ref) and the sense interface it calls

**POM provides:**

  - The concrete cost senses and their parameter, variable and constraint types
  - The curve and the units scaling multiplier of each device, and the offset hooks
  - Device-specific cost routing ([`add_variable_cost_to_objective!`](@ref) overloads)
  - Parameter population ([`add_parameters!`](@ref) implementations)
  - Cost term extraction ([`proportional_cost`](@ref) implementations)
  - Objective sign/multiplier overrides

## Incremental Interpolation (General PWL Approximation)

In addition to cost functions, the package provides a general-purpose incremental
(delta) method for approximating arbitrary nonlinear functions as piecewise linear. This
is used for PWL approximation of constraints (e.g., loss functions, quadratic terms).

### Formulation

Given breakpoints ``(x_1, y_1), \ldots, (x_{n+1}, y_{n+1})`` where ``y_i = f(x_i)``,
and interpolation variables ``\delta_i \in [0, 1]`` with binary ordering variables
``z_i \in \{0, 1\}``:

```math
\begin{aligned}
x &= x_1 + \sum_{i=1}^{n} \delta_i \, (x_{i+1} - x_i) \\
y &= y_1 + \sum_{i=1}^{n} \delta_i \, (y_{i+1} - y_i) \\
z_i &\geq \delta_{i+1}, \quad z_i \leq \delta_i \quad \text{(ordering)}
\end{aligned}
```

The ordering constraints ensure segments are filled sequentially: ``\delta_1`` must be
filled before ``\delta_2`` can begin.

### Public API

| Function                                          | Role                                   |
|:------------------------------------------------- |:-------------------------------------- |
| [`add_sparse_pwl_interpolation_variables!`](@ref) | Creates ``\delta`` and ``z`` variables |
