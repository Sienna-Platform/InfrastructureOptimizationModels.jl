"""
Minimal mock for AbstractOptimizationContainer.
Implements only the interface required by ModelInternal tests.
"""

struct MockContainer <: IOM.AbstractOptimizationContainer
    constraints::Dict{Symbol, Any}
end

# Convenience constructor
MockContainer() = MockContainer(Dict{Symbol, Any}())
