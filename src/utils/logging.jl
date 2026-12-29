
"""
Log group (`:CostFunctionsConstructor`) for cost-function and objective-term construction
log messages.
"""
const LOG_GROUP_COST_FUNCTIONS = :CostFunctionsConstructor
const LOG_GROUP_TYPE_REGISTRATIONS = :TypeRegistrations
"""
Log group (`:FeedforwardConstructor`) for feedforward construction log messages.
"""
const LOG_GROUP_FEEDFORWARDS_CONSTRUCTION = :FeedforwardConstructor
"""
Log group (`:BranchConstructor`) for branch model construction log messages.
"""
const LOG_GROUP_BRANCH_CONSTRUCTIONS = :BranchConstructor
"""
Log group (`:ServicesConstructor`) for [`ServiceModel`](@ref) construction log messages.
"""
const LOG_GROUP_SERVICE_CONSTUCTORS = :ServicesConstructor
const LOG_GROUP_MODELS_VALIDATION = :ModelValidation
"""
Log group (`:OptimizationContainer`) for [`OptimizationContainer`](@ref) lifecycle and
container-access log messages.
"""
const LOG_GROUP_OPTIMIZATION_CONTAINER = :OptimizationContainer
"""
Log group (`:InitialConditionsBuild`) for initial-condition construction and update log
messages.
"""
const LOG_GROUP_BUILD_INITIAL_CONDITIONS = :InitialConditionsBuild
"""
Log group (`:NetworkConstructor`) for [`AbstractNetworkModel`](@ref) construction log
messages.
"""
const LOG_GROUP_NETWORK_CONSTRUCTION = :NetworkConstructor
const LOG_GROUP_MODEL_STORE = :ModelStore
const LOG_GROUP_OUTPUTS = :Outputs
const LOG_GROUP_SIMULATION_STORE = :SimulationStore
