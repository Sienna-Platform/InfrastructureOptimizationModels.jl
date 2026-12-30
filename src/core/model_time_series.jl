# The series a decision model reads: the stored forecast of an owner, or its static series.
const DecisionSeriesType = Union{IS.Deterministic, IS.SingleTimeSeries}

"""
The time series of a model. `T` is the stored time series type that the model reads.
`parameters` is `IS.ForecastParameters` for a model that reads windows. It is
`IS.StaticTimeSeriesParameters` for a model that does not read windows.
"""
struct ModelTimeSeries{T, P <: IS.AbstractTimeSeriesParameters}
    parameters::P
end

ModelTimeSeries{T}(parameters::P) where {T, P <: IS.AbstractTimeSeriesParameters} =
    ModelTimeSeries{T, P}(parameters)

get_time_series_type(::ModelTimeSeries{T}) where {T} = T
get_time_series_parameters(time_series::ModelTimeSeries) = time_series.parameters
