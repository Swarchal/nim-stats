## Distributions estimated from a sample: the empirical cumulative
## distribution function and a Gaussian kernel density estimate.
##
## ```nim
## let sample = toNDArray(@[2.1, 3.4, 1.9, 5.6, 4.4, 3.3])
## let cdf = empiricalCdf(sample)
## echo cdf.evaluate(3.0)                  # the fraction of values <= 3
##
## let density = gaussianKde(sample)
## echo density.evaluate(linspace(0.0, 8.0, 9))
## echo density.integrateBetween(2.0, 4.0)
## ```
##
## Both are built once from the sample and then evaluated at any points.
## The sample is 1-d (a multi-dimensional array is flattened). A NaN in the
## sample raises a `ValueError`, since it would make every later evaluation
## NaN; remove missing values first with `dropNaN`. Evaluating at a NaN
## point gives NaN.

import std/math
import num
import ./[distributions, validation]

type
  EmpiricalCdf* = object
    ## The fraction of the sample at or below each value. Like the `cdf` of
    ## `scipy.stats.ecdf`'s result.
    values*: NDArray[float] ## the distinct sample values, ascending
    probabilities*: NDArray[float] ## the cdf at each of `values`
    sortedSample: NDArray[float]

  BandwidthMethod* = enum
    ## The rule that sets the kernel width from the sample size, as
    ## `scipy.stats.gaussian_kde`'s `bw_method`.
    scottBandwidth ## n^(-1/5)
    silvermanBandwidth ## (3n / 4)^(-1/5)

  GaussianKde* = object
    ## A kernel density estimate: the average of normal densities centred on
    ## the sample values. Like `scipy.stats.gaussian_kde` for 1-d data.
    sample*: NDArray[float]
    bandwidthFactor*: float
      ## the kernel standard deviation as a multiple of the sample's
    kernelStandardDeviation*: float

proc requireNoNaN(sample: NDArray[float], procName: string) =
  if hasNaN(sample):
    raise newException(
      ValueError, procName & " of a sample with NaN; remove it first with dropNaN"
    )

# ---------------------------------------------------------------------------
# Empirical cdf
# ---------------------------------------------------------------------------

proc empiricalCdf*[T: SomeNumber](sample: NDArray[T]): EmpiricalCdf =
  ## The empirical cdf of `sample`: a step function rising by 1/n at each
  ## value. Matches `scipy.stats.ecdf(sample).cdf`.
  let sampleValues = sample.astype(float).flatten()
  requireAtLeast(sampleValues, 1, "empiricalCdf")
  requireNoNaN(sampleValues, "empiricalCdf")
  let (distinctValues, counts) = uniqueCounts(sampleValues)
  result.values = distinctValues
  result.probabilities = cumsum(counts).astype(float) / float(sampleValues.size)
  result.sortedSample = sortedArray(sampleValues)

proc evaluate*(cdf: EmpiricalCdf, point: float): float =
  ## The fraction of the sample at or below `point`.
  if point.isNaN:
    return NaN
  let countAtOrBelow = searchsorted(cdf.sortedSample, point, side = Side.right)
  result = float(countAtOrBelow) / float(cdf.sortedSample.size)

proc evaluate*[T: SomeNumber](cdf: EmpiricalCdf, points: NDArray[T]): NDArray[float] =
  ## The fraction of the sample at or below each point.
  result = points.astype(float).map(proc(point: float): float = cdf.evaluate(point))

proc survival*(cdf: EmpiricalCdf, point: float): float =
  ## The fraction of the sample above `point`.
  result = 1.0 - cdf.evaluate(point)

proc survival*[T: SomeNumber](cdf: EmpiricalCdf, points: NDArray[T]): NDArray[float] =
  ## The fraction of the sample above each point.
  result = 1.0 - cdf.evaluate(points)

# ---------------------------------------------------------------------------
# Gaussian kernel density estimate
# ---------------------------------------------------------------------------

proc gaussianKde*[T: SomeNumber](
    sample: NDArray[T], bandwidthFactor: float
): GaussianKde =
  ## A Gaussian kernel density estimate whose kernels have standard
  ## deviation `bandwidthFactor` times the sample standard deviation. Matches
  ## `scipy.stats.gaussian_kde(sample, bw_method=bandwidthFactor)`.
  ##
  ## Raises a `ValueError` for fewer than 2 values, a constant sample or a
  ## bandwidth factor that is not positive.
  let sampleValues = sample.astype(float).flatten()
  requireAtLeast(sampleValues, 2, "gaussianKde")
  requireNoNaN(sampleValues, "gaussianKde")
  if not (bandwidthFactor > 0.0) or bandwidthFactor == Inf:
    raise newException(
      ValueError, "gaussianKde requires a positive bandwidth factor, got " &
        $bandwidthFactor,
    )
  let sampleStandardDeviation = std(sampleValues, ddof = 1)
  if sampleStandardDeviation == 0.0:
    raise newException(ValueError, "gaussianKde of a sample whose values are all equal")
  result.sample = sampleValues
  result.bandwidthFactor = bandwidthFactor
  result.kernelStandardDeviation = bandwidthFactor * sampleStandardDeviation

proc gaussianKde*[T: SomeNumber](
    sample: NDArray[T], bandwidthMethod = scottBandwidth
): GaussianKde =
  ## A Gaussian kernel density estimate with the bandwidth chosen by
  ## `bandwidthMethod`. Matches `scipy.stats.gaussian_kde(sample,
  ## bw_method="scott")` or `"silverman"`.
  ##
  ## Raises a `ValueError` for fewer than 2 values or a constant sample.
  let sampleSize = float(sample.size)
  var bandwidthFactor: float
  case bandwidthMethod
  of scottBandwidth:
    bandwidthFactor = pow(sampleSize, -0.2)
  of silvermanBandwidth:
    bandwidthFactor = pow(sampleSize * 3.0 / 4.0, -0.2)
  result = gaussianKde(sample, bandwidthFactor)

proc evaluate*(density: GaussianKde, point: float): float =
  ## The estimated density at `point`.
  result = 0.0
  for value in density.sample:
    result += normalPdf(point, value, density.kernelStandardDeviation)
  result /= float(density.sample.size)

proc evaluate*[T: SomeNumber](
    density: GaussianKde, points: NDArray[T]
): NDArray[float] =
  ## The estimated density at each point.
  result =
    points.astype(float).map(proc(point: float): float = density.evaluate(point))

proc integrateBetween*(density: GaussianKde, lower, upper: float): float =
  ## The estimated probability between `lower` and `upper`, which may be
  ## infinite. Matches `scipy.stats.gaussian_kde.integrate_box_1d`.
  result = 0.0
  for value in density.sample:
    result +=
      normalCdf(upper, value, density.kernelStandardDeviation) -
      normalCdf(lower, value, density.kernelStandardDeviation)
  result /= float(density.sample.size)
