## Simulation and resampling: random samples, bootstrap confidence
## intervals, permutation tests and goodness of fit to a distribution.
##
## Results are random. num's seed makes them reproducible.
##
## Run with: nim r examples/example6_resampling.nim

import std/strformat
import num, nimstats

seed(2024)

# Random samples from any distribution.
let simulatedIncomes = gammaSample(500, shape = 2.0, scale = 15_000.0)
echo &"simulated incomes: mean {mean(simulatedIncomes):.0f} (expected 30000), " &
  &"skewness {skewness(simulatedIncomes):.2f}"

# Does the simulated sample look like the distribution it came from?
let gammaCdf = proc(value: float): float =
  gammaCdf(value, 2.0, 15_000.0)
let fit = kolmogorovSmirnovTest(simulatedIncomes, gammaCdf)
echo &"Kolmogorov-Smirnov against Gamma(2, 15000): D = {fit.statistic:.4f}, " &
  &"p = {fit.pValue:.3f}"
let normalFit = shapiroWilk(simulatedIncomes)
echo &"Shapiro-Wilk normality: p = {normalFit.pValue:.2e} (clearly not normal)"

# Bootstrap: a confidence interval for the median, which has no simple
# formula.
let householdSizes = toNDArray(
  @[1.0, 2.0, 2.0, 3.0, 4.0, 2.0, 1.0, 5.0, 3.0, 2.0, 6.0, 2.0, 3.0, 1.0, 4.0]
)
let medianOf = proc(values: NDArray[float]): float =
  median(values)
let bootstrap = bootstrapConfidenceInterval(
  householdSizes, medianOf, intervalMethod = biasCorrectedAcceleratedInterval
)
echo &"\nmedian household size {median(householdSizes)}, " &
  &"95% BCa interval ({bootstrap.lower}, {bootstrap.upper})"

# Permutation test: is the difference in means larger than reshuffling the
# group labels would produce?
let control = toNDArray(@[18.2, 20.1, 17.6, 19.4, 21.0, 18.8, 19.9])
let treated = toNDArray(@[21.4, 23.0, 20.2, 22.8, 24.1, 21.9])
let differenceInMeans = proc(first, second: NDArray[float]): float =
  mean(first) - mean(second)
let permutation = permutationTest(treated, control, differenceInMeans)
echo &"\ndifference in means = {permutation.statistic:.2f}, " &
  &"permutation p = {permutation.pValue:.4f}"
echo &"  (from {permutation.nullDistribution.size} relabellings; " &
  &"t-test p = {independentTTest(treated, control).pValue:.4f})"

# Two samples from different distributions.
let first = normalSample(200, 0.0, 1.0)
let second = studentTSample(200, 2.0)
let twoSample = twoSampleKolmogorovSmirnov(first, second)
echo &"\nNormal vs t(2) samples: D = {twoSample.statistic:.3f}, p = {twoSample.pValue:.3f}"
