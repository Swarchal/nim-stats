# nimstats

Statistics for Nim, built on [num](https://github.com/Swarchal/nim-num)
arrays in the way SciPy's stats module is built on NumPy.

`num` already covers `mean`, `variance`, `std`, `median`, `quantile`,
`percentile`, `iqr`, `zscore`, `cov` and `corr`; nimstats adds what it does
not have.

```nim
import num, nimstats

let data = toNDArray(@[2.5, 3.1, 4.7, 1.2, 9.8, 3.1])
echo geometricMean(data)
echo spearmanCorrelation(data, data * 2.0)
echo normalCdf(linspace(-2.0, 2.0, 5))   # distributions are vectorised
# array([0.0227501, 0.158655, 0.5, 0.841345, 0.97725])
echo studentTQuantile(0.975, 10.0)       # ...and work on plain floats too

let outcome = independentTTest(data, data + 1.0, alternative = less)
echo outcome.statistic, " ", outcome.pValue
```

## Contents

| Module | Procs |
| --- | --- |
| `descriptive` | `medianAbsoluteDeviation`, `mode`, `multimode`, `weightedMean`, `geometricMean`, `harmonicMean`, `trimmedMean`, `skewness`, `kurtosis`, `rankData` |
| `correlation` | `spearmanCorrelation`, `kendallTau` |
| `distributions` | pdf/cdf/survival/quantile for normal, Student's t, chi-squared, F, uniform, exponential; pmf/cdf/survival for binomial, Poisson. Each accepts a scalar or an `NDArray` |
| `hypothesis` | `oneSampleTTest`, `independentTTest` (Welch or Student), `pairedTTest`, `chiSquaredGoodnessOfFit`, `chiSquaredIndependence`, `expectedFrequencies`, `mannWhitneyU`, `oneWayAnova`, `pearsonTest`, `spearmanTest`. Return a `HypothesisTestResult` (statistic, p-value, degrees of freedom); `oneWayAnova` returns an `AnovaResult` |
| `special` | `regularizedLowerIncompleteGamma`, `regularizedUpperIncompleteGamma`, `regularizedIncompleteBeta`, `logBeta` |

Descriptive and correlation procs take `NDArray[T]` for any numeric `T` and
work over the whole array. As in `num`, NaN propagates; invalid input raises
`ValueError`.

## Development

```sh
nimble test   # tests compare against values from scipy.stats
nph src tests # format
```
