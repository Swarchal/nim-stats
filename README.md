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
| `descriptive` | `medianAbsoluteDeviation`, `mode`, `multimode`, `weightedMean`, `geometricMean`, `harmonicMean`, `trimmedMean`, `skewness`, `kurtosis` (each over the whole array or along an `axis`), `rankData` |
| `correlation` | `spearmanCorrelation`, `kendallTau` (O(n log n)) |
| `distributions` | pdf/cdf/survival/quantile for normal, Student's t, chi-squared, F, gamma, beta, log-normal, Weibull, Cauchy, uniform, exponential; pmf/cdf/survival for binomial, Poisson, negative binomial, geometric, hypergeometric. Each accepts a scalar or an `NDArray` |
| `hypothesis` | t-tests (`oneSampleTTest`, `independentTTest`, `pairedTTest`); `chiSquaredGoodnessOfFit`, `chiSquaredIndependence`, `fisherExact`; rank tests (`mannWhitneyU`, `wilcoxonSignedRank`, `kruskalWallis`); `oneWayAnova`; equal variances (`leveneTest`, `bartlettTest`); normality and fit (`shapiroWilk`, `kolmogorovSmirnovTest`, `twoSampleKolmogorovSmirnov`); correlation tests (`pearsonTest`, `spearmanTest`, `kendallTauTest`); `adjustPValues` (Bonferroni, Holm, Benjamini-Hochberg). Exact p-values where scipy uses them |
| `intervals` | `meanConfidenceInterval`, `meanDifferenceConfidenceInterval`, `pairedMeanDifferenceConfidenceInterval`, `pearsonConfidenceInterval` |
| `effectsize` | `cohensD`, `hedgesG`, `etaSquared`, `rankBiserialCorrelation` |
| `regression` | `linearRegression` (like `linregress`), `ordinaryLeastSquares` (like statsmodels OLS) |
| `sampling` | random samples from each distribution (seeded by `num.seed`), `bootstrapConfidenceInterval` (percentile, basic, BCa), `permutationTest`, `pairedPermutationTest` |
| `arrayutils` | `dropNaN`, `dropNaNPairs`, `reduceAlongAxis` |
| `kolmogorov` | `kolmogorovSmirnovSurvival`, `smirnovSurvival` (the KS null distributions) |
| `special` | `regularizedLowerIncompleteGamma`, `regularizedUpperIncompleteGamma`, `regularizedIncompleteBeta`, `logBeta` |

Procs take `NDArray[T]` for any numeric `T`. As in `num`, NaN propagates;
to ignore missing values, as scipy's `nan_policy="omit"` does, remove them
first with `dropNaN` or `dropNaNPairs`. Invalid input raises `ValueError`.

## Development

```sh
nimble test   # tests compare against values from scipy.stats and statsmodels
nph src tests # format
```
