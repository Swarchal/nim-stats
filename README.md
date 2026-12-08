# nim-stats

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

More worked examples are in [`examples/`](examples); run them all with
`nimble examples`, or one with `nim r examples/example3_comparing_groups.nim`:

| Example | Covers |
| --- | --- |
| `example1_descriptive` | summary statistics, missing values, statistics per column |
| `example2_distributions` | probabilities, quantiles, critical values, far tails, discrete distributions |
| `example3_comparing_groups` | checking assumptions, t-tests and rank tests, effect sizes, ANOVA, multiple comparisons |
| `example4_categorical` | goodness of fit, contingency tables, Fisher's exact test |
| `example5_correlation_regression` | correlation tests, simple and multiple regression |
| `example6_resampling` | random samples, bootstrap, permutation and Kolmogorov-Smirnov tests |
| `example7_models_and_densities` | logistic and Poisson regression, multivariate normal, empirical cdf, kernel density estimate |

## Contents

| Module | Procs |
| --- | --- |
| `descriptive` | `medianAbsoluteDeviation`, `mode`, `multimode`, `weightedMean`, `geometricMean`, `harmonicMean`, `trimmedMean`, `skewness`, `kurtosis` (each over the whole array or along an `axis`), `rankData` |
| `correlation` | `spearmanCorrelation`, `kendallTau` (O(n log n)) |
| `distributions` | pdf/cdf/survival/quantile for normal, Student's t, chi-squared, F, gamma, beta, log-normal, Weibull, Cauchy, uniform, exponential; pmf/cdf/survival for binomial, Poisson, negative binomial, geometric, hypergeometric. Each accepts a scalar or an `NDArray` |
| `hypothesis` | t-tests (`oneSampleTTest`, `independentTTest`, `pairedTTest`); `chiSquaredGoodnessOfFit`, `chiSquaredIndependence`, `fisherExact`; rank tests (`mannWhitneyU`, `wilcoxonSignedRank`, `kruskalWallis`); `oneWayAnova`; equal variances (`leveneTest`, `bartlettTest`); normality and fit (`shapiroWilk`, `kolmogorovSmirnovTest`, `twoSampleKolmogorovSmirnov`); correlation tests (`pearsonTest`, `spearmanTest`, `kendallTauTest`); `adjustPValues` (Bonferroni, Holm, Benjamini-Hochberg). Exact p-values where scipy uses them |
| `intervals` | `meanConfidenceInterval`, `meanDifferenceConfidenceInterval`, `pairedMeanDifferenceConfidenceInterval`, `pearsonConfidenceInterval` |
| `effectsize` | `cohensD`, `hedgesG`, `etaSquared`, `rankBiserialCorrelation` |
| `regression` | `linearRegression` (like `linregress`), `ordinaryLeastSquares` (like statsmodels OLS), `logisticRegression` and `poissonRegression` (like statsmodels GLM), `predict` for all three |
| `multivariate` | `multivariateNormalPdf`, `multivariateNormalLogPdf` |
| `empirical` | `empiricalCdf` (like `scipy.stats.ecdf`), `gaussianKde` (like `gaussian_kde`, 1-d) |
| `sampling` | random samples from each distribution, including `multivariateNormalSample` (seeded by `num.seed`), `bootstrapConfidenceInterval` (percentile, basic, BCa), `permutationTest`, `pairedPermutationTest` |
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
