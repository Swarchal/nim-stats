## nimstats: statistics for Nim, built on `num` arrays in the way SciPy's
## stats module is built on NumPy.
##
## `num` covers the basics (mean, variance, std, median, quantile, iqr,
## zscore, cov, corr); this library adds what it does not have. Import both:
##
## ```nim
## import num, nimstats
##
## let data = toNDArray(@[2.5, 3.1, 4.7, 1.2, 9.8])
## echo geometricMean(data)
## echo normalCdf(data, mean = 4.0, standardDeviation = 2.0)
## ```
##
## Submodules:
## - `nimstats/arrayutils`: dropping NaN values, applying a statistic along an axis
## - `nimstats/descriptive`: MAD, mode, other means, skewness, kurtosis, ranks
## - `nimstats/correlation`: Spearman and Kendall rank correlation
## - `nimstats/distributions`: pdf/pmf, cdf and quantile functions
## - `nimstats/multivariate`: the multivariate normal density
## - `nimstats/empirical`: empirical cdf and kernel density estimate
## - `nimstats/hypothesis`: t-tests, chi-squared and Fisher tests, rank tests,
##   ANOVA, equal-variance, normality and Kolmogorov-Smirnov tests,
##   correlation tests, p-value adjustment
## - `nimstats/intervals`: confidence intervals for means and correlations
## - `nimstats/effectsize`: Cohen's d, Hedges' g, eta squared, rank-biserial
## - `nimstats/regression`: simple linear regression, least squares, logistic
##   and Poisson regression
## - `nimstats/sampling`: random samples, bootstrap intervals, permutation tests
## - `nimstats/kolmogorov`: null distributions of the Kolmogorov-Smirnov statistic
## - `nimstats/special`: incomplete gamma and beta functions

import
  nimstats/[
    arrayutils, correlation, descriptive, distributions, effectsize, empirical,
    hypothesis, intervals, kolmogorov, multivariate, regression, sampling, special,
  ]

export
  arrayutils, correlation, descriptive, distributions, effectsize, empirical,
  hypothesis, intervals, kolmogorov, multivariate, regression, sampling, special
