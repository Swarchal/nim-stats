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
## - `nimstats/descriptive`: MAD, mode, other means, skewness, kurtosis, ranks
## - `nimstats/correlation`: Spearman and Kendall rank correlation
## - `nimstats/distributions`: pdf/pmf, cdf and quantile functions
## - `nimstats/hypothesis`: t-tests, chi-squared tests, Mann-Whitney U, ANOVA, correlation tests
## - `nimstats/special`: incomplete gamma and beta functions

import nimstats/[correlation, descriptive, distributions, hypothesis, special]

export correlation, descriptive, distributions, hypothesis, special
