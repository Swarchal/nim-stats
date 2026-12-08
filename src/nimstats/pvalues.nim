## The t-test p-value shared by the hypothesis and regression modules.
## Used internally; not re-exported from `nimstats`.

import std/math
import ./[alternative, distributions]

proc pValueFromT*(
    tStatistic, degreesOfFreedom: float, alternative: Alternative
): float =
  ## The p-value of a t statistic with the given degrees of freedom.
  case alternative
  of twoSided:
    result = 2.0 * studentTSurvival(abs(tStatistic), degreesOfFreedom)
  of less:
    result = studentTCdf(tStatistic, degreesOfFreedom)
  of greater:
    result = studentTSurvival(tStatistic, degreesOfFreedom)
  # Doubling can push a two-sided p-value past 1. clamp, unlike min, keeps NaN.
  result = clamp(result, 0.0, 1.0)
