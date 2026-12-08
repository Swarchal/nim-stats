## The `Alternative` hypothesis choice and the t-test p-value shared by the
## hypothesis, interval and regression modules. Re-exported from those
## modules; `pValueFromT` is internal.

import std/math
import ./distributions

type Alternative* = enum
  twoSided ## the effect could go in either direction (the default)
  less ## the first sample's value is lower (for example a smaller mean)
  greater ## the first sample's value is higher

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
