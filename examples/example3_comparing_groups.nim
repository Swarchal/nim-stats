## Comparing groups: checking assumptions, choosing a test, and reporting an
## effect size and confidence interval alongside the p-value.
##
## Run with: nim r examples/example3_comparing_groups.nim

import std/strformat
import num, nimstats

# Blood pressure reduction (mmHg) after a new drug or a placebo.
let drug =
  toNDArray(@[12.1, 9.8, 15.3, 7.2, 11.4, 13.9, 10.6, 8.8, 14.2, 12.7, 9.1, 11.8])
let placebo = toNDArray(@[4.2, 6.1, 2.9, 7.4, 5.0, 3.3, 6.8, 4.9, 1.7, 5.6, 3.8, 6.0])

echo "Two independent groups"

# 1. Are the groups plausibly normal? A small p-value suggests not.
echo &"  Shapiro-Wilk p: drug {shapiroWilk(drug).pValue:.3f}, " &
  &"placebo {shapiroWilk(placebo).pValue:.3f}"

# 2. Do they have similar variances? Levene's test (Brown-Forsythe).
echo &"  Levene p: {leveneTest([drug, placebo]).pValue:.3f}"

# 3. Welch's t-test does not assume equal variances, so it is the default.
let welch = independentTTest(drug, placebo)
echo &"  Welch t = {welch.statistic:.3f}, df = {welch.degreesOfFreedom:.1f}, " &
  &"p = {welch.pValue:.2e}"

# One-sided: does the drug reduce blood pressure by more?
let oneSided = independentTTest(drug, placebo, alternative = greater)
echo &"  one-sided p = {oneSided.pValue:.2e}"

# 4. Report how big the effect is, not just whether it is there.
let interval = meanDifferenceConfidenceInterval(drug, placebo)
echo &"  mean difference 95% CI: ({interval.lower:.2f}, {interval.upper:.2f}) mmHg"
echo &"  Cohen's d = {cohensD(drug, placebo):.2f}, Hedges' g = {hedgesG(drug, placebo):.2f}"

# A rank-based alternative that does not assume normality.
let mannWhitney = mannWhitneyU(drug, placebo)
echo &"  Mann-Whitney U = {mannWhitney.statistic}, p = {mannWhitney.pValue:.2e}"
echo &"  rank-biserial correlation = {rankBiserialCorrelation(drug, placebo):.2f}"

# Paired data: the same patients before and after treatment.
echo "\nPaired measurements"
let before = toNDArray(@[148.0, 152.0, 139.0, 160.0, 155.0, 143.0, 158.0, 150.0])
let after = toNDArray(@[140.0, 147.0, 138.0, 151.0, 149.0, 141.0, 150.0, 146.0])
let paired = pairedTTest(before, after)
echo &"  paired t = {paired.statistic:.3f}, p = {paired.pValue:.4f}"
let wilcoxon = wilcoxonSignedRank(before, after)
echo &"  Wilcoxon signed-rank = {wilcoxon.statistic}, exact p = {wilcoxon.pValue:.4f}"
let pairedInterval = pairedMeanDifferenceConfidenceInterval(before, after)
echo &"  mean drop 95% CI: ({pairedInterval.lower:.2f}, {pairedInterval.upper:.2f})"

# Three or more groups: crop yield under three fertilisers.
echo "\nThree groups"
let fertiliserA = toNDArray(@[20.1, 22.3, 19.8, 21.5, 20.9, 22.0])
let fertiliserB = toNDArray(@[23.4, 24.1, 22.8, 25.0, 23.9, 24.6])
let fertiliserC = toNDArray(@[20.5, 21.2, 19.9, 22.1, 21.7, 20.8])
let groups = [fertiliserA, fertiliserB, fertiliserC]

let anova = oneWayAnova(groups)
echo &"  ANOVA F = {anova.statistic:.2f}, p = {anova.pValue:.2e}"
echo &"  eta squared = {etaSquared(groups):.2f} of the variation is between groups"
let kruskal = kruskalWallis(groups)
echo &"  Kruskal-Wallis H = {kruskal.statistic:.2f}, p = {kruskal.pValue:.4f}"

# Follow up with pairwise tests, adjusting for running three of them.
let pairwisePValues = toNDArray(
  @[
    independentTTest(fertiliserA, fertiliserB).pValue,
    independentTTest(fertiliserA, fertiliserC).pValue,
    independentTTest(fertiliserB, fertiliserC).pValue,
  ]
)
let rawPValues = pairwisePValues.toSeq()
let adjustedPValues = adjustPValues(pairwisePValues, holm).toSeq()
let comparisons = ["A vs B", "A vs C", "B vs C"]
for index, name in comparisons:
  echo &"  {name}: p = {rawPValues[index]:.2e}, Holm-adjusted = {adjustedPValues[index]:.2e}"
