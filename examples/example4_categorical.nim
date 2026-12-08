## Counts and categories: goodness of fit, independence and Fisher's test.
##
## Run with: nim r examples/example4_categorical.nim

import std/strformat
import num, nimstats

# Is a die fair? Counts of each face in 120 rolls.
let faceCounts = toNDArray(@[25, 17, 15, 23, 24, 16])
let fairDie = chiSquaredGoodnessOfFit(faceCounts)
echo &"Fair die: chi-squared = {fairDie.statistic:.2f}, " &
  &"df = {fairDie.degreesOfFreedom}, p = {fairDie.pValue:.3f}"

# Against unequal expected counts: Mendel's 9:3:3:1 pea ratio.
let peaCounts = toNDArray(@[315, 108, 101, 32])
let total = float(sum(peaCounts))
let expected = toNDArray(@[9.0, 3.0, 3.0, 1.0]) / 16.0 * total
let mendel = chiSquaredGoodnessOfFit(peaCounts, expected)
echo &"Mendel's peas: chi-squared = {mendel.statistic:.3f}, p = {mendel.pValue:.3f}"

# Is preference independent of age group? Rows: age groups, columns: tea,
# coffee, neither.
let survey = toNDArray(@[30, 45, 25, 42, 38, 20, 55, 25, 15]).reshape(3, 3)
let independence = chiSquaredIndependence(survey)
echo &"\nDrink preference by age: chi-squared = {independence.statistic:.2f}, " &
  &"df = {independence.degreesOfFreedom}, p = {independence.pValue:.4f}"
echo "Expected counts if independent:"
let expectedCounts = expectedFrequencies(survey)
for row in 0 ..< 3:
  echo &"  {expectedCounts[row, 0]:6.2f} {expectedCounts[row, 1]:6.2f} {expectedCounts[row, 2]:6.2f}"

# Small counts: chi-squared is unreliable, so use Fisher's exact test.
# Rows: treated, untreated. Columns: recovered, not recovered.
let smallTrial = toNDArray(@[9, 1, 3, 7]).reshape(2, 2)
let fisher = fisherExact(smallTrial)
echo &"\nSmall trial: odds ratio = {fisher.statistic:.1f}, Fisher p = {fisher.pValue:.4f}"
let fisherOneSided = fisherExact(smallTrial, alternative = greater)
echo &"one-sided (treatment helps) p = {fisherOneSided.pValue:.4f}"
