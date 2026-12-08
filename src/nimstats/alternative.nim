## The `Alternative` hypothesis choice used by one-sided tests, intervals
## and regression. Re-exported from the `hypothesis`, `intervals`,
## `regression` and `sampling` modules.

type Alternative* = enum
  twoSided ## the effect could go in either direction (the default)
  less ## the first sample's value is lower (for example a smaller mean)
  greater ## the first sample's value is higher
