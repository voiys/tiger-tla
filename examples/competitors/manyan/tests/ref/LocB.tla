---- MODULE LocB ----
EXTENDS Naturals
LOCAL Helper == 1
LOCAL Twice(x) == 2 * x
FromB == Twice(Helper)
RECURSIVE Sum(_)
LOCAL Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
====
