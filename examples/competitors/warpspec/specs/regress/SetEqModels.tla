---------------------------- MODULE SetEqModels -----------------------------
\* TLC orders untyped model values before other values and compares two sets of one size
\* member by member in that order, so it reaches an integer and a string only where both
\* sets hold the same model values
EXTENDS Integers
CONSTANTS m, n
VARIABLE s
Init == s \in {{m, 0}, {m, 1}}
Next == UNCHANGED s
Holds == s /= {n, "a"}
Clash == s /= {m, "a"}
=============================================================================
