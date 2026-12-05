---------------------------- MODULE MapZeroBit ----------------------------
\* Init's values hold one string, so a value takes no bits; Next stores another, which
\* must widen the values rather than pack as the one Init gave
VARIABLE f
Init == f \in {<<>>, [i \in {0} |-> "a"]}
Next == f' = [i \in {0} |-> "b"]
=============================================================================
