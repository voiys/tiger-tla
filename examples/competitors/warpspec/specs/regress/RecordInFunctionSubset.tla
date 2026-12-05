------------------------- MODULE RecordInFunctionSubset -------------------------
VARIABLE hit
Maps == [{"key"} -> BOOLEAN]
Init == hit = FALSE
Next == hit' = ({[key |-> TRUE]} \in SUBSET Maps)
Inv == ~hit
===============================================================================
