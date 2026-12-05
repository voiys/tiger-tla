---------------------------- MODULE ByConstant ----------------------------
\* A constant replaced by another constant in the configuration
\* (`Leader <- L` beside `L = L`), as TLC takes it.
CONSTANTS L, Leader
VARIABLE x
Init == x = Leader
Next == UNCHANGED x
IsL == x = L
=============================================================================
