----------------------------- MODULE ConstantOnce -----------------------------
\* A definition of constant level evaluated once, as TLC's processConstants
\* evaluates it, in a module whose variable an INSTANCE substitutes: Once
\* reads nothing the instance substitutes, so it prints once, not at each
\* state's invariant that uses it.
EXTENDS ConstantOnceLib, TLC

L == INSTANCE ConstantOnceLib WITH n <- n

Once == PrintT("evaluated") = TRUE

Inv == n >= 0 /\ Once

Init == n = 0
Spec == Init /\ [][L!Next]_n
=============================================================================
