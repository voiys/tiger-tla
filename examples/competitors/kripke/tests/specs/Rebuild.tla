------------------------------ MODULE Rebuild ------------------------------
\* Print while TLC rebuilds a trace: the first states' output before the
\* behavior's header, each later state's before the state, then the whole
\* rebuild's again after the last state. The next-state action is named
\* Step in the configuration, TLC's label of its states.
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0 /\ PrintT(<<"init", x>>)
Step == x < 4 /\ PrintT(<<"step", x>>) /\ x' = x + 1
Inv == x < 4
=============================================================================
