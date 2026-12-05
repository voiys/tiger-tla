---- MODULE CfgDirectives ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\ y = 0
Next ==
  \/ /\ x < 2 /\ x' = x + 1 /\ y' = y
  \/ /\ y < 2 /\ y' = y + 1 /\ x' = x
  \/ /\ x = 2 /\ y = 2 /\ UNCHANGED <<x, y>>
Spec == Init /\ [][Next]_<<x, y>>
NoTwo == x' # 2
ViewX == x
AliasRec == [x_val |-> x, sum |-> x + y]
InvFail == x < 2
PostOK == TRUE
PostBad == FALSE
====
