---- MODULE EmptyEnumOps ----
EXTENDS Naturals, Sequences
CONSTANT Procs, Colors
VARIABLE f, g, s, t, c
Keep(x) == x # "b"
Init == /\ f = [p \in Procs |-> "idle"]
        /\ g = [k \in Colors |-> 0]
        /\ s = <<"a", "b", "c">>
        /\ t = <<>>
        /\ c = 0
Step == \/ \E p \in Procs : f' = [f EXCEPT ![p] = "busy"] /\ UNCHANGED <<g, s, t>>
        \/ \E k \in Colors : g' = [g EXCEPT ![k] = @ + 1] /\ UNCHANGED <<f, s, t>>
        \/ /\ f' = IF c = 1 THEN f ELSE [p \in Procs |-> "idle"]
           /\ g' = IF c = 2 THEN [k \in Colors |-> g[k] + 1] ELSE g
           /\ s' = SelectSeq(s, Keep)
           /\ t' = IF Len(t) < 3 THEN Append(t, Head(s)) ELSE SelectSeq(t, LAMBDA x : x = "a")
Next == c < 4 /\ c' = c + 1 /\ Step
Inv == /\ \A i \in 1..Len(s) : s[i] \in {"a", "b", "c"}
       /\ Len(t) <= 3
       /\ DOMAIN f = Procs
Spec == Init /\ [][Next]_<<f, g, s, t, c>>
====
