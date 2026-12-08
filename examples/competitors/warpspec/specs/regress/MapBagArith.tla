---------------------------- MODULE MapBagArith ----------------------------
\* bags of messages on a ring of two nodes, the token passing on whose q adds node 1's count
\* and node 0 resets, as EWD998PCal's does: with no TypeOK, the bags' keys widen from what
\* Next stores, and t.q + c reaches further each time they do, as staging does not see that
\* q only ever holds one count, so the keys settle at the integer room rather than widen
\* without end
EXTENDS Integers, Bags, BagsExt
VARIABLES net, c
Node == {0, 1}
Init == /\ net = [n \in Node |-> IF n = 0 THEN SetToBag({[q |-> 0]}) ELSE EmptyBag]
        /\ c = [n \in Node |-> 0]
Count(n) == /\ c[n] < 2
            /\ c' = [c EXCEPT ![n] = @ + 1]
            /\ UNCHANGED net
Pass(n) == \E t \in DOMAIN net[n] :
             LET q == IF n = 0 THEN 0 ELSE t.q + c[n]
             IN  /\ net' = [net EXCEPT ![n] = BagRemove(@, t), ![1 - n] = BagAdd(@, [q |-> q])]
                 /\ c' = [c EXCEPT ![n] = 0]
Next == \E n \in Node : Count(n) \/ Pass(n)
=============================================================================
