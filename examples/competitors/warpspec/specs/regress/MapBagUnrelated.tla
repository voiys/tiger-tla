---------------------------- MODULE MapBagUnrelated ----------------------------
\* MapBagArith with a variable that holds every token net's keys creep through: net reads
\* none of them, so its keys are still held to the integer room rather than widen until the
\* round limit
EXTENDS Integers, Bags, BagsExt
VARIABLES net, c, unrelated
Node == {0, 1}
Init == /\ net = [n \in Node |-> IF n = 0 THEN SetToBag({[q |-> 0]}) ELSE EmptyBag]
        /\ unrelated = {[q |-> n] : n \in 0..220}
        /\ c = [n \in Node |-> 0]
Count(n) == /\ c[n] < 2
            /\ c' = [c EXCEPT ![n] = @ + 1]
            /\ UNCHANGED net
Pass(n) == \E t \in DOMAIN net[n] :
             LET q == IF n = 0 THEN 0 ELSE t.q + c[n]
             IN  /\ net' = [net EXCEPT ![n] = BagRemove(@, t), ![1 - n] = BagAdd(@, [q |-> q])]
                 /\ c' = [c EXCEPT ![n] = 0]
Next == /\ UNCHANGED unrelated
        /\ \E n \in Node : Count(n) \/ Pass(n)
=============================================================================
