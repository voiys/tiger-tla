---- MODULE SetRoomRounds ----
\* s's members are inferred from what Next stores: x + 100 and then x + 200, two finite
\* steps past the integer room Init's {0} gives, each widening the universe a round
EXTENDS Naturals
VARIABLES x, s
Init == x \in 0..1 /\ s = {0}
Next == /\ UNCHANGED x
        /\ s' = {IF 0 \in s THEN x + 100
                  ELSE IF 100 \in s THEN x + 200 ELSE 0}
TypeOK == x \in 0..1
====
