---- MODULE SetUnrelated ----
\* s's next member is its own plus one, which at --int-bits 1 creeps past the room Init's
\* {0, 1} gives; unrelated holds those integers too, but s reads none of them, so s is still
\* held to its room rather than widen until the round limit
EXTENDS Integers
VARIABLES s, unrelated
Init == /\ s \in {{0}, {1}}
        /\ unrelated = {n + 0 : n \in 0..80}
Next == /\ UNCHANGED unrelated
        /\ IF 1 \in s THEN s' = {0} ELSE s' = {(CHOOSE n \in s : TRUE) + 1}
====
