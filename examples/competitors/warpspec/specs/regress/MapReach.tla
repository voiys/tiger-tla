---------------------------- MODULE MapReach ----------------------------
\* TLC evaluates only what it reaches: [x \in S |-> e][k] evaluates e at k alone, a
\* member of {e : x \in S} is compared only when present, two functions compare their
\* values in key order up to the first that differs, and a function set or Seq(S) tests
\* values only once the domain matches. A set of functions and an integer stops it, as it
\* sorts the set before \E ranges over it
EXTENDS Integers, Sequences
VARIABLES d, f
Init == /\ d \in {{}, {0}, {0, 1}}
        /\ f \in {<<>>, [i \in {0} |-> [j \in {0} |-> 3]], [i \in {1} |-> [j \in {0, 1} |-> 4]]}
Next == UNCHANGED <<d, f>>
Apply == 0 \in d => [i \in d |-> 1 \div (1 - i)][0] = 1
Absent == d = {} => 7 \notin {[j \in d |-> 0] : i \in d}
Shape == [i \in {0, 1} |-> IF i = 0 THEN 3 ELSE 4]
            \notin {[i \in {0, 1} |-> IF i = 0 THEN k ELSE [j \in d |-> 0]] : k \in {1, 2}}
WrongDom == DOMAIN f = {0} => f \notin [{1} -> Nat]
EmptySeq == DOMAIN f = {} => f \in Seq(Nat)
Reached == Apply /\ Absent /\ Shape /\ WrongDom /\ EmptySeq
Mixed == d /= {0, 1} \/ \E x \in {IF k = 0 THEN [i \in d |-> 1] ELSE 7 : k \in d} : TRUE
=============================================================================
