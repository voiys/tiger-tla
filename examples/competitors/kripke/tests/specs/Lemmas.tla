-------------------------------- MODULE Lemmas --------------------------------
(* A named assumption and named lemmas applied as operators through P(K) == INSTANCE LemmaLib, as
   tlaplus/Examples' MisraReachability tests its lemmas. *)
EXTENDS Naturals

P(K) == INSTANCE LemmaLib

ASSUME \A k \in 0 .. 3 : P(k)!Natural /\ P(k)!Small /\ P(k)!Doubled

\* Holds only if the lemma is evaluated: 10 < 10 is false.
ASSUME ~P(10)!Small
=============================================================================
