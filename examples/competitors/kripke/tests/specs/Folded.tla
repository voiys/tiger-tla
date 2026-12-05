------------------------------- MODULE Folded -------------------------------
(* Constant subexpressions, which TLC evaluates once and kripke keeps: a set
   written out, a set of functions, sums and ranges of constants. And those
   that look constant and are not, which are evaluated at each use: of a
   bound variable, of a variable, a function written over its domain. *)
EXTENDS Naturals, FiniteSets

CONSTANT N
VARIABLE x

Init == x = 0

Next == x' = IF x \in {0, 1, 2} THEN x + 1 ELSE x

TypeOK == /\ x \in 0 .. (N + 2)
          /\ [i \in 1 .. 2 |-> x] \in [1 .. 2 -> 0 .. (N + 2)]
          /\ \A i \in 1 .. 2 : (x + i) \in ((0 .. 9) \ {i + 20})
          /\ Cardinality({"a", "b"} \cup {"c"}) = 3

Twice == [n \in Nat |-> 2 * n][x] = x + x
=============================================================================
