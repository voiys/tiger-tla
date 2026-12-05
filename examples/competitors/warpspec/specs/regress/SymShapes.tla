---- MODULE SymShapes ----
\* A record of 65 shapes: `who` and `n` are in every one, and the optional fields f0 to f6
\* take no bits and no permutation moves them, so no field needs a test of the shape and
\* the 64-shape limit on such tests does not apply
EXTENDS Naturals, TLC
CONSTANTS a, b
Procs == {a, b}
Msg == [who : Procs, n : Nat] \cup
       [who : Procs, n : Nat, f0 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}] \cup
       [who : Procs, n : Nat, f4 : {0}] \cup
       [who : Procs, n : Nat, f5 : {0}] \cup
       [who : Procs, n : Nat, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f2 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f2 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f2 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f2 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f2 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f2 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f2 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f3 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f3 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f3 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f2 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f2 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f2 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f2 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f3 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f3 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f3 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f1 : {0}, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f3 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f3 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f3 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f4 : {0}, f5 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : {0}, f1 : {0}, f2 : {0}, f3 : {0}]
VARIABLES m, c
TypeOK == m \in Msg /\ c \in 0..1
Init == m = [who |-> a, n |-> 0] /\ c = 0
Next == /\ c' = 1 - c
        /\ \E p \in Procs :
           \/ m' = [who |-> p, n |-> c]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f2 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f2 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f2 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f2 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f3 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f3 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f3 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f2 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f2 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f2 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f2 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f3 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f3 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f3 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f3 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f3 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f3 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f4 |-> 0, f5 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> 0, f1 |-> 0, f2 |-> 0, f3 |-> 0]
Perms == Permutations(Procs)
====
