---- MODULE SymShapeSet ----
\* A record of 65 shapes whose optional f0 is a set of model values the permutation moves:
\* moving a set's bits keeps an absent field's zero bits zero, so f0 needs no test of the
\* shape and the 64-shape limit on such tests does not apply
EXTENDS Naturals, TLC
CONSTANTS a, b
Procs == {a, b}
Msg == [who : Procs, n : Nat] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs] \cup
       [who : Procs, n : Nat, f1 : {0}] \cup
       [who : Procs, n : Nat, f2 : {0}] \cup
       [who : Procs, n : Nat, f3 : {0}] \cup
       [who : Procs, n : Nat, f4 : {0}] \cup
       [who : Procs, n : Nat, f5 : {0}] \cup
       [who : Procs, n : Nat, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f2 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f6 : {0}] \cup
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
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f2 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f2 : {0}, f3 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f2 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f2 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f2 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f3 : {0}, f4 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f3 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f3 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f4 : {0}, f5 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f4 : {0}, f6 : {0}] \cup
       [who : Procs, n : Nat, f0 : SUBSET Procs, f5 : {0}, f6 : {0}] \cup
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
       [who : Procs, n : Nat, f0 : SUBSET Procs, f1 : {0}, f2 : {0}, f3 : {0}]
VARIABLES m, c
TypeOK == m \in Msg /\ c \in 0..1
Init == m = [who |-> a, n |-> 0] /\ c = 0
Next == /\ c' = 1 - c
        /\ \E p \in Procs :
           \/ m' = [who |-> p, n |-> c]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}]
           \/ m' = [who |-> p, n |-> c, f1 |-> 0]
           \/ m' = [who |-> p, n |-> c, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f6 |-> 0]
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
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f2 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f2 |-> 0, f3 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f2 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f2 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f2 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f3 |-> 0, f4 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f3 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f3 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f4 |-> 0, f5 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f4 |-> 0, f6 |-> 0]
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f5 |-> 0, f6 |-> 0]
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
           \/ m' = [who |-> p, n |-> c, f0 |-> {p}, f1 |-> 0, f2 |-> 0, f3 |-> 0]
Perms == Permutations(Procs)
====
