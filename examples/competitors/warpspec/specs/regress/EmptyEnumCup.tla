---- MODULE EmptyEnumCup ----
\* Unions and EXCEPT where a side is the empty set or a set Next only later fills: of
\* function values, record fields and the elements of a sequence that starts empty
EXTENDS Naturals, Sequences
CONSTANTS a, b
VARIABLES f, r, S, q
Init == /\ f = [i \in {1, 2} |-> {}]
        /\ r = [x |-> {}, y |-> a]
        /\ S = {}
        /\ q = <<>>
Next == \/ \E i \in {1, 2} :
             \/ f' = [f EXCEPT ![i] = @ \cup {a}] /\ S' = S \cup f[i] /\ UNCHANGED <<r, q>>
             \/ f' = [f EXCEPT ![i] = {}] /\ S' = {} \cup S \cup {} /\ UNCHANGED <<r, q>>
             \/ f' = [f EXCEPT ![i] = IF @ = {} THEN {b} ELSE @ \ {a}] /\ UNCHANGED <<r, S, q>>
        \/ r' = [r EXCEPT !.x = @ \cup {b}, !.y = "z"] /\ S' = S \cup r.x /\ UNCHANGED <<f, q>>
        \/ r' = [r EXCEPT !.x = {}] /\ UNCHANGED <<f, S, q>>
        \/ Len(q) < 2 /\ q' = Append(q, {}) /\ UNCHANGED <<f, r, S>>
        \/ Len(q) > 0 /\ q' = [q EXCEPT ![1] = @ \cup {Len(q)}] /\ UNCHANGED <<f, r, S>>
        \/ Len(q) > 0 /\ q' = Tail(q) /\ UNCHANGED <<f, r, S>>
Inv == Len(q) <= 2
====
