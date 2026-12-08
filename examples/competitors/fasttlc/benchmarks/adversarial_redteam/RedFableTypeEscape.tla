---- MODULE RedFableTypeEscape ----
EXTENDS Integers, Sequences
VARIABLES pc, x
vars == <<pc, x>>
TypeOK == x \in 0..3
Val(p) == CASE p \in 0..3 -> p [] p = 4 -> -1 [] p = 5 -> [a |-> 7, b |-> <<-2, 300>>] [] p = 6 -> <<1, 2, 3, 4, 5>> [] p = 7 -> "done" [] OTHER -> {70000, -70000}
Init == pc = 0 /\ x = 0
Step == pc < 8 /\ pc' = pc + 1 /\ x' = Val(pc')
Halt == pc = 8 /\ UNCHANGED vars
Next == Step \/ Halt
Shape == ((pc \in 0..3) => (x = pc)) /\ ((pc = 4) => (x + 1 = 0)) /\ ((pc = 5) => (x.a = 7 /\ x.b[1] = -2)) /\ ((pc = 6) => (Len(x) = 5 /\ x[5] = 5)) /\ ((pc = 7) => (x = "done")) /\ ((pc = 8) => (70000 \in x))
====
