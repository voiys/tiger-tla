---- MODULE SameLevel ----
\* Level 60 holds the 1891 states where a + b + c = 60, more than one worker's share. From
\* a = 60 Bad steps to a state that fails Inv, and from c = 60 computing Err divides by
\* zero. TLC expands a = 60 first and reports Inv; the generated checker reports the failed
\* invariant whichever worker met the error
EXTENDS Integers
VARIABLES a, b, c, x
TypeOK == a \in 0..60 /\ b \in 0..60 /\ c \in 0..60 /\ x \in 0..1
Init == a = 0 /\ b = 0 /\ c = 0 /\ x = 0
Step == /\ a + b + c < 60
        /\ \/ a' = a + 1 /\ UNCHANGED <<b, c, x>>
           \/ b' = b + 1 /\ UNCHANGED <<a, c, x>>
           \/ c' = c + 1 /\ UNCHANGED <<a, b, x>>
Bad == a = 60 /\ x = 0 /\ x' = 1 /\ UNCHANGED <<a, b, c>>
Err == c = 60 /\ 10 \div (c - 60) > 0 /\ UNCHANGED <<a, b, c, x>>
Next == Step \/ Bad \/ Err
Inv == x = 0
====
