---- MODULE WitnessPowersetOrder ----
\* ENABLED searches SUBSET s smallest subsets first, as TLC enumerates a powerset, so it
\* finds the witness {3} before {1, 2}, whose guard divides by zero
EXTENDS Integers, FiniteSets
VARIABLES s, x
Init == s = 1..10 /\ x = 0
Next == x' = 1 - x /\ UNCHANGED s
Guard(a) == IF a = {3} THEN x' = x ELSE
            IF a = {1, 2} THEN 1 \div (x-x) = 0 ELSE FALSE
Inv == ENABLED (\E a \in SUBSET s : Guard(a))
TypeOK == s \subseteq 1..10 /\ x \in 0..1
====
