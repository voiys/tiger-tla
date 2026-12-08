---- MODULE Keeps ----
\* UNCHANGED through definitions with a parameter: Keep(b) keeps b, and
\* so does UNCHANGED Only(b), <<b>>' = <<b>>. TLC finds these 4 states
\* through Keep(b) alone; it cannot enumerate UNCHANGED Only(b), where it
\* primes Only(b) before b' has a value.
EXTENDS Naturals
VARIABLES a, b
Keep(v) == UNCHANGED v
Only(v) == <<v>>
Init == a = 0 /\ b \in {0, 1}
Next == \/ a' = 1 - a /\ Keep(b)
        \/ a' = 1 - a /\ UNCHANGED Only(b)
====
