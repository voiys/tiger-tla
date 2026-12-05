---- MODULE SelArm ----
\* An IF whose ELSE arm is a sequence literal longer than the THEN arm's type. TLC prunes
\* the literal's state by the CONSTRAINT, so the generated model must too, not stop on an
\* encoding overflow: 3 distinct states, 4 generated, depth 3
EXTENDS Sequences, Naturals
VARIABLES s
Init == s = <<>>
Next == s' = IF Len(s) < 2 THEN Append(s, 1) ELSE <<1, 1, 1, 1>>
Inv == s \in Seq({1})
Con == Len(s) <= 2
====
