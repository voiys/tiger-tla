---------------------------- MODULE MapTypedSure ----------------------------
\* domains of two types of model value and no untyped one: whatever order TLC gives each
\* type, their least members meet first and stop it
EXTENDS Integers
CONSTANTS A_a, A_b, B_a, B_b
VARIABLE d
Init == d = {A_a, A_b} \/ d = {B_a, B_b}
Next == UNCHANGED d
Inv == [k \in d |-> 0] /= [k \in {B_a, B_b} |-> 0] \/ d = {B_a, B_b}
=============================================================================
