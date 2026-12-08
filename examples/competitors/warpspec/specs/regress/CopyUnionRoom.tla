---- MODULE CopyUnionRoom ----
\* t joins s's members, 100 and then 101, with a constant: past the integer room t's Init
\* gives, a member s may hold still widens t as any stored value does
EXTENDS Integers
VARIABLES s, t
Init == /\ s = {100}
        /\ t = {0}
Next == /\ s' = {101}
        /\ t' = s \cup {0}
====
