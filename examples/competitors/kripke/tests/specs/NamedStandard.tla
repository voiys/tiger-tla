---------------------------- MODULE NamedStandard ----------------------------
\* A standard module's operators through a named instance, which kripke
\* binds by their names in that module (S!Len as Len), as TLC does.
EXTENDS Naturals

S == INSTANCE Sequences
T == INSTANCE TLC

VARIABLE q

Init == q = <<>>
Next == /\ S!Len(q) < 3
        /\ q' = S!Append(q, S!Len(q))
Spec == Init /\ [][Next]_q

Bounded == S!Len(q) <= 3 /\ T!Assert(q = S!SubSeq(<<0, 1, 2>>, 1, S!Len(q)), "prefix")

ASSUME LET U == INSTANCE TLC IN U!PrintT("NamedStandard")
=============================================================================
