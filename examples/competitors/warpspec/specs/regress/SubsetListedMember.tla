-------------------------- MODULE SubsetListedMember --------------------------
\* x holds {}, {1} or a model value, so it is an enum rather than a set, and {{}, {1}}
\* is SUBSET {1} listed: testing x against it must still find {} and reach {1}
CONSTANT M
VARIABLE x
Init == x \in {{}, M}
Next == IF x = M
        THEN UNCHANGED x
        ELSE IF x \in {{}, {1}} THEN x' = {1} ELSE UNCHANGED x
Inv == x \in {{}, {1}, M}
==============================================================================
