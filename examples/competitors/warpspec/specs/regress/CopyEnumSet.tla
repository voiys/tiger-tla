---- MODULE CopyEnumSet ----
\* dst stores the member src holds, which walks 100 to 103 past the integer room dst's Init
\* gives at --int-bits 2: each is one src widened to hold a round before, so a copy that
\* widens dst rather than creeping past its room
EXTENDS Integers
VARIABLES src, dst
Init == /\ src = {100}
        /\ dst = {0}
Next == /\ src' = IF 100 \in src THEN {101}
                  ELSE IF 101 \in src THEN {102}
                  ELSE IF 102 \in src THEN {103} ELSE src
        /\ dst' = {CHOOSE n \in src : TRUE}
Inv == src # {102}
====
