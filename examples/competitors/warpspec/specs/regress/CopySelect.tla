---- MODULE CopySelect ----
\* dst copies src, which walks 100 to 103 past the integer room dst's Init gives at
\* --int-bits 2, either directly or through an image of src's members, as a set and as a
\* bag's keys: either way a copy that widens dst rather than creeping past its room
EXTENDS Integers, Bags
VARIABLES src, dst, flag, bsrc, bdst
Init == /\ src = {100} /\ dst = {0} /\ flag \in BOOLEAN
        /\ bsrc \in {SetToBag({100}), EmptyBag}
        /\ bdst \in {SetToBag({0}), EmptyBag}
Step(s) == IF 100 \in s THEN {101}
           ELSE IF 101 \in s THEN {102}
           ELSE IF 102 \in s THEN {103} ELSE s
Next == /\ src' = Step(src)
        /\ dst' = IF flag THEN {n : n \in src} ELSE src
        /\ bsrc' = IF DOMAIN bsrc = {} THEN bsrc ELSE SetToBag(Step(DOMAIN bsrc))
        /\ bdst' = IF flag THEN SetToBag({n : n \in DOMAIN bsrc}) ELSE bsrc
        /\ UNCHANGED flag
====
