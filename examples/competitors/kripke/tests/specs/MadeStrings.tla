---------------------------- MODULE MadeStrings ----------------------------
\* Strings made during the search (ToString, \o) in the states: as values,
\* fingerprints and a counterexample, as TLC.
EXTENDS Naturals, Sequences, TLC

VARIABLES x, label, seen

\* Strings as TLC takes them in Len, Tail and SubSeq.
ASSUME /\ Len("abc") = 3 /\ Tail("abc") = "bc"
       /\ SubSeq("abcdef", 2, 4) = "bcd" /\ SubSeq("abc", 3, 2) = ""
       /\ ToString(3) \in STRING /\ "a" \o "zz" \in STRING

Init == x = 0 /\ label = "n0" /\ seen = {"n0"}
Next == /\ x < 4
        /\ x' = x + 1
        /\ label' = "n" \o ToString(x')
        /\ seen' = seen \cup {label'}
Fine == label # "n3"
=============================================================================
