--------------------------- MODULE MapStoreMixed ----------------------------
\* a step that gives a function a string key beside integer ones: TLC cannot sort such a
\* domain and stops, where a step adding another integer is fine
EXTENDS Integers
VARIABLE f
Init == f \in {[i \in {0} |-> 0], [i \in {0, 1} |-> 0]}
Mixed == f' = [k \in DOMAIN f \cup {"a"} |-> 0]
Same == f' = [k \in DOMAIN f \cup {2} |-> 0]
=============================================================================
