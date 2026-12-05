---- MODULE SetTupleKindError ----
\* TLC compares two sets of one size element by element, so a runtime set holding <<1>>
\* against {<<"s">>} stops on comparing 1 with "s", though both elements are tuples
VARIABLE s
Init == s = {<<1>>}
Next == UNCHANGED s
Inv == s # {<<"s">>}
====
