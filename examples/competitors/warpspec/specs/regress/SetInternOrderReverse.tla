---- MODULE SetInternOrderReverse ----
\* SetInternOrder with yq also an identifier, which TLC interns before any string value:
\* <<"yq", 1>> and <<"yq", 2>> differ before TLC reaches <<"zq", 0>> and <<"zq", "s">>
VARIABLE s
Init == s = {<<"zq", 0>>, <<"yq", 1>>}
Next == UNCHANGED s
Inv == s # {<<"zq", "s">>, <<"yq", 2>>}
yq == 0
====
