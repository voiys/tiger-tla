---- MODULE SetInternOrder ----
\* TLC orders strings by when it first interned them, a module's string values after every
\* module's identifiers, so "zq" comes before "yq" here: the first pair is <<"zq", 0>> and
\* <<"zq", "s">>, which stops it, where in the order of their letters <<"yq", 1>> and
\* <<"yq", 2>> would differ first
VARIABLE s
Init == s = {<<"zq", 0>>, <<"yq", 1>>}
Next == UNCHANGED s
Inv == s # {<<"zq", "s">>, <<"yq", 2>>}
====
