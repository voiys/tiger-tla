---- MODULE MixedUniverseSet ----
\* s may hold <<0>> or <<"s">>; once it holds only <<"s">>, TLC stops comparing it with {<<1>>}
VARIABLE s
Init == s = {<<0>>}
Next == s' = {<<"s">>}
Inv == s # {<<1>>}
====
