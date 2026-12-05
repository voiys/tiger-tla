---- MODULE SetOrderPass ----
\* SetOrderStop with a first pair that differs, <<0, 0>> and <<1, "s">>, so TLC never
\* reaches <<2, 0>> and <<2, "s">>
VARIABLE s
Init == s = {<<0, 0>>, <<2, 0>>}
Next == UNCHANGED s
Inv == s # {<<1, "s">>, <<2, "s">>}
====
