---- MODULE StringSetOrder ----
\* TLC enumerates a set of records or functions over strings in its value order, which takes
\* strings by when it interned each: "zz_q" before "aa_q" and "zz_n" before "aa_n". InitInv
\* first fails on x = [f |-> "zz_q"], and NextInv on y = <<"zz_n", "zz_n">> from it
VARIABLES x, y
Init == x \in [f: {"zz_q", "aa_q"}] /\ y = <<>>
Next == /\ y = <<>>
        /\ y' \in [{1, 2} -> {"zz_n", "aa_n"}]
        /\ UNCHANGED x
InitInv == x.f = "none"
NextInv == y = <<>>
====
