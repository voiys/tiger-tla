---- MODULE FuncLitWide ----
\* s has no length bound and 8-bit elements, so one word holds only 7 of them and s gets a
\* two-word encoding; [j \in 1..Len(s) |-> e] over it builds a sequence past one word
EXTENDS Naturals, Sequences
VARIABLE s
Init == s = <<>>
Next == \/ Len(s) < 7 /\ s' = Append(s, 200)
        \/ Len(s) = 7 /\ s[1] = 200 /\ s' = [j \in 1..Len(s) |-> s[j] - 1]
TypeOK == s \in Seq(0..255)
====
