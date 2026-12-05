---- MODULE FoldPad ----
\* Folding a sequence whose length changes from state to state: the slots past its
\* length are never folded, so a step that would fail on them, here a division by the
\* element, must not stop the run
EXTENDS Integers, Sequences, Functions
VARIABLE s

Init == s = <<>>

Next == Len(s) < 3 /\ s' = Append(s, Len(s) + 1)

Div(a, b) == 12 \div a + b

Inv == FoldFunction(Div, 0, s) \in {0, 12, 18, 22}
====
