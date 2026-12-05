---- MODULE ConstPropError ----
EXTENDS Naturals, Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == Tail(<<>>) = <<>>
====
