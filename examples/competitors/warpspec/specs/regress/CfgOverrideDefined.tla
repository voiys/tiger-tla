---- MODULE CfgOverrideDefined ----
EXTENDS Naturals
VARIABLE x
A == x = 0
B == x = 1
Init == x = 0
Next == UNCHANGED x
====
