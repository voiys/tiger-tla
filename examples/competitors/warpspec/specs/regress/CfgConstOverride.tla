---- MODULE CfgConstOverride ----
EXTENDS Naturals
CONSTANT A
VARIABLE x
Init == x = 0
Next == UNCHANGED x
B == FALSE
====
