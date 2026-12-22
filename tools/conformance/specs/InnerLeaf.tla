---- MODULE InnerLeaf ----
EXTENDS Integers
CONSTANT base
VARIABLE v

LOCAL Double(z) == z * 2

Inc == v' = v + base
Read == Double(v)
====
