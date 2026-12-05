---- MODULE GuardedEnumCounter ----
\* a counter that also holds a model value stays bounded by its x < 3 guard
EXTENDS Naturals
CONSTANT None
VARIABLE x
Init == x = 0
Next == IF x = None THEN x' = 0 ELSE IF x < 3 THEN x' = x + 1 ELSE x' = None
Inv == x # 1
====
