---- MODULE SmtTemporal ----
EXTENDS Naturals, TLAPS
CONSTANT c
VARIABLE x
A == x' = x
P == x = c
THEOREM Weak == WF_x(A) => WF_x(A)
  BY SMT
THEOREM Strong == ASSUME SF_x(A), c \in Nat PROVE c + 0 = c
  BY SMT
THEOREM Hiding == (\EE y : y = c) => (\EE y : y = c)
  BY SMT
THEOREM Plus == ASSUME P -+-> P, c \in Nat PROVE c + 0 = c
  BY SMT
THEOREM NestedPlus == ASSUME ASSUME NEW STATE S PROVE S -+-> S, c \in Nat PROVE c + 0 = c
  BY SMT
THEOREM NestedVariable == ASSUME c \in Nat, ASSUME NEW VARIABLE y, y = c PROVE y' = c PROVE c + 0 = c
  BY SMT
THEOREM NestedState == ASSUME ASSUME NEW STATE y PROVE y = c, c \in Nat PROVE c + 0 = c
  BY SMT
THEOREM Omitted == ASSUME NEW TEMPORAL T, []T, c \in Nat PROVE c + 0 = c
  BY SMT
====
