---- MODULE NestN ----
EXTENDS Naturals
CONSTANT d
J(b) == INSTANCE NestP WITH c <- b + d
E == J(10)!D(1)
F(y) == J(y)!D(2)
====
