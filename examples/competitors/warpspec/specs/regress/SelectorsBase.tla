---- MODULE SelectorsBase ----
\* The module Selectors extends, whose definitions it selects from
EXTENDS Integers
VARIABLE x
Base == /\ x >= 0
        /\ blab :: x <= 4
====
