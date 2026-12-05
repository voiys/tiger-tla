----------------------------- MODULE Configured -----------------------------
\* TLCGet("config") and TLCGet("-D...") as TLC gives them, RandomElement,
\* and A \cdot B as an action: Inc then Double, so x goes 1, 4, 10, 22.
EXTENDS Naturals, TLC

VARIABLE x

ASSUME TLCGet("config").mode = "bfs"
ASSUME TLCGet("config").deadlock = FALSE
ASSUME TLCGet("config").worker \in 1..64
ASSUME TLCGet("-Dtlc2.tool.impl.Tool.cdot") = "true"
ASSUME TLCGet("-Dunset.property") = "-Dunset.property"
ASSUME RandomElement({1, 2, 3}) \in {1, 2, 3}

Inc == x' = x + 1
Double == x' = 2 * x

Init == x = 1
Next == x < 20 /\ (Inc \cdot Double)
Spec == Init /\ [][Next]_x

Composed == x \in {1, 4, 10, 22}
=============================================================================
