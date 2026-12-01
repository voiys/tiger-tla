---- MODULE AdvBitpackPopGrid ----
EXTENDS Integers

Pos == 1..4
Grid == Pos \X Pos

VARIABLE board, ring, step

TypeOK ==
    /\ board \in [Grid -> BOOLEAN]
    /\ ring \in [Pos -> BOOLEAN]
    /\ step \in 0..2

Init ==
    /\ board = [p \in Grid |-> p[1] = 2 /\ p[2] \in 1..3]
    /\ ring = [i \in Pos |-> i \in {1, 2}]
    /\ step = 0

StepGrid ==
    /\ step < 2
    /\ step' = step + 1
    /\ board' = [p \in Grid |->
        LET x == p[1]
            y == p[2]
            c == (IF x > 1 /\ y > 1 /\ board[<<x - 1, y - 1>>] THEN 1 ELSE 0)
               + (IF x > 1 /\ board[<<x - 1, y>>] THEN 1 ELSE 0)
               + (IF x > 1 /\ y < 4 /\ board[<<x - 1, y + 1>>] THEN 1 ELSE 0)
               + (IF y > 1 /\ board[<<x, y - 1>>] THEN 1 ELSE 0)
               + (IF y < 4 /\ board[<<x, y + 1>>] THEN 1 ELSE 0)
               + (IF x < 4 /\ y > 1 /\ board[<<x + 1, y - 1>>] THEN 1 ELSE 0)
               + (IF x < 4 /\ board[<<x + 1, y>>] THEN 1 ELSE 0)
               + (IF x < 4 /\ y < 4 /\ board[<<x + 1, y + 1>>] THEN 1 ELSE 0)
        IN IF board[p] THEN (c = 2 \/ c = 3) ELSE (c = 3)]
    /\ ring' = [i \in Pos |->
        LET n1 == IF i > 1 THEN i - 1 ELSE 4
            n2 == IF i < 4 THEN i + 1 ELSE 1
            c == (IF ring[i] THEN 1 ELSE 0)
               + (IF ring[n1] THEN 1 ELSE 0)
               + (IF ring[n2] THEN 1 ELSE 0)
        IN IF ring[i] THEN (c = 2) ELSE (c = 3)]

Done ==
    /\ step = 2
    /\ UNCHANGED <<board, ring, step>>

Next == StepGrid \/ Done

Inv ==
    /\ (step = 2) => (board[<<2, 1>>] /\ board[<<2, 2>>] /\ board[<<2, 3>>] /\ ~board[<<1, 2>>])
    /\ ring[1] /\ ring[2] /\ ~ring[3] /\ ~ring[4]
====
