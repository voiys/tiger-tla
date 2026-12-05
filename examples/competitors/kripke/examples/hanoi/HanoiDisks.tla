----------------------------- MODULE HanoiDisks -----------------------------
(* Written for kripke's tutorial after HanoiSeq.tla beside it, which is    *)
(* the TLA+ project's (https://github.com/tlaplus/Examples,                *)
(* specifications/tower_of_hanoi): the same puzzle and the same goal,      *)
(* NotSolved, with the state turned round. No text is taken from it.       *)
(*                                                                         *)
(* The Towers of Hanoi with the state turned round: not what each peg      *)
(* holds, as in HanoiSeq.tla, but which peg each disk is on. The disks are *)
(* numbered from the smallest, 1, and the pegs from the one all disks      *)
(* start on, 1; the puzzle is to bring them all to the last peg.           *)
(*                                                                         *)
(* The disks are cut into two variables, the smaller half and the larger.  *)
(* It is the same state either way; kripke keeps a waiting state as an     *)
(* index for each variable into a table of that variable's values, and two *)
(* halves take about the square root of the values one whole takes.        *)
(* docs/tutorials/hanoi.md measures the difference.                        *)
EXTENDS Naturals

CONSTANTS
    N,  \* the disks
    P   \* the pegs: 3 in the puzzle as usually told

VARIABLES
    small,  \* small[d]: the peg of disk d, for the smaller half
    large   \* large[d - H]: the peg of disk d, for the larger half

H == N \div 2

Disks == 1..N
Pegs == 1..P

\* The peg disk d is on.
On(d) == IF d <= H THEN small[d] ELSE large[d - H]

Init ==
    /\ small = [d \in 1..H |-> 1]
    /\ large = [d \in 1..(N - H) |-> 1]

\* Disk d has no smaller disk on it.
Top(d) == \A e \in 1..(d - 1) : On(e) # On(d)

\* No disk smaller than d is on peg q.
Free(d, q) == \A e \in 1..(d - 1) : On(e) # q

Move(d, q) ==
    /\ q # On(d)
    /\ Free(d, q)
    /\ IF d <= H
       THEN small' = [small EXCEPT ![d] = q] /\ UNCHANGED large
       ELSE large' = [large EXCEPT ![d - H] = q] /\ UNCHANGED small

Next == \E d \in Disks : Top(d) /\ \E q \in Pegs : Move(d, q)

TypeOK ==
    /\ small \in [1..H -> Pegs]
    /\ large \in [1..(N - H) -> Pegs]

Solved == \A d \in Disks : On(d) = P

\* "The disks never all reach the last peg." Its violation is a shortest
\* sequence of moves that brings them there.
NotSolved == ~Solved
=============================================================================
