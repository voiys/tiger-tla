------------------------------ MODULE SymSafe ------------------------------
(***************************************************************************)
(* Bucket 4A: unbounded safe proof. Inv is inductive on its own, so        *)
(* k-induction (`ttla --symbolic`) and the explicit inductive prover       *)
(* (`ttla --prove`) prove it for every depth, while explicit BFS must walk *)
(* all N + 1 reachable states. Expected verdict: safe / proved.            *)
(***************************************************************************)
EXTENDS Naturals

\* @type: Int;
CONSTANT N

VARIABLES
    \* @type: Int;
    x,
    \* @type: Int;
    y

Init == x = 0 /\ y = 0

Next == x < N /\ x' = x + 1 /\ y' = y + 2

Spec == Init /\ [][Next]_<<x, y>>

Inv == y = 2 * x

\* Inductive strengthening in Apalache's `--init=IndInv` style (assigns every variable).
IndInv == x \in 0..N /\ y = 2 * x
=============================================================================
