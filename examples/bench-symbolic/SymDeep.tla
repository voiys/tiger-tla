------------------------------ MODULE SymDeep ------------------------------
(***************************************************************************)
(* Bucket 4A: deep-bound safety bug. The invariant fails only at depth     *)
(* Bad (= 40), beyond ttla's default `--symbolic-depth 32`, so BMC must be *)
(* run deep enough to find it. Expected verdict: violated (rc = 12).       *)
(***************************************************************************)
EXTENDS Naturals

\* @type: Int;
CONSTANT N
\* @type: Int;
CONSTANT Bad

VARIABLE
    \* @type: Int;
    x

Init == x = 0

Next == x < N /\ x' = x + 1

Spec == Init /\ [][Next]_x

Inv == x # Bad
=============================================================================
