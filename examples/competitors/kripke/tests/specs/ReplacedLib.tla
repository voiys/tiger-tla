----------------------------- MODULE ReplacedLib -----------------------------
(* Instantiated by Replaced: Bump, a constant operator, is an action there;
   None, an unbounded CHOOSE, is given a model value for this module. *)
EXTENDS Naturals

CONSTANT Bump(_, _)

VARIABLE x

None == CHOOSE v : v \notin Nat

Next == x < 3 /\ Bump(x, x')
=============================================================================
