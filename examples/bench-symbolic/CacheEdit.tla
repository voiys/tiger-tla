----------------------------- MODULE CacheEdit -----------------------------
(***************************************************************************)
(* Bucket 2B: incremental `ttla --cache` re-checks. bench/symbolic_bench.py *)
(* copies this module to a temp dir, populates the cache, then rewrites    *)
(* ONLY the `Inv ==` line below (invariant-only edit):                     *)
(*   pass edit    - Inv == x <= N /\ y <= N     (still holds,  rc = 0)     *)
(*   violate edit - Inv == x + y < 2 * N        (now violated, rc = 12)    *)
(* The violate edit proves the cache re-checks the modified invariant      *)
(* instead of returning a stale `ok`.                                      *)
(***************************************************************************)
EXTENDS Naturals

CONSTANT N

VARIABLES x, y

Init == x = 0 /\ y = 0

Next == \/ x < N /\ x' = x + 1 /\ UNCHANGED y
        \/ y < N /\ y' = y + 1 /\ UNCHANGED x

Inv == x + y <= 2 * N
=============================================================================
