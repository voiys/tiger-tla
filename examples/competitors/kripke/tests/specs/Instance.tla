------------------------------- MODULE Instance -----------------------------
(* INSTANCE with substitutions: Cap and v explicitly, Step and k by name.
   Next assigns the instance's v, which is w here; Bump, a definition of
   the instance, reads Step through the substitution. *)
EXTENDS Naturals

CONSTANT Step

VARIABLE w, k

I == INSTANCE InstanceInner WITH Cap <- 2 * Step, v <- w

Init == I!Init

Next == I!Next

Inv == w <= 2 * Step
=============================================================================
