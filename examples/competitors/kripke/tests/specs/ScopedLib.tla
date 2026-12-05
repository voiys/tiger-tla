------------------------------ MODULE ScopedLib ------------------------------
(* Naturals instantiated locally: this module's own copies of Nat and -,
   which a configuration overrides with [ScopedLib] entries. *)
LOCAL INSTANCE Naturals

Small == {n \in Nat : n < 3}

Gap(a, b) == a - b

None == CHOOSE v : v \notin Small
=============================================================================
