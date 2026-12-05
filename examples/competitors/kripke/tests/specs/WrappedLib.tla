------------------------------ MODULE WrappedLib ------------------------------
(* Ok is replaced in Wrapped's configuration by an operator that calls this
   original through an instance. *)
EXTENDS Naturals

Ok(n) == n < 3
=============================================================================
