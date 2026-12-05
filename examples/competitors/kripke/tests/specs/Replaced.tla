------------------------------- MODULE Replaced -------------------------------
(* The configuration replaces Bump by BumpImpl, an action assigning the x'
   passed to it by name, and ReplacedLib's None by a model value, which
   L!None, the instance's copy, gets too. *)
EXTENDS Naturals

CONSTANT Bump(_, _)

VARIABLE x

L == INSTANCE ReplacedLib

BumpImpl(old, new) == new = old + 1

Init == x = 0

Next == L!Next

Inv == x /= L!None
=============================================================================
