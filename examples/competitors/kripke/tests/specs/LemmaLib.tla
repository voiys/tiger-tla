------------------------------- MODULE LemmaLib -------------------------------
(* A named assumption and named lemmas about K, which Lemmas evaluates for several K through a
   parameterized instance. *)
EXTENDS Naturals

CONSTANT K

ASSUME Natural == K >= 0

LEMMA Small == K < 10

LEMMA Doubled == 2 * K = K + K
=============================================================================
