/-!
  Axiom audit for `proofs/lean/`.
  Confirms every proved theorem depends only on standard Lean axioms (zero sorryAx).
-/

import FieldBijection
import PorSoundness

#print axioms FieldBijection.encode_decode_unsigned
#print axioms FieldBijection.decode_encode_unsigned
#print axioms FieldBijection.unsigned_decode_injective
#print axioms FieldBijection.encode_decode_signed
#print axioms FieldBijection.decode_encode_signed
#print axioms FieldBijection.signed_decode_injective

#print axioms PorSoundness.inv_preserved_by_ample
#print axioms PorSoundness.commute_one_step
#print axioms PorSoundness.bad_reachable_after_ample
