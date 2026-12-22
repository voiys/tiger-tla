/-!
  Abstract bijection theorems for `bitpack_ir.Field` encode/decode semantics.
  Std-only Lean 4 (zero Mathlib, zero sorry/admit/native_decide).
-/

namespace FieldBijection

/-- Bounds of an abstract packed field matching `bitpack_ir.Field`. -/
structure FieldSpec where
  width : Nat
  maxCode : Nat
  intBase : Option Int
  width_le_64 : width ≤ 64

/-- Inclusive maximum raw code representable in `width` bits. -/
def fieldMask (width : Nat) : Nat :=
  2 ^ width - 1

/-- Upper bound accepted by both `encode` and `decode` for raw codes. -/
def validRaw (f : FieldSpec) (raw : Nat) : Prop :=
  raw ≤ f.maxCode ∧ raw ≤ fieldMask f.width

/-- Abstract unsigned decode (identity when in range). -/
def decodeUnsigned (f : FieldSpec) (raw : Nat) : Option Nat :=
  if raw ≤ f.maxCode ∧ raw ≤ fieldMask f.width then some raw else none

/-- Abstract unsigned encode (identity when in range). -/
def encodeUnsigned (f : FieldSpec) (val : Nat) : Option Nat :=
  if val ≤ f.maxCode ∧ val ≤ fieldMask f.width then some val else none

theorem encode_decode_unsigned (f : FieldSpec) (raw val : Nat)
    (h : decodeUnsigned f raw = some val) :
    encodeUnsigned f val = some raw := by
  unfold decodeUnsigned at h
  unfold encodeUnsigned
  split at h
  · rename_i hok
    cases h
    simp [hok]
  · cases h

theorem decode_encode_unsigned (f : FieldSpec) (val raw : Nat)
    (h : encodeUnsigned f val = some raw) :
    decodeUnsigned f raw = some val := by
  unfold encodeUnsigned at h
  unfold decodeUnsigned
  split at h
  · rename_i hok
    cases h
    simp [hok]
  · cases h

theorem unsigned_decode_injective (f : FieldSpec) (r1 r2 v : Nat)
    (h1 : decodeUnsigned f r1 = some v)
    (h2 : decodeUnsigned f r2 = some v) :
    r1 = r2 := by
  have e1 := encode_decode_unsigned f r1 v h1
  have e2 := encode_decode_unsigned f r2 v h2
  rw [e1] at e2
  cases e2
  rfl

/-- Abstract signed-offset decode: `value = base + raw`. -/
def decodeSigned (f : FieldSpec) (base : Int) (raw : Nat) : Option Int :=
  if raw ≤ f.maxCode ∧ raw ≤ fieldMask f.width then
    some (base + Int.ofNat raw)
  else
    none

/-- Abstract signed-offset encode: `raw = (value - base).toNat` when nonnegative and in bounds. -/
def encodeSigned (f : FieldSpec) (base : Int) (val : Int) : Option Nat :=
  let dist : Int := val - base
  if hnonneg : dist ≥ 0 then
    let raw : Nat := dist.toNat
    if raw ≤ f.maxCode ∧ raw ≤ fieldMask f.width then some raw else none
  else
    none

theorem encode_decode_signed (f : FieldSpec) (base : Int) (raw : Nat) (val : Int)
    (h : decodeSigned f base raw = some val) :
    encodeSigned f base val = some raw := by
  unfold decodeSigned at h
  unfold encodeSigned
  split at h
  · rename_i hok
    cases h
    have hdist : (base + Int.ofNat raw) - base = Int.ofNat raw := by omega
    have hnonneg : (base + Int.ofNat raw) - base ≥ 0 := by omega
    simp [hnonneg, hdist, hok]
  · cases h

theorem decode_encode_signed (f : FieldSpec) (base : Int) (val : Int) (raw : Nat)
    (h : encodeSigned f base val = some raw) :
    decodeSigned f base raw = some val := by
  unfold encodeSigned at h
  unfold decodeSigned
  dsimp at h
  split at h
  · rename_i hnonneg
    split at h
    · rename_i hok
      cases h
      have hback : base + Int.ofNat (val - base).toNat = val := by omega
      simp [hok, hback]
    · cases h
  · cases h

theorem signed_decode_injective (f : FieldSpec) (base : Int) (r1 r2 : Nat) (v : Int)
    (h1 : decodeSigned f base r1 = some v)
    (h2 : decodeSigned f base r2 = some v) :
    r1 = r2 := by
  have e1 := encode_decode_signed f base r1 v h1
  have e2 := encode_decode_signed f base r2 v h2
  rw [e1] at e2
  cases e2
  rfl

end FieldBijection
