/-!
  Abstract soundness certificate for Peled-style Partial-Order Reduction (C0-C3)
  on finite labeled transition systems (safety/invariant reachability).
  Std-only Lean 4 (zero Mathlib, zero sorry/admit/native_decide).
-/

namespace PorSoundness

/-- Abstract labeled transition system with state invariant `inv`. -/
structure Lts (S : Type) (A : Type) where
  step : A → S → Option S
  dep : A → A → Prop
  inv : S → Prop

/-- Action `a` is invisible if every `a`-transition preserves `inv`. -/
def Invisible {S A : Type} (lts : Lts S A) (a : A) : Prop :=
  ∀ s t, lts.step a s = some t → (lts.inv s ↔ lts.inv t)

/-- Actions `a` and `b` commute and do not disable one another when both are enabled. -/
def Independent {S A : Type} (lts : Lts S A) (a b : A) : Prop :=
  ¬ lts.dep a b ∧
  ∀ s sa sb,
    lts.step a s = some sa →
    lts.step b s = some sb →
    ∃ sab, lts.step b sa = some sab ∧ lts.step a sb = some sab

/-- Abstract C0-C3 ample-set condition at state `s` relative to a closed component `ample`. -/
structure ValidAmple {S A : Type} (lts : Lts S A) (s : S) (ample : A → Prop) : Prop where
  /-- C0: at least one ample action is enabled at `s`. -/
  c0_nonempty : ∃ a t, ample a ∧ lts.step a s = some t
  /-- C1: every non-ample action is independent of every ample action. -/
  c1_independent : ∀ a b, ample a → ¬ ample b → Independent lts a b
  /-- C2: every ample action is invisible to `inv`. -/
  c2_invisible : ∀ a, ample a → Invisible lts a

/-- Finite execution trace of length `n` from `s` to `t` using only actions outside `ample`. -/
inductive ReachOutside {S A : Type} (lts : Lts S A) (ample : A → Prop) :
    Nat → S → S → Prop where
  | refl (s : S) : ReachOutside lts ample 0 s s
  | step {n : Nat} {s m t : S} (b : A) :
      (¬ ample b) →
      lts.step b s = some m →
      ReachOutside lts ample n m t →
      ReachOutside lts ample (n + 1) s t

/-- C2 ensures any single ample transition preserves satisfaction of `inv`. -/
theorem inv_preserved_by_ample {S A : Type} (lts : Lts S A) (s t : S) (ample : A → Prop)
    (hvalid : ValidAmple lts s ample)
    (a : A) (ha : ample a) (hstep : lts.step a s = some t) :
    lts.inv s ↔ lts.inv t :=
  hvalid.c2_invisible a ha s t hstep

/-- Commuting one independent ample action `a` past a non-ample first step `b`. -/
theorem commute_one_step {S A : Type} (lts : Lts S A) (s sa sb : S) (ample : A → Prop)
    (hvalid : ValidAmple lts s ample)
    (a b : A) (ha : ample a) (hb : ¬ ample b)
    (hsa : lts.step a s = some sa)
    (hsb : lts.step b s = some sb) :
    ∃ sab, lts.step b sa = some sab ∧ lts.step a sb = some sab :=
  (hvalid.c1_independent a b ha hb).2 s sa sb hsa hsb

/--
  Deferral soundness lemma: if a bad state `bad` is reachable in `n` steps via actions
  outside `ample`, and an invisible ample action `a` commutes past every non-ample action
  without disabling it, then a bad state remains reachable from `sa` in `n` steps
  via actions outside `ample`.
-/
theorem bad_reachable_after_ample {S A : Type} (lts : Lts S A)
    (ample : A → Prop) (a : A)
    (hinv_a : Invisible lts a)
    (hcomm : ∀ b, ¬ ample b → Independent lts a b)
    {n : Nat} {s bad : S}
    (hreach : ReachOutside lts ample n s bad)
    (hbad : ¬ lts.inv bad) :
    ∀ sa, lts.step a s = some sa →
      ∃ bad', ReachOutside lts ample n sa bad' ∧ (¬ lts.inv bad') := by
  induction hreach with
  | refl s =>
    intro sa hsa
    refine ⟨sa, ReachOutside.refl sa, ?_⟩
    intro hinv_sa
    exact hbad ((hinv_a s sa hsa).mpr hinv_sa)
  | step b hb hsb hrest ih =>
    intro sa hsa
    cases (hcomm b hb).2 _ sa _ hsa hsb with
    | intro sab hpair =>
      cases hpair with
      | intro hsab_b hsab_a =>
        cases ih hbad sab hsab_a with
        | intro bad' hres =>
          exact ⟨bad', ReachOutside.step b hb hsab_b hres.1, hres.2⟩

end PorSoundness
