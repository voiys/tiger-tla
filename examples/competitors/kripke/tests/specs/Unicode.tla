---- MODULE Unicode ----
\* TLA+ written with Unicode symbols, which SANY reads as their ASCII forms.
EXTENDS Naturals, Sequences, FiniteSets, TLC
VARIABLES x, s, f
S ≜ {1, 2, 3}
Init ≜ ∧ x ∈ S
       ∧ s = ⟨⟩
       ∧ f = [i ∈ S ↦ 0]
Next ≜ ∨ ∧ x < 3
         ∧ x' = x + 1
         ∧ s' = Append(s, x)
         ∧ f' = [f EXCEPT ![x] = @ + 1]
       ∨ ∧ x ≥ 3
         ∧ UNCHANGED ⟨x, s, f⟩
Inv ≜ ∧ x ∈ S ∪ {4}
      ∧ S ∩ {x} ⊆ S
      ∧ (x ≤ 3) ⇒ (x ≠ 9)
      ∧ ¬(x = 7)
      ∧ ∀ i ∈ DOMAIN f : f[i] ≥ 0
      ∧ ∃ i ∈ S : i ≤ x
      ∧ (x = 1) ≡ (x = 1)
      ∧ x ∉ {8}
      ∧ S × {1} ≠ {}
      ∧ S \ {1} ⊆ S
      ∧ Len(s ∘ s) = 2 * Len(s)
      ∧ 7 ÷ 2 = 3
Spec ≜ Init ∧ □[Next]_⟨x, s, f⟩
Live ≜ ◇(x = 3)
Leads ≜ (x = 1) ↝ (x = 3)
====
