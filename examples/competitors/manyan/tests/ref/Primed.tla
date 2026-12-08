---- MODULE Primed ----
\* In [f EXCEPT ![d] = e], @ is f[d], so @' is (f[d])': each form below,
\* after tlaplus#1521.
\* tlaplus#1521's forms of @': through a definition, under UNCHANGED, with
\* a path that changes, after a prior update, nested in the base, the path
\* or a selector, as an operator's argument, and under ENABLED. Ok holds in
\* every step.
VARIABLES x, ok
Index(b) == IF b THEN 2 ELSE 1
WithArg(v) == [<<v>> EXCEPT ![1] = @']
Init == x = FALSE /\ ok = TRUE
Next ==
    /\ x' = ~x
    /\ ok' = /\ [<<x>> EXCEPT ![1] = @'] = <<x'>>
             /\ [<<x>> EXCEPT ![1] = LET a == @ IN a'] = <<x'>>
             /\ [<<x>> EXCEPT ![1] = UNCHANGED @] = <<UNCHANGED x>>
             /\ [<<FALSE, TRUE>> EXCEPT ![Index(x)] = @'] = [<<FALSE, TRUE>> EXCEPT ![Index(x)] = x']
             /\ [<<x>> EXCEPT ![1] = ~@, ![1] = @'] = <<~x'>>
             /\ [<<<<x>>>> EXCEPT ![1] = [@ EXCEPT ![1] = @']] = <<<<x'>>>>
             /\ [<<1>> EXCEPT ![1] = [<<x>> EXCEPT ![@] = @']] = <<<<x'>>>>
             /\ [[a |-> <<x>>] EXCEPT !.a[1] = @'] = [a |-> <<x'>>]
             /\ WithArg(x) = <<x'>>
             /\ [<<x>> EXCEPT ![1] = @]' = <<x'>>
             /\ ENABLED (x' = ~x /\ [<<x>> EXCEPT ![1] = @'] = <<~x>>)
Ok == ok
====
