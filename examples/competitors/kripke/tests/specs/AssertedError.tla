---------------------------- MODULE AssertedError ----------------------------
\* TLCExt's AssertError(err, exp): TRUE when evaluating exp fails with the
\* message err as TLC words it, its evaluator's ending in the place; FALSE
\* when exp has a value.
EXTENDS Naturals, Sequences, TLC, TLCExt

None == CHOOSE x \in {1, 2} : x > 2

ASSUME AssertError("The argument of Len should be a sequence, but instead it is:\n3", Len(3))
ASSUME AssertError("Attempted to compute the value of an expression of form\nCHOOSE x \\in S: P, but no element of S satisfied P.\nline 7, col 9 to line 7, col 35 of module AssertedError", None)
ASSUME AssertError("The first argument of Assert evaluated to FALSE; the second argument was:\n\"no\"", Assert(FALSE, "no"))
ASSUME ~AssertError("never", Len(<<1, 2>>))

VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
=============================================================================
