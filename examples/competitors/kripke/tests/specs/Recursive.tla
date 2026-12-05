----------------------------- MODULE Recursive -----------------------------
\* RECURSIVE operators: mutual recursion, an operator argument passed on to
\* the recursive call (a LAMBDA or a definition), and LET RECURSIVE; an
\* argument the body never uses is not evaluated, as TLC passes it by name.
EXTENDS Integers, Sequences

VARIABLE x

RECURSIVE IsEven(_), IsOdd(_)
IsEven(n) == IF n = 0 THEN TRUE ELSE IsOdd(n - 1)
IsOdd(n) == IF n = 0 THEN FALSE ELSE IsEven(n - 1)

RECURSIVE Fold(_, _, _)
Fold(Op(_, _), acc, s) ==
    IF s = <<>> THEN acc ELSE Fold(Op, Op(acc, Head(s)), Tail(s))

Plus(a, b) == a + b
Pick(a, b) == IF TRUE THEN a ELSE b

ASSUME /\ IsEven(10) /\ IsOdd(7) /\ Pick(1, 1 \div 0) = 1
       /\ Fold(Plus, 0, <<1, 2, 3, 4>>) = 10
       /\ Fold(LAMBDA a, b : a \o <<b * b>>, <<>>, <<1, 2, 3>>) = <<1, 4, 9>>
       /\ LET RECURSIVE F(_)
              F(n) == IF n = 0 THEN 1 ELSE n * F(n - 1)
          IN F(6) = 720

Init == x = 0
Next == x' = (x + 1) % 3
Folded == Fold(Plus, x, <<x, x>>) = 3 * x
=============================================================================
