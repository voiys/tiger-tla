---- MODULE LetRecursive ----
\* LET RECURSIVE: a definition in scope in its own body, using the names
\* bound around it (a parameter, a LET's definition, a quantifier's
\* variable), two that call each other, one passed as an argument.
EXTENDS Naturals
Apply(Op(_), v) == Op(v)
Sum(n) == LET RECURSIVE s(_)
              s(k) == IF k = 0 THEN 0 ELSE k + s(k - 1)
          IN s(n)
Scaled(m) == LET w == m * 10
                 RECURSIVE f(_)
                 f(k) == IF k = 0 THEN w ELSE m + f(k - 1)
             IN f(3)
Parity(n) == LET RECURSIVE ev(_), od(_)
                 ev(k) == IF k = 0 THEN TRUE ELSE od(k - 1)
                 od(k) == IF k = 0 THEN FALSE ELSE ev(k - 1)
             IN <<ev(n), od(n)>>
Passed == LET RECURSIVE g(_)
              g(k) == IF k = 0 THEN 1 ELSE 2 * g(k - 1)
          IN Apply(g, 5)
Each == \A j \in 1..3 : LET RECURSIVE h(_)
                            h(k) == IF k = 0 THEN j ELSE h(k - 1)
                        IN h(4) = j
ASSUME Sum(4) = 10
ASSUME Scaled(2) = 26
ASSUME Parity(5) = <<FALSE, TRUE>>
ASSUME Passed = 32
ASSUME Each
====
