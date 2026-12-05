---- MODULE CSyntaxWhileNested ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm CSyntaxWhileNested {
  variables i = 0, j = 0, sum = 0;
  {
    outer: while (i < 2) {
      j := 0;
      inner: while (j < 2) {
        sum := sum + 1;
        j := j + 1
      };
      i := i + 1
    };
    fin: assert sum = 4
  }
}
*)

====
