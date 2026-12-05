---- MODULE PcalCounter ----
EXTENDS Naturals

(*--algorithm Counter
variables x = 0;
begin
  Loop:
    while x < 3 do
      x := x + 1;
    end while;
end algorithm; *)
\* BEGIN TRANSLATION
\* END TRANSLATION

TypeOK == x \in 0..3
====
