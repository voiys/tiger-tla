---- MODULE ProcessSingletons ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcessSingletons
variables flag = [i \in {0, 1} |-> FALSE];
process Zero = 0
begin
  z1: flag[0] := TRUE;
  z2: await ~flag[1];
  z3: flag[0] := FALSE;
end process
process One = 1
variable tries = 0;
begin
  o1: flag[1] := TRUE;
  o2: if flag[0] then
        tries := tries + 1;
        flag[1] := FALSE;
        goto o1;
      end if;
  o3: flag[1] := FALSE;
end process
end algorithm
*)

====
