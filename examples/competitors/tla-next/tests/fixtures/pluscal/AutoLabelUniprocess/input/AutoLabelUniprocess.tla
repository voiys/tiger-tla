---- MODULE AutoLabelUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm AutoLabelUniprocess
variables x = 0, y = 0;
procedure Inc()
begin
  x := x + 1;
  return;
end procedure
begin
  while x < 2 do
    call Inc();
    y := y + 1;
  end while;
  x := 0;
  x := 1;
  if y = 2 then
    goto Done;
  end if;
  y := 0;
end algorithm
*)

====
