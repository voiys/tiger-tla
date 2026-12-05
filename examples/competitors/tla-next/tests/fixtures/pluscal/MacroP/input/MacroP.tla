---- MODULE MacroP ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroP
variables a = 1, b = 2, hist = <<>>;
macro Swap(u, v)
begin
  u := v || v := u;
end macro
macro Record(val)
begin
  hist := Append(hist, val);
end macro
begin
  m1: Swap(a, b);
      Record(a + b);
  m2: Swap(b, a);
  m3: Record(<<a, b>>);
end algorithm
*)

====
