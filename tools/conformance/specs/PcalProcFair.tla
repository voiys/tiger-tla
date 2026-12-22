---- MODULE PcalProcFair ----
EXTENDS Integers, Sequences, TLC

(* --algorithm ProcFair
variables
    total = 0,
    done = [i \in 1..2 |-> FALSE];

procedure AddStep(delta)
begin
    Apply:
        total := total + delta;
        return;
end procedure;

process Worker \in 1..2
variables pick = 1;
begin
    Choose:+
        either
            with d \in {1, 2} do
                pick := d;
            end with;
        or
            pick := 1;
        end either;
    DoCall:-
        call AddStep(pick);
    MarkDone:+
        done[self] := TRUE;
end process;
end algorithm; *)

AllDone == <>(done[1] /\ done[2])
BoundInv == total >= 0 /\ total <= 4
====
