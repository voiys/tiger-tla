------------------------------- MODULE Shapes --------------------------------
(* One of each construct kripke's first models use: records, functions,    *)
(* EXCEPT with @, LET, CASE with OTHER, CHOOSE, set constructors, bounded  *)
(* quantifiers over tuples, a recursive function, sequences and sets.      *)
EXTENDS Integers, Sequences, FiniteSets, TLC

CONSTANTS Nodes, Max

VARIABLES role, log, epoch

Roles == {"Primary", "Standby"}

Msg == [kind : {"beat", "ack"}, e : 0..Max]

Sum[s \in Seq(0..Max)] == IF s = <<>> THEN 0 ELSE Head(s) + Sum[Tail(s)]

Leader == CHOOSE n \in Nodes : role[n] = "Primary"

Others(n) == {m \in Nodes : m /= n}

Pairs == {<<a, b>> : a \in Nodes, b \in Nodes}

Init ==
    /\ role \in [Nodes -> Roles]
    /\ log = <<>>
    /\ epoch = [n \in Nodes |-> 0]

Bump(n) ==
    LET next == epoch[n] + 1
    IN  /\ next <= Max
        /\ epoch' = [epoch EXCEPT ![n] = @ + 1]
        /\ log' = Append(log, [kind |-> "beat", e |-> next])
        /\ UNCHANGED role

Swap ==
    /\ \E <<a, b>> \in Pairs : a /= b /\ role[a] = "Primary"
    /\ role' = [n \in Nodes |-> CASE role[n] = "Primary" -> "Standby"
                                  [] OTHER -> "Primary"]
    /\ UNCHANGED <<log, epoch>>

Next == Swap \/ \E n \in Nodes : Bump(n)

vars == <<role, log, epoch>>

TypeOK ==
    /\ role \in [Nodes -> Roles]
    /\ \A i \in 1..Len(log) : log[i] \in Msg
    /\ Cardinality({n \in Nodes : role[n] = "Primary"}) <= Cardinality(Nodes)

Grows == [][Len(log') >= Len(log)]_vars

Spec == Init /\ [][Next]_vars

=============================================================================
