---- MODULE Gossip ----
(* Vector clocks spread by gossip: every node counts its own events up to K and sends its whole
   clock to a node that lacks something of it; the receiver takes the maximum. The states are large
   (a function of functions, a set of records that hold functions, a history of records per node)
   and there are many of them, which is what checking temporal properties has to hold in memory
   (issue 20). Used by test/liveness.test.ts. *)
EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS N, K, Cap
Node == 1..N
VARIABLES clock, net, hist
vars == <<clock, net, hist>>

News(n, m) == \E i \in Node : clock[n][i] > clock[m][i]
Max(a, b) == IF a > b THEN a ELSE b

Init == /\ clock = [n \in Node |-> [i \in Node |-> 0]]
        /\ net = {}
        /\ hist = [n \in Node |-> <<>>]

Tick(n) == /\ clock[n][n] < K
           /\ clock' = [clock EXCEPT ![n][n] = @ + 1]
           /\ hist' = [hist EXCEPT ![n] = Append(@, [ev |-> "tick", at |-> clock[n][n] + 1])]
           /\ UNCHANGED net
Send(n, m) == /\ n # m
              /\ News(n, m)
              /\ Cardinality(net) < Cap
              /\ LET msg == [src |-> n, dst |-> m, vc |-> clock[n]]
                 IN  /\ msg \notin net
                     /\ net' = net \cup {msg}
              /\ UNCHANGED <<clock, hist>>
Recv(msg) == /\ net' = net \ {msg}
             /\ clock' = [clock EXCEPT ![msg.dst] = [i \in Node |-> Max(@[i], msg.vc[i])]]
             /\ hist' = IF \E i \in Node : msg.vc[i] > clock[msg.dst][i]
                        THEN [hist EXCEPT ![msg.dst] = Append(@, [ev |-> "recv", at |-> msg.src])]
                        ELSE hist
Next == \/ \E n \in Node : Tick(n)
        \/ \E n, m \in Node : Send(n, m)
        \/ \E msg \in net : Recv(msg)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
TypeOK == /\ \A n, i \in Node : clock[n][i] <= clock[i][i]
          /\ Cardinality(net) <= Cap
Converge == <>[](\A n, m \in Node : clock[n] = clock[m])
Spread == \A n \in Node : (clock[n][n] = K) ~> (\A m \in Node : clock[m][n] = K)
(* violated: nothing obliges the nodes to send *)
Lazy == Init /\ [][Next]_vars /\ WF_vars(\E n \in Node : Tick(n))
====
