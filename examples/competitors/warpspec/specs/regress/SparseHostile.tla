---- MODULE SparseHostile ----
\* Sparse sets whose strings, keys, action names and comments spell calls of the sparse-set
\* helpers and Rust comment, raw string and char syntax: sp_build_9_9(x, y) sp_keep_8(z)
\* sp_build_999999_1( */ // r#"x"# "# 'a' '\''. The model defines the helpers its staged
\* calls need and no others
(* sp_build_9_9(x, y) /* sp_keep_8(z) */ sp_build_999999_1( // r#'a'# *)
EXTENDS Naturals, FiniteSets
VARIABLES sent, log
Tags == {"sp_build_9_9(x, y)", "sp_keep_8(z)", "sp_build_999999_1(",
         "*/ // r#\"raw\"# \"#", "'a' '\\''"}
Keys == {"sp_build_9_9(x, y)", "sp_keep_8(z)", "*/ r#\"k\"#"}
Msg == [from : 1..1000, tag : Tags]
TypeOK == /\ sent \subseteq Msg
          /\ Cardinality(sent) <= 3
          /\ log \in [Keys -> 0..3]
Init == /\ sent = {}
        /\ log = [k \in Keys |-> 0]
\* sp_build_999999_1(t) adds a message tagged t
sp_build_999999_1(t) == /\ Cardinality(sent) < 3
                        /\ sent' = sent \cup {[from |-> 1, tag |-> t]}
                        /\ log' = [log EXCEPT !["sp_build_9_9(x, y)"] = Cardinality(sent')]
\* sp_keep_8(z) drops the messages tagged z
sp_keep_8(z) == /\ \E m \in sent : m.tag = z
                /\ sent' = {m \in sent : m.tag # z}
                /\ log' = [log EXCEPT !["sp_keep_8(z)"] = Cardinality(sent')]
sp_build_9_9 == /\ sent # {}
                /\ \E m \in sent : sent' = (sent \ {m}) \cup {[from |-> 2, tag |-> m.tag]}
                /\ log' = [log EXCEPT !["*/ r#\"k\"#"] = Cardinality(sent')]
Next == \/ \E t \in Tags : sp_build_999999_1(t)
        \/ \E z \in Tags : sp_keep_8(z)
        \/ sp_build_9_9
Inv == \A m \in sent : m.tag \in Tags
====
