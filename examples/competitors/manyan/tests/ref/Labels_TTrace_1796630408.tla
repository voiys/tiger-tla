---- MODULE Labels_TTrace_1796630408 ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, Labels

_expression ==
    LET Labels_TEExpression == INSTANCE Labels_TEExpression
    IN Labels_TEExpression!expression
----

_trace ==
    LET Labels_TETrace == INSTANCE Labels_TETrace
    IN Labels_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        x = (4)
    )
----

_init ==
    /\ x = _TETrace[1].x
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ x  = _TETrace[i].x
        /\ x' = _TETrace[j].x

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("Labels_TTrace_1796630408.json", _TETrace)

=============================================================================

 Note that you can extract this module `Labels_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `Labels_TEExpression.tla` file takes precedence 
  over the module `Labels_TEExpression` below).

---- MODULE Labels_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, Naturals, TLC, Labels

expression == 
    [
        \* To hide variables of the `Labels` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        x |-> x
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_xUnchanged |-> x = x'
        
        \* Format the `x` variable as Json value.
        \* ,_xJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(x)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_xModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].x # _TETrace[s-1].x
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated JSON file.

\*
\*---- MODULE Labels_TETrace ----
\*EXTENDS TLC, Labels, Json
\*
\*trace == LET s == JsonDeserialize("Labels_TTrace_1796630408.trace.json").counterexample.state
\*         IN [i \in DOMAIN s |-> s[i][2]]
\*
\*=============================================================================
\*

---- MODULE Labels_TETrace ----
EXTENDS TLC, Labels

trace == 
    <<
    ([x |-> 0]),
    ([x |-> 1]),
    ([x |-> 2]),
    ([x |-> 4])
    >>
----


=============================================================================

---- CONFIG Labels_TTrace_1796630408 ----

INVARIANT
    _inv

CHECK_DEADLOCK
    \* CHECK_DEADLOCK off because of PROPERTY or INVARIANT above.
    FALSE

INIT
    _init

NEXT
    _next

CONSTANT
    _TETrace <- _trace

ALIAS
    _expression
=============================================================================
\* Generated on Mon Dec 07 21:00:08 NZDT 2026