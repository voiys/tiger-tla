---- MODULE CliSpecResource ----
EXTENDS Naturals, Sequences, TLC

CONSTANT Clients

(* --algorithm CliSpecResource {
  variables queue = <<>>, served = {};
  define {
    Waiting == Len(queue)
  }
  macro enqueue(c) { queue := Append(queue, c) }
  procedure serve(who)
    variable tmp = 0; {
    s1: tmp := who;
        served := served \cup {tmp};
    s2: return;
  }
  procedure log(who)
    variable tmp = 1; {
    l1: print <<who, tmp>>;
        return;
  }
  fair process (Client \in Clients)
    variable visits = 0; {
    c1: enqueue(self);
    c2: either { call serve(self) } or { call log(self) };
    c3: with (n \in 1..2) { visits := visits + n };
        assert visits > 0;
  }
  process (Server = "server") {
    v1: while (Waiting > 0) {
          await queue # <<>>;
          queue := Tail(queue);
        };
    v2: goto v1;
  }
} *)
====
