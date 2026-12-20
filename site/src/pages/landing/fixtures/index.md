# The fastest TLA+ model checker. One binary, no Java.

Version 0.15.0 · MITNC-1.0 license

One item left, two shoppers, and both get charged. **ttla** finds bugs like that. You write down the steps your app can take and a rule that must never break, in a small language called TLA+. ttla tries the steps in every order and shows you the shortest one that breaks the rule.

[Try this bug in your browser](https://tiger-tla.dev/playground?preset=oversell)

[Don't take our word for it. Check the benchmarks.](https://tiger-tla.dev/#benchmarks)

**Fig 1 · One item, two shoppers.** Both checkouts looked at the stock before either one paid, so both sold the last item. ttla tried every order and found this one in 4 steps.

1. Start: One item is left and nobody has paid yet.
2. Step 1 of 4: Alice's checkout sees one item left.
3. Step 2 of 4: Bob's checkout sees one left too, because Alice's order hasn't gone through yet.
4. Step 3 of 4: Alice's checkout marks the last item sold and charges her card.
5. Step 4 of 4: Bob's checkout trusts the old count and sells the item again, so both shoppers pay for it.

```sh
npx tiger-tla -workers auto --diff-trace Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

## You write the steps and one rule.

You don't paste in your code. You describe the part you want to check.

- **The rule.** Never charge more people than there are items. In the file it is one line, named `NoOversell`.
- **The start.** One item in stock. Alice and Bob are browsing. Nobody has paid.
- **The steps.** A checkout can look at the stock (`ReadStock`), then pay (`Checkout`). The file does not say who goes first. ttla tries every order.
- **The limits.** Two shoppers and one item, set in a second small file. ttla checks everything inside those limits and nothing outside them.

**Oversell.tla**

```tla
Checkout(b) ==                  \* UPDATE items SET stock = :seen - 1; charge card
  /\ step[b] = "read"
  /\ seen[b] > 0
  /\ stock' = seen[b] - 1
  /\ charged' = charged \cup {b}
  /\ step' = [step EXCEPT ![b] = "paid"]
  /\ UNCHANGED seen

NoOversell == Cardinality(charged) <= InitialStock
```

**Show all 37 lines**

```tla
---- MODULE Oversell ----
\* Checkout reads the stock into app memory, then writes back
\* "what I read minus one" and charges the card.
EXTENDS Integers, FiniteSets
CONSTANTS Buyers, InitialStock
VARIABLES stock, step, seen, charged

Init ==
  /\ stock = InitialStock
  /\ step = [b \in Buyers |-> "browsing"]
  /\ seen = [b \in Buyers |-> 0]
  /\ charged = {}

ReadStock(b) ==                 \* SELECT stock FROM items
  /\ step[b] = "browsing"
  /\ seen' = [seen EXCEPT ![b] = stock]
  /\ step' = [step EXCEPT ![b] = "read"]
  /\ UNCHANGED <<stock, charged>>

Checkout(b) ==                  \* UPDATE items SET stock = :seen - 1; charge card
  /\ step[b] = "read"
  /\ seen[b] > 0
  /\ stock' = seen[b] - 1
  /\ charged' = charged \cup {b}
  /\ step' = [step EXCEPT ![b] = "paid"]
  /\ UNCHANGED seen

SoldOut(b) ==
  /\ step[b] = "read"
  /\ seen[b] = 0
  /\ step' = [step EXCEPT ![b] = "sold out"]
  /\ UNCHANGED <<stock, seen, charged>>

Next == \E b \in Buyers : ReadStock(b) \/ Checkout(b) \/ SoldOut(b)

NoOversell == Cardinality(charged) <= InitialStock
====
```

**Oversell.cfg**

```cfg
CONSTANTS
  Buyers = {alice, bob}
  InitialStock = 1
INIT Init
NEXT Next
INVARIANT NoOversell
CHECK_DEADLOCK FALSE
```

**Full output**

```
Error: Invariant NoOversell is violated.
Error: The behavior up to this point is:
State 1: <Initial predicate>
/\ seen = (alice :> 0 @@ bob :> 0)
/\ step = (alice :> "browsing" @@ bob :> "browsing")
/\ stock = 1
/\ charged = {}

State 2: <ReadStock(alice) line 15, col 3 to line 18, col 33 of module Oversell>
/\ seen = (alice :> 1 @@ bob :> 0)
/\ step = (alice :> "read" @@ bob :> "browsing")

State 3: <ReadStock(bob) line 15, col 3 to line 18, col 33 of module Oversell>
/\ seen = (alice :> 1 @@ bob :> 1)
/\ step = (alice :> "read" @@ bob :> "read")

State 4: <Checkout(alice) line 21, col 3 to line 26, col 19 of module Oversell>
/\ step = (alice :> "paid" @@ bob :> "read")
/\ stock = 0
/\ charged = {alice}

State 5: <Checkout(bob) line 21, col 3 to line 26, col 19 of module Oversell>
/\ step = (alice :> "paid" @@ bob :> "paid")
/\ charged = {alice, bob}
13 states generated, 12 distinct states found, 3 states left on queue.
The depth of the complete state graph search is 5.
```

[Open `Oversell.tla` in the playground](https://tiger-tla.dev/playground?preset=oversell)

What ttla printed

```
Error: Invariant NoOversell is violated.

State 5: <Checkout(bob) line 21, col 3 to line 26, col 19 of module Oversell>
/\ step = (alice :> "paid" @@ bob :> "paid")
/\ charged = {alice, bob}
13 states generated, 12 distinct states found, 3 states left on queue.
The depth of the complete state graph search is 5.
```

`Error:` is good news here: ttla found the bug this example was built to show. The starting snapshot counts as state 1, so step 4 is State 5.

To run it yourself, save both files in one folder and run the command at the top of the page. The command exits with code 12 when a rule is broken, so an automated check fails on it.

## More bugs you can try in your browser

### Double charge

The app didn't get a reply, so it tried again. The payment went through twice.

`ChargedAtMostOnce` · `5 steps`

[Open `Retry.tla` in the playground](https://tiger-tla.dev/playground?preset=retry)

### Stale price

The price is now $20. The shop still shows $10, because a slow request put the old price back.

`CacheNotStale` · `5 steps`

[Open `CacheAside.tla` in the playground](https://tiger-tla.dev/playground?preset=cache)

### Lost transfer

The app takes 10 from Alice's balance and crashes before adding it to Bob's. When it restarts, the money is missing.

`MoneyConserved` · `4 steps`

[Open `Transfer.tla` in the playground](https://tiger-tla.dev/playground?preset=crash)

### Late save

Two servers take turns saving. One freezes, its turn runs out, and its old save lands on top of a newer one.

`NoStaleWrite` · `7 steps`

[Open `Lease.tla` in the playground](https://tiger-tla.dev/playground?preset=lease)
[See it step by step](https://tiger-tla.dev/#a-harder-one)

## A harder one: can a slow save undo a newer one?

Two servers save to the same place. To take turns, each asks for a numbered ticket that is good for a limited time. It works until one server freezes at the wrong moment.

**Fig 2 · Two servers, one ticket at a time.** Server 1 checks its ticket and then freezes. The ticket runs out, server 2 gets a new one and saves, and server 1's old save lands on top. ttla found these 7 steps. No shorter order breaks the rule.

1. Start: Neither server has a ticket yet, and nothing has been saved.
2. Step 1 of 7: Server 1 gets ticket 1, good until the clock hits 1.
3. Step 2 of 7: Server 1 checks its ticket, sees the clock is still at 0 and starts saving.
4. Step 3 of 7: While server 1 is frozen, the clock hits 1 and its ticket expires without it noticing.
5. Step 4 of 7: Ticket 1 has expired, so the dispenser gives server 2 ticket 2.
6. Step 5 of 7: Server 2 checks that its ticket is still good and starts saving.
7. Step 6 of 7: Server 2's changes arrive first and are saved with ticket 2.
8. Step 7 of 7: Server 1's changes arrive late and are saved after server 2's, so the tickets read 2, then 1.

[Open `Lease.tla` in the playground](https://tiger-tla.dev/playground?preset=lease). If you know this bug by name: it is a lock with a timeout, and the fix is a fencing token.

## How does it know there is no shorter way?

- **Nearest first.** ttla checks everything one step from the start before anything two steps away. So the first broken rule it meets is also the fewest steps from the start.
- **Never twice.** Every snapshot it has seen goes on file. A step that leads somewhere already on file is skipped.
- **The way back.** Each snapshot remembers the one it came from. From the broken one, ttla follows that trail back to the start. That trail is the replay you get.

**Fig 3 · The search behind the late save.** Each card is one snapshot of the two servers in the late save. The top shelf is the start, and each shelf below it is one more step. The first bad save is on shelf 8, which is 7 steps from the start.

1. Start: The starting snapshot goes on the top shelf: no tickets, nothing saved.
2. After 1 step: Only three things can happen first: time passes, server 1 gets a ticket, or server 2 does.
3. After 2 steps: From each of those, ttla tries every next step and files the 7 snapshots it has not seen before.
4. After 3 steps: 15 more are new, and anything already on file goes in the bin.
5. After 4 steps: 26 more, and every snapshot so far follows the rule.
6. After 5 steps: 34 more, among them one where both servers have started saving.
7. After 6 steps: 36 more, among them one where server 2's save is in and server 1's is still on its way.
8. After 7 steps: One of the 23 new snapshots has ticket 2 saved and then ticket 1, so the rule is broken and the search stops.
9. Shortest way found: ttla follows the broken snapshot back to the start, one shelf at a time. Those 7 steps are the replay.

[How the checker works](https://tiger-tla.dev/docs/explanation/architecture.md)

## Check what your app really did.

A check that passes says your description holds up. It says nothing about your code. So record what the app does, one line per step, and ttla tells you the first line the description does not allow.

Here an app asked a payment service to charge twice for the same payment. The service is supposed to charge once.

```json
{"state": {"client": "idle", "attempts": 0, "charges": 0}}
{"action": "Send", "state": {"client": "waiting", "attempts": 1, "charges": 0}}
{"action": "Timeout", "state": {"client": "idle", "attempts": 1, "charges": 0}}
{"action": "Send", "state": {"client": "waiting", "attempts": 2, "charges": 0}}
{"action": "ServerCharges", "state": {"client": "waiting", "attempts": 2, "charges": 1}}
{"action": "ServerCharges", "state": {"client": "waiting", "attempts": 2, "charges": 2}}
{"action": "GetReply", "state": {"client": "paid", "attempts": 2, "charges": 2}}
```

```
Trace validation: diverged (exit 20)
Lines: 7, matched: 5, hidden steps: 0, stutters: 0
Diverged at line: 6
Message: Trace diverged at line 6: no transition via action 'ServerCharges' matched (5 candidate actions enabled, max_hidden_steps=0).
Variable diffs:
  - charges: expected 1, observed 2
Candidate actions: GetReply(1), GetReply(2), ServerCharges(1), ServerCharges(2), Timeout
```

[Open `RetryWithKey.tla` in the playground](https://tiger-tla.dev/playground#spec=eyJ0bGEiOiItLS0tIE1PRFVMRSBSZXRyeVdpdGhLZXkgLS0tLVxuXFwqIEZpeDogZXZlcnkgYXR0ZW1wdCBjYXJyaWVzIHRoZSBzYW1lIElkZW1wb3RlbmN5LUtleS4gVGhlIHNlcnZlciBzdG9yZXMgdGhlXG5cXCoga2V5cyBpdCBoYXMgY2hhcmdlZCBhbmQgYW5zd2VycyBhIHJlcGVhdCB3aXRoIHRoZSBzYXZlZCByZXN1bHQgaW5zdGVhZC5cbkVYVEVORFMgSW50ZWdlcnNcbkNPTlNUQU5UIE1heEF0dGVtcHRzXG5WQVJJQUJMRVMgY2xpZW50LCBhdHRlbXB0cywgbmV0LCBjaGFyZ2VzLCBzZWVuS2V5c1xuXG5Jbml0ID09XG4gIC9cXCBjbGllbnQgPSBcImlkbGVcIiAvXFwgYXR0ZW1wdHMgPSAwXG4gIC9cXCBuZXQgPSB7fSAgICAgICAgICAgICAgICAgICAgXFwqIG1lc3NhZ2VzIGluIGZsaWdodFxuICAvXFwgY2hhcmdlcyA9IDBcbiAgL1xcIHNlZW5LZXlzID0ge30gICAgICAgICAgICAgICBcXCogc2VydmVyJ3MgaWRlbXBvdGVuY3kta2V5IHRhYmxlXG5cblNlbmQgPT0gICAgICAgICAgICAgICAgICAgICAgICAgIFxcKiBQT1NUIC9wYXksIElkZW1wb3RlbmN5LUtleTogazEgb24gZXZlcnkgdHJ5XG4gIC9cXCBjbGllbnQgPSBcImlkbGVcIiAvXFwgYXR0ZW1wdHMgPCBNYXhBdHRlbXB0c1xuICAvXFwgYXR0ZW1wdHMnID0gYXR0ZW1wdHMgKyAxXG4gIC9cXCBuZXQnID0gbmV0IFxcY3VwIHtbdHlwZSB8LT4gXCJwYXlcIiwgdHJ5IHwtPiBhdHRlbXB0cyArIDEsIGtleSB8LT4gXCJrMVwiXX1cbiAgL1xcIGNsaWVudCcgPSBcIndhaXRpbmdcIlxuICAvXFwgVU5DSEFOR0VEIDw8Y2hhcmdlcywgc2VlbktleXM-PlxuXG5TZXJ2ZXJDaGFyZ2VzKHQpID09ICAgICAgICAgICAgIFxcKiBzZXJ2ZXIgaGFuZGxlcyByZXF1ZXN0IG51bWJlciB0XG4gIC9cXCBMRVQgbSA9PSBbdHlwZSB8LT4gXCJwYXlcIiwgdHJ5IHwtPiB0LCBrZXkgfC0-IFwiazFcIl0gSU5cbiAgICAgL1xcIG0gXFxpbiBuZXRcbiAgICAgL1xcIGNoYXJnZXMnID0gSUYgbS5rZXkgXFxpbiBzZWVuS2V5cyBUSEVOIGNoYXJnZXMgRUxTRSBjaGFyZ2VzICsgMVxuICAgICAvXFwgc2VlbktleXMnID0gc2VlbktleXMgXFxjdXAge20ua2V5fVxuICAgICAvXFwgbmV0JyA9IChuZXQgXFwge219KSBcXGN1cCB7W3R5cGUgfC0-IFwib2tcIiwgdHJ5IHwtPiB0LCBrZXkgfC0-IG0ua2V5XX1cbiAgL1xcIFVOQ0hBTkdFRCA8PGNsaWVudCwgYXR0ZW1wdHM-PlxuXG5UaW1lb3V0ID09ICAgICAgICAgICAgICAgICAgICAgICBcXCogc2xvdyBhbmQgZGVhZCBsb29rIHRoZSBzYW1lIHRvIHRoZSBjbGllbnRcbiAgL1xcIGNsaWVudCA9IFwid2FpdGluZ1wiXG4gIC9cXCBjbGllbnQnID0gXCJpZGxlXCJcbiAgL1xcIFVOQ0hBTkdFRCA8PGF0dGVtcHRzLCBuZXQsIGNoYXJnZXMsIHNlZW5LZXlzPj5cblxuR2V0UmVwbHkodCkgPT0gICAgICAgICAgICAgICAgICBcXCogcmVwbHkgdG8gcmVxdWVzdCB0IHJlYWNoZXMgdGhlIGNsaWVudFxuICAvXFwgW3R5cGUgfC0-IFwib2tcIiwgdHJ5IHwtPiB0LCBrZXkgfC0-IFwiazFcIl0gXFxpbiBuZXQgL1xcIGNsaWVudCA9IFwid2FpdGluZ1wiXG4gIC9cXCBjbGllbnQnID0gXCJwYWlkXCJcbiAgL1xcIG5ldCcgPSBuZXQgXFwge1t0eXBlIHwtPiBcIm9rXCIsIHRyeSB8LT4gdCwga2V5IHwtPiBcImsxXCJdfVxuICAvXFwgVU5DSEFOR0VEIDw8YXR0ZW1wdHMsIGNoYXJnZXMsIHNlZW5LZXlzPj5cblxuTmV4dCA9PSBTZW5kIFxcLyBUaW1lb3V0IFxcLyBcXEUgdCBcXGluIDEuLk1heEF0dGVtcHRzIDogU2VydmVyQ2hhcmdlcyh0KSBcXC8gR2V0UmVwbHkodClcblxuQ2hhcmdlZEF0TW9zdE9uY2UgPT0gY2hhcmdlcyA8PSAxXG49PT09XG4iLCJjZmciOiJDT05TVEFOVCBNYXhBdHRlbXB0cyA9IDNcbklOSVQgSW5pdFxuTkVYVCBOZXh0XG5JTlZBUklBTlQgQ2hhcmdlZEF0TW9zdE9uY2VcbkNIRUNLX0RFQURMT0NLIEZBTFNFXG4iLCJkIjowLCJzIjowLCJ5IjowfQ)

- **From a log.** One JSON object per line: the values your app saw. Run `ttla --trace run.ndjson Spec.tla`.
- **Inside a test.** Call `push` once per step from C, C++, Zig or JavaScript (`npm i @tiger-tla/core`).

**Fig 4 · One payment, checked line by line.** The tape is the app's log, one line per frame. Each raised pin is one way things could be right now, after every line read so far. The log does not record everything, so sometimes two pins are up. Line 6 shows a second charge for the same payment. Every pin drops and ttla stops there.

1. Line 1 of 7: The app hasn't tried to pay yet and no money has been taken, so one pin is up.
2. Line 2 of 7: The app asks the service to take payment, and one pin stays up.
3. Line 3 of 7: The app stops waiting, but the request is still on its way, and one pin stays up.
4. Line 4 of 7: The app tries again, and the one raised pin now means both requests are on the way.
5. Line 5 of 7: The service charges once, but either request could have reached it first, so two pins are up.
6. Line 6 of 7: Line 6 shows a second charge for the same payment, so every pin drops and ttla stops here.

## ttla used the least CPU time.

The TLA+ Arena is an independent test. It runs the checkers on the same examples and adds up the CPU time. A shorter bar is less time.

[See the results on the TLA+ Arena](https://tlaplus-arena.julin.ai/checkers/ttla/index.html)
[How we benchmark](https://tiger-tla.dev/docs/explanation/benchmarks.md)

| Checker | CPU time |
|---|---|
| ttla | Shortest bar |
| tlx | Second shortest bar |
| Manyan | Third shortest bar |
| everystate | Fourth shortest bar |
| WarpSpec | Fifth shortest bar |
| TLC | Longest bar |

## Other commands

You don't need any of these to start.

| Command | What it does |
|---|---|
| `ttla debug Spec.tla` | A debugger that can step backwards. |
| `ttla mutate Spec.tla` | Plants small bugs in your file and tells you which ones your rules miss. |
| `ttla lsp` | Completions, errors and go-to-definition in your editor. |
| `ttla mcp` | Lets a coding agent check and explain your files. |
| `ttla pcal Spec.tla` | Already write PlusCal? This turns it into TLA+. |
| `ttla --prove Spec.tla` | Tries to prove a rule for every step, without listing every snapshot. |
| `ttla -json Spec.tla` | The result as one JSON object, for scripts. |

[Every flag and exit code](https://tiger-tla.dev/docs/reference/cli.md)

## Coming from TLC

Your `.tla` and `.cfg` files, the common TLC options and your exit-code checks work unchanged: swap `java -cp tla2tools.jar tlc2.TLC` for `ttla`.

[Moving from TLC](https://tiger-tla.dev/docs/guides/migrate-from-tlc.md)
[What ttla does not do](https://tiger-tla.dev/docs/explanation/limits.md)

## Install

**Homebrew**

```sh
brew install voiys/tap/tiger-tla
```

macOS and Linux.

Then run the example:

```sh
ttla Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

**Shell**

```sh
curl -fsSL https://tiger-tla.dev/install.sh | sh
```

macOS and Linux. Puts `ttla` in `~/.local/bin`.

Then run the example:

```sh
ttla Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

**PowerShell**

```sh
irm https://tiger-tla.dev/install.ps1 | iex
```

Windows.

Then run the example:

```sh
ttla Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

**npm**

```sh
npx tiger-tla -workers auto Spec.tla
```

No install. Needs Node.js.

Then run the example:

```sh
npx tiger-tla -workers auto Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

**Nix**

```sh
nix run github:voiys/tiger-tla -- -workers auto Spec.tla
```

Then run the example:

```sh
nix run github:voiys/tiger-tla -- -workers auto Oversell.tla
```

Get [`Oversell.tla`](https://tiger-tla.dev/specs/Oversell.tla) and [`Oversell.cfg`](https://tiger-tla.dev/specs/Oversell.cfg)

**MCP**

```sh
npx -y tiger-tla mcp
```

For coding agents. [Setup for Claude Code, Codex and others](https://tiger-tla.dev/downloads#channel-mcp).

**WASM SDK**

```sh
npm i @tiger-tla/core
```

The checker as a library for JavaScript and TypeScript.

[All downloads](https://tiger-tla.dev/downloads.md)

## Start with an example that already has a bug in it.

The example opens filled in. Change one line and check again.

A pass means ttla found no way to break the rule inside the limits you set.

[Open the playground](https://tiger-tla.dev/playground.md)
[Learn TLA+ in eight chapters](https://tiger-tla.dev/learn.md)