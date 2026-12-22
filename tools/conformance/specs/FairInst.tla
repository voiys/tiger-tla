---- MODULE FairInst ----
EXTENDS Integers
VARIABLE x

W == INSTANCE FairInstWorker WITH s <- x

SpecFair == W!WorkerSpec
SpecUnfair == W!WorkerUnfair
Live == W!Done
====
