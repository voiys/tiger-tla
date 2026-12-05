---- MODULE DieHard ----
EXTENDS Naturals
VARIABLES small, big

TypeOK == small \in 0..3 /\ big \in 0..5

Init == small = 0 /\ big = 0

FillSmall == small' = 3 /\ UNCHANGED big
FillBig   == big' = 5 /\ UNCHANGED small
EmptySmall == small' = 0 /\ UNCHANGED big
EmptyBig   == big' = 0 /\ UNCHANGED small

SmallToBig ==
  IF small + big <= 5
  THEN big' = small + big /\ small' = 0
  ELSE big' = 5 /\ small' = small - (5 - big)

BigToSmall ==
  IF small + big <= 3
  THEN small' = small + big /\ big' = 0
  ELSE small' = 3 /\ big' = big - (3 - small)

Next ==
  \/ FillSmall
  \/ FillBig
  \/ EmptySmall
  \/ EmptyBig
  \/ SmallToBig
  \/ BigToSmall

NotSolved == big # 4
====
