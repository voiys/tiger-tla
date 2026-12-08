// Curated playground examples: progressive ramp from everyday machines and deceivingly simple bugs
// to concurrency, distributed protocols, PlusCal, and symbolic proofs.
// Every preset uses descriptive symbols and is parity-verified against tiger-tla.wasm and TLC.

export const DEFAULT_PRESET_ID = "last-ticket";

export const PRESET_GROUPS = [
  {
    "id": "everyday",
    "label": "Everyday machines"
  },
  {
    "id": "bugs",
    "label": "Deceivingly simple bugs"
  },
  {
    "id": "stuck",
    "label": "Getting stuck (dead ends)"
  },
  {
    "id": "loops",
    "label": "Endless loops"
  },
  {
    "id": "concurrency",
    "label": "Concurrency & locks"
  },
  {
    "id": "protocols",
    "label": "Distributed protocols"
  },
  {
    "id": "pluscal",
    "label": "PlusCal algorithms"
  },
  {
    "id": "proofs",
    "label": "Proofs & huge state spaces"
  }
];

export const PRESETS = [
  {
    "id": "light-switch",
    "group": "everyday",
    "name": "Light switch",
    "note": "The smallest possible state machine: two states, two transitions. Click the circles to walk the graph.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LightSwitch ----\n\\* A single lamp that can only be off or on.\nVARIABLE lamp\n\nInit == lamp = \"off\"\n\nTurnOn  == lamp = \"off\" /\\ lamp' = \"on\"\nTurnOff == lamp = \"on\"  /\\ lamp' = \"off\"\n\nNext == TurnOn \\/ TurnOff\n\nValidState == lamp \\in {\"off\", \"on\"}\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT ValidState\n"
  },
  {
    "id": "turnstile",
    "group": "everyday",
    "name": "Subway turnstile",
    "note": "Insert a coin to unlock, push through to lock again. A clean 2-step cycle with a coin counter.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Turnstile ----\nEXTENDS Naturals\n\\* A station gate: pay to unlock, then push through.\nVARIABLES gate, coins\n\nInit == gate = \"locked\" /\\ coins = 0\n\nInsertCoin ==\n  /\\ gate = \"locked\"\n  /\\ coins < 3\n  /\\ gate' = \"open\"\n  /\\ coins' = coins + 1\n\nPushThrough ==\n  /\\ gate = \"open\"\n  /\\ gate' = \"locked\"\n  /\\ UNCHANGED coins\n\nReset ==\n  /\\ gate = \"locked\"\n  /\\ coins = 3\n  /\\ coins' = 0\n  /\\ UNCHANGED gate\n\nNext == InsertCoin \\/ PushThrough \\/ Reset\n\nNeverFreeEntry == gate = \"open\" => coins > 0\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NeverFreeEntry\n"
  },
  {
    "id": "traffic-light",
    "group": "everyday",
    "name": "Traffic light intersection",
    "note": "Two crossing lights take turns so both directions are never green at the same time.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TrafficLight ----\n\\* Two perpendicular road lights take turns at an intersection.\nVARIABLES northSouth, eastWest\n\nColors == {\"red\", \"yellow\", \"green\"}\n\nInit == northSouth = \"green\" /\\ eastWest = \"red\"\n\nNorthSouthYellow ==\n  /\\ northSouth = \"green\"\n  /\\ northSouth' = \"yellow\"\n  /\\ UNCHANGED eastWest\n\nNorthSouthRed ==\n  /\\ northSouth = \"yellow\"\n  /\\ northSouth' = \"red\"\n  /\\ eastWest' = \"green\"\n\nEastWestYellow ==\n  /\\ eastWest = \"green\"\n  /\\ eastWest' = \"yellow\"\n  /\\ UNCHANGED northSouth\n\nEastWestRed ==\n  /\\ eastWest = \"yellow\"\n  /\\ eastWest' = \"red\"\n  /\\ northSouth' = \"green\"\n\nNext ==\n  \\/ NorthSouthYellow \\/ NorthSouthRed\n  \\/ EastWestYellow   \\/ EastWestRed\n\nValidColors == northSouth \\in Colors /\\ eastWest \\in Colors\nNeverBothGreen == ~(northSouth = \"green\" /\\ eastWest = \"green\")\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT ValidColors\nINVARIANT NeverBothGreen\n"
  },
  {
    "id": "pin-lock",
    "group": "everyday",
    "name": "Door lock with PIN",
    "note": "Three wrong tries lock the keypad. Click around the branching tree to see every path.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE PinLock ----\nEXTENDS Naturals\n\\* Keypad allows up to 3 wrong PINs before locking out.\nVARIABLES door, wrongAttempts\n\nInit == door = \"closed\" /\\ wrongAttempts = 0\n\nRightPin ==\n  /\\ door = \"closed\"\n  /\\ door' = \"open\"\n  /\\ wrongAttempts' = 0\n\nWrongPin ==\n  /\\ door = \"closed\"\n  /\\ wrongAttempts < 3\n  /\\ wrongAttempts' = wrongAttempts + 1\n  /\\ door' = IF wrongAttempts + 1 = 3 THEN \"locked_out\" ELSE \"closed\"\n\nCloseDoor ==\n  /\\ door = \"open\"\n  /\\ door' = \"closed\"\n  /\\ UNCHANGED wrongAttempts\n\nAdminReset ==\n  /\\ door = \"locked_out\"\n  /\\ door' = \"closed\"\n  /\\ wrongAttempts' = 0\n\nNext == RightPin \\/ WrongPin \\/ CloseDoor \\/ AdminReset\n\nNeverOpenWhenLockedOut == ~(door = \"open\" /\\ wrongAttempts = 3)\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NeverOpenWhenLockedOut\n"
  },
  {
    "id": "vending-machine",
    "group": "everyday",
    "name": "Vending machine",
    "note": "Insert $1 or $2 coins, buy a $2 snack, or refund. Every path keeps the balance non-negative.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE VendingMachine ----\nEXTENDS Naturals\n\\* Snack costs 2. Accepts 1 or 2 coins, up to 3 credit.\nVARIABLES credit, snacks\n\nInit == credit = 0 /\\ snacks = 2\n\nInsert1 ==\n  /\\ credit <= 2\n  /\\ credit' = credit + 1\n  /\\ UNCHANGED snacks\n\nInsert2 ==\n  /\\ credit <= 1\n  /\\ credit' = credit + 2\n  /\\ UNCHANGED snacks\n\nBuySnack ==\n  /\\ credit >= 2\n  /\\ snacks > 0\n  /\\ credit' = credit - 2\n  /\\ snacks' = snacks - 1\n\nRefund ==\n  /\\ credit > 0\n  /\\ credit' = 0\n  /\\ UNCHANGED snacks\n\nRestock ==\n  /\\ snacks = 0\n  /\\ credit = 0\n  /\\ snacks' = 2\n  /\\ UNCHANGED credit\n\nNext == Insert1 \\/ Insert2 \\/ BuySnack \\/ Refund \\/ Restock\n\nBoundedCredit == credit <= 3\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT BoundedCredit\n"
  },
  {
    "id": "undo-redo",
    "group": "everyday",
    "name": "Undo / redo history",
    "note": "Typing clears the redo stack; undo and redo move back and forth along reversible edges.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE UndoRedo ----\nEXTENDS Naturals\n\\* Text length with an undo depth and redo depth (max 3 edits).\nVARIABLES undo, redo\n\nInit == undo = 0 /\\ redo = 0\n\nType ==\n  /\\ undo < 3\n  /\\ undo' = undo + 1\n  /\\ redo' = 0\n\nUndo ==\n  /\\ undo > 0\n  /\\ undo' = undo - 1\n  /\\ redo' = redo + 1\n\nRedo ==\n  /\\ redo > 0\n  /\\ undo' = undo + 1\n  /\\ redo' = redo - 1\n\nNext == Type \\/ Undo \\/ Redo\n\nTotalBounded == undo + redo <= 3\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT TotalBounded\n"
  },
  {
    "id": "thermostat",
    "group": "everyday",
    "name": "Room thermostat",
    "note": "Heater turns on below 68 and off above 71, creating a steady band without rapid flipping.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Thermostat ----\nEXTENDS Naturals\n\\* Simple hysteresis controller: heat turns on at 67, off at 72.\nVARIABLES temperature, heater\n\nInit == temperature = 69 /\\ heater = \"off\"\n\nWarmUp ==\n  /\\ heater = \"on\"\n  /\\ temperature < 72\n  /\\ temperature' = temperature + 1\n  /\\ heater' = IF temperature + 1 >= 72 THEN \"off\" ELSE \"on\"\n\nCoolDown ==\n  /\\ heater = \"off\"\n  /\\ temperature > 67\n  /\\ temperature' = temperature - 1\n  /\\ heater' = IF temperature - 1 <= 67 THEN \"on\" ELSE \"off\"\n\nNext == WarmUp \\/ CoolDown\n\nComfortableRange == temperature >= 67 /\\ temperature <= 72\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT ComfortableRange\n"
  },
  {
    "id": "order-status",
    "group": "everyday",
    "name": "Online order flow",
    "note": "Orders move from cart to paid, shipped, and delivered — never jumping from unpaid to shipped.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE OrderFlow ----\n\\* Lifecycle of a store order from cart to delivery.\nVARIABLES status, paid\n\nInit == status = \"cart\" /\\ paid = FALSE\n\nPay ==\n  /\\ status = \"cart\"\n  /\\ status' = \"paid\"\n  /\\ paid' = TRUE\n\nShip ==\n  /\\ status = \"paid\"\n  /\\ status' = \"shipped\"\n  /\\ UNCHANGED paid\n\nDeliver ==\n  /\\ status = \"shipped\"\n  /\\ status' = \"delivered\"\n  /\\ UNCHANGED paid\n\nCancel ==\n  /\\ status \\in {\"cart\", \"paid\"}\n  /\\ status' = \"canceled\"\n  /\\ paid' = FALSE\n\nNewOrder ==\n  /\\ status \\in {\"delivered\", \"canceled\"}\n  /\\ status' = \"cart\"\n  /\\ paid' = FALSE\n\nNext == Pay \\/ Ship \\/ Deliver \\/ Cancel \\/ NewOrder\n\nOnlyShipIfPaid == status \\in {\"shipped\", \"delivered\"} => paid\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT OnlyShipIfPaid\n"
  },
  {
    "id": "last-ticket",
    "group": "bugs",
    "name": "Two buyers, one last ticket",
    "note": "Both buyers see 1 ticket left before either buys. Add tickets > 0 to AliceBuys and BobBuys to fix.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LastTicket ----\nEXTENDS Integers\n\\* Two people try to buy the last concert ticket at the same time.\nVARIABLES tickets, alice, bob\n\nInit == tickets = 1 /\\ alice = \"browsing\" /\\ bob = \"browsing\"\n\nAliceChecks ==\n  /\\ alice = \"browsing\"\n  /\\ tickets > 0             \\* Sees 1 ticket left\n  /\\ alice' = \"buying\"\n  /\\ UNCHANGED <<tickets, bob>>\n\nAliceBuys ==\n  /\\ alice = \"buying\"\n  /\\ tickets' = tickets - 1  \\* Deducts without re-checking!\n  /\\ alice' = \"done\"\n  /\\ UNCHANGED bob\n\nBobChecks ==\n  /\\ bob = \"browsing\"\n  /\\ tickets > 0\n  /\\ bob' = \"buying\"\n  /\\ UNCHANGED <<tickets, alice>>\n\nBobBuys ==\n  /\\ bob = \"buying\"\n  /\\ tickets' = tickets - 1\n  /\\ bob' = \"done\"\n  /\\ UNCHANGED alice\n\nNext == AliceChecks \\/ AliceBuys \\/ BobChecks \\/ BobBuys\n\nNeverOversold == tickets >= 0\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NeverOversold\n"
  },
  {
    "id": "double-charge",
    "group": "bugs",
    "name": "Double-click checkout",
    "note": "Clicking Pay twice before a receipt arrives charges the card twice. Add ~receipt to ProcessPayment to fix.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE DoubleCharge ----\nEXTENDS Naturals\n\\* A shopper clicks Pay, gets a slow screen, and clicks Pay again.\nVARIABLES pending, charges, receipt\n\nInit == pending = 0 /\\ charges = 0 /\\ receipt = FALSE\n\nClickPay ==\n  /\\ ~receipt\n  /\\ pending < 2             \\* User can click Pay twice before a receipt arrives\n  /\\ pending' = pending + 1\n  /\\ UNCHANGED <<charges, receipt>>\n\nProcessPayment ==\n  /\\ pending > 0\n  /\\ pending' = pending - 1\n  /\\ charges' = charges + 1  \\* No idempotency check!\n  /\\ receipt' = TRUE\n\nNext == ClickPay \\/ ProcessPayment\n\nChargedAtMostOnce == charges <= 1\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT ChargedAtMostOnce\n"
  },
  {
    "id": "cancel-vs-ship",
    "group": "bugs",
    "name": "Cancel vs. ship race",
    "note": "Warehouse starts packing while support cancels, leaving the order both shipped and refunded. Require order = \"paid\" in HandToCarrier to fix.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE CancelVsShip ----\n\\* Support cancels an order while the warehouse is packing it.\nVARIABLES order, warehouse, refunded\n\nInit == order = \"paid\" /\\ warehouse = \"idle\" /\\ refunded = FALSE\n\nStartPacking ==\n  /\\ order = \"paid\"\n  /\\ warehouse = \"idle\"\n  /\\ warehouse' = \"packing\"\n  /\\ UNCHANGED <<order, refunded>>\n\nCustomerCancels ==\n  /\\ order = \"paid\"\n  /\\ order' = \"canceled\"\n  /\\ refunded' = TRUE\n  /\\ UNCHANGED warehouse\n\nHandToCarrier ==\n  /\\ warehouse = \"packing\"   \\* Forgot to check if order was canceled!\n  /\\ warehouse' = \"shipped\"\n  /\\ UNCHANGED <<order, refunded>>\n\nNext == StartPacking \\/ CustomerCancels \\/ HandToCarrier\n\nNeverBothShippedAndRefunded == ~(warehouse = \"shipped\" /\\ refunded)\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NeverBothShippedAndRefunded\n"
  },
  {
    "id": "atm-withdraw",
    "group": "bugs",
    "name": "Two ATMs, one account",
    "note": "Two cards both see $100 before either withdraws $60, dropping the account to -$20. Re-check balance >= 60 on dispense to fix.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TwoAtms ----\nEXTENDS Integers\n\\* Joint account starts with 100; each ATM tries to withdraw 60.\nVARIABLES balance, atm1, atm2\n\nInit == balance = 100 /\\ atm1 = \"ready\" /\\ atm2 = \"ready\"\n\nAtm1Check ==\n  /\\ atm1 = \"ready\"\n  /\\ balance >= 60\n  /\\ atm1' = \"dispensing\"\n  /\\ UNCHANGED <<balance, atm2>>\n\nAtm1Dispense ==\n  /\\ atm1 = \"dispensing\"\n  /\\ balance' = balance - 60\n  /\\ atm1' = \"done\"\n  /\\ UNCHANGED atm2\n\nAtm2Check ==\n  /\\ atm2 = \"ready\"\n  /\\ balance >= 60\n  /\\ atm2' = \"dispensing\"\n  /\\ UNCHANGED <<balance, atm1>>\n\nAtm2Dispense ==\n  /\\ atm2 = \"dispensing\"\n  /\\ balance' = balance - 60\n  /\\ atm2' = \"done\"\n  /\\ UNCHANGED atm1\n\nNext == Atm1Check \\/ Atm1Dispense \\/ Atm2Check \\/ Atm2Dispense\n\nNoOverdraft == balance >= 0\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NoOverdraft\n"
  },
  {
    "id": "bank-transfer",
    "group": "bugs",
    "name": "Money vanishing mid-transfer",
    "note": "Splitting debit and credit into two separate steps lets an audit see $10 missing in between.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE BankTransfer ----\nEXTENDS Naturals\n\\* Moving 10 from Checking to Savings in two non-atomic steps.\nVARIABLES checking, savings, step\n\nInit == checking = 10 /\\ savings = 0 /\\ step = \"start\"\n\nDebitChecking ==\n  /\\ step = \"start\"\n  /\\ checking' = checking - 10\n  /\\ step' = \"debited\"\n  /\\ UNCHANGED savings\n\nCreditSavings ==\n  /\\ step = \"debited\"\n  /\\ savings' = savings + 10\n  /\\ step' = \"done\"\n  /\\ UNCHANGED checking\n\nNext == DebitChecking \\/ CreditSavings\n\nTotalConserved == checking + savings = 10\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT TotalConserved\n"
  },
  {
    "id": "stale-cache",
    "group": "bugs",
    "name": "Stale cache after update",
    "note": "A slow reader loads the old price, the database updates to $20, then the reader writes $10 back into the cache.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE StaleCache ----\n\\* Cache-aside bug: slow reader caches an old value after a write.\nVARIABLES database, cache, reader\n\nInit == database = \"$10\" /\\ cache = \"empty\" /\\ reader = \"idle\"\n\nReaderReadsDatabase ==\n  /\\ reader = \"idle\"\n  /\\ cache = \"empty\"\n  /\\ reader' = database      \\* Captures current price (\"$10\")\n  /\\ UNCHANGED <<database, cache>>\n\nUpdatePrice ==\n  /\\ database = \"$10\"\n  /\\ database' = \"$20\"\n  /\\ cache' = \"empty\"        \\* Invalidates cache\n  /\\ UNCHANGED reader\n\nReaderFillsCache ==\n  /\\ reader # \"idle\"\n  /\\ cache' = reader         \\* Writes stale \"$10\" back into cache!\n  /\\ reader' = \"idle\"\n  /\\ UNCHANGED database\n\nNext == ReaderReadsDatabase \\/ UpdatePrice \\/ ReaderFillsCache\n\nCacheMatchesDatabase == cache = \"empty\" \\/ cache = database\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT CacheMatchesDatabase\n"
  },
  {
    "id": "reset-link",
    "group": "bugs",
    "name": "Reusable password reset link",
    "note": "Checking a one-time link before marking it used lets two requests both pass validation and reset the password twice.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE ResetLink ----\nEXTENDS Naturals\n\\* One-time password reset token checked and burned in two steps.\nVARIABLES tokenValid, request1, request2, resets\n\nInit == tokenValid = TRUE /\\ request1 = \"new\" /\\ request2 = \"new\" /\\ resets = 0\n\nRequest1Checks ==\n  /\\ request1 = \"new\"\n  /\\ tokenValid\n  /\\ request1' = \"ok\"\n  /\\ UNCHANGED <<tokenValid, request2, resets>>\n\nRequest1Resets ==\n  /\\ request1 = \"ok\"\n  /\\ tokenValid' = FALSE\n  /\\ resets' = resets + 1\n  /\\ request1' = \"done\"\n  /\\ UNCHANGED request2\n\nRequest2Checks ==\n  /\\ request2 = \"new\"\n  /\\ tokenValid\n  /\\ request2' = \"ok\"\n  /\\ UNCHANGED <<tokenValid, request1, resets>>\n\nRequest2Resets ==\n  /\\ request2 = \"ok\"\n  /\\ tokenValid' = FALSE\n  /\\ resets' = resets + 1\n  /\\ request2' = \"done\"\n  /\\ UNCHANGED request1\n\nNext == Request1Checks \\/ Request1Resets \\/ Request2Checks \\/ Request2Resets\n\nUsedAtMostOnce == resets <= 1\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT UsedAtMostOnce\n"
  },
  {
    "id": "rate-limiter",
    "group": "bugs",
    "name": "Rate limiter off-by-one",
    "note": "Using <= 3 instead of < 3 allows a 4th request through an API limit of 3 per window.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE RateLimiter ----\nEXTENDS Naturals\n\\* API window should allow at most 3 requests before resetting.\nVARIABLES count\n\nInit == count = 0\n\nAllowRequest ==\n  /\\ count <= 3              \\* Bug: should be count < 3\n  /\\ count' = count + 1\n\nResetWindow ==\n  /\\ count > 0\n  /\\ count' = 0\n\nNext == AllowRequest \\/ ResetWindow\n\nWithinLimit == count <= 3\n====\n",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT WithinLimit\n"
  },
  {
    "id": "diehard",
    "group": "bugs",
    "name": "Die Hard water jugs",
    "note": "Puzzle: the rule claims 4 gallons is impossible, so the failing path is the shortest solution.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE DieHard ----\nEXTENDS Naturals\nVARIABLES small, big\n\nInit == small = 0 /\\ big = 0\n\nFillSmall  == small' = 3 /\\ big' = big\nFillBig    == big' = 5 /\\ small' = small\nEmptySmall == small' = 0 /\\ big' = big\nEmptyBig   == big' = 0 /\\ small' = small\n\nSmallToBig ==\n  IF small + big <= 5\n  THEN big' = small + big /\\ small' = 0\n  ELSE big' = 5 /\\ small' = small - (5 - big)\n\nBigToSmall ==\n  IF small + big <= 3\n  THEN small' = small + big /\\ big' = 0\n  ELSE small' = 3 /\\ big' = big - (3 - small)\n\nNext ==\n  \\/ FillSmall \\/ FillBig \\/ EmptySmall \\/ EmptyBig\n  \\/ SmallToBig \\/ BigToSmall\n\nNotSolved == big # 4\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NotSolved",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/DieHard"
    }
  },
  {
    "id": "river",
    "group": "bugs",
    "name": "River crossing",
    "note": "Only 10 safe states exist. The path ferries the goat first and brings it back once.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE RiverCrossing ----\n\\* A farmer ferries a wolf, a goat and a cabbage across a river. The boat holds\n\\* the farmer and at most one passenger. Left alone, the wolf eats the goat and\n\\* the goat eats the cabbage.\nItems == {\"wolf\", \"goat\", \"cabbage\"}\n\nVARIABLES farmer, left   \\* the farmer's bank, and the items on the left bank\n\nInit == farmer = \"left\" /\\ left = Items\n\nOther(side) == IF side = \"left\" THEN \"right\" ELSE \"left\"\n\n\\* The bank the farmer is not on must be safe.\nSafe(f, l) ==\n  LET alone == IF f = \"left\" THEN Items \\ l ELSE l\n  IN  /\\ ~({\"wolf\", \"goat\"} \\subseteq alone)\n      /\\ ~({\"goat\", \"cabbage\"} \\subseteq alone)\n\nCrossAlone ==\n  /\\ farmer' = Other(farmer)\n  /\\ left' = left\n  /\\ Safe(farmer', left')\n\nCarry(x) ==\n  /\\ x \\in (IF farmer = \"left\" THEN left ELSE Items \\ left)\n  /\\ farmer' = Other(farmer)\n  /\\ left' = IF farmer = \"left\" THEN left \\ {x} ELSE left \\cup {x}\n  /\\ Safe(farmer', left')\n\nNext == CrossAlone \\/ \\E x \\in Items : Carry(x)\n\nNotSolved == ~(farmer = \"right\" /\\ left = {})\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT NotSolved"
  },
  {
    "id": "hanoi",
    "group": "bugs",
    "name": "Tower of Hanoi",
    "note": "Three disks on three pegs, drawn as three linked triangles. The failing path is the 7-move solution.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Hanoi ----\nEXTENDS Naturals, Sequences\nCONSTANT NumDisks\nVARIABLE peg\n\nPegs == {1, 2, 3}\nDisks == 1..NumDisks\n\nInit == peg = [p \\in Pegs |-> IF p = 1 THEN [i \\in 1..NumDisks |-> i] ELSE <<>>]\n\nCanMove(from, to) ==\n  /\\ from # to\n  /\\ peg[from] # <<>>\n  /\\ IF peg[to] = <<>> THEN TRUE ELSE Head(peg[from]) < Head(peg[to])\n\nMove(from, to) ==\n  /\\ CanMove(from, to)\n  /\\ peg' = [peg EXCEPT ![from] = Tail(@), ![to] = <<Head(peg[from])>> \\o @]\n\nNext == \\E a, b \\in Pegs : Move(a, b)\n\nLegalPegs ==\n  \\A p \\in Pegs : \\A i \\in 1..Len(peg[p]) :\n    \\A j \\in (i + 1)..Len(peg[p]) : peg[p][i] < peg[p][j]\n\nNotSolved == Len(peg[3]) # NumDisks\n====",
    "cfg": "CONSTANT NumDisks = 3\nINIT Init\nNEXT Next\nINVARIANT LegalPegs\nINVARIANT NotSolved",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/tower_of_hanoi"
    }
  },
  {
    "id": "bounded-counter",
    "group": "bugs",
    "name": "Bounded counter (off-by-one)",
    "note": "Checking <= Limit instead of < Limit lets the counter overshoot its limit by 1.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE BoundedCounter ----\nEXTENDS Naturals\nCONSTANT Limit\nVARIABLE count\n\nInit == count = 0\n\nIncrement ==\n  /\\ count <= Limit\n  /\\ count' = count + 1\n\nDecrement ==\n  /\\ count > 0\n  /\\ count' = count - 1\n\nNext == Increment \\/ Decrement\n\nInBounds == count <= Limit\n====",
    "cfg": "CONSTANT Limit = 3\nINIT Init\nNEXT Next\nINVARIANT InBounds"
  },
  {
    "id": "two-key-vault",
    "group": "stuck",
    "name": "Two-key vault",
    "note": "Alice grabs Key A and Bob grabs Key B; both wait forever. Have both grab Key A first to fix.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TwoKeyVault ----\n\\* Opening the vault requires both Key A and Key B.\nVARIABLES keyA, keyB\n\nInit == keyA = \"free\" /\\ keyB = \"free\"\n\nAliceTakesA ==\n  /\\ keyA = \"free\" /\\ keyA' = \"alice\" /\\ UNCHANGED keyB\n\nAliceTakesB ==\n  /\\ keyA = \"alice\" /\\ keyB = \"free\"\n  /\\ keyB' = \"alice\" /\\ UNCHANGED keyA\n\nAliceOpens ==\n  /\\ keyA = \"alice\" /\\ keyB = \"alice\"\n  /\\ keyA' = \"free\" /\\ keyB' = \"free\"\n\nBobTakesB ==\n  /\\ keyB = \"free\" /\\ keyB' = \"bob\" /\\ UNCHANGED keyA\n\nBobTakesA ==\n  /\\ keyB = \"bob\" /\\ keyA = \"free\"\n  /\\ keyA' = \"bob\" /\\ UNCHANGED keyB\n\nBobOpens ==\n  /\\ keyA = \"bob\" /\\ keyB = \"bob\"\n  /\\ keyA' = \"free\" /\\ keyB' = \"free\"\n\nNext ==\n  \\/ AliceTakesA \\/ AliceTakesB \\/ AliceOpens\n  \\/ BobTakesB   \\/ BobTakesA   \\/ BobOpens\n====\n",
    "cfg": "INIT Init\nNEXT Next\n"
  },
  {
    "id": "room-capacity",
    "group": "stuck",
    "name": "Jammed exit door",
    "note": "Up to 3 people can enter the room, but a flawed guard blocks the exit once the room is full.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE JammedExit ----\nEXTENDS Naturals\n\\* Room fits 3 people, but Leave mistakenly requires room not to be full.\nVARIABLES inside\n\nInit == inside = 0\n\nEnter ==\n  /\\ inside < 3\n  /\\ inside' = inside + 1\n\nLeave ==\n  /\\ inside > 0\n  /\\ inside < 3              \\* Bug: blocks everyone once inside = 3!\n  /\\ inside' = inside - 1\n\nNext == Enter \\/ Leave\n====\n",
    "cfg": "INIT Init\nNEXT Next\n"
  },
  {
    "id": "blocking-handshake",
    "group": "stuck",
    "name": "Polite phone call",
    "note": "Both callers can decide to wait for the other to speak first, leaving the call frozen in silence.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE PoliteCall ----\n\\* Alice and Bob connect; if both wait for the other, nobody ever speaks.\nVARIABLES alice, bob\n\nInit == alice = \"ready\" /\\ bob = \"ready\"\n\nAliceWaits  == alice = \"ready\" /\\ alice' = \"waiting\" /\\ UNCHANGED bob\nBobWaits    == bob = \"ready\"   /\\ bob' = \"waiting\"   /\\ UNCHANGED alice\n\nAliceSpeaks == alice = \"ready\" /\\ bob' = \"ready\" /\\ alice' = \"ready\"\nBobSpeaks   == bob = \"ready\"   /\\ alice' = \"ready\" /\\ bob' = \"ready\"\n\nNext == AliceWaits \\/ BobWaits \\/ AliceSpeaks \\/ BobSpeaks\n====\n",
    "cfg": "INIT Init\nNEXT Next\n"
  },
  {
    "id": "philosophers",
    "group": "stuck",
    "name": "Dining philosophers",
    "note": "Everyone grabs the left fork first. Follow the path to the stuck state where nobody can eat.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE DiningPhilosophers ----\nEXTENDS Naturals\n\nNumSeats == 3\nSeats == 0..(NumSeats - 1)\nLeft(s) == s\nRight(s) == (s + 1) % NumSeats\nFree == NumSeats\n\nVARIABLES state, fork\n\nInit ==\n  /\\ state = [s \\in Seats |-> \"thinking\"]\n  /\\ fork = [f \\in Seats |-> Free]\n\n\\* Everyone reaches for the left fork first, then the right one.\nTakeLeft(s) ==\n  /\\ state[s] = \"thinking\"\n  /\\ fork[Left(s)] = Free\n  /\\ fork' = [fork EXCEPT ![Left(s)] = s]\n  /\\ state' = [state EXCEPT ![s] = \"has_left\"]\n\nTakeRight(s) ==\n  /\\ state[s] = \"has_left\"\n  /\\ fork[Right(s)] = Free\n  /\\ fork' = [fork EXCEPT ![Right(s)] = s]\n  /\\ state' = [state EXCEPT ![s] = \"eating\"]\n\nPutDown(s) ==\n  /\\ state[s] = \"eating\"\n  /\\ fork' = [fork EXCEPT ![Left(s)] = Free, ![Right(s)] = Free]\n  /\\ state' = [state EXCEPT ![s] = \"thinking\"]\n\nNext == \\E s \\in Seats : TakeLeft(s) \\/ TakeRight(s) \\/ PutDown(s)\n====",
    "cfg": "INIT Init\nNEXT Next",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/DiningPhilosophers"
    }
  },
  {
    "id": "starved-elevator",
    "group": "loops",
    "name": "Elevator skipping floor 3",
    "note": "The elevator bounces between floors 1 and 2 forever while floor 3 waits. Follow the loop on the graph.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE StarvedElevator ----\n\\* Floor 3 is waiting, yet the lift keeps serving 1 and 2.\nVARIABLES floor, floor3Waiting\n\nvars == <<floor, floor3Waiting>>\n\nInit == floor = 1 /\\ floor3Waiting = TRUE\n\nGoFloor2 == floor = 1 /\\ floor' = 2 /\\ UNCHANGED floor3Waiting\nGoFloor1 == floor = 2 /\\ floor' = 1 /\\ UNCHANGED floor3Waiting\n\nServeFloor3 ==\n  /\\ floor = 2\n  /\\ floor3Waiting\n  /\\ floor' = 3\n  /\\ floor3Waiting' = FALSE\n\nReturnDown == floor = 3 /\\ floor' = 1 /\\ UNCHANGED floor3Waiting\n\nNext == GoFloor2 \\/ GoFloor1 \\/ ServeFloor3 \\/ ReturnDown\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nFloor3Served == <>(~floor3Waiting)\n====\n",
    "cfg": "SPECIFICATION Spec\nPROPERTY Floor3Served\n"
  },
  {
    "id": "redirect-loop",
    "group": "loops",
    "name": "Bouncing web redirect",
    "note": "Login redirects to Home and Home redirects back to Login, so the browser loops forever and never finishes.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE RedirectLoop ----\n\\* Misconfigured routes send a visitor back and forth between two pages.\nVARIABLES page\n\nInit == page = \"start\"\n\nGoLogin == page = \"start\" /\\ page' = \"login\"\nLoginToHome == page = \"login\" /\\ page' = \"home\"\nHomeToLogin == page = \"home\" /\\ page' = \"login\"\nReachDashboard == page = \"start\" /\\ page' = \"dashboard\"\nStayDone == page = \"dashboard\" /\\ UNCHANGED page\n\nNext == GoLogin \\/ LoginToHome \\/ HomeToLogin \\/ ReachDashboard \\/ StayDone\n\nSpec == Init /\\ [][Next]_page /\\ WF_page(Next)\n\nEventuallyDashboard == <>(page = \"dashboard\")\n====\n",
    "cfg": "SPECIFICATION Spec\nPROPERTY EventuallyDashboard\n"
  },
  {
    "id": "starvation",
    "group": "loops",
    "name": "Starvation",
    "note": "Worker bob takes the lock again and again while alice waits. The loop shows why alice never gets in.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Starvation ----\n\\* Two processes share a lock. Whoever is waiting when it frees up may grab it,\n\\* so a fast process can keep winning while the other waits forever.\nWorkers == {\"alice\", \"bob\"}\n\nVARIABLES status, lock\n\nvars == <<status, lock>>\n\nInit == status = [p \\in Workers |-> \"idle\"] /\\ lock = \"free\"\n\nWant(p) == status[p] = \"idle\" /\\ status' = [status EXCEPT ![p] = \"waiting\"] /\\ UNCHANGED lock\n\nEnter(p) ==\n  /\\ status[p] = \"waiting\" /\\ lock = \"free\"\n  /\\ lock' = p /\\ status' = [status EXCEPT ![p] = \"critical\"]\n\nLeave(p) == status[p] = \"critical\" /\\ lock' = \"free\" /\\ status' = [status EXCEPT ![p] = \"idle\"]\n\nNext == \\E p \\in Workers : Want(p) \\/ Enter(p) \\/ Leave(p)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nNoStarvation == \\A p \\in Workers : status[p] = \"waiting\" ~> status[p] = \"critical\"\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY NoStarvation",
    "ref": {
      "label": "Learn TLA+: Temporal logic",
      "url": "https://learntla.com/core/temporal-logic.html"
    }
  },
  {
    "id": "starvation-fixed",
    "group": "loops",
    "name": "Fair lock (strong fairness)",
    "note": "Giving every waiting process a fair turn breaks the starvation loop.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE FairLock ----\nWorkers == {\"alice\", \"bob\"}\n\nVARIABLES status, lock\nvars == <<status, lock>>\n\nInit == status = [p \\in Workers |-> \"idle\"] /\\ lock = \"free\"\n\nWant(p) == status[p] = \"idle\" /\\ status' = [status EXCEPT ![p] = \"waiting\"] /\\ UNCHANGED lock\n\nEnter(p) ==\n  /\\ status[p] = \"waiting\" /\\ lock = \"free\"\n  /\\ lock' = p /\\ status' = [status EXCEPT ![p] = \"critical\"]\n\nLeave(p) == status[p] = \"critical\" /\\ lock' = \"free\" /\\ status' = [status EXCEPT ![p] = \"idle\"]\n\nNext == \\E p \\in Workers : Want(p) \\/ Enter(p) \\/ Leave(p)\n\nSpec ==\n  /\\ Init\n  /\\ [][Next]_vars\n  /\\ \\A p \\in Workers : SF_vars(Enter(p)) /\\ WF_vars(Leave(p))\n\nNoStarvation == \\A p \\in Workers : status[p] = \"waiting\" ~> status[p] = \"critical\"\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY NoStarvation",
    "ref": {
      "label": "Learn TLA+: Temporal logic",
      "url": "https://learntla.com/core/temporal-logic.html"
    }
  },
  {
    "id": "channel-delivery",
    "group": "loops",
    "name": "Reliable channel delivery",
    "note": "With a fair network, every sent message eventually gets acknowledged.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE ChannelDelivery ----\nEXTENDS Naturals\nCONSTANT MaxMessages\nVARIABLES sent, inFlight, acknowledged\n\nvars == <<sent, inFlight, acknowledged>>\n\nInit == sent = 0 /\\ inFlight = {} /\\ acknowledged = {}\n\nSend ==\n  /\\ sent < MaxMessages\n  /\\ sent' = sent + 1\n  /\\ inFlight' = inFlight \\cup {sent + 1}\n  /\\ UNCHANGED acknowledged\n\nDeliver(m) ==\n  /\\ m \\in inFlight\n  /\\ inFlight' = inFlight \\ {m}\n  /\\ acknowledged' = acknowledged \\cup {m}\n  /\\ UNCHANGED sent\n\nNext == Send \\/ (\\E m \\in 1..MaxMessages : Deliver(m))\n\nSpec == Init /\\ [][Next]_vars /\\ \\A m \\in 1..MaxMessages : WF_vars(Deliver(m))\n\nEventuallyAcknowledged == \\A m \\in 1..MaxMessages : (m \\in inFlight) ~> (m \\in acknowledged)\n====",
    "cfg": "CONSTANT MaxMessages = 3\nSPECIFICATION Spec\nPROPERTY EventuallyAcknowledged\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "Learn TLA+: Temporal logic",
      "url": "https://learntla.com/core/temporal-logic.html"
    }
  },
  {
    "id": "race",
    "group": "concurrency",
    "name": "Lost update",
    "note": "Both workers read 0 before either writes. Increment counter + 1 directly instead of local[p] + 1 to fix.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LostUpdate ----\nEXTENDS Naturals\nCONSTANT Workers\nVARIABLES counter, phase, local\n\nInit ==\n  /\\ counter = 0\n  /\\ phase = [p \\in Workers |-> \"read\"]\n  /\\ local = [p \\in Workers |-> 0]\n\nRead(p) ==\n  /\\ phase[p] = \"read\"\n  /\\ local' = [local EXCEPT ![p] = counter]\n  /\\ phase' = [phase EXCEPT ![p] = \"write\"]\n  /\\ UNCHANGED counter\n\nWrite(p) ==\n  /\\ phase[p] = \"write\"\n  /\\ counter' = local[p] + 1\n  /\\ phase' = [phase EXCEPT ![p] = \"done\"]\n  /\\ UNCHANGED local\n\nDone ==\n  /\\ \\A p \\in Workers : phase[p] = \"done\"\n  /\\ UNCHANGED <<counter, phase, local>>\n\nNext ==\n  \\/ (\\E p \\in Workers : Read(p) \\/ Write(p))\n  \\/ Done\n\nNoLostUpdate ==\n  (\\A p \\in Workers : phase[p] = \"done\") => counter = 2\n====",
    "cfg": "CONSTANT Workers = {\"worker1\", \"worker2\"}\nINIT Init\nNEXT Next\nINVARIANT NoLostUpdate",
    "ref": {
      "label": "Learn TLA+: Concurrency",
      "url": "https://learntla.com/core/concurrency.html"
    }
  },
  {
    "id": "mesi",
    "group": "concurrency",
    "name": "MESI cache coherence",
    "note": "Three CPU caches share one line. Stop Write from clearing other copies and coherence breaks.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Mesi ----\n\\* MESI cache coherence for one memory line shared by three caches.\n\\* M = modified, E = exclusive, S = shared, I = invalid.\nCaches == {\"c1\", \"c2\", \"c3\"}\n\nVARIABLE line\n\nInit == line = [c \\in Caches |-> \"I\"]\n\n\\* A read miss loads the line. Any other copy drops to shared.\nRead(c) ==\n  /\\ line[c] = \"I\"\n  /\\ line' = [d \\in Caches |->\n       IF d = c\n       THEN (IF \\A e \\in Caches : line[e] = \"I\" THEN \"E\" ELSE \"S\")\n       ELSE (IF line[d] = \"I\" THEN \"I\" ELSE \"S\")]\n\n\\* A write takes the line in modified state and invalidates every other copy.\nWrite(c) ==\n  /\\ line[c] # \"M\"\n  /\\ line' = [d \\in Caches |-> IF d = c THEN \"M\" ELSE \"I\"]\n\nEvict(c) ==\n  /\\ line[c] # \"I\"\n  /\\ line' = [line EXCEPT ![c] = \"I\"]\n\nNext == \\E c \\in Caches : Read(c) \\/ Write(c) \\/ Evict(c)\n\n\\* A modified or exclusive copy is the only copy.\nCoherent ==\n  \\A c, d \\in Caches :\n    (c # d /\\ line[c] \\in {\"M\", \"E\"}) => line[d] = \"I\"\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT Coherent"
  },
  {
    "id": "ticket-lock",
    "group": "concurrency",
    "name": "FIFO ticket lock",
    "note": "Three threads draw numbered tickets in order; only one enters at a time.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TicketLock ----\nEXTENDS Naturals\nCONSTANTS Threads, MaxTicket\nVARIABLES nextTicket, serving, myTicket, status\n\nInit ==\n  /\\ nextTicket = 0\n  /\\ serving = 0\n  /\\ myTicket = [t \\in Threads |-> 0]\n  /\\ status = [t \\in Threads |-> \"idle\"]\n\nTakeTicket(t) ==\n  /\\ status[t] = \"idle\"\n  /\\ nextTicket < MaxTicket\n  /\\ myTicket' = [myTicket EXCEPT ![t] = nextTicket]\n  /\\ nextTicket' = nextTicket + 1\n  /\\ status' = [status EXCEPT ![t] = \"waiting\"]\n  /\\ UNCHANGED serving\n\nEnterCritical(t) ==\n  /\\ status[t] = \"waiting\"\n  /\\ myTicket[t] = serving\n  /\\ status' = [status EXCEPT ![t] = \"critical\"]\n  /\\ UNCHANGED <<nextTicket, serving, myTicket>>\n\nLeaveCritical(t) ==\n  /\\ status[t] = \"critical\"\n  /\\ serving' = serving + 1\n  /\\ status' = [status EXCEPT ![t] = \"idle\"]\n  /\\ UNCHANGED <<nextTicket, myTicket>>\n\nStutter ==\n  /\\ nextTicket = MaxTicket\n  /\\ serving = MaxTicket\n  /\\ UNCHANGED <<nextTicket, serving, myTicket, status>>\n\nNext == (\\E t \\in Threads : TakeTicket(t) \\/ EnterCritical(t) \\/ LeaveCritical(t)) \\/ Stutter\n\nMutualExclusion ==\n  \\A a, b \\in Threads : (status[a] = \"critical\" /\\ status[b] = \"critical\") => a = b\n====",
    "cfg": "CONSTANTS\n  Threads = {thread1, thread2, thread3}\n  MaxTicket = 3\nINIT Init\nNEXT Next\nINVARIANT MutualExclusion",
    "ref": {
      "label": "Learn TLA+: Concurrency",
      "url": "https://learntla.com/core/concurrency.html"
    }
  },
  {
    "id": "bounded-queue",
    "group": "concurrency",
    "name": "Bounded producer-consumer queue",
    "note": "Producer and consumer share a fixed-size queue that never overflows or goes negative.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE BoundedQueue ----\nEXTENDS Naturals, Sequences\nCONSTANTS Items, Capacity, MaxReceived\nVARIABLES queue, received\n\nInit ==\n  /\\ queue = <<>>\n  /\\ received = <<>>\n\nProduce(item) ==\n  /\\ Len(queue) < Capacity\n  /\\ Len(received) + Len(queue) < MaxReceived\n  /\\ queue' = Append(queue, item)\n  /\\ UNCHANGED received\n\nConsume ==\n  /\\ queue # <<>>\n  /\\ received' = Append(received, Head(queue))\n  /\\ queue' = Tail(queue)\n\nDone ==\n  /\\ queue = <<>>\n  /\\ Len(received) = MaxReceived\n  /\\ UNCHANGED <<queue, received>>\n\nNext == (\\E item \\in Items : Produce(item)) \\/ Consume \\/ Done\n\nQueueValid ==\n  /\\ queue \\in Seq(Items)\n  /\\ Len(queue) <= Capacity\n  /\\ Len(received) <= MaxReceived\n====",
    "cfg": "CONSTANTS\n  Items = {\"a\", \"b\"}\n  Capacity = 2\n  MaxReceived = 3\nINIT Init\nNEXT Next\nINVARIANT QueueValid",
    "ref": {
      "label": "Learn TLA+: Operators",
      "url": "https://learntla.com/core/operators.html"
    }
  },
  {
    "id": "barrier-sync",
    "group": "concurrency",
    "name": "Reusable thread barrier",
    "note": "No worker leaves the meeting point until every worker has arrived.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE BarrierSync ----\nEXTENDS Integers\nCONSTANT NumWorkers\nVARIABLE status\n\nvars == <<status>>\nWorkers == 1..NumWorkers\n\nInit == status = [p \\in Workers |-> \"arriving\"]\n\nArrive(p) ==\n  /\\ status[p] = \"arriving\"\n  /\\ status' = [status EXCEPT ![p] = \"waiting\"]\n\nReleaseAll ==\n  /\\ \\A p \\in Workers : status[p] = \"waiting\"\n  /\\ status' = [p \\in Workers |-> \"arriving\"]\n\nNext == (\\E p \\in Workers : Arrive(p)) \\/ ReleaseAll\n\nSpec == Init /\\ [][Next]_vars\n\nValidStatus == status \\in [Workers -> {\"arriving\", \"waiting\"}]\n\nNoEarlyRelease ==\n  [][\\A p, q \\in Workers : (status[p] = \"arriving\" /\\ status[q] = \"waiting\") => status'[q] = \"waiting\"]_vars\n====",
    "cfg": "CONSTANT NumWorkers = 3\nSPECIFICATION Spec\nINVARIANT ValidStatus\nPROPERTY NoEarlyRelease",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/barriers"
    }
  },
  {
    "id": "two-phase-commit",
    "group": "protocols",
    "name": "Two-phase commit",
    "note": "No participant commits while another aborts. Let Commit fire before every vote is in to break it.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TwoPhaseCommit ----\nCONSTANT Participants\n\nVARIABLES participantState, coordinatorState, prepared, messages\n\nvars == <<participantState, coordinatorState, prepared, messages>>\n\nInit ==\n  /\\ participantState = [p \\in Participants |-> \"working\"]\n  /\\ coordinatorState = \"init\"\n  /\\ prepared = {}\n  /\\ messages = {}\n\nPrepare(p) ==\n  /\\ participantState[p] = \"working\"\n  /\\ participantState' = [participantState EXCEPT ![p] = \"prepared\"]\n  /\\ messages' = messages \\cup {[type |-> \"prepared\", from |-> p]}\n  /\\ UNCHANGED <<coordinatorState, prepared>>\n\n\\* A participant may also give up before preparing.\nRefuse(p) ==\n  /\\ participantState[p] = \"working\"\n  /\\ participantState' = [participantState EXCEPT ![p] = \"aborted\"]\n  /\\ UNCHANGED <<coordinatorState, prepared, messages>>\n\nReceivePrepared(p) ==\n  /\\ coordinatorState = \"init\"\n  /\\ [type |-> \"prepared\", from |-> p] \\in messages\n  /\\ prepared' = prepared \\cup {p}\n  /\\ UNCHANGED <<participantState, coordinatorState, messages>>\n\nCommit ==\n  /\\ coordinatorState = \"init\"\n  /\\ prepared = Participants\n  /\\ coordinatorState' = \"committed\"\n  /\\ messages' = messages \\cup {[type |-> \"commit\"]}\n  /\\ UNCHANGED <<participantState, prepared>>\n\nAbort ==\n  /\\ coordinatorState = \"init\"\n  /\\ coordinatorState' = \"aborted\"\n  /\\ messages' = messages \\cup {[type |-> \"abort\"]}\n  /\\ UNCHANGED <<participantState, prepared>>\n\nReceiveDecision(p) ==\n  \\/ /\\ [type |-> \"commit\"] \\in messages\n     /\\ participantState' = [participantState EXCEPT ![p] = \"committed\"]\n     /\\ UNCHANGED <<coordinatorState, prepared, messages>>\n  \\/ /\\ [type |-> \"abort\"] \\in messages\n     /\\ participantState[p] # \"committed\"\n     /\\ participantState' = [participantState EXCEPT ![p] = \"aborted\"]\n     /\\ UNCHANGED <<coordinatorState, prepared, messages>>\n\nNext ==\n  \\/ Commit \\/ Abort\n  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ ReceivePrepared(p) \\/ ReceiveDecision(p)\n\n\\* No participant commits while another aborts.\nConsistent ==\n  \\A p, q \\in Participants : ~(participantState[p] = \"committed\" /\\ participantState[q] = \"aborted\")\n====",
    "cfg": "CONSTANT Participants = {node1, node2, node3}\nINIT Init\nNEXT Next\nINVARIANT Consistent\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/transaction_commit"
    }
  },
  {
    "id": "tpc-buggy",
    "group": "protocols",
    "name": "Two-phase commit (premature commit bug)",
    "note": "Coordinator commits as soon as any single participant is ready, breaking all-or-nothing agreement.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TwoPhaseBuggy ----\nCONSTANT Participants\nVARIABLES participantState, coordinatorState, prepared, messages\n\nInit ==\n  /\\ participantState = [p \\in Participants |-> \"working\"]\n  /\\ coordinatorState = \"init\"\n  /\\ prepared = {}\n  /\\ messages = {}\n\nPrepare(p) ==\n  /\\ participantState[p] = \"working\"\n  /\\ participantState' = [participantState EXCEPT ![p] = \"prepared\"]\n  /\\ messages' = messages \\cup {[type |-> \"prepared\", from |-> p]}\n  /\\ UNCHANGED <<coordinatorState, prepared>>\n\nRefuse(p) ==\n  /\\ participantState[p] = \"working\"\n  /\\ participantState' = [participantState EXCEPT ![p] = \"aborted\"]\n  /\\ UNCHANGED <<coordinatorState, prepared, messages>>\n\nReceivePrepared(p) ==\n  /\\ coordinatorState = \"init\"\n  /\\ [type |-> \"prepared\", from |-> p] \\in messages\n  /\\ prepared' = prepared \\cup {p}\n  /\\ UNCHANGED <<participantState, coordinatorState, messages>>\n\n\\* Bug: commits when prepared is non-empty instead of waiting for all participants.\nCommit ==\n  /\\ coordinatorState = \"init\"\n  /\\ prepared # {}\n  /\\ coordinatorState' = \"committed\"\n  /\\ messages' = messages \\cup {[type |-> \"commit\"]}\n  /\\ UNCHANGED <<participantState, prepared>>\n\nReceiveCommit(p) ==\n  /\\ [type |-> \"commit\"] \\in messages\n  /\\ participantState[p] = \"prepared\"\n  /\\ participantState' = [participantState EXCEPT ![p] = \"committed\"]\n  /\\ UNCHANGED <<coordinatorState, prepared, messages>>\n\nNext ==\n  \\/ Commit\n  \\/ \\E p \\in Participants : Prepare(p) \\/ Refuse(p) \\/ ReceivePrepared(p) \\/ ReceiveCommit(p)\n\nConsistent ==\n  \\A p, q \\in Participants : ~(participantState[p] = \"committed\" /\\ participantState[q] = \"aborted\")\n====",
    "cfg": "CONSTANT Participants = {node1, node2}\nINIT Init\nNEXT Next\nINVARIANT Consistent\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/transaction_commit"
    }
  },
  {
    "id": "lease-lock",
    "group": "protocols",
    "name": "Lease-based lock",
    "note": "The server expires a lease the client still trusts, then hands it out again: two holders at once.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LeaseLock ----\n\\* A lock service hands out a lease. The service expires the lease on its own\n\\* clock; a paused client does not find out until its own timer fires.\nClients == {\"a\", \"b\"}\n\nVARIABLES holder, believes   \\* the service's view, and each client's own view\n\nInit ==\n  /\\ holder = \"none\"\n  /\\ believes = [c \\in Clients |-> FALSE]\n\nAcquire(c) ==\n  /\\ holder = \"none\" /\\ ~believes[c]\n  /\\ holder' = c\n  /\\ believes' = [believes EXCEPT ![c] = TRUE]\n\nRelease(c) ==\n  /\\ holder = c /\\ believes[c]\n  /\\ holder' = \"none\"\n  /\\ believes' = [believes EXCEPT ![c] = FALSE]\n\n\\* The lease runs out on the service. The client is not told.\nExpire ==\n  /\\ holder # \"none\"\n  /\\ holder' = \"none\"\n  /\\ UNCHANGED believes\n\n\\* The client's own timer fires and it stops using the lock.\nNotice(c) ==\n  /\\ believes[c] /\\ holder # c\n  /\\ believes' = [believes EXCEPT ![c] = FALSE]\n  /\\ UNCHANGED holder\n\nNext == Expire \\/ \\E c \\in Clients : Acquire(c) \\/ Release(c) \\/ Notice(c)\n\nOneHolder == ~(believes[\"a\"] /\\ believes[\"b\"])\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT OneHolder"
  },
  {
    "id": "raft-election",
    "group": "protocols",
    "name": "Raft election split vote",
    "note": "All three servers time out together, split the vote, and retry forever.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE RaftElection ----\nEXTENDS Naturals, FiniteSets\n\\* Leader election for one Raft term. A node that times out becomes a candidate\n\\* and votes for itself. If every node has voted and nobody has a majority, the\n\\* vote is split and the election starts over.\nNodes == {\"n1\", \"n2\", \"n3\"}\n\nVARIABLES role, votedFor\n\nvars == <<role, votedFor>>\n\nInit ==\n  /\\ role = [n \\in Nodes |-> \"follower\"]\n  /\\ votedFor = [n \\in Nodes |-> \"none\"]\n\nVotes(c) == {n \\in Nodes : votedFor[n] = c}\nMajority(c) == 2 * Cardinality(Votes(c)) > Cardinality(Nodes)\n\nTimeout(n) ==\n  /\\ role[n] = \"follower\" /\\ votedFor[n] = \"none\"\n  /\\ role' = [role EXCEPT ![n] = \"candidate\"]\n  /\\ votedFor' = [votedFor EXCEPT ![n] = n]\n\nGrant(n, c) ==\n  /\\ role[c] = \"candidate\" /\\ votedFor[n] = \"none\"\n  /\\ votedFor' = [votedFor EXCEPT ![n] = c]\n  /\\ UNCHANGED role\n\nWin(c) ==\n  /\\ role[c] = \"candidate\" /\\ Majority(c)\n  /\\ role' = [role EXCEPT ![c] = \"leader\"]\n  /\\ UNCHANGED votedFor\n\nSplitVote ==\n  /\\ \\A n \\in Nodes : votedFor[n] # \"none\"\n  /\\ \\A c \\in Nodes : ~Majority(c)\n  /\\ role' = [n \\in Nodes |-> \"follower\"]\n  /\\ votedFor' = [n \\in Nodes |-> \"none\"]\n\nNext ==\n  \\/ SplitVote\n  \\/ \\E n \\in Nodes : Timeout(n) \\/ Win(n)\n  \\/ \\E n, c \\in Nodes : Grant(n, c)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nAtMostOneLeader == Cardinality({n \\in Nodes : role[n] = \"leader\"}) <= 1\n\nElectsLeader == <>(\\E n \\in Nodes : role[n] = \"leader\")\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT AtMostOneLeader\nPROPERTY ElectsLeader\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/raft"
    }
  },
  {
    "id": "paxos-voting",
    "group": "protocols",
    "name": "Single-decree Paxos (Voting)",
    "note": "Any two majorities overlap, guaranteeing servers agree on at most one value.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE PaxosVoting ----\nEXTENDS Integers, FiniteSets\nCONSTANTS Acceptors, Values, MaxBallot\nVARIABLES maxBallot, votes\n\nBallots == 0..MaxBallot\nQuorums == {Q \\in SUBSET Acceptors : 2 * Cardinality(Q) > Cardinality(Acceptors)}\n\nInit ==\n  /\\ maxBallot = [a \\in Acceptors |-> -1]\n  /\\ votes  = [a \\in Acceptors |-> {}]\n\nVotedFor(a, b, v) == <<b, v>> \\in votes[a]\n\nDidNotVoteIn(a, b) == \\A v \\in Values : ~VotedFor(a, b, v)\n\nSafeAt(b, v) ==\n  \\E Q \\in Quorums :\n    /\\ \\A a \\in Q : maxBallot[a] >= b\n    /\\ \\/ \\A a \\in Q : \\A c \\in 0..(b - 1) : DidNotVoteIn(a, c)\n       \\/ \\E c \\in 0..(b - 1) :\n            /\\ \\E a \\in Q : VotedFor(a, c, v)\n            /\\ \\A a \\in Q : \\A d \\in (c + 1)..(b - 1) : DidNotVoteIn(a, d)\n\nIncreaseMaxBallot(a, b) ==\n  /\\ b > maxBallot[a]\n  /\\ maxBallot' = [maxBallot EXCEPT ![a] = b]\n  /\\ UNCHANGED votes\n\nVoteFor(a, b, v) ==\n  /\\ maxBallot[a] <= b\n  /\\ \\A vt \\in votes[a] : vt[1] # b\n  /\\ \\A c \\in Acceptors : \\A w \\in Values : VotedFor(c, b, w) => w = v\n  /\\ SafeAt(b, v)\n  /\\ votes' = [votes EXCEPT ![a] = @ \\cup {<<b, v>>}]\n  /\\ maxBallot' = [maxBallot EXCEPT ![a] = b]\n\nNext ==\n  \\E a \\in Acceptors, b \\in Ballots :\n    IncreaseMaxBallot(a, b) \\/ (\\E v \\in Values : VoteFor(a, b, v))\n\nChosen(v) == \\E b \\in Ballots, Q \\in Quorums : \\A a \\in Q : VotedFor(a, b, v)\nAgreement == \\A v1, v2 \\in Values : (Chosen(v1) /\\ Chosen(v2)) => v1 = v2\n====",
    "cfg": "CONSTANTS\n  Acceptors = {a1, a2, a3}\n  Values = {v1, v2}\n  MaxBallot = 1\nINIT Init\nNEXT Next\nINVARIANT Agreement\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/Paxos"
    }
  },
  {
    "id": "leader-election",
    "group": "protocols",
    "name": "Quorum leader election",
    "note": "Each server votes at most once per term, so at most one leader can win.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LeaderElection ----\nEXTENDS Naturals, FiniteSets\nCONSTANTS Servers, MaxTerm\nVARIABLES term, votedFor, role, votesGranted\n\nTerms == 1..MaxTerm\nQuorums == {Q \\in SUBSET Servers : 2 * Cardinality(Q) > Cardinality(Servers)}\n\nInit ==\n  /\\ term = [s \\in Servers |-> 1]\n  /\\ votedFor = [s \\in Servers |-> \"none\"]\n  /\\ role = [s \\in Servers |-> \"follower\"]\n  /\\ votesGranted = [s \\in Servers |-> {}]\n\nStartElection(s) ==\n  /\\ role[s] = \"follower\"\n  /\\ term[s] < MaxTerm\n  /\\ term' = [term EXCEPT ![s] = @ + 1]\n  /\\ role' = [role EXCEPT ![s] = \"candidate\"]\n  /\\ votedFor' = [votedFor EXCEPT ![s] = s]\n  /\\ votesGranted' = [votesGranted EXCEPT ![s] = {s}]\n\nGrantVote(v, c) ==\n  /\\ role[c] = \"candidate\"\n  /\\ term[v] <= term[c]\n  /\\ (term[v] < term[c] \\/ votedFor[v] \\in {\"none\", c})\n  /\\ term' = [term EXCEPT ![v] = term[c]]\n  /\\ votedFor' = [votedFor EXCEPT ![v] = c]\n  /\\ role' = [role EXCEPT ![v] = IF term[v] < term[c] THEN \"follower\" ELSE @]\n  /\\ votesGranted' = [votesGranted EXCEPT ![c] = @ \\cup {v}]\n\nBecomeLeader(c) ==\n  /\\ role[c] = \"candidate\"\n  /\\ votesGranted[c] \\in Quorums\n  /\\ role' = [role EXCEPT ![c] = \"leader\"]\n  /\\ UNCHANGED <<term, votedFor, votesGranted>>\n\nNext ==\n  \\E s \\in Servers :\n    StartElection(s) \\/ BecomeLeader(s) \\/ (\\E c \\in Servers : GrantVote(s, c))\n\nOneLeaderPerTerm ==\n  \\A a, b \\in Servers :\n    (role[a] = \"leader\" /\\ role[b] = \"leader\" /\\ term[a] = term[b]) => a = b\n====",
    "cfg": "CONSTANTS\n  Servers = {s1, s2, s3}\n  MaxTerm = 2\nINIT Init\nNEXT Next\nINVARIANT OneLeaderPerTerm\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/raft"
    }
  },
  {
    "id": "alternating-bit",
    "group": "protocols",
    "name": "Alternating bit protocol",
    "note": "Messages and acks can drop. Ignore the alternating bit and a retry gets delivered twice.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE AlternatingBit ----\nEXTENDS Naturals\nCONSTANT MaxMessages\nVARIABLES sentCount, receivedCount, wire, ackChannel\n\nvars == <<sentCount, receivedCount, wire, ackChannel>>\n\nEmptyWire == [has |-> FALSE, bit |-> 0, val |-> 0]\nEmptyAck  == [has |-> FALSE, bit |-> 0]\n\nInit == sentCount = 0 /\\ receivedCount = 0 /\\ wire = EmptyWire /\\ ackChannel = EmptyAck\n\nSend ==\n  /\\ sentCount < MaxMessages\n  /\\ wire' = [has |-> TRUE, bit |-> sentCount % 2, val |-> sentCount]\n  /\\ UNCHANGED <<sentCount, receivedCount, ackChannel>>\n\nDropMessage ==\n  /\\ wire.has\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED <<sentCount, receivedCount, ackChannel>>\n\nReceive ==\n  /\\ wire.has\n  /\\ wire.bit = receivedCount % 2\n  /\\ receivedCount' = receivedCount + 1\n  /\\ ackChannel' = [has |-> TRUE, bit |-> wire.bit]\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED sentCount\n\nReceiveDuplicate ==\n  /\\ wire.has\n  /\\ wire.bit # receivedCount % 2\n  /\\ ackChannel' = [has |-> TRUE, bit |-> wire.bit]\n  /\\ wire' = EmptyWire\n  /\\ UNCHANGED <<sentCount, receivedCount>>\n\nReceiveAck ==\n  /\\ ackChannel.has\n  /\\ sentCount' = IF ackChannel.bit = sentCount % 2 THEN sentCount + 1 ELSE sentCount\n  /\\ ackChannel' = EmptyAck\n  /\\ UNCHANGED <<receivedCount, wire>>\n\nNext == Send \\/ DropMessage \\/ Receive \\/ ReceiveDuplicate \\/ ReceiveAck\n\nSpec ==\n  /\\ Init\n  /\\ [][Next]_vars\n  /\\ WF_vars(Send)\n  /\\ SF_vars(Receive)\n  /\\ SF_vars(ReceiveDuplicate)\n  /\\ WF_vars(ReceiveAck)\n\nInOrder == receivedCount \\in {sentCount, sentCount + 1}\nAllDelivered == <>(sentCount = MaxMessages /\\ receivedCount = MaxMessages)\n====",
    "cfg": "CONSTANT MaxMessages = 3\nSPECIFICATION Spec\nINVARIANT InOrder\nPROPERTY AllDelivered\nCHECK_DEADLOCK FALSE"
  },
  {
    "id": "token-ring",
    "group": "protocols",
    "name": "Self-stabilizing token ring",
    "note": "A fault corrupts a counter, yet every bad state still recovers back to a single token.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE TokenRing ----\nEXTENDS Naturals\n\\* Dijkstra's self-stabilizing token ring. Three nodes each hold a counter.\n\\* Node 1 holds a token when its counter equals the last node's; any other node\n\\* holds one when its counter differs from its left neighbour's.\nNumNodes == 3\nModulus == 3\n\nVARIABLES counter, faulted\n\nvars == <<counter, faulted>>\n\nInit == counter = <<0, 0, 0>> /\\ faulted = FALSE\n\nHasToken(i) == IF i = 1 THEN counter[1] = counter[NumNodes] ELSE counter[i] # counter[i - 1]\n\nPass(i) ==\n  /\\ HasToken(i)\n  /\\ counter' = [counter EXCEPT ![i] = IF i = 1 THEN (counter[1] + 1) % Modulus ELSE counter[i - 1]]\n  /\\ UNCHANGED faulted\n\n\\* One fault, at any time, overwrites one counter with a wrong value.\nFault(i, v) ==\n  /\\ ~faulted /\\ v # counter[i]\n  /\\ counter' = [counter EXCEPT ![i] = v]\n  /\\ faulted' = TRUE\n\nNext == \\E i \\in 1..NumNodes : Pass(i) \\/ \\E v \\in 0..(Modulus - 1) : Fault(i, v)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nOneToken == \\E i \\in 1..NumNodes : HasToken(i) /\\ \\A j \\in 1..NumNodes : HasToken(j) => j = i\n\n\\* After the fault the ring gets back to one token and keeps exactly one.\nStabilizes == <>[]OneToken\n====",
    "cfg": "SPECIFICATION Spec\nPROPERTY Stabilizes",
    "ref": {
      "label": "tlaplus/Examples (EWD426)",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/ewd426"
    }
  },
  {
    "id": "ewd998",
    "group": "protocols",
    "name": "EWD998 termination detection",
    "note": "Dijkstra's ring protocol for telling when a group of distributed workers has truly finished.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE EWD998Small ----\nEXTENDS Integers\nCONSTANT NumNodes\n\nNode == 0..(NumNodes - 1)\nColor == {\"white\", \"black\"}\n\nVARIABLES active, color, counter, pending, token\n\nInit ==\n  /\\ active \\in [Node -> BOOLEAN]\n  /\\ color = [i \\in Node |-> \"white\"]\n  /\\ counter = [i \\in Node |-> 0]\n  /\\ pending = [i \\in Node |-> 0]\n  /\\ token = [pos |-> 0, q |-> 0, color |-> \"black\"]\n\nInitiateProbe ==\n  /\\ token.pos = 0\n  /\\ (token.color = \"black\" \\/ color[0] = \"black\" \\/ counter[0] + token.q > 0)\n  /\\ token' = [pos |-> NumNodes - 1, q |-> 0, color |-> \"white\"]\n  /\\ color' = [color EXCEPT ![0] = \"white\"]\n  /\\ UNCHANGED <<active, counter, pending>>\n\nPassToken(i) ==\n  /\\ ~active[i]\n  /\\ token.pos = i\n  /\\ token' = [pos |-> i - 1, q |-> token.q + counter[i],\n               color |-> IF color[i] = \"black\" THEN \"black\" ELSE token.color]\n  /\\ color' = [color EXCEPT ![i] = \"white\"]\n  /\\ UNCHANGED <<active, counter, pending>>\n\nSendMessage(i) ==\n  /\\ active[i]\n  /\\ counter[i] < 1\n  /\\ counter' = [counter EXCEPT ![i] = @ + 1]\n  /\\ \\E j \\in Node \\ {i} : pending' = [pending EXCEPT ![j] = @ + 1]\n  /\\ UNCHANGED <<active, color, token>>\n\nReceiveMessage(i) ==\n  /\\ pending[i] > 0\n  /\\ pending' = [pending EXCEPT ![i] = @ - 1]\n  /\\ counter' = [counter EXCEPT ![i] = @ - 1]\n  /\\ color' = [color EXCEPT ![i] = \"black\"]\n  /\\ active' = [active EXCEPT ![i] = TRUE]\n  /\\ UNCHANGED token\n\nDeactivate(i) ==\n  /\\ active[i]\n  /\\ active' = [active EXCEPT ![i] = FALSE]\n  /\\ UNCHANGED <<color, counter, pending, token>>\n\nNext ==\n  \\/ InitiateProbe\n  \\/ \\E i \\in Node \\ {0} : PassToken(i)\n  \\/ \\E i \\in Node : SendMessage(i) \\/ ReceiveMessage(i) \\/ Deactivate(i)\n\nTerminationDetected ==\n  token.pos = 0 /\\ token.color = \"white\" /\\ token.q + counter[0] = 0 /\\ color[0] = \"white\" /\\ ~active[0]\n\nTerminated == \\A i \\in Node : ~active[i] /\\ pending[i] = 0\n\nSafety == TerminationDetected => Terminated\n====",
    "cfg": "CONSTANT NumNodes = 2\nINIT Init\nNEXT Next\nINVARIANT Safety\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/ewd998"
    }
  },
  {
    "id": "lamport-mutex",
    "group": "protocols",
    "name": "Lamport's logical-clock mutex",
    "note": "Lamport's logical-clock lock: nodes order requests by timestamp so only one enters at a time.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE LamportMutexSmall ----\nEXTENDS Naturals, Sequences\nCONSTANTS NumNodes, MaxClock\n\nNodes == 1..NumNodes\n\nVARIABLES clock, requestTime, acks, network, inCritical\n\nInit ==\n  /\\ clock = [p \\in Nodes |-> 1]\n  /\\ requestTime = [p \\in Nodes |-> [q \\in Nodes |-> 0]]\n  /\\ acks = [p \\in Nodes |-> {}]\n  /\\ network = [p \\in Nodes |-> [q \\in Nodes |-> <<>>]]\n  /\\ inCritical = {}\n\nBeats(p, q) ==\n  requestTime[p][q] = 0 \\/ requestTime[p][p] < requestTime[p][q] \\/ (requestTime[p][p] = requestTime[p][q] /\\ p < q)\n\nBroadcast(s, m) ==\n  [r \\in Nodes |-> IF s = r THEN network[s][r] ELSE Append(network[s][r], m)]\n\nRequest(p) ==\n  /\\ requestTime[p][p] = 0\n  /\\ clock[p] <= MaxClock\n  /\\ requestTime' = [requestTime EXCEPT ![p][p] = clock[p]]\n  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> \"requestTime\", clock |-> clock[p]])]\n  /\\ acks' = [acks EXCEPT ![p] = {p}]\n  /\\ UNCHANGED <<clock, inCritical>>\n\nReceiveRequest(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ LET m == Head(network[q][p])\n     IN /\\ m.type = \"requestTime\"\n        /\\ requestTime' = [requestTime EXCEPT ![p][q] = m.clock]\n        /\\ clock' = [clock EXCEPT ![p] = IF m.clock > clock[p] THEN m.clock + 1 ELSE @ + 1]\n        /\\ network' = [network EXCEPT ![q][p] = Tail(@),\n                                      ![p][q] = Append(@, [type |-> \"acks\", clock |-> 0])]\n        /\\ UNCHANGED <<acks, inCritical>>\n\nReceiveAck(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ Head(network[q][p]).type = \"acks\"\n  /\\ acks' = [acks EXCEPT ![p] = @ \\cup {q}]\n  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]\n  /\\ UNCHANGED <<clock, requestTime, inCritical>>\n\nEnter(p) ==\n  /\\ p \\notin inCritical\n  /\\ acks[p] = Nodes\n  /\\ \\A q \\in Nodes \\ {p} : Beats(p, q)\n  /\\ inCritical' = inCritical \\cup {p}\n  /\\ UNCHANGED <<clock, requestTime, acks, network>>\n\nExit(p) ==\n  /\\ p \\in inCritical\n  /\\ inCritical' = inCritical \\ {p}\n  /\\ network' = [network EXCEPT ![p] = Broadcast(p, [type |-> \"rel\", clock |-> 0])]\n  /\\ requestTime' = [requestTime EXCEPT ![p][p] = 0]\n  /\\ acks' = [acks EXCEPT ![p] = {}]\n  /\\ UNCHANGED clock\n\nReceiveRelease(p, q) ==\n  /\\ network[q][p] # <<>>\n  /\\ Head(network[q][p]).type = \"rel\"\n  /\\ requestTime' = [requestTime EXCEPT ![p][q] = 0]\n  /\\ network' = [network EXCEPT ![q][p] = Tail(@)]\n  /\\ UNCHANGED <<clock, acks, inCritical>>\n\nNext ==\n  \\E p \\in Nodes :\n    \\/ Request(p) \\/ Enter(p) \\/ Exit(p)\n    \\/ \\E q \\in Nodes \\ {p} : ReceiveRequest(p, q) \\/ ReceiveAck(p, q) \\/ ReceiveRelease(p, q)\n\nClockConstraint == \\A p \\in Nodes : clock[p] <= MaxClock\n\nMutualExclusion == \\A p, q \\in inCritical : p = q\n====",
    "cfg": "CONSTANTS\n  NumNodes = 2\n  MaxClock = 2\nINIT Init\nNEXT Next\nCONSTRAINT ClockConstraint\nINVARIANT MutualExclusion\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/lamport_mutex"
    }
  },
  {
    "id": "span-tree",
    "group": "protocols",
    "name": "Distributed spanning tree",
    "note": "Nodes swap distances with neighbors until the network settles into a single rooted tree.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE SpanTreeSmall ----\nEXTENDS Integers, FiniteSets\nCONSTANTS Nodes, Edges, Root, MaxDistance\n\nNeighbors(n) == {m \\in Nodes : {m, n} \\in Edges}\n\nVARIABLES parent, distance\nvars == <<parent, distance>>\n\nInit ==\n  /\\ parent = [n \\in Nodes |-> n]\n  /\\ distance = [n \\in Nodes |-> IF n = Root THEN 0 ELSE MaxDistance]\n\nRelax(n, m) ==\n  /\\ m \\in Neighbors(n)\n  /\\ distance[m] + 1 < distance[n]\n  /\\ distance' = [distance EXCEPT ![n] = distance[m] + 1]\n  /\\ parent'  = [parent  EXCEPT ![n] = m]\n\nNext == \\E n, m \\in Nodes : Relax(n, m)\n\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n\nValidTree == parent \\in [Nodes -> Nodes] /\\ distance \\in [Nodes -> 0..MaxDistance]\n\nTreeConverged ==\n  \\A n \\in Nodes :\n    n = Root \\/ (parent[n] \\in Neighbors(n) /\\ distance[n] = distance[parent[n]] + 1)\n\nEventuallyConverged == <>TreeConverged\n====",
    "cfg": "CONSTANTS\n  Nodes = {a, b, c, d}\n  Edges = {{a, b}, {b, c}, {c, d}, {a, d}}\n  Root = a\n  MaxDistance = 4\nSPECIFICATION Spec\nINVARIANT ValidTree\nPROPERTY EventuallyConverged\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "tlaplus/Examples",
      "url": "https://github.com/tlaplus/Examples/tree/master/specifications/SpanningTree"
    }
  },
  {
    "id": "pluscal-peterson",
    "group": "pluscal",
    "name": "Peterson's mutex (PlusCal)",
    "note": "Written in imperative PlusCal style. Swap raiseFlag and yieldTurn to let both workers collide.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE Peterson ----\nEXTENDS Naturals\n\n(* --algorithm Peterson {\n  variables flag = [i \\in {0, 1} |-> FALSE], turn = 0;\n  process (Worker \\in {0, 1})\n  {\n    loop: while (TRUE) {\n      raiseFlag: flag[self] := TRUE;\n      yieldTurn: turn := 1 - self;\n      waitTurn:  await (flag[1 - self] = FALSE) \\/ (turn = self);\n      critical:  skip;\n      release:   flag[self] := FALSE;\n    }\n  }\n} *)\n\nMutualExclusion == ~(pc[0] = \"critical\" /\\ pc[1] = \"critical\")\n====\n",
    "cfg": "SPECIFICATION Spec\nINVARIANT MutualExclusion",
    "ref": {
      "label": "PlusCal manual",
      "url": "https://lamport.azurewebsites.net/tla/p-manual.pdf"
    }
  },
  {
    "id": "pluscal-naive-lock",
    "group": "pluscal",
    "name": "Naive flag lock (PlusCal bug)",
    "note": "Checking the other flag before raising your own lets both processes enter at once.",
    "deadlock": true,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE NaiveLock ----\nEXTENDS Naturals\n\n(* --algorithm NaiveLock {\n  variable flag = [i \\in {0, 1} |-> FALSE];\n  process (Worker \\in {0, 1})\n  {\n    loop: while (TRUE) {\n      checkFree: await flag[1 - self] = FALSE;\n      raiseFlag: flag[self] := TRUE;\n      critical:  skip;\n      release:   flag[self] := FALSE;\n    }\n  }\n} *)\n\nMutualExclusion == ~(pc[0] = \"critical\" /\\ pc[1] = \"critical\")\n====\n",
    "cfg": "SPECIFICATION Spec\nINVARIANT MutualExclusion",
    "ref": {
      "label": "PlusCal manual",
      "url": "https://lamport.azurewebsites.net/tla/p-manual.pdf"
    }
  },
  {
    "id": "pluscal-euclid",
    "group": "pluscal",
    "name": "Euclid's GCD (PlusCal P-syntax)",
    "note": "Euclid's algorithm in PlusCal, checking the final greatest common divisor of 12 and 8.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE EuclidGCD ----\nEXTENDS Naturals\n\n(* --algorithm EuclidGCD\nvariables x = 12, y = 8;\nbegin\n  Loop:\n    while x # y do\n      if x > y then\n        x := x - y;\n      else\n        y := y - x;\n      end if;\n    end while;\nend algorithm; *)\n\nCorrectResult == (pc = \"Done\") => (x = 4 /\\ y = 4)\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT CorrectResult\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "PlusCal manual",
      "url": "https://lamport.azurewebsites.net/tla/p-manual.pdf"
    }
  },
  {
    "id": "pluscal-bank",
    "group": "pluscal",
    "name": "Concurrent ATM overdraft (PlusCal)",
    "note": "Two ATMs in PlusCal check the balance and withdraw in separate steps, causing an overdraft.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": false,
    "tla": "---- MODULE BankATM ----\nEXTENDS Integers\n\n(* --algorithm BankATM {\n  variable balance = 10;\n  process (ATM \\in {1, 2})\n  variable amt = 7;\n  {\n    check:\n      if (balance >= amt) {\n        deduct: balance := balance - amt;\n      }\n  }\n} *)\n\nNoOverdraft == balance >= 0\n====",
    "cfg": "SPECIFICATION Spec\nINVARIANT NoOverdraft\nCHECK_DEADLOCK FALSE",
    "ref": {
      "label": "PlusCal manual",
      "url": "https://lamport.azurewebsites.net/tla/p-manual.pdf"
    }
  },
  {
    "id": "symbolic-bank",
    "group": "proofs",
    "name": "Bank transfers",
    "note": "A billion starting balances is too many to list. Induction proves the total never changes.",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "tla": "---- MODULE SymbolicBank ----\nEXTENDS Integers\nVARIABLES alice, bob\n\nInit ==\n  /\\ alice \\in 1..1000000000\n  /\\ bob = 1000000000 - alice\n\nTransfer(amt) ==\n  /\\ amt <= alice\n  /\\ alice' = alice - amt\n  /\\ bob' = bob + amt\n\nNext ==\n  \\/ (\\E amt \\in 1..1000000000 : Transfer(amt))\n  \\/ UNCHANGED <<alice, bob>>\n\nTotalConserved ==\n  alice >= 0 /\\ bob >= 0 /\\ alice + bob = 1000000000\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT TotalConserved",
    "ref": {
      "label": "Lamport's TLA+ course",
      "url": "https://lamport.azurewebsites.net/tla/learning.html"
    }
  },
  {
    "id": "symbolic-token-bucket",
    "group": "proofs",
    "name": "Token bucket rate limiter (Symbolic)",
    "note": "Proves the token bucket stays inside [0, 1,000,000] without listing every state.",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "tla": "---- MODULE TokenBucket ----\nEXTENDS Integers\nVARIABLE tokens\n\nCapacity == 1000000\n\nInit == tokens \\in 0..Capacity\n\nRefill ==\n  \\E n \\in 1..1000 :\n    tokens' = IF tokens + n <= Capacity THEN tokens + n ELSE Capacity\n\nConsume ==\n  \\E cost \\in 1..500 :\n    /\\ tokens >= cost\n    /\\ tokens' = tokens - cost\n\nNext == Refill \\/ Consume \\/ UNCHANGED tokens\n\nInRange == tokens >= 0 /\\ tokens <= Capacity\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT InRange",
    "ref": {
      "label": "Lamport's TLA+ course",
      "url": "https://lamport.azurewebsites.net/tla/learning.html"
    }
  },
  {
    "id": "symbolic-overflow",
    "group": "proofs",
    "name": "Unsafe accumulator (symbolic)",
    "note": "Finds a counterexample across a million starting values without enumerating them all.",
    "deadlock": false,
    "symbolic": true,
    "symmetry": false,
    "tla": "---- MODULE UnsafeAccum ----\nEXTENDS Integers\nVARIABLE level\n\nInit == level = 0\n\nStep ==\n  /\\ level <= 800000\n  /\\ level' = level + 350000\n\nNext == Step \\/ UNCHANGED level\n\nWithinLimit == level <= 1000000\n====",
    "cfg": "INIT Init\nNEXT Next\nINVARIANT WithinLimit",
    "ref": {
      "label": "Lamport's TLA+ course",
      "url": "https://lamport.azurewebsites.net/tla/learning.html"
    }
  },
  {
    "id": "auto-symmetry",
    "group": "proofs",
    "name": "Quorum votes",
    "note": "Eight interchangeable nodes: 6,561 states collapse to 45 unique shapes.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": true,
    "tla": "---- MODULE SymVotes ----\nCONSTANT Nodes\nVARIABLE state\n\nInit == state = [n \\in Nodes |-> \"idle\"]\n\nVote(n, v) ==\n  /\\ state[n] = \"idle\"\n  /\\ state' = [state EXCEPT ![n] = v]\n\nNext ==\n  \\/ (\\E n \\in Nodes : Vote(n, \"yes\") \\/ Vote(n, \"no\"))\n  \\/ UNCHANGED state\n\nTypeOK == \\A n \\in Nodes : state[n] \\in {\"idle\", \"yes\", \"no\"}\n====",
    "cfg": "CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8}\nINIT Init\nNEXT Next\nINVARIANT TypeOK",
    "ref": {
      "label": "Learn TLA+: Core TLA+",
      "url": "https://learntla.com/core/tla.html"
    }
  },
  {
    "id": "auto-symmetry-locks",
    "group": "proofs",
    "name": "Distributed lock server (symmetry)",
    "note": "Five interchangeable clients share one lock: 112 states shrink to 11 unique shapes.",
    "deadlock": false,
    "symbolic": false,
    "symmetry": true,
    "tla": "---- MODULE SymLockServer ----\nCONSTANT Clients\nVARIABLES clientState, lockHolder\n\nInit ==\n  /\\ clientState = [c \\in Clients |-> \"idle\"]\n  /\\ lockHolder = \"none\"\n\nRequest(c) ==\n  /\\ clientState[c] = \"idle\"\n  /\\ clientState' = [clientState EXCEPT ![c] = \"waiting\"]\n  /\\ UNCHANGED lockHolder\n\nGrant(c) ==\n  /\\ clientState[c] = \"waiting\"\n  /\\ lockHolder = \"none\"\n  /\\ lockHolder' = c\n  /\\ clientState' = [clientState EXCEPT ![c] = \"holding\"]\n\nRelease(c) ==\n  /\\ clientState[c] = \"holding\"\n  /\\ lockHolder = c\n  /\\ lockHolder' = \"none\"\n  /\\ clientState' = [clientState EXCEPT ![c] = \"idle\"]\n\nNext == \\E c \\in Clients : Request(c) \\/ Grant(c) \\/ Release(c)\n\nMutualExclusion ==\n  \\A a, b \\in Clients : (clientState[a] = \"holding\" /\\ clientState[b] = \"holding\") => a = b\n====",
    "cfg": "CONSTANT Clients = {c1, c2, c3, c4, c5}\nINIT Init\nNEXT Next\nINVARIANT MutualExclusion",
    "ref": {
      "label": "Learn TLA+: Core TLA+",
      "url": "https://learntla.com/core/tla.html"
    }
  }
];

export function findPreset(id) {
  return PRESETS.find((p) => p.id === id) || null;
}
