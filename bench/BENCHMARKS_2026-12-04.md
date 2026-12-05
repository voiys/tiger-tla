# TLA+ Model Checker Benchmark Report (2026-12-04)

- **Host:** `AMD EPYC` · `8 vCPU` · `15991 MiB RAM` · `Linux 6.8.0-117-generic x86_64`
- **Methodology:** Median of 3 interleaved runs (`time.perf_counter()`), peak RSS measured via `/usr/bin/time -f %M`, exact verdict & distinct-state count verified against `Java TLC v1.8.0` oracle.
- **Library parity:** All `.tla` checkers receive merged MIT `CommunityModules` + `TLAPS.tla` via each checker's documented library flag/env var.

## Checker Versions

| Checker | Version / Commit | Language | Notes |
|---|---|---|---|
| [tiger-tla](https://github.com/voiys/tiger-tla) | `v0.4.0` (`8bd72b6`) | Zig | ReleaseSafe binary |
| [fasttlc](https://github.com/danialhasan/fasttlc) | `v0.6.0` (`9c4ad7c`) | Rust | cargo --release |
| [everystate](https://github.com/mattzcarey/everystate) | `v0.4.6+3217e0c` (`3217e0c`) | Rust | cargo --release (main) |
| [tla-next](https://github.com/erdos-ai/tla-next) | `v0.5.0` (`b6eeb225`) | Rust | release binary |
| [warpspec-cpu](https://github.com/praveenperera/warpspec) | `v0.2.1` (`0739857`) | Rust+JIT | release binary (--cpu) |
| [irontla](https://github.com/miolini/irontla) | `main+249124c` (`249124c`) | LLVM IR | no_std LTO .ll |
| [tlx-head](https://github.com/tlaplus-x/tlx) | `v0.2.1+7332c87` (`7332c87`) | Rust+JIT | cargo --release (main) |
| [manyan](https://github.com/soasme/manyan) | `v0.21.0` (`7d0b682d`) | C11 | release binary |
| [tla-mc](https://github.com/ddalton/tla-mc) | `v0.4.1` (`784e1a2`) | Rust | cargo --release (interp) |
| [tla-mc-compile](https://github.com/ddalton/tla-mc) | `v0.4.1` (`784e1a2`) | Rust+AOT | cargo --release (-compile) |
| [diodor](https://github.com/enode/diodor) | `v0.1.0` (`9c6007a`) | Rust | release binary (--fingerprint) |
| [kripke](https://github.com/jrobhoward/kripke) | `0.9.2+b526e45` (`b526e45`) | Rust | cargo --release |
| [statehound](https://github.com/allthingssecurity/statehound) | `v0.4.1+3d6aa0c` (`3d6aa0c`) | Rust | cargo --release (everystate+hunters, cache=off) |
| [fabracht-tla-rs](https://github.com/fabracht/tla-rs) | `v0.24.11` (`cdfc1e9`) | Rust | release binary (1w) |
| [taehoon-tlc-rs](https://github.com/taehoon1lee/tla-rs) | `v0.0.2` (`5c63f22`) | Rust | release binary |
| [bbcvc-tla-rs](https://github.com/bbcvc/tla-rs) | `v0.3.0` (`f1f6c66`) | Rust | release binary |
| [tlaplusplus](https://github.com/zoratu/tlaplusplus) | `v1.2.34 (GPL)` (`865cf7a`) | Rust | cargo --release (bench only) |
| [tlago](https://github.com/glycerine/tlago) | `dev+2d3d8f7` (`2d3d8f7`) | Go | go build |
| [tla-go](https://github.com/upamune/tla-go) | `dev+d8cfc22` (`d8cfc22`) | Go | go build |
| [tlc-static](https://github.com/yashikota/tlc-static) | `v2026.12.03` (release) | Java/Graal | static binary |
| [java-tlc](https://github.com/tlaplus/tlaplus) | `v1.8.0` (release) | Java 21 | tla2tools.jar + CommunityModules |
| [spock](https://github.com/leostera/spock) | `v0.12.0` (`0fda750`) | Rust+JIT (.spock) | release binary (--no-cache) |

## Suite 1: Fast Suite (6 Models, 8 Workers)

| Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM max (MB) | Notes |
|---|---:|---:|---:|---:|---|
| `java-tlc` | 6/6 | 11091.9 | 1.00× | 1164.0 | all exact |
| `tlc-static` | 6/6 | 21103.6 | 1.18× | 476.7 | all exact |
| `tiger-tla` | 5/6 | 55.5* | 184.14× | 15.5 | Store:count_mismatch |
| `fasttlc` | 5/6 | 95.8* | 97.97× | 41.6 | Store:count_mismatch |
| `warpspec-cpu` | 5/6 | 258.8* | 38.78× | 32.0 | Store:count_mismatch |
| `tla-next` | 5/6 | 533.1* | 22.64× | 149.2 | Store:error |
| `tlx-head` | 5/6 | 560.9* | 12.73× | 120.1 | Commit:count_mismatch |
| `diodor` | 5/6 | 843.5* | 27.05× | 50.2 | Store:count_mismatch |
| `manyan` | 5/6 | 1122.0* | 15.31× | 40.2 | Store:count_mismatch |
| `everystate` | 5/6 | 1319.8* | 10.96× | 212.5 | Store:count_mismatch |
| `tla-mc-compile` | 5/6 | 2942.7* | 12.33× | 169.8 | Pipeline36:error |
| `irontla` | 5/6 | 3764.1* | 9.15× | 79.1 | Store:count_mismatch |
| `kripke` | 5/6 | 5357.5* | 5.11× | 202.3 | Store:count_mismatch |
| `tla-mc` | 5/6 | 5893.3* | 6.94× | 165.9 | Pipeline36:error |
| `taehoon-tlc-rs` | 5/6 | 7742.9* | 4.05× | 53.3 | Store:count_mismatch |
| `bbcvc-tla-rs` | 5/6 | 9481.2* | 2.73× | 4320.8 | Store:count_mismatch |
| `tlaplusplus` | 4/6 | 21044.9* | 0.49× | 1946.7 | Commit:count_mismatch, Store:error |
| `tla-go` | 3/6 | 15898.8* | 0.37× | 298.3 | Commit:timeout, GameOfLife:timeout, Store:count_mismatch |
| `tlago` | 2/6 | 2845.8* | 0.97× | 270.1 | Pipeline36:timeout, Commit:timeout, GameOfLife:timeout (+1) |
| `statehound` | 0/6 | — | — | — | Pipeline36:error, Commit:error, GameOfLife:error (+3) |
| `fabracht-tla-rs` | 0/6 | — | — | — | Pipeline36:count_mismatch, Commit:count_mismatch, GameOfLife:error (+3) |

### Per-Model Breakdown (Suite 1: Fast Suite (6 Models, 8 Workers))

| Model (Oracle States) | `tiger-tla` | `fasttlc` | `tla-next` | `everystate` | `warpspec-cpu` | `tlx-head` | `irontla` | `manyan` | `diodor` | `tla-mc` | `tla-mc-compile` | `kripke` | `bbcvc-tla-rs` | `taehoon-tlc-rs` | `tlaplusplus` | `tlago` | `tla-go` | `tlc-static` | `java-tlc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pipeline36` (4,209) | 14.3ms | 11.9ms | 40.8ms | 66.5ms | 104.0ms (c:679) | 94.3ms | 77.9ms | 51.0ms | 63.1ms | FAIL | FAIL | 100.5ms | 241.2ms | 147.0ms | 1393.7ms | TIMEOUT | 2864.4ms | 603.6ms | 1673.5ms |
| `Commit` (282,251) | 17.3ms | 29.4ms | 147.6ms | 343.9ms | 50.5ms (c:117) | MISMATCH(836) | 403.8ms | 368.7ms | 57.1ms | 611.4ms | 241.8ms (c:35664) | 1095.5ms | 2160.7ms | 777.6ms | MISMATCH(280717) | TIMEOUT | TIMEOUT | 4573.4ms | 3424.8ms |
| `GameOfLife` (65,536) | 4.8ms | 15.4ms | 238.8ms | 734.9ms | 42.2ms (c:10593) | 236.3ms | 3115.6ms | 586.6ms | 677.8ms | 5008.7ms | 2561.4ms (c:15960) | 3855.3ms | 6542.9ms | 6446.8ms | 15048.3ms | TIMEOUT | TIMEOUT | 14114.8ms | 3638.0ms |
| `Philosophers` (128,889) | 14.0ms | 23.7ms | 79.8ms | 117.7ms | 38.1ms (c:134) | 126.1ms | 147.7ms | 95.7ms | 26.5ms | 207.6ms | 100.2ms (c:13002) | 259.9ms | 461.4ms | 297.3ms | 3318.2ms | TIMEOUT | 12206.6ms | 1144.8ms | 1188.4ms |
| `Queue` (44,044) | 5.0ms | 15.4ms | 26.0ms | 56.8ms | 24.0ms (c:77) | 67.1ms | 19.1ms | 20.0ms | 19.0ms | 57.4ms | 30.3ms (c:13406) | 46.3ms | 75.1ms | 74.2ms | 1284.8ms | 2720.2ms | 827.9ms | 545.2ms | 717.2ms |
| `Store` (13) | MISMATCH(12) | MISMATCH(12) | FAIL | MISMATCH(12) | MISMATCH(None) | 37.1ms | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | 8.2ms | 8.9ms (c:13814) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | FAIL | 125.6ms | MISMATCH(12) | 121.8ms | 449.9ms |

## Suite 1 (1 Worker): Core Checkers

| Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM max (MB) | Notes |
|---|---:|---:|---:|---:|---|
| `tiger-tla` | 5/6 | 88.5* | 179.29× | 13.1 | Store:count_mismatch |
| `fasttlc` | 5/6 | 112.5* | 131.77× | 19.3 | Store:count_mismatch |
| `warpspec-cpu` | 5/6 | 341.1* | 40.34× | 32.0 | Store:count_mismatch |
| `tla-next` | 5/6 | 1653.4* | 13.93× | 54.7 | Store:count_mismatch |
| `diodor` | 5/6 | 3122.2* | 19.90× | 43.5 | Store:count_mismatch |
| `everystate` | 5/6 | 4804.0* | 8.06× | 48.6 | Store:count_mismatch |
| `manyan` | 5/6 | 6067.8* | 6.20× | 28.8 | Store:count_mismatch |
| `java-tlc` | 5/6 | 19566.8* | 1.00× | 578.3 | Store:count_mismatch |
| `tlx-head` | 4/6 | 770.6* | 11.72× | 116.2 | Commit:count_mismatch, Store:count_mismatch |
| `irontla` | 4/6 | 2809.2* | 6.50× | 69.9 | GameOfLife:timeout, Store:count_mismatch |
| `kripke` | 4/6 | 6496.7* | 3.13× | 109.7 | GameOfLife:timeout, Store:count_mismatch |
| `tlc-static` | 4/6 | 15457.1* | 0.66× | 516.5 | GameOfLife:timeout, Store:count_mismatch |
| `tla-mc` | 3/6 | 3828.0* | 3.00× | 66.3 | Pipeline36:error, GameOfLife:timeout, Store:count_mismatch |

### Per-Model Breakdown (Suite 1 (1 Worker): Core Checkers)

| Model (Oracle States) | `tiger-tla` | `fasttlc` | `tla-next` | `everystate` | `warpspec-cpu` | `tlx-head` | `irontla` | `manyan` | `diodor` | `tla-mc` | `kripke` | `tlc-static` | `java-tlc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pipeline36` (?) | 15.7ms | 10.2ms | 44.8ms | 62.2ms | 89.2ms | 110.3ms | 86.4ms | 72.6ms | 49.9ms | FAIL | 147.2ms | 1301.3ms | 1279.5ms |
| `Commit` (?) | 36.6ms | 46.0ms | 378.1ms | 586.7ms | 122.2ms | MISMATCH(836) | 1927.5ms | 1770.8ms | 104.5ms | 2890.9ms | 5099.1ms | 9889.5ms | 5619.6ms |
| `GameOfLife` (65,536) | 4.0ms | 12.8ms | 975.7ms | 3825.3ms | 37.2ms | 225.2ms | TIMEOUT | 3748.4ms | 2880.5ms | TIMEOUT | TIMEOUT | TIMEOUT | 10209.0ms |
| `Philosophers` (?) | 23.2ms | 31.9ms | 204.9ms | 257.1ms | 56.1ms | 334.5ms | 757.0ms | 429.0ms | 39.4ms | 832.4ms | 1144.9ms | 3089.3ms | 1782.5ms |
| `Queue` (?) | 9.0ms | 11.6ms | 49.9ms | 72.7ms | 36.4ms | 100.5ms | 38.4ms | 46.8ms | 47.9ms | 104.6ms | 105.5ms | 1177.0ms | 676.2ms |
| `Store` (?) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(None) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) | MISMATCH(12) |

## Suite 2: Real-World tlaplus/Examples (12 Models, 8 Workers)

| Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM max (MB) | Notes |
|---|---:|---:|---:|---:|---|
| `tla-next` | 12/12 | 18337.4 | 11.04× | 1003.9 | all exact |
| `manyan` | 12/12 | 26864.8 | 8.08× | 637.3 | all exact |
| `everystate` | 12/12 | 28151.5 | 5.32× | 1334.0 | all exact |
| `fasttlc` | 12/12 | 35411.8 | 4.50× | 1875.8 | all exact |
| `tiger-tla` | 12/12 | 35909.6 | 6.98× | 1194.7 | all exact |
| `taehoon-tlc-rs` | 12/12 | 35960.4 | 5.78× | 1283.0 | all exact |
| `tlx-head` | 11/12 | 9616.1* | 10.68× | 699.5 | MCVoting:count_mismatch |
| `kripke` | 11/12 | 39514.1* | 3.47× | 1651.0 | cf1s_folklore:timeout |
| `java-tlc` | 11/12 | 82670.9* | 1.00× | 1997.2 | cf1s_folklore:timeout |
| `warpspec-cpu` | 10/12 | 7653.5* | 10.47× | 477.8 | MCbtree:timeout, TLCSailfish1:timeout |
| `tla-mc` | 10/12 | 31313.3* | 4.62× | 466.4 | cf1s_folklore:error, TLCSailfish1:error |
| `tla-mc-compile` | 10/12 | 34316.2* | 5.97× | 5837.7 | cf1s_folklore:error, TLCSailfish1:error |
| `irontla` | 9/12 | 24626.0* | 6.22× | 634.3 | MCLamportMutex:verdict_mismatch, Barriers:error, MCVoting:error |
| `bbcvc-tla-rs` | 9/12 | 42378.5* | 1.63× | 144.5 | PaxosCommit:timeout, EWD998Small:timeout, cf1s_folklore:timeout |
| `diodor` | 7/12 | 9951.5* | 10.89× | 451.1 | Barriers:error, MCVoting:error, MCBinarySearch:error (+2) |
| `tlc-static` | 7/12 | 48213.1* | 0.73× | 758.8 | MCLamportMutex:timeout, PaxosCommit:timeout, EWD998Small:timeout (+2) |
| `tlaplusplus` | 4/12 | 14041.8* | 0.69× | 2266.9 | MCLamportMutex:error, MCDisruptor_MPMC:count_mismatch, PaxosCommit:timeout (+5) |
| `tla-go` | 2/12 | 22373.6* | 0.37× | 637.3 | MCLamportMutex:timeout, Barriers:error, MCVoting:error (+7) |
| `tlago` | 1/12 | 5061.2* | 0.23× | 161.2 | MCLamportMutex:timeout, Barriers:timeout, MCVoting:timeout (+8) |
| `statehound` | 0/12 | — | — | — | MCLamportMutex:error, Barriers:error, MCVoting:error (+9) |
| `fabracht-tla-rs` | 0/12 | — | — | — | MCLamportMutex:timeout, Barriers:error, MCVoting:error (+9) |

### Per-Model Breakdown (Suite 2: Real-World tlaplus/Examples (12 Models, 8 Workers))

| Model (Oracle States) | `tiger-tla` | `fasttlc` | `tla-next` | `everystate` | `warpspec-cpu` | `tlx-head` | `irontla` | `manyan` | `diodor` | `tla-mc` | `tla-mc-compile` | `kripke` | `bbcvc-tla-rs` | `taehoon-tlc-rs` | `tlaplusplus` | `tlago` | `tla-go` | `tlc-static` | `java-tlc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` (724,274) | 435.1ms | 1622.5ms | 968.4ms | 1493.6ms | 411.8ms (c:674) | 691.9ms | MISMATCH(78189) | 1197.0ms | 254.3ms | 2752.2ms | 969.2ms (c:11241) | 3085.2ms | 6517.9ms | 1649.8ms | FAIL | TIMEOUT | TIMEOUT | TIMEOUT | 7986.6ms |
| `Barriers` (29,279) | 189.4ms | 424.7ms | 306.1ms | 548.0ms | 165.8ms (c:323) | 319.0ms | FAIL | 288.7ms | FAIL | 376.5ms | 213.2ms (c:11143) | 472.0ms | 1924.7ms | 341.8ms | 3462.5ms | TIMEOUT | FAIL | 2463.8ms | 2234.8ms |
| `MCVoting` (6,752) | 156.3ms | 235.2ms | 112.6ms | 218.7ms | 134.7ms (c:322) | MISMATCH(832) | FAIL | 126.1ms | FAIL | 206.5ms | 70.6ms (c:10923) | 278.4ms | 524.4ms | 277.2ms | 1585.1ms | TIMEOUT | FAIL | 1429.3ms | 2196.4ms |
| `MCBinarySearch` (27,953) | 121.5ms | 1196.2ms | 621.9ms | 1004.6ms | 386.6ms (c:41897) | 164.3ms | 1476.0ms | 539.7ms | FAIL | 856.0ms | 14863.6ms (c:17445) | 2690.6ms | 2088.9ms | 1097.2ms | 7463.3ms | TIMEOUT | TIMEOUT | 17693.8ms | 2507.1ms |
| `MCDisruptor_MPMC` (112,929) | 209.5ms | 523.7ms | 161.9ms | 472.6ms | 212.7ms (c:581) | 296.7ms | 262.4ms | 232.5ms | 378.0ms | 367.1ms | 198.4ms (c:11698) | 561.5ms | 1378.4ms | 483.2ms | MISMATCH(110925) | TIMEOUT | 21401.6ms | 4507.3ms | 2491.8ms |
| `PaxosCommit` (1,321,761) | 2995.5ms | 9354.7ms | 3577.2ms | 8096.1ms | 397.3ms (c:519) | 1456.5ms | 5991.7ms | 5672.8ms | 7305.0ms | 10123.4ms | 6056.9ms (c:15289) | 15438.8ms | TIMEOUT | 7521.3ms | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 25520.1ms |
| `EWD998Small` (1,520,618) | 1697.3ms | 4198.4ms | 1326.2ms | 4597.2ms | 557.2ms (c:626) | 1841.3ms | 2818.4ms | 2229.2ms | FAIL | 4875.5ms | 1237.9ms (c:10576) | 6389.3ms | TIMEOUT | 1214.6ms | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | 15359.9ms |
| `MCbtree` (374,727) | 2965.0ms | 991.9ms | 347.6ms | 455.5ms | TIMEOUT | 1002.9ms | 2037.8ms | 1357.5ms | 936.2ms | 794.3ms | 339.4ms (c:12014) | 2416.7ms | 6357.1ms | 1087.6ms | FAIL | TIMEOUT | TIMEOUT | 13150.6ms | 7249.9ms |
| `FastPaxos` (25,617) | 4899.5ms | 2051.8ms | 462.7ms | 1676.1ms | 1407.9ms (c:4417) | 678.8ms | 672.1ms | 619.6ms | 336.9ms | 10922.3ms | 10290.0ms (c:19174) | 2430.8ms | 11244.5ms | 1287.6ms | TIMEOUT | TIMEOUT | TIMEOUT | 8491.8ms | 6287.2ms |
| `SpanTree` (1,236) | 75.5ms | 74.1ms | 75.2ms | 39.5ms | 1949.3ms (c:4182) | 106.5ms | 16.8ms | 34.0ms | 99.8ms | 39.5ms | 77.1ms (c:9662) | 27.2ms | 93.7ms | 56.8ms | 1530.9ms | 5061.2ms | 971.9ms | 476.5ms | 1148.0ms |
| `cf1s_folklore` (2,057,174) | 8316.4ms | 9467.0ms | 9529.8ms | 4292.3ms | 2030.2ms (c:1963) | 2509.4ms | 7689.9ms | 11990.5ms | TIMEOUT | FAIL | FAIL | TIMEOUT | TIMEOUT | 17562.0ms | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT |
| `TLCSailfish1` (109,604) | 13848.6ms | 5271.7ms | 847.7ms | 5257.3ms | TIMEOUT | 548.9ms | 3661.0ms | 2577.3ms | 641.3ms | FAIL | FAIL | 5723.5ms | 12249.1ms | 3381.3ms | FAIL | TIMEOUT | FAIL | TIMEOUT | 9689.1ms |

## Suite 3: Paired Comparison vs `spock v0.12.0` (`.spock` vs `.tla`, 8 Workers, `--no-cache`)

| Model | Distinct States | `tiger-tla v0.4.0` (.tla) | `tiger-tla` RSS | `spock v0.12.0` (.spock) | `spock` RSS | Ratio (`spock/tiger`) |
|---|---:|---:|---:|---:|---:|---:|
| `MCLamportMutex` | 724,274 | 435.1 ms | 48.4 MB | 392.4 ms | 110.4 MB | 0.90× |
| `Barriers` | 29,279 | 189.4 ms | 10.3 MB | 75.4 ms | 18.8 MB | 0.40× |
| `MCVoting` | 6,752 | 156.3 ms | 10.7 MB | 55.4 ms | 15.7 MB | 0.35× |
| `MCBinarySearch` | 27,953 | 121.5 ms | 19.3 MB | 76.7 ms | 29.6 MB | 0.63× |
| `GameOfLife` | 65,536 | 4.8 ms | 4.6 MB | 206.7 ms | 56.1 MB | 42.97× |
| `MCDisruptor_MPMC` | 112,929 | 209.5 ms | 16.4 MB | 116.6 ms | 40.9 MB | 0.56× |
| `PaxosCommit` | 1,321,761 | 2995.5 ms | 117.3 MB | 3553.7 ms | 159.8 MB | 1.19× |
| `EWD998Small` | 1,520,618 | 1697.3 ms | 92.1 MB | 17311.2 ms | 215.1 MB | 10.20× |
| `MCbtree` | 374,727 | 2965.0 ms | 59.2 MB | 6718.8 ms | 347.5 MB | 2.27× |
| `FastPaxos` | 25,617 | 4899.5 ms | 53.5 MB | 4078.4 ms | 245.9 MB | 0.83× |
| `SpanTree` | 1,236 | 75.5 ms | 8.8 MB | 54.2 ms | 16.4 MB | 0.72× |
| `cf1s_folklore` | 2,057,174 | 8316.4 ms | 1194.7 MB | 3877.5 ms | 1194.5 MB | 0.47× |
| `TLCSailfish1` | 109,604 | 13848.6 ms | 138.5 MB | 5854.4 ms | 60.2 MB | 0.42× |
