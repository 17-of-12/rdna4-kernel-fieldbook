# fuse-win-20261127 analysis (pre-registered rule)

## Oracles (byte-exact, strict expectations, replays=1)
  a0: PASS (passed)
  b0: PASS (passed)
  c0: PASS (passed)
  hostdiff (on-card A-vs-B): PASS

## Fusion A — FULL c1024 tail (base 5 dispatches vs fused 2, t=16)
  case     base_A med   fuse_B med   base_B med   gap (ns)  ctrl |B-A| (ns)  base_A p10/p90 / fuse_B p10/p90
  fresh         10240         4240        10240       6000                0  9920/10320  4120/4280
  pop           10360         5400        10360       4960                0  10320/10440  5280/5424
  DECISION: SHIP Fusion A (both t=16 gaps >= 1.6 us, control within 100 ns, oracles byte-exact)
  Expected saving (PLAN LINE, labelled): ~5.48 us/visit x 8 visits/step = ~43.8 us/step

## Fusion B — c2304 state tail (base 3 dispatches vs fused 2)
  case     base_A med   fuse_B med   base_B med   gap (ns)  ctrl |B-A| (ns)  base_A p10/p90 / fuse_B p10/p90
  t16p           5400         4080         5400       1320                0  5376/5440  4040/4120
  t16f           5400         4000         5400       1400                0  5360/5424  3960/4000
  t4p            5240         3920         5240       1320                0  5200/5240  3736/3968
  DECISION: SHIP Fusion B (t=16 gaps >= 0.54 us, control within 100 ns, oracles byte-exact)
  Expected saving (PLAN LINE, labelled): ~1.36 us/visit x 88 visits/step = ~119.7 us/step (at 40 visits/step: ~54.4 us/step)

## Dispatch census (context)
  Fusion A removes 3 dispatches per FULL visit x 8 visits/step = 24 dispatches/step
  Fusion B removes 1 dispatch per c2304 visit x 88 visits/step = 88 dispatches/step
