# WarRoom-Net

**A learning agent for a real-time strategy game (Command & Conquer: Generals Zero Hour). It is trained offline, first by imitating top players' replays and then with reinforcement learning against the game's built-in AI, on one 8 GB consumer GPU plus spare CPU on shared servers.**

The goal is a replication project: take the recipe DeepMind used for StarCraft II (AlphaStar), with its imitation prior, memory core, plan statistic and reinforcement learning with a pull back to the prior, and make it work with a tiny fraction of the compute. With far less compute you cannot brute-force, so most of the work went into measurement, determinism and throughput.

| | |
|---|---|
| Development | Oct to Nov 2026: engine and data work in October, then 383 commits on this line from 1 to 13 Nov (published here as one snapshot) |
| Code | about 78,000 lines of Python (agent, training, distributed jobs, evaluation), plus 83 test files (about 16,000 lines) |
| Stack | Python, PyTorch (CUDA), NumPy, ssh and rsync, Wine and Xvfb on Linux hosts, a C++ engine bridge |
| Compute | one RTX 3060 Ti (8 GB), four shared university Linux servers within agreed limits, a few A100 hours on Modal |
| Scale | 230,000+ training games (about 130,000 per week) |


## The system

```mermaid
flowchart LR
  subgraph Engine["Offline engine build (open-source game code)"]
    SIM["Headless simulation"] --> OBS["Observation builder: entity rows, map planes, fog per player"]
    ACT["Action dispatcher: legality checks, placement"] --> SIM
  end
  OBS -- "shared memory / TCP" --> BR["bridge.py: lockstep Env"]
  BR --> ACT
  REP[("Public top-player replays")] --> EXT["extract.py: exact re-simulation -> decisions"]
  EXT --> IL["imitate.py: WarRoom-Net (GPU-resident dataset)"]
  IL --> W[("weights/<md5>.pt")]
  subgraph Hosts["Actors on Linux hosts (Wine)"]
    A1["rl_actor.py: plays games, writes 64-step segments"] --> SP[("journaled spool: seq, size, sha256")]
  end
  W -- "broadcast.py: hot-swap between segments" --> A1
  SP -- "stream.py: credit-based, ack after checkpoint" --> L["GPU learner: V-trace, KL to the imitation policy"]
  L --> W
  DISP["dispatch.py + slot_ctl.py: per-host caps, back-off"] --> A1
  L --> GATE["Gates: paired seeds, 95% CIs, SPRT, adjudication"]
```

**The model.** The input is what a player's screen shows: entity rows, 64x64 map planes and scalars. An LSTM memory core runs over the whole game, and an AlphaStar-style plan statistic `z` holds the first things a player built and everything they built. The outputs are autoregressive heads in AlphaStar's order: action type, then delay, then what to build, then which units (a pointer over the player's own rows), then the target (a pointer), then the map point. Training uses teacher forcing. The whole dataset sits on the GPU, so a batch is a few index operations ([`bot/imitate.py`](bot/imitate.py)).

**Reinforcement learning** follows IMPALA. Actors run where the game runs and stream fixed-length segments to one GPU learner, which applies V-trace ([`bot/vtrace.py`](bot/vtrace.py)). Each segment carries the recurrent state it started with (as in R2D2). A KL term keeps the policy near the imitation prior, and UPGO is optional. Weights are content-addressed (`weights/<md5>.pt`) and hot-swapped between segments. A segment that has fallen too far behind the learner is dropped and counted.

## Problems worth talking about

- **Bit-identical simulation across machines.** Replays re-simulated on the Linux hosts drifted from the Windows PC. I traced it to four separate causes:
  - Wine's math library differed in the last bit (fixed by shipping the Windows library).
  - A balance-patch archive was missing.
  - An original-game archive was not registered.
  - The archives were mounted in the wrong order.

  The causes were found by diffing CRC values frame by frame. Afterwards, the state of a 10-minute replay (2,398 observations per player) was md5-identical on both machines. Training data depends on this, and so does any system that replays events, such as a matching engine.
- **A streaming pipeline that loses nothing and duplicates nothing** ([`bot/stream.py`](bot/stream.py)):
  - Every segment is journaled with a sequence number, its size and a sha256, and fsync'd.
  - The learner grants credit (flow control), checks each segment, removes duplicates by sequence and refuses gaps.
  - The learner acknowledges a segment only after the checkpoint that consumed it is on disk, and the host deletes a file only after that acknowledgement.
- **Proving that the interface is faithful** ([`bot/interface_proof.py`](bot/interface_proof.py)). I replayed a top player's game with their recorded commands replaced by orders issued through our interface, then compared what can be observed:
  - With the player's exact click positions, the game stayed identical for the whole 59-second test.
  - Snapping clicks to the interface's grid moved buildings by 2 to 3 units, and the test caught it.
  - Dropping a repeated click also changed the game, so repeats are kept and weighted rather than collapsed.
- **Measuring instead of believing.** Every candidate model plays the same seeded games as the baseline. A gate reports the paired win-rate difference with a 95% confidence interval, and uses equivalence tests (TOST) or a sequential test (SPRT) to stop early. A learned adjudicator ends hopeless or stalled games: a building lead at four minutes predicts the winner in 77 to 82% of 327 games, so the agent does not learn from 40-minute stalemates.
- **Throughput on small hardware.**
  - Ten headless game instances run at 10,500 to 13,600 simulation frames per second on the PC, with about 158 MB each.
  - Reading files in parallel lifted training throughput on networked storage from 1,514 to 2,008 decisions per second.
  - A CUDA graph per entity bucket made learner steps 1.93 times faster.
  - A guarded launcher ([`tools/train_local.py`](tools/train_local.py)) checks memory and settings before every run and raises an alarm when the GPU sits idle.
- **Sharing machines responsibly.** Other people use the university servers. A capacity probe counts only CPU that is really free (cores minus mine minus other users' normal-priority work). Everything runs at the lowest priority, backs off automatically under load and stays within per-host caps agreed with the system administrator ([`bot/slot_ctl.py`](bot/slot_ctl.py)).

## Results

- **Against the game's built-in Hard AI (no resource cheat), 1v1 on a three-oil map:** from 37% for the imitation model v7 (269 won, 383 lost, 68 tied of 720 seeded games, 5 Nov 2026) to 99% (115 won, 1 lost) for the best later checkpoint.
- **Against the cheating Hard AI:** from 3% to 42.5%.
- **Against custom scripted counter-bots** (drop, oil-raid and super-weapon strategies, each with a difficulty ladder): 86 to 93%.
- Earlier imitation-only models played openings close to top players (for example, the first Supply Center at 0:43 against the pros' 0:37) but lost whole games on economy. That is why whole-game data and the plan statistic were added.

## Layout

- [`bot/`](bot): the agent, data extraction, imitation and RL training, actors, streaming, dispatcher, gates.
- [`warroom/`](warroom): the replay parser and the game-data readers the agent uses.
- [`tools/`](tools): the training launcher, analysis and gate tools.
- [`tests/`](tests): pytest suites, for example the V-trace maths against hand-computed cases ([`test_vtrace.py`](tests/test_vtrace.py)), the stream protocol ([`test_rl_stream.py`](tests/test_rl_stream.py)), the sequential test ([`test_sprt.py`](tests/test_sprt.py)) and the adjudicator.

## Scope and notes

- This is research code for an offline bot. It plays the game's built-in AI and re-simulates replays in a local build of the open-source engine. It never connects to online play, and it contains no code for automating or reading the live game.
- Not included: the engine patch (a change to the open-source GPL-3.0 game code, kept separately under the GPL-3.0), game files, replays, datasets and trained weights, my working notes and experiment logs. University host names in the code were replaced with generic ones (`hosta` to `hostd`).
- This is a cleaned snapshot of my working repository, taken from one of its experiment branches. The working repository has more than 50 branches.

## License

Copyright (c) 2026 Josephat Mugisha. All rights reserved. The source is public to read and evaluate; see [`LICENSE`](LICENSE).
