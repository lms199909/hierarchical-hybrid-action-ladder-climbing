# CIS repair experiments — configuration pack v0 (2026-12-22)

**Status: PROVISIONAL — not all inputs are available yet.** Author decisions on 2026-12-22:
- Route: full repair (A1).
- Reward: canonical reward will come from the new repository (C1) -> **all runs blocked until this arrives**.
- Graph: full-body servo graph vs 4 active joints pending (C2). Code currently 4-node chain.
- Default repair design agreed (C3): temporal window L=16 causal attention; image tokens via 4x4 adaptive pooling (16 tokens); details in `configs/repair_design_v1.json` (not yet implemented).
- Baselines: ours/single-agent/RCCA/CBAM each x3 required; TCN/ECA optional x3 (C5); RCCA/TCN/ECA code still missing.
- D1: GPU PyTorch 1.13.1+cu117 installed into `D:\Annaconda\annaconda\envs\webots`; GPU RTX 3070 now visible to torch (`torch.cuda.is_available()==True`).
- D3: evaluation rule changes NOT yet confirmed/preregistered. Current code defaults remain as in `configs/protocol.json` (400 tests; early-fail reroll still in legacy success_rate; new audit fields are logged).
- D2: this pack is to be pushed to the private repo so other machines can reproduce/parallelize.

## Contents
- `configs/protocol.json` — current code constants, env var names, eval rule, actor-critic shape. `status=provisional`.
- `configs/repair_design_v1.json` — planned repaired architecture defaults (temporal L=16, image 4x4 tokens, etc.).
- `configs/methods.json` — methods, priority, status/blockers.
- `experiment_matrix.csv` — 27 planned runs (9 groups x seeds 0/1/2), all marked blocked until prerequisites are cleared.
- `scripts/run_webots.ps1` — launches the current webots world with explicit seed/protocol env vars.
- `environment/` — pip/conda environment snapshots and GPU PyTorch note.
- `manifests/source_sha256.json` — hashes of the current code files for provenance.

## How to run (once prerequisites are cleared)
1. On a machine with Webots R2021a at `D:\Webots2021a\Webots` and the `webots` conda env (torch 1.13.1+cu117):
   `powershell -ExecutionPolicy Bypass -File experiments\scripts\run_webots.ps1 -Seed 0 -EnvSeed 0 -NumTestEpisodes 400 -CheckpointInterval 200`
2. The process writes `python_scripts/PPO/log/run_manifests/run_manifest.jsonl`, new numbered JSON logs in `python_scripts/PPO/log/catch_log/` and `tai_log/`, and checkpoints in `python_scripts/PPO/checkpoint/{catch,tai}`. Keep each run's output in a dedicated archive/copy because log numbering continues incrementally.
3. For parallel runs on another machine, copy the repo + this pack, set unique `LADDER_SEED`/`LADDER_ENV_SEED`, and make sure each run has its own copy of the repository/log directory (the code writes to relative workspace logs).

## What is NOT ready / blocking official runs
1. Canonical reward implementation (author C1, pending new repo).
2. Repaired temporal attention + multi-token cross-attention implementation (current code still has audit defects).
3. Full-body vs 4-node graph decision (C2) and implementation.
4. Baseline code: single-agent PPO (to implement), RCCA/TCN/ECA (to recover from original code).
5. Since current `NUM_TEST_EPISODES` and seed/logging defaults were changed by our audit patch, numbers from before 2026-12-22 and after are not the same protocol; do not mix them in one table.

## 2026-12-23 v1 update after new repo Anniestar317 master 714181ea
- Downloaded and integrated the new repo into code/core_project/project_Spatiotemporal_attention_mechanism; old local code backed up at _recovered/local_code_before_20261223_update.
- Upstream active main is PPO_PPOnet_attention2_1 (conv image/attention state/attention temporal x2; 97,620 params; history maxlen 20). Reward now matches canonical block; 400 tests/log, test_goal arrays logged.
- Still blocking: temporal history ignored in PPO.learn batch path; history buffers not reset upstream (local re-added); spatial/temporal reverse cross-attention degenerate; 4-node graph remains; xin_jian/CBAM modules not wired. See docs/CIS_最新代码评估_20261223.md.
- protocol.json and source_sha256.json refreshed to v1.

## 2026-12-23 v2 author decisions
- main = PPO_PPOnet_attention_main_cbam (CBAM image spatial + SAGE/GAT state graph + both temporal MHSA; 274,428 params; state=20). PPO_episoid_1 imports it.
- controller = PPO.RobotRun1 in Webots_interfaces.Environment.step.
- graph = full-body 20 nodes, 25 undirected edges; graph_topology.py; state fed to actor is full 20 angles.
- still unresolved: PPO batch temporal mismatch; cross-attn degeneracy; legacy cbam/xin_jian 4-d only; no new runs.

## 2026-12-23 v3 verified repair plan
- P0 code repairs implemented and CPU-tested: image 16 tokens, causal temporal self/cross fusion, episode-sequence PPO replay, per-episode GAE, eval-mode consistency, LADDER_METHOD selector.
- Primary experiment plan: docs/CIS_实验计划_20261223.md and experiment_plan_v3.csv (core 18 runs incl. main_cbam, 4_1, 2_1, 2_2, 3_3, single-agent; optional 9 external-baseline runs).
- experiment_matrix.csv is the older v0 plan and is superseded by experiment_plan_v3.csv.
- Test output: docs/CIS_evidence/test_cis_repairs_output.txt.

## 2026-12-23 launch-ready update
- Launch: `experiments/scripts/run_webots.ps1 -Method main_cbam -Seed 0` (optional `-RunId`, `-CondaPrefix`, `-RunRoot`).
- Run isolation: PPO writes to `python_scripts/PPO/runs/<LADDER_RUN_ID>/{catch_log,tai_log,checkpoint_catch,checkpoint_tai}` and a `run_info.json`; default run id includes method/seed/envseed/timestamp. Do not share one process across seeds.
- Method selector: LADDER_METHOD in {main_cbam,2_1,2_2,2_3,3_1,3_2,3_3,4_1,single_agent_ppo}. single_agent_ppo uses one joint ActorCritic(act_dim=2) and one PPO optimizer.
- Latest tests: `tests/test_cis_repairs.py` all pass (includes single-agent joint-action PPO test).

## 2026-12-23 v5 — true shared-parameter 20-agent main (author intent)
- New main: LADDER_METHOD=mappo20_shared (PPO_PPOnet_multiagent20): 20 body-joint agents; shared actor over per-joint spatial token + global temporal context; centralized critic; act_dim=20. 279,152 params.
- New controller: RobotRun20 / Environment.step20, action_i -> clip(0.6*a_i,-0.3,0.3) residual joint target for all 20 body joints; action vector20. Old 2-action path and main_cbam retained.
- New control single_agent20: one 20-D joint-action policy from global fused state (281,474 params). Old single_agent_ppo is the archived 2-D control for the old two-policy model.
- 20-agent ablations: mappo20_no_cbam(101,064), mappo20_no_graph_attn(278,976), mappo20_no_temporal_attn(283,632), mappo20_base(105,368).
- Plan: experiment_plan_v4_mappo20.csv supersedes experiment_plan_v3.csv; protocol v5.
