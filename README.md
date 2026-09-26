# Off-GLADIUS: experiment code

Code for the experiments in the paper. Each directory is self-contained; the
shared layout is

```
Dataset/     offline datasets (built with datasets/, not included; ~150 MB)
results/     outputs written by every script (created on first run)
datasets/    data collectors for CartPole-v1, Acrobot-v1, LunarLander-v3
methods/     Off-GLADIUS, CQL, OptiDICE, BRM-FPI, SBEED, BC — one driver per environment
ablation/    collection/plotting of the lambda and xi-steps ablations
frozenlake/  tabular FrozenLake study with exact Q* (value error and Bellman residual)
minatar/     MinAtar (Breakout, Freeway, Space Invaders): behaviour DQN, datasets, Off-GLADIUS vs CQL
plotting/    figure and table scripts
```

## Setup

```
pip install -r requirements.txt
```
`box2d` is needed for LunarLander-v3 (`pip install "gymnasium[box2d]"`), `minatar` for the
MinAtar experiments.

## Datasets

Each collector trains a sub-optimal behaviour policy and writes
`Dataset/D_<Env>_medium_mixed_1m.npz` with 1M transitions, 70% from that policy
and 30% uniform-random actions:
```
python datasets/cartpole_dataCollector.py
python datasets/acrobot_dataCollector.py
python datasets/lunarlander_dataCollector.py
```
MinAtar datasets: `minatar/minatar_dqn.py` (behaviour DQN), `minatar/pick_medium.py`
(50%-of-final checkpoint), `minatar/minatar_dataCollector.py`; `run_minatar_collect_queue.sh`
runs the three in sequence.

## Main comparison (Table 1 / Figure 1)

Run from `methods/<method>/`; every driver takes `--seeds 0 1 2 3 4` and writes
`learning_curve_*.npz` and `summary.json` (mean ± std over seeds of the mean return
over the last 20% of evaluations) to `--output_dir`.

```
# Off-GLADIUS
python off_gladius_cartpole.py    --seeds 0 1 2 3 4 --train_temperature 1.0 --lr_q 3e-4 --lr_xi 3e-3 --xi_steps_per_q 5  --batch_size 1024 --train_steps 20000 --param_clip 10.0
python off_gladius_acrobot.py     --seeds 0 1 2 3 4 --train_temperature 0.1 --lr_q 3e-4 --lr_xi 3e-4 --xi_steps_per_q 5  --batch_size 1024 --train_steps 30000 --param_clip 10.0
python off_gladius_lunarlander.py --seeds 0 1 2 3 4 --train_temperature 0.1 --lr_q 3e-4 --lr_xi 3e-3 --xi_steps_per_q 10 --batch_size 1024 --train_steps 50000 --param_clip 200.0
# CQL
python cql_cartpole.py    --seeds 0 1 2 3 4 --cql_alpha 5.0 --lr 3e-4 --batch_size 1024 --target_update_freq 100 --train_steps 20000
python cql_acrobot.py     --seeds 0 1 2 3 4 --cql_alpha 5.0 --lr 3e-4 --batch_size 1024 --target_update_freq 100 --train_steps 30000
python cql_lunarlander.py --seeds 0 1 2 3 4 --cql_alpha 1.0 --lr 1e-3 --batch_size 1024 --target_update_freq 100 --train_steps 50000
# OptiDICE
python optidice_cartpole.py    --seeds 0 1 2 3 4 --alpha 1.0 --lr_nu 3e-4 --lr_phi 3e-4 --batch_size 1024 --train_steps 20000 --param_clip 10.0
python optidice_acrobot.py     --seeds 0 1 2 3 4 --alpha 1.0 --lr_nu 3e-4 --lr_phi 1e-4 --batch_size 1024 --train_steps 30000 --param_clip 10.0
python optidice_lunarlander.py --seeds 0 1 2 3 4 --alpha 1.0 --lr_nu 3e-4 --lr_phi 3e-4 --batch_size 1024 --train_steps 50000 --param_clip 200.0
# BRM-FPI
python brm_fpi.py --env_name CartPole-v1    --seeds 0 1 2 3 4 --hidden_dim 128 --batch_size 1024 --lr_q 3e-4 --lr_h 3e-3 --outer_rounds 1  --inner_steps 20000 --h_steps_per_q 5
python brm_fpi.py --env_name Acrobot-v1     --seeds 0 1 2 3 4 --hidden_dim 128 --batch_size 1024 --lr_q 3e-4 --lr_h 3e-4 --outer_rounds 10 --inner_steps 3000  --h_steps_per_q 5
python brm_fpi.py --env_name LunarLander-v3 --seeds 0 1 2 3 4 --hidden_dim 128 --batch_size 1024 --lr_q 3e-4 --lr_h 3e-3 --outer_rounds 25 --inner_steps 2000  --h_steps_per_q 10
# SBEED (one dual step per primal step)
python sbeed_cartpole.py    --seeds 0 1 2 3 4 --lam 0.1  --lr_v 3e-4 --lr_rho 3e-3 --rho_steps_per_update 1
python sbeed_acrobot.py     --seeds 0 1 2 3 4 --lam 0.01 --lr_v 3e-5 --lr_rho 3e-3 --rho_steps_per_update 1
python sbeed_lunarlander.py --seeds 0 1 2 3 4 --lam 0.01 --lr_v 3e-4 --lr_rho 3e-4 --rho_steps_per_update 1
# BC
python bc_cartpole.py --seeds 0 1 2 3 4   (likewise acrobot / lunarlander)
```
`plotting/plot_main_figure.py` draws the learning curves and prints the table cells.
Seeds can be run as separate processes (`--seeds k`, `--output_dir DIR/seedk`) and merged
with `plotting/aggregate_seeds.py DIR`.

## Ablations

The lambda and xi-steps ablations are the LunarLander-v3 Off-GLADIUS driver with
`--train_temperature {0.01,0.1,1.0}` and `--xi_steps_per_q {1,5,10,20}`;
`ablation/collect_ablation.py` gathers the runs and `ablation/plot_ablation.py` draws them.

## FrozenLake (exact Q*)

```
cd frozenlake
python run_frozenlake.py --algos off_gladius brm_fpi sbeed cql optidice --seeds 0 1 2 3 4 --output_dir results_tab5
python plot_frozenlake.py --results_dir results_tab5 --methods off_gladius brm_fpi sbeed
```
Non-slippery 8x8 map, lambda = 1e-3, tabular parameterisation; reports
||Q - Q*||^2_{2,pi*}, the empirical Bellman residual and the greedy return.

## MinAtar

```
cd minatar
python minatar_dqn.py --game breakout --frames 2000000          # behaviour policy (x3 games)
bash run_minatar_collect_queue.sh                               # medium checkpoints + datasets
bash run_minatar_sweep.sh; bash run_minatar_sweep_stage2.sh     # Breakout screening
bash run_minatar_final.sh; bash run_minatar_stage5.sh           # all games, 5 seeds
python plot_minatar.py --game breakout --og DIR --cql DIR
```
The shell runners assume GPUs 0-2 (`GPU=` environment variable in `run_minatar_seed_lane.sh`).
