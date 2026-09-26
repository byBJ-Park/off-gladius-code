# Off-GLADIUS: experiment code

Code for the experiments in the paper. Layout:

```
datasets/    offline data collectors for CartPole-v1, Acrobot-v1, LunarLander-v3
methods/     Off-GLADIUS, CQL, OptiDICE, BRM-FPI, SBEED, BC (one driver per environment)
ablation/    lambda and xi-steps ablations (LunarLander-v3)
frozenlake/  tabular FrozenLake study with exact Q* (value error and Bellman residual)
Dataset/     offline datasets read by every driver (see below)
results/     outputs written by every driver (created on first run)
```

## Setup

```
pip install -r requirements.txt
pip install "gymnasium[box2d]"   # LunarLander-v3
```

## Datasets

Every driver reads `Dataset/D_<Env>_medium_mixed_1m.npz` (1M transitions: 70%
episodes from a sub-optimal behaviour policy with epsilon-greedy exploration,
30% episodes with uniform-random actions). The collectors rebuild a dataset from
a behaviour checkpoint in `datasets/behaviour/`:

```
python datasets/cartpole_dataCollector.py
python datasets/acrobot_dataCollector.py
python datasets/lunarlander_dataCollector.py
```

## Main comparison (Table 1, Figure 1)

Run from `methods/<method>/`. Every driver runs seeds 0-4, evaluates the current
policy every 500 steps over 20 episodes, and writes to `--output_dir` (default
`results/<env>_<method>_run`) a `learning_curve_*.npz`, a learning-curve figure and
`summary.json`, which holds the reported cell: mean and std over seeds of the mean
return over the last 20% of evaluations. The commands below pass the selected
hyperparameters of the paper (Table 4); everything else (gamma 0.99, batch size
1024, two hidden layers of 128 units, 20k / 30k / 50k iterations) is the script default.

Off-GLADIUS
```
python off_gladius_cartpole.py    --train_temperature 1.0 --lr_xi 3e-3 --lr_q 3e-4 --xi_steps_per_q 5
python off_gladius_acrobot.py     --train_temperature 0.1 --lr_xi 3e-4 --lr_q 3e-4 --xi_steps_per_q 5
python off_gladius_lunarlander.py --train_temperature 0.1 --lr_xi 3e-3 --lr_q 3e-4 --xi_steps_per_q 10
```

CQL
```
python cql_cartpole.py    --cql_alpha 5.0 --lr 3e-4
python cql_acrobot.py     --cql_alpha 1.0 --lr 3e-4
python cql_lunarlander.py --cql_alpha 1.0 --lr 1e-3
```

OptiDICE
```
python optidice_cartpole.py    --alpha 1.0 --lr_nu 3e-4 --lr_phi 3e-4
python optidice_acrobot.py     --alpha 1.0 --lr_nu 3e-4 --lr_phi 3e-4
python optidice_lunarlander.py --alpha 1.0 --lr_nu 3e-4 --lr_phi 3e-3
```

BRM-FPI (K x inner_steps equals the Off-GLADIUS budget)
```
python brm_fpi.py --env_name CartPole-v1    --outer_rounds 1  --inner_steps 20000 --lr_h 3e-3 --lr_q 3e-4 --h_steps_per_q 5
python brm_fpi.py --env_name Acrobot-v1     --outer_rounds 10 --inner_steps 3000  --lr_h 3e-4 --lr_q 3e-4 --h_steps_per_q 5
python brm_fpi.py --env_name LunarLander-v3 --outer_rounds 25 --inner_steps 2000  --lr_h 3e-3 --lr_q 3e-4 --h_steps_per_q 10
```

SBEED (one dual step per primal step)
```
python sbeed_cartpole.py    --lam 0.1  --eta 0.1 --lr_v 3e-4 --lr_rho 3e-3
python sbeed_acrobot.py     --lam 0.01 --eta 0.1 --lr_v 3e-5 --lr_rho 3e-3
python sbeed_lunarlander.py --lam 0.01 --eta 0.1 --lr_v 3e-4 --lr_rho 3e-4
```

BC
```
python bc_cartpole.py
python bc_acrobot.py
python bc_lunarlander.py
```

## Ablations (lambda, xi steps)

The ablations are the LunarLander-v3 Off-GLADIUS driver above with
`--train_temperature {0.01, 0.1, 1.0}` and `--xi_steps_per_q {1, 5, 10, 20}`,
written to `results/ablation_runs/lunarlander_og_lam<lambda>_xi<K>`
(the lambda = 0.1, K = 10 cell is the main run `results/lunarlander_off_gladius_run`).
`ablation/collect_ablation.py` gathers those runs into `results/ablation/` and
`ablation/plot_ablation.py` draws the figures.

## FrozenLake (exact Q*)

Non-slippery 8x8 FrozenLake-v1 with tabular parameterisation, lambda = 1e-3.
`fl_tables.py` computes Q* by soft value iteration and the exact discounted
occupancy of the soft-optimal policy; `run_frozenlake.py` trains every method
on a fixed offline dataset and reports ||Q - Q*||^2_{2,pi*}, the empirical
Bellman residual and the return of the greedy policy.

```
cd frozenlake
python run_frozenlake.py --algos off_gladius brm_fpi sbeed cql optidice --seeds 0 1 2 3 4
python plot_frozenlake.py --results_dir results --methods off_gladius brm_fpi sbeed
bash run_fl_lrgrid.sh    # Off-GLADIUS learning-rate grid (K_xi = 1)
```
