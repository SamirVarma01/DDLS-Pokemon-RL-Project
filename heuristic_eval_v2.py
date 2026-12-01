"""
Win rate vs the paper's 6 heuristic baselines (Fig. 6 "heuristic composite") — v2.
Needs a local Showdown server (jobs/41_eval_heuristic.sbatch starts one).
New vs. midterm: --model_gin/--train_gin (Medium, RL), --attn, main() guard.

  python heuristic_eval_v2.py --run_name rl1_gen1ou --train_gin exp_rl.gin --epoch 14
  python heuristic_eval_v2.py --pretrained SmallRL --epoch 40
"""
import json
import os
from argparse import ArgumentParser

from metamon.env import get_metamon_teams
from metamon.interface import get_observation_space, get_action_space, get_reward_function
from metamon.tokenizer import get_tokenizer
from metamon.rl import LocalPretrainedModel, pretrained_vs_baselines
from metamon.rl.pretrained import get_pretrained_model

import py312_compat  # noqa: F401  (amago float traj_save_len vs Python 3.12 randint)


def resolve_ckpt_dir(run_name, given):
    """Own $CKPT_DIR if it has this run, else the shared folder share_results.sh copies into."""
    if given:
        return given
    own = os.environ.get("CKPT_DIR", "")
    if os.path.isdir(os.path.join(own, run_name, "ckpts", "policy_weights")):
        return own
    proj = os.environ.get("NERSC_PROJ", "").removesuffix("_g")
    shared = os.environ.get("SHARED_DIR") or f"/global/cfs/cdirs/{proj}/metamon-perlmutter"
    return os.path.join(shared, "ckpts")


def main():
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_name")
    g.add_argument("--pretrained")
    p.add_argument("--model_gin", default="small_agent.gin")
    p.add_argument("--train_gin", default="il.gin")
    p.add_argument("--ckpt_dir", default=None, help="default: own $CKPT_DIR, else shared folder")
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--battles", type=int, default=300)
    p.add_argument("--format", default="gen1ou")
    p.add_argument("--attn", choices=["flash", "vanilla"], default="vanilla")
    p.add_argument("--out_dir", default=os.environ.get("RESULTS_DIR", "."))
    args = p.parse_args()

    if args.pretrained:
        model, label = get_pretrained_model(args.pretrained), args.pretrained
    else:
        model = LocalPretrainedModel(
            amago_ckpt_dir=resolve_ckpt_dir(args.run_name, args.ckpt_dir), model_name=args.run_name,
            model_gin_config=args.model_gin, train_gin_config=args.train_gin,
            default_checkpoint=args.epoch,
            tokenizer=get_tokenizer("allreplays-v3"),
            observation_space=get_observation_space("DefaultObservationSpace"),
            action_space=get_action_space("MinimalActionSpace"),
            reward_function=get_reward_function("DefaultShapedReward"),
        )
        label = args.run_name
    if args.attn == "vanilla":
        import amago.nets.transformer as T
        model.gin_overrides = {**(model.gin_overrides or {}),
                               "traj_encoders.TformerTrajEncoder.attention_type": T.VanillaAttention}

    results = pretrained_vs_baselines(
        pretrained_model=model,
        battle_format=args.format,
        team_set=get_metamon_teams(args.format, "competitive"),
        checkpoint=args.epoch,
        total_battles=args.battles,
        battle_backend=model.battle_backend,
    )
    print(results)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"heuristic_{label}_ep{args.epoch}_{args.format}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("wrote", out)


if __name__ == "__main__":
    main()
