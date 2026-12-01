"""
Held-out action prediction (top-1 / top-2 / NLL) on the gen1ou TEST split — v2.

New vs. midterm heldout_eval.py:
  --clean              drop test battles whose OTHER player-view is in the train split (fixes the midterm leak)
  --model_gin/--train_gin   score Medium and RL runs, not just Small IL
  --max_seq_len 25 50 ...   context probe: same checkpoint, shorter visible history
  everything under main()   (spawn-safe dataloader workers)

  python heldout_eval_v2.py --run_name bc1_gen1ou --epochs 2 4 6 8 10 12 14 --clean
  python heldout_eval_v2.py --run_name rl1_gen1ou --train_gin exp_rl.gin --epochs 14 --clean
  python heldout_eval_v2.py --run_name med4_gen1ou --model_gin medium_agent.gin --epochs 6 --clean
  python heldout_eval_v2.py --pretrained SmallIL --epochs 40 --clean --min_date 2024-10-01
  python heldout_eval_v2.py --run_name bc1_gen1ou --epochs 14 --clean --max_seq_len 10 25 50 100 200
"""
import csv
import os
import random
from argparse import ArgumentParser
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from amago.loading import RLData_pad_collate, MAGIC_PAD_VAL
from metamon.data import ParsedReplayDataset
from metamon.interface import get_observation_space, get_action_space, get_reward_function
from metamon.tokenizer import get_tokenizer
from metamon.rl.metamon_to_amago import MetamonAMAGODataset
from metamon.rl.pretrained import LocalPretrainedModel, get_pretrained_model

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


def battle_id(fname):
    return os.path.basename(fname).split("_")[0]


def file_date(fname, parse):
    name = os.path.basename(fname)
    name = name[:-9] if name.endswith(".json.lz4") else name[:-5]
    parts = name.split("_")
    if len(parts) not in (7, 8):
        return None
    try:
        return parse(parts[-2])
    except ValueError:
        return None


@torch.no_grad()
def evaluate(policy, device, amago_dset, args, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    loader = DataLoader(amago_dset, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=RLData_pad_collate)
    n = top1 = top2 = 0
    nll = 0.0
    for batch in loader:
        batch = batch.to(device)
        o = policy.tstep_encoder(obs=batch.obs, rl2s=batch.rl2s)
        s_rep, _ = policy.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None)
        dist = policy.actor(s_rep, straight_from_obs={"illegal_actions": batch.obs["illegal_actions"]})
        probs = dist.probs[:, :-1, -1, :]  # last gamma head = the one used for acting
        target = batch.actions.argmax(-1)
        not_pad = ~(batch.rl2s == MAGIC_PAD_VAL).all(-1)[:, 1:]
        not_missing = ~batch.obs["missing_action_mask"][:, :-1, 0].bool()
        mask = not_pad & not_missing
        top = probs.topk(2, dim=-1).indices
        top1 += ((top[..., 0] == target) & mask).sum().item()
        top2 += ((top == target.unsqueeze(-1)).any(-1) & mask).sum().item()
        nll += (-torch.log(probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)) * mask).sum().item()
        n += mask.sum().item()
    return dict(top1=top1 / n, top2=top2 / n, nll=nll / n, n_actions=n)


def main():
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_name")
    g.add_argument("--pretrained", help="SmallIL, SmallRL, MediumIL, MediumRL, ...")
    p.add_argument("--model_gin", default="small_agent.gin")
    p.add_argument("--train_gin", default="il.gin")
    p.add_argument("--ckpt_dir", default=None, help="default: own $CKPT_DIR, else shared folder")
    p.add_argument("--epochs", type=int, nargs="+", required=True)
    p.add_argument("--format", default="gen1ou")
    p.add_argument("--clean", action="store_true", help="drop test battles that share a battle_id with train")
    p.add_argument("--min_date", default=None, help="YYYY-MM-DD, applied after the split")
    p.add_argument("--max_seq_len", type=int, nargs="+", default=[None])
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--attn", choices=["flash", "vanilla"], default="vanilla")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "."), "heldout_eval_v2.csv"))
    args = p.parse_args()

    if args.pretrained:
        model, label = get_pretrained_model(args.pretrained), args.pretrained
    else:
        model = LocalPretrainedModel(
            amago_ckpt_dir=resolve_ckpt_dir(args.run_name, args.ckpt_dir), model_name=args.run_name,
            model_gin_config=args.model_gin, train_gin_config=args.train_gin,
            default_checkpoint=args.epochs[0],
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

    experiment = model.initialize_agent(checkpoint=args.epochs[0], log=False)
    policy, device = experiment.policy, experiment.DEVICE
    policy.eval()

    def make(split):
        return ParsedReplayDataset(observation_space=model.observation_space, action_space=model.action_space,
                                   reward_function=model.reward_function, formats=[args.format],
                                   split=split, verbose=True)

    dset = make("test")
    n0 = len(dset.filenames)
    if args.clean:
        train_ids = {battle_id(f) for f in make("train").filenames}
        dset.filenames = [f for f in dset.filenames if battle_id(f) not in train_ids]
    if args.min_date:
        cutoff = datetime.strptime(args.min_date, "%Y-%m-%d")
        dset.filenames = [f for f in dset.filenames if (d := file_date(f, dset._parse_date)) and d >= cutoff]
    print(f"test files: {n0} -> {len(dset.filenames)} (clean={args.clean}, min_date={args.min_date})", flush=True)
    assert dset.filenames, "empty test set"

    rows = []
    for ep in args.epochs:
        if ep != args.epochs[0]:
            state = torch.load(model.get_path_to_checkpoint(ep), map_location="cpu")
            policy.load_state_dict(state, strict=True)
            policy.on_checkpoint_loaded(is_resume=False)
        for L in args.max_seq_len:
            amago_dset = MetamonAMAGODataset(dset_name="test", parsed_replay_dset=dset)
            amago_dset.configure(items_per_epoch=args.batches * args.batch_size,
                                 max_seq_len=L or experiment.max_seq_len,
                                 padded_sampling="none", has_edit_rights=False)
            m = evaluate(policy, device, amago_dset, args, args.seed)
            row = dict(model=label, model_gin=args.model_gin, train_gin=args.train_gin, epoch=ep,
                       clean=args.clean, min_date=args.min_date or "", max_seq_len=L or experiment.max_seq_len,
                       n_test_files=len(dset.filenames),
                       **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
            print(row, flush=True)
            rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
