#!/usr/bin/env python3
"""Train play and opening bids with complete games on CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from models import GAMMA, NAMES, Policy, Value, js_from_torch, load_js_ckpt, net_from_js, set_params

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = HERE.parent / "weights"
PLAY_PARAMETERS = ("W1s", "W1c", "b1", "W2", "b2", "W3", "b3")
DEV_SEED = 0xAA07F68103
TEST_SEED = 0xF5D90C10B7
BID_SCALE = 8.0


def build_full_extension(verbose=False):
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    os.environ.setdefault("MAX_JOBS", "2")
    return load(
        "ddz_full_ext",
        [str(HERE / name) for name in ("ddz_full_bind.cpp", "ddz_full_cuda.cu", "ddz_policy_gradient.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=verbose,
    )


class Bidder(nn.Sequential):
    """Predict each legal bid's expected settlement from public bids and own hand."""

    def __init__(self):
        super().__init__(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 4))


class ExpandStates(torch.autograd.Function):
    """Each contiguous segment of candidate rows belongs to one state."""

    @staticmethod
    def forward(ctx, states, counts, rows):
        ctx.save_for_backward(counts)
        return states.index_select(0, rows)

    @staticmethod
    def backward(ctx, expanded_gradient):
        (counts,) = ctx.saved_tensors
        grad = torch.segment_reduce(expanded_gradient.float(), "sum", lengths=counts, unsafe=True)
        return grad.to(expanded_gradient.dtype), None, None


def load_models(weights, initial=None):
    landlord = load_js_ckpt(weights / "v4-2-ckpt.json")["models"]
    farmers = load_js_ckpt(weights / "v4-4-ckpt.json")["models"]
    source = (landlord[NAMES[0]], farmers[NAMES[1]], farmers[NAMES[2]])
    restore = load_js_ckpt(initial)["models"] if initial else {}
    frozen, policies, values = [], [], []
    for name, champion in zip(NAMES, source):
        reference, policy, value = Policy().cuda(), Policy().cuda(), Value().cuda()
        set_params(reference, net_from_js(champion)[0])
        p, v = net_from_js(restore.get(name, champion))
        set_params(policy, p)
        set_params(value, v)
        frozen.append(reference.requires_grad_(False))
        policies.append(policy)
        values.append(value)
    return frozen, policies, values


@torch.no_grad()
def pack_players(frozen, policies):
    parameters = torch.stack([
        torch.cat([getattr(policy, name).flatten() for name in PLAY_PARAMETERS])
        for policy in (*frozen, *policies)
    ]).half()
    return F.pad(parameters, (0, -parameters.shape[-1] % 16))


@torch.no_grad()
def pack_bidder(bidder):
    return torch.cat([param.flatten() for param in bidder.parameters()])


def check_rollout(meta):
    if (meta[:, 2] < 0).any().item():
        raise RuntimeError("CUDA game failed to reach a legal terminal state")


def update_play(ext, meta, trace, counts, role, policy, value, optimizer, scaler, temp):
    rows = torch.nonzero(counts.flatten()).flatten()
    if not rows.numel():
        return
    lengths = counts.flatten().index_select(0, rows)
    offsets = F.pad(lengths.cumsum(0), (1, 0))
    total_candidates = int(offsets[-1])
    x, c, selected, target = ext.unpack(trace, meta, rows, offsets, total_candidates, GAMMA)
    candidate_rows = torch.repeat_interleave(
        torch.arange(len(rows), device="cuda"), lengths, output_size=total_candidates
    )
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        pre = torch.addmm(policy.b1, x, policy.W1s)
        h1 = torch.tanh(ExpandStates.apply(pre, lengths, candidate_rows) + c @ policy.W1c)
        h2 = torch.tanh(torch.addmm(policy.b2, h1, policy.W2))
        scores = h2 @ policy.W3 + policy.b3[0]
        prediction = value(x)
    scores, prediction = scores.float(), prediction.float()
    with torch.no_grad():
        gradient = ext.policy_gradient(
            scores.detach(), offsets.int(), selected, target - prediction.detach(), temp, 0.002
        )
    loss = 0.25 * F.mse_loss(prediction, target) + (scores * gradient).sum() / (len(rows) * temp)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_((*policy.parameters(), *value.parameters()), 1.0)
    scaler.step(optimizer)
    scaler.update()


def bid_payoff(meta):
    landlord, score, evaluated_seat = meta[:, 0], meta[:, 4], meta[:, 5]
    return torch.where(landlord == evaluated_seat, 2 * score, -score).float()


def update_bid(bidder, optimizer, meta, observations, actions):
    seats = meta[:, 5:6].long()
    x = observations.gather(1, seats[:, :, None].expand(-1, -1, observations.shape[-1])).squeeze(1)
    action = actions.gather(1, seats).squeeze(1)
    valid = action >= 0
    # A player skipped by an earlier 3-point bid has no decision to train.
    x = torch.where(valid[:, None], x, 0)
    target = bid_payoff(meta) / BID_SCALE
    prediction = bidder(x).gather(1, action.clamp_min(0).long()[:, None]).squeeze(1)
    loss = ((prediction - target).square() * valid).sum() / valid.sum().clamp_min(1)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(bidder.parameters(), 1.0)
    optimizer.step()


def paired_stats(candidate, reference):
    difference = candidate.float() - reference.float()
    mean = float(difference.mean())
    error = float(difference.std(unbiased=False)) / math.sqrt(len(difference))
    return {"candidate": float(candidate.float().mean()), "reference": float(reference.float().mean()),
            "delta": mean, "ci95": [mean - 1.96 * error, mean + 1.96 * error],
            "n": len(difference)}


@torch.no_grad()
def evaluate(ext, frozen, policies, bidder, games, seed, batch, *, play=True, bid=True):
    players = pack_players(frozen, policies)
    empty = torch.empty(0, device="cuda")
    bidder_params = pack_bidder(bidder)

    def match(role, bid_mode, deck_seed):
        chunks = []
        for first in range(0, games, batch):
            meta = ext.rollout(players, bidder_params, deck_seed, first, min(games - first, batch),
                               role, bid_mode, 0., 0., False, False, empty, False)[0]
            chunks.append(meta)
        meta = torch.cat(chunks)
        check_rollout(meta)
        return meta

    reference = match(-1, 0, seed)
    evaluated = {}
    if play:
        playable = reference[:, 0] >= 0
        for role, name in enumerate(NAMES):
            candidate = match(role, 0, seed)
            if not torch.equal(candidate[:, 0], reference[:, 0]):
                raise RuntimeError("Paired play evaluation did not use identical auctions")
            actual = (candidate[playable, 1] == 0) == (role == 0)
            baseline = (reference[playable, 1] == 0) == (role == 0)
            evaluated[name] = paired_stats(actual, baseline)
        evaluated["deals"] = games
        evaluated["redeal_rate"] = float((~playable).float().mean())
    if bid:
        # Use disjoint deals for play and bidding validation.
        bid_seed = seed ^ 0x13579BDF
        baseline = match(-1, 0, bid_seed)
        candidate = match(-1, 1, bid_seed)
        stats = paired_stats(bid_payoff(candidate), bid_payoff(baseline))
        stats.update(redeal_rate=float((candidate[:, 0] < 0).float().mean()),
                     reference_redeal_rate=float((baseline[:, 0] < 0).float().mean()),
                     landlord_rate=float((candidate[:, 0] == candidate[:, 5]).float().mean()))
        evaluated["bid"] = stats
    return evaluated


def atomic_save(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    write(temp)
    os.replace(temp, path)


def export_json(path, policies, values, bidder, progress, stats):
    models = {name: js_from_torch(dict(p.named_parameters()), dict(v.named_parameters()))
              for name, p, v in zip(NAMES, policies, values)}
    pack = {
        "phase": "exploiter", "games": progress["play"], "models": models,
        "bidder": {"features": 24, "hidden": 32, "actions": [0, 1, 2, 3],
                   "model": {name: p.detach().cpu().tolist() for name, p in bidder.named_parameters()}},
        "fullCuda": {"rules": "classic-distinct-single-attachments", "progress": progress, "metrics": stats},
    }

    def write(temp):
        with temp.open("w") as handle:
            json.dump(pack, handle, allow_nan=False, separators=(",", ":"))

    atomic_save(path, write)


def capture(modules):
    return [{key: value.detach().clone() for key, value in module.state_dict().items()} for module in modules]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--init", type=Path, help="Optional JS-format starting play weights")
    parser.add_argument("--resume", type=Path, help="Restore exact full CUDA model and optimizer state")
    parser.add_argument("--out", type=Path, default=Path("full-gpu.json"))
    parser.add_argument("--phase", choices=("both", "play", "bid"), default="both")
    parser.add_argument("--seed", type=int, default=570011)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--games", type=int, default=200_000, help="Total training deals across both phases")
    parser.add_argument("--eval-every", type=int, default=40_000)
    parser.add_argument("--eval-games", type=int, default=8192)
    parser.add_argument("--test-games", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.30)
    parser.add_argument("--play-lr", type=float, default=0.00005)
    parser.add_argument("--bid-lr", type=float, default=0.0015)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--skip-eval", action="store_true", help="Benchmark only")
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    if not (0 < args.batch <= 8192 and min(args.games, args.eval_every, args.eval_games, args.test_games) > 0
            and args.temperature > 0 and args.play_lr > 0 and args.bid_lr > 0 and args.seed >= 0):
        parser.error("Expected positive sizes and learning settings, a nonnegative seed and batch <= 8192")
    if args.resume and args.init:
        parser.error("Choose either --init or --resume")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    ext = build_full_extension()
    frozen, policies, values = load_models(args.weights, args.init)
    bidder = Bidder().cuda()
    opts = [torch.optim.Adam(
        [{"params": p.parameters(), "lr": args.play_lr}, {"params": v.parameters(), "lr": 3 * args.play_lr}],
        fused=True,
    ) for p, v in zip(policies, values)]
    bid_opt = torch.optim.AdamW(bidder.parameters(), lr=args.bid_lr, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.)
    modules = [*policies, *values, bidder]
    progress = {"play": 0, "bid": 0, "batches": 0}
    best = capture(modules)
    keys = (*NAMES, "bid")
    best_scores = dict.fromkeys(keys, -math.inf)
    if args.resume:
        saved = torch.load(args.resume, map_location="cuda", weights_only=True)
        if saved["seed"] != args.seed or saved["phase"] != args.phase:
            parser.error("Exact resume requires the original seed and phase")
        for module, state in zip(modules, saved["models"]):
            module.load_state_dict(state)
        for optimizer, state in zip((*opts, bid_opt), saved["optimizers"]):
            optimizer.load_state_dict(state)
        scaler.load_state_dict(saved["scaler"])
        progress, best, best_scores = saved["progress"], saved["best"], saved["best_scores"]
    use_play = args.phase != "bid"
    use_bid = args.phase != "play"
    empty = torch.empty(0, device="cuda")
    cpu_started = time.monotonic()
    training_seconds = 0.0
    seen_at_start = progress["play"] + progress["bid"]
    trained_at_start = seen_at_start
    next_eval = (seen_at_start // args.eval_every + 1) * args.eval_every
    print(f"start device={torch.cuda.get_device_name()} phase={args.phase} batch={args.batch} resumed={seen_at_start}", flush=True)

    def save_state():
        state = {"models": capture(modules), "optimizers": [o.state_dict() for o in (*opts, bid_opt)],
                 "scaler": scaler.state_dict(), "progress": progress, "best": best,
                 "best_scores": best_scores, "seed": args.seed, "phase": args.phase}
        atomic_save(args.out.with_suffix(".pt"), lambda path: torch.save(state, path))

    def validate(seed, games):
        return evaluate(ext, frozen, policies, bidder, games, seed, args.batch, play=use_play, bid=use_bid)

    def select_best():
        results = validate(DEV_SEED, args.eval_games)
        print("[dev]", json.dumps({"progress": progress, **results}), flush=True)
        states = capture(modules)
        for index, key in enumerate(keys):
            if key not in results or results[key]["delta"] <= best_scores[key]:
                continue
            best_scores[key] = results[key]["delta"]
            if key == "bid":
                best[-1] = states[-1]
            else:
                best[index] = states[index]
                best[index + 3] = states[index + 3]

    if not args.skip_eval and not args.resume:
        select_best()
    while args.continuous or seen_at_start < args.games:
        batch_id = progress["batches"]
        bid_batch = use_bid and (not use_play or batch_id % 5 == 4)
        # Four batches of play followed by a bidding batch in combined mode.
        role = -1 if bid_batch else ((batch_id - batch_id // 5) if use_bid else batch_id) % 3
        size = args.batch if args.continuous else min(args.batch, args.games - seen_at_start)
        if not args.skip_eval:
            size = min(size, next_eval - seen_at_start)
        batch_start = time.monotonic()
        players = pack_players(frozen, frozen if bid_batch else policies)
        meta, trace, counts, bids, actions, _ = ext.rollout(
            players, empty, args.seed, seen_at_start, size, role, 3 if bid_batch else 0,
            args.temperature, 0., not bid_batch, bid_batch, empty, False,
        )
        check_rollout(meta)
        if bid_batch:
            update_bid(bidder, bid_opt, meta, bids, actions)
            progress["bid"] += size
        else:
            update_play(ext, meta, trace, counts, role, policies[role], values[role],
                        opts[role], scaler, args.temperature)
            progress["play"] += size
        torch.cuda.synchronize()
        duration = time.monotonic() - batch_start
        training_seconds += duration
        seen_at_start += size
        progress["batches"] += 1
        if batch_id < 3 or batch_id % 10 == 9:
            print(f"deals={seen_at_start} play={progress['play']} bid={progress['bid']} "
                  f"batch_seconds={duration:.3f} deals_per_second="
                  f"{(seen_at_start-trained_at_start)/training_seconds:.1f}", flush=True)
        if not args.skip_eval and seen_at_start == next_eval:
            select_best()
            save_state()
            next_eval += args.eval_every
        if args.max_seconds and time.monotonic() - cpu_started >= args.max_seconds:
            break
    if args.skip_eval:
        return
    select_best()
    save_state()
    for module, state in zip(modules, best):
        module.load_state_dict(state)
    results = validate(TEST_SEED, args.test_games)
    print("[holdout]", json.dumps({"progress": progress, **results}), flush=True)
    export_json(args.out, policies, values, bidder, progress, results)


if __name__ == "__main__":
    main()
