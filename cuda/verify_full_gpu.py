#!/usr/bin/env python3
"""Replay CUDA games and cross-check scoring, legal moves and gradient updates on T4."""
import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from train_full_gpu import (
    Bidder, DEFAULT_WEIGHTS, GAMMA, build_full_extension, check_rollout, load_models,
    pack_bidder, pack_players, update_bid, update_play,
)

PASS, SINGLE, PAIR, TRIPLE, TRIPLE1, TRIPLE2, STRAIGHT, PAIRST, PLANE, PLANE1, PLANE2, FOUR2, FOUR22, BOMB, ROCKET = range(15)


def decode(code):
    cards = {r: (code >> (3 * (r - 3))) & 7 for r in range(3, 18)}
    return (code >> 45) & 15, (code >> 49) & 31, (code >> 54) & 15, (code >> 58) & 31, {
        r: n for r, n in cards.items() if n
    }


def verify_shape(action):
    kind, high, span, size, cards = action
    assert sum(cards.values()) == size
    if kind == PASS:
        assert not cards and span == 0
        return
    if kind == ROCKET:
        assert cards == {16: 1, 17: 1}
        return
    if kind in (SINGLE, PAIR, TRIPLE, BOMB):
        assert span == 1 and cards == {high: {SINGLE: 1, PAIR: 2, TRIPLE: 3, BOMB: 4}[kind]}
        return
    if kind == STRAIGHT or kind == PAIRST or PLANE <= kind <= PLANE2:
        body = set(range(high - span + 1, high + 1))
        copies = 1 if kind == STRAIGHT else 2 if kind == PAIRST else 3
        assert high <= 14 and span >= {1: 5, 2: 3, 3: 2}[copies]
        assert all(cards.get(r) == copies for r in body)
        wings = {r: n for r, n in cards.items() if r not in body}
        if kind in (PLANE1, PLANE2):
            assert len(wings) == span and set(wings.values()) == {kind - PLANE}
        else:
            assert not wings
        return
    copies = 3 if kind in (TRIPLE1, TRIPLE2) else 4
    wings = {r: n for r, n in cards.items() if r != high}
    assert span == 1 and cards[high] == copies and len(wings) == copies - 2
    assert set(wings.values()) == {1 if kind in (TRIPLE1, FOUR2) else 2}


def replay(deck, metadata, actions, codes):
    landlord, winner, bid, turns, points, _, _, _, opening = metadata
    best, expected_landlord = 0, -1
    stopped = False
    for index in range(3):
        seat = (opening + index) % 3
        action = actions[seat]
        if stopped:
            assert action == -1
        elif action:
            assert best < action <= 3
            best, expected_landlord = action, seat
            stopped = action == 3
    assert (expected_landlord, best) == (landlord, bid)
    if landlord == -1:
        assert winner == -1 and turns == points == 0
        return
    physical_hands = [Counter(deck[i:51:3]) for i in range(3)]
    physical_hands[landlord].update(deck[51:])
    hands = [physical_hands[(landlord + role) % 3] for role in range(3)]
    turn, last, leader, passes, bombs, plays = 0, None, None, 0, 0, [0, 0, 0]
    for index, code in enumerate(codes[:turns]):
        move = decode(code)
        verify_shape(move)
        kind, rank, _, size, cards = move
        if kind == PASS:
            assert last is not None
            passes += 1
            if passes == 2:
                turn, last, passes = leader, None, 0
                continue
        else:
            if last is not None:
                t, r, _, n, _ = last
                assert t != ROCKET and (kind == ROCKET or (kind == BOMB and t != BOMB)
                                        or (kind == t and size == n and rank > r))
            last, leader, passes = move, turn, 0
            assert all(hands[turn][rank] >= count for rank, count in cards.items())
            hands[turn].subtract(cards)
            plays[turn] += 1
            bombs += kind in (BOMB, ROCKET)
            if hands[turn].total() == 0:
                assert index + 1 == turns and turn == winner
                spring = plays[1] + plays[2] == 0 if winner == 0 else plays[0] == 1
                assert points == (1 if winner == 0 else -1) * bid * (2 ** (bombs + spring))
                return
        turn = (turn + 1) % 3
    raise AssertionError("Nonterminal replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    torch.manual_seed(715)
    ext = build_full_extension()
    defaults, policies, values = load_models(args.weights)
    pack = pack_players(defaults, defaults)
    empty = torch.empty(0, device="cuda")
    deck = torch.tensor([r for r in range(3, 18) for _ in range(4 if r < 16 else 1)],
                        dtype=torch.uint8, device="cuda")
    size = 512
    decks = deck[torch.rand((size, 54), device="cuda").argsort(dim=1)]
    meta, trace, counts, bids, actions, logs = ext.rollout(
        pack, empty, 11, 0, size, 0, 0, 0., 0., True, True, decks, True,
    )
    check_rollout(meta)
    for deal, info, acts, codes in zip(decks.tolist(), meta.tolist(), actions.tolist(), logs.tolist()):
        replay(deal, info, acts, codes)
    print(f"Replayed {size} deals; voids={(meta[:, 0] < 0).sum().item()}", flush=True)

    rows = torch.nonzero(counts.flatten()).flatten()
    lengths = counts.flatten()[rows]
    offsets = F.pad(lengths.cumsum(0), (1, 0))
    x, c, choices, target = ext.unpack(trace, meta, rows, offsets, int(offsets[-1]), GAMMA)
    owners = torch.repeat_interleave(torch.arange(len(rows), device="cuda"), lengths)
    reference = defaults[0].forward_packed(x, c, owners)
    selected = reference[offsets[:-1] + choices]
    best = torch.segment_reduce(reference, "max", lengths=lengths)
    max_regret = float((best - selected).max())
    assert max_regret < 0.02, max_regret
    print(f"Tensor Core greedy inference versus FP32: max regret {max_regret:.5f}", flush=True)
    assert (torch.abs(target) <= 1).all() and torch.isfinite(x).all() and torch.isfinite(c).all()

    optimizer = torch.optim.Adam([*policies[0].parameters(), *values[0].parameters()], lr=0.0001, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.)
    before = pack_players(defaults, policies)
    update_play(ext, meta, trace, counts, 0, policies[0], values[0], optimizer, scaler, 0.3)
    assert not torch.equal(before, pack_players(defaults, policies))
    assert all(torch.isfinite(p).all() for p in policies[0].parameters())
    print("Play gradient updated CUDA weights", flush=True)

    bidder = Bidder().cuda()
    bid_optim = torch.optim.AdamW(bidder.parameters(), lr=0.001, fused=True)
    before_bid = pack_bidder(bidder)
    meta, _, _, bids, actions, logs = ext.rollout(
        pack, empty, 42, 0, size, -1, 3, 0., 0., False, True, decks, True,
    )
    check_rollout(meta)
    for deal, info, acts, codes in zip(decks.tolist(), meta.tolist(), actions.tolist(), logs.tolist()):
        replay(deal, info, acts, codes)
    update_bid(bidder, bid_optim, meta, bids, actions)
    assert not torch.equal(before_bid, pack_bidder(bidder))
    assert torch.isfinite(pack_bidder(bidder)).all()
    print("Bidding legality, settlement and CUDA Q update passed", flush=True)


if __name__ == "__main__":
    main()
