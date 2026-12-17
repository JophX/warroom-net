"""Probe template embeddings for functional usage structure (Task G3).

    python -m bot.probe_similarity --model C:\\WarRoomBot\\models\\v4_cloud\\v4_a100\\best.pt

Reports:
1. Cosine similarity of key tactical pairs:
   - Rocket Buggy vs Humvee (fast hit-and-run raiders)
   - Crusader vs Scorpion (main battle tanks)
   - Overlord vs Humvee (disparate heavy siege vs fast light)
2. Top nearest playable neighbours for key units.
3. Embedding drift from initialization (|w| norm) vs empirical frequency in replays.
4. Baseline control using an untrained random embedding table.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

VOCAB_PATH = r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json"
DATA_DIR = r"C:\WarRoomBot\data\all_maps_v4"

TARGET_UNITS = [
    ("Humvee", "AmericaVehicleHumvee"),
    ("Rocket Buggy", "GLAVehicleRocketBuggy"),
    ("Crusader", "AmericaTankCrusader"),
    ("Scorpion", "GLATankScorpion"),
    ("Overlord", "ChinaTankOverlord"),
    ("Dozer", "AmericaVehicleDozer"),
    ("Worker", "GLAInfantryWorker"),
]


def load_vocab():
    tmpls = json.load(open(VOCAB_PATH, encoding="utf-8"))
    name_to_idx = {item[0]: i for i, item in enumerate(tmpls)}
    idx_to_name = {i: item[0] for i, item in enumerate(tmpls)}
    return name_to_idx, idx_to_name


def count_frequencies(files, n_tmpl: int, max_files: int = 300) -> np.ndarray:
    counts = np.zeros(n_tmpl + 1, dtype=np.int64)
    for p in files[:max_files]:
        try:
            d = np.load(p)
            if "ent" in d and "tmpl" in d:
                # count from template orders
                tm = d["tmpl"]
                valid = tm[(tm >= 0) & (tm < n_tmpl)]
                np.add.at(counts, valid, 1)
        except Exception:
            pass
    return counts


def analyze_embeddings(emb_weight: torch.Tensor, name_to_idx: dict, idx_to_name: dict, counts: np.ndarray, title: str):
    print(f"\n=======================================================")
    print(f" {title}")
    print(f"=======================================================")
    
    # Normalize embeddings for cosine similarity
    norm_emb = F.normalize(emb_weight[:len(name_to_idx)], p=2, dim=1)
    
    def get_vec(name):
        idx = name_to_idx.get(name)
        return norm_emb[idx] if idx is not None else None

    # 1. Key tactical pair similarities
    print("\n--- 1. Pairwise Cosine Similarities ---")
    pairs = [
        ("Humvee", "AmericaVehicleHumvee", "Rocket Buggy", "GLAVehicleRocketBuggy", "Cross-faction light raiders"),
        ("Crusader", "AmericaTankCrusader", "Scorpion", "GLATankScorpion", "Cross-faction main battle tanks"),
        ("Dozer", "AmericaVehicleDozer", "Worker", "GLAInfantryWorker", "Cross-faction builders"),
        ("Humvee", "AmericaVehicleHumvee", "Overlord", "ChinaTankOverlord", "Disparate roles (light vs super-heavy)"),
    ]
    for u1_label, u1_name, u2_label, u2_name, note in pairs:
        v1, v2 = get_vec(u1_name), get_vec(u2_name)
        if v1 is not None and v2 is not None:
            sim = float(torch.dot(v1, v2))
            print(f"  {u1_label:14s} ~ {u2_label:14s} : {sim:+.4f}   ({note})")
            
    # 2. Nearest playable neighbours
    print("\n--- 2. Top 5 Nearest Neighbours for Key Units ---")
    # Filter to playable units/buildings (exclude debrishulks, rocks, trees, sound markers)
    def is_playable(name):
        low = name.lower()
        if any(x in low for x in ["debris", "hulk", "dead", "rubble", "barrel", "crate", "sound", "tree", "rock", "shroud", "block"]):
            return False
        return any(x in low for x in ["america", "china", "gla", "airf", "tank", "infa", "nuke", "chem", "demo", "slth", "lazr", "supw"])

    for label, name in TARGET_UNITS[:5]:
        v = get_vec(name)
        idx = name_to_idx.get(name)
        if v is None: continue
        sims = torch.mv(norm_emb, v)
        top_k = torch.topk(sims, 30)
        
        playable_neighbors = []
        for s, i in zip(top_k.values.tolist(), top_k.indices.tolist()):
            if i == idx: continue
            n = idx_to_name.get(i, "")
            if is_playable(n):
                playable_neighbors.append((n, s, counts[i]))
            if len(playable_neighbors) == 5:
                break
                
        print(f"\n  [{label}] ({name}):")
        for rank, (nbr_name, nbr_sim, nbr_cnt) in enumerate(playable_neighbors, 1):
            print(f"    {rank}. {nbr_name:30s} (sim: {nbr_sim:+.3f}, dataset freq: {nbr_cnt})")

    # 3. Frequency vs Embedding Norm Drift
    norms = torch.norm(emb_weight[:len(name_to_idx)], p=2, dim=1).numpy()
    target_indices = [name_to_idx[n] for _, n in TARGET_UNITS if n in name_to_idx]
    
    print("\n--- 3. Frequency vs L2 Norm of Key Units ---")
    for label, name in TARGET_UNITS:
        idx = name_to_idx.get(name)
        if idx is not None:
            print(f"  {label:14s} | idx: {idx:4d} | freq: {counts[idx]:6d} | L2 norm: {norms[idx]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"C:\WarRoomBot\models\v4_cloud\v4_a100\best.pt")
    ap.add_argument("--files", type=int, default=200)
    args = ap.parse_args()

    name_to_idx, idx_to_name = load_vocab()
    n_tmpl = len(name_to_idx)
    
    print(f"Counting template occurrences across {args.files} files...")
    dataset_files = glob.glob(os.path.join(DATA_DIR, "*.npz"))
    counts = count_frequencies(dataset_files, n_tmpl, max_files=args.files)
    
    # 1. Trained Model Probe
    print(f"Loading trained checkpoint from {args.model}...")
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    state = ck["state"]
    trained_emb = state.get("tmpl_emb.weight")
    if trained_emb is None:
        print("tmpl_emb.weight not found in state dict!")
        return
        
    analyze_embeddings(trained_emb, name_to_idx, idx_to_name, counts, f"TRAINED MODEL: {os.path.basename(args.model)}")

    # 2. Random Control Baseline
    torch.manual_seed(42)
    random_emb = torch.randn_like(trained_emb)
    analyze_embeddings(random_emb, name_to_idx, idx_to_name, counts, "RANDOM UNTRAINED CONTROL (Baseline)")


if __name__ == "__main__":
    main()
