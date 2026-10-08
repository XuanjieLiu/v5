"""Compute-node audit and cached-image optimization probes; not formal runs."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy

import torch
import torch.nn.functional as F

from src.data import make_triplet_loader
from src.eval import label_majority_codes_from_mapping
from src.plus_model import ContentPlusNet, FixedRandomCodebookProjector, arithmetic_codebook
from src.train import build_addition_model, encode_fixed_codes, resolve_path, resolve_v3_checkpoint
from src.v3_diagnostics import compute_v3_content_diagnostics
from src.v3_wrapper import FrozenV3, save_json


def accuracy(raw, codebook, target):
    indices = (raw[:, None] - codebook).square().sum(-1).argmin(-1)
    return float((indices == target).float().mean())


def run_probe(v3, data, initial, mode, steps):
    net = ContentPlusNet(8, 512, 2).to(v3.device)
    net.load_state_dict(initial)
    codebook = arithmetic_codebook(v3).detach()
    x = data["content_vq"].to(v3.device)
    target = data["target_indices"][:, 2].to(v3.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.)
    generator = torch.Generator().manual_seed(91)
    history = []
    first_perfect = None
    for step in range(1, steps + 1):
        if "tail" in mode:
            if step % 2:
                permutation = torch.randperm(len(x), generator=generator).to(v3.device)
                batch_indices = permutation[:128]
            else:
                batch_indices = permutation[128:]
            batch = x[batch_indices]
        else:
            batch = x
        raw = net(batch[:, 0], batch[:, 1])
        hard = codebook[(raw[:, None] - codebook).square().sum(-1).argmin(-1)]
        quantized = raw + (hard - raw).detach()
        pred = raw if mode.startswith("raw") else quantized
        loss = F.mse_loss(pred, batch[:, 2])
        if mode != "ste_full_no_commit":
            loss = loss + .1 * F.mse_loss(raw, hard.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == steps:
            with torch.no_grad():
                all_raw = net(x[:, 0], x[:, 1])
                acc = accuracy(all_raw, codebook, target)
                history.append({"step": step, "accuracy": acc,
                                "raw_mse": float(F.mse_loss(all_raw, x[:, 2]))})
                if acc == 1. and first_perfect is None:
                    first_perfect = step
    return {"history": history, "first_perfect_checked_step": first_perfect,
            "max_checked_accuracy": max(row["accuracy"] for row in history)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--probe-steps", type=int, default=5000)
    parser.add_argument("--diag-pages", type=int, default=10000)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Use a SLURM GPU allocation."
    torch.set_num_threads(4)
    run_dir = resolve_path(args.run_dir)
    output = run_dir / "optimization_diagnostic"
    output.mkdir(exist_ok=True)
    checkpoint = torch.load(run_dir / "best_1.pt", map_location="cpu")
    final = torch.load(run_dir / "latest.pt", map_location="cpu")
    config = checkpoint["config"]
    source_config, source_checkpoint = resolve_v3_checkpoint(config["v3_config"], config["v3_checkpoint"])
    v3 = FrozenV3(resolve_path(config["v3_root"]), source_config, source_checkpoint,
                  device=torch.device("cuda"), trainable=False, freeze_codebook=True)
    model, _, _ = build_addition_model(config, v3, v3.device)
    model.load_state_dict(checkpoint["addition_model"], strict=True)
    model.eval()
    projection = model.projector
    initial_s = FixedRandomCodebookProjector(512, 8, config["random_projection_seed"]).matrix
    assert torch.equal(initial_s, projection.matrix.cpu())
    assert torch.equal(initial_s, final["addition_model"]["projector.matrix"])
    assert not any(p.requires_grad for p in v3.model.parameters())
    split = json.loads((run_dir / "split.json").read_text())
    source_mapping = json.loads((run_dir / "v3_codebook_mapping_best_1.json").read_text())
    label_to_code = label_majority_codes_from_mapping(source_mapping)
    loader = make_triplet_loader(
        triplets=split["train"], letter_dir=resolve_path(config["letter_train_dir"]),
        number_to_letter=dict(enumerate(config["content_symbols"])), batch_size=128,
        fragment_len=32, deterministic=True, sample_seed=1401, shuffle=False,
        num_workers=0, content_symbols=config["content_symbols"],
    )
    with torch.no_grad():
        batch = next(iter(loader))
        source_raw, _ = v3.encode_triplet(batch["images"])
        raw8 = source_raw @ projection.matrix
        codebook = arithmetic_codebook(v3)
        independent_ids = (raw8.unsqueeze(-2) - codebook).square().sum(-1).argmin(-1)
        _, _, actual_codes, actual_ids, _ = v3.encode_and_quantize(batch["images"])
        assert torch.equal(independent_ids, actual_ids)
        assert torch.allclose(codebook[actual_ids], actual_codes, atol=1e-6)
        data = encode_fixed_codes(v3, loader)
        symbols = config["content_symbols"]
        diagnostics = compute_v3_content_diagnostics(
            v3_wrapper=v3, letter_dir=resolve_path(config["letter_eval_dir"]),
            batch_size=128, fragment_len=32, max_pages=args.diag_pages,
            number_min=0, number_max=15, number_to_letter=dict(enumerate(symbols)),
            content_symbols=symbols,
        )
        diagnostics.pop("_assignment_indices")
        save_json(diagnostics, output / "projected_test_representation.json")
        x = data["content_vq"].to(v3.device)
        target_ids = data["target_indices"][:, 2].to(v3.device)
        expected = torch.tensor([[label_to_code[int(n)] for n in row]
                                 for row in data["numbers"].tolist()])
        label_code_match = float((expected == data["target_indices"]).float().mean())
        # Geometry of the 16 semantic atoms, not label values used as optimization targets.
        ordered = codebook[torch.tensor([label_to_code[i] for i in range(16)], device=v3.device)]
        distances = torch.pdist(ordered)
        sv = torch.linalg.svdvals(ordered - ordered.mean(0))
        geometry = {"pair_distance_min": float(distances.min()),
                    "pair_distance_median": float(distances.median()),
                    "pair_distance_max": float(distances.max()),
                    "centered_singular_values": sv.tolist(),
                    "code_norms": ordered.norm(dim=-1).tolist()}

    # Verify the actual nested STE has unit Jacobian, not 0 or a doubled gradient.
    raw = model.plus_net(x[:, 0], x[:, 1]).detach().requires_grad_(True)
    from src.plus_model import quantize_content_ste
    q, ids, commit = quantize_content_ste(v3, raw)
    objective = F.mse_loss(q, x[:, 2]) + .1 * commit
    gradient, = torch.autograd.grad(objective, raw)
    expected_gradient = 2 * ((q.detach() - x[:, 2]) + .1 * (raw.detach() - q.detach())) / raw.numel()
    torch.testing.assert_close(gradient, expected_gradient)
    with torch.no_grad():
        wrong = ids != target_ids
        pred_gradient = q - x[:, 2]
        commit_gradient = .1 * (raw - q)
        distances = (raw[:, None] - codebook).square().sum(-1)
        closest = distances.topk(2, dim=1, largest=False)
        gap = closest.values[:, 1] - closest.values[:, 0]
        audit = {
            "best_step": checkpoint["step"], "final_step": final["step"],
            "matrix_max_abs_drift": float((projection.matrix.cpu() - initial_s).abs().max()),
            "expected_vs_actual_gradient_max_error": float((gradient - expected_gradient).abs().max()),
            "batch_sizes_per_epoch": [len(batch["images"]) for batch in loader],
            "cached_image_count": len(x) * 3, "cached_image_majority_code_match": label_code_match,
            "best_cached_pair_accuracy": float((ids == target_ids).float().mean()),
            "prediction_quantization_gap_median": float(gap.median()),
            "wrong_pair_commit_to_pred_grad_norm_ratio": float(
                commit_gradient[wrong].norm() / pred_gradient[wrong].norm().clamp_min(1e-12)),
            "wrong_pair_commit_opposes_pred_fraction": float(
                ((pred_gradient[wrong] * commit_gradient[wrong]).sum(-1) < 0).float().mean()),
            "geometry": geometry,
            "projected_test_representation": diagnostics["summary"],
        }
    torch.manual_seed(7101)
    initial = deepcopy(ContentPlusNet(8, 512, 2).state_dict())
    probes = {}
    for mode in ("ste_tail", "ste_full", "raw_tail", "raw_full", "ste_full_no_commit"):
        probes[mode] = run_probe(v3, data, initial, mode, args.probe_steps)
        print(json.dumps({"probe": mode, **probes[mode]}, indent=2), flush=True)
        save_json({"kind": "engineering diagnostic; cached perceptual training images; not a formal run",
                   "audit": audit, "probes": probes}, output / "summary.json")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
