"""Cached-image control: replace metric input vectors with one-hot VQ IDs."""
import argparse
import json
from copy import deepcopy

import torch
import torch.nn.functional as F

from src.data import make_triplet_loader
from src.plus_model import ContentPlusNet, arithmetic_codebook
from src.train import build_addition_model, encode_fixed_codes, resolve_path, resolve_v3_checkpoint
from src.v3_wrapper import FrozenV3, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    run_dir = resolve_path(args.run_dir)
    state = torch.load(run_dir / "best_1.pt", map_location="cpu")
    config = state["config"]
    source_config, source_checkpoint = resolve_v3_checkpoint(config["v3_config"], config["v3_checkpoint"])
    v3 = FrozenV3(resolve_path(config["v3_root"]), source_config, source_checkpoint,
                  device=torch.device("cuda"), trainable=False, freeze_codebook=True)
    model, _, _ = build_addition_model(config, v3, v3.device)
    model.load_state_dict(state["addition_model"])
    model.eval()
    triplets = json.loads((run_dir / "split.json").read_text())["train"]
    loader = make_triplet_loader(
        triplets=triplets, letter_dir=resolve_path(config["letter_train_dir"]),
        number_to_letter=dict(enumerate(config["content_symbols"])), batch_size=128,
        fragment_len=32, deterministic=True, sample_seed=1401, shuffle=False,
        num_workers=0, content_symbols=config["content_symbols"],
    )
    with torch.no_grad():
        data = encode_fixed_codes(v3, loader)
        book = arithmetic_codebook(v3).detach()
        indices = data["target_indices"].to(v3.device)
        inputs = F.one_hot(indices, num_classes=16).float()
        targets = book[indices[:, 2]]
        source = v3.model.vq.codebook.detach()
        singular_values = torch.linalg.svdvals(source - source.mean(0))
        _, projected_sv, v = torch.linalg.svd(book - book.mean(0), full_matrices=False)
        first_coordinate = (book - book.mean(0)) @ v[0]
        mapping = json.loads((run_dir / "v3_codebook_mapping_best_1.json").read_text())
        pc1_order = [mapping["code_to_symbol"][str(k)] for k in first_coordinate.argsort().tolist()]
    torch.manual_seed(7101)
    initial = deepcopy(ContentPlusNet(16, 512, 2, output_dim=8).state_dict())
    results = {
        "kind": "engineering input-conditioning control; encoder VQ IDs, never image labels, are one-hot inputs",
        "source_centered_singular_values": singular_values.tolist(),
        "source_first_pc_variance_fraction": float(singular_values[0].square() / singular_values.square().sum()),
        "projected_first_pc_variance_fraction": float(projected_sv[0].square() / projected_sv.square().sum()),
        "projected_pc1_symbol_order": pc1_order,
        "cached_triplet_count": len(indices),
        "probes": {},
    }
    for mode in ("raw_onehot", "ste_onehot"):
        net = ContentPlusNet(16, 512, 2, output_dim=8).to(v3.device)
        net.load_state_dict(initial)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.)
        history = []
        first_perfect = None
        for step in range(1, args.steps + 1):
            raw = net(inputs[:, 0], inputs[:, 1])
            nearest = (raw[:, None] - book).square().sum(-1).argmin(-1)
            hard = book[nearest]
            prediction = raw if mode == "raw_onehot" else raw + (hard - raw).detach()
            loss = F.mse_loss(prediction, targets) + .1 * F.mse_loss(raw, hard.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 250 == 0 or step == args.steps:
                with torch.no_grad():
                    raw_eval = net(inputs[:, 0], inputs[:, 1])
                    predicted = (raw_eval[:, None] - book).square().sum(-1).argmin(-1)
                    acc = float((predicted == indices[:, 2]).float().mean())
                    history.append({"step": step, "accuracy": acc})
                    if acc == 1. and first_perfect is None:
                        first_perfect = step
        results["probes"][mode] = {"first_perfect_checked_step": first_perfect, "history": history}
        print(json.dumps({mode: results["probes"][mode]}, indent=2), flush=True)
    output = run_dir / "optimization_diagnostic"
    output.mkdir(exist_ok=True)
    save_json(results, output / "input_geometry_control.json")


if __name__ == "__main__":
    main()
