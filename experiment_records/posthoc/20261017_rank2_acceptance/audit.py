"""Read-only checkpoint/visual audit; run from V5 on a SLURM GPU with PYTHONPATH=. ."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.adaptation_visuals import _fixed_style_pages
from src.data import enumerate_int_triplets
from src.v3_wrapper import FrozenV3, load_yaml


@torch.no_grad()
def audit(run):
    config = load_yaml(run / "config.yaml")
    v3 = FrozenV3(config["v3_root"], config["v3_config"], config["v3_checkpoint"],
                  torch.device("cuda"), trainable=False, freeze_codebook=True)
    initial = {k: v.cpu().clone() for k, v in v3.model.state_dict().items()}
    teacher = torch.load(config["source_plus_checkpoint"], map_location="cpu")
    images, labels, styles, paths = _fixed_style_pages(
        config["ood_val_dir"], content_symbols=config["content_symbols"],
        fragment_len=config["fragment_len"], max_styles=8)
    images = images.cuda()
    triplets = torch.tensor(enumerate_int_triplets(0, 15), device="cuda")
    positions = torch.argsort(labels.cuda(), dim=1)[:, triplets]
    pages = torch.arange(len(styles), device="cuda")[:, None, None]
    result = {"run": run.name, "page_paths": paths, "styles": styles,
              "note": "128 fixed visualization fragments; not a full validation estimate. Oracle content is a label-using diagnostic only.",
              "states": {}}
    for tag, filename, mapfile in [
        ("initial", None, "source_code_to_letter_mapping_initial.json"),
        ("best", "best_1.pt", "source_code_to_letter_mapping_best_1.json"),
        ("final", "latest.pt", "source_code_to_letter_mapping_current.json"),
    ]:
        if filename:
            checkpoint = torch.load(run / filename, map_location="cpu")
            v3.model.load_state_dict(checkpoint["v3_model"])
            assert all(torch.equal(v, initial[k]) for k, v in checkpoint["v3_model"].items() if k.startswith("vq."))
            assert all(torch.equal(v, teacher["addition_model"][k]) for k, v in checkpoint["addition_model"].items())
            step = checkpoint["step"]
        else:
            step = 0
        v3.model.eval()
        _, style, content, indices, _ = v3.encode_and_quantize(images, freeze_codebook=True)
        mapping = json.loads((run / mapfile).read_text())
        atom_lut = torch.tensor([mapping["label_to_code"][str(i)] for i in range(16)], device="cuda")
        oracle_content = v3.model.vq.codebook[atom_lut[labels.cuda()]]
        recon = v3.reconstruct(content, style)
        oracle = v3.reconstruct(oracle_content, style)
        # All 136 pairs, three-fragment style mean versus the exact page mean.
        tri_content = content[pages, positions].reshape(-1, 3, content.size(-1))
        tri_style = style[pages, positions].reshape(-1, 3, style.size(-1))
        tri_images = images[pages, positions].reshape(-1, 3, *images.shape[2:])
        tri_recon = v3.reconstruct(tri_content, tri_style)
        page_mean_style = style.mean(1, keepdim=True).expand_as(style)
        pooled = page_mean_style[pages, positions].reshape_as(tri_style)
        page_recon = v3.reconstruct(tri_content, pooled)
        code_labels = torch.tensor([mapping["code_to_label"][str(i)] for i in range(16)], device="cuda")
        stats = {"step": step, "decoder_style_mode": v3.model.active_decoder_style_mode,
                 "grid_mse": F.mse_loss(recon, images).item(),
                 "oracle_content_grid_mse": F.mse_loss(oracle, images).item(),
                 "triplet_mean_recon_mse": F.mse_loss(tri_recon, tri_images).item(),
                 "page_mean_same_triplets_mse": F.mse_loss(page_recon, tri_images).item(),
                 "pooling_output_mse": F.mse_loss(tri_recon, page_recon).item(),
                 "per_style": {}}
        for i, name in enumerate(styles):
            stats["per_style"][name] = {
                "grid_code_accuracy": (code_labels[indices[i]] == labels[i].cuda()).float().mean().item(),
                "recon_mse": F.mse_loss(recon[i], images[i]).item(),
                "oracle_content_recon_mse": F.mse_loss(oracle[i], images[i]).item(),
            }
        result["states"][tag] = stats
        print(run.name, tag, {k: v for k, v in stats.items() if k != "per_style"}, flush=True)
        del tri_recon, page_recon
    return result


if __name__ == "__main__":
    runs = [p for p in sorted(Path("runs").glob("20261010-1014__hex_rank2_codeRecon_adapt*")) if p.is_dir()]
    output = [audit(run) for run in runs]
    Path(__file__).with_suffix(".json").write_text(json.dumps(output, indent=2))
