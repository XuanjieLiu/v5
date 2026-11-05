from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.content_expansion_eval import maps_from_counts, score, joint_health, confusion_for_plot, slot_usage
from src.finetune_content import resolve_config, validate_resume, restore_continuation
from src.pipelines.content_expansion import expanded_state, forward_domains
from src.pipelines.catalog import describe_pipeline
from src.v3_wrapper import load_yaml


ROOT = Path(__file__).resolve().parents[1]


def test_unmapped_bin_is_not_a_code_slot():
    matrix = np.zeros((22, 23), dtype=int)
    matrix[0, 0] = 10
    shown, labels = confusion_for_plot(matrix)
    assert shown.shape == (22, 22) and len(labels) == 22
    matrix[1, 22] = 3
    shown, labels = confusion_for_plot(matrix)
    assert shown.shape == (22, 23) and labels[-1] == "unmapped"


def test_joint_usage_includes_old_and_new_physical_slots():
    counts = np.eye(22, dtype=int) * 100
    counts[21, 21] = 0
    counts[21, 0] = 100
    usage = slot_usage(counts)
    assert usage["unused_indices"] == [21]
    assert usage["old_content"][0] == usage["new_content"][0] == 100
    old, new = counts.copy(), counts.copy()
    old[16:] = 0
    new[:16] = 0
    health = joint_health({"counts": old}, {"counts": new})
    assert health["unused_code_count"] == 1
    assert health["old_slot_active_codes"] == 16 and health["new_slot_active_codes"] == 5


@pytest.mark.parametrize("n_codes", [22, 32])
def test_old_tensors_preserved_and_new_ema_consistent(n_codes):
    source = {"encoder.weight": torch.randn(3, 3),
              "vq._codebook.embed": torch.randn(1, 16, 4),
              "vq._codebook.embed_avg": torch.randn(1, 16, 4),
              "vq._codebook.cluster_size": torch.full((1, 16), 32.),
              "vq._codebook.initted": torch.tensor(True)}
    template = {**source, "vq._codebook.embed": torch.zeros(1, n_codes, 4),
                "vq._codebook.embed_avg": torch.zeros(1, n_codes, 4),
                "vq._codebook.cluster_size": torch.zeros(1, n_codes)}
    centers = torch.randn(n_codes - 16, 4)
    state = expanded_state(source, template, centers)
    for key, value in source.items():
        assert torch.equal(value, state[key] if value.shape == state[key].shape else state[key][:, :16])
    assert torch.equal(state["vq._codebook.embed"][0, 16:], centers)
    assert torch.equal(state["vq._codebook.embed_avg"][0, 16:], centers * 32)
    assert torch.equal(template["vq._codebook.embed"], torch.zeros(1, n_codes, 4))


def test_overcomplete_metrics_do_not_penalize_pure_aliases():
    counts = np.zeros((22, 44), dtype=int)
    for label in range(22):
        counts[label, 2 * label:2 * label + 2] = 64
    mapping = maps_from_counts(counts)
    assert mapping["hungarian"] is None and mapping["overcomplete"]
    scores = score({"counts": counts, "per_style_counts": {}}, mapping)
    assert scores["code_purity"] == scores["majority_recognition"] == 1
    assert scores["oracle_one_to_one"] is scores["hungarian_accuracy"] is None
    old, new = counts.copy(), counts.copy()
    old[16:] = 0
    new[:16] = 0
    joint = joint_health({"counts": old}, {"counts": new}, mapping)
    assert joint["code_purity"] == joint["majority_recognition"] == 1
    assert joint["oracle_one_to_one"] is None
    assert len(slot_usage(counts)["total"]) == 44
    # Test-local purity must NOT silently replace held-out recognition.
    shifted = np.roll(counts, 1, axis=0)
    scores = score({"counts": shifted, "per_style_counts": {}}, mapping)
    assert scores["code_purity"] == 1 and scores["majority_recognition"] == 0


def test_k32_configs_are_matched_and_fresh():
    configs = [resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss{w}_s0_10k.yaml")) for w in (0, 1)]
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"run_name", "finetune_structure_loss_weight"}
    for config in configs:
        assert config["content_codebook_size"] == 32
        assert config["content_forward_mode"] == "mixed"
        assert not config.get("resume_checkpoint")
        assert config["max_steps"] == 10000
        with pytest.raises(ValueError, match="content_codebook_size"):
            resolve_config({**config, "content_codebook_size": 16})


def test_k32_replay_ablation_only_removes_old_training_stream():
    for weight in (0, 1):
        replay = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss{weight}_s0_10k.yaml"))
        no_replay = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k32_replay0_v3loss{weight}_s0_10k.yaml"))
        assert {key for key in replay if replay[key] != no_replay[key]} == {"run_name", "source_replay_enabled"}
        assert not no_replay["source_replay_enabled"]
        assert no_replay["expanded_checkpoint"] == replay["expanded_checkpoint"]
        assert no_replay["test_pages_per_style"] == 256


def test_k32_allcontent_ood_configs_keep_matched_optimization():
    configs = [resolve_config(load_yaml(ROOT / f"configs/hex_rank2_allcontent_ood_k32_mixed_replay1_v3loss{w}_s0_10k.yaml")) for w in (0, 1)]
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"run_name", "finetune_structure_loss_weight"}
    for weight, config in enumerate(configs):
        old = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k32_mixed_replay1_v3loss{weight}_s0_10k.yaml"))
        assert {k for k in config if config[k] != old[k]} == {
            "run_name", "old_data_root", "new_data_root", "expanded_checkpoint"}
        assert not config.get("resume_checkpoint")
        assert config["new_batch_size"] * 6 + config["old_batch_size"] * 16 == 768


def test_joint_matching_does_not_hide_old_new_code_sharing():
    counts = np.eye(22, dtype=int) * 100
    counts[16:, :] = 0
    for label in range(16, 22):
        counts[label, label - 16] = 100
    old, new = counts.copy(), counts.copy()
    old[16:] = 0
    new[:16] = 0
    mapping = maps_from_counts(counts)
    assert mapping["mlccr_new"] == 0
    assert joint_health({"counts": old}, {"counts": new})["oracle_one_to_one"] == 16 / 22
    new_score = score({"counts": new, "per_style_counts": {"black": new}}, mapping)
    assert new_score["oracle_one_to_one"] == 1
    assert new_score["accuracy"] == 0


def test_mapping_is_balanced_and_recomputed():
    counts = np.eye(22, dtype=int) * 128
    first = maps_from_counts(counts)
    counts[:, [0, 21]] = counts[:, [21, 0]]
    second = maps_from_counts(counts)
    assert first["code_to_label"][0] == 0 and second["code_to_label"][0] == 21
    assert second["mlccr_all"] == 1
    counts[0, 21] += 1
    with pytest.raises(ValueError, match="balanced"):
        maps_from_counts(counts)


def test_factorial_configs_differ_only_in_two_factors():
    configs = [resolve_config(load_yaml(ROOT / "configs" / f"hex_rank2_newcontent_k22_replay{r}_v3loss{s}_s0_10k.yaml"))
               for r in (0, 1) for s in (0, 1)]
    for config in configs:
        diff = {k for k in config if config[k] != configs[0][k]}
        assert diff <= {"run_name", "source_replay_enabled", "finetune_structure_loss_weight"}
        assert config["new_batch_size"] * 6 == config["old_batch_size"] * 16
        description = describe_pipeline(config, "finetune_content")
        assert len(description.streams) == 1 + config["source_replay_enabled"]
        assert description.losses[2].active == bool(config["finetune_structure_loss_weight"])


def test_generated_page_specs_balanced_disjoint():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from generate_hex_new_content import specs, COUNTS, S_LIST
        from collections import Counter
        entries = specs()
        assert len(entries) == 8 * (256 + 64 + 256)
        assert len({Path(e["path"]).name for e in entries}) == len(entries)
        assert all(set(e["text"]) == set("ABCDEF") and len(e["text"]) == 6 for e in entries)
        assert Counter((e["split"], e["style"]) for e in entries) == {
            (split, style): n for split, n in COUNTS.items() for style in S_LIST}
        assert specs() == entries
    finally:
        sys.path.pop(0)


def test_allcontent_ood_specs_balanced_disjoint_and_deterministic():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from generate_hex_allcontent_ood import old_specs, check_entries
        from generate_hex_new_content import specs, COUNTS
        from generate_hex_datasets import OOD_STYLES, S_LIST
        assert set(OOD_STYLES).isdisjoint(S_LIST)
        for alphabet, entries in (("0123456789abcdef", old_specs()),
                                  ("ABCDEF", specs(seed=20261103, styles=OOD_STYLES))):
            check_entries(entries, COUNTS, alphabet)
            assert len(entries) == 4608
        assert old_specs() == old_specs()
        assert specs(seed=20261103, styles=OOD_STYLES) == specs(seed=20261103, styles=OOD_STYLES)
        assert specs(seed=20261103, styles=OOD_STYLES) != specs(seed=20261104, styles=OOD_STYLES)
        with pytest.raises(ValueError, match="720"):
            specs(counts=dict(train=600, val=64, test=256), styles=OOD_STYLES)
        with pytest.raises(ValueError, match="distinct"):
            specs(styles=["pink", "pink"])
    finally:
        sys.path.pop(0)


class TinyPageModel(torch.nn.Module):
    active_decoder_style_mode = "fragment"
    quantizer_backend = "ema"

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 8))
        self.decoder = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.BatchNorm1d(4))
        self.vq = SimpleNamespace(project_in=torch.nn.Identity(), project_out=torch.nn.Identity())
        self.calls = 0

    def forward(self, images, freeze_codebook):
        assert freeze_codebook
        self.calls += 1
        emb = self.encoder(images.flatten(0, 1).flatten(1)).reshape(*images.shape[:2], 8)
        raw, style = emb.chunk(2, dim=-1)
        vq = raw + (raw.round() - raw).detach()
        recon = self.decoder(torch.cat((vq, style), -1).flatten(0, 1)).reshape_as(images)
        commitment = torch.nn.functional.mse_loss(raw, vq.detach())
        self.native_commitment = commitment
        return recon, raw, vq, torch.zeros(raw.shape[:2], dtype=torch.long), commitment, style


class TinyPageLoss:
    rank_enabled = False

    def __init__(self):
        self.inputs = []

    def compute_loss(self, recon, raw, vq, commitment, style, images):
        self.inputs.append(images.detach().clone())
        return {"total_loss": torch.nn.functional.mse_loss(recon, images) + .1 * commitment}


def test_mixed_forward_once_and_page_losses_separate():
    model, loss_fn = TinyPageModel(), TinyPageLoss()
    v3 = SimpleNamespace(model=model, device="cpu")
    new = torch.randn(2, 6, 1, 2, 2) + 2
    old = torch.randn(2, 16, 1, 2, 2) - 2
    total, n, o = forward_domains(v3, loss_fn, new, old, 2., forward_mode="mixed")
    assert model.calls == 1
    assert n.raw_content.shape == (2, 6, 4) and o.raw_content.shape == (2, 16, 4)
    assert torch.equal(loss_fn.inputs[0], new) and torch.equal(loss_fn.inputs[1], old)
    assert torch.equal(total, n.losses["total_loss"] + 2 * o.losses["total_loss"])
    assert torch.allclose((12 * n.commitment + 32 * o.commitment) / 44, model.native_commitment)
    assert all(m.num_batches_tracked == 1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d))
    total.backward()
    assert model.encoder[1].weight.grad.norm() > 0
    assert model.decoder[0].weight.grad.norm() > 0


def test_mixed_forward_rejects_cross_page_style_pooling():
    model = TinyPageModel()
    model.active_decoder_style_mode = "page_mean"
    with pytest.raises(ValueError, match="fragment-style"):
        forward_domains(SimpleNamespace(model=model, device="cpu"), TinyPageLoss(),
                        torch.randn(2, 6, 1, 2, 2), torch.randn(2, 16, 1, 2, 2), forward_mode="mixed")


def test_legacy_separate_mode_still_updates_bn_twice():
    model = TinyPageModel()
    forward_domains(SimpleNamespace(model=model, device="cpu"), TinyPageLoss(),
                    torch.randn(2, 6, 1, 2, 2), torch.randn(2, 16, 1, 2, 2))
    assert model.calls == 2
    assert model.encoder[0].num_batches_tracked == 2


def test_resume_restores_model_optimizer_and_parent_best(tmp_path):
    config = resolve_config(load_yaml(ROOT / "configs/hex_rank2_newcontent_k22_replay1_v3loss0_s0_10k.yaml"))
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    model(torch.ones(3, 2)).sum().backward()
    optimizer.step()
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    checkpoint = dict(config=config, v3_model=model.state_dict(), optimizer=optimizer.state_dict(),
                      step=10000, val_objective=.25)
    torch.save(checkpoint, parent / "latest.pt")
    torch.save({**checkpoint, "step": 8750, "val_objective": .2}, parent / "best_1.pt")
    target = {**config, "max_steps": 40000, "content_forward_mode": "mixed",
              "resume_checkpoint": str(parent / "latest.pt")}
    other = torch.nn.Linear(2, 1)
    other_optimizer = torch.optim.AdamW(other.parameters())
    step, best = restore_continuation(target, SimpleNamespace(model=other), other_optimizer, child)
    assert step == 10000 and best == .2
    assert torch.equal(other.weight, model.weight)
    for a, b in zip(optimizer.state.values(), other_optimizer.state.values()):
        for key in a:
            assert torch.equal(a[key], b[key])
    assert (child / "best_1.pt").read_bytes() == (parent / "best_1.pt").read_bytes()
    with pytest.raises(ValueError, match="learning_rate"):
        validate_resume({**target, "learning_rate": 1e-3}, checkpoint)
    with pytest.raises(ValueError, match="max_steps"):
        validate_resume({**target, "max_steps": 10000}, checkpoint)


def test_continuation_configs_only_change_registered_intervention():
    for weight in (0, 1):
        parent = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k22_replay1_v3loss{weight}_s0_10k.yaml"))
        child = resolve_config(load_yaml(ROOT / f"configs/hex_rank2_newcontent_k22_mixed_replay1_v3loss{weight}_cont40k.yaml"))
        assert {k for k in child if child[k] != parent.get(k)} == {
            "run_name", "content_forward_mode", "resume_checkpoint", "max_steps"}
        assert child["max_steps"] == 40000
