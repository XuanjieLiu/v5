from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from ..v3_wrapper import load_yaml


TRAIN_INPUT_MODES = frozenset(
    {"image", "fixed_v3_codes", "v3_page_only", "v3_page_sync", "v3_page_plus_triplet"}
)
PAGE_TRAIN_MODES = frozenset(
    {"v3_page_only", "v3_page_sync", "v3_page_plus_triplet"}
)
ADAPTATION_MODES = frozenset(
    {"zero_shot", "recon_only", "triplet_recon_only", "pred_only", "bifoa"}
)
ADAPTATION_PREDICTION_LOSSES = frozenset(
    {"embedding_distance", "target_vq_ce"}
)
V3_ADAPTATION_SCOPES = frozenset({"content_path", "encoder", "full_v3"})


@dataclass(frozen=True)
class DataStream:
    name: str
    batch: str
    source: str
    style_relation: str
    consumer: str


@dataclass(frozen=True)
class FlowStage:
    name: str
    receives: str
    produces: str
    parameter_state: str


@dataclass(frozen=True)
class LossTerm:
    name: str
    equation: str
    weight: str
    gradient_destination: str
    active: bool


@dataclass(frozen=True)
class PipelineDescription:
    entrypoint: str
    mode: str
    streams: tuple[DataStream, ...]
    stages: tuple[FlowStage, ...]
    losses: tuple[LossTerm, ...]
    total_loss: str
    notes: tuple[str, ...]


def _positive(config: Mapping[str, object], key: str, default: float = 0.0) -> bool:
    value = config.get(key, default)
    return value is not None and float(value) > 0.0


def _training_target_distance_weights(
    config: Mapping[str, object],
) -> tuple[float, float]:
    mse_weight = config.get("target_grad_mse_loss_weight")
    l1_weight = config.get("target_grad_l1_loss_weight")
    resolved_mse = (
        config.get("plus_loss_weight", 0.0) if mse_weight is None else mse_weight
    )
    resolved_l1 = (
        config.get("plus_l1_loss_weight", 0.0) if l1_weight is None else l1_weight
    )
    return float(resolved_mse), float(resolved_l1)


def _training_target_distance_is_active(config: Mapping[str, object]) -> bool:
    mse_weight, l1_weight = _training_target_distance_weights(config)
    return _positive(config, "target_grad_weight") and (
        mse_weight > 0.0 or l1_weight > 0.0
    )


def describe_training_pipeline(config: Mapping[str, object]) -> PipelineDescription:
    mode = str(config.get("train_input_mode", "image"))
    if mode not in TRAIN_INPUT_MODES:
        raise ValueError(f"Unknown train_input_mode {mode!r}.")
    train_v3 = bool(config.get("train_v3", False))
    addition_enabled = mode != "v3_page_only"
    prediction_mode = str(config.get("prediction_mode", "content"))
    supervision = str(config.get("addition_supervision_mode", "perceptual_vq"))
    target_mse_weight, target_l1_weight = _training_target_distance_weights(
        config
    )

    if mode == "fixed_v3_codes":
        streams = (
            DataStream(
                "addition codes",
                "[B,3,D] content atoms + [B,3] atom indices",
                (
                    "codes cached once from deterministic image triplets at "
                    f"{config.get('letter_train_dir', '<letter_train_dir>')}"
                ),
                "independent seen styles before caching",
                "plus-net only",
            ),
        )
    elif mode == "image":
        streams = (
            DataStream(
                "addition images",
                "[B,3,C,H,W]",
                (
                    "AdditionTripletDataset at "
                    f"{config.get('letter_train_dir', '<letter_train_dir>')}"
                ),
                "a/b/c styles sampled independently from the configured palette",
                "V3 encoder -> VQ -> plus-net",
            ),
        )
    elif mode == "v3_page_plus_triplet":
        streams = (
            DataStream(
                "V3 pages",
                "[Bv,26,C,H,W]",
                (
                    "V3PageDataset at "
                    f"{config.get('letter_train_dir', '<letter_train_dir>')}"
                ),
                "all 26 fragments in a page share one style",
                "V3 full loss",
            ),
            DataStream(
                "addition images",
                "[Ba,3,C,H,W]",
                (
                    "AdditionTripletDataset at "
                    f"{config.get('letter_train_dir', '<letter_train_dir>')}"
                ),
                "a/b/c may use different seen styles",
                "V3 encoder -> frozen VQ -> plus-net",
            ),
        )
    else:
        consumer = "V3 full loss only" if mode == "v3_page_only" else "V3 full loss and same-page addition"
        streams = (
            DataStream(
                "V3 pages",
                "[B,26,C,H,W]",
                (
                    "V3PageDataset at "
                    f"{config.get('letter_train_dir', '<letter_train_dir>')}"
                ),
                "all 26 fragments in a page share one style",
                consumer,
            ),
        )

    stages = [
        FlowStage(
            "V3 encoder",
            "images or pages",
            "raw content z_c and style z_s",
            "trainable" if train_v3 else "frozen",
        ),
        FlowStage(
            "V3 content VQ",
            "raw content z_c",
            "hard atom e_k and index k",
            "frozen" if bool(config.get("v3_freeze_codebook", not train_v3)) else "EMA-updated by V3 page stream",
        ),
    ]
    if addition_enabled:
        stages.append(
            FlowStage(
                "addition operator",
                "atoms e_a,e_b",
                "predicted atom via STE" if prediction_mode == "content" else "K code logits and STE atom",
                "trainable" if bool(config.get("train_addition_model", True)) else "frozen",
            )
        )
    if mode in PAGE_TRAIN_MODES or _positive(config, "v3_recon_loss_weight"):
        stages.append(
            FlowStage(
                "V3 decoder",
                "content atom + style z_s",
                "reconstructed image/page",
                "trainable" if train_v3 else "frozen",
            )
        )

    losses = (
        LossTerm(
            "V3 full",
            "L_v3 = L_recon + L_content + L_style + L_sample + L_fragment + L_commit (weights come from V3 config)",
            str(config.get("v3_loss_weight", 0.0)),
            "V3 encoder/decoder and optionally page-stream codebook",
            mode in PAGE_TRAIN_MODES and _positive(config, "v3_loss_weight"),
        ),
        LossTerm(
            "legacy V3 reconstruction",
            "MSE(decode(e_k,z_s), x)",
            str(config.get("v3_recon_loss_weight", 0.0)),
            "V3 encoder/decoder",
            _positive(config, "v3_recon_loss_weight"),
        ),
        LossTerm(
            "prediction MSE/L1",
            "w_mse MSE(pred_vq, stopgrad(e_c)) + w_l1 L1(pred_vq, stopgrad(e_c))",
            f"{config.get('plus_loss_weight', 0.0)} / {config.get('plus_l1_loss_weight', 0.0)}",
            "plus-net and a/b encoder paths",
            addition_enabled and (
                _positive(config, "plus_loss_weight") or _positive(config, "plus_l1_loss_weight")
            ),
        ),
        LossTerm(
            "target direction",
            "w_target(t) [w_mse MSE(stopgrad(pred_vq),e_c) + w_l1 L1(stopgrad(pred_vq),e_c)]",
            (
                f"{config.get('target_grad_weight', 0.0)} x "
                f"({target_mse_weight} MSE + {target_l1_weight} L1)"
            ),
            "c encoder path only",
            addition_enabled and _training_target_distance_is_active(config),
        ),
        LossTerm(
            "target-VQ CE",
            "CE(code_logits(e_a,e_b), k_c)",
            str(config.get("target_vq_ce_loss_weight", 0.0)),
            "plus-net and a/b encoder paths; integer k_c has no gradient",
            addition_enabled and _positive(config, "target_vq_ce_loss_weight"),
        ),
        LossTerm(
            "triplet self-reconstruction",
            "MSE(decode(e_i,z_s_i), x_i), i in {a,b,c}; never decodes pred_vq",
            str(config.get("triplet_self_recon_loss_weight", 0.0)),
            "V3 encoder/style/decoder",
            _positive(config, "triplet_self_recon_loss_weight"),
        ),
        LossTerm(
            "symmetry",
            "associativity/commutativity consistency over repeated plus calls",
            str(config.get("symmetry_loss_weight", 0.0)),
            "plus-net and reachable encoder paths",
            addition_enabled and bool(config.get("use_symmetry", False)),
        ),
        LossTerm(
            "projector reconstruction",
            "MSE(projector.decode(projector.encode(e)), e)",
            str(config.get("projector_recon_loss_weight", 0.0)),
            "learned projector",
            addition_enabled and _positive(config, "projector_recon_loss_weight"),
        ),
        LossTerm(
            "prediction commitment",
            "MSE(pred_raw, stopgrad(nearest_atom))",
            str(config.get("pred_commit_loss_weight", 0.0)),
            "plus-net prediction",
            addition_enabled and _positive(config, "pred_commit_loss_weight"),
        ),
    )
    notes = []
    if config.get("operation_space") == "fixed_random":
        stages[1] = FlowStage(
            "Fixed random projected VQ",
            "raw z in R^512 -> zS; source codebook E -> ES",
            "nearest projected atom in R^d and original atom ID",
            "S and source V3 frozen; S is a checkpoint buffer",
        )
        notes.append(
            "projCodeRecon: a/b/c and predictions use nearest ES in d dimensions; "
            "MSE and commitment are computed in d dimensions. No decode back to "
            "512D before VQ/loss. Visualizations retrieve the original atom by ID."
        )
    if supervision == "canonical_label_codes":
        notes.append("Supervised oracle mode: labels select canonical atom targets; this is not label-free.")
    if mode == "v3_page_plus_triplet":
        notes.append("The two loaders are independent and are consumed once each before one optimizer step.")
    if mode == "v3_page_sync":
        notes.append("Addition positions are gathered from the same page already used by V3 loss.")
    if prediction_mode == "code_logits":
        notes.append(
            "code_logits uses a detached V3 codebook to construct its hard/soft output; "
            "prediction-side EMA codebook update settings do not apply."
        )
    return PipelineDescription(
        entrypoint="train",
        mode=mode,
        streams=streams,
        stages=tuple(stages),
        losses=losses,
        total_loss="L_total = w_v3_recon L_v3_recon + w_v3 L_v3_full + w_triplet_recon L_triplet_recon + L_addition",
        notes=tuple(notes),
    )


def describe_adaptation_pipeline(config: Mapping[str, object]) -> PipelineDescription:
    mode = str(config.get("adaptation_mode", "zero_shot"))
    if mode not in ADAPTATION_MODES:
        raise ValueError(f"Unknown adaptation_mode {mode!r}.")
    scope = str(config.get("v3_adaptation_scope", "content_path"))
    prediction = str(config.get("adaptation_prediction_loss", "embedding_distance"))
    source_replay = bool(config.get("source_replay_enabled", False))
    recon_only = mode == "recon_only"
    streams = [
        DataStream(
            "OOD pages",
            "[B,26,C,H,W]",
            (
                "OOD V3PageDataset at "
                f"{config.get('ood_adapt_dir', '<ood_adapt_dir>')}"
            ),
            "one unseen style shared by all 26 fragments",
            "sample same-page arithmetic triplets and optional OOD losses",
        )
    ]
    if source_replay:
        streams.insert(
            0,
            DataStream(
                "source replay pages",
                "[Bs,26,C,H,W]",
                (
                    "seen-style V3PageDataset at "
                    f"{config.get('source_replay_train_dir', '<source_replay_train_dir>')}"
                ),
                "one seen style shared by all fragments",
                "full native V3 loss anchor",
            ),
        )
    stages = (
        FlowStage(
            "V3 encoder",
            "source and OOD pages",
            "raw content z_c and style z_s",
            f"trainable scope: {scope}" if mode != "zero_shot" else "frozen",
        ),
        FlowStage(
            "V3 content VQ",
            "raw content z_c",
            "hard source atom e_k and index k",
            "frozen on OOD" if not bool(config.get("ood_update_codebook", False)) else "scheduled OOD EMA updates",
        ),
        FlowStage(
            "pretrained addition operator",
            "e_a,e_b",
            "pred_vq and/or K logits",
            "trainable" if bool(config.get("train_plus_during_adaptation", False)) else "frozen",
        ),
        FlowStage(
            "V3 decoder",
            "observed or predicted content + style",
            "reconstructed image",
            "follows V3 adaptation scope; selected OOD losses freeze it explicitly",
        ),
    )
    losses = (
        LossTerm(
            "source replay V3",
            "full native V3 page loss",
            str(config.get("source_v3_loss_weight", 0.0)),
            "trainable V3 parameters and optionally source codebook",
            source_replay and _positive(config, "source_v3_loss_weight"),
        ),
        LossTerm(
            "prediction embedding distance",
            "w_mse MSE(pred_vq, stopgrad(e_c)) + w_l1 L1(pred_vq, stopgrad(e_c))",
            f"{config.get('plus_loss_weight', 0.0)} / {config.get('plus_l1_loss_weight', 0.0)}",
            "a/b encoder paths; plus-net only if explicitly unfrozen",
            (
                mode in {"pred_only", "bifoa"}
                and prediction == "embedding_distance"
                and (
                    _positive(config, "plus_loss_weight")
                    or _positive(config, "plus_l1_loss_weight")
                )
            ),
        ),
        LossTerm(
            "target direction",
            "w_target(t) distance(stopgrad(pred_vq), e_c)",
            str(config.get("target_grad_weight", 0.0)),
            "c encoder path only",
            (
                mode == "bifoa"
                and _positive(config, "target_grad_weight")
                and (
                    _positive(config, "plus_loss_weight")
                    or _positive(config, "plus_l1_loss_weight")
                )
            ),
        ),
        LossTerm(
            "target-VQ CE",
            "CE(frozen_plus(e_a,e_b), current observed k_c)",
            str(config.get("target_vq_ce_loss_weight", 0.0)),
            "a/b encoder paths; k_c and c path detached",
            mode == "pred_only" and prediction == "target_vq_ce",
        ),
        LossTerm(
            "prediction commitment",
            "MSE(raw_pred, stopgrad(pred_vq))",
            str(config.get("pred_commit_loss_weight", 0.0)),
            "a/b content paths through the frozen codeRecon teacher",
            mode in {"pred_only", "bifoa"} and _positive(config, "pred_commit_loss_weight"),
        ),
        LossTerm(
            "full-page OOD self-reconstruction",
            (
                "MSE(decoder(e_i,stopgrad(z_s_i)),x_i), all 26 fragments"
                if recon_only
                else "MSE(frozen_decoder(e_i,stopgrad(z_s_i)),x_i), all 26 fragments"
            ),
            (
                "implicit 1.0"
                if recon_only
                else str(config.get("ood_self_recon_loss_weight", 0.0))
            ),
            (
                "OOD content encoder and any trainable decoder parameters; style detached"
                if recon_only
                else "OOD content encoder only; decoder parameters and style detached"
            ),
            recon_only or _positive(config, "ood_self_recon_loss_weight"),
        ),
        LossTerm(
            "predicted-image reconstruction",
            "MSE(frozen_decoder(pred_vq, stopgrad(z_s_c)), x_c)",
            str(config.get("predicted_image_recon_loss_weight", 0.0)),
            "a/b content paths through frozen plus and decoder",
            _positive(config, "predicted_image_recon_loss_weight"),
        ),
        LossTerm(
            "triplet self-reconstruction",
            "MSE(decode(e_i,z_s_i),x_i), i in {a,b,c}",
            str(config.get("triplet_self_recon_loss_weight", 0.0)),
            "content/style encoder and decoder",
            _positive(config, "triplet_self_recon_loss_weight"),
        ),
        LossTerm(
            "triplet V3 structure",
            "L_content + L_style + L_sample + L_fragment on each same-style (a,b,c)",
            str(config.get("triplet_v3_structure_loss_weight", 0.0)),
            "OOD content and style encoder paths",
            _positive(config, "triplet_v3_structure_loss_weight"),
        ),
    )
    if mode == "zero_shot":
        total = "No optimizer loss; evaluation only."
    elif mode == "recon_only":
        total = "L_total = MSE(decode(e,z_s), x)"
    else:
        total = "L_total = w_source L_source_v3 + L_prediction + L_target + w_commit L_commit + weighted OOD reconstruction/structure terms"
    return PipelineDescription(
        entrypoint="adapt",
        mode=mode,
        streams=tuple(streams),
        stages=stages,
        losses=losses,
        total_loss=total,
        notes=(
            "Labels select arithmetic positions and diagnostics only; they do not define the adaptation loss target.",
            "Source mapping is recomputed before every eval whenever the encoder or codebook can move.",
        ),
    )


def describe_finetuning_pipeline(config: Mapping[str, object]) -> PipelineDescription:
    fragments = len(str(config["content_symbols"]))
    iid = config.get("finetune_input_mode") == "iid_image"
    triplet_mode = config.get("finetune_input_mode") in {"same_style_triplet", "random_style_triplet"}
    mixed_styles = config.get("finetune_input_mode") == "random_style_triplet"
    input_fragments = 1 if iid else 3 if triplet_mode else fragments
    structure_weight = float(config.get("finetune_structure_loss_weight", 1.0))
    recon_weight = float(config.get("finetune_recon_loss_weight", 1.0))
    bn_state = ("trainable; BN statistics update" if config.get("finetune_update_bn_stats", True)
                else "trainable incl. BN affine; BN uses frozen source running statistics")
    with_teacher = config.get("adaptation_mode") == "v3_frozen_operator_ood"
    arithmetic_weight = float(config.get("plus_loss_weight", 0))
    target_weight = float(config.get("target_grad_weight", 0))
    update_codebook = bool(config.get("ood_update_codebook", False))
    return PipelineDescription(
        entrypoint="finetune_v3", mode=str(config.get("adaptation_mode", "v3_only_ood")),
        streams=(
            DataStream("OOD individual images" if iid else "OOD random-style triplets" if mixed_styles else
                       "OOD same-page triplets" if triplet_mode else "OOD pages",
                       f"[B,{input_fragments},C,H,W]", str(config["ood_adapt_dir"]),
                       "uniform draws with replacement from eligible images" if iid else
                       "independent unseen style/page per fragment" if mixed_styles else "one unseen style per sample",
                       "V3 reconstruction/commitment" if iid else
                       "V3 reconstruction/commitment + optional frozen codeRecon" if with_teacher
                       else "V3 reconstruction/commitment + optional structure"),
            DataStream("Source pages (eval only)", f"[B,{fragments},C,H,W]",
                       str(config["source_replay_val_dir"]), "one seen style per page",
                       "held-out semantic/identity health; no optimization"),
        ),
        stages=((FlowStage("Image triplet selection",
                           "independent OOD pages and label positions" if mixed_styles else "source OOD page and label positions",
                           "three observed images before encoder",
                           "uniform valid ordered pairs; labels only select crops"),) if triplet_mode else ()) + (
            FlowStage("V3 encoder", "OOD images", "raw content and raw fragment style",
                      bn_state),
            FlowStage("V3 VQ", "raw content", "hard content atoms + STE",
                      "image-path EMA updates; VQ projections/optimizer parameters frozen" if update_codebook
                      else "all VQ parameters and EMA state frozen"),
            FlowStage("Style aggregation", "raw fragment style", str(config["decoder_style_mode"]),
                      "only affects decoder input, not structure statistics"),
            FlowStage("V3 decoder", "quantized content + selected style", "reconstructed input fragments",
                      bn_state),
        ) + ((FlowStage("Frozen codeRecon", "same-forward a/b VQ atoms", "prediction VQ + STE",
                        "frozen teacher; reads current atoms without EMA updates; gradients reach a/b and c encoder"),)
             if with_teacher else ()),
        losses=tuple(LossTerm(name, equation, str(weight), destination, weight > 0)
                     for name, equation, weight, destination in (
                         ("reconstruction", "MSE(decoded input fragments, observed input fragments)", recon_weight,
                          "encoder content/style and decoder"),
                         ("V3 structure", "content + style + sample + fragment", structure_weight,
                          "encoder; unpooled style statistics"),
                         ("commitment", "native VQ-returned commitment", .1, "encoder content"),
                     )) + ((LossTerm("codeRecon", "MSE(pred, sg(c)) + target_weight * MSE(sg(pred), c)",
                                     str(arithmetic_weight), "a/b and c content encoder; never teacher",
                                     arithmetic_weight > 0),) if with_teacher else ()),
        total_loss=(f"{recon_weight:g} * L_recon + {structure_weight:g} * (L_content + L_style + L_sample + L_fragment) + 0.1 L_commit"
                    + (f" + {arithmetic_weight:g} * (L_pred_MSE + {target_weight:g} L_target_MSE)" if with_teacher else "")),
        notes=(("Frozen codeRecon; no L1, prediction commitment, replay, rank or supervised loss."
                if with_teacher else "No arithmetic teacher, label loss, replay, or rank penalty."),
               "Source mapping is recomputed before every evaluation in eval/no-grad mode.",
               "Best selection uses the unchanged V3 objective on fixed OOD validation inputs; arithmetic is diagnostic.",
               ("OOD validation uses only eligible cells. Test covers all cells."
                if iid else "Recognition and source health always evaluate full balanced pages."),
               (f"Cell split: {config['finetune_cell_split']}. No arithmetic or page grouping during training."
                + (f" Training only: {config['finetune_train_images_per_cell']} images per cell, "
                   f"half the characters per page, subset seed {config.get('finetune_subset_seed', 0)}."
                   if config.get("finetune_train_images_per_cell") else "")
                if iid else "Addition uses exactly these selected image triplets, without a second training encode."
                if with_teacher else "Triplets retain repeated operands/targets; no arithmetic prediction is computed.")) + (
                   (f"Training pool: {config['finetune_train_pages_per_style']} pages per style, "
                    f"fixed subset seed {config.get('finetune_subset_seed', 0)}; "
                    "unchanged traversal draws and eval pools. See training_data_manifest.json.",)
                   if int(config.get("finetune_train_pages_per_style", 0)) > 0 else ()
               ),
    )


def describe_pipeline(config: Mapping[str, object], entrypoint: str) -> PipelineDescription:
    if entrypoint == "finetune_content":
        replay = bool(config["source_replay_enabled"])
        weight = float(config["finetune_structure_loss_weight"])
        streams = (DataStream("New-content pages", "[Bnew,6,3,48,32]", str(config["new_data_root"]),
                              "same style within each page; palette from data root", "new-domain V3 objective"),)
        if replay:
            streams += (DataStream("Old-content replay", "[Bold,16,3,48,32]", str(config["old_data_root"]),
                                   "same style within each page; palette from data root", "old-domain V3 objective"),)
        return PipelineDescription(
            entrypoint="finetune_content", mode="v3_new_content", streams=streams,
            stages=(FlowStage("V3 encoder", "same-style pages", "content + fragment style", "trainable, BN updating"),
                    FlowStage("Expanded VQ", "content", f"{config.get('content_codebook_size', 22)} atoms + STE", "all atoms image-EMA; no optimizer parameters"),
                    FlowStage("V3 decoder", "observed atom + fragment style", "reconstructed input", "trainable, BN updating")),
            losses=(LossTerm("Reconstruction", "MSE(recon,x)", "1", "encoder + decoder", True),
                    LossTerm("Commitment", "native VQ commitment", "0.1", "content encoder", True),
                    LossTerm("V3 loss", "content + style + sample + fragment", str(weight), "encoder", weight > 0),
                    LossTerm("Replay entire objective", "recon + 0.1 commit + w_v3 V3_loss",
                             str(config["replay_loss_weight"]), "encoder + decoder", replay)),
            total_loss="L_new + replay_enabled * replay_loss_weight * L_old",
            notes=("No arithmetic or label supervision. Both domains use the same V3-loss switch.",
                   "Each domain sees intact pages. One EMA update from combined detached image latents after backward.",
                   ("Mixed forward: one encoder/VQ/decoder batch and one BN update; split back to domain pages for losses."
                    if config.get("content_forward_mode", "separate") == "mixed" else
                    "Separate forwards: new then old through shared parameters; BN updated per domain."),
                   f"Shared expanded initialization: preserve 16 source atoms, append {int(config.get('content_codebook_size', 22)) - 16} unlabeled new-train centroids.",
                   "Best selection: new validation reconstruction MSE; continuation retains the parent best as a candidate.",
                   "Fresh balanced 22-label calibration each evaluation; overcomplete K>22 uses code purity and current majority recognition, not Hungarian scores."))
    if entrypoint == "finetune_v3":
        return describe_finetuning_pipeline(config)
    if entrypoint == "train":
        return describe_training_pipeline(config)
    if entrypoint == "adapt":
        return describe_adaptation_pipeline(config)
    raise ValueError("entrypoint must be 'train', 'adapt', 'finetune_v3', or 'finetune_content'.")


def render_pipeline_markdown(description: PipelineDescription) -> str:
    lines = [
        f"# {description.entrypoint} pipeline: `{description.mode}`",
        "",
        "This snapshot is generated from the resolved run config.",
        "",
        "## Data streams",
        "",
        "| Stream | Batch | Source | Style relation | Used by |",
        "|---|---|---|---|---|",
    ]
    for stream in description.streams:
        lines.append(
            f"| {stream.name} | `{stream.batch}` | {stream.source} | {stream.style_relation} | {stream.consumer} |"
        )
    lines.extend(
        [
            "",
            "## Forward stages",
            "",
            "| Stage | Receives | Produces | Parameters |",
            "|---|---|---|---|",
        ]
    )
    for stage in description.stages:
        lines.append(
            f"| {stage.name} | {stage.receives} | {stage.produces} | {stage.parameter_state} |"
        )
    lines.extend(
        [
            "",
            "## Losses",
            "",
            "| Active | Loss | Equation | Configured weight | Gradient destination |",
            "|---|---|---|---:|---|",
        ]
    )
    for loss in description.losses:
        lines.append(
            f"| {'yes' if loss.active else 'no'} | {loss.name} | `{loss.equation}` | `{loss.weight}` | {loss.gradient_destination} |"
        )
    lines.extend(["", "## Total", "", f"`{description.total_loss}`", ""])
    if description.notes:
        lines.extend(["## Notes", ""])
        lines.extend(f"- {note}" for note in description.notes)
        lines.append("")
    return "\n".join(lines)


def write_pipeline_snapshot(
    config: Mapping[str, object], run_dir: str | Path, entrypoint: str
) -> PipelineDescription:
    description = describe_pipeline(config, entrypoint)
    run_dir = Path(run_dir)
    (run_dir / "pipeline.json").write_text(
        json.dumps(asdict(description), indent=2), encoding="utf-8"
    )
    (run_dir / "pipeline.md").write_text(
        render_pipeline_markdown(description), encoding="utf-8"
    )
    return description


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a V5 train/adapt pipeline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--entrypoint", choices=("train", "adapt", "finetune_v3", "finetune_content"), required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    description = describe_pipeline(load_yaml(args.config), args.entrypoint)
    rendered = render_pipeline_markdown(description)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
