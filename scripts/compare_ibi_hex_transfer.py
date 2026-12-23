"""Read-only matched contrasts for one of the six HexDigits follow-up runs.

Run from v5 after the final probe. All accuracy deltas are percentage points.
The frozen dictionary is each source's step-zero majority map, not Hungarian.
"""
import argparse
import json
from pathlib import Path

ROOT = Path("runs")
AUDIT = ROOT / "20261223__ibi_hex_transfer_audit"


def load(path):
    return json.loads(path.read_text())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_run(path, probe, source):
    summary = load(path / "adaptation_summary.json")
    check(summary["final"]["step"] == probe["step"] == 10000, "Incomplete trajectory")
    check(summary["codebook_max_abs_drift"] == 0, "VQ drift")
    check(probe["source_sha256"] == source["source_sha256"], "Different source")
    check(Path(probe["checkpoint"]).resolve() == (path / "latest.pt").resolve(), "Different FT checkpoint")
    for domain in ("source", "ood"):
        for part in ("fit", "score"):
            check(probe[domain][part]["names_sha256"] == source[domain][part]["names_sha256"],
                  "Different diagnostic samples")
    mapping = load(path / "source_code_to_letter_mapping_initial.json")["code_to_label"]
    stats = {"run": path.name, "source_symbol_coverage": len(set(mapping.values())),
             "source_sha256": source["source_sha256"], "final_sha256": probe["checkpoint_sha256"]}
    for tag in ("baseline", "best", "final"):
        row = summary[tag]
        ood = row["ood_test"]
        check(ood["all_total"] == 32768 and row["seen_test"]["all_total"] == 160000,
              "Expected disjoint full test sets")
        check(all(len(cells) == 16 and all(c["count"] == 256 for c in cells)
                  for cells in ood["fixed_by_cell"].values()), "Unbalanced test cells")
        stats[tag] = {
            "step": row["step"], "fixed_new": ood["fixed_all_accuracy"],
            "fixed_old": row["seen_test"]["fixed_all_accuracy"],
            "new_hungarian": ood["oracle_one_to_one_accuracy"], "new_purity": ood["code_purity"],
            "old_hungarian": row["seen_test"]["oracle_one_to_one_accuracy"],
            "old_purity": row["seen_test"]["code_purity"],
            "old_validation_mse": row["source_val_v3_loss"]["v3_recon_loss"],
        }
        for side in ("even", "odd"):
            group = ood["fixed_by_parity"][side]
            check(group["count"] == 16384, "Unexpected parity size")
            stats[tag]["fixed_" + side] = group["accuracy"]
            if ood.get("remapped_by_parity"):
                scores = ood["remapped_by_parity"][side]
                check(scores["count"] == 16384, "Incomplete remapped diagnostics")
                stats[tag][side + "_hungarian"] = scores["oracle_one_to_one_accuracy"]
                stats[tag][side + "_purity"] = scores["code_purity"]
        if tag != "best":
            audit = source if tag == "baseline" else probe
            check(audit["model_max_abs_drift"] == 0, "Probe state drift")
            for d in ("source", "ood"):
                stats[tag][d + "_validation_probe"] = {
                    "style_to_character": audit[d]["readout"]["raw_style_branch"]["content_raw_accuracy"],
                    "template_match": audit[d]["template_match"],
                }
    stats["gain_pp"] = {k: 100 * (stats["final"][k] - val)
                        for k, val in stats["baseline"].items()
                        if k.startswith("fixed_") or k.endswith(("_hungarian", "_purity"))}
    return stats, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", choices=("v3", "b", "e"), required=True)
    parser.add_argument("--setting", choices=("full", "checkerboard", "complement", "full128"), required=True)
    args = parser.parse_args()
    path = args.run
    check(path.name == f"20261223__ibi_p0_hex_{args.source}_{args.setting}_s0_10k", "Wrong run")
    current, summary = read_run(path, load(path / "transfer_probes_final.json"),
                                load(AUDIT / f"{args.source}.json"))
    refs = {}
    for mask in ("full", "checkerboard"):
        ref = ROOT / f"20261220__ibi_p0_hex_iid_{mask}_s0_10k"
        stats, baseline = read_run(ref, load(AUDIT / f"iid_{mask}.json"), load(AUDIT / "v3.json"))
        for domain in ("ood_test", "seen_test"):
            names = [p["page_path"] for p in baseline["baseline"][domain]["page_records"]]
            for tag in ("baseline", "best", "final"):
                check(names == [p["page_path"] for p in summary[tag][domain]["page_records"]],
                      "Different test pages")
        if args.setting == mask:
            for filename in ("training_data_manifest.json", "validation_data_manifest.json"):
                check(load(path / filename) == load(ref / filename), "Mismatched FT data")
        if args.source == "v3":
            check(summary["baseline"]["ood_test"]["fixed_by_cell"] ==
                  baseline["baseline"]["ood_test"]["fixed_by_cell"], "Unmatched V3 baseline")
        refs[mask] = {"v3": stats, "same_training_condition": args.setting == mask,
                      "gain_difference_pp": {k: current["gain_pp"][k] - v
                                             for k, v in stats["gain_pp"].items()}}
    output = {"current": current, "references": refs,
              "held_out": {"checkerboard": "odd", "complement": "even"}.get(args.setting),
              "note": "Gain difference = this run minus historical V3 on identical test examples. "
                      "Compare matched training arms only for source contrasts. Validation probes "
                      "are auxiliary. A weak source dictionary limits fixed-code comparisons."}
    with (path / "transfer_comparison.json").open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print("Matched test gains (pp)", current["gain_pp"])


if __name__ == "__main__":
    main()
