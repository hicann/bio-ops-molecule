#!/usr/bin/env python3
"""Screen AF3 antibody-design outputs with confidence and interface metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


DEFAULT_HOTSPOTS = "13-20"


def parse_hotspots(raw: str, offset: int = 0) -> set[int]:
    residues: set[int] = set()
    for item in raw.replace("[", "").replace("]", "").split(","):
        item = item.strip()
        if not item:
            continue
        while item and not item[0].isdigit():
            item = item[1:]
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            residues.update(range(int(start) + offset, int(end) + offset + 1))
        else:
            residues.add(int(item) + offset)
    return {res_id for res_id in residues if res_id > 0}


def find_design_dirs(root: Path) -> list[Path]:
    dirs = []
    for path in root.rglob("ranking_scores.csv"):
        design_dir = path.parent
        if any(design_dir.glob("*summary_confidences.json")) or any(
            design_dir.glob("seed-*_*/*summary_confidences.json")
        ):
            dirs.append(design_dir)
    return sorted(set(dirs), key=lambda p: p.as_posix())


def read_ranking_scores(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def best_sample_dir(design_dir: Path) -> tuple[Path | None, float | None, str | None]:
    ranking_path = design_dir / "ranking_scores.csv"
    if not ranking_path.exists():
        return None, None, None
    rows = read_ranking_scores(ranking_path)
    if not rows:
        return None, None, None
    best = max(rows, key=lambda row: float(row["ranking_score"]))
    sample_dir = design_dir / f"seed-{best['seed']}_sample-{best['sample']}"
    return (
        sample_dir,
        float(best["ranking_score"]),
        f"seed-{best['seed']}_sample-{best['sample']}",
    )


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def chain_indices(conf: dict) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, chain_id in enumerate(conf["token_chain_ids"]):
        out.setdefault(chain_id, []).append(i)
    return out


def infer_binder_target(chains: dict[str, list[int]]) -> tuple[str, str]:
    ordered = sorted(chains, key=lambda chain_id: len(chains[chain_id]))
    return ordered[0], ordered[-1]


def safe_mean(values: list[float]) -> float:
    return float("nan") if not values else mean(values)


def safe_float(value) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def pair_values(
    matrix: list[list[float]], rows: list[int], cols: list[int]
) -> list[float]:
    return [float(matrix[i][j]) for i in rows for j in cols]


def atom_plddt_by_rank(conf: dict, shortest: bool) -> float:
    atom_chains: dict[str, int] = {}
    for atom_chain in conf["atom_chain_ids"]:
        atom_chains[atom_chain] = atom_chains.get(atom_chain, 0) + 1
    ordered = sorted(atom_chains, key=lambda chain_id: atom_chains[chain_id])
    chain_id = ordered[0] if shortest else ordered[-1]
    vals = [
        float(plddt)
        for atom_chain, plddt in zip(conf["atom_chain_ids"], conf["atom_plddts"])
        if atom_chain == chain_id
    ]
    return safe_mean(vals)


def hotspot_metrics(
    conf: dict, binder_chain: str, target_chain: str, hotspots: set[int]
) -> dict:
    chains = chain_indices(conf)
    binder_idx = chains[binder_chain]
    target_idx = chains[target_chain]
    target_res_ids = conf["token_res_ids"]
    hotspot_idx = [i for i in target_idx if int(target_res_ids[i]) in hotspots]
    if not hotspot_idx:
        return {
            "hotspot_n": 0,
            "hotspot_contact_res_n": 0,
            "hotspot_max_contact_prob": float("nan"),
            "hotspot_mean_best_contact_prob": float("nan"),
            "hotspot_mean_best_pae": float("nan"),
        }

    contact = conf["contact_probs"]
    pae = conf["pae"]
    best_probs = [max(float(contact[i][j]) for j in binder_idx) for i in hotspot_idx]
    best_paes = [min(float(pae[i][j]) for j in binder_idx) for i in hotspot_idx]
    return {
        "hotspot_n": len(hotspot_idx),
        "hotspot_contact_res_n": sum(prob >= 0.2 for prob in best_probs),
        "hotspot_max_contact_prob": max(best_probs),
        "hotspot_mean_best_contact_prob": safe_mean(best_probs),
        "hotspot_mean_best_pae": safe_mean(best_paes),
    }


def classify(row: dict) -> str:
    if row["has_clash"] >= 1:
        return "FAIL_clash"
    if (
        row["iptm"] >= 0.55
        and row["interface_pae_mean"] <= 15
        and row["hotspot_contact_res_n"] >= 2
    ):
        return "PASS"
    if row["iptm"] >= 0.35 and row["interface_pae_mean"] <= 22:
        return "REVIEW"
    return "FAIL_low_interface_confidence"


def score_row(row: dict) -> float:
    values = [
        3.0 * row["iptm"],
        1.0 * row["ranking_score"],
        0.01 * row["binder_plddt_mean"],
        0.01 * row["target_plddt_mean"],
        0.8 * row["hotspot_mean_best_contact_prob"],
        -0.03 * row["interface_pae_mean"],
        -0.05 * row["hotspot_mean_best_pae"],
    ]
    return sum(v for v in values if not math.isnan(v))


def screen_design(design_dir: Path, hotspots: set[int]) -> dict | None:
    sample_dir, best_ranking, sample_name = best_sample_dir(design_dir)
    if sample_dir is None or not sample_dir.exists():
        return None
    summary_path = sample_dir / "summary_confidences.json"
    conf_path = sample_dir / "confidences.json"
    if not summary_path.exists() or not conf_path.exists():
        return None

    summary = load_json(summary_path)
    conf = load_json(conf_path)
    chains = chain_indices(conf)
    binder_chain, target_chain = infer_binder_target(chains)
    binder_idx = chains[binder_chain]
    target_idx = chains[target_chain]
    interface_pae = pair_values(conf["pae"], binder_idx, target_idx)
    interface_contact = pair_values(conf["contact_probs"], binder_idx, target_idx)

    row = {
        "design": design_dir.name,
        "design_dir": str(design_dir),
        "best_sample": sample_name,
        "ranking_score": best_ranking
        if best_ranking is not None
        else safe_float(summary.get("ranking_score")),
        "iptm": safe_float(summary.get("iptm")),
        "ptm": safe_float(summary.get("ptm")),
        "fraction_disordered": safe_float(summary.get("fraction_disordered")),
        "has_clash": safe_float(summary.get("has_clash")),
        "binder_chain": binder_chain,
        "target_chain": target_chain,
        "binder_tokens": len(binder_idx),
        "target_tokens": len(target_idx),
        "binder_plddt_mean": atom_plddt_by_rank(conf, shortest=True),
        "target_plddt_mean": atom_plddt_by_rank(conf, shortest=False),
        "interface_pae_mean": safe_mean(interface_pae),
        "interface_pae_min": min(interface_pae) if interface_pae else float("nan"),
        "interface_contact_mean": safe_mean(interface_contact),
        "interface_contact_max": max(interface_contact)
        if interface_contact
        else float("nan"),
        "hotspots_used": ";".join(str(res_id) for res_id in sorted(hotspots)),
    }
    row.update(hotspot_metrics(conf, binder_chain, target_chain, hotspots))
    row["screen_score"] = score_row(row)
    row["decision"] = classify(row)
    return row


def write_markdown(rows: list[dict], path: Path, top_n: int) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# AF3 Preliminary Screening Report\n\n")
        handle.write(f"Analyzed designs: {len(rows)}\n\n")
        for decision in [
            "PASS",
            "REVIEW",
            "FAIL_low_interface_confidence",
            "FAIL_clash",
        ]:
            handle.write(
                f"- {decision}: {sum(row['decision'] == decision for row in rows)}\n"
            )
        handle.write("\n## Top Candidates\n\n")
        handle.write(
            "| rank | design | decision | score | iptm | rank_score | interface_pae | "
            "hotspot_contacts | hotspot_prob | binder_plddt | target_plddt |\n"
        )
        handle.write("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for rank, row in enumerate(rows[:top_n], 1):
            handle.write(
                f"| {rank} | {row['design']} | {row['decision']} | {row['screen_score']:.3f} | "
                f"{row['iptm']:.3f} | {row['ranking_score']:.3f} | "
                f"{row['interface_pae_mean']:.2f} | {row['hotspot_contact_res_n']}/{row['hotspot_n']} | "
                f"{row['hotspot_mean_best_contact_prob']:.3f} | "
                f"{row['binder_plddt_mean']:.1f} | {row['target_plddt_mean']:.1f} |\n"
            )
        handle.write("\n## Screening Logic\n\n")
        handle.write(
            "This is a preliminary AF3-only screen. RFdiffusion backbone RMSD is not included yet.\n\n"
            "1. Pick the best AF3 sample per design from `ranking_scores.csv`.\n"
            "2. Use the shorter chain as binder/antibody and the longer chain as target.\n"
            "3. Compute interface PAE/contact probabilities across binder-target tokens.\n"
            "4. Treat target residues from the hotspot list as the hotspot region.\n"
            "5. Mark PASS only when interface confidence and hotspot contacts are both acceptable.\n"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--af3-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--hotspots", default=DEFAULT_HOTSPOTS)
    parser.add_argument(
        "--hotspot-offset",
        type=int,
        default=0,
        help="Offset added to each hotspot residue number before matching AF3 target token_res_ids.",
    )
    parser.add_argument("--top-n", type=int, default=1000)
    parser.add_argument("--include-prefix", default="")
    args = parser.parse_args()

    hotspots = parse_hotspots(args.hotspots, args.hotspot_offset)
    rows = []
    for design_dir in find_design_dirs(args.af3_root):
        if args.include_prefix and not design_dir.name.startswith(args.include_prefix):
            continue
        row = screen_design(design_dir, hotspots)
        if row is not None:
            rows.append(row)
    best_by_design = {}
    for row in rows:
        previous = best_by_design.get(row["design"])
        if previous is None or row["screen_score"] > previous["screen_score"]:
            best_by_design[row["design"]] = row
    rows = list(best_by_design.values())
    rows.sort(key=lambda row: row["screen_score"], reverse=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "af3_screening_summary.csv"
    md_path = args.out_dir / "af3_screening_report.md"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    write_markdown(rows, md_path, args.top_n)
    print(f"Analyzed {len(rows)} designs")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
