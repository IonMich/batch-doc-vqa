import argparse
import json

import pandas as pd
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

try:
    from ..core import get_imagepaths_from_doc_info
except ImportError:  # pragma: no cover - fallback for direct script execution
    from batch_doc_vqa.core import get_imagepaths_from_doc_info

D_CUTOFF = 3
ID_PAGE = 3
NAME_PAGE = 1
SCORING_VERSION = "document-keyed-id-p3-name-p1-v1"
FAILURE_MARKERS = {
    "_schema_failed", "_parse_failed", "_no_response", "_empty_response",
    "_server_error", "_api_error", "_exception", "_retry_failed",
}


def levenshteinDistance(s1, s2):
    """Compute the Levenshtein distance between two strings.

    https://stackoverflow.com/a/32558749/10119867
    """
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            # following https://stackoverflow.com/a/31599276/10119867
            if c1.casefold() == c2.casefold():
                distances_.append(distances[i1])
            else:
                distances_.append(
                    1 + min((distances[i1], distances[i1 + 1], distances_[-1]))
                )
        distances = distances_
    return distances[-1]


def _split_name_tokens(value: Any) -> list[str]:
    text = " ".join(str(value or "").strip().split())
    if not text:
        return []
    return [token for token in text.split(" ") if token]


def _surname_token_variants(token: str) -> list[str]:
    token_text = str(token or "").strip()
    if not token_text:
        return []

    variants: list[str] = [token_text]
    if "-" in token_text:
        parts = [part for part in token_text.split("-") if part]
        variants.extend(parts)
        joined = "".join(parts)
        if joined:
            variants.append(joined)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in variants:
        key = candidate.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def get_surname_candidates(full_name: Any) -> list[str]:
    """Return surname candidates from a full name.

    Rules:
    - 3+ tokens: include last two tokens (compound surname handling)
    - otherwise: include last token
    - for each token, include hyphen-aware variants
    """
    tokens = _split_name_tokens(full_name)
    if not tokens:
        return []

    if len(tokens) >= 3:
        surname_tokens = tokens[-2:]
    else:
        surname_tokens = [tokens[-1]]

    candidates: list[str] = []
    seen: set[str] = set()
    for token in surname_tokens:
        for variant in _surname_token_variants(token):
            key = variant.casefold()
            if key in seen:
                continue
            seen.add(key)
            candidates.append(variant)
    return candidates


def get_relaxed_lastname_match(llm_fullname: Any, gt_fullname: Any) -> dict[str, Any]:
    """Compute best surname match info using compound/hyphen-aware candidates."""
    llm_candidates = get_surname_candidates(llm_fullname)
    gt_candidates = get_surname_candidates(gt_fullname)

    if llm_candidates and gt_candidates:
        options: list[tuple[int, str, str]] = []
        for llm_candidate in llm_candidates:
            for gt_candidate in gt_candidates:
                options.append(
                    (
                        levenshteinDistance(llm_candidate, gt_candidate),
                        llm_candidate,
                        gt_candidate,
                    )
                )
        best_distance, best_llm, best_gt = min(options, key=lambda item: item[0])
        return {
            "distance": int(best_distance),
            "llm_surname": str(best_llm),
            "gt_surname": str(best_gt),
        }

    if gt_candidates:
        gt_default = gt_candidates[-1]
        return {
            "distance": int(levenshteinDistance("", gt_default)),
            "llm_surname": "",
            "gt_surname": str(gt_default),
        }

    if llm_candidates:
        llm_default = llm_candidates[-1]
        return {
            "distance": int(levenshteinDistance(llm_default, "")),
            "llm_surname": str(llm_default),
            "gt_surname": "",
        }

    return {"distance": 0, "llm_surname": "", "gt_surname": ""}


def _load_results(results_filename: str | Path) -> Dict[str, Any]:
    with open(results_filename, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Results JSON must be an object keyed by image path")
    return payload


def _resolve_doc_filename(raw_filename: Any, *, doc_info_filename: str, images_dir: Optional[str]) -> str:
    filename = str(raw_filename or "").strip()
    path = Path(filename)
    if path.is_absolute():
        return str(path)

    if images_dir:
        return str(Path(images_dir) / path)

    return str(Path(doc_info_filename).parent / path)


def _load_doc_info_df(
    doc_info_filename: str,
    *,
    pages: Optional[Sequence[int]],
    images_dir: Optional[str],
) -> pd.DataFrame:
    df = pd.read_csv(doc_info_filename, dtype=str, keep_default_na=False)
    if not df["page"].str.strip().str.fullmatch(r"[0-9]+").all():
        raise ValueError("Manifest rows require integer page numbers")
    df["page"] = df["page"].astype(int)
    if pages is not None:
        df = df[df["page"].isin(list(pages))]
    df = df.copy()
    df["filename"] = df["filename"].apply(
        lambda item: _resolve_doc_filename(item, doc_info_filename=doc_info_filename, images_dir=images_dir)
    )
    return df


def _lookup_result_entry(
    *,
    results: Dict[str, Any],
    basename_map: Dict[str, Optional[Any]],
    filename: str,
) -> Optional[Any]:
    candidates = [
        filename,
        str(Path(filename)),
        Path(filename).as_posix(),
    ]

    path_obj = Path(filename)
    if path_obj.exists():
        candidates.append(str(path_obj.resolve()))

    for candidate in candidates:
        if candidate in results:
            return results[candidate]

    by_basename = basename_map.get(path_obj.name)
    if by_basename is not None:
        return by_basename
    return None


def _build_basename_index(results: Dict[str, Any]) -> Dict[str, Optional[Any]]:
    basename_map: Dict[str, Optional[Any]] = {}
    for key, value in results.items():
        base = Path(str(key)).name
        if base in basename_map:
            basename_map[base] = None
            continue
        basename_map[base] = value
    return basename_map


def get_llm_ids_and_fullnames(
    results_filename: str | Path | Dict[str, Any],
    doc_info_filename: str = "imgs/q11/doc_info.csv",
    *,
    pages: Optional[Sequence[int]] = (1, 3),
    images_dir: Optional[str] = None,
):
    results = results_filename if isinstance(results_filename, dict) else _load_results(results_filename)
    filenames = get_imagepaths_from_doc_info(
        doc_info_filename,
        images_dir=images_dir,
        pages=pages,
    )
    basename_map = _build_basename_index(results)
    llm_ids = {}
    llm_fullnames = {}
    
    for filename in filenames:
        result_entry = _lookup_result_entry(
            results=results,
            basename_map=basename_map,
            filename=filename,
        )

        if isinstance(result_entry, list) and result_entry:
            first_entry = result_entry[0]
        else:
            first_entry = result_entry

        if isinstance(first_entry, dict) and not any(first_entry.get(key) for key in FAILURE_MARKERS):
            raw_id = first_entry.get("university_id", first_entry.get("ufid", ""))
            raw_name = first_entry.get("student_full_name", "")
            llm_ids[filename] = raw_id if isinstance(raw_id, str) else ""
            llm_fullnames[filename] = raw_name if isinstance(raw_name, str) else ""
        else:
            # Handle missing or empty results
            llm_ids[filename] = ""
            llm_fullnames[filename] = ""
    df_ids = pd.DataFrame(llm_ids.items(), columns=["filename", "llm_id"])
    df_fullnames = pd.DataFrame(
        llm_fullnames.items(), columns=["filename", "llm_fullname"]
    )
    df = pd.merge(df_ids, df_fullnames, on="filename")

    return df


def _labels(ids_filename: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(ids_filename, dtype=str, keep_default_na=False)
    if labels.empty or labels["doc"].eq("").any() or labels["doc"].duplicated().any():
        raise ValueError("Ground truth requires one row per labeled document")
    if not labels["student_id"].str.fullmatch(r"[0-9]{8}").all():
        raise ValueError("Ground truth requires eight ASCII digits per ID")
    if labels["student_full_name"].str.strip().eq("").any():
        raise ValueError("Ground truth requires a name for each labeled document")
    return labels


def get_llm_distances(
    df_llm, doc_info_filename, ids_filename, *, pages=(1, 3), images_dir=None,
):
    """Compare preselected field predictions to each document's own label.

    The default_student benchmark reads IDs from page 3 and surnames from
    page 1. Left joins from the label set retain even entirely missing docs.
    """
    labels = _labels(ids_filename)
    # Portable result lookup falls back to basenames, including predictions
    # saved for other pages. Check uniqueness before selecting pages.
    manifest = _load_doc_info_df(doc_info_filename, pages=None, images_dir=images_dir)
    if manifest["filename"].map(lambda name: Path(name).name).duplicated().any():
        raise ValueError("Manifest basenames must be unique for portable result lookup")
    if pages is not None:
        manifest = manifest[manifest["page"].isin(pages)]
    if manifest.duplicated(["doc", "page"]).any():
        raise ValueError("Manifest must map each document/page to one distinct filename")
    if not manifest["doc"].isin(labels["doc"]).all():
        raise ValueError("Selected manifest pages include a document without ground truth")

    predicted = manifest.merge(df_llm, on="filename", how="left", validate="one_to_one")
    ids = predicted.loc[predicted.page == ID_PAGE, ["doc", "filename", "llm_id"]]
    names = predicted.loc[predicted.page == NAME_PAGE, ["doc", "llm_fullname"]]
    scored = labels.merge(ids, on="doc", how="left", validate="one_to_one")
    scored = scored.merge(names, on="doc", how="left", validate="one_to_one")
    scored["llm_id"] = scored["llm_id"].map(lambda value: value if isinstance(value, str) else "")
    scored["llm_fullname"] = scored["llm_fullname"].map(lambda value: value if isinstance(value, str) else "")
    scored["id_distance"] = [
        levenshteinDistance(pred, truth) for pred, truth in zip(scored.llm_id, scored.student_id)
    ]
    scored["lastname_distance"] = [
        get_relaxed_lastname_match(pred, truth)["distance"]
        for pred, truth in zip(scored.llm_fullname, scored.student_full_name)
    ]
    return scored


def score_documents(
    results: str | Path | Dict[str, Any],
    doc_info_filename: str | Path,
    ids_filename: str | Path,
    *,
    images_dir: Optional[str] = None,
    id_d_cutoff: int = D_CUTOFF,
) -> Dict[str, Any]:
    """Return only aggregates. Every label contributes once to every document metric."""
    raw = results if isinstance(results, dict) else _load_results(results)
    if len(_build_basename_index(raw)) != len(raw):
        raise ValueError("Result basenames must be unique for portable result lookup")
    predictions = get_llm_ids_and_fullnames(raw, doc_info_filename, images_dir=images_dir)
    scored = get_llm_distances(predictions, doc_info_filename, ids_filename, images_dir=images_dir)
    n = len(scored)
    # Keep the historical positional digit convention for nonempty reads.
    # An absent field earns zero digit credit, including on zero-valued labels.
    matching_digits = sum(
        a == b
        for pred, truth in zip(scored.llm_id, scored.student_id) if pred.isascii() and pred.isdigit()
        for a, b in zip(pred[:8].zfill(8), truth)
    )
    detected = (scored.id_distance <= id_d_cutoff) | (scored.lastname_distance == 0)
    return {
        "_scoring_version": SCORING_VERSION,
        "digit_top1": 100 * matching_digits / (8 * n),
        "id_top1": 100 * int((scored.id_distance == 0).sum()) / n,
        "lastname_top1": 100 * int((scored.lastname_distance == 0).sum()) / n,
        "id_avg_lev": float(scored.id_distance.mean()),
        "lastname_avg_lev": float(scored.lastname_distance.mean()),
        "docs_detected": 100 * int(detected.sum()) / n,
        "docs_detected_count": int(detected.sum()),
        "expected_docs_count": n,
        "roster_id_exact_pct": 100 * int(scored.llm_id.isin(scored.student_id).sum()) / n,
        "missing_id_count": int(scored.llm_id.eq("").sum()),
        "missing_name_count": int(scored.llm_fullname.str.strip().eq("").sum()),
    }


def get_roster_distances(
    df_llm,
    doc_info_filename,
    ids_filename,
    *,
    pages: Optional[Sequence[int]] = (1, 3),
    images_dir: Optional[str] = None,
):
    """Diagnostic distances from each page prediction to every roster label."""
    df_filenames = _load_doc_info_df(
        doc_info_filename,
        pages=pages,
        images_dir=images_dir,
    )
    df_llm = df_llm.merge(df_filenames, on="filename")

    df_test = _labels(ids_filename)
    df_test = df_test.drop(columns=["doc"])
    df_test = df_llm.merge(df_test, how="cross")
    # compare IDs
    df_test["llm_id"] = df_test["llm_id"].astype(str)
    df_test["student_id"] = df_test["student_id"].astype(str)
    df_test["id_distance"] = df_test.apply(
        lambda x: levenshteinDistance(x["llm_id"], x["student_id"]), axis=1
    )
    # compare last names with compound/hyphen-aware surname candidates
    lastname_matches = df_test.apply(
        lambda x: get_relaxed_lastname_match(x["llm_fullname"], x["student_full_name"]),
        axis=1,
    )
    df_test["lastname_distance"] = lastname_matches.apply(lambda item: int(item["distance"]))
    n_id_correct = df_test["id_distance"].eq(0).sum()
    n_lastname_correct = df_test["lastname_distance"].eq(0).sum()
    print(f"Roster diagnostic: number of perfect ID matches: {n_id_correct}/{len(df_test)}")
    print(f"Roster diagnostic: number of perfect last name matches: {n_lastname_correct}/{len(df_test)}")
    return df_test


def get_matches(df_test, id_d_cutoff=D_CUTOFF):
    df = df_test[
        (df_test["id_distance"] <= id_d_cutoff) | (df_test["lastname_distance"] == 0)
    ].copy()
    
    df_matching = df.groupby(["doc", "student_id"]).agg(
        {
            "filename": "first",
            "student_id": "first",
            "student_full_name": "first",
            "id_distance": "min",
            "lastname_distance": "min",
        }
    )
    df_matching["found"] = df_matching.apply(
        lambda x: (x["id_distance"] == 0)
        or ((x["id_distance"] <= id_d_cutoff) and (x["lastname_distance"] == 0)),
        axis=1,
    )
    return df_matching


def parse_llm_pipe(
    results_filename,
    doc_info_filename,
    ids_filename,
    store_filename,
    id_d_cutoff=D_CUTOFF,
    pages: Optional[Sequence[int]] = (1, 3),
    images_dir: Optional[str] = None,
):
    """Export a local roster-matching diagnostic for inspection."""
    df_llm = get_llm_ids_and_fullnames(
        results_filename,
        doc_info_filename,
        pages=pages,
        images_dir=images_dir,
    )
    df_test = get_roster_distances(
        df_llm,
        doc_info_filename,
        ids_filename,
        pages=pages,
        images_dir=images_dir,
    )
    df_matching = get_matches(df_test, id_d_cutoff)
    df_matching.to_csv(store_filename, index=False)
    return df_matching


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export local roster candidate matches for inspection.")
    parser.add_argument(
        "--results_fname",
        type=str,
        default="tests/output/qwen2-VL-2B-results.json",
        help="Filename of the results JSON file",
    )
    parser.add_argument(
        "--doc_info_fname",
        type=str,
        default="imgs/q11/doc_info.csv",
        help="Filename of the document info CSV file",
    )
    parser.add_argument(
        "--ids_fname",
        type=str,
        default="tests/data/test_ids.csv",
        help="Filename of the test IDs CSV file",
    )
    parser.add_argument(
        "--store_fname",
        type=str,
        default="tests/output/qwen2-VL-2B-matching_results.csv",
        help="Filename to store the matching results",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Optional images directory for resolving relative filenames in doc_info.csv",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default="1,3",
        help="Comma-separated page numbers to include (default: 1,3)",
    )

    args = parser.parse_args()
    pages = tuple(int(p.strip()) for p in args.pages.split(",") if p.strip())
    df_matching = parse_llm_pipe(
        args.results_fname,
        args.doc_info_fname,
        args.ids_fname,
        args.store_fname,
        pages=pages,
        images_dir=args.images_dir,
    )
    print(f"Wrote {len(df_matching)} roster candidate matches.")
