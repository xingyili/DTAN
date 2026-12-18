from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import joblib
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error

SCRIPT_DIR = Path(__file__).resolve().parent
DTAN_CODE_DIR = SCRIPT_DIR
DATASET_DIR_DEFAULT = SCRIPT_DIR / "data" / "dataset0722"
METADATA_DIR_DEFAULT = SCRIPT_DIR / "metadata"
WHO_DIR_DEFAULT = SCRIPT_DIR / "data" / "who"
WEIGHTS_ROOT_DEFAULT = SCRIPT_DIR / "saved_models" / "seasonal"
AE_CSV_DEFAULT = SCRIPT_DIR / "metadata" / "ae_model_64.csv"
RESULT_ROOT_DEFAULT = SCRIPT_DIR / "results" / "coverage"

SUBTYPE_FILES = {
    "H1": {"ha": "H1N1_N2_HA_syed.csv", "hi": "H1N1_N2_HI_syed.csv",
           "metadata": "H1_matched_metadata.csv", "who": "H1N1_vaccine_sequences.csv",
           "fasta": "H1N1_N2.fasta"},
    "H3": {"ha": "H3N2_full_HA_syed.csv", "hi": "H3N2_full_HI_syed.csv",
           "metadata": "H3_matched_metadata.csv", "who": "H3N2_vaccine_sequences.csv",
           "fasta": "H3N2_full.fasta"},
}
SEQ_LEN = {"H1": 326, "H3": 328}
D_MODEL = 64
IN_CHANNELS = 64
NHT_THRESHOLD = 2.0
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

WINDOW_COLUMNS = [
    "window_label", "subtype", "year", "hemisphere", "decision_cutoff",
    "candidate_start", "candidate_end", "selection_target_start", "selection_target_end",
    "evaluation_start", "evaluation_end", "candidate_count", "candidate_unique_sequences",
    "selection_target_count", "selection_target_unique_sequences",
    "evaluation_target_count", "evaluation_target_unique_sequences",
    "who_north_available", "who_south_available",
    "selection_checkpoint", "evaluator_checkpoint",
]
RECOMMENDATION_COLUMNS = [
    "window_label", "subtype", "year", "hemisphere", "decision_cutoff",
    "candidate_count", "selection_target_count", "evaluation_target_count",
    "n_candidates_with_positive_selection_coverage",
    "dtan_recommended_name", "dtan_recommended_date",
    "dtan_selection_coverage", "dtan_selection_avg_distance",
    "who_hemisphere", "who_name",
    "n_evaluators", "primary_evaluator",
    "dtan_evaluation_coverage_primary", "dtan_evaluation_avg_distance_primary",
    "dtan_evaluation_coverage_mean", "dtan_evaluation_coverage_std",
    "dtan_evaluation_coverage_min", "dtan_evaluation_coverage_max",
    "who_evaluation_coverage_primary", "who_evaluation_avg_distance_primary",
    "who_evaluation_coverage_mean", "who_evaluation_coverage_std",
    "who_evaluation_coverage_min", "who_evaluation_coverage_max",
    "selection_checkpoint",
]
COVERAGE_COLUMNS = [
    "window_label", "subtype", "method", "strain_name", "evaluator", "is_primary_evaluator",
    "coverage_rate", "avg_distance",
    "threshold", "evaluation_target_count", "unique_target_sequences",
    "real_pair_count", "imputed_pair_count", "skipped_pair_count", "evaluation_source",
    "evaluator_checkpoint",
]
THRESHOLD_SWEEP_COLUMNS = [
    "window_label", "method", "strain_name", "evaluator", "threshold", "coverage_rate", "avg_distance",
]
EVALUATOR_SUMMARY_COLUMNS = [
    "window_label", "subtype", "method", "strain_name", "n_evaluators",
    "coverage_mean", "coverage_std", "coverage_median", "coverage_min", "coverage_max",
    "avg_distance_mean", "avg_distance_std", "avg_distance_min", "avg_distance_max",
    "primary_evaluator", "primary_coverage_rate", "primary_avg_distance",
]
EVALUATOR_QUALITY_COLUMNS = [
    "evaluator", "checkpoint", "pair_filter", "n_pairs", "available_pairs", "cutoff",
    "pearson", "spearman", "mae", "mean_true", "mean_predicted",
    "coverage_true", "coverage_predicted",
]
PAIR_LEVEL_COLUMNS = [
    "window_label", "method", "evaluator", "candidate_name", "target_name", "target_date",
    "target_weight", "distance", "distance_source", "covered",
]
SANITY_COLUMNS = ["pair_index", "at_name", "sr_name", "true_distance", "predicted_distance"]


@dataclass(frozen=True)
class SeasonWindow:
    window_label: str
    subtype: str
    year: int
    hemisphere: str
    decision_cutoff: date
    candidate_start: date
    candidate_end: date
    selection_target_start: date
    selection_target_end: date
    evaluation_start: date
    evaluation_end: date


@dataclass
class RunConfig:
    subtype: str
    seasons: List[str]
    candidate_years: int
    result_root: Path
    dataset_dir: Path
    metadata_path: Path
    ha_path: Path
    hi_path: Path
    pool_source: str
    pool_fastas: List[Path]
    who_csv_path: Path
    weights_root: Path
    weights_group: str
    selection_checkpoint: Optional[Path]
    evaluator_checkpoint: Optional[Path]
    evaluator_season: Optional[str]
    evaluators: Optional[List[str]]
    who_hemisphere: str
    with_oracle: bool
    ae_csv: Path
    threshold: float
    batch_size: int
    device: str
    sanity_pairs: int
    diagnostic_pairs: int
    evaluation_source: str
    thresholds: List[float]
    candidate_coverage: bool
    candidate_coverage_limit: Optional[int]
    candidate_min_identity: float
    max_candidates: Optional[int]
    year_fallback: bool
    dry_run: bool
    overwrite: bool
    list_checkpoints: bool


def parse_season(text: str) -> Tuple[int, str]:
    match = re.fullmatch(r"(\d{4})[_-]?(NH|SH|nh|sh)", str(text).strip())
    if not match:
        raise argparse.ArgumentTypeError(f"season must look like 2014_NH / 2014NH, got {text!r}")
    return int(match.group(1)), match.group(2).upper()


def parse_args(argv: Optional[Sequence[str]] = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="DTAN NHT vaccine recommendation for a single influenza season.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--subtype", choices=["H1", "H3"], default=None,
                        help="data subtype (required unless --list-checkpoints)")
    parser.add_argument("--seasons", nargs="+", default=None,
                        help="one or more seasons, e.g. 2014_NH 2012_NH (required unless --list-checkpoints)")
    parser.add_argument("--candidate-years", type=int, choices=[1, 3], default=1,
                        help="width of the candidate window in years (1 = previous 12 months)")
    parser.add_argument("--result-root", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR_DEFAULT)
    parser.add_argument("--pool-source", choices=["fasta", "ha_table"], default="fasta",
                        help="candidate/selection/evaluation strain pool: all_seq/*.fasta (default, same as the "
                             "reference VirPLM protocol) or the HI-linked, sequence-collapsed HA table")
    parser.add_argument("--pool-fasta", type=Path, nargs="+", default=None,
                        help="explicit FASTA file(s) for --pool-source fasta "
                             "(default: <dataset-dir>/all_seq/<SUBTYPE>.fasta)")
    parser.add_argument("--metadata", type=Path, default=None,
                        help="matched metadata csv (default: metadata/<SUBTYPE>_matched_metadata.csv)")
    parser.add_argument("--who-csv", type=Path, default=None,
                        help="WHO vaccine sequence csv (default: data/who/<SUBTYPE>*_vaccine_sequences.csv)")
    parser.add_argument("--weights-root", type=Path, default=WEIGHTS_ROOT_DEFAULT,
                        help="directory holding H1/ H3/ trees, or the results.zip itself")
    parser.add_argument("--weights-group", default="NHT",
                        help="sub-directory under <subtype>/ holding season checkpoints (default NHT)")
    parser.add_argument("--selection-checkpoint", type=Path, default=None,
                        help="[selection stage] explicit finetuned_best.pt for ranking candidates")
    evaluator_options = parser.add_mutually_exclusive_group()
    evaluator_options.add_argument("--evaluator-checkpoint", type=Path, default=None,
                                   help="[evaluation stage] path to the separately trained postseason checkpoint")
    evaluator_options.add_argument("--evaluator-season", default=None,
                                   help="[evaluation stage] explicitly select a postseason checkpoint by season label")
    evaluator_options.add_argument("--evaluators", nargs="+", default=None,
                                   help="[sensitivity analysis] explicit evaluator season list, "
                                        "with the primary evaluator listed first")
    parser.add_argument("--who-hemisphere", choices=["match", "NH", "SH", "both"], default="match",
                        help="which WHO recommendation(s) to evaluate: 'match' (default) = the window hemisphere only")
    parser.add_argument("--ae-csv", type=Path, default=AE_CSV_DEFAULT,
                        help="64-d amino-acid embedding table saved by AeFeature.encode_aa")
    parser.add_argument("--threshold", type=float, default=NHT_THRESHOLD,
                        help="NHT coverage threshold; a target is covered when predicted distance < threshold")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[1.0, 1.5, 2.0, 2.5, 3.0],
                        help="extra thresholds for the coverage sensitivity sweep (no extra model calls)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto",
                        help="auto (cuda:0 when available, else cpu), cpu, cuda:0, ...")
    parser.add_argument("--evaluation-source", choices=["real_first", "evaluator_only", "real_only"],
                        default="real_first",
                        help="how evaluation-stage distances are obtained: real NHT when available then the "
                             "evaluator model (default, VirPLM-compatible), evaluator only, or real NHT pairs only")
    parser.add_argument("--sanity-pairs", type=int, default=200,
                        help="number of real NHT pairs (< decision cutoff) used for a model sanity check; 0 disables")
    parser.add_argument("--diagnostic-pairs", type=int, default=200,
                        help="number of real NHT pairs (>= decision cutoff, i.e. genuinely unseen strains) used to "
                             "report out-of-period extrapolation quality; 0 disables")
    parser.add_argument("--candidate-min-identity", type=float, default=0.90,
                        help="drop candidate strains whose median sequence identity to the selection targets is "
                             "below this value (default 0.90). This removes non-seasonal H3 records such as swine-"
                             "origin H3N2v, which are ~15%% divergent and are not legitimate vaccine candidates. "
                             "Set 0 to disable.")
    parser.add_argument("--candidate-coverage", action=argparse.BooleanOptionalAction, default=True,
                        help="evaluate EVERY candidate strain against the target-season strains with the primary "
                             "evaluator and record the full coverage table (default: on)")
    parser.add_argument("--candidate-coverage-limit", type=int, default=None,
                        help="debug helper: only score the first N candidate sequences for that table")
    parser.add_argument("--max-candidates", type=int, default=None,
                        help="debug helper: only rank the first N unique candidate sequences")
    parser.add_argument("--with-oracle", action="store_true",
                        help="also evaluate the best candidate from the same selection pool using target-season data")
    parser.add_argument("--no-year-fallback", action="store_true",
                        help="drop strains without metadata date instead of falling back to July 1st of the HA year")
    parser.add_argument("--no-reverse-lookup", action="store_true",
                        help="accepted for compatibility; measured NHT uses the antigen/antiserum direction only")
    parser.add_argument("--dry-run", action="store_true",
                        help="build windows, pools and inventories without loading any model")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-checkpoints", action="store_true",
                        help="print season checkpoints found under --weights-root and exit")
    args = parser.parse_args(argv)
    if not args.list_checkpoints and (args.subtype is None or args.seasons is None):
        parser.error("--subtype and --seasons are required unless --list-checkpoints is used")

    files = SUBTYPE_FILES[args.subtype] if args.subtype else {"ha": None, "hi": None, "metadata": None,
                                                                 "who": None, "fasta": None}
    dataset_dir = args.dataset_dir.expanduser().resolve()
    season_list = ["%d_%s" % parse_season(s) for s in (args.seasons or [])]
    result_root = (args.result_root if args.result_root is not None else
                   RESULT_ROOT_DEFAULT / f"{args.subtype or 'ALL'}_{'-'.join(season_list) or 'list'}"
                   ).expanduser().resolve()
    return RunConfig(
        subtype=args.subtype,
        seasons=season_list,
        candidate_years=args.candidate_years,
        result_root=result_root,
        dataset_dir=dataset_dir,
        metadata_path=(args.metadata if args.metadata is not None
                       else METADATA_DIR_DEFAULT / (files["metadata"] or "")).expanduser().resolve(),
        ha_path=dataset_dir / (files["ha"] or ""),
        hi_path=dataset_dir / (files["hi"] or ""),
        pool_source=str(args.pool_source),
        pool_fastas=([p.expanduser().resolve() for p in args.pool_fasta] if args.pool_fasta
                     else [dataset_dir / "all_seq" / (files["fasta"] or "")]),
        who_csv_path=(args.who_csv if args.who_csv is not None
                      else WHO_DIR_DEFAULT / (files["who"] or "")).expanduser().resolve(),
        weights_root=args.weights_root.expanduser().resolve(),
        weights_group=args.weights_group,
        selection_checkpoint=(args.selection_checkpoint.expanduser().resolve()
                              if args.selection_checkpoint is not None else None),
        evaluator_checkpoint=(args.evaluator_checkpoint.expanduser().resolve()
                              if args.evaluator_checkpoint is not None else None),
        evaluator_season=("%d_%s" % parse_season(args.evaluator_season)) if args.evaluator_season else None,
        evaluators=[("%d_%s" % parse_season(s)) for s in args.evaluators] if args.evaluators else None,
        who_hemisphere=str(args.who_hemisphere),
        with_oracle=bool(args.with_oracle),
        ae_csv=args.ae_csv.expanduser().resolve(),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        device=str(args.device),
        sanity_pairs=int(args.sanity_pairs),
        diagnostic_pairs=int(args.diagnostic_pairs),
        evaluation_source=str(args.evaluation_source),
        thresholds=sorted({float(t) for t in args.thresholds} | {float(args.threshold)}),
        candidate_coverage=bool(args.candidate_coverage),
        candidate_coverage_limit=args.candidate_coverage_limit,
        candidate_min_identity=float(args.candidate_min_identity),
        max_candidates=args.max_candidates,
        year_fallback=not args.no_year_fallback,
        dry_run=bool(args.dry_run),
        overwrite=bool(args.overwrite),
        list_checkpoints=bool(args.list_checkpoints),
    )


def setup_logger(result_root: Path) -> logging.Logger:
    (result_root / "logs").mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dtan_vaccine_recommendation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (logging.FileHandler(result_root / "logs" / "run.log", encoding="utf-8", mode="w"),
                    logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def ensure_output_dirs(result_root: Path) -> None:
    for rel in ["logs", "recommendations/candidate_rankings", "coverage/pair_level", "sanity_check"]:
        (result_root / rel).mkdir(parents=True, exist_ok=True)


def config_to_jsonable(cfg: RunConfig) -> dict:
    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value

    return {key: convert(value) for key, value in asdict(cfg).items()}


class CheckpointSource:

    def __init__(self, root: Path):
        self.root = root
        if root.is_dir():
            self._zip = None
            self._names = [p.relative_to(root).as_posix() for p in root.rglob("*.pt")]
        elif root.is_file() and zipfile.is_zipfile(root):
            self._zip = zipfile.ZipFile(root)
            self._names = [n for n in self._zip.namelist() if n.endswith("finetuned_best.pt")]
        else:
            raise FileNotFoundError(f"--weights-root must be a directory or a zip archive; got {root}")

    def available(self, subtype: str, group: str) -> Dict[str, str]:
        prefix = f"{subtype}/{group}/"
        out = {}
        for name in self._names:
            if name.startswith(prefix) and name.endswith("/finetuned_best.pt"):
                season = name[len(prefix):-len("/finetuned_best.pt")]
                out[season] = name
        return dict(sorted(out.items()))

    def describe(self, subtype: str, group: str, season: str) -> str:
        prefix = f"{subtype}/{group}/{season}/finetuned_best.pt"
        if self._zip is not None:
            if prefix not in self._names:
                raise FileNotFoundError(
                    f"checkpoint {prefix} not found in {self.root}; available: "
                    f"{', '.join(self.available(subtype, group)) or '(none)'}"
                )
            return f"{self.root}::{prefix}"
        path = self.root / prefix
        if not path.is_file():
            raise FileNotFoundError(
                f"checkpoint {path} not found; available: "
                f"{', '.join(self.available(subtype, group)) or '(none)'}"
            )
        return str(path)

    def read_bytes(self, subtype: str, group: str, season: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(self.describe(subtype, group, season).split("::", 1)[1])
        return Path(self.describe(subtype, group, season)).read_bytes()

    def load_name_encoder(self, checkpoint_path: str, role: str):
        archive_prefix = f"{self.root}::"
        if self._zip is not None and checkpoint_path.startswith(archive_prefix):
            member = PurePosixPath(checkpoint_path.removeprefix(archive_prefix))
            encoder = member.with_name(f"{member.stem}_{role}_ohe.joblib").as_posix()
            try:
                encoder_bytes = self._zip.read(encoder)
            except KeyError as exc:
                raise FileNotFoundError(
                    f"Missing fitted name encoder {archive_prefix}{encoder} for {checkpoint_path}"
                ) from exc
            return joblib.load(io.BytesIO(encoder_bytes)), f"{archive_prefix}{encoder}"
        weights = Path(checkpoint_path)
        encoder = weights.with_name(f"{weights.stem}_{role}_ohe.joblib")
        if not encoder.is_file():
            raise FileNotFoundError(f"Missing fitted name encoder {encoder} for {checkpoint_path}")
        return joblib.load(encoder), str(encoder)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()


def resolve_checkpoints(
    cfg: RunConfig, source: CheckpointSource, window: SeasonWindow, logger: logging.Logger
) -> Tuple[str, List[str], int]:
    if cfg.selection_checkpoint is not None:
        if not cfg.selection_checkpoint.is_file():
            raise FileNotFoundError(f"--selection-checkpoint does not exist: {cfg.selection_checkpoint}")
        selection = str(cfg.selection_checkpoint)
    else:
        path = source.describe(cfg.subtype, cfg.weights_group, window.window_label)
        selection = f"{cfg.subtype}|{cfg.weights_group}|{window.window_label}|{path}"

    available = source.available(cfg.subtype, cfg.weights_group)
    if cfg.evaluator_checkpoint is not None:
        if not cfg.evaluator_checkpoint.is_file():
            raise FileNotFoundError(f"--evaluator-checkpoint does not exist: {cfg.evaluator_checkpoint}")
        evaluators = [str(cfg.evaluator_checkpoint)]
    elif cfg.evaluators:
        missing = [season for season in cfg.evaluators if season not in available]
        if missing:
            raise FileNotFoundError(
                f"--evaluators not available for {cfg.subtype}/{cfg.weights_group}: {missing}; "
                f"available: {', '.join(available)}"
            )
        evaluators = [f"{cfg.subtype}|{cfg.weights_group}|{season}|{source.describe(cfg.subtype, cfg.weights_group, season)}"
                      for season in cfg.evaluators]
    elif cfg.evaluator_season is not None:
        path = source.describe(cfg.subtype, cfg.weights_group, cfg.evaluator_season)
        evaluators = [f"{cfg.subtype}|{cfg.weights_group}|{cfg.evaluator_season}|{path}"]
    else:
        raise ValueError(
            f"{window.window_label}: specify the separately trained postseason checkpoint with "
            "--evaluator-checkpoint or --evaluator-season, or list evaluators with --evaluators."
        )

    selection_digest = checkpoint_digest(cfg, source, selection)
    for evaluator in evaluators:
        if checkpoint_digest(cfg, source, evaluator) == selection_digest:
            raise ValueError(
                f"{window.window_label}: evaluator {evaluator} is identical to the selection checkpoint. "
                "Use the separately trained postseason checkpoint."
            )

    primary = 0
    logger.info("selection checkpoint : %s", selection)
    logger.info("evaluators (%d)        : %s", len(evaluators),
                ", ".join(evaluator_label(e) for e in evaluators))
    logger.info("primary evaluator    : %s", evaluator_label(evaluators[primary]))
    return selection, evaluators, primary


def checkpoint_digest(cfg: RunConfig, source: CheckpointSource, label: str) -> bytes:
    if label.startswith(f"{cfg.subtype}|"):
        _, group, season, _ = label.split("|", 3)
        return hashlib.sha256(source.read_bytes(cfg.subtype, group, season)).digest()
    with Path(label).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def evaluator_label(label: str) -> str:
    if label.startswith(tuple(f"{s}|" for s in ("H1", "H3"))):
        parts = label.split("|", 3)
        if len(parts) >= 3:
            return parts[2]
    return Path(label).parent.name or Path(label).name


def load_state_dict(cfg: RunConfig, source: CheckpointSource, label: str) -> Dict[str, object]:
    import torch

    if label.startswith(f"{cfg.subtype}|"):
        _, group, season, _ = label.split("|", 3)
        checkpoint = io.BytesIO(source.read_bytes(cfg.subtype, group, season))
    else:
        checkpoint = label
    try:
        return torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        if hasattr(checkpoint, "seek"):
            checkpoint.seek(0)
        return torch.load(checkpoint, map_location="cpu")


def build_window(subtype: str, year: int, hemisphere: str, candidate_years: int) -> SeasonWindow:
    if hemisphere == "NH":
        decision_cutoff = date(year, 2, 1)
        candidate_start = date(year - candidate_years, 2, 1)
        selection_target_start = date(year - 1, 9, 1)
        evaluation_start = date(year, 10, 1)
        evaluation_end = date(year + 1, 4, 1)
    elif hemisphere == "SH":
        decision_cutoff = date(year, 9, 1)
        candidate_start = date(year - candidate_years, 9, 1)
        selection_target_start = date(year, 2, 1)
        evaluation_start = date(year, 4, 1)
        evaluation_end = date(year, 10, 1)
    else:
        raise ValueError(hemisphere)
    return SeasonWindow(
        window_label=f"{year}_{hemisphere}",
        subtype=subtype,
        year=year,
        hemisphere=hemisphere,
        decision_cutoff=decision_cutoff,
        candidate_start=candidate_start,
        candidate_end=decision_cutoff,
        selection_target_start=selection_target_start,
        selection_target_end=decision_cutoff,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
    )


def build_windows(cfg: RunConfig) -> List[SeasonWindow]:
    return [build_window(cfg.subtype, *parse_season(season), cfg.candidate_years) for season in cfg.seasons]


def parse_collection_date(value: object) -> Optional[Tuple[date, str]]:
    text = str(value).strip()
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        y, m, d = map(int, match.groups())
        return date(y, m, d), "metadata_day"
    match = re.fullmatch(r"(\d{4})-(\d{2})", text)
    if match:
        y, m = map(int, match.groups())
        return date(y, m, 15), "metadata_month_midpoint"
    match = re.fullmatch(r"(\d{4})", text)
    if match:
        return date(int(match.group(1)), 7, 1), "metadata_year_midpoint"
    return None


def normalize_full_header(name: object) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def normalize_name(name: object) -> str:
    return normalize_full_header(name).split("|")[0].strip()


@dataclass(frozen=True)
class MetadataDateResolver:
    exact: Dict[str, Tuple[date, str]]
    unambiguous_base: Dict[str, Tuple[date, str]]

    def resolve(self, name: object) -> Optional[Tuple[date, str]]:
        hit = self.exact.get(normalize_full_header(name))
        if hit is not None:
            return hit
        return self.unambiguous_base.get(normalize_name(name))

    def __len__(self) -> int:
        return len(self.exact)


def load_metadata_dates(path: Path) -> MetadataDateResolver:
    df = pd.read_csv(path)
    missing = {"header", "Collection_Date"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    exact: Dict[str, Tuple[date, str]] = {}
    base_votes: Dict[str, Dict[date, Tuple[date, str]]] = defaultdict(dict)
    for row in df.itertuples(index=False):
        parsed = parse_collection_date(getattr(row, "Collection_Date"))
        if parsed is None:
            continue
        header = getattr(row, "header")
        exact.setdefault(normalize_full_header(header), parsed)
        base_votes[normalize_name(header)].setdefault(parsed[0], parsed)
    unambiguous = {k: next(iter(v.values())) for k, v in base_votes.items() if len(v) == 1}
    return MetadataDateResolver(exact=exact, unambiguous_base=unambiguous)


def year_midpoint(year: object) -> Tuple[date, str]:
    return date(int(year), 7, 1), "ha_year_midpoint"


def infer_year_from_header(header: str) -> Optional[str]:
    match = re.search(r"/(\d{4})(?:\b|\s|\||$)", header)
    return match.group(1) if match else None


def load_sequence_records(cfg: RunConfig, resolver: MetadataDateResolver, logger: logging.Logger) -> List[dict]:
    if cfg.pool_source == "fasta":
        return load_sequence_records_from_fasta(cfg, resolver, logger)
    return load_sequence_records_from_ha_table(cfg, resolver, logger)


def load_sequence_records_from_fasta(cfg: RunConfig, resolver: MetadataDateResolver,
                                    logger: logging.Logger) -> List[dict]:
    expected_len = SEQ_LEN[cfg.subtype]
    records: List[dict] = []
    stats = defaultdict(int)
    for fasta_path in cfg.pool_fastas:
        header: Optional[str] = None
        chunks: List[str] = []
        with open(fasta_path, "r", encoding="utf-8", errors="ignore") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if header is not None:
                        stats["records"] += 1
                        _add_fasta_record(records, stats, header, "".join(chunks), resolver,
                                          expected_len, cfg.year_fallback)
                    header = line[1:].strip()
                    chunks = []
                else:
                    chunks.append(line)
            if header is not None:
                stats["records"] += 1
                _add_fasta_record(records, stats, header, "".join(chunks), resolver,
                                  expected_len, cfg.year_fallback)
        logger.info("FASTA pool %s: cumulative usable records %d", fasta_path.name, len(records))
    logger.info("FASTA pool total: %d records read -> %d usable (%.1f%% metadata dates)",
                stats["records"], len(records),
                100.0 * (len(records) - stats["date_from_header_year_fallback"]) / max(1, len(records)))
    for key, value in sorted(stats.items()):
        logger.info("  %s: %d", key, value)
    return records


def _add_fasta_record(records: List[dict], stats: Dict[str, int], header: str, sequence: str,
                      resolver: MetadataDateResolver, expected_len: int, year_fallback: bool) -> None:
    if len(sequence) != expected_len:
        stats["dropped_wrong_length"] += 1
        return
    resolved = resolver.resolve(header)
    if resolved is not None:
        collection_date, date_source = resolved
    elif year_fallback:
        year = infer_year_from_header(header)
        if year is None:
            stats["dropped_no_date"] += 1
            return
        collection_date, date_source = year_midpoint(year)
        stats["date_from_header_year_fallback"] += 1
    else:
        stats["dropped_no_date"] += 1
        return
    records.append({
        "index": len(records),
        "name": header,
        "name_key": normalize_name(header),
        "sequence": sequence,
        "collection_date": collection_date,
        "date_source": date_source,
    })


def load_sequence_records_from_ha_table(cfg: RunConfig, resolver: MetadataDateResolver,
                                       logger: logging.Logger) -> List[dict]:
    ha = pd.read_csv(cfg.ha_path)
    missing = {"index", "name", "year", "seq"} - set(ha.columns)
    if missing:
        raise ValueError(f"{cfg.ha_path} missing columns: {sorted(missing)}")
    expected_len = SEQ_LEN[cfg.subtype]
    records: List[dict] = []
    stats = defaultdict(int)
    for row in ha.itertuples(index=False):
        sequence = str(getattr(row, "seq"))
        if len(sequence) != expected_len:
            stats["dropped_wrong_length"] += 1
            continue
        resolved = resolver.resolve(getattr(row, "name"))
        if resolved is not None:
            collection_date, date_source = resolved
        elif cfg.year_fallback:
            collection_date, date_source = year_midpoint(getattr(row, "year"))
            stats["date_from_year_fallback"] += 1
        else:
            stats["dropped_no_date"] += 1
            continue
        records.append({
            "index": int(getattr(row, "index")),
            "name": str(getattr(row, "name")),
            "name_key": normalize_name(getattr(row, "name")),
            "sequence": sequence,
            "collection_date": collection_date,
            "date_source": date_source,
        })
    logger.info("HA table %s: %d rows -> %d usable records", cfg.ha_path.name, len(ha), len(records))
    for key, value in sorted(stats.items()):
        logger.info("  %s: %d", key, value)
    return records


def records_in_interval(records: Sequence[dict], start: date, end: date) -> List[dict]:
    return [r for r in records if start <= r["collection_date"] < end]


def dedupe_weighted_by_sequence(records: Sequence[dict]) -> List[dict]:
    grouped: Dict[str, dict] = {}
    ordered = sorted(records, key=lambda r: (r["collection_date"], r["name"], r["sequence"], r["date_source"]))
    for record in ordered:
        sequence = record["sequence"]
        if sequence not in grouped:
            grouped[sequence] = dict(record)
            grouped[sequence]["weight"] = 0
            grouped[sequence]["sequence_count"] = 0
            grouped[sequence]["sequence_key"] = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
        grouped[sequence]["weight"] += 1
        grouped[sequence]["sequence_count"] += 1
    return list(grouped.values())


def load_nht_pairs(cfg: RunConfig, resolver: MetadataDateResolver, logger: logging.Logger) -> pd.DataFrame:
    ha_records = load_sequence_records_from_ha_table(cfg, resolver, logger)
    hi = pd.read_csv(cfg.hi_path)
    missing = {"at_index", "sr_index", "NHT_distance"} - set(hi.columns)
    if missing:
        raise ValueError(f"{cfg.hi_path} missing columns: {sorted(missing)}")
    hi = hi[hi["NHT_distance"].notna()].copy()
    by_index = {r["index"]: r for r in ha_records}
    rows = []
    dropped = 0
    for row in hi.itertuples(index=False):
        at = by_index.get(int(getattr(row, "at_index")))
        sr = by_index.get(int(getattr(row, "sr_index")))
        if at is None or sr is None:
            dropped += 1
            continue
        rows.append({
            "at_index": at["index"], "sr_index": sr["index"],
            "at_name": at["name"], "sr_name": sr["name"],
            "at_key": at["name_key"], "sr_key": sr["name_key"],
            "at_seq": at["sequence"], "sr_seq": sr["sequence"],
            "at_date": at["collection_date"], "sr_date": sr["collection_date"],
            "distance": float(getattr(row, "NHT_distance")),
        })
    pairs = pd.DataFrame(rows, columns=[
        "at_index", "sr_index", "at_name", "sr_name", "at_key", "sr_key",
        "at_seq", "sr_seq", "at_date", "sr_date", "distance",
    ])
    pairs.attrs["dropped_pairs"] = dropped
    logger.info("real NHT pairs: %d kept, %d dropped (HA-table indices not usable)", len(pairs), dropped)
    return pairs


@dataclass(frozen=True)
class RealDistanceLookup:
    by_pair: Dict[Tuple[str, str, str, str], float]

    def get(self, candidate: dict, target: dict) -> Optional[float]:
        return self.by_pair.get((
            normalize_name(target["name"]), normalize_name(candidate["name"]),
            target["sequence"], candidate["sequence"],
        ))


def build_real_distance_lookup(pairs: pd.DataFrame) -> RealDistanceLookup:
    by_pair = {}
    for row in pairs.itertuples(index=False):
        by_pair.setdefault((row.at_key, row.sr_key, row.at_seq, row.sr_seq), float(row.distance))
    return RealDistanceLookup(by_pair)


def load_who_recommendations(path: Path, expected_len: int, logger: logging.Logger) -> Dict[int, Dict[str, dict]]:
    df = pd.read_csv(path)
    missing = {"Vaccines_name", "year", "sequence"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    hemi_col = next((c for c in df.columns if c.lower() in {"hemisphere", "hemi"}), None)
    out: Dict[int, Dict[str, dict]] = defaultdict(dict)
    if hemi_col is not None:
        for row in df.itertuples(index=False):
            text = str(getattr(row, hemi_col)).strip().upper()
            hemi = "NH" if text in {"NH", "NORTH", "NORTHERN"} else "SH" if text in {"SH", "SOUTH", "SOUTHERN"} else None
            if hemi:
                out[int(row.year)][hemi] = {"name": str(row.Vaccines_name), "sequence": str(row.sequence)}
    else:
        for year, block in df.groupby("year", sort=True):
            entries = block.reset_index(drop=True)
            for hemi, position in (("NH", 0), ("SH", 1)):
                if len(entries) > position:
                    row = entries.iloc[position]
                    out[int(year)][hemi] = {"name": str(row["Vaccines_name"]), "sequence": str(row["sequence"])}
    bad = [(y, h) for y, hemi in out.items() for h, rec in hemi.items() if len(rec["sequence"]) != expected_len]
    if bad:
        logger.warning("WHO sequences with unexpected length (expected %d): %s", expected_len, bad[:5])
    return {y: dict(v) for y, v in out.items()}


def who_to_record(entry: Optional[dict]) -> Optional[dict]:
    if not entry:
        return None
    return {
        "name": str(entry["name"]),
        "sequence": str(entry["sequence"]),
        "collection_date": date(1900, 1, 1),
        "date_source": "who",
        "weight": 1,
        "sequence_count": 1,
    }


class EmbeddingTable:

    def __init__(self, csv_path: Path):
        df = pd.read_csv(csv_path)
        if df.shape != (D_MODEL, len(AA_LIST)):
            raise ValueError(f"{csv_path} must be {D_MODEL}x{len(AA_LIST)} (rows=embedding dims, cols=amino acids); "
                             f"got {df.shape}")
        if set(df.columns) != set(AA_LIST):
            raise ValueError(f"{csv_path} columns must be the 20 standard amino acids; got {list(df.columns)}")
        self.matrix = df[AA_LIST].to_numpy(dtype=np.float32).T
        self.lut = {aa: self.matrix[i] for i, aa in enumerate(AA_LIST)}
        self._cache: Dict[str, np.ndarray] = {}

    def encode(self, sequence: str, seq_len: int) -> np.ndarray:
        cached = self._cache.get(sequence)
        if cached is not None:
            return cached
        array = np.zeros((D_MODEL, seq_len), dtype=np.float32)
        for position, char in enumerate(sequence[:seq_len]):
            vector = self.lut.get(char)
            if vector is not None:
                array[:, position] = vector
        self._cache[sequence] = array
        return array


def _patch_encoder_forward(model, torch_module) -> None:
    for encoder in (model.encoder1, model.encoder2):
        stack = getattr(encoder, "enc", None)
        if stack is None or not hasattr(stack, "layers"):
            continue

        def forward(x, key_padding_mask=None, return_attn=False, _stack=stack):
            for layer in _stack.layers:
                x = layer(x, src_key_padding_mask=key_padding_mask)
            if return_attn:
                return x, []
            return x

        encoder.forward = forward


class DtanPairScorer:

    def __init__(self, cfg: RunConfig, checkpoint_label: str, source: CheckpointSource,
                 embeddings: EmbeddingTable, logger: logging.Logger):
        if str(DTAN_CODE_DIR) not in sys.path:
            sys.path.insert(0, str(DTAN_CODE_DIR))
        import torch
        from src.model import TransformerModelConfig, TransformerPairModel

        self.torch = torch
        self.cfg = cfg
        self.label = checkpoint_label
        self.embeddings = embeddings
        self.seq_len = SEQ_LEN[cfg.subtype]
        if cfg.device in {"auto", ""}:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg.device)
        self.logger = logger

        state = load_state_dict(cfg, source, checkpoint_label)
        self.pooled_dim = int(state["head.0.weight"].shape[1])
        self.meta_dim = self.pooled_dim - 2 * D_MODEL
        pos_len = int(state["pos1.pos.weight"].shape[0])
        if pos_len != self.seq_len:
            raise ValueError(
                f"checkpoint positional embedding expects length {pos_len}, but {cfg.subtype} sequences are "
                f"{self.seq_len} aa long -- wrong subtype/checkpoint pairing?"
            )
        if self.meta_dim < 0:
            raise ValueError(f"unexpected head input dimension {self.pooled_dim} for d_model={D_MODEL}")

        checkpoint_path = (
            checkpoint_label.split("|", 3)[3] if checkpoint_label.startswith(f"{cfg.subtype}|")
            else checkpoint_label
        )
        self.at_ohe, at_encoder_path = source.load_name_encoder(checkpoint_path, "at")
        self.sr_ohe, sr_encoder_path = source.load_name_encoder(checkpoint_path, "sr")
        for encoder, path in ((self.at_ohe, at_encoder_path), (self.sr_ohe, sr_encoder_path)):
            if getattr(encoder, "handle_unknown", None) != "ignore" or getattr(encoder, "n_features_in_", None) != 1:
                raise ValueError(f"Expected a fitted single-column name encoder with handle_unknown='ignore': {path}")
        at_dim = len(self.at_ohe.get_feature_names_out())
        sr_dim = len(self.sr_ohe.get_feature_names_out())
        if at_dim + sr_dim != self.meta_dim:
            raise ValueError(
                f"Name encoder dimensions ({at_dim} + {sr_dim}) do not match the "
                f"checkpoint metadata dimension ({self.meta_dim}): {checkpoint_label}"
            )
        logger.info("fitted name encoders: at=%s | sr=%s", at_encoder_path, sr_encoder_path)

        args = SimpleNamespace(model="full", subtype=cfg.subtype, device=self.device, method="flux")
        model_cfg = TransformerModelConfig(
            in_channels=IN_CHANNELS, d_model=D_MODEL, max_len=self.seq_len,
            enc_layers=2, enc_heads=4, enc_ff=256, dropout=0.1, task="regression",
        )
        model = TransformerPairModel(args, model_cfg, at_dim=at_dim, sr_dim=sr_dim)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        _patch_encoder_forward(model, torch)
        self.model = model
        self.torch.set_grad_enabled(False)
        logger.info(
            "loaded DTAN checkpoint %s | pooled_dim=%d meta_dim=%d seq_len=%d device=%s",
            checkpoint_label, self.pooled_dim, self.meta_dim, self.seq_len, self.device,
        )

    def predict_pairs(self, pairs: Sequence[Tuple[str, str, str, str]]) -> List[float]:
        if not pairs:
            return []
        torch = self.torch
        out: List[float] = []
        batch_size = max(1, self.cfg.batch_size)
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            x = np.zeros((len(chunk), D_MODEL, 2, self.seq_len), dtype=np.float32)
            for row, (first_seq, second_seq, _, _) in enumerate(chunk):
                x[row, :, 0, :] = self.embeddings.encode(first_seq, self.seq_len)
                x[row, :, 1, :] = self.embeddings.encode(second_seq, self.seq_len)
            tensor = torch.from_numpy(x).to(self.device)
            meta1 = self.encode_names(self.at_ohe, [first_name for _, _, first_name, _ in chunk])
            meta2 = self.encode_names(self.sr_ohe, [second_name for _, _, _, second_name in chunk])
            preds = self.model(tensor, meta1, meta2).squeeze(-1)
            out.extend(float(v) for v in preds.detach().cpu().tolist())
        return out

    def encode_names(self, encoder, names: Sequence[str]):
        encoded = encoder.transform(np.asarray(names).reshape(-1, 1))
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        return self.torch.from_numpy(np.asarray(encoded, dtype=np.float32)).to(self.device)


def predict_candidate_distances(scorer: DtanPairScorer, candidate: dict,
                                targets: Sequence[dict]) -> List[float]:
    return scorer.predict_pairs([
        (target["sequence"], candidate["sequence"], target["name"], candidate["name"])
        for target in targets
    ])


def filter_implausible_candidates(candidate_groups: Sequence[dict], target_groups: Sequence[dict],
                                  min_median_identity: float, window: SeasonWindow,
                                  logger: logging.Logger) -> Tuple[List[dict], List[dict]]:
    if min_median_identity <= 0 or not candidate_groups or not target_groups:
        return list(candidate_groups), []
    target_matrix = np.array([list(t["sequence"]) for t in target_groups])
    kept, dropped = [], []
    for candidate in candidate_groups:
        row = np.array(list(candidate["sequence"]))
        identity = (target_matrix == row).mean(axis=1)
        median_identity = float(np.median(identity))
        if median_identity >= min_median_identity:
            kept.append(candidate)
        else:
            dropped.append({"window_label": window.window_label, "candidate_name": candidate["name"],
                            "candidate_date": candidate["collection_date"].isoformat(),
                            "median_identity_to_selection_targets": median_identity})
    if dropped:
        logger.info("%s: dropped %d/%d implausible candidates (median identity < %.2f to selection targets): %s",
                    window.window_label, len(dropped), len(candidate_groups), min_median_identity,
                    ", ".join(f"{d['candidate_name']}({d['median_identity_to_selection_targets']:.3f})"
                              for d in dropped[:8]) + (" ..." if len(dropped) > 8 else ""))
    return kept, dropped


def rank_candidates(window: SeasonWindow, candidate_groups: Sequence[dict], targets: Sequence[dict],
                    scorer: DtanPairScorer, threshold: float,
                    thresholds: Optional[Sequence[float]] = None) -> pd.DataFrame:
    target_groups = dedupe_weighted_by_sequence(targets)
    total_weight = sum(float(t["weight"]) for t in target_groups)
    sweep = sorted({float(t) for t in (thresholds or [threshold])} | {float(threshold)})
    rows = []
    for candidate in tqdm(candidate_groups, desc=f"Rank {window.window_label}", unit="cand", leave=False):
        distances = predict_candidate_distances(scorer, candidate, target_groups)
        row = {
            "candidate_key": candidate["sequence_key"],
            "candidate_name": candidate["name"],
            "candidate_date": candidate["collection_date"].isoformat(),
            "candidate_date_source": candidate["date_source"],
            "candidate_sequence_count": candidate["sequence_count"],
            "selection_target_count": len(target_groups),
        }
        if total_weight <= 0:
            row["selection_coverage"] = math.nan
            row["selection_avg_distance"] = math.nan
            for t in sweep:
                row[f"selection_coverage_t{t:g}"] = math.nan
        else:
            for t in sweep:
                row[f"selection_coverage_t{t:g}"] = sum(
                    float(tg["weight"]) for tg, d in zip(target_groups, distances)
                    if float(d) < t) / total_weight
            row["selection_coverage"] = row[f"selection_coverage_t{threshold:g}"]
            row["selection_avg_distance"] = sum(
                float(tg["weight"]) * float(d) for tg, d in zip(target_groups, distances)) / total_weight
        rows.append(row)

    columns = ["candidate_key", "candidate_name", "candidate_date", "candidate_date_source", "candidate_sequence_count",
               "selection_target_count", "selection_coverage", "selection_avg_distance"]
    columns += [f"selection_coverage_t{t:g}" for t in sweep]
    ranked = pd.DataFrame(rows, columns=columns)
    if not ranked.empty:
        ranked = ranked.sort_values(
            ["selection_coverage", "selection_avg_distance", "candidate_name", "candidate_key"],
            ascending=[False, True, True, True], na_position="last",
        ).reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def selection_threshold_stability(ranking: pd.DataFrame, thresholds: Sequence[float],
                                  window: SeasonWindow) -> List[dict]:
    rows = []
    if ranking.empty:
        return rows
    for threshold in thresholds:
        column = f"selection_coverage_t{threshold:g}"
        if column not in ranking.columns:
            continue
        ordered = ranking.sort_values([column, "selection_avg_distance", "candidate_name", "candidate_key"],
                                      ascending=[False, True, True, True], na_position="last")
        for position, (_, row) in enumerate(ordered.head(5).iterrows(), start=1):
            rows.append({
                "window_label": window.window_label, "threshold": float(threshold),
                "position": position, "candidate_name": row["candidate_name"],
                "candidate_date": row["candidate_date"],
                "selection_coverage": row[column],
                "selection_avg_distance": row["selection_avg_distance"],
                "n_candidates_with_positive_coverage": int((ordered[column] > 0).sum()),
            })
    return rows


def score_candidate(window: SeasonWindow, method: str, candidate: dict, evaluation_targets: Sequence[dict],
                    lookup: RealDistanceLookup, scorer: DtanPairScorer, threshold: float,
                    source_mode: str = "real_first",
                    is_primary: bool = False) -> Tuple[dict, List[dict]]:
    evaluator = evaluator_label(scorer.label)
    targets = dedupe_weighted_by_sequence(evaluation_targets)
    total_weight = sum(float(t["weight"]) for t in targets)
    covered_weight = weighted_distance = 0.0
    missing: List[dict] = []
    rows: List[dict] = []
    real_count = imputed_count = skipped_count = 0
    for target in targets:
        distance = None if source_mode == "evaluator_only" else lookup.get(candidate, target)
        if distance is None:
            if source_mode == "real_only":
                skipped_count += 1
                continue
            missing.append(target)
            continue
        weight = float(target["weight"])
        covered = float(distance) < threshold
        covered_weight += weight if covered else 0.0
        weighted_distance += float(distance) * weight
        real_count += 1
        rows.append({
            "window_label": window.window_label, "method": method, "evaluator": evaluator,
            "candidate_name": candidate["name"], "target_name": target["name"],
            "target_date": target["collection_date"].isoformat(), "target_weight": weight,
            "distance": float(distance), "distance_source": "real_nht", "covered": bool(covered),
        })
    if missing:
        predicted = predict_candidate_distances(scorer, candidate, missing)
        for target, distance in zip(missing, predicted):
            weight = float(target["weight"])
            covered = float(distance) < threshold
            covered_weight += weight if covered else 0.0
            weighted_distance += float(distance) * weight
            imputed_count += 1
            rows.append({
                "window_label": window.window_label, "method": method, "evaluator": evaluator,
                "candidate_name": candidate["name"], "target_name": target["name"],
                "target_date": target["collection_date"].isoformat(), "target_weight": weight,
                "distance": float(distance), "distance_source": "evaluator_imputed", "covered": bool(covered),
            })
    counted_weight = sum(float(r["target_weight"]) for r in rows)
    summary = {
        "window_label": window.window_label, "subtype": window.subtype, "method": method,
        "strain_name": candidate["name"], "evaluator": evaluator,
        "is_primary_evaluator": bool(is_primary),
        "coverage_rate": covered_weight / counted_weight if counted_weight else math.nan,
        "avg_distance": weighted_distance / counted_weight if counted_weight else math.nan,
        "threshold": threshold,
        "evaluation_target_count": len(evaluation_targets),
        "unique_target_sequences": len(targets),
        "real_pair_count": real_count,
        "imputed_pair_count": imputed_count,
        "skipped_pair_count": skipped_count,
        "evaluation_source": source_mode,
        "evaluator_checkpoint": scorer.label,
    }
    return summary, rows


def select_oracle_candidate(window: SeasonWindow, candidate_groups: Sequence[dict], evaluation_targets: Sequence[dict],
                            lookup: RealDistanceLookup, scorer: DtanPairScorer, threshold: float,
                            source_mode: str = "real_first",
                            is_primary: bool = False) -> Tuple[Optional[dict], List[dict]]:
    best_key = None
    best_summary = None
    best_rows: List[dict] = []
    for candidate in tqdm(candidate_groups, desc=f"Oracle {window.window_label}", unit="cand", leave=False):
        summary, rows = score_candidate(window, "Oracle", candidate, evaluation_targets, lookup, scorer,
                                        threshold, source_mode, is_primary=is_primary)
        if math.isnan(summary["coverage_rate"]):
            continue
        key = (-float(summary["coverage_rate"]), float(summary["avg_distance"]),
               str(candidate["name"]), candidate["sequence_key"])
        if best_key is None or key < best_key:
            best_key, best_summary, best_rows = key, summary, rows
    return best_summary, best_rows


CANDIDATE_COVERAGE_COLUMNS = [
    "window_label", "subtype", "rank", "candidate_key", "candidate_name", "candidate_date", "candidate_date_source",
    "candidate_sequence_count", "evaluator", "coverage_rate", "avg_distance", "threshold",
    "evaluation_target_count", "unique_target_sequences",
    "real_pair_count", "imputed_pair_count", "skipped_pair_count", "evaluation_source",
    "is_selection_top1",
]


def candidate_coverage_table(window: SeasonWindow, candidate_groups: Sequence[dict],
                            evaluation_targets: Sequence[dict], lookup: RealDistanceLookup,
                            scorer: DtanPairScorer, threshold: float,
                            source_mode: str, selection_top1: Optional[str] = None,
                            limit: Optional[int] = None) -> pd.DataFrame:
    targets = dedupe_weighted_by_sequence(evaluation_targets)
    total_weight = sum(float(t["weight"]) for t in targets)
    rows: List[dict] = []
    pool = list(candidate_groups)[:limit] if limit is not None else list(candidate_groups)
    for candidate in tqdm(pool, desc=f"Candidate coverage {window.window_label}", unit="cand", leave=False):
        real: Dict[str, float] = {}
        missing: List[dict] = []
        for target in targets:
            distance = None if source_mode == "evaluator_only" else lookup.get(candidate, target)
            if distance is None:
                if source_mode == "real_only":
                    continue
                missing.append(target)
            else:
                real[target["sequence"]] = float(distance)
        predicted = predict_candidate_distances(scorer, candidate, missing)
        distances = dict(real)
        distances.update({t["sequence"]: float(p) for t, p in zip(missing, predicted)})
        counted = [t for t in targets if t["sequence"] in distances]
        counted_weight = sum(float(t["weight"]) for t in counted)
        if counted_weight <= 0:
            coverage = avg_distance = math.nan
        else:
            coverage = sum(float(t["weight"]) for t in counted
                           if distances[t["sequence"]] < threshold) / counted_weight
            avg_distance = sum(float(t["weight"]) * distances[t["sequence"]] for t in counted) / counted_weight
        rows.append({
            "window_label": window.window_label, "subtype": window.subtype,
            "candidate_key": candidate["sequence_key"],
            "candidate_name": candidate["name"],
            "candidate_date": candidate["collection_date"].isoformat(),
            "candidate_date_source": candidate["date_source"],
            "candidate_sequence_count": int(candidate["sequence_count"]),
            "evaluator": evaluator_label(scorer.label),
            "coverage_rate": coverage, "avg_distance": avg_distance, "threshold": threshold,
            "evaluation_target_count": len(evaluation_targets),
            "unique_target_sequences": len(targets),
            "real_pair_count": len(real), "imputed_pair_count": len(missing),
            "skipped_pair_count": len(targets) - len(counted),
            "evaluation_source": source_mode,
            "is_selection_top1": candidate["sequence_key"] == selection_top1,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=CANDIDATE_COVERAGE_COLUMNS)
    table = table.sort_values(["coverage_rate", "avg_distance", "candidate_name", "candidate_key"],
                              ascending=[False, True, True, True], na_position="last").reset_index(drop=True)
    table.insert(2, "rank", np.arange(1, len(table) + 1))
    return table[CANDIDATE_COVERAGE_COLUMNS]


def threshold_sweep(window: SeasonWindow, pair_rows: Sequence[dict], thresholds: Sequence[float]) -> List[dict]:
    by_method: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in pair_rows:
        by_method[(row["method"], row["evaluator"])].append(row)
    out = []
    for (method, evaluator), rows in by_method.items():
        total_weight = sum(float(r["target_weight"]) for r in rows)
        if total_weight <= 0:
            continue
        for threshold in thresholds:
            covered = sum(float(r["target_weight"]) for r in rows if float(r["distance"]) < threshold)
            mean_distance = sum(float(r["target_weight"]) * float(r["distance"]) for r in rows) / total_weight
            out.append({
                "window_label": window.window_label, "method": method, "evaluator": evaluator,
                "strain_name": rows[0]["candidate_name"], "threshold": float(threshold),
                "coverage_rate": covered / total_weight, "avg_distance": mean_distance,
            })
    return out


def evaluator_quality(pairs: pd.DataFrame, scorers: Dict[str, DtanPairScorer], n_pairs: int,
                      logger: logging.Logger, cutoff: date, threshold: float,
                      out_dir: Path) -> pd.DataFrame:
    rows: List[dict] = []
    if n_pairs <= 0 or pairs.empty:
        return pd.DataFrame(columns=EVALUATOR_QUALITY_COLUMNS)
    for mode, mask in (
        ("pre_cutoff", (pairs["at_date"] < cutoff) & (pairs["sr_date"] < cutoff)),
        ("post_cutoff", (pairs["at_date"] >= cutoff) & (pairs["sr_date"] >= cutoff)),
    ):
        subset = pairs[mask]
        if subset.empty:
            logger.warning("no real NHT pairs for the %s quality check vs %s", mode, cutoff)
            continue
        sample = subset.sample(min(n_pairs, len(subset)), random_state=0)
        truth = sample["distance"].to_numpy(dtype=float)
        pairs_list = list(zip(sample["at_seq"], sample["sr_seq"], sample["at_name"], sample["sr_name"]))
        per_model = {}
        for label, scorer in scorers.items():
            predicted = np.asarray(scorer.predict_pairs(pairs_list), dtype=float)
            per_model[evaluator_label(label)] = predicted
            rows.append({
                "evaluator": evaluator_label(label), "checkpoint": label, "pair_filter": mode,
                "n_pairs": int(len(sample)), "available_pairs": int(len(subset)),
                "cutoff": cutoff.isoformat(),
                "pearson": float(pearsonr(predicted, truth)[0]) if len(sample) > 2 else math.nan,
                "spearman": float(spearmanr(predicted, truth)[0]) if len(sample) > 2 else math.nan,
                "mae": float(mean_absolute_error(truth, predicted)),
                "mean_true": float(truth.mean()), "mean_predicted": float(predicted.mean()),
                "coverage_true": float((truth < threshold).mean()),
                "coverage_predicted": float((predicted < threshold).mean()),
            })
        detail = pd.DataFrame(per_model)
        detail.insert(0, "sr_seq_index", np.arange(len(sample)))
        detail.insert(0, "sr_name", sample["sr_name"].to_numpy())
        detail.insert(0, "at_name", sample["at_name"].to_numpy())
        detail["true_distance"] = truth
        detail.to_csv(out_dir / f"{mode}.csv", index=False)
        frame = pd.DataFrame([r for r in rows if r["pair_filter"] == mode])
        logger.info("%s quality (n=%d, threshold=%.2f): mean_true=%.2f | per-evaluator pearson %.3f..%.3f, "
                    "mean_pred %.2f..%.2f, coverage %.3f..%.3f", mode, len(sample), threshold,
                    float(truth.mean()), frame["pearson"].min(), frame["pearson"].max(),
                    frame["mean_predicted"].min(), frame["mean_predicted"].max(),
                    frame["coverage_predicted"].min(), frame["coverage_predicted"].max())
    return pd.DataFrame(rows, columns=EVALUATOR_QUALITY_COLUMNS)


def summarise_evaluators(coverage_rows: Sequence[dict], primary_evaluator: str,
                         window: SeasonWindow) -> pd.DataFrame:
    frame = pd.DataFrame(coverage_rows)
    if frame.empty:
        return pd.DataFrame(columns=EVALUATOR_SUMMARY_COLUMNS)
    out = []
    for method, group in frame.groupby("method", sort=False):
        coverage = group["coverage_rate"].astype(float)
        avg_distance = group["avg_distance"].astype(float)
        primary = group[group["evaluator"] == primary_evaluator]
        out.append({
            "window_label": window.window_label, "subtype": window.subtype, "method": method,
            "strain_name": group["strain_name"].iloc[0], "n_evaluators": int(len(group)),
            "coverage_mean": coverage.mean(), "coverage_std": coverage.std(ddof=1) if len(group) > 1 else 0.0,
            "coverage_median": coverage.median(), "coverage_min": coverage.min(), "coverage_max": coverage.max(),
            "avg_distance_mean": avg_distance.mean(),
            "avg_distance_std": avg_distance.std(ddof=1) if len(group) > 1 else 0.0,
            "avg_distance_min": avg_distance.min(), "avg_distance_max": avg_distance.max(),
            "primary_evaluator": primary_evaluator,
            "primary_coverage_rate": primary["coverage_rate"].iloc[0] if len(primary) else math.nan,
            "primary_avg_distance": primary["avg_distance"].iloc[0] if len(primary) else math.nan,
        })
    return pd.DataFrame(out, columns=EVALUATOR_SUMMARY_COLUMNS)


def dry_run(cfg: RunConfig, logger: logging.Logger) -> None:
    resolver = load_metadata_dates(cfg.metadata_path)
    records = load_sequence_records(cfg, resolver, logger)
    windows = build_windows(cfg)
    for window in windows:
        if window.evaluation_start < window.decision_cutoff:
            logger.warning("%s: historical SH evaluation window overlaps selection data; "
                           "this is not a prospective evaluation", window.window_label)
    who = load_who_recommendations(cfg.who_csv_path, SEQ_LEN[cfg.subtype], logger)
    pairs = load_nht_pairs(cfg, resolver, logger)
    lookup = build_real_distance_lookup(pairs)
    source = CheckpointSource(cfg.weights_root)
    available = source.available(cfg.subtype, cfg.weights_group)
    logger.info("metadata dates: %d | sequence records: %d | real NHT pairs: %d (dropped %d)",
                len(resolver), len(records), len(pairs), pairs.attrs.get("dropped_pairs", 0))
    logger.info("directional measured-pair entries: %d", len(lookup.by_pair))
    logger.info("checkpoints available for %s/%s: %s", cfg.subtype, cfg.weights_group,
                ", ".join(available) if available else "(none)")
    rows = []
    for window in windows:
        candidates = records_in_interval(records, window.candidate_start, window.candidate_end)
        selection = records_in_interval(records, window.selection_target_start, window.selection_target_end)
        evaluation = records_in_interval(records, window.evaluation_start, window.evaluation_end)
        selection_label, evaluator_labels, primary_index = resolve_checkpoints(cfg, source, window, logger)
        rows.append({
            "window_label": window.window_label, "subtype": window.subtype, "year": window.year,
            "hemisphere": window.hemisphere, "decision_cutoff": window.decision_cutoff.isoformat(),
            "candidate_start": window.candidate_start.isoformat(),
            "candidate_end": window.candidate_end.isoformat(),
            "selection_target_start": window.selection_target_start.isoformat(),
            "selection_target_end": window.selection_target_end.isoformat(),
            "evaluation_start": window.evaluation_start.isoformat(),
            "evaluation_end": window.evaluation_end.isoformat(),
            "candidate_count": len(candidates),
            "candidate_unique_sequences": len({r["sequence"] for r in candidates}),
            "selection_target_count": len(selection),
            "selection_target_unique_sequences": len({r["sequence"] for r in selection}),
            "evaluation_target_count": len(evaluation),
            "evaluation_target_unique_sequences": len({r["sequence"] for r in evaluation}),
            "who_north_available": "NH" in who.get(window.year, {}),
            "who_south_available": "SH" in who.get(window.year, {}),
            "selection_checkpoint": selection_label,
            "evaluator_checkpoint": evaluator_labels[primary_index],
        })
        logger.info("%s | candidates=%d (uniq %d) | selection targets=%d (uniq %d) | "
                    "evaluation targets=%d (uniq %d) | WHO NH=%s WHO SH=%s | evaluators=%d",
                    window.window_label, len(candidates), rows[-1]["candidate_unique_sequences"],
                    len(selection), rows[-1]["selection_target_unique_sequences"],
                    len(evaluation), rows[-1]["evaluation_target_unique_sequences"],
                    rows[-1]["who_north_available"], rows[-1]["who_south_available"], len(evaluator_labels))
    pd.DataFrame(rows, columns=WINDOW_COLUMNS).to_csv(cfg.result_root / "windows.csv", index=False)
    source.close()
    logger.info("dry run finished: %s", cfg.result_root / "windows.csv")


def run_pipeline(cfg: RunConfig, logger: logging.Logger) -> None:
    resolver = load_metadata_dates(cfg.metadata_path)
    records = load_sequence_records(cfg, resolver, logger)
    windows = build_windows(cfg)
    for window in windows:
        if window.evaluation_start < window.decision_cutoff:
            logger.warning("%s: historical SH evaluation window overlaps selection data; "
                           "this is not a prospective evaluation", window.window_label)
    who = load_who_recommendations(cfg.who_csv_path, SEQ_LEN[cfg.subtype], logger)
    pairs = load_nht_pairs(cfg, resolver, logger)
    lookup = build_real_distance_lookup(pairs)
    logger.info("real NHT pairs: %d | directional measured-pair entries: %d",
                len(pairs), len(lookup.by_pair))

    embeddings = EmbeddingTable(cfg.ae_csv)
    source = CheckpointSource(cfg.weights_root)

    window_rows, recommendation_rows, coverage_rows, sweep_rows = [], [], [], []
    window_summary_rows, quality_rows, candidate_drop_rows, stability_rows = [], [], [], []
    candidate_coverage_rows: List[dict] = []
    for window in windows:
        candidates = records_in_interval(records, window.candidate_start, window.candidate_end)
        selection_targets = records_in_interval(records, window.selection_target_start, window.selection_target_end)
        evaluation_targets = records_in_interval(records, window.evaluation_start, window.evaluation_end)
        selection_label, evaluator_labels, primary_index = resolve_checkpoints(cfg, source, window, logger)
        primary_evaluator = evaluator_label(evaluator_labels[primary_index])
        window_rows.append({
            "window_label": window.window_label, "subtype": window.subtype, "year": window.year,
            "hemisphere": window.hemisphere, "decision_cutoff": window.decision_cutoff.isoformat(),
            "candidate_start": window.candidate_start.isoformat(),
            "candidate_end": window.candidate_end.isoformat(),
            "selection_target_start": window.selection_target_start.isoformat(),
            "selection_target_end": window.selection_target_end.isoformat(),
            "evaluation_start": window.evaluation_start.isoformat(),
            "evaluation_end": window.evaluation_end.isoformat(),
            "candidate_count": len(candidates),
            "candidate_unique_sequences": len({r["sequence"] for r in candidates}),
            "selection_target_count": len(selection_targets),
            "selection_target_unique_sequences": len({r["sequence"] for r in selection_targets}),
            "evaluation_target_count": len(evaluation_targets),
            "evaluation_target_unique_sequences": len({r["sequence"] for r in evaluation_targets}),
            "who_north_available": "NH" in who.get(window.year, {}),
            "who_south_available": "SH" in who.get(window.year, {}),
            "selection_checkpoint": selection_label,
            "evaluator_checkpoint": evaluator_labels[primary_index],
        })
        if not candidates or not selection_targets or not evaluation_targets:
            logger.warning("%s skipped: candidates=%d selection_targets=%d evaluation_targets=%d",
                           window.window_label, len(candidates), len(selection_targets), len(evaluation_targets))
            continue

        candidate_groups, dropped_candidates = filter_implausible_candidates(
            dedupe_weighted_by_sequence(candidates), dedupe_weighted_by_sequence(selection_targets),
            cfg.candidate_min_identity, window, logger)
        candidate_drop_rows.extend(dropped_candidates)
        if not candidate_groups:
            logger.warning("%s: every candidate was filtered out by --candidate-min-identity", window.window_label)
            continue
        if cfg.max_candidates is not None:
            candidate_groups = candidate_groups[:cfg.max_candidates]

        selection_scorer = DtanPairScorer(cfg, selection_label, source, embeddings, logger)
        ranking = rank_candidates(window, candidate_groups, selection_targets, selection_scorer,
                                  cfg.threshold, cfg.thresholds)
        ranking_path = cfg.result_root / "recommendations" / "candidate_rankings" / f"{window.window_label}.csv"
        ranking.to_csv(ranking_path, index=False)
        if ranking.empty:
            logger.warning("%s: no candidates could be ranked", window.window_label)
            continue
        logger.info("%s: ranked %d candidate sequences -> %s (candidates with coverage>0 at t=%.1f: %d)",
                    window.window_label, len(ranking), ranking_path, cfg.threshold,
                    int((ranking["selection_coverage"] > 0).sum()))
        stability_rows.extend(selection_threshold_stability(ranking, cfg.thresholds, window))
        logger.info("%s: top-5 candidates\n%s", window.window_label,
                    ranking.head(5)[["rank", "candidate_name", "candidate_date",
                                     "selection_coverage", "selection_avg_distance"]].to_string(index=False))

        top = ranking.iloc[0]
        dtan_candidate = next(r for r in candidate_groups if r["sequence_key"] == top["candidate_key"])

        year_who = who.get(window.year, {})
        hemispheres = [window.hemisphere] if cfg.who_hemisphere == "match" else (
            ["NH", "SH"] if cfg.who_hemisphere == "both" else [cfg.who_hemisphere])
        methods: List[Tuple[str, dict]] = [("DTAN", dtan_candidate)]
        for hemisphere in hemispheres:
            record = who_to_record(year_who.get(hemisphere))
            if record is not None:
                methods.append((f"WHO_{hemisphere}", record))
            else:
                logger.warning("%s: no WHO %s recommendation for %d", window.window_label, hemisphere, window.year)

        scorers: Dict[str, DtanPairScorer] = {selection_label: selection_scorer}
        for label in evaluator_labels:
            if label not in scorers:
                scorers[label] = DtanPairScorer(cfg, label, source, embeddings, logger)

        pair_rows: List[dict] = []
        window_coverage_rows: List[dict] = []
        per_method_primary: Dict[str, dict] = {}
        for label in evaluator_labels:
            scorer = scorers[label]
            is_primary = evaluator_label(label) == primary_evaluator
            for method, candidate in methods:
                summary, rows = score_candidate(
                    window, method, candidate, evaluation_targets, lookup, scorer, cfg.threshold,
                    cfg.evaluation_source, is_primary=is_primary)
                window_coverage_rows.append(summary)
                pair_rows.extend(rows)
                if is_primary:
                    per_method_primary[method] = summary
            if cfg.with_oracle:
                oracle_summary, oracle_rows = select_oracle_candidate(
                    window, candidate_groups, evaluation_targets, lookup, scorer, cfg.threshold,
                    cfg.evaluation_source, is_primary=is_primary)
                if oracle_summary is not None:
                    window_coverage_rows.append(oracle_summary)
                    pair_rows.extend(oracle_rows)
                    if is_primary:
                        per_method_primary["Oracle"] = oracle_summary
        coverage_rows.extend(window_coverage_rows)
        if cfg.candidate_coverage:
            primary_label = evaluator_labels[primary_index]
            table = candidate_coverage_table(
                window, candidate_groups, evaluation_targets, lookup, scorers[primary_label],
                cfg.threshold, cfg.evaluation_source,
                selection_top1=str(top["candidate_key"]), limit=cfg.candidate_coverage_limit)
            table_path = (cfg.result_root / "coverage" /
                          f"candidate_coverage_vs_evaluation_targets_{primary_evaluator}.csv")
            table.to_csv(table_path, index=False)
            candidate_coverage_rows.extend(table.to_dict("records"))
            if not table.empty:
                logger.info("%s: scored all %d candidates against the target season with evaluator %s "
                            "-> %s (coverage %.3f..%.3f, median %.3f)",
                            window.window_label, len(table), primary_evaluator, table_path,
                            float(table["coverage_rate"].min()), float(table["coverage_rate"].max()),
                            float(table["coverage_rate"].median()))
                logger.info("%s: top-5 candidates by target-season coverage\n%s", window.window_label,
                            table.head(5)[["rank", "candidate_name", "candidate_date",
                                           "coverage_rate", "avg_distance",
                                           "candidate_sequence_count"]].to_string(index=False))
        pd.DataFrame(pair_rows, columns=PAIR_LEVEL_COLUMNS).to_csv(
            cfg.result_root / "coverage" / "pair_level" / f"{window.window_label}.csv", index=False)
        sweep_rows.extend(threshold_sweep(window, pair_rows, cfg.thresholds))
        summary_frame = summarise_evaluators(window_coverage_rows, primary_evaluator, window)
        window_summary_rows.extend(summary_frame.to_dict("records"))

        quality = evaluator_quality(pairs, scorers, cfg.sanity_pairs, logger, window.decision_cutoff,
                                    cfg.threshold, cfg.result_root / "sanity_check")
        if not quality.empty:
            quality.insert(0, "window_label", window.window_label)
            quality_rows.extend(quality.to_dict("records"))

        dtan_primary = per_method_primary.get("DTAN", {})
        who_method = f"WHO_{hemispheres[0]}"
        who_primary = per_method_primary.get(who_method, {})
        dtan_stats = summary_frame[summary_frame["method"] == "DTAN"]
        who_stats = summary_frame[summary_frame["method"] == who_method]

        def stat(frame, column):
            return float(frame[column].iloc[0]) if not frame.empty else math.nan

        recommendation_rows.append({
            "window_label": window.window_label, "subtype": window.subtype, "year": window.year,
            "hemisphere": window.hemisphere, "decision_cutoff": window.decision_cutoff.isoformat(),
            "candidate_count": len(candidate_groups),
            "selection_target_count": len(selection_targets),
            "evaluation_target_count": len(evaluation_targets),
            "n_candidates_with_positive_selection_coverage": int((ranking["selection_coverage"] > 0).sum()),
            "dtan_recommended_name": dtan_primary.get("strain_name"),
            "dtan_recommended_date": top["candidate_date"],
            "dtan_selection_coverage": float(top["selection_coverage"]),
            "dtan_selection_avg_distance": float(top["selection_avg_distance"]),
            "who_hemisphere": who_method,
            "who_name": who_primary.get("strain_name"),
            "n_evaluators": len(evaluator_labels),
            "primary_evaluator": primary_evaluator,
            "dtan_evaluation_coverage_primary": dtan_primary.get("coverage_rate"),
            "dtan_evaluation_avg_distance_primary": dtan_primary.get("avg_distance"),
            "dtan_evaluation_coverage_mean": stat(dtan_stats, "coverage_mean"),
            "dtan_evaluation_coverage_std": stat(dtan_stats, "coverage_std"),
            "dtan_evaluation_coverage_min": stat(dtan_stats, "coverage_min"),
            "dtan_evaluation_coverage_max": stat(dtan_stats, "coverage_max"),
            "who_evaluation_coverage_primary": who_primary.get("coverage_rate"),
            "who_evaluation_avg_distance_primary": who_primary.get("avg_distance"),
            "who_evaluation_coverage_mean": stat(who_stats, "coverage_mean"),
            "who_evaluation_coverage_std": stat(who_stats, "coverage_std"),
            "who_evaluation_coverage_min": stat(who_stats, "coverage_min"),
            "who_evaluation_coverage_max": stat(who_stats, "coverage_max"),
            "selection_checkpoint": selection_label,
        })
        logger.info("%s: DTAN=%s | %s=%s", window.window_label, dtan_primary.get("strain_name"),
                    who_method, who_primary.get("strain_name"))
        logger.info("%s: coverage over %d evaluators -> DTAN mean %.3f (%.3f..%.3f, primary %.3f) | "
                    "%s mean %.3f (%.3f..%.3f, primary %.3f)",
                    window.window_label, len(evaluator_labels),
                    stat(dtan_stats, "coverage_mean"), stat(dtan_stats, "coverage_min"),
                    stat(dtan_stats, "coverage_max"), dtan_primary.get("coverage_rate", math.nan),
                    who_method, stat(who_stats, "coverage_mean"), stat(who_stats, "coverage_min"),
                    stat(who_stats, "coverage_max"), who_primary.get("coverage_rate", math.nan))

    pd.DataFrame(window_rows, columns=WINDOW_COLUMNS).to_csv(cfg.result_root / "windows.csv", index=False)
    pd.DataFrame(recommendation_rows, columns=RECOMMENDATION_COLUMNS).to_csv(
        cfg.result_root / "recommendations" / "recommendation_summary.csv", index=False)
    pd.DataFrame(coverage_rows, columns=COVERAGE_COLUMNS).to_csv(
        cfg.result_root / "coverage" / "evaluator_matrix.csv", index=False)
    pd.DataFrame(window_summary_rows, columns=EVALUATOR_SUMMARY_COLUMNS).to_csv(
        cfg.result_root / "coverage" / "evaluator_summary.csv", index=False)
    pd.DataFrame(sweep_rows, columns=THRESHOLD_SWEEP_COLUMNS).to_csv(
        cfg.result_root / "coverage" / "evaluator_threshold_sweep.csv", index=False)
    pd.DataFrame(quality_rows, columns=["window_label", *EVALUATOR_QUALITY_COLUMNS]).to_csv(
        cfg.result_root / "sanity_check" / "evaluator_quality.csv", index=False)
    pd.DataFrame(stability_rows, columns=["window_label", "threshold", "position", "candidate_name",
                                         "candidate_date", "selection_coverage", "selection_avg_distance",
                                         "n_candidates_with_positive_coverage"]).to_csv(
        cfg.result_root / "recommendations" / "selection_threshold_stability.csv", index=False)
    pd.DataFrame(candidate_drop_rows,
                 columns=["window_label", "candidate_name", "candidate_date",
                          "median_identity_to_selection_targets"]).to_csv(
        cfg.result_root / "recommendations" / "filtered_candidates.csv", index=False)
    source.close()
    logger.info("finished: %s", cfg.result_root)


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    if cfg.list_checkpoints:
        source = CheckpointSource(cfg.weights_root)
        for subtype in (["H1", "H3"] if cfg.subtype is None else [cfg.subtype]):
            available = source.available(subtype, cfg.weights_group)
            print(f"{subtype}/{cfg.weights_group}: " + (", ".join(available) if available else "(none)"))
        source.close()
        return

    ensure_output_dirs(cfg.result_root)
    logger = setup_logger(cfg.result_root)
    with open(cfg.result_root / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(config_to_jsonable(cfg), handle, ensure_ascii=False, indent=2)
    logger.info("DTAN vaccine recommendation | subtype=%s seasons=%s group=%s threshold=%.2f",
                cfg.subtype, cfg.seasons, cfg.weights_group, cfg.threshold)
    logger.info("dataset=%s", cfg.dataset_dir)
    logger.info("metadata=%s", cfg.metadata_path)
    logger.info("who=%s", cfg.who_csv_path)
    logger.info("weights_root=%s", cfg.weights_root)
    logger.info("ae_csv=%s", cfg.ae_csv)
    logger.info("pool_source=%s | pool_fastas=%s", cfg.pool_source, [str(p) for p in cfg.pool_fastas])
    logger.info("result_root=%s", cfg.result_root)
    required_paths = [cfg.ha_path, cfg.hi_path, cfg.metadata_path, cfg.who_csv_path]
    if not cfg.dry_run:
        required_paths.append(cfg.ae_csv)
    if cfg.pool_source == "fasta":
        required_paths.extend(cfg.pool_fastas)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing input: {path}")
    if cfg.dry_run:
        dry_run(cfg, logger)
    else:
        run_pipeline(cfg, logger)


if __name__ == "__main__":
    main()
