from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import joblib

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR_DEFAULT = SCRIPT_DIR / "data" / "dataset0722"
METADATA_DIR = SCRIPT_DIR / "metadata"
RESULT_ROOT_BASE = SCRIPT_DIR / "results" / "retrospective"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SUBTYPE_SPECS = {
    "H1": {
        "metadata": "h1n1_matched_metadata.csv",
        "fastas": ["all_seq/H1N1_N2.fasta"],
    },
    "H3": {
        "metadata": "matched_metadata.csv",
        "fastas": ["all_seq/H3N2.fasta", "all_seq/H3N2_smith.fasta"],
    },
}

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.model import DenoisingAutoencoder, TransformerModelConfig, TransformerPairModel
import src.model as _dtan_model

if not hasattr(_dtan_model.MyEncoderLayer, "self_attn"):
    _dtan_model.MyEncoderLayer.self_attn = property(lambda self: self.encoder_layer1.self_attn)

DTAN_AE_DIM = 64
DTAN_D_MODEL = 64
DTAN_ENC_LAYERS = 2
DTAN_ENC_HEADS = 4
DTAN_ENC_FF = 256
DTAN_HEAD_HIDDEN = 256

AAINDEX_INPUT_DIM = 566
AAINDEX_PATH = METADATA_DIR / "aaindex1.json"
DAE_CACHE_PATH = METADATA_DIR / "ae_model_64.joblib"
DAE_REFERENCE_CSV = METADATA_DIR / "ae_model_64.csv"
DAE_HIDDEN_DIM = 200
DAE_EPOCHS = 1500
DAE_LR = 1e-3
DAE_WEIGHT_DECAY = 1e-4
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

DTAN_EPOCHS = 20
DTAN_BATCH_SIZE = 128
DTAN_LR = 1e-3
DTAN_WEIGHT_DECAY = 1e-5
DTAN_IM_LAMBDA = 3e-5
DTAN_IM_EPOCH = 10
DTAN_SCHEDULER = "CosineAnnealingLR(T_max=epochs, eta_min=1e-7)"
DTAN_LOSS = "L1Loss"
DTAN_OPTIMIZER = "Adam"

SUMMARY_COLUMNS = [
    "distance_type",
    "window_label",
    "year",
    "hemisphere",
    "circ_start",
    "circ_end_exclusive",
    "threshold",
    "pretrain_sequence_count",
    "train_pair_count",
    "val_pair_count",
    "test_pair_count",
    "best_epoch",
    "best_val_rmse",
    "best_val_loss",
    "best_val_mae",
    "test_mse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "test_acc",
    "test_auc",
    "test_auprc",
    "test_f1",
    "test_precision",
    "test_recall",
]

SKIPPED_COLUMNS = [
    "distance_type",
    "window_label",
    "year",
    "hemisphere",
    "pretrain_sequence_count",
    "train_pair_count",
    "val_pair_count",
    "test_pair_count",
    "reason",
]


@dataclass(frozen=True)
class DistanceConfig:
    distance_type: str
    threshold: float
    ha_path: Path
    hi_path: Path
    distance_column: str = "distance"
    extra_ha_path: Optional[Path] = None
    extra_hi_path: Optional[Path] = None


@dataclass(frozen=True)
class WindowSpec:
    window_label: str
    year: int
    hemisphere: str
    circ_start: date
    circ_end_exclusive: date


@dataclass
class BenchmarkConfig:
    subtype: str
    data_dir: Path
    years: List[int]
    hemispheres: List[str]
    result_root: Path
    metadata_path: Path
    pretrain_fastas: List[Path]
    finetune_epochs: int
    finetune_batch_size: int
    eval_batch_size: int
    finetune_lr: float
    weight_decay: float
    im_lambda: float
    im_epoch: int
    val_ratio: float
    retrain_dae: bool
    random_seed: int
    max_windows: Optional[int]
    only_distance: Optional[str]
    dry_run: bool
    smoke: bool


def build_distance_configs(subtype: str, data_dir: Path) -> Dict[str, DistanceConfig]:
    if subtype == "H1":
        return {
            "NHT": DistanceConfig(
                distance_type="NHT",
                threshold=2.0,
                ha_path=data_dir / "H1N1_N2_HA_syed.csv",
                hi_path=data_dir / "H1N1_N2_HI_syed.csv",
                distance_column="NHT_distance",
            ),
            "AHT": DistanceConfig(
                distance_type="AHT",
                threshold=4.0,
                ha_path=data_dir / "H1N1_N2_HA_syed.csv",
                hi_path=data_dir / "H1N1_N2_HI_syed.csv",
                distance_column="AHT_distance",
            ),
        }
    if subtype == "H3":
        return {
            "NHT": DistanceConfig(
                distance_type="NHT",
                threshold=2.0,
                ha_path=data_dir / "NHT" / "H3N2_NHT_HA.csv",
                hi_path=data_dir / "NHT" / "H3N2_NHT_HI.csv",
                distance_column="distance",
                extra_ha_path=data_dir / "NHT" / "H3N2_smith_NHT_HA.csv",
                extra_hi_path=data_dir / "NHT" / "H3N2_smith_NHT_HI.csv",
            ),
            "AHT": DistanceConfig(
                distance_type="AHT",
                threshold=4.0,
                ha_path=data_dir / "AHT" / "H3N2_AHT_HA.csv",
                hi_path=data_dir / "AHT" / "H3N2_AHT_HI.csv",
                distance_column="distance",
                extra_ha_path=data_dir / "AHT" / "H3N2_smith_AHT_HA.csv",
                extra_hi_path=data_dir / "AHT" / "H3N2_smith_AHT_HI.csv",
            ),
        }
    raise ValueError(f"Unsupported subtype: {subtype}")


def validate_result_root(result_root: Path) -> Path:
    resolved_root = result_root.expanduser().resolve()
    allowed_root = SCRIPT_DIR.resolve()
    if resolved_root != allowed_root and allowed_root not in resolved_root.parents:
        raise ValueError(f"--result-root must resolve within {allowed_root}; got {resolved_root}")
    return resolved_root


def parse_args(argv: Optional[Sequence[str]] = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtype", choices=["H1", "H3"], default="H3",
                        help="DTAN subtype (default: H3, same as the original retrospective benchmark)")
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR_DEFAULT,
                        help="directory containing HA/HI, metadata and all_seq inputs")
    parser.add_argument("--result-root", type=Path, default=None)
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2012, 2025)))
    parser.add_argument("--hemispheres", nargs="+", choices=["NH", "SH"], default=["NH", "SH"])
    parser.add_argument("--only-distance", choices=["NHT", "AHT"], default=None)

    parser.add_argument("--finetune-epochs", "--epochs", dest="finetune_epochs", type=int, default=DTAN_EPOCHS, help="DTAN 每个窗口的训练轮数")
    parser.add_argument("--finetune-batch-size", "--batch-size", dest="finetune_batch_size", type=int, default=DTAN_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DTAN_BATCH_SIZE)
    parser.add_argument("--finetune-lr", "--lr", dest="finetune_lr", type=float, default=DTAN_LR)
    parser.add_argument("--weight-decay", type=float, default=DTAN_WEIGHT_DECAY)
    parser.add_argument("--im-lambda", type=float, default=DTAN_IM_LAMBDA, help="注意力/位点重要性正则强度")
    parser.add_argument("--im-epoch", type=int, default=DTAN_IM_EPOCH, help="仅 epoch < im_epoch 时启用正则")
    parser.add_argument("--retrain-dae", action="store_true", help="忽略已存在的 metadata/ae_model_64.joblib，按 DTAN 设置重训 1500 轮并覆盖该缓存及同名 CSV（并行分片会互相覆盖，建议串行使用）")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--random-seed", type=int, default=3407)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.years = [2012]
        args.hemispheres = ["NH"]
        args.only_distance = args.only_distance or "NHT"
        args.finetune_epochs = 1
        args.max_windows = 1

    data_dir = args.data_dir.expanduser().resolve()
    subtype_spec = SUBTYPE_SPECS[args.subtype]
    result_root = args.result_root if args.result_root is not None else RESULT_ROOT_BASE / args.subtype
    return BenchmarkConfig(
        subtype=args.subtype,
        data_dir=data_dir,
        years=args.years,
        hemispheres=args.hemispheres,
        result_root=validate_result_root(result_root),
        metadata_path=data_dir / subtype_spec["metadata"],
        pretrain_fastas=[data_dir / rel for rel in subtype_spec["fastas"]],
        finetune_epochs=args.finetune_epochs,
        finetune_batch_size=args.finetune_batch_size,
        eval_batch_size=args.eval_batch_size,
        finetune_lr=args.finetune_lr,
        weight_decay=args.weight_decay,
        im_lambda=args.im_lambda,
        im_epoch=args.im_epoch,
        val_ratio=args.val_ratio,
        retrain_dae=args.retrain_dae,
        random_seed=args.random_seed,
        max_windows=args.max_windows,
        only_distance=args.only_distance,
        dry_run=args.dry_run,
        smoke=args.smoke,
    )


def config_to_jsonable(cfg: BenchmarkConfig) -> dict:
    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value

    payload = {key: convert(value) for key, value in asdict(cfg).items()}
    payload["model"] = "DTAN TransformerPairModel"
    payload["subtype"] = cfg.subtype
    payload["dtan"] = {
        "ae_dim": DTAN_AE_DIM,
        "d_model": DTAN_D_MODEL,
        "enc_layers": DTAN_ENC_LAYERS,
        "enc_heads": DTAN_ENC_HEADS,
        "enc_ff": DTAN_ENC_FF,
        "head_hidden": DTAN_HEAD_HIDDEN,
        "optimizer": DTAN_OPTIMIZER,
        "loss": DTAN_LOSS,
        "scheduler": DTAN_SCHEDULER,
        "weight_decay": cfg.weight_decay,
        "im_lambda": cfg.im_lambda,
        "im_epoch": cfg.im_epoch,
        "epochs": cfg.finetune_epochs,
        "batch_size": cfg.finetune_batch_size,
        "lr": cfg.finetune_lr,
        "selection_metric": "val L1 loss (mean of per-batch L1)",
        "early_stopping": "disabled (DTAN runs all epochs)",
        "mlm_pretraining": "disabled (DTAN has no MLM stage)",
    }
    payload["residue_encoding"] = {
        "pipeline": "AAIndex1(566) -> StandardScaler -> DenoisingAutoencoder(566,200,64) -> 64-d per-residue encoding",
        "aaindex_path": str(AAINDEX_PATH),
        "aaindex_sha256": file_sha256(AAINDEX_PATH) if AAINDEX_PATH.exists() else None,
        "aaindex_records": AAINDEX_INPUT_DIM,
        "na_policy": "按 DTAN src/feature.py 直接取值，不做缺失值填充",
        "dae_cache": str(DAE_CACHE_PATH),
        "dae_epochs_if_trained": DAE_EPOCHS,
        "dae_lr": DAE_LR,
        "dae_weight_decay": DAE_WEIGHT_DECAY,
        "retrain_requested": cfg.retrain_dae,
    }
    payload["notes"] = {
        "pretrain_sequence_count": "窗口起点前的历史 FASTA 序列数，仅用于统计，未参与训练",
        "selection_metric": "验证集 L1 loss（每个 batch L1 的均值）最低者；与 DTAN src/evaluate.py 一致，无早停",
        "evaluation_protocol": "训练期间只评估验证集；训练结束后用最佳权重对测试集评估一次（上传脚本的评估规则）",
        "dtan_reference_setting": f"DTAN {cfg.subtype} 实验：20 轮、batch 128、Adam(1e-3,1e-5)、L1、CosineAnnealingLR、im_lambda=3e-5/im_epoch=10、subtype={cfg.subtype}",
        "missing_metadata": (
            "主表毒株缺少 metadata 日期即剔除；Smith 缺失 metadata 时回退到 HA year（与原脚本一致）"
            if cfg.subtype == "H3"
            else "主表毒株缺少 metadata 日期即剔除；H1 无 Smith 数据，无年份回退分支"
        ),
        "sequence_augmentation": "未使用（DTAN 输入为定长残基编码矩阵）",
        "memory_note": "按唯一序列缓存 64xL 编码后再拼成 (64,2,L)，与 DTAN 逐对编码数值相同，仅减少内存占用",
    }
    return payload


def ensure_input_files(cfg: BenchmarkConfig, distance_configs: Dict[str, DistanceConfig]) -> None:
    required = [cfg.metadata_path, AAINDEX_PATH, *cfg.pretrain_fastas]
    for distance_cfg in distance_configs.values():
        required.extend([distance_cfg.ha_path, distance_cfg.hi_path])
        if distance_cfg.extra_ha_path is not None:
            required.append(distance_cfg.extra_ha_path)
        if distance_cfg.extra_hi_path is not None:
            required.append(distance_cfg.extra_hi_path)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_random_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_collection_date(value: object) -> Tuple[date, str]:
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        year, month, day = map(int, text.split("-"))
        return date(year, month, day), "metadata_day"
    if re.fullmatch(r"\d{4}-\d{2}", text):
        year, month = map(int, text.split("-"))
        return date(year, month, 15), "metadata_month_midpoint"
    if re.fullmatch(r"\d{4}", text):
        return date(int(text), 7, 1), "metadata_year_midpoint"
    raise ValueError(f"Unsupported Collection_Date format: {value!r}")


def date_from_year(year: object) -> Tuple[date, str]:
    return date(int(year), 7, 1), "ha_year_midpoint"


def normalize_strain_name(name: object) -> str:
    text = str(name).strip().lower()
    text = text.split("|")[0].strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_metadata_dates(path: Path) -> Dict[str, Tuple[date, str]]:
    df = pd.read_csv(path)
    required = {"header", "Collection_Date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata file {path} missing columns: {sorted(missing)}")
    mapping: Dict[str, Tuple[date, str]] = {}
    for row in df.itertuples(index=False):
        key = normalize_strain_name(getattr(row, "header"))
        try:
            parsed = parse_collection_date(getattr(row, "Collection_Date"))
        except ValueError:
            continue
        mapping.setdefault(key, parsed)
    return mapping


def is_smith_path(path: Path) -> bool:
    return "smith" in path.stem.lower()


def _make_fasta_record(header: str, sequence: str, fasta_path: Path, metadata_dates: Dict[str, Tuple[date, str]]) -> Optional[dict]:
    key = normalize_strain_name(header)
    if key in metadata_dates:
        collection_date, date_source = metadata_dates[key]
    elif is_smith_path(fasta_path):
        year_match = re.search(r"/(\d{4})(?:\b|\s|\||$)", header)
        if not year_match:
            raise ValueError(f"Cannot infer year from Smith FASTA header without metadata match: {header}")
        collection_date, date_source = date_from_year(year_match.group(1))
    else:
        return None
    return {
        "header": header,
        "name_key": key,
        "seq": sequence,
        "collection_date": collection_date,
        "date_source": date_source,
        "fasta_path": str(fasta_path),
    }


def load_fasta_records(paths: Sequence[Path], metadata_dates: Dict[str, Tuple[date, str]]) -> Tuple[List[dict], Dict[str, int]]:
    records: List[dict] = []
    excluded_counts = {"missing_main_metadata": 0}
    for fasta_path in paths:
        current_header: Optional[str] = None
        chunks: List[str] = []
        with open(fasta_path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_header is not None:
                        record = _make_fasta_record(current_header, "".join(chunks), fasta_path, metadata_dates)
                        if record is None:
                            excluded_counts["missing_main_metadata"] += 1
                        else:
                            records.append(record)
                    current_header = line[1:].strip()
                    chunks = []
                else:
                    chunks.append(line)
            if current_header is not None:
                record = _make_fasta_record(current_header, "".join(chunks), fasta_path, metadata_dates)
                if record is None:
                    excluded_counts["missing_main_metadata"] += 1
                else:
                    records.append(record)
    return records, excluded_counts


def build_windows(years: Sequence[int], hemispheres: Sequence[str], max_windows: Optional[int] = None) -> List[WindowSpec]:
    windows: List[WindowSpec] = []
    for year in years:
        for hemisphere in hemispheres:
            if hemisphere == "NH":
                circ_start = date(year - 1, 9, 1)
                circ_end = date(year, 2, 1)
            elif hemisphere == "SH":
                circ_start = date(year, 2, 1)
                circ_end = date(year, 9, 1)
            else:
                raise ValueError(f"Unsupported hemisphere: {hemisphere}")
            windows.append(
                WindowSpec(
                    window_label=f"{year}_{hemisphere}",
                    year=int(year),
                    hemisphere=hemisphere,
                    circ_start=circ_start,
                    circ_end_exclusive=circ_end,
                )
            )
    if max_windows is not None:
        windows = windows[:max_windows]
    return windows


def select_pretrain_records(records: Sequence[dict], window: WindowSpec) -> List[dict]:
    selected = [record for record in records if record["collection_date"] < window.circ_start]
    if not selected:
        raise ValueError(f"No historical pretraining sequences for {window.window_label}")
    return selected


def write_windows_csv(result_root: Path, windows: Sequence[WindowSpec], pretrain_counts: Dict[str, int]) -> None:
    rows = []
    for window in windows:
        rows.append(
            {
                "window_label": window.window_label,
                "year": window.year,
                "hemisphere": window.hemisphere,
                "circ_start": window.circ_start.isoformat(),
                "circ_end_exclusive": window.circ_end_exclusive.isoformat(),
                "pretrain_sequence_count": pretrain_counts.get(window.window_label, 0),
            }
        )
    pd.DataFrame(rows).to_csv(result_root / "windows.csv", index=False)


def _load_one_pair_source(
    ha_path: Path,
    hi_path: Path,
    metadata_dates: Dict[str, Tuple[date, str]],
    source_dataset: str,
    distance_column: str = "distance",
) -> pd.DataFrame:
    ha_df = pd.read_csv(ha_path)
    hi_df = pd.read_csv(hi_path)
    required_ha = {"index", "name", "year", "seq"}
    required_hi = {"at_index", "sr_index", distance_column}
    missing_ha = required_ha - set(ha_df.columns)
    missing_hi = required_hi - set(hi_df.columns)
    if missing_ha:
        raise ValueError(f"{ha_path} missing columns: {sorted(missing_ha)}")
    if missing_hi:
        raise ValueError(f"{hi_path} missing columns: {sorted(missing_hi)}")

    ha_records = {}
    missing_metadata_indices = set()
    for row in ha_df.itertuples(index=False):
        idx = int(getattr(row, "index"))
        name = getattr(row, "name")
        key = normalize_strain_name(name)
        if key in metadata_dates:
            collection_date, date_source = metadata_dates[key]
        elif source_dataset == "H3N2_smith":
            collection_date, date_source = date_from_year(getattr(row, "year"))
        else:
            missing_metadata_indices.add(idx)
            continue
        ha_records[idx] = {
            "name": name,
            "seq": getattr(row, "seq"),
            "date": collection_date,
            "date_source": date_source,
        }

    rows = []
    excluded_pair_count = 0
    excluded_missing_distance = 0
    for _, row in hi_df.iterrows():
        at_index = int(row["at_index"])
        sr_index = int(row["sr_index"])
        if at_index in missing_metadata_indices or sr_index in missing_metadata_indices:
            excluded_pair_count += 1
            continue
        if at_index not in ha_records or sr_index not in ha_records:
            continue
        if pd.isna(row[distance_column]):
            excluded_missing_distance += 1
            continue
        at = ha_records[at_index]
        sr = ha_records[sr_index]
        rows.append(
            {
                "source_dataset": source_dataset,
                "at_index": at_index,
                "sr_index": sr_index,
                "at_name": at["name"],
                "sr_name": sr["name"],
                "at_seq": at["seq"],
                "sr_seq": sr["seq"],
                "at_date": at["date"],
                "sr_date": sr["date"],
                "at_date_source": at["date_source"],
                "sr_date_source": sr["date_source"],
                "distance": float(row[distance_column]),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.attrs["excluded_missing_metadata_strains"] = len(missing_metadata_indices)
    out_df.attrs["excluded_missing_metadata_pairs"] = excluded_pair_count
    out_df.attrs["excluded_missing_distance_pairs"] = excluded_missing_distance
    return out_df


def load_pair_table(distance_cfg: DistanceConfig, metadata_dates: Dict[str, Tuple[date, str]], subtype: str) -> pd.DataFrame:
    main_source = "H1N1_N2" if subtype == "H1" else "H3N2"
    main_df = _load_one_pair_source(
        distance_cfg.ha_path,
        distance_cfg.hi_path,
        metadata_dates,
        main_source,
        distance_cfg.distance_column,
    )
    if distance_cfg.extra_ha_path is not None and distance_cfg.extra_hi_path is not None:
        smith_df = _load_one_pair_source(
            distance_cfg.extra_ha_path,
            distance_cfg.extra_hi_path,
            metadata_dates,
            "H3N2_smith",
            distance_cfg.distance_column,
        )
        pair_df = pd.concat([main_df, smith_df], ignore_index=True)
    else:
        pair_df = main_df
    pair_df["distance_type"] = distance_cfg.distance_type
    pair_df["class_label"] = (pair_df["distance"] >= distance_cfg.threshold).astype(int)
    pair_df.attrs["excluded_missing_metadata_strains"] = int(main_df.attrs.get("excluded_missing_metadata_strains", 0))
    pair_df.attrs["excluded_missing_metadata_pairs"] = int(main_df.attrs.get("excluded_missing_metadata_pairs", 0))
    pair_df.attrs["excluded_missing_distance_pairs"] = int(main_df.attrs.get("excluded_missing_distance_pairs", 0))
    return pair_df


def assert_window_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, window: WindowSpec) -> None:
    historical = pd.concat([train_df, val_df], ignore_index=True)
    if not historical.empty:
        if not (historical["at_date"] < window.circ_start).all():
            raise AssertionError(f"Train/val antigen date leakage in {window.window_label}")
        if not (historical["sr_date"] < window.circ_start).all():
            raise AssertionError(f"Train/val serum date leakage in {window.window_label}")
    if not test_df.empty:
        in_window = (test_df["at_date"] >= window.circ_start) & (test_df["at_date"] < window.circ_end_exclusive)
        if not in_window.all():
            raise AssertionError(f"Test antigen date outside benchmark window in {window.window_label}")
        if not (test_df["sr_date"] < window.circ_start).all():
            raise AssertionError(f"Test serum date leakage in {window.window_label}")


def split_pairs_for_window(
    pair_df: pd.DataFrame,
    window: WindowSpec,
    val_ratio: float,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_all = pair_df[(pair_df["at_date"] < window.circ_start) & (pair_df["sr_date"] < window.circ_start)].copy()
    test_df = pair_df[
        (pair_df["at_date"] >= window.circ_start)
        & (pair_df["at_date"] < window.circ_end_exclusive)
        & (pair_df["sr_date"] < window.circ_start)
    ].copy()
    if len(train_all) < 2:
        raise ValueError(f"Too few train pairs for {window.window_label}: {len(train_all)}")
    train_df, val_df = train_test_split(train_all, test_size=val_ratio, random_state=random_seed, shuffle=True)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    assert_window_split(train_df, val_df, test_df, window)
    return train_df, val_df, test_df


def load_aaindex_matrix(path: Path = AAINDEX_PATH) -> np.ndarray:
    """按 DTAN ``src/feature.py`` 的 ``init_embedding`` 构建 20 x 566 的 AAIndex1 矩阵。

    记录按 accession code 排序，氨基酸按 "ACDEFGHIKLMNPQRSTVWY" 排序。
    直接取值，不做缺失值填充。若数据源里某项为 NA，会成为 NaN。
    """
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    codes = sorted(records.keys())
    if len(codes) != AAINDEX_INPUT_DIM:
        raise ValueError(f"{path} has {len(codes)} records; expected {AAINDEX_INPUT_DIM}")
    matrix = np.empty((len(AA_LIST), len(codes)), dtype=np.float32)
    for row, aa in enumerate(AA_LIST):
        for column, code in enumerate(codes):
            matrix[row, column] = records[code]["values"][aa]
    return matrix


def train_dae(scaled: np.ndarray, seed: int) -> Tuple[DenoisingAutoencoder, float]:
    """按 DTAN src/feature.py 设置训练去噪自编码器。"""
    torch.manual_seed(seed)
    model = DenoisingAutoencoder(AAINDEX_INPUT_DIM, DAE_HIDDEN_DIM, DTAN_AE_DIM)
    tensor = torch.tensor(scaled, dtype=torch.float32)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=DAE_LR, weight_decay=DAE_WEIGHT_DECAY)
    best_loss = float("inf")
    best_state = None
    for _ in range(1, DAE_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(tensor), tensor)
        loss.backward()
        optimizer.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = model.state_dict().copy()
    if best_state is None:
        raise RuntimeError("Denoising autoencoder training produced no state")
    model.load_state_dict(best_state)
    return model, best_loss


class DTANResidueEncoder:
    """DTAN 残基表征：AAIndex1 566 维 -> StandardScaler -> DAE -> 20x64 编码。

    缓存固定为 ``metadata/ae_model_64.joblib``，存在则直接加载；不存在（或 ``--retrain-dae``）
    时训练 1500 轮并写回该路径，同时把 20x64 编码导出为 ``metadata/ae_model_64.csv``。
    所有 20 个氨基酸共用同一编码表。
    """

    def __init__(self, retrain: bool, seed: int):
        self.aaindex_sha256 = file_sha256(AAINDEX_PATH)
        self.origin = load_aaindex_matrix()
        scaled = StandardScaler().fit_transform(self.origin)
        if not np.isfinite(scaled).all():
            raise ValueError("AAIndex1 standardization produced non-finite values")

        self.trained_this_run = bool(retrain or not DAE_CACHE_PATH.exists())
        if self.trained_this_run:
            model, self.training_loss = train_dae(scaled, seed)
            DAE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, DAE_CACHE_PATH)
        else:
            self.training_loss = None
            model = joblib.load(DAE_CACHE_PATH)
        self.cache_path = DAE_CACHE_PATH

        model.eval()
        with torch.no_grad():
            embedding = model.get_encoding(torch.tensor(scaled, dtype=torch.float32)).numpy()
        if not np.isfinite(embedding).all():
            raise ValueError("Denoising autoencoder produced non-finite residue encodings")
        self.embedding = np.asarray(embedding, dtype=np.float32)
        if self.embedding.shape != (len(AA_LIST), DTAN_AE_DIM):
            raise ValueError(f"Unexpected residue encoding shape {self.embedding.shape}; expect (20, {DTAN_AE_DIM})")
        self.embedding_sha256 = hashlib.sha256(self.embedding.tobytes()).hexdigest()
        self.aa_dim = int(self.embedding.shape[1])
        self.aa_index = {aa: index for index, aa in enumerate(AA_LIST)}
        self.cache: Dict[str, np.ndarray] = {}

        pd.DataFrame(self.embedding.T, columns=AA_LIST).to_csv(DAE_REFERENCE_CSV, index=False)

    def describe(self) -> dict:
        return {
            "pipeline": "AAIndex1 -> StandardScaler -> DenoisingAutoencoder(566,200,64)",
            "aaindex_path": str(AAINDEX_PATH),
            "aaindex_sha256": self.aaindex_sha256,
            "aaindex_records": AAINDEX_INPUT_DIM,
            "dae_cache": str(self.cache_path),
            "dae_cache_sha256": file_sha256(self.cache_path),
            "dae_encoding_csv": str(DAE_REFERENCE_CSV),
            "dae_trained_this_run": self.trained_this_run,
            "dae_training_loss": self.training_loss,
            "encoding_shape": [int(self.embedding.shape[0]), int(self.embedding.shape[1])],
            "encoding_sha256": self.embedding_sha256,
        }

    def _encode_sequence(self, sequence: str) -> np.ndarray:
        encoded = np.zeros((self.aa_dim, len(sequence)), dtype=np.float32)
        for position, aa in enumerate(sequence):
            index = self.aa_index.get(aa)
            if index is not None:
                encoded[:, position] = self.embedding[index]
        return encoded

    def get(self, sequence: object) -> np.ndarray:
        seq = str(sequence)
        cached = self.cache.get(seq)
        if cached is None:
            cached = self._encode_sequence(seq)
            self.cache[seq] = cached
        return cached

    @staticmethod
    def sequence_length(sequences: Sequence[object]) -> int:
        lengths = {len(str(sequence)) for sequence in sequences}
        if len(lengths) != 1:
            raise ValueError(f"DTAN requires one fixed sequence length; got {sorted(lengths)}")
        return lengths.pop()


class DTANPairDataset(Dataset):
    """把（抗原, 血清）序列对转成 DTAN 输入：特征张量 + 毒株 one-hot。"""

    def __init__(
        self,
        pair_df: pd.DataFrame,
        features: Dict[str, np.ndarray],
        at_encoded: np.ndarray,
        sr_encoded: np.ndarray,
    ):
        self.df = pair_df.reset_index(drop=True)
        self.features = features
        self.at_encoded = at_encoded
        self.sr_encoded = sr_encoded

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        pair_features = np.stack([self.features[row["at_seq"]], self.features[row["sr_seq"]]], axis=1)
        y_dist = torch.tensor(float(row["distance"]), dtype=torch.float32)
        y_class = torch.tensor(int(row["class_label"]), dtype=torch.long)
        at_meta = torch.from_numpy(self.at_encoded[idx]).float()
        sr_meta = torch.from_numpy(self.sr_encoded[idx]).float()
        return torch.from_numpy(pair_features).float(), y_dist, y_class, at_meta, sr_meta


def fit_name_encoder(names: pd.Series) -> OneHotEncoder:
    encoder = OneHotEncoder(handle_unknown="ignore")
    encoder.fit(np.array(list(names)).reshape(-1, 1))
    return encoder


def encode_names(encoder: OneHotEncoder, names: pd.Series) -> np.ndarray:
    return encoder.transform(np.array(list(names)).reshape(-1, 1)).toarray()


def build_dtan_model(seq_len: int, at_dim: int, sr_dim: int, subtype: str) -> TransformerPairModel:
    model_args = argparse.Namespace(model="full", subtype=subtype, device=DEVICE, ae_dim=DTAN_AE_DIM)
    model_cfg = TransformerModelConfig(
        in_channels=DTAN_AE_DIM,
        d_model=DTAN_D_MODEL,
        max_len=seq_len,
        enc_layers=DTAN_ENC_LAYERS,
        enc_heads=DTAN_ENC_HEADS,
        enc_ff=DTAN_ENC_FF,
        dropout=0.1,
        task="regression",
        head_hidden=DTAN_HEAD_HIDDEN,
    )
    return TransformerPairModel(model_args, model_cfg, at_dim=at_dim, sr_dim=sr_dim).to(DEVICE)


def _safe_auc(y_true, y_score):
    try:
        return roc_auc_score(y_true, y_score)
    except Exception:
        return np.nan


def _safe_auprc(y_true, y_score):
    try:
        return average_precision_score(y_true, y_score)
    except Exception:
        return np.nan


def regression_classification_metrics(
    y_true_dist: np.ndarray,
    y_true_cls: np.ndarray,
    y_pred_dist: np.ndarray,
    threshold: float,
) -> Tuple[dict, dict]:
    mse = mean_squared_error(y_true_dist, y_pred_dist)
    reg = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true_dist, y_pred_dist)),
        "r2": float(r2_score(y_true_dist, y_pred_dist)) if len(y_true_dist) > 1 else np.nan,
    }
    y_pred_bin = (y_pred_dist >= threshold).astype(int)
    clf = {
        "acc": float(accuracy_score(y_true_cls, y_pred_bin)),
        "auc": _safe_auc(y_true_cls, y_pred_dist),
        "auprc": _safe_auprc(y_true_cls, y_pred_dist),
        "f1": float(f1_score(y_true_cls, y_pred_bin, zero_division=0)),
        "precision": float(precision_score(y_true_cls, y_pred_bin, zero_division=0)),
        "recall": float(recall_score(y_true_cls, y_pred_bin, zero_division=0)),
    }
    return reg, clf


def evaluate_validation(model: nn.Module, dataloader: DataLoader, threshold: float) -> Tuple[float, dict, dict]:
    """按 DTAN src/evaluate.py 计算验证集 L1 loss（每个 batch L1 的均值）。

    同时计算上传脚本的回归/分类指标，仅用于日志与 best_val_rmse 记录。
    """
    model.eval()
    criterion = nn.L1Loss()
    batch_losses: List[float] = []
    y_true_dist, y_true_cls, y_pred_dist = [], [], []
    with torch.no_grad():
        for inputs, batch_dist, batch_cls, at_meta, sr_meta in dataloader:
            inputs = inputs.to(DEVICE)
            at_meta = at_meta.to(DEVICE)
            sr_meta = sr_meta.to(DEVICE)
            targets = batch_dist.to(DEVICE).float().unsqueeze(-1)
            preds = model(inputs, at_meta, sr_meta)
            batch_losses.append(float(criterion(preds, targets).item()))
            preds_flat = preds.squeeze(-1).cpu().numpy()
            y_pred_dist.extend(preds_flat.tolist())
            y_true_dist.extend(batch_dist.numpy().tolist())
            y_true_cls.extend(batch_cls.numpy().tolist())
    reg, clf = regression_classification_metrics(
        np.array(y_true_dist, dtype=float).ravel(),
        np.array(y_true_cls, dtype=int).ravel(),
        np.array(y_pred_dist, dtype=float).ravel(),
        threshold,
    )
    val_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
    return val_loss, reg, clf


def evaluate_model(model: nn.Module, dataloader: DataLoader, threshold: float) -> Tuple[dict, dict]:
    model.eval()
    y_true_dist, y_true_cls, y_pred_dist = [], [], []
    with torch.no_grad():
        for inputs, batch_dist, batch_cls, at_meta, sr_meta in dataloader:
            inputs = inputs.to(DEVICE)
            at_meta = at_meta.to(DEVICE)
            sr_meta = sr_meta.to(DEVICE)
            preds = model(inputs, at_meta, sr_meta).squeeze(-1).cpu().numpy()
            y_pred_dist.extend(preds.tolist())
            y_true_dist.extend(batch_dist.numpy().tolist())
            y_true_cls.extend(batch_cls.numpy().tolist())
    return regression_classification_metrics(
        np.array(y_true_dist, dtype=float).ravel(),
        np.array(y_true_cls, dtype=int).ravel(),
        np.array(y_pred_dist, dtype=float).ravel(),
        threshold,
    )


def predict_pairs(model: nn.Module, dataloader: DataLoader) -> List[float]:
    model.eval()
    preds_all: List[float] = []
    with torch.no_grad():
        for inputs, _, _, at_meta, sr_meta in dataloader:
            inputs = inputs.to(DEVICE)
            at_meta = at_meta.to(DEVICE)
            sr_meta = sr_meta.to(DEVICE)
            preds = model(inputs, at_meta, sr_meta).squeeze(-1).cpu().numpy()
            preds_all.extend(float(x) for x in preds.tolist())
    return preds_all


def finetune_and_evaluate(
    cfg: BenchmarkConfig,
    distance_cfg: DistanceConfig,
    window: WindowSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pretrain_sequence_count: int,
    feature_bank: DTANResidueEncoder,
) -> dict:
    out_dir = cfg.result_root / distance_cfg.distance_type / window.window_label
    out_dir.mkdir(parents=True, exist_ok=True)

    at_encoder = fit_name_encoder(train_df["at_name"])
    sr_encoder = fit_name_encoder(train_df["sr_name"])

    all_sequences = pd.unique(
        np.concatenate(
            [
                train_df["at_seq"].values,
                train_df["sr_seq"].values,
                val_df["at_seq"].values,
                val_df["sr_seq"].values,
                test_df["at_seq"].values,
                test_df["sr_seq"].values,
            ]
        )
    )
    seq_len = DTANResidueEncoder.sequence_length(all_sequences)
    train_features = {seq: feature_bank.get(seq) for seq in pd.unique(np.concatenate([train_df["at_seq"].values, train_df["sr_seq"].values]))}
    val_features = {seq: feature_bank.get(seq) for seq in pd.unique(np.concatenate([val_df["at_seq"].values, val_df["sr_seq"].values]))}
    test_features = {seq: feature_bank.get(seq) for seq in pd.unique(np.concatenate([test_df["at_seq"].values, test_df["sr_seq"].values]))}

    train_ds = DTANPairDataset(train_df, train_features, encode_names(at_encoder, train_df["at_name"]), encode_names(sr_encoder, train_df["sr_name"]))
    val_ds = DTANPairDataset(val_df, val_features, encode_names(at_encoder, val_df["at_name"]), encode_names(sr_encoder, val_df["sr_name"]))
    test_ds = DTANPairDataset(test_df, test_features, encode_names(at_encoder, test_df["at_name"]), encode_names(sr_encoder, test_df["sr_name"]))

    model = build_dtan_model(seq_len, train_ds.at_encoded.shape[1], train_ds.sr_encoded.shape[1], cfg.subtype)

    train_loader = DataLoader(train_ds, batch_size=cfg.finetune_batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.finetune_lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.finetune_epochs, eta_min=1e-7
    )
    criterion = nn.L1Loss()
    best_val_loss = float("inf")
    best_val_rmse = float("nan")
    best_val_mae = float("nan")
    best_epoch = 0
    best_path = out_dir / "finetuned_best.pt"
    train_log_rows = []

    for epoch in range(1, cfg.finetune_epochs + 1):
        model.train()
        epoch_losses = []
        epoch_maes = []
        use_attn_reg = cfg.im_lambda > 0 and epoch < cfg.im_epoch
        progress = tqdm(train_loader, desc=f"FT {distance_cfg.distance_type} {window.window_label} epoch {epoch}/{cfg.finetune_epochs}")
        for inputs, y_dist, _, at_meta, sr_meta in progress:
            inputs = inputs.to(DEVICE)
            at_meta = at_meta.to(DEVICE)
            sr_meta = sr_meta.to(DEVICE)
            y_dist = y_dist.to(DEVICE).float().unsqueeze(-1)
            if use_attn_reg:
                preds, attn_info = model(inputs, at_meta, sr_meta, True)
                task_loss = criterion(preds, y_dist)
                reg_loss = model.get_attn_loss(
                    attn_info["incoming1_last"],
                    attn_info["incoming2_last"],
                    length=inputs.shape[-1],
                )
                loss = task_loss + cfg.im_lambda * reg_loss
            else:
                preds = model(inputs, at_meta, sr_meta)
                loss = criterion(preds, y_dist)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            epoch_maes.append(float(criterion(preds.detach(), y_dist).item()))
            progress.set_postfix(loss=f"{loss.item():.4f}")

        val_loss, val_reg, val_clf = evaluate_validation(model, val_loader, threshold=distance_cfg.threshold)
        scheduler.step()
        train_log_rows.append(
            {
                "distance_type": distance_cfg.distance_type,
                "window_label": window.window_label,
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_losses)) if epoch_losses else np.nan,
                "train_mae": float(np.mean(epoch_maes)) if epoch_maes else np.nan,
                "attn_reg": int(use_attn_reg),
                "val_loss": val_loss,
                "val_rmse": val_reg["rmse"],
                "val_mae": val_reg["mae"],
                "val_r2": val_reg["r2"],
                "val_acc": val_clf["acc"],
                "val_auc": val_clf["auc"],
            }
        )
        pd.DataFrame(train_log_rows).to_csv(out_dir / "train_log.csv", index=False)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_rmse = val_reg["rmse"]
            best_val_mae = val_reg["mae"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

    if not best_path.exists():
        raise RuntimeError(f"Fine-tuning did not produce checkpoint: {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    test_reg, test_clf = evaluate_model(model, test_loader, threshold=distance_cfg.threshold)
    pred_distances = predict_pairs(model, test_loader)

    pred_df = test_df.copy()
    pred_df["pred_distance"] = pred_distances
    pred_df["true_distance"] = pred_df["distance"]
    pred_df["true_class"] = pred_df["class_label"]
    pred_df["pred_class"] = (pred_df["pred_distance"] >= distance_cfg.threshold).astype(int)
    pred_df["threshold"] = distance_cfg.threshold
    pred_df["window_label"] = window.window_label
    pred_df["distance_type"] = distance_cfg.distance_type
    export_cols = [
        "distance_type",
        "window_label",
        "at_index",
        "sr_index",
        "at_name",
        "sr_name",
        "at_date",
        "sr_date",
        "at_date_source",
        "sr_date_source",
        "true_distance",
        "pred_distance",
        "true_class",
        "pred_class",
        "threshold",
        "source_dataset",
    ]
    pred_df[export_cols].to_csv(out_dir / "predictions.csv", index=False)

    return {
        "distance_type": distance_cfg.distance_type,
        "window_label": window.window_label,
        "year": window.year,
        "hemisphere": window.hemisphere,
        "circ_start": window.circ_start.isoformat(),
        "circ_end_exclusive": window.circ_end_exclusive.isoformat(),
        "threshold": distance_cfg.threshold,
        "pretrain_sequence_count": pretrain_sequence_count,
        "train_pair_count": len(train_df),
        "val_pair_count": len(val_df),
        "test_pair_count": len(test_df),
        "best_epoch": best_epoch,
        "best_val_rmse": best_val_rmse,
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "test_mse": test_reg["mse"],
        "test_rmse": test_reg["rmse"],
        "test_mae": test_reg["mae"],
        "test_r2": test_reg["r2"],
        "test_acc": test_clf["acc"],
        "test_auc": test_clf["auc"],
        "test_auprc": test_clf["auprc"],
        "test_f1": test_clf["f1"],
        "test_precision": test_clf["precision"],
        "test_recall": test_clf["recall"],
    }


def dry_run_summary_row(distance_cfg: DistanceConfig, window: WindowSpec, pretrain_sequence_count: int, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    row = {column: np.nan for column in SUMMARY_COLUMNS}
    row.update(
        {
            "distance_type": distance_cfg.distance_type,
            "window_label": window.window_label,
            "year": window.year,
            "hemisphere": window.hemisphere,
            "circ_start": window.circ_start.isoformat(),
            "circ_end_exclusive": window.circ_end_exclusive.isoformat(),
            "threshold": distance_cfg.threshold,
            "pretrain_sequence_count": pretrain_sequence_count,
            "train_pair_count": len(train_df),
            "val_pair_count": len(val_df),
            "test_pair_count": len(test_df),
        }
    )
    return row


def write_summary(result_root: Path, distance_type: str, rows: Sequence[dict]) -> None:
    out_dir = result_root / distance_type
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows), columns=SUMMARY_COLUMNS).to_csv(out_dir / "summary.csv", index=False)


def write_skipped(result_root: Path, rows: Sequence[dict], distance_type: Optional[str] = None) -> None:
    out_dir = result_root if distance_type is None else result_root / distance_type
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows), columns=SKIPPED_COLUMNS).to_csv(out_dir / "skipped_windows.csv", index=False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    set_random_seed(cfg.random_seed)
    cfg.result_root.mkdir(parents=True, exist_ok=True)

    distance_configs = build_distance_configs(cfg.subtype, cfg.data_dir)
    ensure_input_files(cfg, distance_configs)
    with open(cfg.result_root / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(config_to_jsonable(cfg), handle, ensure_ascii=False, indent=2)

    metadata_dates = load_metadata_dates(cfg.metadata_path)
    fasta_records, fasta_excluded_counts = load_fasta_records(cfg.pretrain_fastas, metadata_dates)
    windows = build_windows(cfg.years, cfg.hemispheres, cfg.max_windows)
    pretrain_counts = {window.window_label: len(select_pretrain_records(fasta_records, window)) for window in windows}
    write_windows_csv(cfg.result_root, windows, pretrain_counts)

    selected_distances = [cfg.only_distance] if cfg.only_distance else ["NHT", "AHT"]
    pair_tables = {
        distance_type: load_pair_table(distance_configs[distance_type], metadata_dates, cfg.subtype)
        for distance_type in selected_distances
    }

    print(f"Loaded metadata dates: {len(metadata_dates)}")
    print(f"Loaded FASTA records: {len(fasta_records)}")
    print(f"Excluded main FASTA records without metadata: {fasta_excluded_counts['missing_main_metadata']}")
    print(f"Built windows: {len(windows)}")
    for distance_type in selected_distances:
        pair_table = pair_tables[distance_type]
        print(f"Loaded {distance_type} pairs: {len(pair_table)}")
        print(
            f"Excluded {distance_type} main HA strains without metadata: "
            f"{pair_table.attrs.get('excluded_missing_metadata_strains', 0)}"
        )
        print(
            f"Excluded {distance_type} pairs involving main HA strains without metadata: "
            f"{pair_table.attrs.get('excluded_missing_metadata_pairs', 0)}"
        )
        print(
            f"Excluded {distance_type} pairs with empty distance: "
            f"{pair_table.attrs.get('excluded_missing_distance_pairs', 0)}"
        )

    feature_bank = None
    if not cfg.dry_run:
        feature_bank = DTANResidueEncoder(
            retrain=cfg.retrain_dae,
            seed=cfg.random_seed,
        )
        encoder_info = feature_bank.describe()
        print(
            "Residue encoder: "
            f"DAE trained_this_run={encoder_info['dae_trained_this_run']}, "
            f"cache={encoder_info['dae_cache']}, "
            f"encoding_sha256={encoder_info['encoding_sha256'][:16]}"
        )
        if encoder_info["dae_training_loss"] is not None:
            print(f"Denoising autoencoder training loss: {encoder_info['dae_training_loss']:.6f}")
            print("WARNING: 本次重新训练 DAE，已覆盖 metadata/ae_model_64.joblib 与同名 CSV；并行分片会互相覆盖，请串行运行。")
        config_path = cfg.result_root / "run_config.json"
        with open(config_path, "r", encoding="utf-8") as handle:
            saved_config = json.load(handle)
        saved_config["residue_encoder"] = encoder_info
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(saved_config, handle, ensure_ascii=False, indent=2)

    skipped_rows = []
    summaries: Dict[str, List[dict]] = {distance_type: [] for distance_type in selected_distances}
    for distance_type in selected_distances:
        (cfg.result_root / distance_type).mkdir(parents=True, exist_ok=True)

    for window in windows:
        selected_pretrain_records = select_pretrain_records(fasta_records, window)

        for distance_type in selected_distances:
            distance_cfg = distance_configs[distance_type]
            try:
                train_df, val_df, test_df = split_pairs_for_window(pair_tables[distance_type], window, cfg.val_ratio, cfg.random_seed)
            except ValueError as exc:
                skipped_rows.append(
                    {
                        "distance_type": distance_type,
                        "window_label": window.window_label,
                        "year": window.year,
                        "hemisphere": window.hemisphere,
                        "reason": str(exc),
                    }
                )
                print(f"Skipped {distance_type} {window.window_label}: {exc}")
                continue

            print(f"{distance_type} {window.window_label}: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
            if test_df.empty:
                skipped_rows.append(
                    {
                        "distance_type": distance_type,
                        "window_label": window.window_label,
                        "year": window.year,
                        "hemisphere": window.hemisphere,
                        "pretrain_sequence_count": len(selected_pretrain_records),
                        "train_pair_count": len(train_df),
                        "val_pair_count": len(val_df),
                        "test_pair_count": len(test_df),
                        "reason": f"No test pairs for {window.window_label}",
                    }
                )
                print(f"Skipped {distance_type} {window.window_label}: no test pairs")
                continue
            if cfg.dry_run:
                summaries[distance_type].append(
                    dry_run_summary_row(distance_cfg, window, len(selected_pretrain_records), train_df, val_df, test_df)
                )
                continue

            summary_row = finetune_and_evaluate(
                cfg=cfg,
                distance_cfg=distance_cfg,
                window=window,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                pretrain_sequence_count=len(selected_pretrain_records),
                feature_bank=feature_bank,
            )
            summaries[distance_type].append(summary_row)
            write_summary(cfg.result_root, distance_type, summaries[distance_type])

    for distance_type, rows in summaries.items():
        write_summary(cfg.result_root, distance_type, rows)
        write_skipped(
            cfg.result_root,
            [row for row in skipped_rows if row["distance_type"] == distance_type],
            distance_type=distance_type,
        )
    write_skipped(cfg.result_root, skipped_rows)
    print(f"Completed. Results root: {cfg.result_root}")


if __name__ == "__main__":
    main()
