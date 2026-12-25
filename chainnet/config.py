"""Paths, lexicons, experimental grid and prices shared by the other modules."""
from __future__ import annotations

import os
from pathlib import Path


# ----------------------------------------------------------------------------
# Directories
# ----------------------------------------------------------------------------
def _default_base() -> Path:
    """The working directory: CHAINNET_BASE_DIR if set, the folder `chainnet`
    of Google Drive under Colab, ./chainnet_run elsewhere."""
    env = os.environ.get("CHAINNET_BASE_DIR")
    if env:
        return Path(env)
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/chainnet")
    if Path("/content").exists():
        return Path("/content/chainnet_run")
    return Path.cwd() / "chainnet_run"


BASE_DIR: Path = _default_base()
CACHE_DIR: Path = Path(os.environ.get("CHAINNET_CACHE_DIR", BASE_DIR / "cache"))
DATA_DIR: Path = Path(os.environ.get("CHAINNET_DATA_DIR", BASE_DIR / "data"))


def ensure_dirs() -> None:
    for d in (BASE_DIR, CACHE_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Lexicons and ChainNet
# ----------------------------------------------------------------------------
# The "+" edition keeps the proper-noun synsets inherited from WordNet 3.0,
# which ChainNet annotates and the base edition drops.
OEWN_VERSION = "oewn:2025+"
WN30_LEXICON = "omw-en:1.4"          # WordNet 3.0; its senses carry their sense keys

CHAINNET_URL = ("https://raw.githubusercontent.com/rowanhm/ChainNet/main/"
                "data/versions/chainnet_v1.0.json")
CHAINNET_JSON_PATH: Path = DATA_DIR / "chainnet.json"
CHAINNET_REPO_URL = "https://github.com/rowanhm/ChainNet.git"
CHAINNET_REPO_PATH: Path = DATA_DIR / "ChainNet"     # cloned for the parses of the annotators


# ----------------------------------------------------------------------------
# Experimental grid
# ----------------------------------------------------------------------------
# 45 settings of the small model and 27 of the large one.
MODEL_EFFORTS = {
    "gpt-5.6-luna": ["none", "low", "medium", "high", "xhigh"],
    "gpt-5.6-sol": ["none", "low", "medium"],
}
PROMPT_DESIGNS = ["A", "B", "C"]     # terse, standard, verbose
FEWSHOT_COUNTS = [0, 1, 3]           # worked examples: the first n of preprocessing.FEW_SHOTS

# The words of the worked examples are never evaluated.
EXCLUDED_WORDS = {"chicken", "market", "march"}

CHUNK_SIZE = 2500                    # requests per batch


# ----------------------------------------------------------------------------
# Prices of the Batch API in September 2026 (US dollars per million tokens)
# ----------------------------------------------------------------------------
PRICE_PER_1M = {
    "gpt-5.6-luna": {"input": 0.10, "output": 0.60},
    "gpt-5.6-sol": {"input": 2.00, "output": 10.00},
}
# Input tokens read from the cache are billed at 0.1 times the input price, and
# tokens written to it at 1.25 times.
CACHE_READ_MULT = 0.1
CACHE_WRITE_MULT = 1.25


def price_for(model: str) -> dict:
    """The prices of a model; dated snapshots have the prices of their family."""
    for family, price in PRICE_PER_1M.items():
        if model.startswith(family):
            return price
    raise KeyError(f"no price for the model {model}: add it to config.PRICE_PER_1M")
