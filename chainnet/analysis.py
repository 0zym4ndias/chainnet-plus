"""Scores, human agreement, significance, costs and figures. No API calls."""
from __future__ import annotations

import itertools
import json
import pickle
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config
from . import preprocessing as prep

METRICS = ("LOS", "uUAS", "uLAS")
METRIC_NAMES = {"LOS": "LOS", "uUAS": "UUAS", "uLAS": "ULAS"}
ROOT = "ROOT"


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def _edges(parse: dict, labelled: bool) -> set:
    """The undirected edges of a parse, one per sense: between the sense and its
    parent, or between a prototype and an artificial root."""
    edges = set()
    for s in parse["senses"]:
        edge = frozenset((s["id"], s.get("parent") or ROOT))
        edges.add((edge, s["label"]) if labelled else edge)
    return edges


def evaluate_graph(pred: dict, gold: dict) -> dict:
    """LOS, UUAS and ULAS of a parse against the gold parse of the same word.
    A parse is {'senses': [{'id', 'label', 'parent'}]}, with no parent for the
    prototypes.

    LOS is the share of the senses that have the correct label. For the
    attachment scores a parse is a set of undirected edges, one per sense;
    UUAS is the share of the gold edges that are predicted, and ULAS the share
    that are predicted with the correct label. The definitions are those of
    ChainNet (python/u3_parsing/s8_evaluate.py in its repository), where a
    prototype counts as attached to an artificial root. Here they are computed
    for each word."""
    predicted = {s["id"]: s["label"] for s in pred["senses"]}
    scores = {"LOS": float(np.mean([predicted.get(s["id"]) == s["label"] for s in gold["senses"]]))}
    for metric, labelled in (("uUAS", False), ("uLAS", True)):
        gold_edges = _edges(gold, labelled)
        scores[metric] = len(gold_edges & _edges(pred, labelled)) / len(gold_edges)
    return scores


def to_chainnet_labels(parse: dict) -> dict:
    """ChainNet treats a specialization as a metonymy and a generalization as a
    metaphor, so the labels of the model are mapped before the comparison."""
    mapping = {"specialization": "metonymy", "generalization": "metaphor"}
    return {"senses": [{**s, "label": mapping.get(s["label"], s["label"])} for s in parse["senses"]]}


def macro_mean(per_word: dict, metric: str) -> float:
    return float(np.mean([scores[metric] for scores in per_word.values()]))


def per_word_vector(per_word: dict, words: list, metric: str) -> list[float]:
    return [float(per_word[w][metric]) for w in words]


# ----------------------------------------------------------------------------
# The trained annotators of ChainNet
# ----------------------------------------------------------------------------
ANNOTATORS = ("annotator01", "annotator02", "annotator03")


def load_human_annotators() -> tuple[dict, list[str]]:
    """({word: {annotator: annotation}}, words) for the 100 nouns that the three
    trained annotators have in common. The annotations are pickled objects of
    the ChainNet repository, which is cloned on first use."""
    repo = config.CHAINNET_REPO_PATH
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", config.CHAINNET_REPO_URL, str(repo)], check=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    queues = json.loads((repo / "data" / "collection" / "queues.json").read_text(encoding="utf-8"))
    shared = {item.split(":")[0] for q in ("overlaps:1", "overlaps:2", "overlaps:3") for item in queues[q]}
    annotations: dict[str, dict] = defaultdict(dict)
    for annotator in ANNOTATORS:
        with open(repo / "bin" / "collection" / "output" / f"{annotator}.pkl", "rb") as f:
            for queue, words in pickle.load(f).items():
                if queue == "screener" or ":i" in queue:      # training, and repeated annotation
                    continue
                for word, annotation in words.items():
                    if word in shared:
                        annotations[word][annotator] = annotation
    words = sorted(w for w, a in annotations.items() if len(a) == 3 and w not in config.EXCLUDED_WORDS)
    print(f"{len(words)} nouns annotated by the three trained annotators")
    return dict(annotations), words


def human_parse(annotation, word: str) -> dict:
    """The parse of a trained annotator, cleaned like the gold standard
    (preprocessing.strip_split_virtual) and with the same sense identifiers."""
    raw = []
    for s in annotation.senses:
        virtual = bool(getattr(s, "is_virtual", False))
        raw.append({"sense_id": str(s.sense_id),
                    "wordnet_synset_id": None if virtual else prep.sensekey_to_synset_name(s.wordnet_sense_id),
                    "label": s.label.value,
                    "child_of": str(s.parent.sense_id) if s.parent is not None else None,
                    "is_virtual": virtual,
                    "is_split": bool(getattr(s, "is_mixed", False) or getattr(s, "is_split", False))})
    kept = prep.strip_split_virtual(raw)
    ids = {a["id"] for a in prep.align_senses(word)}
    names = {s["sense_id"]: s["wordnet_synset_id"] for s in kept if s["wordnet_synset_id"] in ids}
    senses = []
    for s in kept:
        if s["sense_id"] in names:
            node = {"id": names[s["sense_id"]], "label": s["label"]}
            if s["child_of"] in names:
                node["parent"] = names[s["child_of"]]
            senses.append(node)
    return {"senses": senses}


def _mean_scores(scores: list[dict]) -> dict:
    return {m: float(np.mean([s[m] for s in scores])) for m in METRICS}


def compute_human_scores(words: list[str], annotations: dict) -> tuple[dict, dict]:
    """Two dictionaries {word: scores}: the agreement of the trained annotators
    with each other (mean of the three pairs), and their agreement with the
    expert, whose parse is the gold standard (mean of the three annotators).
    The second is the human ceiling: the model is scored in the same way."""
    between, with_expert = {}, {}
    for word in words:
        parses = [human_parse(annotations[word][a], word) for a in ANNOTATORS]
        between[word] = _mean_scores([evaluate_graph(b, a) for a, b in itertools.combinations(parses, 2)])
        with_expert[word] = _mean_scores([evaluate_graph(p, prep.get_gold(word)) for p in parses])
    return between, with_expert


# ----------------------------------------------------------------------------
# Significance
# ----------------------------------------------------------------------------
def permutation_tests(differences, R: int = 5_000_000, seed: int = 42, block: int = 50_000) -> list[float]:
    """Two-sided p-values of paired comparisons, by a Monte Carlo permutation
    test with R permutations. `differences` has one row per comparison and one
    column per word: the score of a system minus the score of the other. The
    same permutations serve for all the comparisons."""
    d = np.atleast_2d(np.asarray(differences, dtype=np.float32)).T
    observed, extreme = np.abs(d.sum(axis=0)), np.zeros(d.shape[1])
    rng = np.random.default_rng(seed)
    for start in range(0, R, block):
        swaps = rng.integers(0, 2, size=(min(block, R - start), len(d)), dtype=np.int8)
        signs = (1 - 2 * swaps).astype(np.float32)
        extreme += (np.abs(signs @ d) >= observed - 1e-4).sum(axis=0)
    return ((1 + extreme) / (R + 1)).tolist()


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """p-values adjusted by the Benjamini-Hochberg procedure."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.clip(adjusted, 0, 1)
    return out.tolist()


# ----------------------------------------------------------------------------
# Costs
# ----------------------------------------------------------------------------
def usage_by(output_path: Path | str, key) -> dict:
    """Token usage in a batch output, summed by key(custom_id):
    {key: {'input', 'cached', 'output', 'n'}}. The reasoning tokens are part of
    the output tokens."""
    usage: dict = defaultdict(lambda: {"input": 0, "cached": 0, "output": 0, "n": 0})
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("error"):
                continue
            u, row = obj["response"]["body"].get("usage") or {}, usage[key(obj["custom_id"])]
            row["input"] += u.get("input_tokens", 0)
            row["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
            row["output"] += u.get("output_tokens", 0)
            row["n"] += 1
    return dict(usage)


def cost(usage: dict, model: str, cached: bool = True) -> float:
    """Cost in dollars. With cached=False every input token is priced in full."""
    price = config.price_for(model)
    tokens = usage["input"]
    if cached and usage["cached"]:
        tokens = (usage["cached"] * config.CACHE_READ_MULT
                  + (usage["input"] - usage["cached"]) * config.CACHE_WRITE_MULT)
    return (tokens * price["input"] + usage["output"] * price["output"]) / 1e6


def setting_of(custom_id: str) -> tuple:
    """(model, design, effort, number of examples) of a request."""
    return tuple(custom_id.split("|")[2:])


def full_price_cost_fn(output_paths: list, n_entries: int):
    """setting -> estimated cost of one run of the full dictionary: the mean
    cost of its requests on the evaluation set, every input token at the full
    price, times the number of entries. The files are searched in order."""
    tables = [usage_by(path, setting_of) for path in output_paths]

    def estimate(setting):
        usage = next(t[setting] for t in tables if setting in t)
        return cost(usage, setting[0], cached=False) / usage["n"] * n_entries
    return estimate


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
DESIGN_NAMES = {"A": "terse", "B": "standard", "C": "verbose"}
DESIGN_COLORS = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73"}
MODEL_NAMES = {"gpt-5.6-luna": "small model", "gpt-5.6-sol": "large model"}
EFFORT_SIZES = {"none": 28, "low": 58, "medium": 96, "high": 145, "xhigh": 205}


def plot_study_figure(blocks: list, words: list[str], ceiling: dict, cost_fn, save_path: Path | str = None,
                      xscale: str = "log", panel_height: float = 1.25, stacked: bool = True,
                      highlight: tuple | None = None):
    """Scores against estimated cost, for each metric and each block.

      blocks     (title or '', {setting: {word: scores}}, None or the list of the
                 same dictionaries for the single runs, whose range is drawn as a
                 whisker)
      ceiling    {word: scores} of the human ceiling, drawn as a dashed line
      cost_fn    setting -> cost of one run of the full dictionary
      stacked    True: one row of panels per metric, one column per block;
                 False: one row per block, one column per metric
      highlight  a setting to ring in red in the last block

    Colour is the guideline design, marker shape the model, marker size the
    reasoning effort, and the digit the number of worked examples. The figure
    is as wide as the text of an ACL paper (6.3 inches)."""
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    def mean_score(per_word, metric):
        return statistics.mean(per_word[w][metric] for w in words)

    settings = sorted({s for _, scores, _ in blocks for s in scores})
    models = sorted({s[0] for s in settings})
    marker = dict(zip(models, "os^D"))
    efforts = [e for e in EFFORT_SIZES if any(s[2] == e for s in settings)]
    human = {m: mean_score(ceiling, m) for m in METRICS}

    # geometry, in inches: the x label and two rows of legend are under the panels
    nb, nm = len(blocks), len(METRICS)
    nrows, ncols = (nm, nb) if stacked else (nb, nm)
    titles = any(title for title, _, _ in blocks)
    width, left, right, bottom = 6.3, 0.52, 0.10, 0.90
    top = 0.26 if titles else 0.10
    wgap, hgap = (0.24, 0.13) if stacked else (0.50, 0.52 if titles else 0.40)
    height = top + panel_height * nrows + hgap * (nrows - 1) + bottom
    panel_width = (width - left - right - wgap * (ncols - 1)) / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height, top=1 - top / height,
                        wspace=wgap / panel_width, hspace=hgap / panel_height)

    drawn = defaultdict(list)                         # every value drawn, for the y axes
    for b, (title, scores, runs) in enumerate(blocks):
        for m, metric in enumerate(METRICS):
            r, c = (m, b) if stacked else (b, m)
            ax = axes[r][c]
            for setting in sorted(scores, key=lambda s: -EFFORT_SIZES[s[2]]):      # small markers on top
                model, design, effort, n_examples = setting
                x, y, size = cost_fn(setting), mean_score(scores[setting], metric), EFFORT_SIZES[effort]
                drawn[metric].append(y)
                if runs:
                    values = [mean_score(run[setting], metric) for run in runs]
                    drawn[metric] += values
                    ax.vlines(x, min(values), max(values), color=DESIGN_COLORS[design], linewidth=0.9, alpha=0.7,
                              zorder=2)
                ax.scatter(x, y, s=size, color=DESIGN_COLORS[design], marker=marker[model], edgecolors="black",
                           linewidths=0.35, alpha=0.95, zorder=3)
                ax.text(x, y, n_examples, ha="center", va="center", fontsize=5.2 if effort == "none" else 6.2,
                        fontweight="bold", color="white", zorder=3)
                if setting == highlight and b == nb - 1:
                    ax.scatter(x, y, s=size * 2.4, facecolors="none", edgecolors="#D62728", linewidths=1.1, zorder=5)
            ax.axhline(human[metric], color="black", linestyle="--", linewidth=0.8, alpha=0.7, zorder=1)
            if b == 0:
                ax.text(0.005 if stacked else 0.02, human[metric], f"human {human[metric]:.3f}", ha="left",
                        va="bottom", transform=ax.get_yaxis_transform(), fontsize=6.3)
            xs = [cost_fn(s) for s in scores]
            if xscale == "log":
                low, high = min(xs) / 1.25, max(xs) * 1.3
                ax.set_xscale("log")
                ax.set_xlim(low, high)
                ax.xaxis.set_major_locator(mticker.FixedLocator(
                    [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if low <= v <= high]))
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            else:
                ax.set_xlim(0, max(xs) * 1.08)
                ax.xaxis.set_major_locator(mticker.MaxNLocator(6, integer=True))
            if title and (r == 0 if stacked else c == ncols // 2):
                ax.set_title(title, fontsize=8.5, pad=5)
            if c == 0 or not stacked:
                ax.set_ylabel(METRIC_NAMES[metric], fontsize=8, labelpad=3)
            ax.tick_params(labelsize=7, length=2.5, pad=2, labelbottom=r == nrows - 1 or not stacked,
                           labelleft=c == 0 or not stacked)
            ax.grid(True, which="major", linewidth=0.3, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
    for m, metric in enumerate(METRICS):              # the same y axis for the panels of a metric
        values = drawn[metric] + [human[metric]]
        pad = (max(values) - min(values)) * 0.1
        for b in range(nb):
            ax = axes[m][b] if stacked else axes[b][m]
            ax.set_ylim(min(values) - pad, max(values) + pad)
    fig.text((left + (width - left - right) / 2) / width, (bottom - 0.33) / height, "Estimated cost of a full run ($)",
             ha="center", va="baseline", fontsize=8)

    keys = [mpatches.Patch(color=DESIGN_COLORS[d], label=DESIGN_NAMES[d])
            for d in DESIGN_COLORS if any(s[1] == d for s in settings)]
    if len(models) > 1:
        keys += [mlines.Line2D([], [], color="black", marker=marker[m], linestyle="None", markersize=5.5,
                               label=MODEL_NAMES[m]) for m in models]
    sizes = [mlines.Line2D([], [], linestyle="None", label="reasoning effort:")]
    sizes += [mlines.Line2D([], [], color="#8a8a8a", marker="o", linestyle="None", markeredgecolor="black",
                            markeredgewidth=0.35, markersize=EFFORT_SIZES[e] ** 0.5 * 0.82, label=e) for e in efforts]
    style = dict(loc="lower center", fontsize=7, frameon=False, handletextpad=0.5, columnspacing=1.4,
                 borderaxespad=0.0, handlelength=1.6)
    fig.add_artist(fig.legend(handles=keys, ncol=len(keys), bbox_to_anchor=(0.5, 0.24 / height), **style))
    fig.legend(handles=sizes, ncol=len(sizes), bbox_to_anchor=(0.5, 0.0), **style)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"saved {save_path}")
    return fig, axes


def agreement_by_senses(per_word: dict, n_senses: dict) -> list[dict]:
    """The scores averaged over the words with the same number of senses:
    [{'senses', 'words', LOS, UUAS and ULAS}]."""
    groups = defaultdict(list)
    for word, scores in per_word.items():
        groups[n_senses[word]].append(scores)
    return [{"senses": n, "words": len(scores), **_mean_scores(scores)} for n, scores in sorted(groups.items())]


def plot_agreement_by_senses(per_word: dict, n_senses: dict, save_path: Path | str = None):
    """One line per metric, with the number of words of each group under the
    axis. The figure is as wide as a column of an ACL paper (3.05 inches)."""
    import matplotlib.pyplot as plt
    rows = agreement_by_senses(per_word, n_senses)
    styles = {"LOS": ("#000000", "o"), "uUAS": ("#0072B2", "s"), "uLAS": ("#D55E00", "^")}
    fig, ax = plt.subplots(figsize=(3.05, 2.25))
    x = range(len(rows))
    for metric, (color, marker) in styles.items():
        ax.plot(x, [row[metric] for row in rows], color=color, marker=marker, markersize=3.8, linewidth=1.1,
                label=METRIC_NAMES[metric], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([row["senses"] for row in rows], fontsize=7)
    for xi, row in zip(x, rows):
        ax.text(xi, -0.12, row["words"], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.6,
                color="#555555")
    ax.set_xlabel("Number of senses (number of words below)", fontsize=8, labelpad=13)
    ax.set_ylabel("Agreement with ChainNet", fontsize=8, labelpad=3)
    ax.tick_params(axis="y", labelsize=7, length=2.5, pad=2)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.grid(True, which="major", linewidth=0.3, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(styles),
              handlelength=1.8, borderaxespad=0.0, columnspacing=1.6)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"saved {save_path}")
    return fig, ax
