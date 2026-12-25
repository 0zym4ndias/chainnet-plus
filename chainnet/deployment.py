"""From the lexicon to the released annotation: the requests, the parsing of
the answers, the majority vote over the runs, its repair, and the dataset.

The requests of the studies and those of the full dictionary are built by the
same code, and verify_pipeline_identity checks that they are identical.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from . import config
from . import preprocessing as prep

# The setting selected for the full dictionary, run N_DEPLOY_RUNS times.
CONDITION = {"model": "gpt-5.6-luna", "design": "C", "effort": "low", "n_examples": 1}
N_DEPLOY_RUNS = 5

DEPLOY_INPUT = config.BASE_DIR / "deploy_input.jsonl"
DEPLOY_MANIFEST = config.BASE_DIR / "deploy_manifest.json"
DATASET_PATH = config.BASE_DIR / "chainnet_llm_dataset.json"

DEPLOY_CHUNK = 2500                  # requests per batch
MAX_OUTPUT_TOKENS = 16000            # reasoning included


# ----------------------------------------------------------------------------
# Senses of a word
# ----------------------------------------------------------------------------
def _sense_display(word: str, sense) -> str:
    """A sense as it was shown to the ChainNet annotators:
    '[other lemmas of the synset] gloss, e.g. "example 1", "example 2"'. As in
    ChainNet, only the examples that contain the word are kept."""
    synset = sense.synset()
    lemmas = [lemma for lemma in synset.lemmas() if lemma.lower() != word.lower()]
    examples = [e for e in (synset.examples() or []) if word.lower().replace("_", " ") in e.lower()]
    display = (f"[{', '.join(lemmas)}] " if lemmas else "") + (synset.definition() or "")
    if examples:
        display += ", e.g. " + ", ".join(f'"{e}"' for e in examples)
    return display


def word_senses(word: str, pos: str) -> list[dict]:
    """The senses of a word form in OEWN, in the order of the lexicon:
    [{'id', 'display', 'alias'}].

    The lookup is made with the lowercase form and matches every form listed in
    the lexicon, regardless of case and diacritics. The senses of
    capitalisation homographs are therefore merged (may and May), and an
    inflected form that is also a lemma gets the senses of the word it inflects
    as well (fell and fall). The alias is the identifier shown to the model:
    the lemma as it is written in the lexicon, and a running number (May_1,
    may_2)."""
    senses = []
    for entry in prep.get_wn().words(word.lower(), pos=pos):
        lemma = entry.lemma()
        for sense in entry.senses():
            senses.append({"id": sense.id, "display": _sense_display(lemma, sense),
                           "alias": f"{lemma}_{len(senses) + 1}"})
    return senses


def enumerate_target() -> list[dict]:
    """Every word form and part of speech of OEWN with at least two senses."""
    items, seen = [], set()
    for pos in ("n", "v", "a", "s", "r"):
        for entry in prep.get_wn().words(pos=pos):
            word = entry.lemma().lower()
            if (word, pos) in seen:
                continue
            seen.add((word, pos))
            senses = word_senses(word, pos)
            if len(senses) >= 2:
                items.append({"word": word, "pos": pos, "senses": senses})
    return items


# ----------------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------------
def _request(item: dict, model: str, design: str, effort: str, n_examples: int,
             max_output_tokens: int = MAX_OUTPUT_TOKENS) -> tuple[dict, dict]:
    """One request of the Batch API, and its entry of the manifest: the aliases
    shown to the model and the ids of the senses. The custom_id is
    'word|pos|model|design|effort|number of examples'."""
    word, pos, senses = item["word"], item["pos"], item["senses"]
    messages = []
    for user, assistant in prep.FEW_SHOTS[:n_examples]:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    messages.append({"role": "user", "content": prep.build_user_message(word, senses, pos=pos)})
    aliases = [s["alias"] for s in senses]
    schema = prep.make_response_schema(aliases) if len(senses) <= 30 else prep.LIST_RESPONSE_SCHEMA
    line = {"custom_id": f"{word}|{pos}|{model}|{design}|{effort}|{n_examples}",
            "method": "POST", "url": "/v1/responses",
            "body": {"model": model,
                     "instructions": prep.SYSTEMS[design],
                     "input": messages,
                     "text": {"format": {"type": "json_schema", "name": "sense_graph",
                                         "strict": True, "schema": schema}},
                     "max_output_tokens": max_output_tokens,
                     "reasoning": {"effort": effort}}}
    return line, {"aliases": aliases, "ids": [s["id"] for s in senses]}


def _write_requests(rows: list[tuple[dict, dict]], input_path: Path | str, manifest_path: Path | str) -> int:
    with open(input_path, "w", encoding="utf-8") as f:
        for line, _ in rows:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    manifest = {line["custom_id"]: entry for line, entry in rows}
    Path(manifest_path).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} requests -> {input_path}")
    return len(rows)


def build_deployment_jsonl(items: list[dict] | None = None, input_path: Path | str = DEPLOY_INPUT,
                           manifest_path: Path | str = DEPLOY_MANIFEST, condition: dict = CONDITION) -> int:
    """The requests of the full dictionary (or of `items`), in one setting."""
    items = enumerate_target() if items is None else items
    return _write_requests([_request(item, **condition) for item in items], input_path, manifest_path)


def build_experiment_jsonl(words: list[str], model_efforts: dict, designs: list[str], fewshot_counts: list[int],
                           input_path: Path | str, manifest_path: Path | str) -> int:
    """The requests of a study: every setting of the grid for every noun."""
    rows = []
    for word in words:
        item = {"word": word.lower(), "pos": "n", "senses": word_senses(word, "n")}
        rows += [_request(item, model, design, effort, n)
                 for model, efforts in model_efforts.items()
                 for design in designs for effort in efforts for n in fewshot_counts]
    return _write_requests(rows, input_path, manifest_path)


def build_rerun_jsonl(custom_ids: list[str], input_path: Path | str, manifest_path: Path | str,
                      max_output_tokens: int) -> int:
    """The given requests again, unchanged except for the output cap."""
    rows = []
    for cid in custom_ids:
        word, pos, model, design, effort, n = cid.split("|")
        item = {"word": word, "pos": pos, "senses": word_senses(word, pos)}
        rows.append(_request(item, model, design, effort, int(n), max_output_tokens))
        assert rows[-1][0]["custom_id"] == cid
    return _write_requests(rows, input_path, manifest_path)


def verify_files_identity(exp_input: Path | str, dep_input: Path | str, condition: dict = CONDITION) -> bool:
    """For the words present in both files, are the requests of a study in this
    setting and those of the full dictionary identical?"""
    suffix = "|{model}|{design}|{effort}|{n_examples}".format(**condition)

    def bodies(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                request = json.loads(line)
                if request["custom_id"].endswith(suffix):
                    yield request["custom_id"], json.dumps(request["body"], sort_keys=True, ensure_ascii=False)

    exp, dep = dict(bodies(exp_input)), dict(bodies(dep_input))
    common = sorted(set(exp) & set(dep))
    different = [cid for cid in common if exp[cid] != dep[cid]]
    print(f"{len(common)} requests in both files; {len(different)} differ")
    return bool(common) and not different


def verify_pipeline_identity(words: list[str], condition: dict = CONDITION) -> bool:
    """The same check before anything is submitted: both files are built for
    these words in a temporary directory and compared."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build_experiment_jsonl(words, {condition["model"]: [condition["effort"]]}, [condition["design"]],
                               [condition["n_examples"]], tmp / "exp.jsonl", tmp / "exp_manifest.json")
        items = [{"word": w.lower(), "pos": "n", "senses": word_senses(w, "n")} for w in words]
        build_deployment_jsonl(items, tmp / "dep.jsonl", tmp / "dep_manifest.json", condition)
        return verify_files_identity(tmp / "exp.jsonl", tmp / "dep.jsonl", condition)


# ----------------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------------
def _resolve(name, alias_to_id: dict):
    """The sense an alias refers to. The schema fixes the aliases of the senses
    but not the content of the parent field, where the model sometimes changes
    the capitalisation (axis_1 for Axis_1); the running number keeps the
    aliases distinct without it. None if nothing matches."""
    if name in alias_to_id:
        return alias_to_id[name]
    matches = [i for alias, i in alias_to_id.items() if alias.casefold() == str(name).casefold()]
    return matches[0] if len(matches) == 1 else None


def _parse_answer(answer, entry: dict):
    """(parse on the ids of OEWN, None), or (None, reason) if the answer cannot
    be used. A parse is {sense id: {'label', 'parent'}}."""
    if not isinstance(answer, dict):
        return None, "missing or empty output"
    if isinstance(answer.get("senses"), list):                 # the list schema
        answer = {s.get("id"): s for s in answer["senses"]}
    if not all(isinstance(annotation, dict) for annotation in answer.values()):
        return None, "unreadable output"
    alias_to_id = dict(zip(entry["aliases"], entry["ids"]))
    graph = {}
    for alias, annotation in answer.items():
        sense, parent = _resolve(alias, alias_to_id), annotation.get("parent") or None
        if sense is None:
            return None, f"unknown sense: {alias}"
        if annotation.get("label") not in prep.LABELS:
            return None, f"unknown label: {annotation.get('label')}"
        if parent is not None:
            parent = _resolve(parent, alias_to_id)
            if parent is None:
                return None, f"unknown parent: {annotation['parent']}"
        graph[sense] = {"label": annotation["label"], "parent": parent}
    if set(graph) != set(entry["ids"]):
        return None, "missing senses"
    return graph, None


def parse_experiment(output_path: Path | str, manifest_path: Path | str) -> tuple[dict, dict]:
    """({custom_id: parse}, {custom_id: reason why there is none})."""
    from . import retrieval
    answers = retrieval.parse_batch_output(output_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    graphs, issues = {}, {}
    for cid, entry in manifest.items():
        graph, reason = _parse_answer(answers.get(cid), entry)
        if graph is None:
            issues[cid] = reason
        else:
            graphs[cid] = graph
    return graphs, issues


def parse_deployment(output_path: Path | str, manifest_path: Path | str = DEPLOY_MANIFEST) -> tuple[dict, dict]:
    """The same with 'word|pos' as the keys of the parses."""
    graphs, issues = parse_experiment(output_path, manifest_path)
    return {"|".join(cid.split("|")[:2]): graph for cid, graph in graphs.items()}, issues


# ----------------------------------------------------------------------------
# Comparison with ChainNet
# ----------------------------------------------------------------------------
def eval_vs_chainnet(graphs: dict, words: list[str] | None = None) -> tuple[dict, dict]:
    """Score noun parses against ChainNet. `graphs`: {key: parse}, where the key
    starts with 'word|'. Returns ({key: scores}, {key: reason}): the nouns whose
    inventory differs between ChainNet and OEWN are not compared."""
    import wn
    from . import analysis
    synset_of = {}

    def synset(sense_id):
        if sense_id not in synset_of:
            synset_of[sense_id] = wn.sense(sense_id).synset().id
        return synset_of[sense_id]

    bridges, scores, skipped = {}, {}, {}
    for key, graph in graphs.items():
        word = key.split("|")[0]
        if words is not None and word not in words:
            continue
        if word not in bridges:
            bridges[word] = {a["oewn_synset"].id: a["id"] for a in prep.align_senses(word)}
        bridge, gold = bridges[word], prep.get_gold(word)
        if gold is None or {synset(s) for s in graph} != set(bridge) or len(graph) != len(bridge):
            skipped[key] = "different sense inventories"
            continue
        parse = {"senses": [{"id": bridge[synset(s)], "label": a["label"],
                             "parent": bridge[synset(a["parent"])] if a["parent"] else None}
                            for s, a in graph.items()]}
        scores[key] = analysis.evaluate_graph(analysis.to_chainnet_labels(parse), gold)
    return scores, skipped


# ----------------------------------------------------------------------------
# Majority vote and repair
# ----------------------------------------------------------------------------
def vote_counts(runs: list[dict]) -> dict:
    """{word: {sense: [((label, parent), number of runs), ...]}}, by decreasing
    number of runs; ties are in the order of the runs that produced them."""
    votes = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for key, graph in run.items():
            for sense, a in graph.items():
                votes[key][sense].append((a["label"], a["parent"]))
    return {key: {sense: Counter(pairs).most_common() for sense, pairs in senses.items()}
            for key, senses in votes.items()}


def majority_vote_graphs(runs: list[dict]) -> dict:
    """The majority vote: every sense gets the (label, parent) pair most
    frequent across the runs; ties go to the earliest run."""
    return {key: {sense: {"label": pairs[0][0][0], "parent": pairs[0][0][1]} for sense, pairs in senses.items()}
            for key, senses in vote_counts(runs).items()}


def ungrounded_senses(graph: dict) -> set:
    """The senses that do not reach a prototype by following the parents. The
    parse is well formed if there are none."""
    grounded = {}

    def reaches(sense, path=()):
        if sense not in graph or sense in path:
            return False
        if sense not in grounded:
            label, parent = graph[sense]["label"], graph[sense]["parent"]
            if (label == "prototype") != (parent is None):
                grounded[sense] = False
            else:
                grounded[sense] = parent is None or reaches(parent, path + (sense,))
        return grounded[sense]

    return {sense for sense in graph if not reaches(sense)}


def is_forest(graph: dict) -> bool:
    return not ungrounded_senses(graph)


def repair_vote_graph(graph: dict, counts: dict) -> tuple[dict, set]:
    """Make the vote of a word a well-formed parse, keeping as many votes as
    possible. The senses that do not reach a prototype are re-assigned one at a
    time. At each step, every such sense is paired with its best-voted
    admissible alternative (a prototype, or an attachment to a sense that
    reaches one); the pair applied is the one that grounds the most senses,
    then the one with the most votes, then the first in the order of the
    senses. If there is no such pair, the sense with the most prototype votes
    becomes a prototype. Returns (repaired parse, re-assigned senses)."""
    graph = {sense: dict(a) for sense, a in graph.items()}
    order, changed = list(graph), set()
    while bad := ungrounded_senses(graph):
        candidates = []
        for sense in bad:
            current = (graph[sense]["label"], graph[sense]["parent"])
            for (label, parent), n in counts.get(sense, []):
                admissible = parent is None if label == "prototype" else parent in graph and parent not in bad
                if (label, parent) != current and admissible:
                    trial = {**graph, sense: {"label": label, "parent": parent}}
                    gain = len(bad) - len(ungrounded_senses(trial))
                    candidates.append((-gain, -n, order.index(sense), label, parent))
                    break                        # the pairs are sorted: this is the best-voted one
        if candidates:
            _, _, i, label, parent = min(candidates, key=lambda c: c[:3])
            sense = order[i]
        else:
            def prototype_votes(s):
                return sum(n for (label, _), n in counts.get(s, []) if label == "prototype")
            sense, label, parent = max(sorted(bad, key=order.index), key=prototype_votes), "prototype", None
        graph[sense] = {"label": label, "parent": parent}
        changed.add(sense)
    return graph, changed


def majority_vote_graphs_repaired(runs: list[dict]) -> tuple[dict, dict]:
    """The majority vote, repaired where it is not well formed. Returns
    ({word: parse}, {repaired word: re-assigned senses})."""
    graphs, counts, report = majority_vote_graphs(runs), vote_counts(runs), {}
    for key, graph in graphs.items():
        if not is_forest(graph):
            graphs[key], changed = repair_vote_graph(graph, counts[key])
            report[key] = sorted(changed)
    return graphs, report


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def save_dataset(dataset: dict, n_runs: int, repaired: dict) -> Path:
    metadata = {"model": CONDITION["model"],
                "prompt_design": CONDITION["design"],
                "reasoning_effort": CONDITION["effort"],
                "n_examples": CONDITION["n_examples"],
                "n_runs": n_runs,
                "aggregation": "majority_vote_repaired",
                "source": config.OEWN_VERSION,
                "labels": sorted(prep.LABELS),
                "vote_repair": {"n_entries": len(repaired),
                                "n_senses": sum(len(v) for v in repaired.values()),
                                "entries": repaired}}
    DATASET_PATH.write_text(json.dumps({"metadata": metadata, "content": dataset}, ensure_ascii=False),
                            encoding="utf-8")
    print(f"Saved {len(dataset)} entries -> {DATASET_PATH}")
    return DATASET_PATH
