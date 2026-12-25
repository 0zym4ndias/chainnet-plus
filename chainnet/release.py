"""The files of data/: ChainNet+, and ChainNet on the senses of OEWN 2025+, each
in three formats (JSON, TSV and the XML format of Cygnet).

An annotation is a dictionary {'word|pos': {sense id: {'label', 'parent'}}}.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import quoteattr

from . import preprocessing as prep

TSV_COLUMNS = ("word", "pos", "sense", "label", "parent")


def sense_relations(content: dict) -> list[tuple[str, str, str]]:
    """[(label, sense, parent)] of the senses that extend another one, each sense
    once. A sense can be in several entries, because the entry of a word form
    that inflects another word has the senses of that word too (those of fall
    are in fall|v and in fell|v). The relation is then taken from the entry of
    the sense's own lemma."""
    entries = defaultdict(list)
    for key, graph in content.items():
        for sense in graph:
            entries[sense].append(key)
    relations = []
    for sense, keys in entries.items():
        if len(keys) > 1:
            lemma = prep.get_wn().sense(sense).word().lemma().lower()
            keys = [key for key in keys if key.rsplit("|", 1)[0] == lemma] or keys
        annotation = content[keys[0]][sense]
        if annotation["parent"]:
            relations.append((annotation["label"], sense, annotation["parent"]))
    return relations


def write_json(path: Path | str, metadata: dict, content: dict) -> None:
    Path(path).write_text(json.dumps({"metadata": metadata, "content": content}, ensure_ascii=False), encoding="utf-8")


def write_tsv(path: Path | str, content: dict) -> None:
    """One line per sense of an entry; the parent of a prototype is empty."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(TSV_COLUMNS) + "\n")
        for key, graph in content.items():
            word, pos = key.rsplit("|", 1)
            for sense, a in graph.items():
                f.write("\t".join((word, pos, sense, a["label"], a["parent"] or "")) + "\n")


def write_cyg(path: Path | str, content: dict, resource_id: str, label: str, version: str) -> None:
    """The relations between senses, in the XML format of Cygnet
    (https://github.com/rowanhm/cygnet): the source is the sense that extends
    another one, the target the sense that it extends."""
    attributes = {"id": resource_id, "label": label, "version": version, "language": "en"}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write("<CygnetResource " + " ".join(f"{k}={quoteattr(v)}" for k, v in attributes.items()) + ">\n")
        f.write("  <SenseRelationLayer>\n")
        for relation_type, source, target in sense_relations(content):
            f.write(f"    <SenseRelation relation_type={quoteattr(relation_type)} source={quoteattr(source)} "
                    f"target={quoteattr(target)}/>\n")
        f.write("  </SenseRelationLayer>\n</CygnetResource>\n")


def write_release(folder: Path | str, chainnet_plus: dict, chainnet: dict) -> list[Path]:
    """Write the six files. `chainnet_plus` is the content of the released JSON
    file with its metadata, `chainnet` the parses of ChainNet on the senses of
    OEWN (the second result of deployment.eval_vs_chainnet)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nouns = {key.rsplit("|", 1)[0] for key in chainnet}
    metadata = {"resource": "ChainNet", "version": "1.0", "source": "https://github.com/rowanhm/ChainNet",
                "lexicon": chainnet_plus["metadata"]["lexicon"], "entries": len(chainnet),
                "senses": sum(len(graph) for graph in chainnet.values()),
                "labels": ["prototype", "metonymy", "metaphor"],
                "nouns_left_out": sorted(word for word in prep.get_chainnet() if word not in nouns)}
    for name, resource_id, meta, content in (("chainnet_plus", "chainnetplus", chainnet_plus["metadata"], chainnet_plus["content"]),
                                             ("chainnet_oewn", "chainnet", metadata, chainnet)):
        write_json(folder / f"{name}.json", meta, content)
        write_tsv(folder / f"{name}.tsv", content)
        write_cyg(folder / f"{name}.cyg", content, resource_id, meta["resource"], meta["version"])
    return sorted(folder.glob("chainnet_*.*"))
