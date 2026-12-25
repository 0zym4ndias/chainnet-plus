"""ChainNet, the lexicons, their alignment, the gold parses and the prompts.

ChainNet identifies its senses by WordNet 3.0 sense keys, and the model
annotates OEWN 2025+. The two are aligned through the Collaborative
Interlingual Index: sense key -> ILI (metadata of omw-en:1.4) -> OEWN synset.
"""
from __future__ import annotations

import json
import tempfile
import urllib.request
from pathlib import Path

from . import config


# ----------------------------------------------------------------------------
# Lexicons (loaded once, on first use)
# ----------------------------------------------------------------------------
_WN = None
_WN30 = None
_SENSEKEY_MAPS = None                # ({sense key: ILI}, {sense key: synset name})
_ILI_TO_SYNSET = None                # {ILI: OEWN noun synset}
_CHAINNET = None                     # {word: entry}


def get_wn():
    """OEWN 2025+, downloaded on first use (from the GitHub release, then from
    the index of the wn library if that fails)."""
    global _WN
    if _WN is None:
        import wn
        try:
            _WN = wn.Wordnet(config.OEWN_VERSION)
        except Exception:
            version = config.OEWN_VERSION.split(":")[-1]
            asset, tag = version.replace("+", "-plus"), version.replace("+", "")
            url = ("https://github.com/globalwordnet/english-wordnet/releases/download/"
                   f"{tag}-edition/english-wordnet-{asset}.xml.gz")
            try:
                path = Path(tempfile.gettempdir()) / f"oewn-{asset}.xml.gz"
                if not path.exists() or path.stat().st_size < 1_000_000:
                    urllib.request.urlretrieve(url, path)
                wn.add(str(path))
            except Exception:
                wn.download(config.OEWN_VERSION)
            _WN = wn.Wordnet(config.OEWN_VERSION)
        print(f"wn ready ({config.OEWN_VERSION})")
    return _WN


def get_wn30():
    """WordNet 3.0 (the lexicon omw-en:1.4 of the wn library)."""
    global _WN30
    if _WN30 is None:
        import wn
        try:
            _WN30 = wn.Wordnet(config.WN30_LEXICON)
            _WN30.synsets("almanac", pos="n")
        except Exception:
            wn.download(config.WN30_LEXICON)
            _WN30 = wn.Wordnet(config.WN30_LEXICON)
        print(f"wn ready ({config.WN30_LEXICON})")
    return _WN30


def get_ili_to_synset() -> dict:
    """{ILI: OEWN synset}, for the noun synsets that have an ILI."""
    global _ILI_TO_SYNSET
    if _ILI_TO_SYNSET is None:
        _ILI_TO_SYNSET = {syn.ili: syn for syn in get_wn().synsets(pos="n") if syn.ili is not None}
        print(f"{len(_ILI_TO_SYNSET):,} OEWN noun synsets with ILI")
    return _ILI_TO_SYNSET


def _sensekey_maps() -> tuple[dict, dict]:
    """({sense key: ILI}, {sense key: name of the synset, as in 'almanac.n.01'})
    of WordNet 3.0. Building them takes a minute, so they are cached."""
    global _SENSEKEY_MAPS
    if _SENSEKEY_MAPS is None:
        config.ensure_dirs()
        paths = config.CACHE_DIR / "wn30_sensekey_ili.json", config.CACHE_DIR / "wn30_sensekey_name.json"
        if all(p.exists() for p in paths):
            _SENSEKEY_MAPS = tuple(json.loads(p.read_text(encoding="utf-8")) for p in paths)
        else:
            ilis, names = {}, {}
            for syn in get_wn30().synsets():
                name = (syn.metadata() or {}).get("identifier")
                for sense in syn.senses():
                    key = (sense.metadata() or {}).get("identifier")
                    if key and syn.ili:
                        ilis[key] = syn.ili
                    if key and name:
                        names[key] = name
            _SENSEKEY_MAPS = ilis, names
            for path, d in zip(paths, _SENSEKEY_MAPS):
                path.write_text(json.dumps(d), encoding="utf-8")
        print(f"{len(_SENSEKEY_MAPS[0]):,} WordNet 3.0 sense keys with an ILI")
    return _SENSEKEY_MAPS


def sensekey_to_synset_name(sense_key: str) -> str | None:
    """'birth%1:28:00::' -> 'birth.n.02'."""
    return _sensekey_maps()[1].get(sense_key) if sense_key else None


def sensekey_to_oewn(sense_key: str):
    """Sense key of WordNet 3.0 -> (OEWN synset, ILI). The synset is None when
    OEWN has no noun synset with this ILI, the ILI when the key has none."""
    ili = _sensekey_maps()[0].get(sense_key) if sense_key else None
    return (get_ili_to_synset().get(ili) if ili else None), ili


# ----------------------------------------------------------------------------
# ChainNet
# ----------------------------------------------------------------------------
def get_chainnet() -> dict:
    """{word: entry} of ChainNet 1.0, downloaded on first use."""
    global _CHAINNET
    if _CHAINNET is None:
        config.ensure_dirs()
        if not config.CHAINNET_JSON_PATH.exists():
            urllib.request.urlretrieve(config.CHAINNET_URL, config.CHAINNET_JSON_PATH)
        data = json.loads(config.CHAINNET_JSON_PATH.read_text(encoding="utf-8"))
        _CHAINNET = {entry["wordform"]: entry for entry in data["content"]}
        print(f"ChainNet loaded: {len(_CHAINNET)} words")
    return _CHAINNET


def strip_split_virtual(raw_senses: list[dict]) -> list[dict]:
    """Undo the two operations of the ChainNet annotators that the model cannot
    perform. A virtual sense (added by the annotator, absent from WordNet) is
    deleted and its children are attached to its own parent. A split sense
    (one WordNet sense cut into two halves) is re-merged with the annotation of
    its non-metaphorical half, and the children of either half point to it.
    Returns a new list."""
    senses = [dict(s) for s in raw_senses]
    redirect: dict[str, str | None] = {}

    halves: dict[str, list[dict]] = {}
    for s in senses:
        if s.get("is_split"):
            halves.setdefault(s.get("wordnet_synset_id"), []).append(s)
    for pair in halves.values():
        a = next((s for s in pair if not str(s["sense_id"]).endswith("B")), None)
        b = next((s for s in pair if str(s["sense_id"]).endswith("B")), None)
        if a and b:
            # The first half is the non-metaphorical one, unless the labels say otherwise.
            if a.get("label") == "metaphor" and b.get("label") != "metaphor":
                a, b = b, a
            redirect[b["sense_id"]] = a["sense_id"]
            a["is_split"] = False
    for s in senses:
        if s.get("is_virtual"):
            redirect[s["sense_id"]] = s.get("child_of")

    def resolve(sense_id):
        seen = set()
        while sense_id in redirect and sense_id not in seen:
            seen.add(sense_id)
            sense_id = redirect[sense_id]
        return None if sense_id in redirect else sense_id

    kept = [s for s in senses if s["sense_id"] not in redirect]
    for s in kept:
        s["child_of"] = resolve(s.get("child_of")) if s.get("child_of") else None
    return kept


def _sense_order(s: dict):
    sid = str(s["sense_id"])
    digits = "".join(ch for ch in sid if ch.isdigit())
    return (int(digits) if digits else 9999, "".join(ch for ch in sid if not ch.isdigit()))


def align_senses(word: str) -> list[dict]:
    """The senses of a ChainNet noun that align with OEWN, in the order of
    ChainNet: [{'id': name of the WordNet 3.0 synset, 'label', 'parent',
    'oewn_synset'}]. Senses without a counterpart in OEWN are left out."""
    entry = get_chainnet().get(word)
    if entry is None:
        return []
    names, aligned, unmatched = {}, [], []
    for s in sorted(strip_split_virtual(entry["senses"]), key=_sense_order):
        synset, _ = sensekey_to_oewn(s.get("wordnet_sense_id") or "")
        name = names[s["sense_id"]] = s.get("wordnet_synset_id")
        if synset is None:
            unmatched.append(name)
        else:
            aligned.append({"id": name, "label": s["label"], "parent": s.get("child_of"), "oewn_synset": synset})
    if unmatched:
        print(f"[INFO] {word}: {len(unmatched)} sense(s) without a counterpart in OEWN: {unmatched}")
    for a in aligned:
        a["parent"] = names.get(a["parent"]) if a["parent"] else None
    return aligned


_GOLD: dict[str, dict | None] = {}


def get_gold(word: str) -> dict | None:
    """The ChainNet parse of a noun: {'senses': [{'id', 'label', 'parent'}]},
    with the three labels of ChainNet (prototype, metonymy, metaphor)."""
    if word not in _GOLD:
        aligned = align_senses(word)
        ids = {a["id"] for a in aligned}
        senses = []
        for a in aligned:
            node = {"id": a["id"], "label": a["label"]}
            if a["parent"] in ids:
                node["parent"] = a["parent"]
            senses.append(node)
        _GOLD[word] = {"senses": senses} if senses else None
    return _GOLD[word]


def chainnet_on_oewn(word: str, sense_ids: list[str]) -> dict | None:
    """The ChainNet parse of a noun on its senses in OEWN (`sense_ids`), in the
    format of the released annotation: {sense id: {'label', 'parent'}}. None if
    the noun does not have the same senses in both lexicons. The senses of
    ChainNet that have no counterpart in OEWN are left aside; a sense that
    extends one of them has no parent."""
    gold = {a["oewn_synset"].id: a for a in align_senses(word)}
    synset_of = {s: get_wn().sense(s).synset().id for s in sense_ids}
    if set(synset_of.values()) != set(gold) or len(synset_of) != len(gold):
        return None
    sense_of = {gold[synset]["id"]: s for s, synset in synset_of.items()}
    return {s: {"label": gold[synset]["label"], "parent": sense_of.get(gold[synset]["parent"])}
            for s, synset in synset_of.items()}


def evaluation_words(overlap_words: list[str]) -> list[str]:
    """The words annotated by everyone whose sense inventory is identical in
    ChainNet (WordNet 3.0) and in OEWN: the evaluation set."""
    from . import inventory_check
    return sorted(inventory_check.check_words(list(overlap_words), verbose=False))


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
# The three guideline designs are plain text files, sent exactly as they are.
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEMS = {design: (PROMPTS_DIR / f"system_{design}.txt").read_text(encoding="utf-8").strip()
           for design in ("A", "B", "C")}         # terse, standard, verbose

# The worked examples, in the order in which they are shown: a request with n
# examples uses the first n. The answers are the parses of ChainNet; where OEWN
# has a hypernymy link between a sense and its parent, the label is
# specialization or generalization.
_FS_CHICKEN_USER = "Word: chicken (noun)\n\nSenses:\n1. chicken_1 -- noun. [poulet, volaille] the flesh of a chicken used for food\n2. chicken_2 -- noun. [Gallus gallus] a domestic fowl bred for flesh or eggs; believed to have been developed from the red jungle fowl\n3. chicken_3 -- noun. [wimp, crybaby] a person who lacks confidence, is irresolute and wishy-washy\n4. chicken_4 -- noun. a foolhardy competition; a dangerous activity that is continued until one competitor becomes afraid and stops"
_FS_CHICKEN_ASSISTANT = "{\"chicken_1\":{\"label\":\"metonymy\",\"parent\":\"chicken_2\"},\"chicken_2\":{\"label\":\"prototype\",\"parent\":null},\"chicken_3\":{\"label\":\"metaphor\",\"parent\":\"chicken_2\"},\"chicken_4\":{\"label\":\"metonymy\",\"parent\":\"chicken_3\"}}"
_FS_MARKET_USER = "Word: market (noun)\n\nSenses:\n1. market_1 -- noun. [marketplace, market place] the world of commercial activity where goods and services are bought and sold, e.g. \"without competition there would be no market\", \"they were driven from the marketplace\"\n2. market_2 -- noun. the customers for a particular product or service, e.g. \"before they publish any book they try to determine the size of the market for it\"\n3. market_3 -- noun. [grocery store, grocery, food market] a marketplace where groceries are sold, e.g. \"the grocery store included a meat market\"\n4. market_4 -- noun. [securities industry] the securities markets in the aggregate, e.g. \"the market always frustrates the small investor\"\n5. market_5 -- noun. [marketplace, market place, mart] an area in a town where a public mercantile establishment is set up"
_FS_MARKET_ASSISTANT = "{\"market_1\":{\"label\":\"metaphor\",\"parent\":\"market_5\"},\"market_2\":{\"label\":\"metonymy\",\"parent\":\"market_1\"},\"market_3\":{\"label\":\"specialization\",\"parent\":\"market_5\"},\"market_4\":{\"label\":\"metonymy\",\"parent\":\"market_1\"},\"market_5\":{\"label\":\"prototype\",\"parent\":null}}"
_FS_MARCH_USER = "Word: march (noun)\n\nSenses:\n1. march_1 -- noun. [Mar] the month following February and preceding April\n2. march_2 -- noun. [marching] the act of marching; walking with regular steps (especially in a procession of some kind), e.g. \"it was a long march\", \"we heard the sound of marching\"\n3. march_3 -- noun. a steady advance, e.g. \"the march of science\", \"the march of time\"\n4. march_4 -- noun. a procession of people walking together, e.g. \"the march went up Fifth Avenue\"\n5. march_5 -- noun. [borderland, border district, marchland] district consisting of the area on either side of a border or boundary of a country or an area, e.g. \"the Welsh marches between England and Wales\"\n6. march_6 -- noun. [marching music] genre of music written for marching, e.g. \"Sousa wrote the best marches\"\n7. march_7 -- noun. [Master of Architecture] a degree granted for the successful completion of advanced study of architecture"
_FS_MARCH_ASSISTANT = "{\"march_1\":{\"label\":\"prototype\",\"parent\":null},\"march_2\":{\"label\":\"prototype\",\"parent\":null},\"march_3\":{\"label\":\"metaphor\",\"parent\":\"march_4\"},\"march_4\":{\"label\":\"metonymy\",\"parent\":\"march_2\"},\"march_5\":{\"label\":\"prototype\",\"parent\":null},\"march_6\":{\"label\":\"metonymy\",\"parent\":\"march_2\"},\"march_7\":{\"label\":\"prototype\",\"parent\":null}}"

FEW_SHOTS = [
    (_FS_CHICKEN_USER, _FS_CHICKEN_ASSISTANT),
    (_FS_MARKET_USER, _FS_MARKET_ASSISTANT),
    (_FS_MARCH_USER, _FS_MARCH_ASSISTANT),
]

LABELS = ["prototype", "metonymy", "metaphor", "generalization", "specialization"]


def make_response_schema(sense_ids: list[str]) -> dict:
    """The JSON schema of an answer: one key per sense, each with a label and a
    parent (the id of another sense, or null). The schema is specific to the
    request, so the model must annotate exactly the senses it was given; that
    the parents exist and form no cycle can only be asked for in the prompt."""
    sense_props = {
        sid: {
            "type": "object",
            "required": ["label", "parent"],
            "additionalProperties": False,
            "properties": {
                "label": {"type": "string", "enum": LABELS},
                "parent": {"type": ["string", "null"]},
            },
        }
        for sid in sense_ids
    }
    return {
        "type": "object",
        "required": list(sense_ids),
        "additionalProperties": False,
        "properties": sense_props,
    }


# The number of properties of a strict schema is limited, so the words with more
# than 30 senses use a schema with a list of senses.
LIST_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["roots", "senses"],
    "additionalProperties": False,
    "properties": {
        "roots": {"type": "array", "items": {"type": "string"},
                  "description": "IDs of prototype (root) senses"},
        "senses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "label", "parent"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "enum": LABELS},
                    "parent": {"type": ["string", "null"]},
                },
            },
        },
    },
}

POS_NAME = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}


def build_user_message(word: str, senses: list[dict], pos: str = "n") -> str:
    """The query: the word, its part of speech, and its senses, one per line."""
    lines = [f"Word: {word} ({POS_NAME[pos]})", "", "Senses:"]
    lines += [f"{i}. {s['alias']} -- {POS_NAME[pos]}. {s['display']}" for i, s in enumerate(senses, start=1)]
    return "\n".join(lines)
