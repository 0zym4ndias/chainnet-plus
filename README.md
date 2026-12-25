# ChainNet+

ChainNet+ is a bank of *polysemy parses* for the Open English Wordnet (OEWN 2025+). For every noun, verb, adjective and adverb with several senses, it says which sense is the prototype and how each of the other senses extends another one: by metonymy, metaphor, specialisation or generalisation. It has 27,285 entries and 79,859 senses, and extends to the whole lexicon the approach of [ChainNet](https://github.com/rowanhm/ChainNet), which covers 6,500 nouns.

The annotation was produced by a large language model. This repository holds the annotation and the code of the paper:

> Gabriel Zerguit and Rowan Hall Maudslay. ChainNet+: Full Metaphor and Metonymy Annotation for the Open English Wordnet. 14th Global Wordnet Conference (GWC 2027), Amsterdam.

## The data

| | JSON | TSV | Cygnet XML |
|---|---|---|---|
| **ChainNet+**<br>27,285 entries, 79,859 senses | [chainnet_plus.json](data/chainnet_plus.json) | [chainnet_plus.tsv](data/chainnet_plus.tsv) | [chainnet_plus.cyg](data/chainnet_plus.cyg) |
| **ChainNet** on the senses of OEWN 2025+<br>6,350 nouns, 21,576 senses | [chainnet_oewn.json](data/chainnet_oewn.json) | [chainnet_oewn.tsv](data/chainnet_oewn.tsv) | [chainnet_oewn.cyg](data/chainnet_oewn.cyg) |

Everywhere, a sense is identified by its id in OEWN 2025+. It has a label and a parent, which is the sense that it extends; a prototype has no parent. The labels are `prototype`, `metonymy`, `metaphor`, `specialization` and `generalization`; ChainNet has the first three only.

### Formats

**JSON.** The file has two parts, `metadata` and `content`. An entry of `content` is a word form in lower case and a part of speech (`n`, `v`, `a`, `r`), and gives a label and a parent to each sense:

```json
"chicken|n": {
  "oewn-chicken__1.13.00..": {"label": "metonymy", "parent": "oewn-chicken__1.05.01.."},
  "oewn-chicken__1.05.01..": {"label": "prototype", "parent": null},
  ...
}
```

**TSV.** One line per sense of an entry, with the columns `word`, `pos`, `sense`, `label` and `parent` (empty for a prototype).

**Cygnet XML** (`.cyg`). The relations between senses, for [Cygnet](https://github.com/rowanhm/cygnet). The source is the sense that extends another one, and the target is the sense that it extends:

```xml
<SenseRelation relation_type="metonymy" source="oewn-chicken__1.13.00.." target="oewn-chicken__1.05.01.."/>
```

A prototype has no relation, so it is not listed. There are no entries in this format, and each sense has one relation at most: when a sense is in several entries (see below), the relation is that of the entry of its own lemma.

The definitions are in the lexicon, for example through the [`wn`](https://github.com/goodmami/wn) library:

```python
import json, wn

wn.download('oewn:2025+')                      # once
chainnet_plus = json.load(open('data/chainnet_plus.json', encoding='utf-8'))['content']
for sense, a in chainnet_plus['chicken|n'].items():
    print(sense, a['label'], a['parent'], '|', wn.sense(sense).synset().definition())
```

### What to know before using ChainNet+

- **It is not checked by hand.** The model was evaluated on nouns, and on the labels of ChainNet. The annotation of the other parts of speech, and the distinction between metonymy and specialisation or between metaphor and generalisation, have not been verified.
- **Labels.** ChainNet has two relations: it treats specialisations as metonymies and generalisations as metaphors. To get a parse in the style of ChainNet, relabel them that way.
- **An entry is a word form, not a lemma.** The senses of forms that differ only in capitalisation or diacritics are in the same entry (`may` has the senses of *May*). A form that is also an inflected form of another word has the senses of that word too: `fell|v` has those of *fall*. This is the case of 94 entries. A sense can therefore appear in several entries.
- **Edition.** The senses are those of OEWN 2025+. In OEWN 2026+, released in December 2026, 27,222 of the 27,285 entries (99.8%) have the same senses.
- One adjective keeps the satellite tag of the lexicon: `cosy|s`.

### ChainNet on the senses of OEWN 2025+

[ChainNet](https://github.com/rowanhm/ChainNet) (Maudslay et al., [2024](https://aclanthology.org/2024.lrec-main.266/)) was annotated by hand on the senses of WordNet 3.0. These files give its parses on the senses of OEWN 2025+, aligned through the Collaborative Interlingual Index, for the 6,350 of its 6,500 nouns that have the same senses in both lexicons (18 senses excepted, see below). They are the parses with which the paper compares ChainNet+ (Section 5).

- The two operations of the annotators that a list of OEWN senses cannot express are undone: a virtual sense is removed and its children are attached to its own parent, and the two halves of a split sense are merged.
- 18 senses of ChainNet, in 17 of these nouns, have no counterpart in OEWN and are left out. The 8 senses that extended one of them have a label but no parent.
- The other 150 nouns are listed in the metadata of the JSON file.

The original data, which also has the features that each metaphor transforms, is in the repository of ChainNet.

## The code

| | |
|---|---|
| `chainnet_plus_pipeline.ipynb` | the experiments, the annotation, the tables and the figures of the paper, in its order |
| `chainnet/` | the functions used by the notebook |
| `chainnet/prompts/` | the three guideline designs: A is terse, B standard, C verbose |

```
pip install -r requirements.txt
jupyter notebook chainnet_plus_pipeline.ipynb
```

The lexicons and ChainNet are downloaded on first use. Sections 1 and 5.3 to 5.5 of the notebook run as they are. The others read the outputs of the model from the working directory (`chainnet_run`, or the environment variable `CHAINNET_BASE_DIR`). Producing them again takes an OpenAI key and cost $61 in September 2026; nothing is submitted unless `SUBMIT = True` in the notebook.

The scores (LOS, UUAS, ULAS) are defined as in the evaluation code of ChainNet: edges have no direction, and a prototype counts as attached to an artificial root.
