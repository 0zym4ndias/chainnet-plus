# ChainNet+

ChainNet+ is a bank of *polysemy parses* for the Open English Wordnet (OEWN 2025+). For every noun, verb, adjective and adverb with several senses, it says which sense is the prototype and how each of the other senses extends another one: by metonymy, metaphor, specialisation or generalisation. It has 27,285 entries and 79,859 senses, and extends to the whole lexicon the approach of [ChainNet](https://github.com/rowanhm/ChainNet), which covers 6,500 nouns.

The annotation was produced by a large language model. This repository holds the annotation and the code of the paper:

> Gabriel Zerguit and Rowan Hall Maudslay. ChainNet+: Full Metaphor and Metonymy Annotation for the Open English Wordnet. 14th Global Wordnet Conference (GWC 2027), Amsterdam.

## The data

`data/chainnet_plus.json` has two parts, `metadata` and `content`. An entry of `content` is a word form in lower case and a part of speech (`n`, `v`, `a`, `r`); it gives a label and a parent to each sense, identified by its id in OEWN 2025+. The parent is the sense that the sense extends; a prototype has none. The labels are `prototype`, `metonymy`, `metaphor`, `specialization` and `generalization`.

```json
"chicken|n": {
  "oewn-chicken__1.13.00..": {"label": "metonymy", "parent": "oewn-chicken__1.05.01.."},
  "oewn-chicken__1.05.01..": {"label": "prototype", "parent": null},
  ...
}
```

The definitions are in the lexicon, for example through the [`wn`](https://github.com/goodmami/wn) library:

```python
import json, wn

wn.download('oewn:2025+')                      # once
chainnet_plus = json.load(open('data/chainnet_plus.json', encoding='utf-8'))['content']
for sense, a in chainnet_plus['chicken|n'].items():
    print(sense, a['label'], a['parent'], '|', wn.sense(sense).synset().definition())
```

What to know before using it:

- **It is not checked by hand.** The model was evaluated on nouns, and on the labels of ChainNet. The annotation of the other parts of speech, and the distinction between metonymy and specialisation or between metaphor and generalisation, have not been verified.
- **Labels.** ChainNet has two relations: it treats specialisations as metonymies and generalisations as metaphors. To get a parse in the style of ChainNet, relabel them that way.
- **An entry is a word form, not a lemma.** The senses of forms that differ only in capitalisation or diacritics are in the same entry (`may` has the senses of *May*). A form that is also an inflected form of another word has the senses of that word too: `fell|v` has those of *fall*. This is the case of 94 entries. A sense can therefore appear in several entries.
- **Edition.** The senses are those of OEWN 2025+. In OEWN 2026+, released in December 2026, 27,222 of the 27,285 entries (99.8%) have the same senses.
- One adjective keeps the satellite tag of the lexicon: `cosy|s`.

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

The lexicons and ChainNet are downloaded on first use. Sections 1, 5.3 and 5.4 of the notebook run as they are. The others read the outputs of the model from the working directory (`chainnet_run`, or the environment variable `CHAINNET_BASE_DIR`). Producing them again takes an OpenAI key and cost $61 in September 2026; nothing is submitted unless `SUBMIT = True` in the notebook.

The scores (LOS, UUAS, ULAS) are defined as in the evaluation code of ChainNet: edges have no direction, and a prototype counts as attached to an artificial root.
