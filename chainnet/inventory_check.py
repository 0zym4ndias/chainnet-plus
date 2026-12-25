"""Which ChainNet nouns have the same senses in OEWN 2025+?

The comparison is between sets of senses, in both directions, through the
Collaborative Interlingual Index; the order of the senses is ignored. The
virtual and split senses of ChainNet are removed first.
"""
from __future__ import annotations

from . import preprocessing as prep


def word_inventories(word: str):
    """(ILIs of the ChainNet senses, ILIs of the OEWN senses, ChainNet senses
    without an ILI, number of OEWN senses without an ILI) of a noun."""
    entry = prep.get_chainnet().get(word)
    chainnet_ilis, unmapped = set(), []
    for s in (prep.strip_split_virtual(entry["senses"]) if entry else []):
        _, ili = prep.sensekey_to_oewn(s.get("wordnet_sense_id") or "")
        if ili is None:
            unmapped.append(s.get("wordnet_synset_id") or s.get("sense_id"))
        else:
            chainnet_ilis.add(ili)
    oewn_ilis, n_without_ili = set(), 0
    for entry in prep.get_wn().words(word.lower(), pos="n"):
        for sense in entry.senses():
            ili = sense.synset().ili
            if ili:
                oewn_ilis.add(ili)
            else:                    # a synset created since WordNet 3.0
                n_without_ili += 1
    return chainnet_ilis, oewn_ilis, unmapped, n_without_ili


def check_words(words: list[str], verbose: bool = True) -> list[str]:
    """The words whose inventories are identical. An OEWN sense without an ILI
    cannot be tied to a sense of ChainNet, so it makes the word different."""
    same = []
    for w in sorted(words):
        chainnet_ilis, oewn_ilis, unmapped, n_without_ili = word_inventories(w)
        identical = chainnet_ilis == oewn_ilis and not unmapped and not n_without_ili
        if identical:
            same.append(w)
        if verbose:
            print(f"{'SAME     ' if identical else 'DIFFERENT'} {w}: "
                  f"{len(chainnet_ilis - oewn_ilis) + len(unmapped)} sense(s) of ChainNet absent from OEWN, "
                  f"{len(oewn_ilis - chainnet_ilis)} of OEWN absent from ChainNet, {n_without_ili} without an ILI")
    print(f"{len(same)}/{len(words)} words have identical sense inventories")
    return same
