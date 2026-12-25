"""ChainNet+: polysemy parsing of the Open English Wordnet with an LLM.

  config           paths, lexicons, experimental grid, prices
  preprocessing    ChainNet, the lexicons, their alignment, gold parses, prompts
  inventory_check  comparison of the sense inventories of ChainNet and OEWN
  deployment       requests, parsing of the answers, majority vote, repair, dataset
  submission       submission of a request file to the OpenAI Batch API
  retrieval        download and reading of the batch outputs
  analysis         scores, human agreement, significance, costs, figures
  release          the files of data/, in three formats
"""
