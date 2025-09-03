## elapsed-narrative-time

This repository contains code and data for the paper:
"Computational Prediction of Elapsed Narrative Time",
Gregory Yauney, Ted Underwood, and David Mimno,
Workshop on Narrative Understanding at NAACL 2019.

The training data was originally labeled by Ted Underwood and his collaborators.
Labels in the `time` column are in the format of `log(minutes / # words)`.

The file `linear-model.py` trains an extremely simple ridge regression on
bags of words.