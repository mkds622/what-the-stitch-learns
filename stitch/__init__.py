"""Sparse cross-coders for comparing representations in vision models.

A sparse coder is placed at a cut point between two frozen vision
transformers and trained toward four targets: model A's own activation, model
B's activation, model B's output, and the true labels. The dictionaries it
learns are then compared across those targets.

Module map
----------
config         every setting that distinguishes one run from another
logging        experiment tracking, process logging and crash capture
data           datasets and loaders, prepared the way each backbone expects
labels         translating a subset's class numbering into the model's
models         loading, tracing and cutting the backbones
sweep          locating depths where a stitch works, by a closed-form linear fit
activations    supplying the coder, cached or computed
coder          the sparse coder and its loss
train          the training loops, on activations and through model B
evaluate       evaluation and the validity gates
reduced_rank   the rank-matched linear baseline
synthetic      the matched Gaussian control
run            assembling and running one experiment
grid           running many configurations and reading the spread
compare        comparing what two trained dictionaries learned
plots          figures for grids, comparisons and positions

"""

__version__ = "0.1.0"