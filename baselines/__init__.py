"""Baselines a coder is judged against.

``baselines.linear`` is the linear connector of cases 3 and 4: a linear map
from A's activation at the cut to B's, trained on the same task loss as the
coder, whose held-out accuracy is what the ``reconstructs`` gate of those cases
reads.
"""