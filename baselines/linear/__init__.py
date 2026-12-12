"""The linear connector of cases 3 and 4.

    connector.py   the linear map, in the coder's units
    train.py       its training loop, stopped once the held-out loss settles
    store.py       where each connector is kept, and loading or training one
"""

from baselines.linear.connector import LinearConnector
from baselines.linear.store import connector_for, linear_metrics, load, run_dir

__all__ = ["LinearConnector", "connector_for", "linear_metrics", "load", "run_dir"]