"""Install the data adapters used by the original app in the browser."""

from pathlib import Path
import sys

import numpy as np
from scipy import stats

import snapshots


def configure(root, read_file, catalog):
    app_root = Path(root)
    sys.path.insert(0, str(app_root))
    snapshots.configure(read_file, catalog)

    data, models, predictions = snapshots.modules()
    for module in (data, models, predictions):
        sys.modules[module.__name__] = module

    from utils.feature_engine import PROP_STAT_MAP
    common = {"np": np, "stats": stats, "PROP_STAT_MAP": PROP_STAT_MAP,
              "CURRENT_SEASON": data.CURRENT_SEASON,
              "get_player_game_log_cached": data.get_player_game_log_cached,
              "BOOK_LABELS": data.BOOK_LABELS}
    for subdir, module in (("odds_math.py", data), ("prediction_math.py", predictions)):
        filename = app_root / subdir
        module.__dict__.update(common)
        exec(compile(filename.read_text(encoding="utf-8"), str(filename), "exec"), module.__dict__)
