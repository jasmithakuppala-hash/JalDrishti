from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=8)
def persistence_radii(root, network, lead):
    """Recover the original B5 calibration cohort without fitting or using test targets."""
    panel = pd.read_parquet(
        root / f"data/phase2/forecast/phase_b5_panel_{network}.parquet",
        columns=["delta_y"],
        filters=[("lead", "=", lead), ("role", "=", "development"),
                 ("origin", ">=", pd.Timestamp("2025-01-01"))],
    )
    if len(panel) > 6000:
        panel = panel.sample(6000, random_state=17)
    if len(panel) < 20:
        raise ValueError("Insufficient persistence calibration data")
    return np.percentile(panel.delta_y.abs(), [80, 90]).tolist()
