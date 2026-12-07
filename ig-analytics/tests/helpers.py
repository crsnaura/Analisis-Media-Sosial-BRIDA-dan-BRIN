import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

ACC = ["https://www.instagram.com/bridasurabaya/", "https://www.instagram.com/bridajatim/",
       "https://www.instagram.com/brin_indonesia/"]


def make_raw(n_per=60, seed=0) -> pd.DataFrame:
    """CSV sintetis dengan skala akun berbeda dan efek format yang diketahui."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    scale = {ACC[0]: 30, ACC[1]: 40, ACC[2]: 1500}
    for acc in ACC:
        for i in range(n_per):
            fmt = ["Image", "Sidecar", "Video"][i % 3]
            boost = {"Image": 0.5, "Sidecar": 2.0, "Video": 1.0}[fmt]
            likes = int(rng.poisson(scale[acc] * boost))
            if acc == ACC[0] and fmt == "Image":
                likes = -1
            rows.append({"id": f"id{k}", "url": f"https://www.instagram.com/p/{k}/", "inputUrl": acc,
                         "caption": f"Kegiatan inovasi nomor {k} #inovasi @brida mangrove surabaya? daftar yuk",
                         "timestamp": (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=7 * k + 3)).isoformat(),
                         "type": fmt, "likesCount": likes, "commentsCount": int(rng.poisson(2)),
                         "videoPlayCount": 100 if fmt == "Video" else np.nan,
                         "videoDuration": 30.0 if fmt == "Video" else np.nan})
            k += 1
    return pd.DataFrame(rows)
