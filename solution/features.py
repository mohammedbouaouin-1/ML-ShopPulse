"""Creation des variables partagees (ShopPulse - Groupe 2).
Ce module est importe par le notebook et par predict.py pour pouvoir
recharger le pipeline .joblib dans une autre session.
"""

import numpy as np
import pandas as pd

CODES = ["DeviceOS", "BrowserCode", "GeoZone", "EntryChannel"]
CAT_SIMPLE = ["CampaignType", "CustomerType"]
CAT = CAT_SIMPLE + CODES

COLS_LOG = [
    "AdminPages", "InfoPages", "CatalogPages",
    "AdminTimeSec", "InfoTimeSec", "CatalogTimeSec",
    "EngagementValue", "total_pages", "total_time",
    "time_per_page", "time_per_catalog_page", "engagement_per_page",
]
COLS_NUM = [
    "BounceRate", "ExitRate", "PromoProximity", "Weekend",
    "catalog_page_share", "catalog_time_share",
    "exit_minus_bounce", "has_engagement",
]


def ajouter(X):
    X = X.drop(columns=["SessionId", "Purchased"], errors="ignore").copy()
    pages = X["AdminPages"] + X["InfoPages"] + X["CatalogPages"]
    temps = X["AdminTimeSec"] + X["InfoTimeSec"] + X["CatalogTimeSec"]

    X["total_pages"] = pages
    X["total_time"] = temps
    X["time_per_page"] = temps / (pages + 1)
    X["time_per_catalog_page"] = X["CatalogTimeSec"] / (X["CatalogPages"] + 1)
    X["engagement_per_page"] = X["EngagementValue"] / (pages + 1)
    X["catalog_page_share"] = X["CatalogPages"] / (pages + 1)
    X["catalog_time_share"] = X["CatalogTimeSec"] / (temps + 1)
    X["exit_minus_bounce"] = X["ExitRate"] - X["BounceRate"]
    X["has_engagement"] = (X["EngagementValue"] > 0).astype(int)

    for c in CODES:
        s = X[c]
        X[c] = pd.Series(np.where(s.notna(), s.fillna(0).astype(int).astype(str), None), index=X.index, dtype=object)
    return X
