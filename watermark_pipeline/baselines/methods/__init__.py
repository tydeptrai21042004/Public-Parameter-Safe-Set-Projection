"""Faithful retained baseline implementations only."""
from __future__ import annotations

from .kumar2021_dwt_entropy import Kumar2021DWTEntropy
from .guo2017_dwt_qr_fa import Guo2017DWTQRFA
from .gaata2022_dwt_hess_fwa import Gaata2022DWTHessFWA
from .dwt_hd_svd2025 import DWTHDSVD2025
from .hess_nha2023 import HessNha2023Hessenberg
from .roy2018_dwt_svd import Roy2018DWTSVD
from .dwt_wht_svd2024 import DWTWHTSVD2024
from .qwt_qsvd_zhang2022 import QWTQSVDZhang2022
from .zhu2021_iwt_svd import Zhu2021IWTSVD

BASELINE_METHOD_IDS = [
    "kumar2021",
    "guo2017_dwt_qr_fa",
    "gaata2022_dwt_hess_fwa",
    "dwt_hd_svd_2025",
    "hess_nha2023",
    "roy2018_dwt_svd",
    "dwt_wht_svd_2024",
    "qwt_qsvd_zhang2022_blind",
    "qwt_qsvd_zhang2022_semiblind",
    "zhu2021_iwt_svd_adapted",
]


def build_baselines(
    selected: list[str] | None = None,
    *,
    baseline_modes: dict[str, str] | None = None,
    guo_options: dict | None = None,
    gaata_options: dict | None = None,
):
    baseline_modes = dict(baseline_modes or {})
    guo_options = dict(guo_options or {})
    gaata_options = dict(gaata_options or {})
    selected_ids = list(BASELINE_METHOD_IDS if selected is None else selected)
    missing = [x for x in selected_ids if x not in BASELINE_METHOD_IDS]
    if missing:
        raise KeyError(f"Unknown baseline id(s): {missing}")
    factories = {
        "kumar2021": lambda: Kumar2021DWTEntropy(mode=baseline_modes.get("kumar2021", "adapt")),
        "guo2017_dwt_qr_fa": lambda: Guo2017DWTQRFA(mode=baseline_modes.get("guo2017_dwt_qr_fa", "adapt"), **guo_options),
        "gaata2022_dwt_hess_fwa": lambda: Gaata2022DWTHessFWA(mode=baseline_modes.get("gaata2022_dwt_hess_fwa", "adapt"), **gaata_options),
        "dwt_hd_svd_2025": lambda: DWTHDSVD2025(mode=baseline_modes.get("dwt_hd_svd_2025", "adapt")),
        "hess_nha2023": lambda: HessNha2023Hessenberg(mode=baseline_modes.get("hess_nha2023", "adapt")),
        "roy2018_dwt_svd": lambda: Roy2018DWTSVD(mode=baseline_modes.get("roy2018_dwt_svd", "adapt")),
        "dwt_wht_svd_2024": lambda: DWTWHTSVD2024(mode=baseline_modes.get("dwt_wht_svd_2024", "adapt")),
        "qwt_qsvd_zhang2022_blind": lambda: QWTQSVDZhang2022(mode=baseline_modes.get("qwt_qsvd_zhang2022_blind", "adapt"), extraction_mode="blind"),
        "qwt_qsvd_zhang2022_semiblind": lambda: QWTQSVDZhang2022(mode=baseline_modes.get("qwt_qsvd_zhang2022_semiblind", "adapt"), extraction_mode="semi-blind"),
        "zhu2021_iwt_svd_adapted": lambda: Zhu2021IWTSVD(mode=baseline_modes.get("zhu2021_iwt_svd_adapted", "adapt")),
    }
    return {method_id: factories[method_id]() for method_id in selected_ids}


__all__ = [
    "Kumar2021DWTEntropy", "Guo2017DWTQRFA", "Gaata2022DWTHessFWA",
    "DWTHDSVD2025", "HessNha2023Hessenberg", "Roy2018DWTSVD",
    "DWTWHTSVD2024", "QWTQSVDZhang2022", "Zhu2021IWTSVD",
    "BASELINE_METHOD_IDS", "build_baselines",
]
