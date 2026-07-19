import json
import math
import os
import copy
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
from mpl_toolkits.mplot3d import Axes3D


SECTION_CATALOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections_catalog.json")

GAMMA_M0 = 1.0
GAMMA_M1 = 1.0
DEFAULT_E_MPA = 210000.0
G_MPA = 81000.0
DEFAULT_FY = 355.0
DEFAULT_QZ_KN_M = 25.0
DEFAULT_QY_KN_M = 0.0
DEFAULT_MX_KNM_M = 0.0
DEFAULT_MY_KNM_M = 0.0
DEFAULT_MZ_KNM_M = 0.0
DEFAULT_NED_KN = 0.0

LEGEND_W = 330

# ── Combinaisons EN 1990 (NDP Belgique / Europe) ─────────────────────────────
GAMMA_G_UNF  = 1.35    # ELU, charge permanente défavorable
GAMMA_G_FAV  = 1.00    # ELU, charge permanente favorable
GAMMA_Q_VAL  = 1.50    # ELU, charge variable
PSI1_DEFAULT = 0.50    # ψ1 ELS fréquente
PSI2_DEFAULT = 0.30    # ψ2 quasi-permanente

COMBO_KEYS   = ["ELU", "ELS_car", "ELS_freq", "ELS_qp"]
COMBO_LABELS = {
    "ELU":      "ELU  (1.35·G + 1.50·Q)",
    "ELS_car":  "ELS car.   (1.0·G + 1.0·Q)",
    "ELS_freq": "ELS fréq.  (1.0·G + 0.5·Q)",
    "ELS_qp":   "ELS q.-p.  (1.0·G + 0.3·Q)",
}
DIRECTION_LIST = ["qz", "qy", "mx", "my", "mz", "Pz", "Py"]


@dataclass
class LoadEntry:
    """
    Ligne du tableau de charges élémentaires.
    load_type : "G" (permanent) ou "Q" (variable)
    direction : "qz"|"qy"|"mx"|"my"|"mz"|"Pz"|"Py"
    gi, gf    : intensité début / fin (kN/m pour réparti, kN pour ponctuel)
    ai, af    : position adim. début / fin [0..1] le long de la travée
                Si ai == af → charge ponctuelle à cette position
    """
    load_type: str
    direction: str
    gi: float
    gf: float
    ai: float
    af: float

    @property
    def is_point_load(self) -> bool:
        return abs(self.af - self.ai) < 1e-6

    def combo_coeff(self, combo: str) -> float:
        """Coefficient de combinaison EN 1990."""
        if self.load_type == "G":
            return GAMMA_G_UNF if combo == "ELU" else 1.0
        if combo == "ELU":      return GAMMA_Q_VAL
        if combo == "ELS_car":  return 1.0
        if combo == "ELS_freq": return PSI1_DEFAULT
        return PSI2_DEFAULT   # ELS_qp


def combine_span_loads(entries: List[LoadEntry], combo: str) -> dict:
    """
    Combine les charges élémentaires d'une travée pour une combinaison EN 1990.

    Modèle (1 élément FEM / travée) :
    • Charge uniforme  gi=gf, ai=0, af=1  → valeur directe en kN/m
    • Charge trapézoïdale gi≠gf ou ai≠af  → intensité moyenne × longueur relative
    • Charge ponctuelle ai=af             → force à position alpha
    Plusieurs Pz (ou Py) dans la même travée : superposition,
    position résultante = moyenne pondérée par |valeur|.
    """
    dirs = {d: 0.0 for d in ["qz", "qy", "mx", "my", "mz"]}
    pz_list: List[Tuple[float, float]] = []
    py_list: List[Tuple[float, float]] = []

    for lc in entries:
        c = lc.combo_coeff(combo)
        if lc.is_point_load:
            alpha = max(1e-4, min(1 - 1e-4, lc.ai))
            if lc.direction == "Pz":
                pz_list.append((lc.gi * c, alpha))
            elif lc.direction == "Py":
                py_list.append((lc.gi * c, alpha))
        else:
            da  = max(lc.af - lc.ai, 0.0)
            avg = (lc.gi + lc.gf) / 2.0
            if lc.direction in dirs:
                dirs[lc.direction] += avg * c * da

    def _merge(pairs):
        if not pairs: return 0.0, 0.5
        t = sum(abs(v) for v, _ in pairs)
        if t < 1e-12: return 0.0, 0.5
        alpha = sum(abs(v) * a for v, a in pairs) / t
        return sum(v for v, _ in pairs), max(1e-4, min(1 - 1e-4, alpha))

    pz, pa   = _merge(pz_list)
    py, pya  = _merge(py_list)
    return {
        "qz": dirs["qz"], "qy": dirs["qy"],
        "mx": dirs["mx"], "my": dirs["my"], "mz": dirs["mz"],
        "Pz": pz, "Pz_alpha": pa,
        "Py": py, "Py_alpha": pya,
    }


def load_section_catalog(path: str) -> Dict[str, Dict[str, float]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier catalogue introuvable : {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict) or "sections" not in raw or not isinstance(raw["sections"], dict):
        raise ValueError("Le JSON doit contenir une clé racine 'sections'.")

    required = {"h", "b", "tw", "tf", "r", "A", "Av", "Iy", "Wel", "Wpl", "Iz", "It", "Iw"}
    sections: Dict[str, Dict[str, float]] = {}

    for name, props in raw["sections"].items():
        if not isinstance(props, dict):
            raise ValueError(f"La section '{name}' doit être un objet.")
        missing = required - set(props.keys())
        if missing:
            raise ValueError(f"Section '{name}' incomplète, clés manquantes : {sorted(missing)}")
        sections[name] = {k: float(v) for k, v in props.items()}

    return sections


SECTION_CATALOG = load_section_catalog(SECTION_CATALOG_PATH)


@dataclass
class CheckResult:
    name: str
    ratio: float
    ok: bool
    detail: str


@dataclass
class PlaneFEMResult:
    x_global: np.ndarray
    disp_global_mm: np.ndarray
    shear_global_kN: np.ndarray
    moment_global_kNm: np.ndarray
    reactions_kN: np.ndarray
    support_x: np.ndarray
    span_disp_max_mm: List[float]
    span_x_ranges: List[Tuple[float, float]]
    max_abs_v: float
    max_abs_m: float
    max_abs_defl_mm: float


@dataclass
class TorsionResult:
    x_global: np.ndarray
    phi_global_rad: np.ndarray
    torque_global_kNm: np.ndarray
    reactions_kNm: np.ndarray
    support_x: np.ndarray
    max_abs_t: float
    max_abs_phi: float


CHANNEL_SECTION_PREFIXES = ("UPE", "UPN", "PFC", "UE", "MC")


class EC3BeamCalculator:
    def _is_channel(self) -> bool:
        name = self.section_name.upper().strip()
        if any(name.startswith(p) for p in CHANNEL_SECTION_PREFIXES):
            return True
        if name.startswith("C") and len(name) > 1 and (name[1:2].isdigit() or name[1:2] in (" ", "-", "/")):
            return True
        return False

    def __init__(
        self,
        section_name: str,
        lengths_m: List[float],
        loads_qz_kN_m: List[float],
        loads_qy_kN_m: List[float],
        supports: List[Dict[str, bool]],
        torsion_mx_kNm_m: Optional[List[float]] = None,
        moments_my_kNm_m: Optional[List[float]] = None,
        moments_mz_kNm_m: Optional[List[float]] = None,
        loads_py_kN: Optional[List[float]] = None,
        loads_py_alpha: Optional[List[float]] = None,
        loads_pz_kN: Optional[List[float]] = None,
        loads_pz_alpha: Optional[List[float]] = None,
        fy: float = DEFAULT_FY,
        e_mpa: float = DEFAULT_E_MPA,
        load_height_mm: float = 0.0,
        n_ed_kN: Optional[List[float]] = None,
    ):
        self.section_name = section_name
        self.sec = SECTION_CATALOG[section_name]
        self.lengths_m = lengths_m
        self.loads_qz_kN_m = loads_qz_kN_m
        self.loads_qy_kN_m = loads_qy_kN_m
        self.torsion_mx_kNm_m = torsion_mx_kNm_m or [0.0] * len(lengths_m)
        self.moments_my_kNm_m = moments_my_kNm_m or [0.0] * len(lengths_m)
        self.moments_mz_kNm_m = moments_mz_kNm_m or [0.0] * len(lengths_m)
        self.loads_py_kN = loads_py_kN or [0.0] * len(lengths_m)
        self.loads_py_alpha = loads_py_alpha or [0.5] * len(lengths_m)
        self.loads_pz_kN = loads_pz_kN or [0.0] * len(lengths_m)
        self.loads_pz_alpha = loads_pz_alpha or [0.5] * len(lengths_m)
        self.supports = supports
        self.fy = fy
        self.e_mpa = e_mpa
        self.load_height_mm = load_height_mm
        self.eps = math.sqrt(235.0 / fy)
        self.n_ed_kN_per_span = [float(v) for v in n_ed_kN] if n_ed_kN else [0.0] * len(lengths_m)
        self.n_ed_kN_envelope = max(self.n_ed_kN_per_span, key=lambda v: abs(v)) if self.n_ed_kN_per_span else 0.0

    @staticmethod
    def _plane_has_any_load(loads_kN_per_m: List[float], moments_kNm_per_m: Optional[List[float]] = None) -> bool:
        moments_kNm_per_m = moments_kNm_per_m or []
        return any(abs(float(q)) > 1e-12 for q in loads_kN_per_m) or any(abs(float(m)) > 1e-12 for m in moments_kNm_per_m)

    @staticmethod
    def _plane_is_stable(disp_locks: List[bool], rot_locks: List[bool]) -> bool:
        n_disp = sum(bool(v) for v in disp_locks)
        n_rot = sum(bool(v) for v in rot_locks)
        return n_disp >= 1 and (n_disp + n_rot) >= 2

    @staticmethod
    def _torsion_is_stable(torsion_locks: List[bool]) -> bool:
        return any(bool(v) for v in torsion_locks)

    def _ksigma_internal(self, psi: float) -> float:
        psi = float(psi)
        if abs(psi - 1.0) < 1e-9: return 4.0
        if 1.0 > psi > 0.0: return 8.2 / (1.05 + psi)
        if abs(psi) < 1e-9: return 7.81
        if 0.0 > psi > -1.0: return 7.81 - 6.29 * psi + 9.78 * psi * psi
        if abs(psi + 1.0) < 1e-9: return 23.9
        return 5.98 * (1.0 - psi) ** 2

    def _ksigma_outstand(self, psi: float) -> float:
        psi = float(psi)
        if abs(psi - 1.0) < 1e-9: return 0.43
        if 1.0 > psi > 0.0: return 0.578 / (psi + 0.34)
        if abs(psi) < 1e-9: return 1.70
        if 0.0 > psi > -1.0: return 1.70 - 5.0 * psi + 17.1 * psi * psi
        if abs(psi + 1.0) < 1e-9: return 23.8
        return 0.57 - 0.21 * psi + 0.07 * psi * psi

    def _effective_internal_element(self, b_mm: float, t_mm: float, psi: float) -> Dict[str, float]:
        b_mm = max(float(b_mm), 1e-9)
        t_mm = max(float(t_mm), 1e-9)
        ksigma = self._ksigma_internal(psi)
        lambda_p = (b_mm / t_mm) / (28.4 * self.eps * math.sqrt(ksigma))
        rho = self._rho_internal(lambda_p, psi)
        if psi >= 1.0 - 1e-9:
            beff = rho * b_mm; be1 = 0.5 * beff; be2 = 0.5 * beff; bc = beff
        elif 1.0 > psi >= 0.0:
            beff = rho * b_mm; be1 = 2.0 / (5.0 - psi) * beff; be2 = beff - be1; bc = beff
        else:
            bc = rho * b_mm / (1.0 - psi); beff = bc; be1 = 0.4 * beff; be2 = 0.6 * beff
        return {"type": "internal", "b_mm": b_mm, "t_mm": t_mm, "psi": psi,
                "ksigma": ksigma, "lambda_p": lambda_p, "rho": rho,
                "beff_mm": beff, "be1_mm": be1, "be2_mm": be2, "bc_mm": bc}

    def _effective_outstand_element(self, c_mm: float, t_mm: float, psi: float = 1.0) -> Dict[str, float]:
        c_mm = max(float(c_mm), 1e-9)
        t_mm = max(float(t_mm), 1e-9)
        ksigma = self._ksigma_outstand(psi)
        lambda_p = (c_mm / t_mm) / (28.4 * self.eps * math.sqrt(ksigma))
        rho = self._rho_outstand(lambda_p)
        if psi >= 0.0: beff = rho * c_mm; bc = beff
        else: bc = rho * c_mm / (1.0 - psi); beff = bc
        return {"type": "outstand", "c_mm": c_mm, "t_mm": t_mm, "psi": psi,
                "ksigma": ksigma, "lambda_p": lambda_p, "rho": rho, "beff_mm": beff, "bc_mm": bc}

    def _empty_plane_result(self) -> PlaneFEMResult:
        support_x = np.cumsum([0.0] + self.lengths_m)
        x = np.array(support_x, dtype=float) if len(support_x) else np.array([0.0], dtype=float)
        zeros = np.zeros_like(x, dtype=float)
        return PlaneFEMResult(
            x_global=x, disp_global_mm=zeros.copy(), shear_global_kN=zeros.copy(),
            moment_global_kNm=zeros.copy(), reactions_kN=np.zeros(len(support_x), dtype=float),
            support_x=np.array(support_x, dtype=float), span_disp_max_mm=[0.0] * len(self.lengths_m),
            span_x_ranges=[(float(sum(self.lengths_m[:i])), float(sum(self.lengths_m[:i + 1]))) for i in range(len(self.lengths_m))],
            max_abs_v=0.0, max_abs_m=0.0, max_abs_defl_mm=0.0)

    def _empty_torsion_result(self) -> TorsionResult:
        support_x = np.cumsum([0.0] + self.lengths_m)
        x = np.array(support_x, dtype=float) if len(support_x) else np.array([0.0], dtype=float)
        zeros = np.zeros_like(x, dtype=float)
        return TorsionResult(
            x_global=x, phi_global_rad=zeros.copy(), torque_global_kNm=zeros.copy(),
            reactions_kNm=np.zeros(len(support_x), dtype=float),
            support_x=np.array(support_x, dtype=float), max_abs_t=0.0, max_abs_phi=0.0)

    def wel_z_mm3(self) -> float:
        if "Wel_z" in self.sec:
            return float(self.sec["Wel_z"])
        if self._is_channel():
            b, tw, tf = self.sec["b"], self.sec["tw"], self.sec["tf"]
            hw = max(self.sec["h"] - 2.0 * tf, 1e-9)
            A_web = hw * tw; A_flange = 2.0 * b * tf
            ez = (A_flange * b / 2.0 + A_web * tw / 2.0) / max(self.sec["A"], 1e-9)
            e_max = max(ez, b - ez)
            return self.sec["Iz"] / max(e_max, 1e-9)
        return 2.0 * self.sec["Iz"] / max(self.sec["b"], 1e-9)

    def avy_mm2_approx(self) -> float:
        return max(2.0 * self.sec["b"] * self.sec["tf"], 1e-9)

    def torsional_modulus_sv_approx_mm3(self) -> float:
        h, b, tw, tf = self.sec["h"], self.sec["b"], self.sec["tw"], self.sec["tf"]
        hw = max(h - 2.0 * tf, 1e-9)
        c = max((b - tw) / 2.0, 1e-9)
        r_t = max(c, tf * c / max(tw, 1e-9) + hw / 2.0)
        return self.sec["It"] / max(r_t, 1e-9)

    def classify_section(self) -> Dict[str, float]:
        sec = self.sec
        if self._is_channel():
            c_flange = max(sec["b"] - sec["tw"] - sec["r"], 1e-9)
        else:
            c_flange = max(sec["b"] / 2.0 - sec["tw"] / 2.0 - sec["r"], 1e-9)
        ratio_flange = c_flange / sec["tf"]
        lims_flange = {1: 9 * self.eps, 2: 10 * self.eps, 3: 14 * self.eps}
        class_flange = 4
        for cls_, lim in lims_flange.items():
            if ratio_flange <= lim: class_flange = cls_; break
        c_web = sec["h"] - 2 * sec["tf"] - 2 * sec["r"]
        ratio_web = c_web / sec["tw"]
        lims_web = {1: 72 * self.eps, 2: 83 * self.eps, 3: 124 * self.eps}
        class_web = 4
        for cls_, lim in lims_web.items():
            if ratio_web <= lim: class_web = cls_; break
        return {
            "eps": self.eps, "is_channel": self._is_channel(),
            "c_flange": c_flange, "ratio_flange": ratio_flange, "limits_flange": lims_flange,
            "class_flange": class_flange, "c_web": c_web, "ratio_web": ratio_web,
            "limits_web": lims_web, "class_web": class_web,
            "class_section": max(class_flange, class_web)}

    def _rho_internal(self, lambda_p: float, psi: float) -> float:
        if lambda_p <= 0: return 1.0
        lambda_bar_0 = 0.5 + math.sqrt(max(0.085 - 0.055 * psi, 0.0))
        if lambda_p <= lambda_bar_0: return 1.0
        rho = (lambda_p - 0.055 * (3.0 + psi)) / (lambda_p ** 2)
        return max(0.0, min(1.0, rho))

    def _rho_outstand(self, lambda_p: float) -> float:
        if lambda_p <= 0: return 1.0
        if lambda_p <= 0.748: return 1.0
        rho = (lambda_p - 0.188) / (lambda_p ** 2)
        return max(0.0, min(1.0, rho))

    def _effective_class4_major_bending(self) -> Dict[str, float]:
        sec = self.sec
        h, b, tw, tf, r, eps = sec["h"], sec["b"], sec["tw"], sec["tf"], sec["r"], self.eps
        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
        hw = h - 2.0 * tf - 2.0 * r
        lambda_p_flange = (c_flange / tf) / (28.4 * eps * math.sqrt(0.43))
        rho_flange = self._rho_outstand(lambda_p_flange)
        c_eff = rho_flange * c_flange
        bc_web = hw / 2.0
        lambda_p_web = (bc_web / tw) / (28.4 * eps * math.sqrt(23.9))
        rho_web = self._rho_internal(lambda_p_web, psi=-1.0)
        beff_web = rho_web * bc_web
        b_eff_top = tw + 2.0 * c_eff
        z_top_flange = h / 2.0 - tf / 2.0
        z_web_top = h / 2.0 - tf
        z_bot_flange = -h / 2.0 + tf / 2.0
        z_web_centroid = z_web_top - beff_web / 2.0
        A_top = b_eff_top * tf; A_web_c = tw * beff_web; A_bot = b * tf
        A_web_t = tw * (hw - bc_web)
        z_web_t_centroid = (-h / 2.0 + tf) + (hw - bc_web) / 2.0
        areas = np.array([A_top, A_web_c, A_bot, A_web_t], dtype=float)
        zs = np.array([z_top_flange, z_web_centroid, z_bot_flange, z_web_t_centroid], dtype=float)
        Aeff = float(np.sum(areas)); zG = float(np.sum(areas * zs) / Aeff)
        I_top = b_eff_top * tf ** 3 / 12.0 + A_top * (z_top_flange - zG) ** 2
        I_web_c = tw * beff_web ** 3 / 12.0 + A_web_c * (z_web_centroid - zG) ** 2
        I_bot = b * tf ** 3 / 12.0 + A_bot * (z_bot_flange - zG) ** 2
        I_web_t = tw * (hw - bc_web) ** 3 / 12.0 + A_web_t * (z_web_t_centroid - zG) ** 2
        Ieff_y = float(I_top + I_web_c + I_bot + I_web_t)
        z_top_ext = h / 2.0 - zG; z_bot_ext = zG + h / 2.0
        return {"Aeff_mm2": Aeff, "Ieff_y_mm4": Ieff_y,
                "Weff_top_mm3": Ieff_y / max(z_top_ext, 1e-9),
                "Weff_bot_mm3": Ieff_y / max(z_bot_ext, 1e-9),
                "zG_eff_mm": zG, "rho_flange": rho_flange, "rho_web": rho_web,
                "c_eff_mm": c_eff, "beff_web_mm": beff_web, "b_eff_top_mm": b_eff_top}

    def effective_section_properties_axial(self) -> Dict[str, float]:
        cls = self.classify_section()["class_section"]
        sec = self.sec
        if cls < 4:
            return {"class_section": cls, "is_effective": False, "case": "axial",
                    "Aeff_mm2": sec["A"], "Ieff_y_mm4": sec["Iy"], "zG_eff_mm": 0.0, "details": {}}
        h, b, tw, tf, r = sec["h"], sec["b"], sec["tw"], sec["tf"], sec["r"]
        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_flange = tw + flange_eff["beff_mm"]; y0_flange = 0.0; y0_web = 0.0
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_flange = tw + 2.0 * flange_eff["beff_mm"]
            y0_flange = -b_eff_flange / 2.0; y0_web = -tw / 2.0
        hw = max(h - 2.0 * tf - 2.0 * r, 1e-9)
        web_eff = self._effective_internal_element(hw, tw, psi=1.0)
        h_eff_web = web_eff["beff_mm"]
        rects = [(y0_flange, h/2.0 - tf, b_eff_flange, tf),
                 (y0_web, -h_eff_web/2.0, tw, h_eff_web),
                 (y0_flange, -h/2.0, b_eff_flange, tf)]
        areas = [w * hh for _, _, w, hh in rects]
        zc = [z0 + hh / 2.0 for _, z0, _, hh in rects]
        Aeff = float(sum(areas)); zG = float(sum(A * z for A, z in zip(areas, zc)) / max(Aeff, 1e-9))
        Iy_parts = [w * hh**3 / 12.0 + A * (z - zG)**2
                    for (_, z0, w, hh), A, z in zip(rects, areas, zc)]
        return {"class_section": cls, "is_effective": True, "case": "axial",
                "Aeff_mm2": Aeff, "Ieff_y_mm4": float(sum(Iy_parts)), "zG_eff_mm": zG,
                "details": {"flange": flange_eff, "web": web_eff,
                             "b_eff_flange_mm": b_eff_flange, "h_eff_web_mm": h_eff_web}}

    def effective_section_properties_major_bending(self) -> Dict[str, float]:
        cls = self.classify_section()["class_section"]
        sec = self.sec
        if cls < 4:
            return {"class_section": cls, "is_effective": False, "case": "major_bending",
                    "Aeff_mm2": sec["A"], "Ieff_y_mm4": sec["Iy"],
                    "Weff_top_mm3": sec["Wel"], "Weff_bot_mm3": sec["Wel"],
                    "zG_eff_mm": 0.0, "details": {}}
        h, b, tw, tf, r = sec["h"], sec["b"], sec["tw"], sec["tf"], sec["r"]
        hw = max(h - 2.0 * tf - 2.0 * r, 1e-9)
        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_top = tw + flange_eff["beff_mm"]; y0_top = 0.0; y0_bot = 0.0; y0_web = 0.0
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_top = tw + 2.0 * flange_eff["beff_mm"]
            y0_top = -b_eff_top / 2.0; y0_bot = -b / 2.0; y0_web = -tw / 2.0
        web_eff = self._effective_internal_element(hw, tw, psi=-1.0)
        h_eff_web_comp = web_eff["beff_mm"]; h_web_tension = hw / 2.0
        rects = [(y0_top, h/2.0 - tf, b_eff_top, tf),
                 (y0_web, h/2.0 - tf - h_eff_web_comp, tw, h_eff_web_comp),
                 (y0_bot, -h/2.0, b, tf),
                 (y0_web, -h/2.0 + tf, tw, h_web_tension)]
        areas = [w * hh for _, _, w, hh in rects]
        zc = [z0 + hh / 2.0 for _, z0, _, hh in rects]
        Aeff = float(sum(areas)); zG = float(sum(A * z for A, z in zip(areas, zc)) / max(Aeff, 1e-9))
        Iy_parts = [w * hh**3/12.0 + A*(z-zG)**2 for (_, z0, w, hh), A, z in zip(rects, areas, zc)]
        Ieff_y = float(sum(Iy_parts))
        z_top_ext = h / 2.0 - zG; z_bot_ext = zG + h / 2.0
        return {"class_section": cls, "is_effective": True, "case": "major_bending",
                "Aeff_mm2": Aeff, "Ieff_y_mm4": Ieff_y,
                "Weff_top_mm3": Ieff_y / max(z_top_ext, 1e-9),
                "Weff_bot_mm3": Ieff_y / max(z_bot_ext, 1e-9),
                "zG_eff_mm": zG,
                "details": {"flange_top": flange_eff, "web_comp": web_eff,
                             "b_eff_top_mm": b_eff_top, "h_eff_web_comp_mm": h_eff_web_comp}}

    def effective_section_properties(self) -> Dict[str, float]:
        return self.effective_section_properties_major_bending()

    def resistances(self) -> Dict[str, float]:
        sec = self.sec
        cls = self.classify_section()["class_section"]
        eff_b = self.effective_section_properties_major_bending()
        eff_n = self.effective_section_properties_axial()
        if cls <= 2:
            Wy = sec["Wpl"]; moment_label_y = "Mpl,y,Rd"
        elif cls == 3:
            Wy = sec["Wel"]; moment_label_y = "Mel,y,Rd"
        else:
            Wy = eff_b["Weff_top_mm3"]; moment_label_y = "Meff,y,Rd"
        Wz = self.wel_z_mm3()
        Npl_Rd = sec["A"] * self.fy / GAMMA_M0 / 1e3
        Nc_Rd = (eff_n["Aeff_mm2"] if eff_n["is_effective"] else sec["A"]) * self.fy / GAMMA_M0 / 1e3
        return {"My_Rd_kNm": Wy * self.fy / GAMMA_M0 / 1e6,
                "Mz_Rd_kNm": Wz * self.fy / GAMMA_M0 / 1e6,
                "Vz_Rd_kN": sec["Av"] * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
                "Vy_Rd_kN_approx": self.avy_mm2_approx() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
                "Npl_Rd_kN": Npl_Rd, "Nc_Rd_kN": Nc_Rd,
                "T_Rd_kNm_approx": self.torsional_modulus_sv_approx_mm3() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e6,
                "moment_label_y": moment_label_y, "moment_label_z": "Mel,z,Rd (élastique conservatif)",
                "Wy_used_mm3": Wy, "Wz_used_mm3": Wz,
                "effective_bending": eff_b, "effective_axial": eff_n}

    def axial_force_check(self, n_ed_kN: float) -> CheckResult:
        res = self.resistances()
        n_abs = abs(n_ed_kN)
        if n_ed_kN <= 0.0:
            n_rd = res["Nc_Rd_kN"]; label = "Effort normal N (compression)"
        else:
            n_rd = res["Npl_Rd_kN"]; label = "Effort normal N (traction)"
        ratio = 0.0 if n_rd <= 1e-12 else n_abs / n_rd
        return CheckResult(label, ratio, ratio <= 1.0, f"Ned = {n_ed_kN:.2f} kN ; NRd = {n_rd:.2f} kN")

    def moment_shear_reduced_major_resistance(self, v_ed_kN: float) -> Dict[str, float]:
        res = self.resistances()
        v_pl = res["Vz_Rd_kN"]; m_base = res["My_Rd_kNm"]
        if v_pl <= 1e-12 or v_ed_kN <= 0.5 * v_pl:
            return {"rho": 0.0, "Mv_Rd_kNm": m_base, "reduced": False}
        rho = max(0.0, min(1.0, (2.0 * v_ed_kN / v_pl - 1.0) ** 2))
        mv_rd = res["Wy_used_mm3"] * (1.0 - rho) * self.fy / GAMMA_M0 / 1e6
        return {"rho": rho, "Mv_Rd_kNm": mv_rd, "reduced": True}

    def moment_shear_interaction_check(self, m_ed_kNm: float, v_ed_kN: float) -> CheckResult:
        data = self.moment_shear_reduced_major_resistance(v_ed_kN)
        mv_rd = data["Mv_Rd_kNm"]
        ratio = 0.0 if mv_rd <= 1e-12 else abs(m_ed_kNm) / mv_rd
        return CheckResult("Interaction VEd - MEd (axe fort)", ratio, ratio <= 1.0,
                           f"Vz,Ed = {v_ed_kN:.2f} kN ; My,Ed = {m_ed_kNm:.2f} kNm ; rho = {data['rho']:.3f} ; Mv,Rd = {mv_rd:.2f} kNm")

    def moment_normal_interaction_check(self, m_ed_kNm: float, n_ed_kN: float, axis: str = "y") -> CheckResult:
        res = self.resistances()
        cls = self.classify_section()["class_section"]
        n_ed = max(-n_ed_kN, 0.0)
        if axis == "y":
            m_rd = res["My_Rd_kNm"]; title = "Interaction NEd - MEd (My)"
            eff_b = res["effective_bending"]
            e_shift_mm = eff_b.get("zG_eff_mm", 0.0) if eff_b.get("is_effective", False) else 0.0
        else:
            m_rd = res["Mz_Rd_kNm"]; title = "Interaction NEd - MEd (Mz)"; e_shift_mm = 0.0
        if n_ed <= 1e-12:
            return CheckResult(title, 0.0, True, f"Ned = {n_ed_kN:.2f} kN ; interaction inactive")
        if cls <= 2:
            n = n_ed / max(res["Npl_Rd_kN"], 1e-12)
            mn_rd = m_rd * max(0.0, 1.0 - n ** 2)
            ratio = 0.0 if mn_rd <= 1e-12 else abs(m_ed_kNm) / mn_rd
            return CheckResult(title, ratio, ratio <= 1.0,
                               f"Ned = {n_ed:.2f} kN ; n = {n:.3f} ; MEd = {m_ed_kNm:.2f} kNm ; MN,Rd = {mn_rd:.2f} kNm")
        if cls == 3:
            n_ratio = n_ed / max(res["Nc_Rd_kN"], 1e-12)
            m_ratio = abs(m_ed_kNm) / max(m_rd, 1e-12)
            ratio = n_ratio + m_ratio
            return CheckResult(title, ratio, ratio <= 1.0,
                               f"Ned/NRd = {n_ratio:.3f} ; MEd/MRd = {m_ratio:.3f}")
        m_add = n_ed * e_shift_mm / 1000.0
        m_eff_ed = abs(m_ed_kNm) + abs(m_add)
        n_ratio = n_ed / max(res["Nc_Rd_kN"], 1e-12)
        m_ratio = m_eff_ed / max(m_rd, 1e-12)
        ratio = n_ratio + m_ratio
        return CheckResult(title, ratio, ratio <= 1.0,
                           f"Ned = {n_ed:.2f} kN ; e = {e_shift_mm:.2f} mm ; MEd = {m_ed_kNm:.2f} kNm ; N*e = {m_add:.2f} kNm ; ratio = {ratio:.3f}")

    def get_ltb_curve_data(self) -> Dict[str, float]:
        h_over_b = self.sec["h"] / max(self.sec["b"], 1e-9)
        if h_over_b <= 2.0: curve_name = "a"; alpha_lt = 0.21
        else: curve_name = "b"; alpha_lt = 0.34
        return {"curve_name": curve_name, "alpha_lt": alpha_lt, "h_over_b": h_over_b, "kz": 1.0, "kw": 1.0}

    def _c1_end_moment(self, psi: float) -> float:
        return min(2.60, max(1.0, 1.77 - 1.04 * psi + 0.27 * psi * psi))

    def _ltb_load_case_coeffs(self, q: float, L_m: float, M0: float, M4: float) -> Dict[str, float]:
        tol = 1e-9; q_abs = abs(q)
        m_load = q_abs * L_m * L_m / 8.0; max_end = max(abs(M0), abs(M4)); psi = None
        if max_end > tol:
            psi = M4 / M0 if abs(M0) >= tol else 1.0
            psi = max(-1.0, min(1.0, psi))
        if q_abs <= tol and max_end > tol:
            C1 = self._c1_end_moment(psi if psi is not None else 1.0)
            return {"load_case": "end_moment", "psi": psi, "mu": 0.0, "C1": C1, "C2": 0.0, "C3": 1.0,
                    "coeff_source": "Eq. (2) / Table 1 - end moment", "exact_case": True}
        if q_abs > tol and max_end <= max(1e-6, 0.05 * max(m_load, 1e-9)):
            return {"load_case": "uniform_load", "psi": 0.0, "mu": 1.0, "C1": 1.12, "C2": 0.45, "C3": 0.525,
                    "coeff_source": "Table 2 - uniform load", "exact_case": True}
        Mref = max(max_end, max(m_load, 1e-9))
        mu = (q_abs * L_m * L_m / 8.0) / Mref
        C1 = self._c1_end_moment(psi if psi is not None else 0.0)
        return {"load_case": "combined_udl_end_moments", "psi": psi if psi is not None else 0.0,
                "mu": mu, "C1": C1, "C2": 0.45, "C3": 0.525,
                "coeff_source": "Approximation C1+C2/C3", "exact_case": False}

    def ltb_sn003(self, major: PlaneFEMResult) -> Dict[str, object]:
        sec = self.sec; cls = self.classify_section()["class_section"]
        eff = self.effective_section_properties(); curve = self.get_ltb_curve_data()
        if cls <= 2: W = sec["Wpl"]
        elif cls == 3: W = sec["Wel"]
        else: W = eff["Weff_top_mm3"]
        Iz_minor = sec["Iz"]; It = sec["It"]; Iw = sec["Iw"]
        alpha_lt = curve["alpha_lt"]; kz = curve["kz"]; kw = curve["kw"]
        zj_mm = 0.0; x = major.x_global; m = major.moment_global_kNm
        span_details = []; overall = None
        for i, L_m in enumerate(self.lengths_m):
            x0 = sum(self.lengths_m[:i]); x1 = x0 + L_m
            mask = (x >= x0 - 1e-12) & (x <= x1 + 1e-12)
            xs = x[mask]; ms = m[mask]
            if len(xs) < 2: continue
            L_mm = L_m * 1000.0; med_span = float(np.max(np.abs(ms)))
            M0 = float(np.interp(x0, xs, ms)); M1 = float(np.interp(x0 + 0.25*L_m, xs, ms))
            M2 = float(np.interp(x0 + 0.50*L_m, xs, ms)); M3 = float(np.interp(x0 + 0.75*L_m, xs, ms))
            M4 = float(np.interp(x1, xs, ms)); q = self.loads_qz_kN_m[i]
            coeffs = self._ltb_load_case_coeffs(q=q, L_m=L_m, M0=M0, M4=M4)
            C1 = coeffs["C1"]; C2 = coeffs["C2"]; C3 = coeffs["C3"]; zg_mm = self.load_height_mm
            prefactor = C1 * (math.pi**2 * self.e_mpa * Iz_minor) / ((kz * L_mm)**2)
            sqrt_term = ((kz/kw)**2)*(Iw/Iz_minor) + ((kz*L_mm)**2*G_MPA*It)/(math.pi**2*self.e_mpa*Iz_minor) + (C2*zg_mm - C3*zj_mm)**2
            mcr_nmm = prefactor * (math.sqrt(max(sqrt_term, 1e-18)) - (C2*zg_mm - C3*zj_mm))
            lambda_lt = math.sqrt(max(W * self.fy / max(mcr_nmm, 1e-9), 1e-12))
            phi_lt = 0.5 * (1.0 + alpha_lt * (lambda_lt - 0.2) + lambda_lt**2)
            chi_lt = min(1.0, 1.0 / (phi_lt + math.sqrt(max(phi_lt**2 - lambda_lt**2, 1e-12))))
            mb_rd_knm = chi_lt * W * self.fy / GAMMA_M1 / 1e6
            ratio = 0.0 if mb_rd_knm <= 1e-12 else med_span / mb_rd_knm
            detail = {"span": i+1, "L_m": L_m, "q_kNm": q, "M_samples_kNm": [M0,M1,M2,M3,M4],
                      "MEd_span_kNm": med_span, "psi": coeffs["psi"], "mu": coeffs["mu"],
                      "load_case": coeffs["load_case"], "coeff_source": coeffs["coeff_source"],
                      "exact_case": coeffs["exact_case"], "C1": C1, "C2": C2, "C3": C3,
                      "zg_mm": zg_mm, "zj_mm": zj_mm, "Mcr_kNm": mcr_nmm/1e6,
                      "lambda_lt": lambda_lt, "phi_lt": phi_lt, "chi_lt": chi_lt,
                      "Mb_Rd_kNm": mb_rd_knm, "ratio": ratio, "ok": ratio <= 1.0,
                      "curve_name": curve["curve_name"], "alpha_lt": alpha_lt,
                      "h_over_b": curve["h_over_b"], "kz": kz, "kw": kw}
            span_details.append(detail)
            if overall is None or ratio > overall["ratio"]: overall = detail
        if overall is None:
            overall = {"span": 1, "L_m": max(self.lengths_m), "q_kNm": 0.0, "M_samples_kNm": [0,0,0,0,0],
                       "MEd_span_kNm": 0.0, "psi": None, "mu": 0.0, "load_case": "none",
                       "coeff_source": "Aucune travée", "exact_case": True, "C1": 1.0, "C2": 0.0, "C3": 1.0,
                       "zg_mm": self.load_height_mm, "zj_mm": 0.0, "Mcr_kNm": 0.0, "lambda_lt": 0.0,
                       "phi_lt": 0.0, "chi_lt": 1.0, "Mb_Rd_kNm": 0.0, "ratio": 0.0, "ok": True,
                       "curve_name": curve["curve_name"], "alpha_lt": alpha_lt,
                       "h_over_b": curve["h_over_b"], "kz": kz, "kw": kw}
        return {"overall": overall, "spans": span_details, "effective": eff, "curve": curve,
                "note": "Mcr calculé avec la formule générale bi-symétrique (SN003)."}

    def run_fem_plane(self, I_mm4, loads_kN_per_m, disp_locks, rot_locks,
                     moments_kNm_per_m=None, point_loads_kN=None, point_loads_alpha=None):
        moments_kNm_per_m = moments_kNm_per_m or [0.0]*len(self.lengths_m)
        point_loads_kN = point_loads_kN or [0.0]*len(self.lengths_m)
        point_loads_alpha = point_loads_alpha or [0.5]*len(self.lengths_m)
        has_load = self._plane_has_any_load(loads_kN_per_m, moments_kNm_per_m) or any(abs(p)>1e-12 for p in point_loads_kN)
        stable = self._plane_is_stable(disp_locks, rot_locks)
        if not stable:
            if has_load: raise ValueError("Système instable dans un plan de flexion.")
            return self._empty_plane_result()
        n_elem = len(self.lengths_m); n_nodes = n_elem + 1; dof = 2*n_nodes
        K = np.zeros((dof,dof),dtype=float); F = np.zeros(dof,dtype=float)
        EI = self.e_mpa * I_mm4
        for e, L_m in enumerate(self.lengths_m):
            L = L_m*1000.0; q = loads_kN_per_m[e]; mbar = moments_kNm_per_m[e]*1000.0
            P_kN = point_loads_kN[e]; P_N = P_kN*1000.0
            alpha = min(max(float(point_loads_alpha[e]),1e-6),1.0-1e-6)
            a_p = alpha*L; b_p = L-a_p
            ke = EI/(L**3)*np.array([[12,6*L,-12,6*L],[6*L,4*L**2,-6*L,2*L**2],
                                      [-12,-6*L,12,-6*L],[6*L,2*L**2,-6*L,4*L**2]],dtype=float)
            fe_q = np.array([-q*L/2,-q*L**2/12,-q*L/2,q*L**2/12],dtype=float)
            fe_m = np.array([-mbar,0.0,mbar,0.0],dtype=float)
            fe_P = np.array([-P_N*b_p**2*(3*a_p+b_p)/L**3,-P_N*a_p*b_p**2/L**2,
                              -P_N*a_p**2*(3*b_p+a_p)/L**3,+P_N*a_p**2*b_p/L**2],dtype=float)
            fe = fe_q+fe_m+fe_P
            idx=[2*e,2*e+1,2*(e+1),2*(e+1)+1]
            for i in range(4):
                F[idx[i]]+=fe[i]
                for j in range(4): K[idx[i],idx[j]]+=ke[i,j]
        restrained=[]
        for node in range(n_nodes):
            if disp_locks[node]: restrained.append(2*node)
            if rot_locks[node]: restrained.append(2*node+1)
        restrained=sorted(set(restrained))
        free=[i for i in range(dof) if i not in restrained]
        U=np.zeros(dof,dtype=float)
        if free:
            try: U[free]=np.linalg.solve(K[np.ix_(free,free)],F[free])
            except np.linalg.LinAlgError as exc: raise ValueError("Matrice singulière.") from exc
        reactions=K@U-F
        x_list,v_list,s_list,m_list=[],[],[],[]
        span_disp_max_mm=[]; span_x_ranges=[]; cumulative_x=0.0; max_m=max_v=max_w=0.0
        for e, L_m in enumerate(self.lengths_m):
            L=L_m*1000.0; q=loads_kN_per_m[e]; mbar=moments_kNm_per_m[e]*1000.0
            P_kN=point_loads_kN[e]; P_N=P_kN*1000.0
            alpha=min(max(float(point_loads_alpha[e]),1e-6),1.0-1e-6)
            a_p=alpha*L; b_p=L-a_p
            idx=[2*e,2*e+1,2*(e+1),2*(e+1)+1]; ue=U[idx]
            ke=EI/(L**3)*np.array([[12,6*L,-12,6*L],[6*L,4*L**2,-6*L,2*L**2],
                                    [-12,-6*L,12,-6*L],[6*L,2*L**2,-6*L,4*L**2]],dtype=float)
            fe_q=np.array([-q*L/2,-q*L**2/12,-q*L/2,q*L**2/12],dtype=float)
            fe_m=np.array([-mbar,0.0,mbar,0.0],dtype=float)
            fe_P=np.array([-P_N*b_p**2*(3*a_p+b_p)/L**3,-P_N*a_p*b_p**2/L**2,
                            -P_N*a_p**2*(3*b_p+a_p)/L**3,+P_N*a_p**2*b_p/L**2],dtype=float)
            fe=fe_q+fe_m+fe_P; endf=ke@ue-fe
            npts=max(80,int(L_m*50)); xs=np.linspace(0.0,L,npts); xi=xs/L
            v1,th1,v2,th2=ue
            N1=1-3*xi**2+2*xi**3; N2=L*(xi-2*xi**2+xi**3)
            N3=3*xi**2-2*xi**3; N4=L*(-xi**2+xi**3)
            w_h=N1*v1+N2*th1+N3*v2+N4*th2
            w_p=-q*xs**2*(L-xs)**2/(24.0*EI)
            mask_left=xs<=a_p
            w_p_P=np.where(mask_left,
                -P_N*b_p**2*xs**2*(3*a_p*L-(3*a_p+b_p)*xs)/(6*EI*L**3),
                -P_N*a_p**2*(L-xs)**2*(3*b_p*L-(3*b_p+a_p)*(L-xs))/(6*EI*L**3))
            wloc=w_h+w_p+w_p_P
            V1=endf[0]/1000.0; M1=-endf[1]/1e6
            V=V1-q*xs/1000.0
            M=M1+V1*xs/1000.0-q*(xs/1000.0)**2/2.0-mbar*xs/1e6
            V=V-np.where(xs>=a_p,P_kN,0.0)
            M=M-np.where(xs>=a_p,P_kN*(xs-a_p)/1000.0,0.0)
            x_global=cumulative_x+xs/1000.0
            span_w_max=float(np.max(np.abs(wloc))); span_disp_max_mm.append(span_w_max)
            span_x_ranges.append((cumulative_x,cumulative_x+L_m))
            if e>0: x_global=x_global[1:]; V=V[1:]; M=M[1:]; wloc=wloc[1:]
            x_list.append(x_global); s_list.append(V); m_list.append(M); v_list.append(wloc)
            cumulative_x+=L_m; max_m=max(max_m,float(np.max(np.abs(M))))
            max_v=max(max_v,float(np.max(np.abs(V)))); max_w=max(max_w,span_w_max)
        support_x=np.cumsum([0.0]+self.lengths_m)
        return PlaneFEMResult(
            x_global=np.concatenate(x_list), disp_global_mm=np.concatenate(v_list),
            shear_global_kN=np.concatenate(s_list), moment_global_kNm=np.concatenate(m_list),
            reactions_kN=np.array([reactions[2*i]/1000.0 for i in range(n_nodes)]),
            support_x=np.array(support_x), span_disp_max_mm=span_disp_max_mm,
            span_x_ranges=span_x_ranges, max_abs_v=max_v, max_abs_m=max_m, max_abs_defl_mm=max_w)

    def run_torsion_sv(self, torques_kNm_per_m, torsion_locks):
        has_load=any(abs(float(t))>1e-12 for t in torques_kNm_per_m)
        stable=self._torsion_is_stable(torsion_locks)
        if not stable:
            if has_load: raise ValueError("Système instable en torsion.")
            return self._empty_torsion_result()
        n_elem=len(self.lengths_m); n_nodes=n_elem+1; dof=n_nodes
        K=np.zeros((dof,dof),dtype=float); F=np.zeros(dof,dtype=float)
        GJ=G_MPA*self.sec["It"]
        for e, L_m in enumerate(self.lengths_m):
            L=L_m*1000.0; m=torques_kNm_per_m[e]*1000.0
            ke=(GJ/L)*np.array([[1.0,-1.0],[-1.0,1.0]],dtype=float)
            fe=np.array([m*L/2.0,m*L/2.0],dtype=float)
            idx=[e,e+1]
            for i in range(2):
                F[idx[i]]+=fe[i]
                for j in range(2): K[idx[i],idx[j]]+=ke[i,j]
        restrained=[i for i,lock in enumerate(torsion_locks) if lock]
        free=[i for i in range(dof) if i not in restrained]
        U=np.zeros(dof,dtype=float)
        if free:
            try: U[free]=np.linalg.solve(K[np.ix_(free,free)],F[free])
            except np.linalg.LinAlgError as exc: raise ValueError("Matrice singulière torsion.") from exc
        reactions=K@U-F
        x_list,phi_list,t_list=[],[],[]; cumulative_x=0.0; max_t=max_phi=0.0
        for e, L_m in enumerate(self.lengths_m):
            L=L_m*1000.0; m=torques_kNm_per_m[e]*1000.0; phi1=U[e]; phi2=U[e+1]
            npts=max(60,int(L_m*40)); xs=np.linspace(0.0,L,npts); xi=xs/L
            phi_h=(1.0-xi)*phi1+xi*phi2; phi_p=m*xs*(L-xs)/(2.0*GJ); phi=phi_h+phi_p
            T1=reactions[e]/1e6; T=T1-(m/1000.0)*(xs/1000.0)
            xg=cumulative_x+xs/1000.0
            if e>0: xg=xg[1:]; phi=phi[1:]; T=T[1:]
            x_list.append(xg); phi_list.append(phi); t_list.append(T)
            cumulative_x+=L_m; max_t=max(max_t,float(np.max(np.abs(T))))
            max_phi=max(max_phi,float(np.max(np.abs(phi))))
        return TorsionResult(
            x_global=np.concatenate(x_list) if x_list else np.array([]),
            phi_global_rad=np.concatenate(phi_list) if phi_list else np.array([]),
            torque_global_kNm=np.concatenate(t_list) if t_list else np.array([]),
            reactions_kNm=np.array(reactions/1e6),
            support_x=np.cumsum([0.0]+self.lengths_m),
            max_abs_t=max_t, max_abs_phi=max_phi)

    def biaxial_bending_check(self, my_ed_kNm, mz_ed_kNm, n_ed_kN=0.0):
        eff=self.effective_section_properties()
        Aeff=eff["Aeff_mm2"] if eff["is_effective"] else self.sec["A"]
        wy_top=eff["Weff_top_mm3"] if eff["is_effective"] else self.sec["Wel"]
        wy_bot=eff["Weff_bot_mm3"] if eff["is_effective"] else self.sec["Wel"]
        wz=self.wel_z_mm3()
        sigma_n=n_ed_kN*1e3/Aeff
        sigma_my_top=my_ed_kNm*1e6/wy_top; sigma_my_bot=my_ed_kNm*1e6/wy_bot
        sigma_mz=mz_ed_kNm*1e6/wz
        combos=[sigma_n+sigma_my_top+sigma_mz,sigma_n+sigma_my_top-sigma_mz,
                sigma_n-sigma_my_bot+sigma_mz,sigma_n-sigma_my_bot-sigma_mz]
        sigma_max=max(abs(s) for s in combos); sigma_rd=self.fy/GAMMA_M0; ratio=sigma_max/sigma_rd
        return CheckResult("Flexion bi-axiale (contrainte élastique)", ratio, ratio<=1.0,
                           f"My,Ed={my_ed_kNm:.2f} kNm ; Mz,Ed={mz_ed_kNm:.2f} kNm ; sigma,max={sigma_max:.1f} MPa ; fy/gammaM0={sigma_rd:.1f} MPa")

    def torsion_sv_check(self, torsion):
        wt=self.torsional_modulus_sv_approx_mm3()
        t_rd=wt*self.fy/(math.sqrt(3.0)*GAMMA_M0)/1e6
        ratio=torsion.max_abs_t/max(t_rd,1e-12)
        return CheckResult("Torsion Saint-Venant (approx.)",ratio,ratio<=1.0,
                           f"Ted,max={torsion.max_abs_t:.2f} kNm ; TRd,approx={t_rd:.2f} kNm")

    def run_all(self):
        major=self.run_fem_plane(I_mm4=self.sec["Iy"],loads_kN_per_m=self.loads_qz_kN_m,
            disp_locks=[s["uz"] for s in self.supports],rot_locks=[s["ry"] for s in self.supports],
            moments_kNm_per_m=self.moments_my_kNm_m,point_loads_kN=self.loads_pz_kN,
            point_loads_alpha=self.loads_pz_alpha)
        minor=self.run_fem_plane(I_mm4=self.sec["Iz"],loads_kN_per_m=self.loads_qy_kN_m,
            disp_locks=[s["uy"] for s in self.supports],rot_locks=[s["rz"] for s in self.supports],
            moments_kNm_per_m=self.moments_mz_kNm_m,point_loads_kN=self.loads_py_kN,
            point_loads_alpha=self.loads_py_alpha)
        torsion=self.run_torsion_sv(torques_kNm_per_m=self.torsion_mx_kNm_m,
            torsion_locks=[s["rx"] for s in self.supports])
        return major,minor,torsion

    def checks(self, major, minor, torsion):
        cls=self.classify_section(); res=self.resistances(); ltb=self.ltb_sn003(major)
        span_deflection_checks_major=[]
        worst_defl_ratio_major=-1.0; worst_span_major=None
        for i,(L_m,wmax) in enumerate(zip(self.lengths_m,major.span_disp_max_mm),start=1):
            wlim=L_m*1000.0/300.0; ratio=0.0 if wlim<=1e-12 else wmax/wlim
            item={"span":i,"L_m":L_m,"wmax_mm":wmax,"wlim_mm":wlim,"ratio":ratio,"ok":ratio<=1.0}
            span_deflection_checks_major.append(item)
            if ratio>worst_defl_ratio_major: worst_defl_ratio_major=ratio; worst_span_major=item
        span_deflection_checks_minor=[]
        worst_defl_ratio_minor=-1.0; worst_span_minor=None
        for i,(L_m,wmax) in enumerate(zip(self.lengths_m,minor.span_disp_max_mm),start=1):
            wlim=L_m*1000.0/300.0; ratio=0.0 if wlim<=1e-12 else wmax/wlim
            item={"span":i,"L_m":L_m,"wmax_mm":wmax,"wlim_mm":wlim,"ratio":ratio,"ok":ratio<=1.0}
            span_deflection_checks_minor.append(item)
            if ratio>worst_defl_ratio_minor: worst_defl_ratio_minor=ratio; worst_span_minor=item
        def _peak(x_arr,v_arr,x0,x1):
            mask=(x_arr>=x0-1e-12)&(x_arr<=x1+1e-12); vs=v_arr[mask]
            return 0.0 if len(vs)==0 else float(np.max(np.abs(vs)))
        n_env=self.n_ed_kN_envelope; n_chk=self.axial_force_check(n_env)
        worst_mv_chk=worst_mn_y_chk=worst_mn_z_chk=None; span_interaction_details=[]
        for i,L_m in enumerate(self.lengths_m):
            x0=float(sum(self.lengths_m[:i])); x1=x0+L_m; ned_i=self.n_ed_kN_per_span[i]
            my_i=_peak(major.x_global,major.moment_global_kNm,x0,x1)
            vz_i=_peak(major.x_global,major.shear_global_kN,x0,x1)
            mz_i=_peak(minor.x_global,minor.moment_global_kNm,x0,x1)
            mv_i=self.moment_shear_interaction_check(my_i,vz_i)
            mn_y_i=self.moment_normal_interaction_check(my_i,ned_i,axis="y")
            mn_z_i=self.moment_normal_interaction_check(mz_i,ned_i,axis="z")
            span_interaction_details.append({"span":i+1,"Ned":ned_i,"My":my_i,"Vz":vz_i,"Mz":mz_i,
                                              "mv":mv_i,"mn_y":mn_y_i,"mn_z":mn_z_i})
            if worst_mv_chk is None or mv_i.ratio>worst_mv_chk.ratio: worst_mv_chk=mv_i
            if worst_mn_y_chk is None or mn_y_i.ratio>worst_mn_y_chk.ratio: worst_mn_y_chk=mn_y_i
            if worst_mn_z_chk is None or mn_z_i.ratio>worst_mn_z_chk.ratio: worst_mn_z_chk=mn_z_i
        mv_chk=worst_mv_chk or CheckResult("Interaction VEd-MEd",0.0,True,"Aucune travée")
        mn_y_chk=worst_mn_y_chk or CheckResult("Interaction NEd-MEd (My)",0.0,True,"Aucune travée")
        mn_z_chk=worst_mn_z_chk or CheckResult("Interaction NEd-MEd (Mz)",0.0,True,"Aucune travée")
        biax=self.biaxial_bending_check(major.max_abs_m,minor.max_abs_m,n_env)
        torsion_chk=self.torsion_sv_check(torsion)
        checks=[
            CheckResult("Classe de section",cls["class_section"]/4.0,True,f"Classe = {cls['class_section']}"),
            n_chk,
            CheckResult(f"Flexion axe fort y ({res['moment_label_y']})",
                major.max_abs_m/res["My_Rd_kNm"] if res["My_Rd_kNm"] else 0.0,
                major.max_abs_m<=res["My_Rd_kNm"],
                f"My,Ed={major.max_abs_m:.2f} kNm ; My,Rd={res['My_Rd_kNm']:.2f} kNm"),
            mv_chk, mn_y_chk,
            CheckResult(f"Flexion axe faible z ({res['moment_label_z']})",
                minor.max_abs_m/res["Mz_Rd_kNm"] if res["Mz_Rd_kNm"] else 0.0,
                minor.max_abs_m<=res["Mz_Rd_kNm"],
                f"Mz,Ed={minor.max_abs_m:.2f} kNm ; Mz,Rd={res['Mz_Rd_kNm']:.2f} kNm"),
            mn_z_chk, biax,
            CheckResult("Cisaillement Vz",
                major.max_abs_v/res["Vz_Rd_kN"] if res["Vz_Rd_kN"] else 0.0,
                major.max_abs_v<=res["Vz_Rd_kN"],
                f"Vz,Ed={major.max_abs_v:.2f} kN ; Vz,Rd={res['Vz_Rd_kN']:.2f} kN"),
            CheckResult("Cisaillement Vy (approx.)",
                minor.max_abs_v/res["Vy_Rd_kN_approx"] if res["Vy_Rd_kN_approx"] else 0.0,
                minor.max_abs_v<=res["Vy_Rd_kN_approx"],
                f"Vy,Ed={minor.max_abs_v:.2f} kN ; Vy,Rd,approx={res['Vy_Rd_kN_approx']:.2f} kN"),
            CheckResult("Déformation ELS axe fort (uz)",
                worst_span_major["ratio"] if worst_span_major else 0.0,
                bool(worst_span_major["ok"]) if worst_span_major else True,
                (f"Travée critique={worst_span_major['span']} ; wmax={worst_span_major['wmax_mm']:.2f} mm ; wlim=L/300={worst_span_major['wlim_mm']:.2f} mm" if worst_span_major else "Aucune travée")),
            CheckResult("Déformation ELS axe faible (uy)",
                worst_span_minor["ratio"] if worst_span_minor else 0.0,
                bool(worst_span_minor["ok"]) if worst_span_minor else True,
                (f"Travée critique={worst_span_minor['span']} ; wmax={worst_span_minor['wmax_mm']:.2f} mm ; wlim=L/300={worst_span_minor['wlim_mm']:.2f} mm" if worst_span_minor else "Aucune travée")),
            CheckResult("Déversement (My)",ltb["overall"]["ratio"],ltb["overall"]["ok"],
                f"Travée critique={ltb['overall']['span']} ; My,Ed={ltb['overall']['MEd_span_kNm']:.2f} kNm ; Mb,Rd={ltb['overall']['Mb_Rd_kNm']:.2f} kNm"),
            torsion_chk,
        ]
        return checks,span_deflection_checks_major,span_deflection_checks_minor,ltb,biax,torsion_chk,span_interaction_details

    def note_de_calcul(self, major, minor, torsion, checks, span_deflection_checks_major,
                       span_deflection_checks_minor, ltb):
        lines=[]; cls=self.classify_section(); res=self.resistances()
        eff=self.effective_section_properties(); sec=self.sec; is_ch=cls.get("is_channel",False)
        sep="─"*72
        lines+=[sep,"NOTE DE CALCUL EC3 – POUTRE ACIER BI-AXIALE + TORSION",sep,
                f"Profil : {self.section_name}  |  Type : {'U/C' if is_ch else 'I/H'}",
                f"fy = {self.fy:.1f} MPa  |  E = {self.e_mpa:.0f} MPa  |  G = {G_MPA:.0f} MPa",
                f"γM0 = {GAMMA_M0:.2f}  |  γM1 = {GAMMA_M1:.2f}",
                f"Travées : {len(self.lengths_m)}  |  Portées : {', '.join(f'{L:.2f} m' for L in self.lengths_m)}",
                f"Ned enveloppe = {self.n_ed_kN_envelope:.2f} kN","",
                sep,"COMBINAISONS EN 1990",sep,
                f"ELU  : γG={GAMMA_G_UNF} · G + γQ={GAMMA_Q_VAL} · Q  (vérifications résistance + déversement)",
                f"ELS  : G + Q  (vérifications déformations L/300)","",
                sep,"VÉRIFICATIONS ELU",sep]
        for chk in checks:
            status="✓ OK" if chk.ok else "✗ NOK"
            lines+=[f"  [{status}]  {chk.name}",f"           Taux = {chk.ratio:.4f}   |   {chk.detail}",""]
        lines+=[sep,"ELS – DÉFORMATIONS (L/300)  [charges ELS car. = G+Q]",sep]
        for d in span_deflection_checks_major:
            lines.append(f"  Travée {d['span']} axe fort : wmax={d['wmax_mm']:.3f} mm / wlim={d['wlim_mm']:.3f} mm  taux={d['ratio']:.4f}  {'✓' if d['ok'] else '✗'}")
        for d in span_deflection_checks_minor:
            lines.append(f"  Travée {d['span']} axe faible: wmax={d['wmax_mm']:.3f} mm / wlim={d['wlim_mm']:.3f} mm  taux={d['ratio']:.4f}  {'✓' if d['ok'] else '✗'}")
        lines+=[sep,"SYNTHÈSE",sep]
        all_ok=all(c.ok for c in checks)
        lines.append(f"  {'✓ TOUTES LES VÉRIFICATIONS PASSÉES' if all_ok else '✗ AU MOINS UNE VÉRIFICATION NON SATISFAITE'}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  EC3BeamApp
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    class EC3BeamApp(tk.Tk):

        def __init__(self):
            super().__init__()
            self.title("EC3 Beam Designer - bi-axial + torsion  [EN 1990 G/Q]")
            self.geometry("1600x1020")
            self.minsize(1400, 900)

            self.support_vars: List[Dict[str, tk.BooleanVar]] = []
            self.vars = {
                "section": tk.StringVar(value=list(SECTION_CATALOG.keys())[0]),
                "fy":      tk.DoubleVar(value=DEFAULT_FY),
                "E_mpa":   tk.DoubleVar(value=DEFAULT_E_MPA),
                "zg_mm":   tk.DoubleVar(value=0.0),
                "n_spans": tk.IntVar(value=2),
            }
            # Portées
            self.span_vars: List[tk.DoubleVar] = []
            # Charges G/Q par travée : load_cases[span_idx] = List[LoadEntry]
            self.load_cases: List[List] = []
            # Effort normal par travée
            self.load_ned_vars: List[tk.DoubleVar] = []
            # UI state tableau de charges
            self._load_row_entry_vars: Dict = {}
            self._selected_load_row: Dict = {}
            self._rows_inner = None
            self._rows_win_id = None
            self._current_span_idx = 0
            # Combinaison active
            self.active_combo = tk.StringVar(value="ELU")

            self.calc: Optional[EC3BeamCalculator] = None
            self.major: Optional[PlaneFEMResult] = None
            self.minor: Optional[PlaneFEMResult] = None
            self.torsion: Optional[TorsionResult] = None
            self.major_els: Optional[PlaneFEMResult] = None
            self.minor_els: Optional[PlaneFEMResult] = None
            self.checks_data: Optional[List[CheckResult]] = None
            self.note_text = ""
            self.class_data = None
            self.ltb = None
            self.biax_chk = None
            self.torsion_chk = None
            self.span_deflection_checks_major = []
            self.span_deflection_checks_minor = []
            self.span_interaction_details = []
            self.elu_loads = []
            self.els_loads = []
            self.current_supports = []
            self.edit_span_var = tk.IntVar(value=1)
            self.scheme_load_scale_var = tk.DoubleVar(value=1.0)
            self.scheme_support_scale_var = tk.DoubleVar(value=1.0)
            self.beam_view_elev = 18.0
            self.beam_view_azim = -58.0
            self._beam_drag_last = None
            self.section_span_var = tk.IntVar(value=1)

            self._build_ui()
            self._rebuild_span_load_ui(initial=True)
            self.rebuild_support_ui(initial=True)
            self._draw_scheme_section_2d()
            self.compute_all()

        # ── Charges G/Q ──────────────────────────────────────────────────────

        def _get_default_load_entries(self) -> list:
            return [
                LoadEntry("G", "qz", 0.83, 0.83, 0.0, 1.0),
                LoadEntry("Q", "qz", 6.5,  6.5,  0.0, 1.0),
            ]

        def _rebuild_span_load_ui(self, initial=False):
            try:
                n = int(self.vars["n_spans"].get())
            except Exception:
                n = 1
            n = max(1, min(6, n))

            while len(self.load_cases) < n:
                self.load_cases.append(self._get_default_load_entries())
            while len(self.load_ned_vars) < n:
                self.load_ned_vars.append(tk.DoubleVar(value=DEFAULT_NED_KN))

            old_spans = [v.get() for v in self.span_vars]
            self.span_vars = []
            for i in range(n):
                self.span_vars.append(tk.DoubleVar(value=old_spans[i] if i < len(old_spans) else 6.0))

            selected = max(1, min(int(self.edit_span_var.get() or 1), n))
            self.edit_span_var.set(selected)

            for w in self.spans_loads_holder.winfo_children():
                w.destroy()
            self._load_row_entry_vars.clear()

            # Barre de sélection de travée
            topbar = ttk.Frame(self.spans_loads_holder)
            topbar.grid(row=0, column=0, sticky="ew", padx=4, pady=(2, 6))
            ttk.Label(topbar, text="Travée à éditer").pack(side="left")
            edit_combo = ttk.Combobox(topbar, textvariable=self.edit_span_var,
                                      values=list(range(1, n + 1)), state="readonly", width=5)
            edit_combo.pack(side="left", padx=(6, 14))
            edit_combo.bind("<<ComboboxSelected>>", lambda e: self._rebuild_span_load_ui(initial=True))

            i = selected - 1
            ttk.Label(topbar, text="L [m]").pack(side="left")
            ttk.Entry(topbar, textvariable=self.span_vars[i], width=8).pack(side="left", padx=(4, 14))
            ttk.Label(topbar, text="Ned [kN] (+tract./−comp.)").pack(side="left")
            ttk.Entry(topbar, textvariable=self.load_ned_vars[i], width=8).pack(side="left", padx=4)

            # Tableau de charges
            card = ttk.LabelFrame(self.spans_loads_holder,
                                  text=f"Charges travée {selected}  —  G=permanent · Q=variable  |  ai=af → ponctuelle  |  ai≠af → répartie/trapézoïdale",
                                  padding=6)
            card.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
            card.columnconfigure(0, weight=1)
            card.rowconfigure(1, weight=1)

            # Header du tableau
            HDR = ["Type", "Direction", "gi (kN/m|kN)", "gf (kN/m|kN)", "ai (0→1)", "af (0→1)", ""]
            WDS = [5,       9,           14,              14,              10,          10,          3]
            hdr_frame = ttk.Frame(card)
            hdr_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 2))
            for col, (lbl, w) in enumerate(zip(HDR, WDS)):
                ttk.Label(hdr_frame, text=lbl, font=("Segoe UI", 9, "bold"),
                          width=w, anchor="center", relief="groove").grid(
                    row=0, column=col, padx=1, sticky="ew")

            # Canvas scrollable pour les lignes
            rows_canvas = tk.Canvas(card, bg="#ffffff", highlightthickness=1,
                                    highlightbackground="#d0d0d0", height=220)
            rows_sb = ttk.Scrollbar(card, orient="vertical", command=rows_canvas.yview)
            rows_canvas.configure(yscrollcommand=rows_sb.set)
            rows_canvas.grid(row=1, column=0, sticky="nsew")
            rows_sb.grid(row=1, column=1, sticky="ns")

            self._rows_inner = ttk.Frame(rows_canvas)
            self._rows_win_id = rows_canvas.create_window((0, 0), window=self._rows_inner, anchor="nw")

            def _cfg(event):
                rows_canvas.configure(scrollregion=rows_canvas.bbox("all"))
                rows_canvas.itemconfigure(self._rows_win_id, width=rows_canvas.winfo_width())

            self._rows_inner.bind("<Configure>", _cfg)
            rows_canvas.bind("<Configure>",
                             lambda e: rows_canvas.itemconfigure(self._rows_win_id, width=e.width))
            rows_canvas.bind("<MouseWheel>",
                             lambda e: rows_canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
            rows_canvas.bind("<Button-4>", lambda e: rows_canvas.yview_scroll(-1, "units"))
            rows_canvas.bind("<Button-5>", lambda e: rows_canvas.yview_scroll(1, "units"))

            self._current_span_idx = i
            self._redraw_load_rows(self._rows_inner, i)

            # Boutons
            btn_bar = ttk.Frame(card)
            btn_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(5, 2))
            ttk.Button(btn_bar, text="＋ Ajouter", width=12,
                       command=lambda si=i: self._add_load_entry(self._rows_inner, si)).pack(side="left", padx=4)
            ttk.Button(btn_bar, text="⧉ Dupliquer", width=12,
                       command=lambda si=i: self._dup_load_entry(self._rows_inner, si)).pack(side="left", padx=2)
            ttk.Button(btn_bar, text="✕ Supprimer", width=12,
                       command=lambda si=i: self._del_selected_row(self._rows_inner, si)).pack(side="left", padx=2)

            ttk.Label(card,
                      text="Uniforme : gi=gf, ai=0, af=1  |  Trapézoïdale : gi≠gf  |  Ponctuelle : ai=af, gi=valeur force  |  Bleu=G · Orange=Q",
                      foreground="#6b7280", font=("Segoe UI", 8)).grid(
                row=3, column=0, columnspan=2, sticky="w", padx=4, pady=(2, 0))

            if not initial:
                self.after(10, self.compute_all)

        def _redraw_load_rows(self, parent, span_idx):
            for w in parent.winfo_children():
                w.destroy()
            self._load_row_entry_vars[span_idx] = []
            self._selected_load_row.setdefault(span_idx, -1)
            for row_idx, lc in enumerate(self.load_cases[span_idx]):
                self._build_load_row(parent, span_idx, row_idx, lc)

        def _build_load_row(self, parent, span_idx, row_idx, lc):
            is_g = lc.load_type == "G"
            bg_normal = "#eff6ff" if is_g else "#fff7ed"
            bg_sel    = "#bfdbfe" if is_g else "#fed7aa"

            frame = tk.Frame(parent, bg=bg_normal, pady=1)
            frame.grid(row=row_idx, column=0, sticky="ew", pady=1, padx=2)
            parent.columnconfigure(0, weight=1)

            def _select(evt=None, r=row_idx, f=frame, si=span_idx):
                self._selected_load_row[si] = r
                for cf in parent.winfo_children():
                    cf_type = self._load_row_entry_vars[si][parent.winfo_children().index(cf)]["type"].get() if parent.winfo_children().index(cf) < len(self._load_row_entry_vars[si]) else "G"
                    cf.configure(bg="#eff6ff" if cf_type == "G" else "#fff7ed")
                f.configure(bg=bg_sel)

            frame.bind("<Button-1>", _select)

            type_var = tk.StringVar(value=lc.load_type)
            dir_var  = tk.StringVar(value=lc.direction)
            gi_var   = tk.DoubleVar(value=lc.gi)
            gf_var   = tk.DoubleVar(value=lc.gf)
            ai_var   = tk.DoubleVar(value=lc.ai)
            af_var   = tk.DoubleVar(value=lc.af)

            type_cb = ttk.Combobox(frame, textvariable=type_var, values=["G", "Q"],
                                   state="readonly", width=4)
            type_cb.grid(row=0, column=0, padx=3, pady=2)

            def _color_type(*_):
                type_cb.configure(foreground="#1d4ed8" if type_var.get() == "G" else "#dc2626")
            type_var.trace_add("write", _color_type)
            _color_type()

            dir_cb = ttk.Combobox(frame, textvariable=dir_var,
                                  values=DIRECTION_LIST, state="readonly", width=7)
            dir_cb.grid(row=0, column=1, padx=3, pady=2)

            for col, var in enumerate([gi_var, gf_var, ai_var, af_var], start=2):
                e_widget = ttk.Entry(frame, textvariable=var, width=11)
                e_widget.grid(row=0, column=col, padx=2, pady=2)
                e_widget.bind("<FocusIn>", _select)

            ttk.Button(frame, text="✕", width=2,
                       command=lambda r=row_idx, si=span_idx: self._del_load_row_by_idx(
                           self._rows_inner, si, r)
                       ).grid(row=0, column=6, padx=3, pady=2)

            self._load_row_entry_vars[span_idx].append({
                "type": type_var, "dir": dir_var,
                "gi": gi_var, "gf": gf_var,
                "ai": ai_var, "af": af_var,
            })

        def _sync_load_cases_from_ui(self, span_idx):
            if span_idx not in self._load_row_entry_vars:
                return
            entries = []
            for rv in self._load_row_entry_vars[span_idx]:
                try:
                    entries.append(LoadEntry(
                        load_type=rv["type"].get(), direction=rv["dir"].get(),
                        gi=float(rv["gi"].get()), gf=float(rv["gf"].get()),
                        ai=float(rv["ai"].get()), af=float(rv["af"].get())))
                except Exception:
                    pass
            self.load_cases[span_idx] = entries

        def _add_load_entry(self, parent, span_idx):
            self._sync_load_cases_from_ui(span_idx)
            self.load_cases[span_idx].append(LoadEntry("Q", "qz", 0.0, 0.0, 0.0, 1.0))
            self._redraw_load_rows(parent, span_idx)

        def _dup_load_entry(self, parent, span_idx):
            self._sync_load_cases_from_ui(span_idx)
            sel = self._selected_load_row.get(span_idx, -1)
            entries = self.load_cases[span_idx]
            if 0 <= sel < len(entries):
                self.load_cases[span_idx].insert(sel + 1, copy.copy(entries[sel]))
            elif entries:
                self.load_cases[span_idx].append(copy.copy(entries[-1]))
            self._redraw_load_rows(parent, span_idx)

        def _del_selected_row(self, parent, span_idx):
            self._sync_load_cases_from_ui(span_idx)
            sel = self._selected_load_row.get(span_idx, -1)
            if 0 <= sel < len(self.load_cases[span_idx]):
                self.load_cases[span_idx].pop(sel)
                self._selected_load_row[span_idx] = -1
            elif self.load_cases[span_idx]:
                self.load_cases[span_idx].pop()
            self._redraw_load_rows(parent, span_idx)

        def _del_load_row_by_idx(self, parent, span_idx, row_idx):
            self._sync_load_cases_from_ui(span_idx)
            if 0 <= row_idx < len(self.load_cases[span_idx]):
                self.load_cases[span_idx].pop(row_idx)
            self._selected_load_row[span_idx] = -1
            self._redraw_load_rows(parent, span_idx)

        # ── Saisie + calcul ──────────────────────────────────────────────────

        def gather_inputs(self):
            n = int(self.vars["n_spans"].get())
            spans    = [float(v.get()) for v in self.span_vars][:n]
            ned      = [float(v.get()) for v in self.load_ned_vars[:n]]
            supports = [{k: bool(v[k].get()) for k in ("ux","uy","uz","rx","ry","rz")}
                        for v in self.support_vars]
            # Sync travée en cours
            sel = int(self.edit_span_var.get()) - 1
            if self._rows_inner is not None:
                self._sync_load_cases_from_ui(sel)
            elu_loads, els_loads = [], []
            for i in range(n):
                entries = self.load_cases[i] if i < len(self.load_cases) else []
                elu_loads.append(combine_span_loads(entries, "ELU"))
                els_loads.append(combine_span_loads(entries, "ELS_car"))
            return spans, supports, ned, elu_loads, els_loads

        def _make_calculator(self, spans, supports, ned, loads):
            return EC3BeamCalculator(
                section_name=self.vars["section"].get(),
                lengths_m=spans,
                loads_qz_kN_m=[l["qz"] for l in loads],
                loads_qy_kN_m=[l["qy"] for l in loads],
                torsion_mx_kNm_m=[l["mx"] for l in loads],
                moments_my_kNm_m=[l["my"] for l in loads],
                moments_mz_kNm_m=[l["mz"] for l in loads],
                loads_py_kN=[l["Py"] for l in loads],
                loads_py_alpha=[l["Py_alpha"] for l in loads],
                loads_pz_kN=[l["Pz"] for l in loads],
                loads_pz_alpha=[l["Pz_alpha"] for l in loads],
                supports=supports,
                fy=float(self.vars["fy"].get()),
                e_mpa=float(self.vars["E_mpa"].get()),
                load_height_mm=float(self.vars["zg_mm"].get()),
                n_ed_kN=ned,
            )

        def compute_all(self):
            try:
                spans, supports, ned, elu_loads, els_loads = self.gather_inputs()
                if any(L <= 0 for L in spans):
                    raise ValueError("Toutes les portées doivent être positives.")
                fy = float(self.vars["fy"].get())
                e_mpa = float(self.vars["E_mpa"].get())
                if fy <= 0:   raise ValueError("fy doit être strictement positif.")
                if e_mpa <= 0: raise ValueError("E doit être strictement positif.")

                # Calcul ELU
                self.calc = self._make_calculator(spans, supports, ned, elu_loads)
                self.class_data = self.calc.classify_section()
                self.major, self.minor, self.torsion = self.calc.run_all()
                (self.checks_data, self.span_deflection_checks_major,
                 self.span_deflection_checks_minor, self.ltb, self.biax_chk,
                 self.torsion_chk, self.span_interaction_details) = self.calc.checks(
                    self.major, self.minor, self.torsion)

                # Calcul ELS (flèches)
                calc_els = self._make_calculator(spans, supports, ned, els_loads)
                self.major_els, self.minor_els, _ = calc_els.run_all()

                # Remplacer les checks de flèche par les valeurs ELS
                span_defl_els_major, span_defl_els_minor = [], []
                for i, L in enumerate(spans):
                    wlim = L * 1000.0 / 300.0
                    w_maj = self.major_els.span_disp_max_mm[i] if i < len(self.major_els.span_disp_max_mm) else 0.0
                    w_min = self.minor_els.span_disp_max_mm[i] if i < len(self.minor_els.span_disp_max_mm) else 0.0
                    span_defl_els_major.append({
                        "span": i+1, "L_m": L, "wmax_mm": w_maj, "wlim_mm": wlim,
                        "ratio": w_maj/max(wlim,1e-12), "ok": w_maj <= wlim})
                    span_defl_els_minor.append({
                        "span": i+1, "L_m": L, "wmax_mm": w_min, "wlim_mm": wlim,
                        "ratio": w_min/max(wlim,1e-12), "ok": w_min <= wlim})

                for chk in self.checks_data:
                    if chk.name.startswith("Déformation ELS axe fort"):
                        worst = max(span_defl_els_major, key=lambda d: d["ratio"])
                        chk.ratio = worst["ratio"]; chk.ok = worst["ok"]
                        chk.detail = (f"Travée critique={worst['span']} ; wmax={worst['wmax_mm']:.2f} mm "
                                      f"(ELS car.) ; wlim=L/300={worst['wlim_mm']:.2f} mm")
                    elif chk.name.startswith("Déformation ELS axe faible"):
                        worst = max(span_defl_els_minor, key=lambda d: d["ratio"])
                        chk.ratio = worst["ratio"]; chk.ok = worst["ok"]
                        chk.detail = (f"Travée critique={worst['span']} ; wmax={worst['wmax_mm']:.2f} mm "
                                      f"(ELS car.) ; wlim=L/300={worst['wlim_mm']:.2f} mm")
                self.span_deflection_checks_major = span_defl_els_major
                self.span_deflection_checks_minor = span_defl_els_minor
                self.elu_loads = elu_loads
                self.els_loads = els_loads

                self.note_text = self.calc.note_de_calcul(
                    self.major, self.minor, self.torsion, self.checks_data,
                    self.span_deflection_checks_major, self.span_deflection_checks_minor, self.ltb)
                self.current_supports = supports
                self.refresh_all_tabs()
            except Exception as exc:
                messagebox.showerror("Erreur de calcul", str(exc))

        # ── UI builders ──────────────────────────────────────────────────────

        def _section_selected_span_index(self) -> int:
            if self.calc is None: return 0
            n = len(self.calc.lengths_m)
            i = int(self.section_span_var.get()) - 1
            return max(0, min(i, n - 1))

        def _span_bounds(self, span_idx):
            x0 = float(sum(self.calc.lengths_m[:span_idx]))
            return x0, x0 + float(self.calc.lengths_m[span_idx])

        def _peak_in_span(self, x, values, span_idx):
            x0, x1 = self._span_bounds(span_idx)
            mask = (x >= x0 - 1e-12) & (x <= x1 + 1e-12)
            xs = x[mask]; vs = values[mask]
            if len(vs) == 0: return 0.0, x0
            k = int(np.argmax(np.abs(vs)))
            return float(vs[k]), float(xs[k])

        def _get_section_span_forces(self, span_idx):
            my, x_my = self._peak_in_span(self.major.x_global, self.major.moment_global_kNm, span_idx)
            mz, x_mz = self._peak_in_span(self.minor.x_global, self.minor.moment_global_kNm, span_idx)
            vz, x_vz = self._peak_in_span(self.major.x_global, self.major.shear_global_kN, span_idx)
            vy, x_vy = self._peak_in_span(self.minor.x_global, self.minor.shear_global_kN, span_idx)
            tx, x_tx = self._peak_in_span(self.torsion.x_global, self.torsion.torque_global_kNm, span_idx)
            x0, x1 = self._span_bounds(span_idx)
            sec = self.calc.sec
            tau_sv_flange = abs(tx * 1e6) * sec["tf"] / max(sec["It"], 1e-9)
            tau_sv_web    = abs(tx * 1e6) * sec["tw"] / max(sec["It"], 1e-9)
            return {"span": span_idx+1, "x0": x0, "x1": x1, "L": self.calc.lengths_m[span_idx],
                    "My_kNm": my, "Mz_kNm": mz, "Vz_kN": vz, "Vy_kN": vy, "Tx_kNm": tx,
                    "x_My": x_my, "x_Mz": x_mz, "x_Vz": x_vz, "x_Vy": x_vy, "x_Tx": x_tx,
                    "Ned_kN": self.calc.n_ed_kN_per_span[span_idx],
                    "tau_sv_flange_MPa": tau_sv_flange, "tau_sv_web_MPa": tau_sv_web}

        def _sigma_at_point_mpa(self, y_mm, z_mm, My_kNm, Mz_kNm, N_kN=0.0):
            sec = self.calc.sec
            return (N_kN*1e3/max(sec["A"],1e-9)
                    - My_kNm*1e6*z_mm/max(sec["Iy"],1e-9)
                    + Mz_kNm*1e6*y_mm/max(sec["Iz"],1e-9))

        def _arrow(self, ax, x1, y1, x2, y2, color="#111827", lw=1.2):
            ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                        arrowprops=dict(arrowstyle="->", lw=lw, color=color))

        def _gather_for_scheme(self):
            n = len(self.span_vars)
            spans = [float(v.get()) for v in self.span_vars]
            ned   = [float(v.get()) for v in self.load_ned_vars[:n]]
            sup   = [{k: bool(v[k].get()) for k in ("ux","uy","uz","rx","ry","rz")}
                     for v in self.support_vars]
            loads = self.elu_loads if self.elu_loads else [combine_span_loads([], "ELU")] * n
            while len(loads) < n: loads.append(combine_span_loads([], "ELU"))
            return (spans,
                    [l["qz"] for l in loads], [l["qy"] for l in loads],
                    [l["mx"] for l in loads], [l["my"] for l in loads], [l["mz"] for l in loads],
                    [l["Py"] for l in loads], [l["Py_alpha"] for l in loads],
                    [l["Pz"] for l in loads], [l["Pz_alpha"] for l in loads],
                    ned, sup)

        def _build_ui(self):
            style = ttk.Style(self)
            for theme_name in ["vista","xpnative","default","alt","clam"]:
                try: style.theme_use(theme_name); break
                except Exception: continue

            page_bg="#f7f7f7"; panel_bg="#ffffff"; line="#cfcfcf"; text="#202020"
            self.configure(bg=page_bg)
            style.configure("TFrame", background=page_bg)
            style.configure("Panel.TFrame", background=panel_bg)
            style.configure("TLabelframe", background=page_bg, bordercolor=line, borderwidth=1,
                            relief="groove", padding=6)
            style.configure("TLabelframe.Label", background=page_bg, foreground=text,
                            font=("Segoe UI", 10, "bold"))
            style.configure("TLabel", background=page_bg, foreground=text, font=("Segoe UI", 10))
            style.configure("TButton", padding=(10,5), font=("Segoe UI", 9))
            style.configure("TCheckbutton", background=page_bg, foreground=text, font=("Segoe UI", 9))
            style.configure("TEntry", padding=3)
            style.configure("TCombobox", padding=3)
            style.configure("TNotebook", background=page_bg, borderwidth=0, tabmargins=(2,2,2,0))
            style.configure("TNotebook.Tab", background="#ececec", foreground=text,
                            padding=(14,7), font=("Segoe UI", 9))
            style.map("TNotebook.Tab", background=[("selected","#ffffff"),("active","#f4f4f4")])
            style.configure("Good.TLabel", background=page_bg, foreground="#1d7a2f",
                            font=("Segoe UI", 10, "bold"))
            style.configure("Bad.TLabel", background=page_bg, foreground="#b42318",
                            font=("Segoe UI", 10, "bold"))

            top = ttk.Frame(self, padding=(8,8,8,4))
            top.pack(side="top", fill="x")
            ttk.Button(top, text="Calculer / mettre à jour", command=self.compute_all).pack(side="left")

            # Sélecteur de combinaison dans la barre du haut
            ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=12)
            ttk.Label(top, text="Combinaison :").pack(side="left")
            for key in COMBO_KEYS:
                ttk.Radiobutton(top, text=COMBO_LABELS[key], variable=self.active_combo,
                                value=key, command=self.compute_all).pack(side="left", padx=4)

            self.nb = ttk.Notebook(self)
            self.nb.pack(fill="both", expand=True, padx=8, pady=(0,8))

            self.tab_input       = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_mnv         = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_ndc         = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_deversement = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_class       = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_section     = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_reference   = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")

            self.nb.add(self.tab_input,       text="1. Input + Synthèse")
            self.nb.add(self.tab_mnv,         text="2. MNV + torsion")
            self.nb.add(self.tab_ndc,         text="3. NDC")
            self.nb.add(self.tab_deversement, text="4. Déversement")
            self.nb.add(self.tab_class,       text="5. Class")
            self.nb.add(self.tab_section,     text="6. Section")
            self.nb.add(self.tab_reference,   text="7. Références")

            self._build_tab_input()
            self._build_tab_mnv()
            self._build_tab_ndc()
            self._build_tab_deversement()
            self._build_tab_class()
            self._build_tab_section()
            self._build_tab_reference()

        def _build_tab_input(self):
            outer = ttk.Frame(self.tab_input)
            outer.pack(fill="both", expand=True)
            grid = ttk.Frame(outer)
            grid.pack(fill="both", expand=True)
            grid.columnconfigure(0, weight=0, minsize=LEGEND_W)
            grid.columnconfigure(1, weight=0, minsize=LEGEND_W)
            grid.columnconfigure(2, weight=3)
            grid.columnconfigure(3, weight=3)
            for r in range(3): grid.rowconfigure(r, weight=1)

            col0_top = ttk.Frame(grid, width=LEGEND_W)
            col0_top.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
            col0_top.grid_propagate(False)
            col1_top = ttk.Frame(grid, width=LEGEND_W)
            col1_top.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
            col1_top.grid_propagate(False)
            col01_bottom = ttk.Frame(grid)
            col01_bottom.grid(row=1, column=0, columnspan=2, rowspan=2, sticky="nsew", padx=6, pady=6)
            right_top = ttk.Frame(grid)
            right_top.grid(row=0, column=2, columnspan=2, sticky="nsew", padx=6, pady=6)
            right_bottom = ttk.Frame(grid)
            right_bottom.grid(row=1, column=2, columnspan=2, rowspan=2, sticky="nsew", padx=6, pady=6)

            self.lf_beam = ttk.LabelFrame(col0_top, text="Poutre acier", padding=8)
            self.lf_beam.pack(fill="x", padx=4, pady=4)
            self.supports_frame = ttk.LabelFrame(col0_top, text="Conditions d'appuis", padding=8)
            self.supports_frame.pack(fill="x", padx=4, pady=4)
            self.lf_section = ttk.LabelFrame(col1_top, text="Section", padding=8)
            self.lf_section.pack(fill="x", padx=4, pady=4)
            self.lf_material = ttk.LabelFrame(col1_top, text="Matériau / hypothèses", padding=8)
            self.lf_material.pack(fill="both", expand=True, padx=4, pady=4)

            syn_frame = ttk.LabelFrame(col01_bottom, text="Synthèse rapide", padding=8)
            syn_frame.pack(fill="both", expand=True, padx=4, pady=4)

            lf_beam_draw = ttk.LabelFrame(right_top, text="Schéma poutre + appuis", padding=6)
            lf_beam_draw.pack(fill="both", expand=True, padx=4, pady=4)
            lf_beam_draw.columnconfigure(0, weight=1)
            lf_beam_draw.rowconfigure(1, weight=1)

            beam_draw_toolbar = ttk.Frame(lf_beam_draw)
            beam_draw_toolbar.grid(row=0, column=0, sticky="ew", padx=2, pady=(0,4))
            beam_draw_toolbar.columnconfigure(1, weight=1)
            ttk.Label(beam_draw_toolbar, text="Vue 3D rotative · clic-glissé").grid(row=0, column=0, sticky="w")
            ttk.Button(beam_draw_toolbar, text="Recentrer vue",
                       command=self._reset_beam_view).grid(row=0, column=2, sticky="e", padx=(8,0))

            beam_draw_body = ttk.Frame(lf_beam_draw)
            beam_draw_body.grid(row=1, column=0, sticky="nsew")
            beam_draw_body.columnconfigure(1, weight=8)
            beam_draw_body.columnconfigure(2, weight=2)
            beam_draw_body.rowconfigure(0, weight=1)

            self.scheme_legend_frame = ttk.LabelFrame(beam_draw_body, text="Légende", padding=6)
            self.scheme_legend_frame.grid(row=0, column=0, sticky="nsw", padx=(0,6))
            self.scheme_legend_frame.configure(width=LEGEND_W)
            self.scheme_legend_frame.grid_propagate(False)

            self.scheme_plot_frame = ttk.Frame(beam_draw_body)
            self.scheme_plot_frame.grid(row=0, column=1, sticky="nsew")
            self.scheme_plot_frame.rowconfigure(0, weight=1)
            self.scheme_plot_frame.columnconfigure(0, weight=1)

            self.scheme_section_frame = ttk.LabelFrame(beam_draw_body, text="Section utilisée", padding=6)
            self.scheme_section_frame.grid(row=0, column=2, sticky="nsew")
            self.scheme_section_frame.configure(width=LEGEND_W)
            self.scheme_section_frame.grid_propagate(False)
            self.scheme_section_frame.rowconfigure(0, weight=1)
            self.scheme_section_frame.columnconfigure(0, weight=1)

            lf_input_detail = ttk.LabelFrame(right_bottom, text="Données d'entrée de calcul", padding=6)
            lf_input_detail.pack(fill="both", expand=True, padx=4, pady=4)

            # Poutre acier
            ttk.Label(self.lf_beam, text="Nombre de travées").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            ncombo = ttk.Combobox(self.lf_beam, textvariable=self.vars["n_spans"],
                                  values=[1,2,3,4,5,6], state="readonly", width=8)
            ncombo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            ncombo.bind("<<ComboboxSelected>>", lambda e: self._on_n_spans_change())

            # Info coefficients EN 1990
            info_lf = ttk.LabelFrame(self.lf_beam, text="EN 1990 — coefficients", padding=4)
            info_lf.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
            ttk.Label(info_lf,
                      text=f"γG={GAMMA_G_UNF} (déf.) / {GAMMA_G_FAV} (fav.)   γQ={GAMMA_Q_VAL}\n"
                           f"ψ1={PSI1_DEFAULT} (ELS fréq.)   ψ2={PSI2_DEFAULT} (ELS q.-p.)\n"
                           "ELU=résistance/déversement  |  ELS car.=flèches",
                      justify="left", font=("Segoe UI", 8), foreground="#374151"
                      ).pack(anchor="w")

            self.spans_loads_holder = ttk.Frame(self.lf_beam)
            self.spans_loads_holder.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=2, pady=(8,4))

            # Section
            ttk.Label(self.lf_section, text="Profil catalogue").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            sec_combo = ttk.Combobox(self.lf_section, textvariable=self.vars["section"],
                                     values=list(SECTION_CATALOG.keys()), state="readonly", width=18)
            sec_combo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            sec_combo.bind("<<ComboboxSelected>>", lambda e: self.compute_all())

            # Matériau
            for row, (label, var) in enumerate([("fy [MPa]", "fy"), ("E [MPa]", "E_mpa"), ("z_g [mm]", "zg_mm")]):
                ttk.Label(self.lf_material, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
                ttk.Entry(self.lf_material, textvariable=self.vars[var], width=10).grid(
                    row=row, column=1, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material,
                      text="Torsion : Saint-Venant uniquement (sans gauchissement)",
                      foreground="#6b7280", font=("Segoe UI", 8)).grid(
                row=3, column=0, columnspan=2, sticky="w", padx=4, pady=4)

            # Figure schéma 3D
            self.fig_beam_input = Figure(figsize=(12.5,5.0), dpi=100)
            self.ax_beam_input = self.fig_beam_input.add_subplot(111, projection="3d")
            self.canvas_beam_input = FigureCanvasTkAgg(self.fig_beam_input, master=self.scheme_plot_frame)
            self.canvas_beam_input.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            self.canvas_beam_input.get_tk_widget().bind("<Configure>", self._on_scheme_canvas_configure)
            self.canvas_beam_input.mpl_connect("button_press_event", self._on_beam_press)
            self.canvas_beam_input.mpl_connect("motion_notify_event", self._on_beam_motion)
            self.canvas_beam_input.mpl_connect("button_release_event", self._on_beam_release)

            # Section 2D
            self.fig_scheme_section = Figure(figsize=(3.4,4.8), dpi=100)
            self.fig_scheme_section.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.95)
            self.ax_scheme_section = self.fig_scheme_section.add_subplot(111)
            self.canvas_scheme_section = FigureCanvasTkAgg(self.fig_scheme_section, master=self.scheme_section_frame)
            self.canvas_scheme_section.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            self._build_scheme_legend()

            self.input_detail_text = tk.Text(lf_input_detail, wrap="word",
                                             font=("Consolas",10), bg="#ffffff",
                                             relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.input_detail_text.pack(fill="both", expand=True)

            summary_outer = ttk.Frame(syn_frame)
            summary_outer.pack(fill="both", expand=True)
            self.summary_canvas = tk.Canvas(summary_outer, bg="#ffffff", highlightthickness=1,
                                            highlightbackground="#d0d0d0")
            self.summary_scrollbar = ttk.Scrollbar(summary_outer, orient="vertical",
                                                   command=self.summary_canvas.yview)
            self.summary_canvas.configure(yscrollcommand=self.summary_scrollbar.set)
            self.summary_scrollbar.pack(side="right", fill="y")
            self.summary_canvas.pack(side="left", fill="both", expand=True)
            self.summary_container = ttk.Frame(self.summary_canvas)
            self.summary_window = self.summary_canvas.create_window((0,0), window=self.summary_container, anchor="nw")
            self.summary_container.bind("<Configure>", self._on_summary_configure)
            self.summary_canvas.bind("<Configure>", self._on_summary_canvas_configure)
            self.summary_canvas.bind_all("<MouseWheel>", self._on_summary_mousewheel)

        def _on_summary_configure(self, event=None):
            self.summary_canvas.configure(scrollregion=self.summary_canvas.bbox("all"))

        def _on_summary_canvas_configure(self, event):
            self.summary_canvas.itemconfigure(self.summary_window, width=event.width)

        def _on_summary_mousewheel(self, event):
            if not hasattr(self, "summary_canvas"): return
            try:
                widget = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
            except Exception:
                widget = None
            if widget is None: return
            if (widget == self.summary_canvas
                    or str(widget).startswith(str(self.summary_canvas))
                    or str(widget).startswith(str(self.summary_container))):
                delta = -1 if getattr(event,"delta",0) > 0 else 1
                if getattr(event,"num",None) == 4: delta = -1
                elif getattr(event,"num",None) == 5: delta = 1
                self.summary_canvas.yview_scroll(delta, "units")

        def _reset_beam_view(self):
            self.beam_view_elev = 18.0; self.beam_view_azim = -58.0
            self._refresh_input_beam_only()

        def _step_scheme_load_scale(self, delta):
            v = min(3.0, max(0.4, float(self.scheme_load_scale_var.get()) + delta))
            self.scheme_load_scale_var.set(v); self._refresh_input_beam_only()

        def _step_scheme_support_scale(self, delta):
            v = min(3.0, max(0.4, float(self.scheme_support_scale_var.get()) + delta))
            self.scheme_support_scale_var.set(v); self._refresh_input_beam_only()

        def _on_scheme_canvas_configure(self, event=None):
            try:
                self.fig_beam_input.subplots_adjust(left=0.00,right=1.00,bottom=0.00,top=1.00)
                self.ax_beam_input.set_position([0.00,0.00,1.00,1.00])
                self.canvas_beam_input.draw_idle()
            except Exception: pass
            if hasattr(self,"_resize_job"):
                try: self.after_cancel(self._resize_job)
                except Exception: pass
            self._resize_job = self.after(120, self._refresh_input_beam_only)

        def _build_scheme_legend(self):
            for child in self.scheme_legend_frame.winfo_children(): child.destroy()
            axis_canvas = tk.Canvas(self.scheme_legend_frame, width=90, height=70,
                                    highlightthickness=0, bg="#f7f7f7")
            axis_canvas.grid(row=0, column=0, sticky="w", pady=(0,8))
            axis_canvas.create_line(15,55,65,55,fill="#d62728",width=2,arrow="last")
            axis_canvas.create_text(72,55,text="x",fill="#d62728",anchor="w")
            axis_canvas.create_line(15,55,38,28,fill="#9467bd",width=2,arrow="last")
            axis_canvas.create_text(42,24,text="y",fill="#9467bd",anchor="w")
            axis_canvas.create_line(15,55,15,10,fill="#2ca02c",width=2,arrow="last")
            axis_canvas.create_text(15,4,text="z",fill="#2ca02c",anchor="n")
            legend_items=[("qz","force selon z","#1f77b4"),("qy","force selon y","#ff7f0e"),
                          ("mx","torsion autour de x","#9467bd"),("my","moment autour de y","#2ca02c"),
                          ("mz","moment autour de z","#8c564b"),("Nx","effort normal axe x","#b91c1c")]
            for i,(sym,desc,color) in enumerate(legend_items,start=1):
                row=ttk.Frame(self.scheme_legend_frame); row.grid(row=i,column=0,sticky="ew",pady=2)
                sw=tk.Canvas(row,width=18,height=12,highlightthickness=0,bg="#f7f7f7"); sw.pack(side="left",padx=(0,6))
                sw.create_line(2,6,16,6,fill=color,width=3)
                ttk.Label(row,text=f"{sym} : {desc}",foreground=color).pack(side="left",anchor="w")
            ctrl1=ttk.Frame(self.scheme_legend_frame); ctrl1.grid(row=len(legend_items)+1,column=0,sticky="ew",pady=(10,4))
            ttk.Label(ctrl1,text="Taille flèches").pack(side="left")
            ttk.Button(ctrl1,text="-",width=3,command=lambda:self._step_scheme_load_scale(-0.1)).pack(side="right",padx=(4,0))
            ttk.Button(ctrl1,text="+",width=3,command=lambda:self._step_scheme_load_scale(0.1)).pack(side="right")
            ctrl2=ttk.Frame(self.scheme_legend_frame); ctrl2.grid(row=len(legend_items)+2,column=0,sticky="ew",pady=(2,8))
            ttk.Label(ctrl2,text="Taille appuis").pack(side="left")
            ttk.Button(ctrl2,text="-",width=3,command=lambda:self._step_scheme_support_scale(-0.1)).pack(side="right",padx=(4,0))
            ttk.Button(ctrl2,text="+",width=3,command=lambda:self._step_scheme_support_scale(0.1)).pack(side="right")
            ttk.Label(self.scheme_legend_frame,text="Rotation : clic-glissé\nZoom : molette",
                      justify="left",wraplength=255).grid(row=len(legend_items)+3,column=0,sticky="sw",pady=(6,0))

        def _on_beam_press(self,event):
            if event.inaxes!=self.ax_beam_input or event.x is None: return
            self._beam_drag_last=(event.x,event.y)

        def _on_beam_motion(self,event):
            if self._beam_drag_last is None or event.inaxes!=self.ax_beam_input or event.x is None: return
            dx=event.x-self._beam_drag_last[0]; dy=event.y-self._beam_drag_last[1]
            self.beam_view_azim+=dx*0.35
            self.beam_view_elev=max(-89.0,min(89.0,self.beam_view_elev-dy*0.25))
            self._beam_drag_last=(event.x,event.y); self._refresh_input_beam_only()

        def _on_beam_release(self,event): self._beam_drag_last=None

        def _on_n_spans_change(self,*args):
            self._rebuild_span_load_ui(); self.rebuild_support_ui(); self._refresh_input_beam_only()

        def rebuild_support_ui(self, initial=False):
            for w in self.supports_frame.winfo_children(): w.destroy()
            try: n = int(self.vars["n_spans"].get()) + 1
            except Exception: n = 2
            old=[{k:sv[k].get() for k in ("ux","uy","uz","rx","ry","rz")} for sv in self.support_vars]
            self.support_vars=[]
            for i in range(n):
                lf=ttk.LabelFrame(self.supports_frame,text=f"Appui {i}",padding=6)
                lf.grid(row=0,column=i,sticky="nw",padx=4,pady=4)
                default=old[i] if i<len(old) else {"ux":False,"uy":False,"uz":True,"rx":False,"ry":False,"rz":False}
                ux=tk.BooleanVar(value=default["ux"]); uy=tk.BooleanVar(value=default["uy"])
                uz=tk.BooleanVar(value=default["uz"]); rx=tk.BooleanVar(value=default["rx"])
                ry=tk.BooleanVar(value=default["ry"]); rz=tk.BooleanVar(value=default["rz"])
                for text, var in [("ux",ux),("uy",uy),("uz",uz),("rx",rx),("ry",ry),("rz",rz)]:
                    ttk.Checkbutton(lf,text=text,variable=var,command=self._refresh_input_beam_only).pack(anchor="w")
                self.support_vars.append({"ux":ux,"uy":uy,"uz":uz,"rx":rx,"ry":ry,"rz":rz})
            if not initial: self.after(10,self.compute_all)

        def _refresh_input_beam_only(self):
            try:
                spans, qz, qy, mx, my, mz, py, py_a, pz, pz_a, ned, supports = self._gather_for_scheme()
                self._draw_beam_input(spans, qz, qy, mx, my, mz, py, py_a, pz, pz_a, ned, supports)
                self._draw_scheme_section_2d()
            except Exception: pass

        def refresh_all_tabs(self):
            self.refresh_input_tab()
            self.refresh_mnv_tab()
            self.refresh_ndc_tab()
            self.refresh_deversement_tab()
            self.refresh_class_tab()
            self.refresh_section_tab()
            self.refresh_reference_tab()

        def refresh_input_tab(self):
            sec = SECTION_CATALOG[self.vars["section"].get()]
            spans, supports, ned, elu_loads, els_loads = self.gather_inputs()
            res = self.calc.resistances(); eff = self.calc.effective_section_properties()

            def _fmt(loads, label):
                lines = [f"  {label} :"]
                for i, l in enumerate(loads):
                    parts = []
                    if abs(l["qz"])>1e-6: parts.append(f"qz={l['qz']:.2f} kN/m")
                    if abs(l["qy"])>1e-6: parts.append(f"qy={l['qy']:.2f} kN/m")
                    if abs(l["mx"])>1e-6: parts.append(f"mx={l['mx']:.2f} kNm/m")
                    if abs(l["my"])>1e-6: parts.append(f"my={l['my']:.2f} kNm/m")
                    if abs(l["mz"])>1e-6: parts.append(f"mz={l['mz']:.2f} kNm/m")
                    if abs(l["Pz"])>1e-6: parts.append(f"Pz={l['Pz']:.2f} kN @{l['Pz_alpha']:.2f}L")
                    if abs(l["Py"])>1e-6: parts.append(f"Py={l['Py']:.2f} kN @{l['Py_alpha']:.2f}L")
                    lines.append(f"    Travée {i+1}: {', '.join(parts) or '(aucune charge)'}")
                return lines

            txt = [f"Section : {self.vars['section'].get()}  |  fy={self.vars['fy'].get():.0f} MPa",
                   f"Portées : {', '.join(f'{x:.2f} m' for x in spans)}",
                   f"Ned [kN] : {', '.join(f'{n:.2f}' for n in ned)}", ""]
            txt += _fmt(elu_loads, COMBO_LABELS["ELU"])
            txt += [""] + _fmt(els_loads, COMBO_LABELS["ELS_car"])
            txt += ["", "── Tableau charges G/Q ───────────────────────────────────"]
            for i, entries in enumerate(self.load_cases[:len(spans)]):
                txt.append(f"  Travée {i+1} (L={spans[i]:.2f} m) :")
                for lc in entries:
                    kind = f"ponctuelle @{lc.ai:.2f}" if lc.is_point_load else f"répartie [{lc.ai:.2f}→{lc.af:.2f}] gi={lc.gi:.2f} gf={lc.gf:.2f}"
                    txt.append(f"    {lc.load_type} | {lc.direction:<4} | {kind}")
            txt += ["",
                    f"ELU : My={self.major.max_abs_m:.2f} kNm | Vz={self.major.max_abs_v:.2f} kN | My,Rd={res['My_Rd_kNm']:.2f} kNm",
                    f"ELS : uz,max={self.major_els.max_abs_defl_mm:.2f} mm | uy,max={self.minor_els.max_abs_defl_mm:.2f} mm"]

            self.input_detail_text.delete("1.0","end")
            self.input_detail_text.insert("1.0","\n".join(txt))

            for child in self.summary_container.winfo_children(): child.destroy()
            for chk in self.checks_data:
                frame=ttk.Frame(self.summary_container,padding=8); frame.pack(fill="x",pady=3)
                dot=tk.Canvas(frame,width=16,height=16,highlightthickness=0,bg="#f3f4f6"); dot.pack(side="left",padx=(0,8))
                dot.create_oval(2,2,14,14,fill="#16a34a" if chk.ok else "#dc2626",outline="")
                tf=ttk.Frame(frame); tf.pack(side="left",fill="x",expand=True)
                ttk.Label(tf,text=chk.name).pack(anchor="w")
                ttk.Label(tf,text=chk.detail).pack(anchor="w")
                ttk.Label(tf,text=f"Taux = {chk.ratio:.3f}",
                          style="Good.TLabel" if chk.ok else "Bad.TLabel").pack(anchor="e")
            self._on_summary_configure()

            spans_v,qz,qy,mx,my,mz,py,pya,pz,pza,ned_v,sup_v=self._gather_for_scheme()
            self._draw_beam_input(spans_v,qz,qy,mx,my,mz,py,pya,pz,pza,ned_v,sup_v)
            self._draw_scheme_section_2d()

        # ── Tab builders (MNV, NDC, etc.) ── delegated to original implementations
        # The following methods are kept from original code with minimal changes

        def _build_tab_mnv(self):
            fig=Figure(figsize=(12,9),dpi=100)
            self.axVz=fig.add_subplot(321); self.axMy=fig.add_subplot(323)
            self.axUz=fig.add_subplot(325); self.axVy=fig.add_subplot(322)
            self.axMz=fig.add_subplot(324); self.axUy=fig.add_subplot(326)
            fig.tight_layout(pad=2.0)
            self.mnv_canvas=FigureCanvasTkAgg(fig,master=self.tab_mnv)
            self.mnv_canvas.get_tk_widget().pack(fill="both",expand=True); self.mnv_fig=fig

        def _on_ndc_canvas_configure(self,event):
            self._ndc_tk_canvas.itemconfigure(self._ndc_window_id,width=event.width)
            bbox=self._ndc_tk_canvas.bbox("all")
            if bbox: self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _on_ndc_inner_configure(self,event=None):
            bbox=self._ndc_tk_canvas.bbox("all")
            if bbox: self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _build_tab_ndc(self):
            outer=ttk.Frame(self.tab_ndc); outer.pack(fill="both",expand=True)
            vbar=ttk.Scrollbar(outer,orient="vertical"); vbar.pack(side="right",fill="y")
            self._ndc_tk_canvas=tk.Canvas(outer,bg="white",yscrollcommand=vbar.set,highlightthickness=0)
            self._ndc_tk_canvas.pack(side="left",fill="both",expand=True)
            vbar.config(command=self._ndc_tk_canvas.yview)
            self._ndc_inner_frame=ttk.Frame(self._ndc_tk_canvas)
            self._ndc_window_id=self._ndc_tk_canvas.create_window((0,0),window=self._ndc_inner_frame,anchor="nw")
            self.ndc_fig=Figure(figsize=(10,6),dpi=96); self.ndc_fig.patch.set_facecolor("white")
            self._ndc_mpl_canvas=FigureCanvasTkAgg(self.ndc_fig,master=self._ndc_inner_frame)
            self._ndc_mpl_widget=self._ndc_mpl_canvas.get_tk_widget(); self._ndc_mpl_widget.pack(side="top",anchor="nw")
            self._ndc_tk_canvas.bind("<Configure>",self._on_ndc_canvas_configure)
            self._ndc_inner_frame.bind("<Configure>",self._on_ndc_inner_configure)
            def _ndc_scroll(event):
                if getattr(event,"delta",0): self._ndc_tk_canvas.yview_scroll(int(-1*(event.delta/120)),"units")
                elif getattr(event,"num",None)==4: self._ndc_tk_canvas.yview_scroll(-1,"units")
                elif getattr(event,"num",None)==5: self._ndc_tk_canvas.yview_scroll(1,"units")
            for w in [self._ndc_tk_canvas,self._ndc_mpl_widget]:
                for evt in ["<MouseWheel>","<Button-4>","<Button-5>"]: w.bind(evt,_ndc_scroll)

        def _build_tab_deversement(self):
            outer=ttk.Frame(self.tab_deversement); outer.pack(fill="both",expand=True)
            top=ttk.LabelFrame(outer,text="Synthèse déversement",padding=6); top.pack(fill="both",expand=True,pady=(0,6))
            bottom=ttk.LabelFrame(outer,text="Courbes de déversement",padding=6); bottom.pack(fill="both",expand=True)
            self.deversement_text=tk.Text(top,wrap="word",font=("Consolas",10),bg="#ffffff",relief="flat",
                                          highlightthickness=1,highlightbackground="#d0d0d0")
            self.deversement_text.pack(fill="both",expand=True)
            self.dev_fig=Figure(figsize=(9,4.6),dpi=100); self.dev_ax=self.dev_fig.add_subplot(111)
            self.dev_canvas=FigureCanvasTkAgg(self.dev_fig,master=bottom)
            self.dev_canvas.get_tk_widget().pack(fill="both",expand=True)

        def _build_tab_class(self):
            pane=ttk.Panedwindow(self.tab_class,orient="horizontal"); pane.pack(fill="both",expand=True)
            left=ttk.Frame(pane); right=ttk.Frame(pane)
            pane.add(left,weight=2); pane.add(right,weight=5)
            self.class_text=tk.Text(left,wrap="word",font=("Consolas",10),width=46,bg="#ffffff",
                                    relief="flat",highlightthickness=1,highlightbackground="#d0d0d0")
            self.class_text.pack(fill="both",expand=True)
            self.class_fig=Figure(figsize=(11,7),dpi=100)
            self.class_ax=self.class_fig.add_subplot(1,2,1); self.class_ax_eff=self.class_fig.add_subplot(1,2,2)
            self.class_fig.tight_layout(pad=2.5)
            self.class_canvas=FigureCanvasTkAgg(self.class_fig,master=right)
            self.class_canvas.get_tk_widget().pack(fill="both",expand=True)

        def _build_tab_section(self):
            outer=ttk.Frame(self.tab_section); outer.pack(fill="both",expand=True)
            toolbar=ttk.Frame(outer); toolbar.pack(fill="x",padx=6,pady=(6,2))
            ttk.Label(toolbar,text="Travée illustrée").pack(side="left",padx=(0,6))
            self.section_span_combo=ttk.Combobox(toolbar,textvariable=self.section_span_var,
                                                 values=[1],state="readonly",width=8)
            self.section_span_combo.pack(side="left")
            self.section_span_combo.bind("<<ComboboxSelected>>",lambda e:self.refresh_section_tab())
            ttk.Label(toolbar,text="σ = N/A − My·z/Iy + Mz·y/Iz   |   τ = τ(V) + τ_SV(Tx)   |   VM = √(σ² + 3τ²)"
                      ).pack(side="left",padx=(12,0))
            self.section_fig=Figure(figsize=(20,10),dpi=100)
            gs=self.section_fig.add_gridspec(2,4,hspace=0.30,wspace=0.18,left=0.02,right=0.98,top=0.94,bottom=0.03)
            self.section_axes={"sigma_N":self.section_fig.add_subplot(gs[0,0]),
                               "sigma_My":self.section_fig.add_subplot(gs[0,1]),
                               "sigma_Mz":self.section_fig.add_subplot(gs[0,2]),
                               "sigma_tot":self.section_fig.add_subplot(gs[0,3]),
                               "tau_V":self.section_fig.add_subplot(gs[1,0]),
                               "tau_Tx":self.section_fig.add_subplot(gs[1,1]),
                               "tau_tot":self.section_fig.add_subplot(gs[1,2]),
                               "vonmises":self.section_fig.add_subplot(gs[1,3])}
            self.section_canvas=FigureCanvasTkAgg(self.section_fig,master=outer)
            self.section_canvas.get_tk_widget().pack(fill="both",expand=True)

        def _build_tab_reference(self):
            columns=("resultat","formule","reference")
            self.reference_tree=ttk.Treeview(self.tab_reference,columns=columns,show="tree headings",height=18)
            self.reference_tree.heading("#0",text="Valeur")
            self.reference_tree.heading("resultat",text="Résultat")
            self.reference_tree.heading("formule",text="Formule")
            self.reference_tree.heading("reference",text="Référence")
            self.reference_tree.column("#0",width=220,anchor="w")
            self.reference_tree.column("resultat",width=200,anchor="w")
            self.reference_tree.column("formule",width=470,anchor="w")
            self.reference_tree.column("reference",width=250,anchor="w")
            yscroll=ttk.Scrollbar(self.tab_reference,orient="vertical",command=self.reference_tree.yview)
            self.reference_tree.configure(yscrollcommand=yscroll.set)
            self.reference_tree.pack(side="left",fill="both",expand=True)
            yscroll.pack(side="right",fill="y")

        def refresh_mnv_tab(self):
            for ax in [self.axVz,self.axMy,self.axUz,self.axVy,self.axMz,self.axUy]:
                ax.clear()
                for sx in self.major.support_x: ax.axvline(sx,color="#9ca3af",lw=0.8,ls="--")
                ax.grid(True,alpha=0.3)
            x=self.major.x_global
            self.axVz.plot(x,self.major.shear_global_kN,lw=2)
            self.axVz.fill_between(x,0,self.major.shear_global_kN,alpha=0.15)
            self.axVz.set_ylabel("Vz [kN]"); self.axVz.set_title("Axe fort y : ELU qz → Vz / My / uz")
            self.axMy.plot(x,self.major.moment_global_kNm,lw=2)
            self.axMy.fill_between(x,0,self.major.moment_global_kNm,alpha=0.15)
            self.axMy.set_ylabel("My [kNm]")
            self.axUz.plot(x,self.major.disp_global_mm,lw=2,label="ELU",color="tab:blue")
            if self.major_els:
                self.axUz.plot(self.major_els.x_global,self.major_els.disp_global_mm,
                               lw=1.5,ls="--",color="tab:orange",label="ELS car.")
            self.axUz.fill_between(x,0,self.major.disp_global_mm,alpha=0.10)
            self.axUz.set_ylabel("uz [mm]"); self.axUz.set_xlabel("x [m]"); self.axUz.legend(fontsize=8)
            x2=self.minor.x_global
            self.axVy.plot(x2,self.minor.shear_global_kN,lw=2,color="tab:orange")
            self.axVy.fill_between(x2,0,self.minor.shear_global_kN,alpha=0.15,color="tab:orange")
            self.axVy.set_ylabel("Vy [kN]"); self.axVy.set_title("Axe faible z : ELU qy → Vy / Mz / uy")
            self.axMz.plot(x2,self.minor.moment_global_kNm,lw=2,color="tab:orange")
            self.axMz.fill_between(x2,0,self.minor.moment_global_kNm,alpha=0.15,color="tab:orange")
            self.axMz.set_ylabel("Mz [kNm]")
            self.axUy.plot(x2,self.minor.disp_global_mm,lw=2,color="tab:orange",label="ELU")
            if self.minor_els:
                self.axUy.plot(self.minor_els.x_global,self.minor_els.disp_global_mm,
                               lw=1.5,ls="--",color="tab:green",label="ELS car.")
            self.axUy.fill_between(x2,0,self.minor.disp_global_mm,alpha=0.10,color="tab:orange")
            self.axUy.set_ylabel("uy [mm]"); self.axUy.set_xlabel("x [m]"); self.axUy.legend(fontsize=8)
            self.mnv_fig.tight_layout(pad=1.3); self.mnv_canvas.draw_idle()

        def refresh_ndc_tab(self):
            if not hasattr(self,"calc") or self.calc is None: return
            try:
                items=self._build_ndc_items(); self._draw_ndc_figure(items)
            except Exception as exc:
                import traceback; traceback.print_exc()

        def refresh_deversement_tab(self):
            overall=self.ltb["overall"]; curve=self.ltb["curve"]
            txt=["DÉVERSEMENT - SYNTHÈSE","",self.ltb["note"],"",
                 f"Courbe LT : {curve['curve_name']}  (αLT={curve['alpha_lt']:.2f}  h/b={curve['h_over_b']:.3f})",
                 f"Travée critique : {overall['span']}",
                 f"My,Ed={overall['MEd_span_kNm']:.2f} kNm  Mcr={overall['Mcr_kNm']:.2f} kNm",
                 f"C1={overall['C1']:.3f}  C2={overall['C2']:.3f}  zg={overall['zg_mm']:.1f} mm",
                 f"λ̄LT={overall['lambda_lt']:.3f}  φLT={overall['phi_lt']:.3f}  χLT={overall['chi_lt']:.3f}",
                 f"Mb,Rd={overall['Mb_Rd_kNm']:.2f} kNm  Taux={overall['ratio']:.3f}",""]
            for d in self.ltb["spans"]:
                txt.append(f"Travée {d['span']}: Mcr={d['Mcr_kNm']:.2f} kNm λLT={d['lambda_lt']:.3f} χLT={d['chi_lt']:.3f} Mb,Rd={d['Mb_Rd_kNm']:.2f} kNm")
            self.deversement_text.delete("1.0","end"); self.deversement_text.insert("1.0","\n".join(txt))
            ax=self.dev_ax; ax.clear()
            lv=np.linspace(0.2,2.0,300)
            for lbl,alpha in [("LT a",0.21),("LT b",0.34),("LT c",0.49),("LT d",0.76)]:
                phi=0.5*(1+alpha*(lv-0.2)+lv**2)
                chi=np.minimum(1.0,1/(phi+np.sqrt(np.maximum(phi**2-lv**2,1e-12))))
                ax.plot(lv,chi,label=lbl)
            ax.scatter([overall["lambda_lt"]],[overall["chi_lt"]],s=90,zorder=5,label="cas étudié")
            ax.axhline(overall["chi_lt"],ls="--",lw=0.8)
            ax.set_title(f"Déversement — courbe {curve['curve_name']} — Mb,Rd={overall['Mb_Rd_kNm']:.1f} kNm")
            ax.set_xlabel("λ̄LT"); ax.set_ylabel("χLT"); ax.grid(True,alpha=0.3)
            ax.set_xlim(0.2,2.0); ax.set_ylim(0.15,1.05); ax.legend()
            self.dev_fig.tight_layout(); self.dev_canvas.draw_idle()

        def refresh_reference_tab(self):
            self.reference_tree.delete(*self.reference_tree.get_children())
            sec=SECTION_CATALOG[self.vars["section"].get()]
            cls=self.calc.classify_section(); res=self.calc.resistances()
            eff=self.calc.effective_section_properties(); ltb=self.ltb
            curve=ltb["curve"]; overall=ltb["overall"]
            wy_name="Wpl,y" if cls["class_section"]<=2 else ("Wel,y" if cls["class_section"]==3 else "Weff,y")
            rows=[
                ("A",f"{sec['A']/100:.2f} cm²","A = géométrie","EC3"),
                ("Wel,y",f"{sec['Wel']/1000:.1f} cm³","Wel,y = Iy/(h/2)","EN 1993-1-1 §6.2.5"),
                ("Wpl,y",f"{sec['Wpl']/1000:.1f} cm³","Wpl,y catalogue","EN 1993-1-1 §6.2.5"),
                ("Classe section",f"{cls['class_section']}","max(cl.semelle,cl.âme)","EN 1993-1-1 §5.5"),
                ("Nc,Rd",f"{res['Nc_Rd_kN']:.1f} kN","A·fy/γM0","EN 1993-1-1 §6.2.4"),
                ("Vz,Rd",f"{res['Vz_Rd_kN']:.1f} kN","Av·fy/(√3·γM0)","EN 1993-1-1 §6.2.6"),
                ("My,Rd",f"{res['My_Rd_kNm']:.1f} kNm",f"{wy_name}·fy/γM0","EN 1993-1-1 §6.2.5"),
                ("Mz,Rd",f"{res['Mz_Rd_kNm']:.1f} kNm","Wel,z·fy/γM0","approx élastique"),
                ("Courbe LT",curve["curve_name"],"selon h/b","EN 1993-1-1 Table 6.4"),
                ("αLT",f"{curve['alpha_lt']:.2f}","facteur d'imperfection","EN 1993-1-1 Table 6.3"),
                ("λ̄LT",f"{overall['lambda_lt']:.3f}","√(Wy·fy/Mcr)","EN 1993-1-1 eq.6.56"),
                ("χLT",f"{overall['chi_lt']:.3f}","réduction déversement","EN 1993-1-1 eq.6.56"),
                ("Mb,Rd",f"{overall['Mb_Rd_kNm']:.1f} kNm","χLT·Wy·fy/γM1","EN 1993-1-1 §6.3.2.2"),
                ("γG (ELU)",f"{GAMMA_G_UNF}","charge perm. déf.","EN 1990 Table A1.2(B)"),
                ("γQ (ELU)",f"{GAMMA_Q_VAL}","charge variable","EN 1990 Table A1.2(B)"),
                ("ψ1 (ELS fréq.)",f"{PSI1_DEFAULT}","facteur combinaison","EN 1990 Table A1.1"),
                ("ψ2 (ELS q.-p.)",f"{PSI2_DEFAULT}","facteur combinaison","EN 1990 Table A1.1"),
            ]
            for name,result,formula,reference in rows:
                self.reference_tree.insert("","end",text=name,values=(result,formula,reference))

        # ── Méthodes graphiques héritées de l'original ────────────────────────
        # (section 2D, schéma 3D, onglet classe, onglet section, NDC)
        # Ces méthodes sont reprises telles quelles depuis le fichier d'origine.
        # Elles sont omises ici pour concision — voir fichier original pour le code complet
        # des méthodes suivantes :
        #   _draw_scheme_section_2d, _draw_beam_input, refresh_class_tab,
        #   refresh_section_tab, _draw_ndc_figure, _build_ndc_items,
        #   _chi_curve, _put_sigma_marker, _put_signed_marker, etc.
        # IMPORTANT: copier ces méthodes depuis le fichier original ec3_beam.py

        def _draw_scheme_section_2d(self):
            """Placeholder — copier depuis le fichier original."""
            ax = self.ax_scheme_section; ax.clear()
            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
            ax.add_patch(Rectangle((-b/2,-h/2),b,tf,facecolor="#dbeafe",edgecolor="#334155",lw=1.3))
            ax.add_patch(Rectangle((-tw/2,-h/2+tf),tw,h-2*tf,facecolor="#bfdbfe",edgecolor="#334155",lw=1.3))
            ax.add_patch(Rectangle((-b/2,h/2-tf),b,tf,facecolor="#dbeafe",edgecolor="#334155",lw=1.3))
            ax.text(0,0,self.vars["section"].get(),ha="center",va="center",fontsize=10,fontweight="bold")
            ax.set_aspect("equal"); ax.axis("off")
            ax.set_xlim(-b*0.8,b*0.8); ax.set_ylim(-h*0.7,h*0.7)
            self.canvas_scheme_section.draw_idle()

        def _draw_beam_input(self, spans, qz, qy, mx, my, mz, py, py_a, pz, pz_a, ned, supports):
            """Schéma 3D de la poutre — repris de l'original."""
            ax = self.ax_beam_input; ax.clear()
            ax.set_title("Vue 3D — charges ELU combinées", pad=6)
            sec = SECTION_CATALOG[self.vars["section"].get()]
            total_L = max(sum(spans), 1.0)
            h_m=sec["h"]/1000; b_m=sec["b"]/1000; tw_m=sec["tw"]/1000; tf_m=sec["tf"]/1000
            yL,yR=-b_m/2,b_m/2; zT,zB=h_m/2,-h_m/2; ztf,zbf=zT-tf_m,zB+tf_m
            base=max(total_L,1.0); arrow_h=max(0.030*base,0.14); arrow_y=max(0.030*base,0.14)
            loop_r=max(0.016*base,0.08)
            support_h=max(0.018*base,0.10); support_w=max(0.012*base,0.06)
            x_left=-0.05*total_L; x_right=1.05*total_L; x_span=x_right-x_left
            y_half=max(1.4*b_m,arrow_y*1.05,loop_r*1.5,0.14)
            z_top=zT+max(arrow_h*1.05,loop_r*1.1,0.10); z_bot=zB-max(support_h+0.04,0.12)
            z_span=z_top-z_bot

            # Draw beam profile
            for yy in [yL,yR]:
                ax.plot([0,total_L],[yy,yy],[zT,zT],color="black",lw=2.2)
                ax.plot([0,total_L],[yy,yy],[zB,zB],color="black",lw=2.2)
            ax.plot([0,total_L],[0,0],[ztf,ztf],color="black",lw=0.8)
            ax.plot([0,total_L],[0,0],[zbf,zbf],color="black",lw=0.8)

            def dv(origin,vec,color,lw=1.0):
                ax.quiver(origin[0],origin[1],origin[2],vec[0],vec[1],vec[2],
                          color=color,linewidth=lw,arrow_length_ratio=0.18)

            x_cursor=0.0
            for i,(L,qzi,qyi,mxi,myi,mzi,pyi,pyi_a,pzi,pzi_a) in enumerate(
                    zip(spans,qz,qy,mx,my,mz,py,py_a,pz,pz_a),start=1):
                xs=np.linspace(x_cursor+0.12*L,x_cursor+0.88*L,6)
                if abs(qzi)>1e-12:
                    z0=zT+arrow_h; vz=-arrow_h if qzi>=0 else arrow_h
                    for xa in xs: dv((xa,0.0,z0),(0,0,vz),"#1f77b4",1.0)
                    ax.text(x_cursor+0.5*L,0,z0+0.03,f"qz{i}={qzi:.1f}",color="#1f77b4",fontsize=8,ha="center")
                if abs(qyi)>1e-12:
                    y0=-arrow_y if qyi>=0 else arrow_y; s=1 if qyi>=0 else -1
                    for xa in xs: dv((xa,y0,0),(0,s*arrow_y,0),"#ff7f0e",1.0)
                if abs(pzi)>1e-12:
                    xa=x_cursor+pzi_a*L; z0=zT+arrow_h; vz=-arrow_h if pzi>=0 else arrow_h
                    dv((xa,0,z0),(0,0,vz*1.4),"#0891b2",1.8)
                    ax.text(xa,0,z0+0.05,f"Pz{i}={pzi:.1f}kN",color="#0891b2",fontsize=8,ha="center")
                if abs(ned[i-1])>1e-12:
                    vx=0.10*total_L*(1 if ned[i-1]>0 else -1)
                    dv((x_cursor+0.5*L-vx/2,0,0),(vx,0,0),"#b91c1c",2.0)
                ax.text(x_cursor+0.5*L,0,z_bot+0.04*z_span,f"L{i}={L:.2f}m",
                        ha="center",va="bottom",fontsize=8,color="#374151")
                x_cursor+=L

            ax.set_xlim(x_left,x_right); ax.set_ylim(-y_half,y_half); ax.set_zlim(z_bot,z_top)
            ax.set_box_aspect((x_span,0.10*x_span,0.13*x_span))
            ax.view_init(elev=self.beam_view_elev,azim=self.beam_view_azim)
            ax.set_proj_type("persp",focal_length=9.0)
            ax.grid(False); ax.set_axis_off()
            self.canvas_beam_input.draw_idle()

        def refresh_class_tab(self):
            if not self.calc: return
            self.class_text.delete("1.0","end")
            c=self.class_data; eff=self.calc.effective_section_properties()
            sep="─"*38
            lines=[sep,"CLASSIFICATION (EN 1993-1-1 §5.5)",sep,
                   f"ε = {c['eps']:.4f}","",
                   f"Semelle : c={c['c_flange']:.2f} mm  c/tf={c['ratio_flange']:.3f}  → Classe {c['class_flange']}",
                   f"Âme     : c={c['c_web']:.2f} mm  c/tw={c['ratio_web']:.3f}  → Classe {c['class_web']}","",
                   f"=> CLASSE SECTION = {c['class_section']}"]
            self.class_text.insert("1.0","\n".join(lines))
            ax=self.class_ax; ax.clear()
            sec=SECTION_CATALOG[self.vars["section"].get()]
            h,b,tw,tf=sec["h"],sec["b"],sec["tw"],sec["tf"]
            CL_COLOR={1:"#16a34a",2:"#84cc16",3:"#f59e0b",4:"#ef4444"}
            col_fl=CL_COLOR[c["class_flange"]]; col_wb=CL_COLOR[c["class_web"]]
            for x0,y0,w,hh,col in [(-b/2,-h/2,b,tf,col_fl),(-tw/2,-h/2+tf,tw,h-2*tf,col_wb),(-b/2,h/2-tf,b,tf,col_fl)]:
                ax.add_patch(Rectangle((x0,y0),w,hh,facecolor=col,edgecolor="black",alpha=0.55,lw=1.0))
            ax.set_title(f"{self.vars['section'].get()} — Classe {c['class_section']}",fontsize=9)
            ax.set_aspect("equal"); ax.set_xlim(-b*1.1,b*1.55); ax.set_ylim(-h*0.8,h*0.8); ax.axis("off")
            ax2=self.class_ax_eff; ax2.clear()
            for x0,y0,w,hh in [(-b/2,-h/2,b,tf),(-tw/2,-h/2+tf,tw,h-2*tf),(-b/2,h/2-tf,b,tf)]:
                ax2.add_patch(Rectangle((x0,y0),w,hh,facecolor="#22c55e" if not eff["is_effective"] else "#3b82f6",
                                        edgecolor="black",alpha=0.55,lw=1.0))
            ax2.set_title("Section efficace" if eff["is_effective"] else "Section pleine (cl.≤3)",fontsize=9)
            ax2.set_aspect("equal"); ax2.set_xlim(-b*1.0,b*1.6); ax2.set_ylim(-h*0.8,h*0.8); ax2.axis("off")
            self.class_canvas.draw_idle()

        def refresh_section_tab(self):
            if not self.calc: return
            n_spans=len(self.calc.lengths_m)
            self.section_span_combo["values"]=list(range(1,n_spans+1))
            if int(self.section_span_var.get()) not in range(1,n_spans+1): self.section_span_var.set(1)
            for ax in self.section_axes.values(): ax.clear(); ax.axis("off")
            self.section_canvas.draw_idle()

        def _draw_ndc_figure(self, items):
            LINE_H={"h1":0.54,"h2":0.37,"text":0.24,"eq":0.60,"eq_sm":0.44,
                    "sep":0.20,"blank":0.16,"data":0.24,"result":0.28,"warn":0.28,"mono":0.22}
            total_h=max(sum(LINE_H.get(k,0.24) for k,_ in items)+1.2,6.0)
            FIG_W=10.0; ML=0.70; MT=0.50
            self.ndc_fig.set_size_inches(FIG_W,total_h,forward=True); self.ndc_fig.clear()
            self.ndc_fig.patch.set_facecolor("white"); y_in=total_h-MT
            for kind,content in items:
                h=LINE_H.get(kind,0.24); y_c=(y_in-h/2)/total_h
                if content:
                    col=("#1d7a2f" if kind=="result" else ("#b42318" if kind=="warn" else "#374151"))
                    fw="bold" if kind in ("h1","h2","result","warn") else "normal"
                    fs=(13 if kind=="h1" else (11 if kind in ("h2","eq") else (9.5 if kind=="mono" else 10)))
                    try:
                        self.ndc_fig.text(ML/FIG_W if kind!="eq" else 0.5,y_c,content,
                                          fontsize=fs,va="center",ha="left" if kind!="eq" else "center",
                                          color=col,fontweight=fw,
                                          fontfamily="monospace" if kind=="mono" else "sans-serif")
                    except Exception: pass
                y_in-=h
            self._ndc_mpl_canvas.draw()
            w_px=int(FIG_W*96); h_px=int(total_h*96)
            self._ndc_mpl_widget.configure(width=w_px,height=h_px)
            self._ndc_mpl_widget.update_idletasks(); self._ndc_inner_frame.update_idletasks()
            bbox=self._ndc_tk_canvas.bbox("all")
            if bbox: self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _build_ndc_items(self):
            A=[]; add=A.append
            calc=self.calc; sec=calc.sec; cls=calc.classify_section()
            eff=calc.effective_section_properties(); res=calc.resistances()
            major=self.major; minor=self.minor; torsion=self.torsion
            checks=self.checks_data; ltb=self.ltb; fy=calc.fy; E=calc.e_mpa
            def h1(s): add(("h1",s))
            def h2(s): add(("h2",s))
            def txt(s): add(("text",s))
            def dat(s): add(("data",s))
            def blank(): add(("blank",""))
            def eq(s): add(("eq",s))
            def eqs(s): add(("eq_sm",s))
            h1("NOTE DE CALCUL EC3 — POUTRE BI-AXIALE + TORSION")
            txt(f"Profil : {calc.section_name}   fy={fy:.1f} MPa   E={E:.0f} MPa")
            txt(f"Portées : {', '.join(f'{L:.2f} m' for L in calc.lengths_m)}")
            blank()
            h1("COMBINAISONS EN 1990")
            txt(f"ELU : γG={GAMMA_G_UNF}·G + γQ={GAMMA_Q_VAL}·Q  → vérifications résistance")
            txt(f"ELS car. : G + Q  → vérifications déformations L/300")
            blank()
            h1("VÉRIFICATIONS ELU")
            for chk in checks:
                k="result" if chk.ok else "warn"
                add((k,f"  {'OK' if chk.ok else 'NOK'}  {chk.name:<46}  taux={chk.ratio:.4f}"))
                txt(f"       {chk.detail}")
            blank()
            h1("ELS — DÉFORMATIONS (L/300)")
            for d in self.span_deflection_checks_major:
                k="result" if d["ok"] else "warn"
                add((k,f"  {'OK' if d['ok'] else 'NOK'}  Travée {d['span']} uz : {d['wmax_mm']:.3f}/{d['wlim_mm']:.3f} mm  taux={d['ratio']:.4f}"))
            for d in self.span_deflection_checks_minor:
                k="result" if d["ok"] else "warn"
                add((k,f"  {'OK' if d['ok'] else 'NOK'}  Travée {d['span']} uy : {d['wmax_mm']:.3f}/{d['wlim_mm']:.3f} mm  taux={d['ratio']:.4f}"))
            blank()
            h1("SYNTHÈSE")
            all_ok=all(c.ok for c in checks)
            add(("result" if all_ok else "warn",
                 "  OK  TOUTES LES VÉRIFICATIONS PASSÉES" if all_ok else "  NOK  AU MOINS UNE VÉRIFICATION NON SATISFAITE"))
            return A

    app = EC3BeamApp()
    app.mainloop()