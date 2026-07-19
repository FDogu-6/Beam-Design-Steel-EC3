import json
import math
import os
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
DEFAULT_NED_KN = 0.0   # Convention : + traction ; - compression (sens axe x)

# ── Largeur de référence partagée par la légende ET les panneaux gauche/centre ──
LEGEND_W = 330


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


# Prefixes identifiant les profilés en U/C (mono-axe de symétrie)
CHANNEL_SECTION_PREFIXES = ("UPE", "UPN", "PFC", "UE", "MC")


class EC3BeamCalculator:
    def _is_channel(self) -> bool:
        """Retourne True si le profil est de type U/C (UPE, UPN, PFC, UE, MC, C...)."""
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
        # Enveloppe : valeur la plus défavorable (max |N|) pour les checks globaux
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
        if abs(psi - 1.0) < 1e-9:
            return 4.0
        if 1.0 > psi > 0.0:
            return 8.2 / (1.05 + psi)
        if abs(psi) < 1e-9:
            return 7.81
        if 0.0 > psi > -1.0:
            return 7.81 - 6.29 * psi + 9.78 * psi * psi
        if abs(psi + 1.0) < 1e-9:
            return 23.9
        return 5.98 * (1.0 - psi) ** 2


    def _ksigma_outstand(self, psi: float) -> float:
        psi = float(psi)
        if abs(psi - 1.0) < 1e-9:
            return 0.43
        if 1.0 > psi > 0.0:
            return 0.578 / (psi + 0.34)
        if abs(psi) < 1e-9:
            return 1.70
        if 0.0 > psi > -1.0:
            return 1.70 - 5.0 * psi + 17.1 * psi * psi
        if abs(psi + 1.0) < 1e-9:
            return 23.8
        return 0.57 - 0.21 * psi + 0.07 * psi * psi


    def _effective_internal_element(self, b_mm: float, t_mm: float, psi: float) -> Dict[str, float]:
        b_mm = max(float(b_mm), 1e-9)
        t_mm = max(float(t_mm), 1e-9)
        ksigma = self._ksigma_internal(psi)
        lambda_p = (b_mm / t_mm) / (28.4 * self.eps * math.sqrt(ksigma))
        rho = self._rho_internal(lambda_p, psi)

        if psi >= 1.0 - 1e-9:
            beff = rho * b_mm
            be1 = 0.5 * beff
            be2 = 0.5 * beff
            bc = beff
        elif 1.0 > psi >= 0.0:
            beff = rho * b_mm
            be1 = 2.0 / (5.0 - psi) * beff
            be2 = beff - be1
            bc = beff
        else:
            bc = rho * b_mm / (1.0 - psi)
            beff = bc
            be1 = 0.4 * beff
            be2 = 0.6 * beff

        return {
            "type": "internal",
            "b_mm": b_mm,
            "t_mm": t_mm,
            "psi": psi,
            "ksigma": ksigma,
            "lambda_p": lambda_p,
            "rho": rho,
            "beff_mm": beff,
            "be1_mm": be1,
            "be2_mm": be2,
            "bc_mm": bc,
        }


    def _effective_outstand_element(self, c_mm: float, t_mm: float, psi: float = 1.0) -> Dict[str, float]:
        c_mm = max(float(c_mm), 1e-9)
        t_mm = max(float(t_mm), 1e-9)
        ksigma = self._ksigma_outstand(psi)
        lambda_p = (c_mm / t_mm) / (28.4 * self.eps * math.sqrt(ksigma))
        rho = self._rho_outstand(lambda_p)

        if psi >= 0.0:
            beff = rho * c_mm
            bc = beff
        else:
            bc = rho * c_mm / (1.0 - psi)
            beff = bc

        return {
            "type": "outstand",
            "c_mm": c_mm,
            "t_mm": t_mm,
            "psi": psi,
            "ksigma": ksigma,
            "lambda_p": lambda_p,
            "rho": rho,
            "beff_mm": beff,
            "bc_mm": bc,
        }
    
    def _empty_plane_result(self) -> PlaneFEMResult:
        support_x = np.cumsum([0.0] + self.lengths_m)
        x = np.array(support_x, dtype=float) if len(support_x) else np.array([0.0], dtype=float)
        zeros = np.zeros_like(x, dtype=float)
        return PlaneFEMResult(
            x_global=x,
            disp_global_mm=zeros.copy(),
            shear_global_kN=zeros.copy(),
            moment_global_kNm=zeros.copy(),
            reactions_kN=np.zeros(len(support_x), dtype=float),
            support_x=np.array(support_x, dtype=float),
            span_disp_max_mm=[0.0] * len(self.lengths_m),
            span_x_ranges=[(float(sum(self.lengths_m[:i])), float(sum(self.lengths_m[:i + 1]))) for i in range(len(self.lengths_m))],
            max_abs_v=0.0,
            max_abs_m=0.0,
            max_abs_defl_mm=0.0,
        )

    def _empty_torsion_result(self) -> TorsionResult:
        support_x = np.cumsum([0.0] + self.lengths_m)
        x = np.array(support_x, dtype=float) if len(support_x) else np.array([0.0], dtype=float)
        zeros = np.zeros_like(x, dtype=float)
        return TorsionResult(
            x_global=x,
            phi_global_rad=zeros.copy(),
            torque_global_kNm=zeros.copy(),
            reactions_kNm=np.zeros(len(support_x), dtype=float),
            support_x=np.array(support_x, dtype=float),
            max_abs_t=0.0,
            max_abs_phi=0.0,
        )

    def wel_z_mm3(self) -> float:
        # Champ optionnel "Wel_z" dans le JSON pour les profilés asymétriques (U/C)
        if "Wel_z" in self.sec:
            return float(self.sec["Wel_z"])
        if self._is_channel():
            # Approximation conservatrice : centroïde estimé à ez ≈ b/5, fibre la plus éloignée = b - ez
            b, tw, tf = self.sec["b"], self.sec["tw"], self.sec["tf"]
            hw = max(self.sec["h"] - 2.0 * tf, 1e-9)
            A_web = hw * tw
            A_flange = 2.0 * b * tf
            ez = (A_flange * b / 2.0 + A_web * tw / 2.0) / max(self.sec["A"], 1e-9)
            e_max = max(ez, b - ez)
            return self.sec["Iz"] / max(e_max, 1e-9)
        return 2.0 * self.sec["Iz"] / max(self.sec["b"], 1e-9)

    def avy_mm2_approx(self) -> float:
        return max(2.0 * self.sec["b"] * self.sec["tf"], 1e-9)

    def torsional_modulus_sv_approx_mm3(self) -> float:
        h = self.sec["h"]
        b = self.sec["b"]
        tw = self.sec["tw"]
        tf = self.sec["tf"]
        hw = max(h - 2.0 * tf, 1e-9)
        c = max((b - tw) / 2.0, 1e-9)
        r_t = max(c, tf * c / max(tw, 1e-9) + hw / 2.0)
        return self.sec["It"] / max(r_t, 1e-9)

    def classify_section(self) -> Dict[str, float]:
        sec = self.sec

        if self._is_channel():
            # Semelle en console (element en saillie, un seul bord libre) : c = b - tw - r
            c_flange = max(sec["b"] - sec["tw"] - sec["r"], 1e-9)
        else:
            # Semelle de profilé en I/H : c = b/2 - tw/2 - r (demi-saillie symétrique)
            c_flange = max(sec["b"] / 2.0 - sec["tw"] / 2.0 - sec["r"], 1e-9)
        ratio_flange = c_flange / sec["tf"]
        lims_flange = {1: 9 * self.eps, 2: 10 * self.eps, 3: 14 * self.eps}
        class_flange = 4
        for cls_, lim in lims_flange.items():
            if ratio_flange <= lim:
                class_flange = cls_
                break

        c_web = sec["h"] - 2 * sec["tf"] - 2 * sec["r"]
        ratio_web = c_web / sec["tw"]
        lims_web = {1: 72 * self.eps, 2: 83 * self.eps, 3: 124 * self.eps}
        class_web = 4
        for cls_, lim in lims_web.items():
            if ratio_web <= lim:
                class_web = cls_
                break

        return {
            "eps": self.eps,
            "is_channel": self._is_channel(),
            "c_flange": c_flange,
            "ratio_flange": ratio_flange,
            "limits_flange": lims_flange,
            "class_flange": class_flange,
            "c_web": c_web,
            "ratio_web": ratio_web,
            "limits_web": lims_web,
            "class_web": class_web,
            "class_section": max(class_flange, class_web),
        }

    def _rho_internal(self, lambda_p: float, psi: float) -> float:
        if lambda_p <= 0:
            return 1.0
        lambda_bar_0 = 0.5 + math.sqrt(max(0.085 - 0.055 * psi, 0.0))
        if lambda_p <= lambda_bar_0:
            return 1.0
        rho = (lambda_p - 0.055 * (3.0 + psi)) / (lambda_p ** 2)
        return max(0.0, min(1.0, rho))

    def _rho_outstand(self, lambda_p: float) -> float:
        if lambda_p <= 0:
            return 1.0
        if lambda_p <= 0.748:
            return 1.0
        rho = (lambda_p - 0.188) / (lambda_p ** 2)
        return max(0.0, min(1.0, rho))

    def _effective_class4_major_bending(self) -> Dict[str, float]:
        sec = self.sec
        h = sec["h"]
        b = sec["b"]
        tw = sec["tw"]
        tf = sec["tf"]
        r = sec["r"]
        eps = self.eps

        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
        hw = h - 2.0 * tf - 2.0 * r

        ksigma_flange = 0.43
        lambda_p_flange = (c_flange / tf) / (28.4 * eps * math.sqrt(ksigma_flange))
        rho_flange = self._rho_outstand(lambda_p_flange)
        c_eff = rho_flange * c_flange

        bc_web = hw / 2.0
        ksigma_web = 23.9
        lambda_p_web = (bc_web / tw) / (28.4 * eps * math.sqrt(ksigma_web))
        rho_web = self._rho_internal(lambda_p_web, psi=-1.0)
        beff_web = rho_web * bc_web

        b_eff_top = tw + 2.0 * c_eff
        b_bot = b

        z_top_flange = h / 2.0 - tf / 2.0
        z_web_top = h / 2.0 - tf
        z_bot_flange = -h / 2.0 + tf / 2.0
        z_web_centroid = z_web_top - beff_web / 2.0

        A_top = b_eff_top * tf
        A_web_c = tw * beff_web
        A_bot = b_bot * tf
        A_web_t = tw * (hw - bc_web)

        z_web_t_centroid = (-h / 2.0 + tf) + (hw - bc_web) / 2.0

        areas = np.array([A_top, A_web_c, A_bot, A_web_t], dtype=float)
        zs = np.array([z_top_flange, z_web_centroid, z_bot_flange, z_web_t_centroid], dtype=float)

        Aeff = float(np.sum(areas))
        zG = float(np.sum(areas * zs) / Aeff)

        I_top = b_eff_top * tf ** 3 / 12.0 + A_top * (z_top_flange - zG) ** 2
        I_web_c = tw * beff_web ** 3 / 12.0 + A_web_c * (z_web_centroid - zG) ** 2
        I_bot = b_bot * tf ** 3 / 12.0 + A_bot * (z_bot_flange - zG) ** 2
        I_web_t = tw * (hw - bc_web) ** 3 / 12.0 + A_web_t * (z_web_t_centroid - zG) ** 2

        Ieff_y = float(I_top + I_web_c + I_bot + I_web_t)
        z_top_ext = h / 2.0 - zG
        z_bot_ext = zG + h / 2.0
        Weff_top = Ieff_y / max(z_top_ext, 1e-9)
        Weff_bot = Ieff_y / max(z_bot_ext, 1e-9)

        return {
            "Aeff_mm2": Aeff,
            "Ieff_y_mm4": Ieff_y,
            "Weff_top_mm3": Weff_top,
            "Weff_bot_mm3": Weff_bot,
            "zG_eff_mm": zG,
            "rho_flange": rho_flange,
            "rho_web": rho_web,
            "c_eff_mm": c_eff,
            "beff_web_mm": beff_web,
            "b_eff_top_mm": b_eff_top,
        }

    def effective_section_properties(self) -> Dict[str, float]:
        cls = self.classify_section()["class_section"]
        if cls < 4:
            return {
                "class_section": cls,
                "Aeff_mm2": self.sec["A"],
                "Ieff_y_mm4": self.sec["Iy"],
                "Weff_top_mm3": self.sec["Wel"],
                "Weff_bot_mm3": self.sec["Wel"],
                "is_effective": False,
            }
        data = self._effective_class4_major_bending()
        data["class_section"] = cls
        data["is_effective"] = True
        return data
    
    def effective_section_properties_axial(self) -> Dict[str, float]:
        cls = self.classify_section()["class_section"]
        sec = self.sec

        if cls < 4:
            return {
                "class_section": cls,
                "is_effective": False,
                "case": "axial",
                "Aeff_mm2": sec["A"],
                "Ieff_y_mm4": sec["Iy"],
                "zG_eff_mm": 0.0,
                "details": {},
            }

        h = sec["h"]
        b = sec["b"]
        tw = sec["tw"]
        tf = sec["tf"]
        r = sec["r"]

        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_flange = tw + flange_eff["beff_mm"]
            y0_flange = 0.0
            y0_web = 0.0
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_flange = tw + 2.0 * flange_eff["beff_mm"]
            y0_flange = -b_eff_flange / 2.0
            y0_web = -tw / 2.0

        hw = max(h - 2.0 * tf - 2.0 * r, 1e-9)
        web_eff = self._effective_internal_element(hw, tw, psi=1.0)
        h_eff_web = web_eff["beff_mm"]

        # rectangles efficaces
        rects = [
            (y0_flange,  h / 2.0 - tf, b_eff_flange, tf),         # semelle haute
            (y0_web,    -h_eff_web / 2.0, tw, h_eff_web),         # âme
            (y0_flange, -h / 2.0, b_eff_flange, tf),              # semelle basse
        ]

        areas = []
        zc = []
        Iy_parts = []
        for y0, z0, w, hh in rects:
            A = w * hh
            z = z0 + hh / 2.0
            areas.append(A)
            zc.append(z)

        Aeff = float(sum(areas))
        zG = float(sum(A * z for A, z in zip(areas, zc)) / max(Aeff, 1e-9))

        for (y0, z0, w, hh), A, z in zip(rects, areas, zc):
            Iy_local = w * hh ** 3 / 12.0
            Iy_parts.append(Iy_local + A * (z - zG) ** 2)

        Ieff_y = float(sum(Iy_parts))

        return {
            "class_section": cls,
            "is_effective": True,
            "case": "axial",
            "Aeff_mm2": Aeff,
            "Ieff_y_mm4": Ieff_y,
            "zG_eff_mm": zG,
            "details": {
                "flange": flange_eff,
                "web": web_eff,
                "b_eff_flange_mm": b_eff_flange,
                "h_eff_web_mm": h_eff_web,
            },
        }

    def effective_section_properties_major_bending(self) -> Dict[str, float]:
        cls = self.classify_section()["class_section"]
        sec = self.sec

        if cls < 4:
            return {
                "class_section": cls,
                "is_effective": False,
                "case": "major_bending",
                "Aeff_mm2": sec["A"],
                "Ieff_y_mm4": sec["Iy"],
                "Weff_top_mm3": sec["Wel"],
                "Weff_bot_mm3": sec["Wel"],
                "zG_eff_mm": 0.0,
                "details": {},
            }

        h = sec["h"]
        b = sec["b"]
        tw = sec["tw"]
        tf = sec["tf"]
        r = sec["r"]
        hw = max(h - 2.0 * tf - 2.0 * r, 1e-9)

        # Semelle comprimée
        if self._is_channel():
            c_flange = max(b - tw - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_top = tw + flange_eff["beff_mm"]
            y0_top = 0.0
            y0_bot = 0.0
            y0_web = 0.0
        else:
            c_flange = max(b / 2.0 - tw / 2.0 - r, 1e-9)
            flange_eff = self._effective_outstand_element(c_flange, tf, psi=1.0)
            b_eff_top = tw + 2.0 * flange_eff["beff_mm"]
            y0_top = -b_eff_top / 2.0
            y0_bot = -b / 2.0
            y0_web = -tw / 2.0

        # Âme : gradient de compression / traction -> psi = -1
        web_eff = self._effective_internal_element(hw, tw, psi=-1.0)
        h_eff_web_comp = web_eff["beff_mm"]   # uniquement partie comprimée efficace
        h_web_tension = hw / 2.0              # partie tendue pleine

        rects = [
            (y0_top, h / 2.0 - tf, b_eff_top, tf),                    # semelle haute efficace
            (y0_web, h / 2.0 - tf - h_eff_web_comp, tw, h_eff_web_comp),  # âme comprimée efficace
            (y0_bot, -h / 2.0, b, tf),                               # semelle basse pleine
            (y0_web, -h / 2.0 + tf, tw, h_web_tension),              # demi-âme tendue pleine
        ]

        areas = []
        zc = []
        Iy_parts = []
        for y0, z0, w, hh in rects:
            A = w * hh
            z = z0 + hh / 2.0
            areas.append(A)
            zc.append(z)

        Aeff = float(sum(areas))
        zG = float(sum(A * z for A, z in zip(areas, zc)) / max(Aeff, 1e-9))

        for (y0, z0, w, hh), A, z in zip(rects, areas, zc):
            Iy_local = w * hh ** 3 / 12.0
            Iy_parts.append(Iy_local + A * (z - zG) ** 2)

        Ieff_y = float(sum(Iy_parts))
        z_top_ext = h / 2.0 - zG
        z_bot_ext = zG + h / 2.0

        return {
            "class_section": cls,
            "is_effective": True,
            "case": "major_bending",
            "Aeff_mm2": Aeff,
            "Ieff_y_mm4": Ieff_y,
            "Weff_top_mm3": Ieff_y / max(z_top_ext, 1e-9),
            "Weff_bot_mm3": Ieff_y / max(z_bot_ext, 1e-9),
            "zG_eff_mm": zG,
            "details": {
                "flange_top": flange_eff,
                "web_comp": web_eff,
                "b_eff_top_mm": b_eff_top,
                "h_eff_web_comp_mm": h_eff_web_comp,
            },
        }


    def effective_section_properties(self) -> Dict[str, float]:
        # compatibilité avec le reste du code
        return self.effective_section_properties_major_bending()

    def resistances(self) -> Dict[str, float]:
        sec = self.sec
        cls = self.classify_section()["class_section"]
        eff_b = self.effective_section_properties_major_bending()
        eff_n = self.effective_section_properties_axial()

        if cls <= 2:
            Wy = sec["Wpl"]
            moment_label_y = "Mpl,y,Rd"
        elif cls == 3:
            Wy = sec["Wel"]
            moment_label_y = "Mel,y,Rd"
        else:
            Wy = eff_b["Weff_top_mm3"]
            moment_label_y = "Meff,y,Rd"

        Wz = self.wel_z_mm3()

        Npl_Rd = sec["A"] * self.fy / GAMMA_M0 / 1e3
        Nc_Rd = (eff_n["Aeff_mm2"] if eff_n["is_effective"] else sec["A"]) * self.fy / GAMMA_M0 / 1e3

        return {
            "My_Rd_kNm": Wy * self.fy / GAMMA_M0 / 1e6,
            "Mz_Rd_kNm": Wz * self.fy / GAMMA_M0 / 1e6,
            "Vz_Rd_kN": sec["Av"] * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
            "Vy_Rd_kN_approx": self.avy_mm2_approx() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
            "Npl_Rd_kN": Npl_Rd,
            "Nc_Rd_kN": Nc_Rd,
            "T_Rd_kNm_approx": self.torsional_modulus_sv_approx_mm3() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e6,
            "moment_label_y": moment_label_y,
            "moment_label_z": "Mel,z,Rd (élastique conservatif)",
            "Wy_used_mm3": Wy,
            "Wz_used_mm3": Wz,
            "effective_bending": eff_b,
            "effective_axial": eff_n,
        }
    

    def axial_force_check(self, n_ed_kN: float) -> CheckResult:
        res = self.resistances()
        n_abs = abs(n_ed_kN)

        # Convention : n_ed_kN < 0 = compression, n_ed_kN > 0 = traction
        if n_ed_kN <= 0.0:
            n_rd = res["Nc_Rd_kN"]
            label = "Effort normal N (compression)"
        else:
            n_rd = res["Npl_Rd_kN"]
            label = "Effort normal N (traction)"

        ratio = 0.0 if n_rd <= 1e-12 else n_abs / n_rd
        return CheckResult(
            label,
            ratio,
            ratio <= 1.0,
            f"Ned = {n_ed_kN:.2f} kN ; NRd = {n_rd:.2f} kN",
        )


    def moment_shear_reduced_major_resistance(self, v_ed_kN: float) -> Dict[str, float]:
        res = self.resistances()
        v_pl = res["Vz_Rd_kN"]
        m_base = res["My_Rd_kNm"]

        if v_pl <= 1e-12 or v_ed_kN <= 0.5 * v_pl:
            return {"rho": 0.0, "Mv_Rd_kNm": m_base, "reduced": False}

        rho = (2.0 * v_ed_kN / v_pl - 1.0) ** 2
        rho = max(0.0, min(1.0, rho))

        # formule générale conservative du support de cours
        wy = res["Wy_used_mm3"]
        mv_rd = wy * (1.0 - rho) * self.fy / GAMMA_M0 / 1e6

        return {"rho": rho, "Mv_Rd_kNm": mv_rd, "reduced": True}


    def moment_shear_interaction_check(self, m_ed_kNm: float, v_ed_kN: float) -> CheckResult:
        data = self.moment_shear_reduced_major_resistance(v_ed_kN)
        mv_rd = data["Mv_Rd_kNm"]
        ratio = 0.0 if mv_rd <= 1e-12 else abs(m_ed_kNm) / mv_rd

        return CheckResult(
            "Interaction VEd - MEd (axe fort)",
            ratio,
            ratio <= 1.0,
            (
                f"Vz,Ed = {v_ed_kN:.2f} kN ; My,Ed = {m_ed_kNm:.2f} kNm ; "
                f"rho = {data['rho']:.3f} ; Mv,Rd = {mv_rd:.2f} kNm"
            ),
        )


    def moment_normal_interaction_check(self, m_ed_kNm: float, n_ed_kN: float, axis: str = "y") -> CheckResult:
        res = self.resistances()
        cls = self.classify_section()["class_section"]
        n_ed = max(-n_ed_kN, 0.0)  # valeur positive de compression pour interaction
        
        if axis == "y":
            m_rd = res["My_Rd_kNm"]
            title = "Interaction NEd - MEd (My)"
            eff_b = res["effective_bending"]
            e_shift_mm = eff_b.get("zG_eff_mm", 0.0) if eff_b.get("is_effective", False) else 0.0
        else:
            m_rd = res["Mz_Rd_kNm"]
            title = "Interaction NEd - MEd (Mz)"
            e_shift_mm = 0.0

        if n_ed <= 1e-12:
            return CheckResult(title, 0.0, True, f"Ned = {n_ed_kN:.2f} kN ; interaction inactive")

        if cls <= 2:
            n = n_ed / max(res["Npl_Rd_kN"], 1e-12)
            mn_rd = m_rd * max(0.0, 1.0 - n ** 2)
            ratio = 0.0 if mn_rd <= 1e-12 else abs(m_ed_kNm) / mn_rd
            detail = (
                f"Ned = {n_ed:.2f} kN ; n = Ned/Npl,Rd = {n:.3f} ; "
                f"MEd = {m_ed_kNm:.2f} kNm ; MN,Rd = {mn_rd:.2f} kNm"
            )
            return CheckResult(title, ratio, ratio <= 1.0, detail)

        if cls == 3:
            n_ratio = n_ed / max(res["Nc_Rd_kN"], 1e-12)
            m_ratio = abs(m_ed_kNm) / max(m_rd, 1e-12)
            ratio = n_ratio + m_ratio
            detail = (
                f"Ned/NRd = {n_ratio:.3f} ; MEd/MRd = {m_ratio:.3f} ; "
                f"Ned = {n_ed:.2f} kN ; MEd = {m_ed_kNm:.2f} kNm"
            )
            return CheckResult(title, ratio, ratio <= 1.0, detail)

        # Classe 4 : section efficace + moment additionnel N * e
        m_add = n_ed * e_shift_mm / 1000.0
        m_eff_ed = abs(m_ed_kNm) + abs(m_add)
        n_ratio = n_ed / max(res["Nc_Rd_kN"], 1e-12)
        m_ratio = m_eff_ed / max(m_rd, 1e-12)
        ratio = n_ratio + m_ratio

        detail = (
            f"Ned = {n_ed:.2f} kN ; e = {e_shift_mm:.2f} mm ; "
            f"MEd = {m_ed_kNm:.2f} kNm ; N*e = {m_add:.2f} kNm ; "
            f"(N/NRd) + (Meff/MRd) = {ratio:.3f}"
        )
        return CheckResult(title, ratio, ratio <= 1.0, detail)


    def get_ltb_curve_data(self) -> Dict[str, float]:
        h_over_b = self.sec["h"] / max(self.sec["b"], 1e-9)
        if h_over_b <= 2.0:
            curve_name = "a"
            alpha_lt = 0.21
        else:
            curve_name = "b"
            alpha_lt = 0.34
        return {
            "curve_name": curve_name,
            "alpha_lt": alpha_lt,
            "h_over_b": h_over_b,
            "kz": 1.0,
            "kw": 1.0,
        }

    def _c1_end_moment(self, psi: float) -> float:
        return min(2.60, max(1.0, 1.77 - 1.04 * psi + 0.27 * psi * psi))

    def _ltb_load_case_coeffs(self, q: float, L_m: float, M0: float, M4: float) -> Dict[str, float]:
        tol = 1e-9
        q_abs = abs(q)
        m_load = q_abs * L_m * L_m / 8.0
        max_end = max(abs(M0), abs(M4))
        psi = None
        if max_end > tol:
            psi = M4 / M0 if abs(M0) >= tol else 1.0
            psi = max(-1.0, min(1.0, psi))

        if q_abs <= tol and max_end > tol:
            C1 = self._c1_end_moment(psi if psi is not None else 1.0)
            return {
                "load_case": "end_moment",
                "psi": psi,
                "mu": 0.0,
                "C1": C1,
                "C2": 0.0,
                "C3": 1.0,
                "coeff_source": "Eq. (2) / Table 1 - end moment loading, kz = 1.0",
                "exact_case": True,
            }

        if q_abs > tol and max_end <= max(1e-6, 0.05 * max(m_load, 1e-9)):
            return {
                "load_case": "uniform_load",
                "psi": 0.0,
                "mu": 1.0,
                "C1": 1.12,
                "C2": 0.45,
                "C3": 0.525,
                "coeff_source": "Table 2 - uniform load, kz = 1.0",
                "exact_case": True,
            }

        Mref = max(max_end, max(m_load, 1e-9))
        mu = (q_abs * L_m * L_m / 8.0) / Mref
        C1 = self._c1_end_moment(psi if psi is not None else 0.0)
        return {
            "load_case": "combined_udl_end_moments",
            "psi": psi if psi is not None else 0.0,
            "mu": mu,
            "C1": C1,
            "C2": 0.45,
            "C3": 0.525,
            "coeff_source": "Approximation: C1 from Eq. (2) end moments + C2/C3 from Table 2 UDL, kz = 1.0",
            "exact_case": False,
        }

    def ltb_sn003(self, major: PlaneFEMResult) -> Dict[str, object]:
        sec = self.sec
        cls = self.classify_section()["class_section"]
        eff = self.effective_section_properties()
        curve = self.get_ltb_curve_data()

        if cls <= 2:
            W = sec["Wpl"]
        elif cls == 3:
            W = sec["Wel"]
        else:
            W = eff["Weff_top_mm3"]

        Iz_minor = sec["Iz"]
        It = sec["It"]
        Iw = sec["Iw"]
        alpha_lt = curve["alpha_lt"]
        kz = curve["kz"]
        kw = curve["kw"]

        zj_mm = 0.0
        x = major.x_global
        m = major.moment_global_kNm
        span_details = []
        overall = None

        for i, L_m in enumerate(self.lengths_m):
            x0 = sum(self.lengths_m[:i])
            x1 = x0 + L_m
            mask = (x >= x0 - 1e-12) & (x <= x1 + 1e-12)
            xs = x[mask]
            ms = m[mask]
            if len(xs) < 2:
                continue

            L_mm = L_m * 1000.0
            med_span = float(np.max(np.abs(ms)))

            M0 = float(np.interp(x0, xs, ms))
            M1 = float(np.interp(x0 + 0.25 * L_m, xs, ms))
            M2 = float(np.interp(x0 + 0.50 * L_m, xs, ms))
            M3 = float(np.interp(x0 + 0.75 * L_m, xs, ms))
            M4 = float(np.interp(x1, xs, ms))
            q = self.loads_qz_kN_m[i]

            coeffs = self._ltb_load_case_coeffs(q=q, L_m=L_m, M0=M0, M4=M4)
            C1 = coeffs["C1"]
            C2 = coeffs["C2"]
            C3 = coeffs["C3"]
            zg_mm = self.load_height_mm

            prefactor = C1 * (math.pi ** 2 * self.e_mpa * Iz_minor) / ((kz * L_mm) ** 2)
            sqrt_term = ((kz / kw) ** 2) * (Iw / Iz_minor) + (((kz * L_mm) ** 2) * G_MPA * It) / (math.pi ** 2 * self.e_mpa * Iz_minor) + (C2 * zg_mm - C3 * zj_mm) ** 2
            mcr_nmm = prefactor * (math.sqrt(max(sqrt_term, 1e-18)) - (C2 * zg_mm - C3 * zj_mm))

            lambda_lt = math.sqrt(max(W * self.fy / max(mcr_nmm, 1e-9), 1e-12))
            phi_lt = 0.5 * (1.0 + alpha_lt * (lambda_lt - 0.2) + lambda_lt ** 2)
            chi_lt = min(1.0, 1.0 / (phi_lt + math.sqrt(max(phi_lt ** 2 - lambda_lt ** 2, 1e-12))))
            mb_rd_knm = chi_lt * W * self.fy / GAMMA_M1 / 1e6
            ratio = 0.0 if mb_rd_knm <= 1e-12 else med_span / mb_rd_knm

            detail = {
                "span": i + 1,
                "L_m": L_m,
                "q_kNm": self.loads_qz_kN_m[i],
                "M_samples_kNm": [M0, M1, M2, M3, M4],
                "MEd_span_kNm": med_span,
                "psi": coeffs["psi"],
                "mu": coeffs["mu"],
                "load_case": coeffs["load_case"],
                "coeff_source": coeffs["coeff_source"],
                "exact_case": coeffs["exact_case"],
                "C1": C1,
                "C2": C2,
                "C3": C3,
                "zg_mm": zg_mm,
                "zj_mm": zj_mm,
                "Mcr_kNm": mcr_nmm / 1e6,
                "lambda_lt": lambda_lt,
                "phi_lt": phi_lt,
                "chi_lt": chi_lt,
                "Mb_Rd_kNm": mb_rd_knm,
                "ratio": ratio,
                "ok": ratio <= 1.0,
                "curve_name": curve["curve_name"],
                "alpha_lt": curve["alpha_lt"],
                "h_over_b": curve["h_over_b"],
                "kz": kz,
                "kw": kw,
            }
            span_details.append(detail)

            if overall is None or ratio > overall["ratio"]:
                overall = detail

        if overall is None:
            overall = {
                "span": 1,
                "L_m": max(self.lengths_m),
                "q_kNm": 0.0,
                "M_samples_kNm": [0, 0, 0, 0, 0],
                "MEd_span_kNm": 0.0,
                "psi": None,
                "mu": 0.0,
                "load_case": "none",
                "coeff_source": "Aucune travée disponible",
                "exact_case": True,
                "C1": 1.0,
                "C2": 0.0,
                "C3": 1.0,
                "zg_mm": self.load_height_mm,
                "zj_mm": 0.0,
                "Mcr_kNm": 0.0,
                "lambda_lt": 0.0,
                "phi_lt": 0.0,
                "chi_lt": 1.0,
                "Mb_Rd_kNm": 0.0,
                "ratio": 0.0,
                "ok": True,
                "curve_name": curve["curve_name"],
                "alpha_lt": curve["alpha_lt"],
                "h_over_b": curve["h_over_b"],
                "kz": kz,
                "kw": kw,
            }

        return {
            "overall": overall,
            "spans": span_details,
            "effective": eff,
            "curve": curve,
            "note": (
                "Mcr calculé avec la formule générale pour section bi-symétrique (zj = 0) : "
                "Mcr = C1*pi²*E*Iz/(kz*L)² * (sqrt((kz/kw)²*Iw/Iz + (kz*L)²*G*It/(pi²*E*Iz) + (C2*zg)²) - C2*zg). "
                "Cas exacts implémentés : end moments purs et charge uniformément répartie pure, kz = kw = 1.0. "
                "Pour les cas combinés end moments + UDL, une approximation explicite est utilisée et signalée dans le détail."
            ),
        }

    def run_fem_plane(
        self,
        I_mm4: float,
        loads_kN_per_m: List[float],
        disp_locks: List[bool],
        rot_locks: List[bool],
        moments_kNm_per_m: Optional[List[float]] = None,
        point_loads_kN: Optional[List[float]] = None,
        point_loads_alpha: Optional[List[float]] = None,
    ) -> PlaneFEMResult:
        moments_kNm_per_m = moments_kNm_per_m or [0.0] * len(self.lengths_m)
        point_loads_kN = point_loads_kN or [0.0] * len(self.lengths_m)
        point_loads_alpha = point_loads_alpha or [0.5] * len(self.lengths_m)

        has_load = self._plane_has_any_load(loads_kN_per_m, moments_kNm_per_m) or any(abs(p) > 1e-12 for p in point_loads_kN)
        stable = self._plane_is_stable(disp_locks, rot_locks)
        if not stable:
            if has_load:
                raise ValueError(
                    "Système instable dans un plan de flexion : il faut au moins 1 blocage de translation "
                    "et 2 blocages au total (translation + rotation) dans ce plan."
                )
            return self._empty_plane_result()

        n_elem = len(self.lengths_m)
        n_nodes = n_elem + 1
        dof = 2 * n_nodes

        K = np.zeros((dof, dof), dtype=float)
        F = np.zeros(dof, dtype=float)

        EI = self.e_mpa * I_mm4

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            q = loads_kN_per_m[e]
            mbar = moments_kNm_per_m[e] * 1000.0
            P_kN = point_loads_kN[e]
            P_N = P_kN * 1000.0  # kN → N
            alpha = min(max(float(point_loads_alpha[e]), 1e-6), 1.0 - 1e-6)
            a_p = alpha * L   # position en mm depuis l'extrémité gauche
            b_p = L - a_p

            ke = EI / (L ** 3) * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
                ],
                dtype=float,
            )
            fe_q = np.array(
                [
                    -q * L / 2.0,
                    -q * L ** 2 / 12.0,
                    -q * L / 2.0,
                    q * L ** 2 / 12.0,
                ],
                dtype=float,
            )
            fe_m = np.array([-mbar, 0.0, mbar, 0.0], dtype=float)
            # Forces nodales fixes pour charge concentrée en position générale a_p
            fe_P = np.array([
                -P_N * b_p ** 2 * (3.0 * a_p + b_p) / L ** 3,
                -P_N * a_p * b_p ** 2 / L ** 2,
                -P_N * a_p ** 2 * (3.0 * b_p + a_p) / L ** 3,
                +P_N * a_p ** 2 * b_p / L ** 2,
            ], dtype=float)
            fe = fe_q + fe_m + fe_P

            idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            for i in range(4):
                F[idx[i]] += fe[i]
                for j in range(4):
                    K[idx[i], idx[j]] += ke[i, j]

        restrained = []
        for node in range(n_nodes):
            if disp_locks[node]:
                restrained.append(2 * node)
            if rot_locks[node]:
                restrained.append(2 * node + 1)

        restrained = sorted(set(restrained))
        free = [i for i in range(dof) if i not in restrained]

        U = np.zeros(dof, dtype=float)
        if free:
            Kff = K[np.ix_(free, free)]
            Ff = F[free]
            try:
                U[free] = np.linalg.solve(Kff, Ff)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Matrice singulière dans le solveur de flexion : vérifie les blocages de translation/rotation dans ce plan."
                ) from exc

        reactions = K @ U - F

        x_list, v_list, s_list, m_list = [], [], [], []
        span_disp_max_mm: List[float] = []
        span_x_ranges: List[Tuple[float, float]] = []

        cumulative_x = 0.0
        max_m = max_v = max_w = 0.0

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            q = loads_kN_per_m[e]
            mbar = moments_kNm_per_m[e] * 1000.0
            P_kN = point_loads_kN[e]
            P_N = P_kN * 1000.0
            alpha = min(max(float(point_loads_alpha[e]), 1e-6), 1.0 - 1e-6)
            a_p = alpha * L   # mm depuis gauche
            b_p = L - a_p
            idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            ue = U[idx]

            ke = EI / (L ** 3) * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
                ],
                dtype=float,
            )
            fe_q = np.array(
                [
                    -q * L / 2.0,
                    -q * L ** 2 / 12.0,
                    -q * L / 2.0,
                    q * L ** 2 / 12.0,
                ],
                dtype=float,
            )
            fe_m = np.array([-mbar, 0.0, mbar, 0.0], dtype=float)
            fe_P = np.array([
                -P_N * b_p ** 2 * (3.0 * a_p + b_p) / L ** 3,
                -P_N * a_p * b_p ** 2 / L ** 2,
                -P_N * a_p ** 2 * (3.0 * b_p + a_p) / L ** 3,
                +P_N * a_p ** 2 * b_p / L ** 2,
            ], dtype=float)
            fe = fe_q + fe_m + fe_P
            endf = ke @ ue - fe

            npts = max(80, int(L_m * 50))
            xs = np.linspace(0.0, L, npts)
            xi = xs / L

            v1, th1, v2, th2 = ue
            N1 = 1 - 3 * xi ** 2 + 2 * xi ** 3
            N2 = L * (xi - 2 * xi ** 2 + xi ** 3)
            N3 = 3 * xi ** 2 - 2 * xi ** 3
            N4 = L * (-xi ** 2 + xi ** 3)
            w_h = N1 * v1 + N2 * th1 + N3 * v2 + N4 * th2

            w_p = -q * xs ** 2 * (L - xs) ** 2 / (24.0 * EI)
            # Solution particulière charge concentrée (poutre encastrée-encastrée, position générale a_p)
            mask_left = xs <= a_p
            w_p_P = np.where(
                mask_left,
                -P_N * b_p ** 2 * xs ** 2 * (3.0 * a_p * L - (3.0 * a_p + b_p) * xs) / (6.0 * EI * L ** 3),
                -P_N * a_p ** 2 * (L - xs) ** 2 * (3.0 * b_p * L - (3.0 * b_p + a_p) * (L - xs)) / (6.0 * EI * L ** 3),
            )
            wloc = w_h + w_p + w_p_P

            V1 = endf[0] / 1000.0
            M1 = -endf[1] / 1e6
            V = V1 - q * xs / 1000.0
            M = M1 + V1 * xs / 1000.0 - q * (xs / 1000.0) ** 2 / 2.0 - mbar * xs / 1e6
            # Saut dû à la charge ponctuelle à la position a_p
            V = V - np.where(xs >= a_p, P_kN, 0.0)
            M = M - np.where(xs >= a_p, P_kN * (xs - a_p) / 1000.0, 0.0)

            x_global = cumulative_x + xs / 1000.0

            span_w_max = float(np.max(np.abs(wloc)))
            span_disp_max_mm.append(span_w_max)
            span_x_ranges.append((cumulative_x, cumulative_x + L_m))

            if e > 0:
                x_global = x_global[1:]
                V = V[1:]
                M = M[1:]
                wloc = wloc[1:]

            x_list.append(x_global)
            s_list.append(V)
            m_list.append(M)
            v_list.append(wloc)

            cumulative_x += L_m
            max_m = max(max_m, float(np.max(np.abs(M))))
            max_v = max(max_v, float(np.max(np.abs(V))))
            max_w = max(max_w, span_w_max)

        support_x = np.cumsum([0.0] + self.lengths_m)

        return PlaneFEMResult(
            x_global=np.concatenate(x_list),
            disp_global_mm=np.concatenate(v_list),
            shear_global_kN=np.concatenate(s_list),
            moment_global_kNm=np.concatenate(m_list),
            reactions_kN=np.array([reactions[2 * i] / 1000.0 for i in range(n_nodes)]),
            support_x=np.array(support_x),
            span_disp_max_mm=span_disp_max_mm,
            span_x_ranges=span_x_ranges,
            max_abs_v=max_v,
            max_abs_m=max_m,
            max_abs_defl_mm=max_w,
        )

    def run_torsion_sv(self, torques_kNm_per_m: List[float], torsion_locks: List[bool]) -> TorsionResult:
        has_load = any(abs(float(t)) > 1e-12 for t in torques_kNm_per_m)
        stable = self._torsion_is_stable(torsion_locks)
        if not stable:
            if has_load:
                raise ValueError("Système instable en torsion : il faut au moins un blocage rx si mx est non nul.")
            return self._empty_torsion_result()

        n_elem = len(self.lengths_m)
        n_nodes = n_elem + 1
        dof = n_nodes

        K = np.zeros((dof, dof), dtype=float)
        F = np.zeros(dof, dtype=float)

        GJ = G_MPA * self.sec["It"]

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            m = torques_kNm_per_m[e] * 1000.0

            ke = (GJ / L) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float)
            fe = np.array([m * L / 2.0, m * L / 2.0], dtype=float)

            idx = [e, e + 1]
            for i in range(2):
                F[idx[i]] += fe[i]
                for j in range(2):
                    K[idx[i], idx[j]] += ke[i, j]

        restrained = [i for i, lock in enumerate(torsion_locks) if lock]
        free = [i for i in range(dof) if i not in restrained]

        U = np.zeros(dof, dtype=float)
        if free:
            Kff = K[np.ix_(free, free)]
            Ff = F[free]
            try:
                U[free] = np.linalg.solve(Kff, Ff)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Matrice singulière dans le solveur de torsion : vérifie les blocages rx.") from exc

        reactions = K @ U - F

        x_list, phi_list, t_list = [], [], []
        cumulative_x = 0.0
        max_t = max_phi = 0.0

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            m = torques_kNm_per_m[e] * 1000.0
            phi1 = U[e]
            phi2 = U[e + 1]

            npts = max(60, int(L_m * 40))
            xs = np.linspace(0.0, L, npts)
            xi = xs / L

            phi_h = (1.0 - xi) * phi1 + xi * phi2
            phi_p = m * xs * (L - xs) / (2.0 * GJ)
            phi = phi_h + phi_p

            T1 = reactions[e] / 1e6
            T = T1 - (m / 1000.0) * (xs / 1000.0)

            xg = cumulative_x + xs / 1000.0
            if e > 0:
                xg = xg[1:]
                phi = phi[1:]
                T = T[1:]

            x_list.append(xg)
            phi_list.append(phi)
            t_list.append(T)

            cumulative_x += L_m
            max_t = max(max_t, float(np.max(np.abs(T))))
            max_phi = max(max_phi, float(np.max(np.abs(phi))))

        return TorsionResult(
            x_global=np.concatenate(x_list) if x_list else np.array([]),
            phi_global_rad=np.concatenate(phi_list) if phi_list else np.array([]),
            torque_global_kNm=np.concatenate(t_list) if t_list else np.array([]),
            reactions_kNm=np.array(reactions / 1e6),
            support_x=np.cumsum([0.0] + self.lengths_m),
            max_abs_t=max_t,
            max_abs_phi=max_phi,
        )

    def biaxial_bending_check(self, my_ed_kNm: float, mz_ed_kNm: float, n_ed_kN: float = 0.0) -> CheckResult:
        eff = self.effective_section_properties()
        Aeff = eff["Aeff_mm2"] if eff["is_effective"] else self.sec["A"]
        wy_top = eff["Weff_top_mm3"] if eff["is_effective"] else self.sec["Wel"]
        wy_bot = eff["Weff_bot_mm3"] if eff["is_effective"] else self.sec["Wel"]
        wz = self.wel_z_mm3()

        sigma_n = n_ed_kN * 1e3 / Aeff
        sigma_my_top = my_ed_kNm * 1e6 / wy_top
        sigma_my_bot = my_ed_kNm * 1e6 / wy_bot
        sigma_mz = mz_ed_kNm * 1e6 / wz

        combos = [
            sigma_n + sigma_my_top + sigma_mz,
            sigma_n + sigma_my_top - sigma_mz,
            sigma_n - sigma_my_bot + sigma_mz,
            sigma_n - sigma_my_bot - sigma_mz,
        ]
        sigma_max = max(abs(s) for s in combos)
        sigma_rd = self.fy / GAMMA_M0
        ratio = sigma_max / sigma_rd

        return CheckResult(
            "Flexion bi-axiale (contrainte élastique)",
            ratio,
            ratio <= 1.0,
            (
                f"My,Ed = {my_ed_kNm:.2f} kNm ; Mz,Ed = {mz_ed_kNm:.2f} kNm ; "
                f"sigma,max = {sigma_max:.1f} MPa ; fy/gammaM0 = {sigma_rd:.1f} MPa"
            ),
        )

    def torsion_sv_check(self, torsion: TorsionResult) -> CheckResult:
        wt = self.torsional_modulus_sv_approx_mm3()
        t_rd = wt * self.fy / (math.sqrt(3.0) * GAMMA_M0) / 1e6
        ratio = torsion.max_abs_t / max(t_rd, 1e-12)
        return CheckResult(
            "Torsion Saint-Venant (approx.)",
            ratio,
            ratio <= 1.0,
            f"Ted,max = {torsion.max_abs_t:.2f} kNm ; TRd,approx = {t_rd:.2f} kNm",
        )

    def run_all(self):
        major = self.run_fem_plane(
            I_mm4=self.sec["Iy"],
            loads_kN_per_m=self.loads_qz_kN_m,
            disp_locks=[s["uz"] for s in self.supports],
            rot_locks=[s["ry"] for s in self.supports],
            moments_kNm_per_m=self.moments_my_kNm_m,
            point_loads_kN=self.loads_pz_kN,
            point_loads_alpha=self.loads_pz_alpha,
        )
        minor = self.run_fem_plane(
            I_mm4=self.sec["Iz"],
            loads_kN_per_m=self.loads_qy_kN_m,
            disp_locks=[s["uy"] for s in self.supports],
            rot_locks=[s["rz"] for s in self.supports],
            moments_kNm_per_m=self.moments_mz_kNm_m,
            point_loads_kN=self.loads_py_kN,
            point_loads_alpha=self.loads_py_alpha,
        )
        torsion = self.run_torsion_sv(
            torques_kNm_per_m=self.torsion_mx_kNm_m,
            torsion_locks=[s["rx"] for s in self.supports],
        )
        return major, minor, torsion

    def checks(self, major: PlaneFEMResult, minor: PlaneFEMResult, torsion: TorsionResult):
        cls = self.classify_section()
        res = self.resistances()
        ltb = self.ltb_sn003(major)

        # ── Flèches par travée — axe fort ──
        span_deflection_checks_major = []
        worst_defl_ratio_major = -1.0
        worst_span_major = None
        for i, (L_m, wmax) in enumerate(zip(self.lengths_m, major.span_disp_max_mm), start=1):
            wlim = L_m * 1000.0 / 300.0
            ratio = 0.0 if wlim <= 1e-12 else wmax / wlim
            item = {"span": i, "L_m": L_m, "wmax_mm": wmax, "wlim_mm": wlim, "ratio": ratio, "ok": ratio <= 1.0}
            span_deflection_checks_major.append(item)
            if ratio > worst_defl_ratio_major:
                worst_defl_ratio_major = ratio
                worst_span_major = item

        # ── Flèches par travée — axe faible ──
        span_deflection_checks_minor = []
        worst_defl_ratio_minor = -1.0
        worst_span_minor = None
        for i, (L_m, wmax) in enumerate(zip(self.lengths_m, minor.span_disp_max_mm), start=1):
            wlim = L_m * 1000.0 / 300.0
            ratio = 0.0 if wlim <= 1e-12 else wmax / wlim
            item = {"span": i, "L_m": L_m, "wmax_mm": wmax, "wlim_mm": wlim, "ratio": ratio, "ok": ratio <= 1.0}
            span_deflection_checks_minor.append(item)
            if ratio > worst_defl_ratio_minor:
                worst_defl_ratio_minor = ratio
                worst_span_minor = item

        # ── Efforts max par travée pour interactions N-M et V-M ──
        def _peak_abs_in_range(x_arr, v_arr, x0, x1):
            mask = (x_arr >= x0 - 1e-12) & (x_arr <= x1 + 1e-12)
            vs = v_arr[mask]
            if len(vs) == 0:
                return 0.0
            return float(np.max(np.abs(vs)))

        # Enveloppe Ned (la plus défavorable de toutes les travées)
        n_env = self.n_ed_kN_envelope

        # Check N global (enveloppe)
        n_chk = self.axial_force_check(n_env)

        # Interaction V-M et N-M par travée → on garde la pire
        worst_mv_chk = None
        worst_mn_y_chk = None
        worst_mn_z_chk = None
        span_interaction_details = []

        for i, L_m in enumerate(self.lengths_m):
            x0 = float(sum(self.lengths_m[:i]))
            x1 = x0 + L_m
            ned_i = self.n_ed_kN_per_span[i]

            my_i = _peak_abs_in_range(major.x_global, major.moment_global_kNm, x0, x1)
            vz_i = _peak_abs_in_range(major.x_global, major.shear_global_kN, x0, x1)
            mz_i = _peak_abs_in_range(minor.x_global, minor.moment_global_kNm, x0, x1)

            mv_i = self.moment_shear_interaction_check(my_i, vz_i)
            mn_y_i = self.moment_normal_interaction_check(my_i, ned_i, axis="y")
            mn_z_i = self.moment_normal_interaction_check(mz_i, ned_i, axis="z")

            span_interaction_details.append({
                "span": i + 1, "Ned": ned_i,
                "My": my_i, "Vz": vz_i, "Mz": mz_i,
                "mv": mv_i, "mn_y": mn_y_i, "mn_z": mn_z_i,
            })

            if worst_mv_chk is None or mv_i.ratio > worst_mv_chk.ratio:
                worst_mv_chk = mv_i
            if worst_mn_y_chk is None or mn_y_i.ratio > worst_mn_y_chk.ratio:
                worst_mn_y_chk = mn_y_i
            if worst_mn_z_chk is None or mn_z_i.ratio > worst_mn_z_chk.ratio:
                worst_mn_z_chk = mn_z_i

        mv_chk = worst_mv_chk or CheckResult("Interaction VEd-MEd", 0.0, True, "Aucune travée")
        mn_y_chk = worst_mn_y_chk or CheckResult("Interaction NEd-MEd (My)", 0.0, True, "Aucune travée")
        mn_z_chk = worst_mn_z_chk or CheckResult("Interaction NEd-MEd (Mz)", 0.0, True, "Aucune travée")

        # Flexion bi-axiale avec Ned enveloppe
        biax = self.biaxial_bending_check(
            my_ed_kNm=major.max_abs_m,
            mz_ed_kNm=minor.max_abs_m,
            n_ed_kN=n_env,
        )

        torsion_chk = self.torsion_sv_check(torsion)

        checks = [
            CheckResult("Classe de section", cls["class_section"] / 4.0, True, f"Classe = {cls['class_section']}"),
            n_chk,
            CheckResult(
                f"Flexion axe fort y ({res['moment_label_y']})",
                major.max_abs_m / res["My_Rd_kNm"] if res["My_Rd_kNm"] else 0.0,
                major.max_abs_m <= res["My_Rd_kNm"],
                f"My,Ed = {major.max_abs_m:.2f} kNm ; My,Rd = {res['My_Rd_kNm']:.2f} kNm",
            ),
            mv_chk,
            mn_y_chk,
            CheckResult(
                f"Flexion axe faible z ({res['moment_label_z']})",
                minor.max_abs_m / res["Mz_Rd_kNm"] if res["Mz_Rd_kNm"] else 0.0,
                minor.max_abs_m <= res["Mz_Rd_kNm"],
                f"Mz,Ed = {minor.max_abs_m:.2f} kNm ; Mz,Rd = {res['Mz_Rd_kNm']:.2f} kNm",
            ),
            mn_z_chk,
            biax,
            CheckResult(
                "Cisaillement Vz",
                major.max_abs_v / res["Vz_Rd_kN"] if res["Vz_Rd_kN"] else 0.0,
                major.max_abs_v <= res["Vz_Rd_kN"],
                f"Vz,Ed = {major.max_abs_v:.2f} kN ; Vz,Rd = {res['Vz_Rd_kN']:.2f} kN",
            ),
            CheckResult(
                "Cisaillement Vy (approx.)",
                minor.max_abs_v / res["Vy_Rd_kN_approx"] if res["Vy_Rd_kN_approx"] else 0.0,
                minor.max_abs_v <= res["Vy_Rd_kN_approx"],
                f"Vy,Ed = {minor.max_abs_v:.2f} kN ; Vy,Rd,approx = {res['Vy_Rd_kN_approx']:.2f} kN",
            ),
            CheckResult(
                "Déformation ELS axe fort (uz)",
                worst_span_major["ratio"] if worst_span_major else 0.0,
                bool(worst_span_major["ok"]) if worst_span_major else True,
                (
                    f"Travée critique = {worst_span_major['span']} ; wmax = {worst_span_major['wmax_mm']:.2f} mm ; "
                    f"wlim = L/300 = {worst_span_major['wlim_mm']:.2f} mm"
                    if worst_span_major
                    else "Aucune travée"
                ),
            ),
            CheckResult(
                "Déformation ELS axe faible (uy)",
                worst_span_minor["ratio"] if worst_span_minor else 0.0,
                bool(worst_span_minor["ok"]) if worst_span_minor else True,
                (
                    f"Travée critique = {worst_span_minor['span']} ; wmax = {worst_span_minor['wmax_mm']:.2f} mm ; "
                    f"wlim = L/300 = {worst_span_minor['wlim_mm']:.2f} mm"
                    if worst_span_minor
                    else "Aucune travée"
                ),
            ),
            CheckResult(
                "Déversement (My)",
                ltb["overall"]["ratio"],
                ltb["overall"]["ok"],
                (
                    f"Travée critique = {ltb['overall']['span']} ; My,Ed = {ltb['overall']['MEd_span_kNm']:.2f} kNm ; "
                    f"Mb,Rd = {ltb['overall']['Mb_Rd_kNm']:.2f} kNm"
                ),
            ),
            torsion_chk,
        ]
        return checks, span_deflection_checks_major, span_deflection_checks_minor, ltb, biax, torsion_chk, span_interaction_details

    def note_de_calcul(
        self,
        major: PlaneFEMResult,
        minor: PlaneFEMResult,
        torsion: TorsionResult,
        checks: List[CheckResult],
        span_deflection_checks_major: List[dict],
        span_deflection_checks_minor: List[dict],
        ltb: Dict,
    ) -> str:
        lines = []
        cls = self.classify_section()
        res = self.resistances()
        eff = self.effective_section_properties()
        sec = self.sec
        is_ch = cls.get("is_channel", False)

        sep = "─" * 72

        # ── 0) EN-TÊTE ─────────────────────────────────────────────────────────
        lines.append(sep)
        lines.append("NOTE DE CALCUL EC3 – POUTRE ACIER BI-AXIALE + TORSION")
        lines.append(sep)
        lines.append(f"Profil : {self.section_name}  |  Type : {'Profilé en U/C' if is_ch else 'Profilé en I/H'}")
        lines.append(f"fy = {self.fy:.1f} MPa  |  E = {self.e_mpa:.0f} MPa  |  G = {G_MPA:.0f} MPa")
        lines.append(f"γM0 = {GAMMA_M0:.2f}  |  γM1 = {GAMMA_M1:.2f}")
        lines.append(f"Nombre de travées : {len(self.lengths_m)}  |  Portées : {', '.join(f'{L:.2f} m' for L in self.lengths_m)}")
        lines.append(f"Ned par travée [kN] : {', '.join(f'{n:.2f}' for n in self.n_ed_kN_per_span)}")
        lines.append(f"Ned enveloppe (max |N|) = {self.n_ed_kN_envelope:.2f} kN")
        lines.append("")

        # ── 1) AXES ET CONVENTIONS ─────────────────────────────────────────────
        lines.append(sep)
        lines.append("1) AXES ET CONVENTIONS")
        lines.append(sep)
        lines.append("  x  : axe longitudinal de la poutre")
        lines.append("  y  : axe fort de section (horizontal, ⊥ à l'âme)")
        lines.append("  z  : axe faible de section (vertical, ⊥ aux semelles)")
        lines.append("  qz : charge répartie en z  →  effort tranchant Vz, moment My (axe fort)")
        lines.append("  qy : charge répartie en y  →  effort tranchant Vy, moment Mz (axe faible)")
        lines.append("  Pz : force ponctuelle en z  →  Vz, My")
        lines.append("  Py : force ponctuelle en y  →  Vy, Mz")
        lines.append("  my : moment réparti autour de y  →  My")
        lines.append("  mz : moment réparti autour de z  →  Mz")
        lines.append("  mx : couple réparti autour de x  →  torsion Tx")
        lines.append("  ux : blocage longitudinal (sans effort axial, n'influence pas les résultats)")
        if is_ch:
            lines.append("  NOTE : profilé U/C – axe de symétrie unique (z). Le centre de cisaillement")
            lines.append("         est décalé par rapport au centroïde. Les vérifications Mz et Vy")
            lines.append("         utilisent Wel,z et Av,y approchés.")
        lines.append("")

        # ── 2) PROPRIÉTÉS GÉOMÉTRIQUES ─────────────────────────────────────────
        lines.append(sep)
        lines.append("2) PROPRIÉTÉS GÉOMÉTRIQUES DU PROFIL")
        lines.append(sep)
        lines.append(f"  h   = {sec['h']:.1f} mm   (hauteur totale)")
        lines.append(f"  b   = {sec['b']:.1f} mm   (largeur de semelle)")
        lines.append(f"  tw  = {sec['tw']:.1f} mm   (épaisseur d'âme)")
        lines.append(f"  tf  = {sec['tf']:.1f} mm   (épaisseur de semelle)")
        lines.append(f"  r   = {sec['r']:.1f} mm   (rayon de congé)")
        lines.append(f"  A   = {sec['A']:.0f} mm²  (aire brute)")
        lines.append(f"  Av  = {sec['Av']:.0f} mm²  (aire de cisaillement z, catalogue)")
        lines.append(f"  Iy  = {sec['Iy']:.0f} mm⁴  (moment quadratique axe fort)")
        lines.append(f"  Wel,y = {sec['Wel']:.0f} mm³  (module élastique axe fort)")
        lines.append(f"  Wpl,y = {sec['Wpl']:.0f} mm³  (module plastique axe fort)")
        lines.append(f"  Iz  = {sec['Iz']:.0f} mm⁴  (moment quadratique axe faible)")
        lines.append(f"  It  = {sec['It']:.0f} mm⁴  (moment d'inertie de torsion de Saint-Venant)")
        lines.append(f"  Iw  = {sec['Iw']:.0f} mm⁶  (constante de gauchissement)")
        wz = self.wel_z_mm3()
        lines.append(f"  Wel,z (calc.) = {wz:.0f} mm³")
        if "Wel_z" in sec:
            lines.append(f"    → Champ 'Wel_z' fourni dans le catalogue : {sec['Wel_z']:.0f} mm³")
        elif is_ch:
            lines.append(f"    → Approximation centroïde : ez ≈ A_sem·(b/2) + A_âme·(tw/2)) / A")
        else:
            lines.append(f"    → Formule I/H symétrique : Wel,z = 2·Iz / b = 2·{sec['Iz']:.0f} / {sec['b']:.1f}")
        lines.append(f"  ε = √(235/fy) = √(235/{self.fy:.1f}) = {self.eps:.4f}")
        lines.append("")

        # ── 3) CLASSIFICATION ──────────────────────────────────────────────────
        lines.append(sep)
        lines.append("3) CLASSIFICATION DE LA SECTION (EN3 §5.5)")
        lines.append(sep)
        lines.append(f"  ε = √(235/fy) = {cls['eps']:.4f}")
        lines.append("")
        if is_ch:
            lines.append("  SEMELLE (élément en console, un bord libre) :")
            lines.append(f"    c = b - tw - r = {sec['b']:.1f} - {sec['tw']:.1f} - {sec['r']:.1f} = {cls['c_flange']:.2f} mm")
        else:
            lines.append("  SEMELLE (élément intérieur demi-saillie) :")
            lines.append(f"    c = b/2 - tw/2 - r = {sec['b']:.1f}/2 - {sec['tw']:.1f}/2 - {sec['r']:.1f} = {cls['c_flange']:.2f} mm")
        lines.append(f"    c/tf = {cls['c_flange']:.2f} / {sec['tf']:.1f} = {cls['ratio_flange']:.3f}")
        lines.append(f"    Limites : Cl.1 ≤ 9ε = {9*cls['eps']:.3f} | Cl.2 ≤ 10ε = {10*cls['eps']:.3f} | Cl.3 ≤ 14ε = {14*cls['eps']:.3f}")
        lines.append(f"    → Classe semelle = {cls['class_flange']}")
        lines.append("")
        lines.append("  ÂME (élément intérieur, flexion pure) :")
        lines.append(f"    c = h - 2·tf - 2·r = {sec['h']:.1f} - 2·{sec['tf']:.1f} - 2·{sec['r']:.1f} = {cls['c_web']:.2f} mm")
        lines.append(f"    c/tw = {cls['c_web']:.2f} / {sec['tw']:.1f} = {cls['ratio_web']:.3f}")
        lines.append(f"    Limites : Cl.1 ≤ 72ε = {72*cls['eps']:.3f} | Cl.2 ≤ 83ε = {83*cls['eps']:.3f} | Cl.3 ≤ 124ε = {124*cls['eps']:.3f}")
        lines.append(f"    → Classe âme = {cls['class_web']}")
        lines.append("")
        lines.append(f"  ► CLASSE DE SECTION = max({cls['class_flange']}, {cls['class_web']}) = {cls['class_section']}")
        lines.append("")

        # ── 4) RÉSISTANCES DE SECTION ──────────────────────────────────────────
        lines.append(sep)
        lines.append("4) RÉSISTANCES DE SECTION (EN3 §6.2)")
        lines.append(sep)
        if cls["class_section"] <= 2:
            W_label = "Wpl,y"
            W_val = sec["Wpl"]
            lines.append(f"  Classe ≤ 2 → on utilise Wpl,y = {W_val:.0f} mm³")
        elif cls["class_section"] == 3:
            W_label = "Wel,y"
            W_val = sec["Wel"]
            lines.append(f"  Classe 3 → on utilise Wel,y = {W_val:.0f} mm³")
        else:
            W_label = "Weff,y"
            W_val = eff["Weff_top_mm3"]
            lines.append(f"  Classe 4 → section efficace, Weff,y = {W_val:.0f} mm³")

        lines.append("  4a) Résistance en compression :")
        if res["effective_axial"]["is_effective"]:
            lines.append(f"    Classe 4 → Aeff = {res['effective_axial']['Aeff_mm2']:.1f} mm²")
            lines.append(f"    Nc,Rd = Aeff·fy / γM0 = {res['effective_axial']['Aeff_mm2']:.1f}·{self.fy:.1f} / {GAMMA_M0:.2f}")
            lines.append(f"          = {res['Nc_Rd_kN']:.2f} kN")
        else:
            lines.append(f"    Npl,Rd = A·fy / γM0 = {sec['A']:.0f}·{self.fy:.1f} / {GAMMA_M0:.2f}")
            lines.append(f"           = {res['Nc_Rd_kN']:.2f} kN")
        lines.append(f"    Ned = {self.n_ed_kN_envelope:.2f} kN")
        lines.append("")
        lines.append("  4b) Résistance en flexion axe fort (My) :")
        lines.append(f"    {res['moment_label_y']} = {W_label}·fy / γM0 = {W_val:.0f}·{self.fy:.1f} / {GAMMA_M0:.2f}")
        lines.append(f"           = {res['My_Rd_kNm']:.2f} kNm")
        lines.append("")
        lines.append("  4c) Résistance en flexion axe faible (Mz) :")
        lines.append(f"    {res['moment_label_z']} = Wel,z·fy / γM0 = {wz:.0f}·{self.fy:.1f} / {GAMMA_M0:.2f}")
        lines.append(f"           = {res['Mz_Rd_kNm']:.2f} kNm")
        lines.append("")
        lines.append("  4d) Résistance au cisaillement Vz (axe fort) :")
        lines.append(f"    Vz,Rd = Av·fy / (√3·γM0) = {sec['Av']:.0f}·{self.fy:.1f} / (√3·{GAMMA_M0:.2f})")
        lines.append(f"           = {res['Vz_Rd_kN']:.2f} kN")
        avy = self.avy_mm2_approx()
        lines.append("")
        lines.append("  4e) Résistance au cisaillement Vy (axe faible, approché) :")
        lines.append(f"    Av,y ≈ 2·b·tf = 2·{sec['b']:.1f}·{sec['tf']:.1f} = {avy:.0f} mm²")
        lines.append(f"    Vy,Rd ≈ Av,y·fy / (√3·γM0) = {avy:.0f}·{self.fy:.1f} / (√3·{GAMMA_M0:.2f})")
        lines.append(f"           = {res['Vy_Rd_kN_approx']:.2f} kN")
        wt = self.torsional_modulus_sv_approx_mm3()
        lines.append("")
        lines.append("  4f) Résistance à la torsion Saint-Venant (approché) :")
        lines.append(f"    Wt,approx = It / r_t ≈ {wt:.0f} mm³")
        lines.append(f"    T,Rd ≈ Wt·fy / (√3·γM0) = {wt:.0f}·{self.fy:.1f} / (√3·{GAMMA_M0:.2f})")
        lines.append(f"           = {res['T_Rd_kNm_approx']:.2f} kNm")
        lines.append("")

        if eff["is_effective"]:
            lines.append("  4g) Section efficace classe 4 (axe fort) :")
            if is_ch:
                c_fl = max(sec["b"] - sec["tw"] - sec["r"], 1e-9)
            else:
                c_fl = max(sec["b"] / 2.0 - sec["tw"] / 2.0 - sec["r"], 1e-9)
            hw = max(sec["h"] - 2.0 * sec["tf"] - 2.0 * sec["r"], 1e-9)
            kσ_f = 0.43
            λp_f = (c_fl / sec["tf"]) / (28.4 * self.eps * math.sqrt(kσ_f))
            kσ_w = 23.9
            λp_w = (hw / 2.0 / sec["tw"]) / (28.4 * self.eps * math.sqrt(kσ_w))
            lines.append(f"    Semelle : c = {c_fl:.2f} mm  kσ = {kσ_f:.2f}")
            lines.append(f"      λp = (c/t) / (28.4·ε·√kσ) = ({c_fl:.2f}/{sec['tf']:.1f}) / (28.4·{self.eps:.4f}·√{kσ_f:.2f})")
            lines.append(f"         = {λp_f:.4f}")
            lines.append(f"      ρ = (λp - 0.188) / λp²  si λp > 0.748  → ρ = {eff['rho_flange']:.4f}")
            lines.append(f"    Âme (demi-âme en compression) : c = hw/2 = {hw/2:.2f} mm  kσ = {kσ_w:.1f}")
            lines.append(f"      λp = {λp_w:.4f}  →  ρ = {eff['rho_web']:.4f}")
            lines.append(f"    Aeff = {eff['Aeff_mm2']:.1f} mm²   Ieff,y = {eff['Ieff_y_mm4']:.1f} mm⁴   Weff,top = {eff['Weff_top_mm3']:.1f} mm³")
            lines.append("")

        # ── 5) EFFORTS FEM PAR TRAVÉE ──────────────────────────────────────────
        lines.append(sep)
        lines.append("5) EFFORTS FEM – ANALYSE ÉLASTIQUE LINÉAIRE")
        lines.append(sep)
        lines.append("  Méthode : éléments finis de poutre de Bernoulli–Euler")
        lines.append("  Un élément par travée, DDL = [v, θ] à chaque nœud")
        lines.append("  Matrice de rigidité locale :")
        lines.append("    ke = EI/L³ · [12, 6L, -12, 6L; 6L, 4L², -6L, 2L²;")
        lines.append("                   -12, -6L, 12, -6L; 6L, 2L², -6L, 4L²]")
        lines.append("  Vecteur charge répartie : fe_q = [-qL/2, -qL²/12, -qL/2, qL²/12]")
        lines.append("  Force ponctuelle P à la position αL (b = (1-α)L) :")
        lines.append("    fe_P = [-Pb²(3a+b)/L³, -Pab²/L², -Pa²(3b+a)/L³, +Pa²b/L²]")
        lines.append("")
        lines.append("  AXE FORT (z, produisant My) :")
        lines.append(f"    EIy = {self.e_mpa:.0f}·{sec['Iy']:.0f} = {self.e_mpa*sec['Iy']:.3e} N·mm²")
        lines.append(f"    My,Ed,max = {major.max_abs_m:.3f} kNm")
        lines.append(f"    Vz,Ed,max = {major.max_abs_v:.3f} kN")
        lines.append(f"    uz,max    = {major.max_abs_defl_mm:.3f} mm")
        lines.append("")
        lines.append("  AXE FAIBLE (y, produisant Mz) :")
        lines.append(f"    EIz = {self.e_mpa:.0f}·{sec['Iz']:.0f} = {self.e_mpa*sec['Iz']:.3e} N·mm²")
        lines.append(f"    Mz,Ed,max = {minor.max_abs_m:.3f} kNm")
        lines.append(f"    Vy,Ed,max = {minor.max_abs_v:.3f} kN")
        lines.append(f"    uy,max    = {minor.max_abs_defl_mm:.3f} mm")
        lines.append("")
        lines.append("  TORSION (Saint-Venant, GIt/L) :")
        lines.append(f"    GIt = {G_MPA:.0f}·{sec['It']:.0f} = {G_MPA*sec['It']:.3e} N·mm²")
        lines.append(f"    Tx,Ed,max = {torsion.max_abs_t:.3f} kNm")
        lines.append(f"    φ,max     = {torsion.max_abs_phi:.6f} rad")
        lines.append("")

        # ── 6) DÉVERSEMENT (LTB) ──────────────────────────────────────────────
        lines.append(sep)
        lines.append("6) DÉVERSEMENT – RÉSISTANCE À LA FLEXION LATÉRALE (EN3 §6.3.2 + SN003)")
        lines.append(sep)
        curve = ltb["curve"]
        lines.append(f"  Profil : h/b = {curve['h_over_b']:.3f}  →  Courbe LT = '{curve['curve_name']}'  αLT = {curve['alpha_lt']:.2f}")
        lines.append(f"  Longueurs efficaces : kz = {curve['kz']:.2f}  kw = {curve['kw']:.2f}")
        lines.append("")
        lines.append("  Formule Mcr (SN003, bi-symétrique, zj = 0) :")
        lines.append("    Mcr = C1·π²·E·Iz/(kz·L)² · [√((kz/kw)²·Iw/Iz + (kz·L)²·G·It/(π²·E·Iz) + (C2·zg)²) - C2·zg]")
        lines.append("")
        for d in ltb["spans"]:
            lines.append(f"  ── Travée {d['span']} (L = {d['L_m']:.2f} m) ──")
            lines.append(f"    Cas de charge : {d['load_case']}")
            lines.append(f"    M(0, L/4, L/2, 3L/4, L) = {', '.join(f'{v:.2f}' for v in d['M_samples_kNm'])} kNm")
            lines.append(f"    C1 = {d['C1']:.3f}  C2 = {d['C2']:.3f}  zg = {d['zg_mm']:.1f} mm  [{d['coeff_source']}]")
            L_mm = d['L_m'] * 1000.0
            Iz = sec['Iz']
            Iw = sec['Iw']
            It_val = sec['It']
            kz = d['kz']
            kw = d['kw']
            term1 = (kz / kw) ** 2 * Iw / max(Iz, 1e-9)
            term2 = (kz * L_mm) ** 2 * G_MPA * It_val / (math.pi ** 2 * self.e_mpa * max(Iz, 1e-9))
            term3 = (d['C2'] * d['zg_mm']) ** 2
            lines.append(f"    √-terme : (kz/kw)²·Iw/Iz = {term1:.4f} ; (kzL)²·GIt/(π²EIz) = {term2:.4f} ; (C2·zg)² = {term3:.4f}")
            lines.append(f"    Mcr = {d['Mcr_kNm']:.3f} kNm")
            if cls["class_section"] <= 2:
                W_used = sec["Wpl"]
                W_lbl = "Wpl,y"
            elif cls["class_section"] == 3:
                W_used = sec["Wel"]
                W_lbl = "Wel,y"
            else:
                W_used = eff["Weff_top_mm3"]
                W_lbl = "Weff,top"
            lines.append(f"    λ̄LT = √({W_lbl}·fy / Mcr) = √({W_used:.0f}·{self.fy:.1f} / {d['Mcr_kNm']*1e6:.0f})")
            lines.append(f"         = {d['lambda_lt']:.4f}")
            lines.append(f"    φLT = 0.5·[1 + αLT·(λ̄LT - 0.2) + λ̄LT²]")
            lines.append(f"         = 0.5·[1 + {d['alpha_lt']:.2f}·({d['lambda_lt']:.4f} - 0.2) + {d['lambda_lt']**2:.4f}]")
            lines.append(f"         = {d['phi_lt']:.4f}")
            lines.append(f"    χLT = 1 / (φLT + √(φLT² - λ̄LT²))")
            lines.append(f"         = 1 / ({d['phi_lt']:.4f} + √({d['phi_lt']**2:.4f} - {d['lambda_lt']**2:.4f}))")
            lines.append(f"         = {d['chi_lt']:.4f}  (≤ 1.0)")
            lines.append(f"    Mb,Rd = χLT·{W_lbl}·fy / γM1 = {d['chi_lt']:.4f}·{W_used:.0f}·{self.fy:.1f} / {GAMMA_M1:.2f}")
            lines.append(f"           = {d['Mb_Rd_kNm']:.3f} kNm")
            lines.append(f"    My,Ed = {d['MEd_span_kNm']:.3f} kNm  →  taux = {d['MEd_span_kNm']:.3f} / {d['Mb_Rd_kNm']:.3f} = {d['ratio']:.4f}  {'✓ OK' if d['ok'] else '✗ NOK'}")
            lines.append("")

        # ── 7) VÉRIFICATIONS ELU ──────────────────────────────────────────────
        lines.append(sep)
        lines.append("7) VÉRIFICATIONS ELU (EN3 §6.2)")
        lines.append(sep)
        for chk in checks:
            status = "✓ OK" if chk.ok else "✗ NOK"
            lines.append(f"  [{status}]  {chk.name}")
            lines.append(f"           Taux = {chk.ratio:.4f}   |   {chk.detail}")
            lines.append("")

        # Interaction bi-axiale (formule)
        my_ed = major.max_abs_m
        mz_ed = minor.max_abs_m
        my_rd = res["My_Rd_kNm"]
        mz_rd = res["Mz_Rd_kNm"]
        lines.append("  Interaction bi-axiale (contrainte élastique, EN3 §6.2.1) :")
        lines.append(f"    σmax = My,Ed·h/(2·Iy) + Mz,Ed·b/(2·Iz)")
        lines.append(f"         = {my_ed*1e6:.0f}·{sec['h']/2:.1f}/{sec['Iy']:.0f} + {mz_ed*1e6:.0f}·{sec['b']/2:.1f}/{sec['Iz']:.0f}")
        sigma_my = my_ed * 1e6 * (sec["h"] / 2.0) / max(sec["Iy"], 1e-9)
        sigma_mz = mz_ed * 1e6 * (sec["b"] / 2.0) / max(sec["Iz"], 1e-9)
        sigma_max = sigma_my + sigma_mz
        sigma_rd = self.fy / GAMMA_M0
        lines.append(f"         = {sigma_my:.2f} + {sigma_mz:.2f} = {sigma_max:.2f} MPa")
        lines.append(f"    fy/γM0 = {sigma_rd:.2f} MPa  →  taux = {sigma_max/max(sigma_rd,1e-9):.4f}")
        lines.append("")

        # Cisaillement
        vz_rd = res["Vz_Rd_kN"]
        vy_rd = res["Vy_Rd_kN_approx"]
        lines.append("  Cisaillement axe fort :")
        lines.append(f"    Vz,Ed / Vz,Rd = {major.max_abs_v:.3f} / {vz_rd:.3f} = {major.max_abs_v/max(vz_rd,1e-9):.4f}")
        lines.append("  Cisaillement axe faible :")
        lines.append(f"    Vy,Ed / Vy,Rd = {minor.max_abs_v:.3f} / {vy_rd:.3f} = {minor.max_abs_v/max(vy_rd,1e-9):.4f}")
        lines.append("")

        # ── 8) ELS – DÉFORMATIONS ─────────────────────────────────────────────
        lines.append(sep)
        lines.append("8) ELS – VÉRIFICATION DES DÉFORMATIONS (L/300)")
        lines.append(sep)
        lines.append("  Limite : w_lim = L / 300")
        lines.append("")
        lines.append("  Axe fort (uz) :")
        for d in span_deflection_checks_major:
            L_span = d["L_m"]
            status = "✓ OK" if d["ok"] else "✗ NOK"
            lines.append(f"    Travée {d['span']} : L = {L_span:.2f} m  wmax = {d['wmax_mm']:.3f} mm  wlim = L/300 = {d['wlim_mm']:.3f} mm  taux = {d['ratio']:.4f}  {status}")
        lines.append("")
        lines.append("  Axe faible (uy) :")
        for d in span_deflection_checks_minor:
            L_span = d["L_m"]
            status = "✓ OK" if d["ok"] else "✗ NOK"
            lines.append(f"    Travée {d['span']} : L = {L_span:.2f} m  wmax = {d['wmax_mm']:.3f} mm  wlim = L/300 = {d['wlim_mm']:.3f} mm  taux = {d['ratio']:.4f}  {status}")
        lines.append("")

        # ── 9) SYNTHÈSE ───────────────────────────────────────────────────────
        lines.append(sep)
        lines.append("9) SYNTHÈSE DES VÉRIFICATIONS")
        lines.append(sep)
        all_ok = all(c.ok for c in checks)
        lines.append(f"  Résultat global : {'✓ TOUTES LES VÉRIFICATIONS PASSÉES' if all_ok else '✗ AU MOINS UNE VÉRIFICATION NON SATISFAITE'}")
        lines.append("")
        max_ratio_chk = max(checks, key=lambda c: c.ratio)
        lines.append(f"  Taux le plus défavorable : {max_ratio_chk.name}")
        lines.append(f"    Taux = {max_ratio_chk.ratio:.4f}  ({max_ratio_chk.detail})")
        lines.append("")
        lines.append("  Interaction effort tranchant + moment (axe fort) :")
        mv_data = self.moment_shear_reduced_major_resistance(major.max_abs_v)
        if mv_data["reduced"]:
            lines.append("    VEd > 0.5 Vpl,Rd  → réduction de la résistance en flexion")
            lines.append(f"    rho = (2·VEd/Vpl,Rd - 1)^2 = {mv_data['rho']:.4f}")
            lines.append(f"    Mv,Rd = {mv_data['Mv_Rd_kNm']:.3f} kNm")
        else:
            lines.append("    VEd ≤ 0.5 Vpl,Rd  → pas de réduction")
            lines.append(f"    Mv,Rd = Mc,Rd = {res['My_Rd_kNm']:.3f} kNm")
        lines.append("")

        lines.append("  Interaction effort normal + moment :")
        lines.append(f"    Ned = {self.n_ed_kN_envelope:.3f} kN")
        mn_y = self.moment_normal_interaction_check(major.max_abs_m, self.n_ed_kN_envelope, axis='y')
        mn_z = self.moment_normal_interaction_check(minor.max_abs_m, self.n_ed_kN_envelope, axis='z')
        lines.append(f"    Axe fort : {mn_y.detail}")
        lines.append(f"    Axe faible : {mn_z.detail}")
        lines.append("")

        for chk in checks:
            status = "✓" if chk.ok else "✗"
            lines.append(f"  {status} {chk.name:<48} taux = {chk.ratio:.4f}")
        lines.append("")

        # ── 10) LIMITES ET HYPOTHÈSES ─────────────────────────────────────────
        lines.append(sep)
        lines.append("10) LIMITES ET HYPOTHÈSES DU CALCUL")
        lines.append(sep)
        lines.append("  • Analyse élastique linéaire de 1er ordre (pas d'effets du 2nd ordre).")
        lines.append("  • Éléments de poutre de Bernoulli-Euler : cisaillement transversal négligé.")
        lines.append("  • Un seul élément FEM par travée (convergence exacte pour charge répartie uniforme).")
        lines.append("  • Déversement : formule Mcr valable pour sections bi-symétriques (zj = 0).")
        if is_ch:
            lines.append("  • Profilé U/C : zj ≠ 0 (terme de mono-symétrie) non pris en compte → Mcr conservatif.")
        lines.append("  • Vérification Mz en contrainte élastique avec Wel,z (conservatif pour classes 1/2).")
        lines.append("  • Av,y approché = 2·b·tf (conservatif).")
        lines.append("  • Torsion limitée à Saint-Venant (GIt), sans gauchissement ni bimoment.")
        lines.append("  • Interaction flexion + torsion non modélisée en contrainte de gauchissement.")
        lines.append("  • Pas de vérification de la voile (âme) sous charge concentrée.")
        lines.append("  • γM0 = γM1 = 1.0 (valeurs nationales, à adapter selon NDP).")
        lines.append(sep)

        return "\n".join(lines)


if __name__ == "__main__":
    class EC3BeamApp(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("EC3 Beam Designer - bi-axial + torsion")
            self.geometry("1600x1020")
            self.minsize(1400, 900)

            self.support_vars: List[Dict[str, tk.BooleanVar]] = []
            self.vars = {
                "section": tk.StringVar(value=list(SECTION_CATALOG.keys())[0]),
                "fy": tk.DoubleVar(value=DEFAULT_FY),
                "E_mpa": tk.DoubleVar(value=DEFAULT_E_MPA),
                "zg_mm": tk.DoubleVar(value=0.0),
                "n_spans": tk.IntVar(value=2),
    
            }
            self.span_vars: List[tk.DoubleVar] = []
            self.load_qz_vars: List[tk.DoubleVar] = []
            self.load_qy_vars: List[tk.DoubleVar] = []
            self.load_mx_vars: List[tk.DoubleVar] = []
            self.load_my_vars: List[tk.DoubleVar] = []
            self.load_mz_vars: List[tk.DoubleVar] = []
            self.load_py_vars: List[tk.DoubleVar] = []
            self.load_py_alpha_vars: List[tk.DoubleVar] = []
            self.load_pz_vars: List[tk.DoubleVar] = []
            self.load_pz_alpha_vars: List[tk.DoubleVar] = []
            self.load_ned_vars: List[tk.DoubleVar] = []

            self.calc: Optional[EC3BeamCalculator] = None
            self.major: Optional[PlaneFEMResult] = None
            self.minor: Optional[PlaneFEMResult] = None
            self.torsion: Optional[TorsionResult] = None
            self.checks_data: Optional[List[CheckResult]] = None
            self.note_text = ""
            self.class_data = None
            self.ltb = None
            self.biax_chk = None
            self.torsion_chk = None
            self.span_deflection_checks_major = []
            self.span_deflection_checks_minor = []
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
            # Dessiner la section dès le démarrage, avant le premier compute_all
            self._draw_scheme_section_2d()
            self.compute_all()

        def _section_selected_span_index(self) -> int:
            if self.calc is None:
                return 0
            n = len(self.calc.lengths_m)
            i = int(self.section_span_var.get()) - 1
            return max(0, min(i, n - 1))


        def _section_selected_span_index(self) -> int:
            if self.calc is None:
                return 0
            n = len(self.calc.lengths_m)
            i = int(self.section_span_var.get()) - 1
            return max(0, min(i, n - 1))


        def _span_bounds(self, span_idx: int):
            x0 = float(sum(self.calc.lengths_m[:span_idx]))
            x1 = x0 + float(self.calc.lengths_m[span_idx])
            return x0, x1


        def _peak_in_span(self, x: np.ndarray, values: np.ndarray, span_idx: int):
            x0, x1 = self._span_bounds(span_idx)
            mask = (x >= x0 - 1e-12) & (x <= x1 + 1e-12)
            xs = x[mask]
            vs = values[mask]
            if len(vs) == 0:
                return 0.0, x0
            k = int(np.argmax(np.abs(vs)))
            return float(vs[k]), float(xs[k])


        
        def _get_section_span_forces(self, span_idx):
            """Version corrigée incluant les contraintes de torsion SV."""
            my, x_my = self._peak_in_span(self.major.x_global, self.major.moment_global_kNm, span_idx)
            mz, x_mz = self._peak_in_span(self.minor.x_global, self.minor.moment_global_kNm, span_idx)
            vz, x_vz = self._peak_in_span(self.major.x_global, self.major.shear_global_kN, span_idx)
            vy, x_vy = self._peak_in_span(self.minor.x_global, self.minor.shear_global_kN, span_idx)
            tx, x_tx = self._peak_in_span(self.torsion.x_global, self.torsion.torque_global_kNm, span_idx)

            x0, x1 = self._span_bounds(span_idx)

            sec = self.calc.sec
            # Contrainte de cisaillement torsion SV aux parois
            tau_sv_flange = abs(tx * 1e6) * sec["tf"] / max(sec["It"], 1e-9)
            tau_sv_web = abs(tx * 1e6) * sec["tw"] / max(sec["It"], 1e-9)

            return {
                "span": span_idx + 1,
                "x0": x0, "x1": x1,
                "L": self.calc.lengths_m[span_idx],
                "My_kNm": my, "Mz_kNm": mz,
                "Vz_kN": vz, "Vy_kN": vy, "Tx_kNm": tx,
                "x_My": x_my, "x_Mz": x_mz, "x_Vz": x_vz, "x_Vy": x_vy, "x_Tx": x_tx,
                "Ned_kN": self.calc.n_ed_kN_per_span[span_idx],
                "tau_sv_flange_MPa": tau_sv_flange,
                "tau_sv_web_MPa": tau_sv_web,
            }



        def _sigma_at_point_mpa(self, y_mm, z_mm, My_kNm, Mz_kNm, N_kN=0.0):
            """
            σ_x(y,z) = N/A  -  My·z/Iy  +  Mz·y/Iz

            Inclut l'effort normal N (+ traction, - compression).
            """
            sec = self.calc.sec
            sigma_n = N_kN * 1e3 / max(sec["A"], 1e-9)
            sigma_my = -My_kNm * 1e6 * z_mm / max(sec["Iy"], 1e-9)
            sigma_mz = Mz_kNm * 1e6 * y_mm / max(sec["Iz"], 1e-9)
            return sigma_n + sigma_my + sigma_mz



        def _arrow(self, ax, x1, y1, x2, y2, color="#111827", lw=1.2):
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", lw=lw, color=color))

        def _draw_section_outline_tab6(self, ax, sec, face="#ffffff", edge="#111827", lw=1.4):
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            ax.add_patch(Rectangle((-b / 2, -h / 2), b, tf, facecolor=face, edgecolor=edge, lw=lw))
            ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor=face, edgecolor=edge, lw=lw))
            ax.add_patch(Rectangle((-b / 2, h / 2 - tf), b, tf, facecolor=face, edgecolor=edge, lw=lw))

        def _put_sigma_marker(self, ax, x, y, value):
            r = 0.04 * max(self.calc.sec["h"], self.calc.sec["b"])
            color = "#16a34a" if value >= 0 else "#dc2626"
            symbol = "+" if value >= 0 else "−"
            ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color, lw=1.2))
            ax.text(x, y, symbol, ha="center", va="center", fontsize=11, color=color, fontweight="bold")

        def _draw_I_outline(self, ax, sec, y_shift=0.0, edge="black", face="#f8fafc", alpha=1.0, lw=1.2):
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            ax.add_patch(Rectangle((y_shift - b / 2, -h / 2), b, tf, facecolor=face, edgecolor=edge, lw=lw, alpha=alpha))
            ax.add_patch(Rectangle((y_shift - tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor=face, edgecolor=edge, lw=lw, alpha=alpha))
            ax.add_patch(Rectangle((y_shift - b / 2, h / 2 - tf), b, tf, facecolor=face, edgecolor=edge, lw=lw, alpha=alpha))

        def _sample_section_points(self, y_shift=0.0):
            sec = self.calc.sec
            h, b, tf = sec["h"], sec["b"], sec["tf"]

            return {
                "top_left": (y_shift - 0.28 * b, h / 2 - 0.45 * tf),
                "top_mid": (y_shift, h / 2 - 0.45 * tf),
                "top_right": (y_shift + 0.28 * b, h / 2 - 0.45 * tf),
                "web_top": (y_shift, 0.22 * h),
                "web_bot": (y_shift, -0.22 * h),
                "bot_left": (y_shift - 0.28 * b, -h / 2 + 0.45 * tf),
                "bot_mid": (y_shift, -h / 2 + 0.45 * tf),
                "bot_right": (y_shift + 0.28 * b, -h / 2 + 0.45 * tf),
            }

        def _draw_sigma_section(self, ax, data):
            ax.clear()
            sec = self.calc.sec
            h, b, tf = sec["h"], sec["b"], sec["tf"]

            self._draw_section_outline_tab6(ax, sec, face="#f8fafc", edge="#111827", lw=1.4)

            # Points illustratifs
            pts = {
                "TL": (-0.32 * b,  h / 2 - 0.50 * tf),
                "TR": ( 0.32 * b,  h / 2 - 0.50 * tf),
                "BL": (-0.32 * b, -h / 2 + 0.50 * tf),
                "BR": ( 0.32 * b, -h / 2 + 0.50 * tf),
                "WT": (0.0,  0.22 * h),
                "WB": (0.0, -0.22 * h),
            }

            for _, (y, z) in pts.items():
                s = self._sigma_at_point_mpa(y, z, data["My_kNm"], data["Mz_kNm"])
                self._put_sigma_marker(ax, y, z, s)

            # Axe neutre approché
            My = data["My_kNm"]
            Mz = data["Mz_kNm"]
            if abs(My) > 1e-12 or abs(Mz) > 1e-12:
                ys = np.array([-b / 2, b / 2], dtype=float)
                if abs(My) > 1e-12:
                    zs = (Mz * sec["Iy"] / max(My * sec["Iz"], 1e-12)) * ys
                    zs = np.clip(zs, -h / 2, h / 2)
                    ax.plot(ys, zs, color="#374151", lw=1.1)
                else:
                    ax.plot([0, 0], [-h / 2, h / 2], color="#374151", lw=1.1)

            # Bloc de texte
            corners = [(-b/2, h/2), (b/2, h/2), (-b/2, -h/2), (b/2, -h/2)]
            sigmas = [self._sigma_at_point_mpa(y, z, data["My_kNm"], data["Mz_kNm"]) for y, z in corners]
            sigma_max = max(sigmas, key=lambda s: abs(s))

            ax.text(
                0.65 * b,
                0.78 * h,
                (
                    f"Travée {data['span']}\n"
                    f"My,max = {data['My_kNm']:.2f} kNm\n"
                    f"Mz,max = {data['Mz_kNm']:.2f} kNm\n\n"
                    "Décomposition :\n"
                    "σ = σ(My) + σ(Mz)\n"
                    "σ(Tx) = 0 dans le modèle actuel\n"
                    "(torsion Saint-Venant seule)\n\n"
                    f"σmax ≈ {sigma_max:.1f} MPa"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
            )

            ax.text(0.0, h * 0.86, "Contraintes normales σ", ha="center", va="bottom", fontsize=13, fontweight="bold")
            ax.text(0.0, -h * 0.78, "σ = flexion axe fort + flexion axe faible", ha="center", va="top", fontsize=10)

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-1.0 * b, 1.55 * b)
            ax.set_ylim(-0.95 * h, 0.95 * h)
            ax.axis("off")

        def _draw_sigma_decomposition(self, ax, data):
            ax.clear()
            sec = self.calc.sec
            h, b = sec["h"], sec["b"]

            panel_gap = 1.45 * b
            centers = [0.0, panel_gap, 2.0 * panel_gap]
            titles = [
                r"$\sigma(My)$",
                r"$\sigma(Mz)$",
                r"$\sigma_{tot} = \sigma(My) + \sigma(Mz)$"
            ]

            for c, title in zip(centers, titles):
                self._draw_I_outline(ax, sec, y_shift=c, edge="black", face="#f8fafc")
                ax.text(c, h * 0.72, title, ha="center", va="bottom", fontsize=11, fontweight="bold")

            pts0 = self._sample_section_points(centers[0])
            pts1 = self._sample_section_points(centers[1])
            pts2 = self._sample_section_points(centers[2])

            for _, (y, z) in pts0.items():
                self._put_signed_marker(ax, y, z, self._sigma_at_point_mpa(y, z, data["My_kNm"], 0.0))

            for _, (y, z) in pts1.items():
                y_loc = y - centers[1]
                self._put_signed_marker(ax, y, z, self._sigma_at_point_mpa(y_loc, z, 0.0, data["Mz_kNm"]))

            for _, (y, z) in pts2.items():
                y_loc = y - centers[2]
                self._put_signed_marker(ax, y, z, self._sigma_at_point_mpa(y_loc, z, data["My_kNm"], data["Mz_kNm"]))

            corners = [
                (-b / 2, h / 2),
                ( b / 2, h / 2),
                (-b / 2, -h / 2),
                ( b / 2, -h / 2),
            ]
            sigmas = [self._sigma_at_point_mpa(y, z, data["My_kNm"], data["Mz_kNm"]) for y, z in corners]
            sigma_max = max(sigmas, key=lambda s: abs(s))

            ax.text(
                centers[0] - 0.70 * b,
                -0.92 * h,
                (
                    f"Travée {data['span']}  |  x ∈ [{data['x0']:.2f}, {data['x1']:.2f}] m\n"
                    f"My,max = {data['My_kNm']:.2f} kNm à x = {data['x_My']:.2f} m\n"
                    f"Mz,max = {data['Mz_kNm']:.2f} kNm à x = {data['x_Mz']:.2f} m"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
            )

            ax.text(
                centers[2] - 0.58 * b,
                -0.92 * h,
                (
                    r"$\sigma_x(y,z)= -\dfrac{My\cdot z}{I_y} + \dfrac{Mz\cdot y}{I_z}$" + "\n"
                    f"σmax aux fibres extrêmes ≈ {sigma_max:.1f} MPa\n"
                    "Torsion non ajoutée à σ ici : modèle Saint-Venant sans gauchissement"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74"),
            )

            ax.set_title("Décomposition des contraintes normales σx sur la section", fontsize=12, fontweight="bold")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-0.9 * b, centers[2] + 0.9 * b)
            ax.set_ylim(-1.15 * h, 0.95 * h)
            ax.axis("off")


        def _arrow(self, ax, x1, y1, x2, y2, color="#111827", lw=1.2):
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=lw, color=color))
            
        def _draw_tau_section(self, ax, data):
            ax.clear()
            sec = self.calc.sec
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            self._draw_section_outline_tab6(ax, sec, face="#f8fafc", edge="#111827", lw=1.4)

            blue = "#2563eb"    # cisaillement V
            violet = "#7c3aed"  # torsion T

            # ── τ due au cisaillement Vz : dans l'âme
            if abs(data["Vz_kN"]) > 1e-12:
                s = -1.0 if data["Vz_kN"] >= 0 else 1.0
                zs = np.linspace(-0.28 * h, 0.28 * h, 6)
                for z in zs:
                    self._arrow(ax, 0.0, z, 0.0, z + s * 0.10 * h, color=blue, lw=1.2)

            # ── τ due au cisaillement Vy : surtout dans les semelles
            if abs(data["Vy_kN"]) > 1e-12:
                s = 1.0 if data["Vy_kN"] >= 0 else -1.0
                ys = np.linspace(-0.22 * b, 0.22 * b, 4)
                zt = h / 2 - 0.55 * tf
                zb = -h / 2 + 0.55 * tf
                for yy in ys:
                    self._arrow(ax, yy, zt, yy + s * 0.11 * b, zt, color=blue, lw=1.2)
                    self._arrow(ax, yy, zb, yy + s * 0.11 * b, zb, color=blue, lw=1.2)

            # ── τ due à la torsion Saint-Venant : circulation
            if abs(data["Tx_kNm"]) > 1e-12:
                s = 1.0 if data["Tx_kNm"] >= 0 else -1.0
                zt = h / 2 - 0.50 * tf
                zb = -h / 2 + 0.50 * tf
                yl = -0.34 * b
                yr =  0.34 * b

                # semelle haute
                self._arrow(ax, yl, zt, yr if s > 0 else yl - 0.18 * b, zt, color=violet, lw=1.3)
                self._arrow(ax, yr, zt, yr + 0.18 * b if s > 0 else yl, zt, color=violet, lw=1.3)

                # âme
                self._arrow(ax, 0.0, 0.30 * h, 0.0, -0.30 * h if s > 0 else 0.46 * h, color=violet, lw=1.3)
                self._arrow(ax, 0.0, -0.30 * h, 0.0, -0.46 * h if s > 0 else 0.30 * h, color=violet, lw=1.3)

                # semelle basse
                self._arrow(ax, yl, zb, yl - 0.18 * b if s > 0 else yr, zb, color=violet, lw=1.3)
                self._arrow(ax, yr, zb, yl if s > 0 else yr + 0.18 * b, zb, color=violet, lw=1.3)

            ax.text(
                0.65 * b,
                0.78 * h,
                (
                    f"Travée {data['span']}\n"
                    f"Vz,max = {data['Vz_kN']:.2f} kN\n"
                    f"Vy,max = {data['Vy_kN']:.2f} kN\n"
                    f"Tx,max = {data['Tx_kNm']:.2f} kNm\n\n"
                    "Décomposition :\n"
                    "τ = τ(Vz,Vy) + τ(Tx)\n\n"
                    "Bleu   : cisaillement transverse\n"
                    "Violet : torsion Saint-Venant"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
            )

            ax.text(0.0, h * 0.86, "Contraintes de cisaillement τ", ha="center", va="bottom", fontsize=13, fontweight="bold")
            ax.text(0.0, -h * 0.78, "τ = cisaillement + torsion", ha="center", va="top", fontsize=10)

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-1.0 * b, 1.55 * b)
            ax.set_ylim(-0.95 * h, 0.95 * h)
            ax.axis("off")

        def _draw_tau_due_to_shear(self, ax, sec, y_shift, Vz_kN, Vy_kN, color="#2563eb"):
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            # Vz : cisaillement dominant dans l'âme
            if abs(Vz_kN) > 1e-12:
                sign = -1.0 if Vz_kN >= 0 else 1.0
                zs = np.linspace(-0.28 * h, 0.28 * h, 5)
                for z in zs:
                    self._arrow(ax, y_shift, z, y_shift, z + sign * 0.12 * h, color=color, lw=1.1)

            # Vy : cisaillement dominant dans les semelles
            if abs(Vy_kN) > 1e-12:
                sign = 1.0 if Vy_kN >= 0 else -1.0
                ys = np.linspace(-0.22 * b, 0.22 * b, 4)
                zt = h / 2 - 0.55 * tf
                zb = -h / 2 + 0.55 * tf
                for yy in ys:
                    self._arrow(ax, y_shift + yy, zt, y_shift + yy + sign * 0.12 * b, zt, color=color, lw=1.1)
                    self._arrow(ax, y_shift + yy, zb, y_shift + yy + sign * 0.12 * b, zb, color=color, lw=1.1)


        def _draw_tau_due_to_torsion(self, ax, sec, y_shift, Tx_kNm, color="#7c3aed"):
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
            if abs(Tx_kNm) <= 1e-12:
                return

            s = 1.0 if Tx_kNm >= 0 else -1.0
            zt = h / 2 - 0.55 * tf
            zb = -h / 2 + 0.55 * tf
            yl = y_shift - 0.30 * b
            yr = y_shift + 0.30 * b

            # Flange top
            self._arrow(ax, yl, zt, yr if s > 0 else yl - 0.18 * b, zt, color=color, lw=1.2)
            self._arrow(ax, yr, zt, yr + 0.18 * b if s > 0 else yl, zt, color=color, lw=1.2)

            # Web
            self._arrow(ax, y_shift, 0.30 * h, y_shift, -0.30 * h if s > 0 else 0.48 * h, color=color, lw=1.2)
            self._arrow(ax, y_shift, -0.30 * h, y_shift, -0.48 * h if s > 0 else 0.30 * h, color=color, lw=1.2)

            # Flange bottom
            self._arrow(ax, yl, zb, yl - 0.18 * b if s > 0 else yr, zb, color=color, lw=1.2)
            self._arrow(ax, yr, zb, yl if s > 0 else yr + 0.18 * b, zb, color=color, lw=1.2)


        def _draw_tau_decomposition(self, ax, data):
            ax.clear()
            sec = self.calc.sec
            h, b = sec["h"], sec["b"]

            panel_gap = 1.45 * b
            centers = [0.0, panel_gap, 2.0 * panel_gap]
            titles = [r"$\tau(Vz,Vy)$", r"$\tau(Tx)$", r"$\tau_{tot} = \tau(V) + \tau(Tx)$"]

            for c, title in zip(centers, titles):
                self._draw_I_outline(ax, sec, y_shift=c, edge="black", face="#f8fafc")
                ax.text(c, h * 0.72, title, ha="center", va="bottom", fontsize=11, fontweight="bold")

            self._draw_tau_due_to_shear(ax, sec, centers[0], data["Vz_kN"], data["Vy_kN"], color="#2563eb")
            self._draw_tau_due_to_torsion(ax, sec, centers[1], data["Tx_kNm"], color="#7c3aed")

            self._draw_tau_due_to_shear(ax, sec, centers[2], data["Vz_kN"], data["Vy_kN"], color="#2563eb")
            self._draw_tau_due_to_torsion(ax, sec, centers[2], data["Tx_kNm"], color="#7c3aed")

            ax.text(
                centers[0] - 0.70 * b,
                -0.92 * h,
                (
                    f"Vz,max = {data['Vz_kN']:.2f} kN à x = {data['x_Vz']:.2f} m\n"
                    f"Vy,max = {data['Vy_kN']:.2f} kN à x = {data['x_Vy']:.2f} m\n"
                    f"Tx,max = {data['Tx_kNm']:.2f} kNm à x = {data['x_Tx']:.2f} m"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
            )

            ax.text(
                centers[2] - 0.58 * b,
                -0.92 * h,
                (
                    "Bleu : cisaillement transverse Vz/Vy\n"
                    "Violet : torsion Saint-Venant Tx\n"
                    "Superposition illustrée qualitativement sur la paroi"
                ),
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#faf5ff", edgecolor="#d8b4fe"),
            )

            ax.set_title("Décomposition des contraintes de cisaillement τ sur la section", fontsize=12, fontweight="bold")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-0.9 * b, centers[2] + 0.9 * b)
            ax.set_ylim(-1.15 * h, 0.95 * h)
            ax.axis("off")

        def _build_ui(self):
            style = ttk.Style(self)
            for theme_name in ["vista", "xpnative", "default", "alt", "clam"]:
                try:
                    style.theme_use(theme_name)
                    break
                except Exception:
                    continue

            page_bg = "#f7f7f7"
            panel_bg = "#ffffff"
            line = "#cfcfcf"
            text = "#202020"
            tab_idle = "#ececec"
            tab_active = "#ffffff"

            self.configure(bg=page_bg)
            style.configure("TFrame", background=page_bg)
            style.configure("Panel.TFrame", background=panel_bg)
            style.configure("TLabelframe", background=page_bg, bordercolor=line, borderwidth=1, relief="groove", padding=6)
            style.configure("TLabelframe.Label", background=page_bg, foreground=text, font=("Segoe UI", 10, "bold"))
            style.configure("TLabel", background=page_bg, foreground=text, font=("Segoe UI", 10))
            style.configure("TButton", padding=(10, 5), font=("Segoe UI", 9))
            style.configure("TCheckbutton", background=page_bg, foreground=text, font=("Segoe UI", 9))
            style.configure("TEntry", padding=3)
            style.configure("TCombobox", padding=3)
            style.configure("TSpinbox", padding=3)
            style.configure("TNotebook", background=page_bg, borderwidth=0, tabmargins=(2, 2, 2, 0))
            style.configure("TNotebook.Tab", background=tab_idle, foreground=text, padding=(14, 7), font=("Segoe UI", 9))
            style.map("TNotebook.Tab", background=[("selected", tab_active), ("active", "#f4f4f4")], foreground=[("selected", text)])
            style.configure("Good.TLabel", background=page_bg, foreground="#1d7a2f", font=("Segoe UI", 10, "bold"))
            style.configure("Bad.TLabel", background=page_bg, foreground="#b42318", font=("Segoe UI", 10, "bold"))

            top = ttk.Frame(self, padding=(8, 8, 8, 4))
            top.pack(side="top", fill="x")
            ttk.Button(top, text="Calculer / mettre à jour", command=self.compute_all).pack(side="left")

            self.nb = ttk.Notebook(self)
            self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))

            self.tab_input = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_mnv = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_ndc = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_deversement = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_class = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_section = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
            self.tab_reference = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")

            self.nb.add(self.tab_input, text="1. Input + Synthèse")
            self.nb.add(self.tab_mnv, text="2. MNV + torsion")
            self.nb.add(self.tab_ndc, text="3. NDC")
            self.nb.add(self.tab_deversement, text="4. Déversement")
            self.nb.add(self.tab_class, text="5. Class")
            self.nb.add(self.tab_section, text="6. Section")
            self.nb.add(self.tab_reference, text="7. Références")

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

            # ── Colonnes 0 et 1 ont un poids 0 et une largeur minimale fixée à LEGEND_W.
            # Cela les empêche de s'étirer et les aligne avec la légende.
            grid.columnconfigure(0, weight=0, minsize=LEGEND_W)
            grid.columnconfigure(1, weight=0, minsize=LEGEND_W)
            grid.columnconfigure(2, weight=3)
            grid.columnconfigure(3, weight=3)
            for r in range(3):
                grid.rowconfigure(r, weight=1)

            # ── Conteneurs de colonne 0 et 1 : largeur fixée à LEGEND_W, propagation bloquée ──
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

            # ── Panneaux col0 : "Poutre acier" + "Conditions d'appuis" ──
            self.lf_beam = ttk.LabelFrame(col0_top, text="Poutre acier", padding=8)
            self.lf_beam.pack(fill="x", padx=4, pady=4)

            self.supports_frame = ttk.LabelFrame(col0_top, text="Conditions d'appuis par ddl", padding=8)
            self.supports_frame.pack(fill="x", padx=4, pady=4)

            # ── Panneaux col1 : "Section" + "Matériau / hypothèses" ──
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
            beam_draw_toolbar.grid(row=0, column=0, sticky="ew", padx=2, pady=(0, 4))
            beam_draw_toolbar.columnconfigure(1, weight=1)
            ttk.Label(beam_draw_toolbar, text="Vue centrée fixe · rotation souris").grid(row=0, column=0, sticky="w")
            ttk.Button(beam_draw_toolbar, text="Recentrer vue", command=self._reset_beam_view).grid(row=0, column=2, sticky="e", padx=(8, 0))

            beam_draw_body = ttk.Frame(lf_beam_draw)
            beam_draw_body.grid(row=1, column=0, sticky="nsew")
            beam_draw_body.columnconfigure(1, weight=8)
            beam_draw_body.columnconfigure(2, weight=2)
            beam_draw_body.rowconfigure(0, weight=1)

            # ── Légende : largeur de référence LEGEND_W ──
            self.scheme_legend_frame = ttk.LabelFrame(beam_draw_body, text="Légende", padding=6)
            self.scheme_legend_frame.grid(row=0, column=0, sticky="nsw", padx=(0, 6), pady=0)
            self.scheme_legend_frame.configure(width=LEGEND_W)
            self.scheme_legend_frame.grid_propagate(False)

            self.scheme_plot_frame = ttk.Frame(beam_draw_body)
            self.scheme_plot_frame.grid(row=0, column=1, sticky="nsew")
            self.scheme_plot_frame.rowconfigure(0, weight=1)
            self.scheme_plot_frame.columnconfigure(0, weight=1)

            self.scheme_section_frame = ttk.LabelFrame(beam_draw_body, text="Section utilisée", padding=6)
            self.scheme_section_frame.grid(row=0, column=2, sticky="nsew", padx=(0, 0), pady=0)
            self.scheme_section_frame.configure(width=LEGEND_W)
            self.scheme_section_frame.grid_propagate(False)
            self.scheme_section_frame.rowconfigure(0, weight=1)
            self.scheme_section_frame.columnconfigure(0, weight=1)

            lf_input_detail = ttk.LabelFrame(right_bottom, text="Données d'entrée de calcul", padding=6)
            lf_input_detail.pack(fill="both", expand=True, padx=4, pady=4)

            ttk.Label(self.lf_beam, text="Nombre de travées").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            ncombo = ttk.Combobox(self.lf_beam, textvariable=self.vars["n_spans"], values=[1, 2, 3, 4, 5, 6], state="readonly", width=8)
            ncombo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            ncombo.bind("<<ComboboxSelected>>", lambda e: self._on_n_spans_change())

            self.spans_loads_holder = ttk.Frame(self.lf_beam)
            self.spans_loads_holder.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=2, pady=(8, 4))

            ttk.Label(self.lf_section, text="Profil catalogue").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            sec_combo = ttk.Combobox(self.lf_section, textvariable=self.vars["section"], values=list(SECTION_CATALOG.keys()), state="readonly", width=18)
            sec_combo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            sec_combo.bind("<<ComboboxSelected>>", lambda e: self.compute_all())

            ttk.Label(self.lf_material, text="fy [MPa]").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["fy"], width=10).grid(row=0, column=1, sticky="w", padx=4, pady=4)

            ttk.Label(self.lf_material, text="E [MPa]").grid(row=1, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["E_mpa"], width=10).grid(row=1, column=1, sticky="w", padx=4, pady=4)

            ttk.Label(self.lf_material, text="Catalogue sections : JSON local du dossier").grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="z_g = z_a - z_s [mm]").grid(row=3, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["zg_mm"], width=10).grid(row=3, column=1, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="Axe fort y = perpendiculaire à l'âme ; axe faible z = perpendiculaire aux semelles").grid(row=4, column=0, columnspan=2, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="Torsion : modèle Saint-Venant uniquement, sans warping").grid(row=5, column=0, columnspan=2, sticky="w", padx=4, pady=4)

    

            self.fig_beam_input = Figure(figsize=(12.5, 5.0), dpi=100)
            self.fig_beam_input.subplots_adjust(left=0.00, right=1.00, bottom=0.00, top=0.95)
            self.ax_beam_input = self.fig_beam_input.add_subplot(111, projection="3d")
            self.ax_beam_input.set_position([0.00, 0.00, 1.00, 0.95])
            self.canvas_beam_input = FigureCanvasTkAgg(self.fig_beam_input, master=self.scheme_plot_frame)
            self.canvas_beam_input.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            self.canvas_beam_input.get_tk_widget().bind("<Configure>", self._on_scheme_canvas_configure)
            self.canvas_beam_input.mpl_connect("button_press_event", self._on_beam_press)
            self.canvas_beam_input.mpl_connect("motion_notify_event", self._on_beam_motion)
            self.canvas_beam_input.mpl_connect("button_release_event", self._on_beam_release)

            self.fig_scheme_section = Figure(figsize=(3.4, 4.8), dpi=100)
            self.fig_scheme_section.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.95)
            self.ax_scheme_section = self.fig_scheme_section.add_subplot(111)
            self.canvas_scheme_section = FigureCanvasTkAgg(self.fig_scheme_section, master=self.scheme_section_frame)
            self.canvas_scheme_section.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            self._build_scheme_legend()

            self.input_detail_text = tk.Text(lf_input_detail, wrap="word", font=("Consolas", 10), bg="#ffffff", relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.input_detail_text.pack(fill="both", expand=True)

            summary_outer = ttk.Frame(syn_frame)
            summary_outer.pack(fill="both", expand=True)
            self.summary_canvas = tk.Canvas(summary_outer, bg="#ffffff", highlightthickness=1, highlightbackground="#d0d0d0")
            self.summary_scrollbar = ttk.Scrollbar(summary_outer, orient="vertical", command=self.summary_canvas.yview)
            self.summary_canvas.configure(yscrollcommand=self.summary_scrollbar.set)
            self.summary_scrollbar.pack(side="right", fill="y")
            self.summary_canvas.pack(side="left", fill="both", expand=True)
            self.summary_container = ttk.Frame(self.summary_canvas)
            self.summary_window = self.summary_canvas.create_window((0, 0), window=self.summary_container, anchor="nw")
            self.summary_container.bind("<Configure>", self._on_summary_configure)
            self.summary_canvas.bind("<Configure>", self._on_summary_canvas_configure)
            self.summary_canvas.bind_all("<MouseWheel>", self._on_summary_mousewheel)

        def _on_summary_configure(self, event=None):
            self.summary_canvas.configure(scrollregion=self.summary_canvas.bbox("all"))

        def _on_summary_canvas_configure(self, event):
            self.summary_canvas.itemconfigure(self.summary_window, width=event.width)

        def _on_summary_mousewheel(self, event):
            if not hasattr(self, "summary_canvas"):
                return
            try:
                x_root = self.winfo_pointerx()
                y_root = self.winfo_pointery()
                widget = self.winfo_containing(x_root, y_root)
            except Exception:
                widget = None
            if widget is None:
                return
            if widget == self.summary_canvas or str(widget).startswith(str(self.summary_canvas)) or str(widget).startswith(str(self.summary_container)):
                delta = -1 if getattr(event, "delta", 0) > 0 else 1
                if getattr(event, "num", None) == 4:
                    delta = -1
                elif getattr(event, "num", None) == 5:
                    delta = 1
                self.summary_canvas.yview_scroll(delta, "units")

        def _reset_beam_view(self):
            self.beam_view_elev = 18.0
            self.beam_view_azim = -58.0
            self._refresh_input_beam_only()

        def _step_scheme_zoom(self, delta):
            return

        def _step_scheme_load_scale(self, delta):
            v = float(self.scheme_load_scale_var.get()) + delta
            v = min(3.0, max(0.4, v))
            self.scheme_load_scale_var.set(v)
            self._refresh_input_beam_only()

        def _step_scheme_support_scale(self, delta):
            v = float(self.scheme_support_scale_var.get()) + delta
            v = min(3.0, max(0.4, v))
            self.scheme_support_scale_var.set(v)
            self._refresh_input_beam_only()

        def _reset_scheme_zoom(self):
            return

        def _on_scheme_zoom_changed(self, _value=None):
            return

        def _on_scheme_mousewheel(self, event):
            return
        
        def _on_ndc_canvas_configure(self, event):
            if hasattr(self, "_ndc_window_id"):
                self._ndc_tk_canvas.itemconfigure(self._ndc_window_id, width=event.width)
                bbox = self._ndc_tk_canvas.bbox("all")
                if bbox is not None:
                    self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _build_scheme_legend(self):
            for child in self.scheme_legend_frame.winfo_children():
                child.destroy()

            axis_canvas = tk.Canvas(self.scheme_legend_frame, width=90, height=70, highlightthickness=0, bg="#f7f7f7")
            axis_canvas.grid(row=0, column=0, sticky="w", pady=(0, 8))
            axis_canvas.create_line(15, 55, 65, 55, fill="#d62728", width=2, arrow="last")
            axis_canvas.create_text(72, 55, text="x", fill="#d62728", anchor="w")
            axis_canvas.create_line(15, 55, 38, 28, fill="#9467bd", width=2, arrow="last")
            axis_canvas.create_text(42, 24, text="y", fill="#9467bd", anchor="w")
            axis_canvas.create_line(15, 55, 15, 10, fill="#2ca02c", width=2, arrow="last")
            axis_canvas.create_text(15, 4, text="z", fill="#2ca02c", anchor="n")

            legend_items = [
                ("qz", "force selon z", "#1f77b4"),
                ("qy", "force selon y", "#ff7f0e"),
                ("mx", "torsion autour de x", "#9467bd"),
                ("my", "moment autour de y", "#2ca02c"),
                ("mz", "moment autour de z", "#8c564b"),
                ("Nx", "effort normal axe x", "#b91c1c"),
            ]
            for i, (sym, desc, color) in enumerate(legend_items, start=1):
                row = ttk.Frame(self.scheme_legend_frame)
                row.grid(row=i, column=0, sticky="ew", pady=2)
                swatch = tk.Canvas(row, width=18, height=12, highlightthickness=0, bg="#f7f7f7")
                swatch.pack(side="left", padx=(0, 6))
                swatch.create_line(2, 6, 16, 6, fill=color, width=3)
                ttk.Label(row, text=f"{sym} : {desc}", foreground=color).pack(side="left", anchor="w")

            ctrl1 = ttk.Frame(self.scheme_legend_frame)
            ctrl1.grid(row=len(legend_items) + 1, column=0, sticky="ew", pady=(10, 4))
            ttk.Label(ctrl1, text="Taille flèches/moments").pack(side="left")
            ttk.Button(ctrl1, text="-", width=3, command=lambda: self._step_scheme_load_scale(-0.1)).pack(side="right", padx=(4, 0))
            ttk.Button(ctrl1, text="+", width=3, command=lambda: self._step_scheme_load_scale(0.1)).pack(side="right")

            ctrl2 = ttk.Frame(self.scheme_legend_frame)
            ctrl2.grid(row=len(legend_items) + 2, column=0, sticky="ew", pady=(2, 8))
            ttk.Label(ctrl2, text="Taille appuis").pack(side="left")
            ttk.Button(ctrl2, text="-", width=3, command=lambda: self._step_scheme_support_scale(-0.1)).pack(side="right", padx=(4, 0))
            ttk.Button(ctrl2, text="+", width=3, command=lambda: self._step_scheme_support_scale(0.1)).pack(side="right")

            ttk.Label(
                self.scheme_legend_frame,
                text="Rotation : clic-glissé dans le schéma\nZoom : molette ou slider",
                justify="left",
                wraplength=255,
            ).grid(row=len(legend_items) + 3, column=0, sticky="sw", pady=(6, 0))

        def _on_scheme_canvas_configure(self, event=None):
            try:
                self.fig_beam_input.subplots_adjust(left=0.00, right=1.00, bottom=0.00, top=1.00)
                self.ax_beam_input.set_position([0.00, 0.00, 1.00, 1.00])
                self.canvas_beam_input.draw_idle()
            except Exception:
                pass
            # Redessine le schéma poutre pour remplir le nouvel espace
            if hasattr(self, "_resize_job"):
                try:
                    self.after_cancel(self._resize_job)
                except Exception:
                    pass
            self._resize_job = self.after(120, self._refresh_input_beam_only)

        def _draw_scheme_section_2d(self):
            ax = self.ax_scheme_section
            ax.clear()
 
            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf, r = sec["h"], sec["b"], sec["tw"], sec["tf"], sec["r"]
 
            # Déterminer si c'est un U/C
            name_upper = self.vars["section"].get().upper().strip()
            is_ch = any(name_upper.startswith(p) for p in CHANNEL_SECTION_PREFIXES)
            if not is_ch and name_upper.startswith("C") and len(name_upper) > 1 and (name_upper[1:2].isdigit() or name_upper[1:2] in (" ", "-", "/")):
                is_ch = True
 
            if is_ch:
                # ── U/C : âme à gauche, semelles vers la droite ──
                # Coordonnées y : 0 = bord gauche de l'âme, b = bord droit des semelles
                # Coordonnées z : -h/2 (bas) à +h/2 (haut)
 
                yL = 0.0        # bord gauche global
                yR = b          # bord droit global
                ywl = 0.0       # bord gauche de l'âme
                ywr = tw        # bord droit de l'âme
                zB = -h / 2.0
                zT = h / 2.0
                ztf = zT - tf   # bas de la semelle haute
                zbf = zB + tf   # haut de la semelle basse
 
                # Remplissage
                ax.add_patch(Rectangle((yL, zT - tf), b, tf, facecolor="#dbeafe", edgecolor="none"))
                ax.add_patch(Rectangle((ywl, zbf), tw, h - 2 * tf, facecolor="#bfdbfe", edgecolor="none"))
                ax.add_patch(Rectangle((yL, zB), b, tf, facecolor="#dbeafe", edgecolor="none"))
 
                # Contour (simplifié sans congés pour U)
                def arc_points(cy, cz, radius, a0, a1, n=18):
                    ang = np.radians(np.linspace(a0, a1, n))
                    return cy + radius * np.cos(ang), cz + radius * np.sin(ang)
 
                outline_y = [yL, yR, yR]
                outline_z = [zT, zT, ztf]
 
                # Congé haut droit (intérieur)
                ay, az = arc_points(ywr + r, ztf - r, r, 90, 180)
                outline_y.extend(ay.tolist())
                outline_z.extend(az.tolist())
 
                outline_y.extend([ywr, ywr])
                outline_z.extend([ztf - r, zbf + r])
 
                # Congé bas droit (intérieur)
                ay, az = arc_points(ywr + r, zbf + r, r, 180, 270)
                outline_y.extend(ay.tolist())
                outline_z.extend(az.tolist())
 
                outline_y.extend([yR, yR, yL, yL])
                outline_z.extend([zbf, zB, zB, zT])
 
                ax.plot(outline_y, outline_z, color="#334155", lw=1.3)
 
                # ── Cotation b (largeur) ──
                dim_gap = max(35.0, 0.18 * max(h, b))
                z_dim_b = zT + dim_gap
                ax.plot([yL, yR], [z_dim_b, z_dim_b], color="#6b7280", lw=1.0)
                ax.plot([yL, yL], [zT, z_dim_b], color="#6b7280", lw=1.0)
                ax.plot([yR, yR], [zT, z_dim_b], color="#6b7280", lw=1.0)
                ax.annotate("", xy=(yL, z_dim_b), xytext=(yR, z_dim_b),
                            arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
                ax.text(b / 2, z_dim_b + 0.35 * dim_gap, f"b = {b:.0f} mm",
                        ha="center", va="bottom", fontsize=9)
 
                # ── Cotation h (hauteur) ──
                y_dim_h = yR + dim_gap
                ax.plot([y_dim_h, y_dim_h], [zB, zT], color="#6b7280", lw=1.0)
                ax.plot([yR, y_dim_h], [zB, zB], color="#6b7280", lw=1.0)
                ax.plot([yR, y_dim_h], [zT, zT], color="#6b7280", lw=1.0)
                ax.annotate("", xy=(y_dim_h, zB), xytext=(y_dim_h, zT),
                            arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
                ax.text(y_dim_h + 0.35 * dim_gap, 0.0, f"h = {h:.0f} mm",
                        rotation=90, ha="left", va="center", fontsize=9)
 
                # ── Cotation tw ──
                z_mid = 0.0
                ax.plot([ywl, ywr], [z_mid, z_mid], color="#ef4444", lw=1.4)
                ax.annotate("", xy=(ywl, z_mid), xytext=(ywr, z_mid),
                            arrowprops=dict(arrowstyle="<->", color="#ef4444", lw=1.0))
                ax.text(tw / 2, z_mid + 0.08 * h, f"tw = {tw:.1f} mm",
                        color="#ef4444", ha="center", va="bottom", fontsize=8)
 
                # ── Cotation tf ──
                y_tf = yR + 0.35 * dim_gap
                ax.plot([y_tf, y_tf], [zT - tf, zT], color="#10b981", lw=1.0)
                ax.annotate("", xy=(y_tf, zT - tf), xytext=(y_tf, zT),
                            arrowprops=dict(arrowstyle="<->", color="#10b981", lw=1.0))
                ax.text(y_tf + 0.12 * dim_gap, zT - tf / 2, f"tf = {tf:.1f} mm",
                        color="#10b981", rotation=90, ha="left", va="center", fontsize=8)
 
                # ── Nom + aire ──
                ax.text(b / 2, zB - 0.28 * dim_gap, self.vars["section"].get(),
                        ha="center", va="top", fontsize=10, fontweight="bold")
                ax.text(b / 2, zB - 0.52 * dim_gap, f"A = {sec['A']:.0f} mm²",
                        ha="center", va="top", fontsize=8)
 
                ax.set_xlim(-0.45 * dim_gap, yR + 1.10 * dim_gap)
                ax.set_ylim(zB - 0.85 * dim_gap, zT + 1.05 * dim_gap)
 
            else:
                # ── I/H : code original inchangé ──
                yL, yR = -b / 2.0, b / 2.0
                ywl, ywr = -tw / 2.0, tw / 2.0
                zB, zT = -h / 2.0, h / 2.0
                ztf, zbf = zT - tf, zB + tf
 
                ax.add_patch(Rectangle((yL, zT - tf), b, tf, facecolor="#dbeafe", edgecolor="none"))
                ax.add_patch(Rectangle((-tw / 2.0, zB + tf), tw, h - 2 * tf, facecolor="#bfdbfe", edgecolor="none"))
                ax.add_patch(Rectangle((yL, zB), b, tf, facecolor="#dbeafe", edgecolor="none"))
 
                def arc_points(cy, cz, radius, a0, a1, n=18):
                    ang = np.radians(np.linspace(a0, a1, n))
                    return cy + radius * np.cos(ang), cz + radius * np.sin(ang)
 
                outline_y = [yL, yR, yR, ywr + r]
                outline_z = [zT, zT, ztf, ztf]
                ay, az = arc_points(ywr + r, ztf - r, r, 90, 180)
                outline_y.extend(ay.tolist()); outline_z.extend(az.tolist())
                outline_y.extend([ywr, ywr]); outline_z.extend([ztf - r, zbf + r])
                ay, az = arc_points(ywr + r, zbf + r, r, 180, 270)
                outline_y.extend(ay.tolist()); outline_z.extend(az.tolist())
                outline_y.extend([yR, yR, yL, yL, ywl - r])
                outline_z.extend([zbf, zB, zB, zbf, zbf])
                ay, az = arc_points(ywl - r, zbf + r, r, 270, 360)
                outline_y.extend(ay.tolist()); outline_z.extend(az.tolist())
                outline_y.extend([ywl, ywl]); outline_z.extend([zbf + r, ztf - r])
                ay, az = arc_points(ywl - r, ztf - r, r, 0, 90)
                outline_y.extend(ay.tolist()); outline_z.extend(az.tolist())
                outline_y.extend([yL, yL]); outline_z.extend([ztf, zT])
 
                ax.plot(outline_y, outline_z, color="#334155", lw=1.3)
 
                dim_gap = max(35.0, 0.18 * max(h, b))
                z_dim_b = zT + dim_gap
                ax.plot([yL, yR], [z_dim_b, z_dim_b], color="#6b7280", lw=1.0)
                ax.plot([yL, yL], [zT, z_dim_b], color="#6b7280", lw=1.0)
                ax.plot([yR, yR], [zT, z_dim_b], color="#6b7280", lw=1.0)
                ax.annotate("", xy=(yL, z_dim_b), xytext=(yR, z_dim_b),
                            arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
                ax.text(0.0, z_dim_b + 0.35 * dim_gap, f"b = {b:.0f} mm",
                        ha="center", va="bottom", fontsize=9)
 
                y_dim_h = yR + dim_gap
                ax.plot([y_dim_h, y_dim_h], [zB, zT], color="#6b7280", lw=1.0)
                ax.plot([yR, y_dim_h], [zB, zB], color="#6b7280", lw=1.0)
                ax.plot([yR, y_dim_h], [zT, zT], color="#6b7280", lw=1.0)
                ax.annotate("", xy=(y_dim_h, zB), xytext=(y_dim_h, zT),
                            arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
                ax.text(y_dim_h + 0.35 * dim_gap, 0.0, f"h = {h:.0f} mm",
                        rotation=90, ha="left", va="center", fontsize=9)
 
                z_mid = 0.0
                ax.plot([-tw / 2, tw / 2], [z_mid, z_mid], color="#ef4444", lw=1.4)
                ax.annotate("", xy=(-tw / 2, z_mid), xytext=(tw / 2, z_mid),
                            arrowprops=dict(arrowstyle="<->", color="#ef4444", lw=1.0))
                ax.text(0.0, z_mid + 0.08 * h, f"tw = {tw:.1f} mm",
                        color="#ef4444", ha="center", va="bottom", fontsize=8)
 
                y_tf = yL - 0.55 * dim_gap
                ax.plot([y_tf, y_tf], [zT - tf, zT], color="#10b981", lw=1.0)
                ax.annotate("", xy=(y_tf, zT - tf), xytext=(y_tf, zT),
                            arrowprops=dict(arrowstyle="<->", color="#10b981", lw=1.0))
                ax.text(y_tf - 0.18 * dim_gap, zT - tf / 2, f"tf = {tf:.1f} mm",
                        color="#10b981", rotation=90, ha="right", va="center", fontsize=8)
 
                guide1_y = [ywl - 1.2 * r, ywl - 0.15 * r]
                guide1_z = [ztf + 0.85 * r, ztf - 0.20 * r]
                guide2_y = [ywl + 0.15 * r, ywl + 1.2 * r]
                guide2_z = [ztf - 0.20 * r, ztf + 0.85 * r]
                ax.plot(guide1_y, guide1_z, color="#4b5563", lw=0.9, ls="--")
                ax.plot(guide2_y, guide2_z, color="#4b5563", lw=0.9, ls="--")
                ax.annotate(
                    f"r = {r:.0f} mm",
                    xy=(ywl - 0.72 * r, ztf - 0.72 * r),
                    xytext=(yL + 0.10 * b, ztf - 1.6 * r),
                    color="#374151", fontsize=9, ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="#374151", lw=1.0))
 
                ax.text(0.0, zB - 0.28 * dim_gap, self.vars["section"].get(),
                        ha="center", va="top", fontsize=10, fontweight="bold")
                ax.text(0.0, zB - 0.52 * dim_gap, f"A = {sec['A']:.0f} mm²",
                        ha="center", va="top", fontsize=8)
 
                ax.set_xlim(yL - 1.45 * dim_gap, yR + 1.10 * dim_gap)
                ax.set_ylim(zB - 0.85 * dim_gap, zT + 1.05 * dim_gap)
 
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
            self.canvas_scheme_section.draw_idle()

        def _on_beam_press(self, event):
            if event.inaxes != self.ax_beam_input or event.x is None or event.y is None:
                return
            self._beam_drag_last = (event.x, event.y)

        def _on_beam_motion(self, event):
            if self._beam_drag_last is None or event.inaxes != self.ax_beam_input or event.x is None or event.y is None:
                return
            dx = event.x - self._beam_drag_last[0]
            dy = event.y - self._beam_drag_last[1]
            self.beam_view_azim += dx * 0.35
            self.beam_view_elev = max(-89.0, min(89.0, self.beam_view_elev - dy * 0.25))
            self._beam_drag_last = (event.x, event.y)
            self._refresh_input_beam_only()

        def _on_beam_release(self, event):
            self._beam_drag_last = None

        def _build_tab_mnv(self):
            fig = Figure(figsize=(12, 9), dpi=100)
            self.axVz = fig.add_subplot(321)
            self.axMy = fig.add_subplot(323)
            self.axUz = fig.add_subplot(325)
            self.axVy = fig.add_subplot(322)
            self.axMz = fig.add_subplot(324)
            self.axUy = fig.add_subplot(326)
            fig.tight_layout(pad=2.0)
            self.mnv_canvas = FigureCanvasTkAgg(fig, master=self.tab_mnv)
            self.mnv_canvas.get_tk_widget().pack(fill="both", expand=True)
            self.mnv_fig = fig

        def _on_ndc_canvas_configure(self, event):
            # Le frame interne prend la largeur visible du canvas
            self._ndc_tk_canvas.itemconfigure(self._ndc_window_id, width=event.width)

            bbox = self._ndc_tk_canvas.bbox("all")
            if bbox is not None:
                self._ndc_tk_canvas.configure(scrollregion=bbox)


        def _on_ndc_inner_configure(self, event=None):
            bbox = self._ndc_tk_canvas.bbox("all")
            if bbox is not None:
                self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _build_tab_ndc(self):
            outer = ttk.Frame(self.tab_ndc)
            outer.pack(fill="both", expand=True)

            vbar = ttk.Scrollbar(outer, orient="vertical")
            vbar.pack(side="right", fill="y")

            self._ndc_tk_canvas = tk.Canvas(
                outer,
                bg="white",
                yscrollcommand=vbar.set,
                highlightthickness=0,
            )
            self._ndc_tk_canvas.pack(side="left", fill="both", expand=True)
            vbar.config(command=self._ndc_tk_canvas.yview)

            # Frame intermédiaire : c'est lui qu'on met dans le canvas scrollable
            self._ndc_inner_frame = ttk.Frame(self._ndc_tk_canvas)
            self._ndc_window_id = self._ndc_tk_canvas.create_window(
                (0, 0),
                window=self._ndc_inner_frame,
                anchor="nw",
            )

            self.ndc_fig = Figure(figsize=(10, 6), dpi=96)
            self.ndc_fig.patch.set_facecolor("white")

            self._ndc_mpl_canvas = FigureCanvasTkAgg(self.ndc_fig, master=self._ndc_inner_frame)
            self._ndc_mpl_widget = self._ndc_mpl_canvas.get_tk_widget()
            self._ndc_mpl_widget.pack(side="top", anchor="nw")

            self._ndc_tk_canvas.bind("<Configure>", self._on_ndc_canvas_configure)
            self._ndc_inner_frame.bind("<Configure>", self._on_ndc_inner_configure)

            def _ndc_scroll(event):
                if getattr(event, "delta", 0):
                    self._ndc_tk_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                elif getattr(event, "num", None) == 4:
                    self._ndc_tk_canvas.yview_scroll(-1, "units")
                elif getattr(event, "num", None) == 5:
                    self._ndc_tk_canvas.yview_scroll(1, "units")

            self._ndc_tk_canvas.bind("<MouseWheel>", _ndc_scroll)
            self._ndc_mpl_widget.bind("<MouseWheel>", _ndc_scroll)
            self._ndc_tk_canvas.bind("<Button-4>", _ndc_scroll)
            self._ndc_tk_canvas.bind("<Button-5>", _ndc_scroll)
            self._ndc_mpl_widget.bind("<Button-4>", _ndc_scroll)
            self._ndc_mpl_widget.bind("<Button-5>", _ndc_scroll)

        def _build_tab_deversement(self):
            outer = ttk.Frame(self.tab_deversement)
            outer.pack(fill="both", expand=True)

            top = ttk.LabelFrame(outer, text="Synthèse déversement", padding=6)
            top.pack(fill="both", expand=True, pady=(0, 6))

            bottom = ttk.LabelFrame(outer, text="Courbes de déversement", padding=6)
            bottom.pack(fill="both", expand=True)

            self.deversement_text = tk.Text(top, wrap="word", font=("Consolas", 10), bg="#ffffff", relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.deversement_text.pack(fill="both", expand=True)

            self.dev_fig = Figure(figsize=(9, 4.6), dpi=100)
            self.dev_ax = self.dev_fig.add_subplot(111)
            self.dev_canvas = FigureCanvasTkAgg(self.dev_fig, master=bottom)
            self.dev_canvas.get_tk_widget().pack(fill="both", expand=True)

        def _build_tab_class(self):
            pane = ttk.Panedwindow(self.tab_class, orient="horizontal")
            pane.pack(fill="both", expand=True)

            left = ttk.Frame(pane)
            right = ttk.Frame(pane)
            pane.add(left, weight=2)
            pane.add(right, weight=5)

            self.class_text = tk.Text(left, wrap="word", font=("Consolas", 10), width=46,
                                      bg="#ffffff", relief="flat",
                                      highlightthickness=1, highlightbackground="#d0d0d0")
            self.class_text.pack(fill="both", expand=True)

            self.class_fig = Figure(figsize=(11, 7), dpi=100)
            self.class_ax = self.class_fig.add_subplot(1, 2, 1)
            self.class_ax_eff = self.class_fig.add_subplot(1, 2, 2)
            self.class_fig.tight_layout(pad=2.5)
            self.class_canvas = FigureCanvasTkAgg(self.class_fig, master=right)
            self.class_canvas.get_tk_widget().pack(fill="both", expand=True)

        def _build_tab_section(self):
            outer = ttk.Frame(self.tab_section)
            outer.pack(fill="both", expand=True)
        
            toolbar = ttk.Frame(outer)
            toolbar.pack(fill="x", padx=6, pady=(6, 2))
        
            ttk.Label(toolbar, text="Travée illustrée").pack(side="left", padx=(0, 6))
            self.section_span_combo = ttk.Combobox(
                toolbar, textvariable=self.section_span_var,
                values=[1], state="readonly", width=8,
            )
            self.section_span_combo.pack(side="left")
            self.section_span_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_section_tab())
        
            ttk.Label(
                toolbar,
                text="σ = N/A − My·z/Iy + Mz·y/Iz   |   τ = τ(V) + τ_SV(Tx)   |   VM = √(σ² + 3τ²)",
            ).pack(side="left", padx=(12, 0))
        
            self.section_fig = Figure(figsize=(20, 10), dpi=100)
            gs = self.section_fig.add_gridspec(
                2, 4, hspace=0.30, wspace=0.18,
                left=0.02, right=0.98, top=0.94, bottom=0.03
            )
            self.section_axes = {
                "sigma_N":   self.section_fig.add_subplot(gs[0, 0]),
                "sigma_My":  self.section_fig.add_subplot(gs[0, 1]),
                "sigma_Mz":  self.section_fig.add_subplot(gs[0, 2]),
                "sigma_tot": self.section_fig.add_subplot(gs[0, 3]),
                "tau_V":     self.section_fig.add_subplot(gs[1, 0]),
                "tau_Tx":    self.section_fig.add_subplot(gs[1, 1]),
                "tau_tot":   self.section_fig.add_subplot(gs[1, 2]),
                "vonmises":  self.section_fig.add_subplot(gs[1, 3]),
            }
        
            self.section_canvas = FigureCanvasTkAgg(self.section_fig, master=outer)
            self.section_canvas.get_tk_widget().pack(fill="both", expand=True)
 


        def _build_tab_reference(self):
            columns = ("resultat", "formule", "reference")
            self.reference_tree = ttk.Treeview(self.tab_reference, columns=columns, show="tree headings", height=18)
            self.reference_tree.heading("#0", text="Valeur")
            self.reference_tree.heading("resultat", text="Résultat")
            self.reference_tree.heading("formule", text="Formule")
            self.reference_tree.heading("reference", text="Référence")

            self.reference_tree.column("#0", width=220, anchor="w")
            self.reference_tree.column("resultat", width=200, anchor="w")
            self.reference_tree.column("formule", width=470, anchor="w")
            self.reference_tree.column("reference", width=250, anchor="w")

            yscroll = ttk.Scrollbar(self.tab_reference, orient="vertical", command=self.reference_tree.yview)
            self.reference_tree.configure(yscrollcommand=yscroll.set)

            self.reference_tree.pack(side="left", fill="both", expand=True)
            yscroll.pack(side="right", fill="y")

        def _on_n_spans_change(self, *args):
            self._rebuild_span_load_ui()
            self.rebuild_support_ui()
            self._refresh_input_beam_only()

        def _rebuild_span_load_ui(self, initial=False):
            try:
                n = int(self.vars["n_spans"].get())
            except Exception:
                n = 1

            n = max(1, min(6, n))
            old_spans = [v.get() for v in self.span_vars]
            old_qz = [v.get() for v in self.load_qz_vars]
            old_qy = [v.get() for v in self.load_qy_vars]
            old_mx = [v.get() for v in self.load_mx_vars]
            old_my = [v.get() for v in self.load_my_vars]
            old_mz = [v.get() for v in self.load_mz_vars]
            old_py = [v.get() for v in self.load_py_vars]
            old_py_alpha = [v.get() for v in self.load_py_alpha_vars]
            old_pz = [v.get() for v in self.load_pz_vars]
            old_pz_alpha = [v.get() for v in self.load_pz_alpha_vars]
            old_ned = [v.get() for v in self.load_ned_vars]
            selected = int(getattr(self, "edit_span_var", tk.IntVar(value=1)).get() or 1)
            selected = max(1, min(selected, n))

            for w in self.spans_loads_holder.winfo_children():
                w.destroy()

            self.span_vars = []
            self.load_qz_vars = []
            self.load_qy_vars = []
            self.load_mx_vars = []
            self.load_my_vars = []
            self.load_mz_vars = []
            self.load_py_vars = []
            self.load_py_alpha_vars = []
            self.load_pz_vars = []
            self.load_pz_alpha_vars = []
            self.load_ned_vars = []

            for i in range(n):
                self.span_vars.append(tk.DoubleVar(value=old_spans[i] if i < len(old_spans) else 6.0))
                self.load_qz_vars.append(tk.DoubleVar(value=old_qz[i] if i < len(old_qz) else DEFAULT_QZ_KN_M))
                self.load_qy_vars.append(tk.DoubleVar(value=old_qy[i] if i < len(old_qy) else DEFAULT_QY_KN_M))
                self.load_mx_vars.append(tk.DoubleVar(value=old_mx[i] if i < len(old_mx) else DEFAULT_MX_KNM_M))
                self.load_my_vars.append(tk.DoubleVar(value=old_my[i] if i < len(old_my) else DEFAULT_MY_KNM_M))
                self.load_mz_vars.append(tk.DoubleVar(value=old_mz[i] if i < len(old_mz) else DEFAULT_MZ_KNM_M))
                self.load_py_vars.append(tk.DoubleVar(value=old_py[i] if i < len(old_py) else 0.0))
                self.load_py_alpha_vars.append(tk.DoubleVar(value=old_py_alpha[i] if i < len(old_py_alpha) else 0.5))
                self.load_pz_vars.append(tk.DoubleVar(value=old_pz[i] if i < len(old_pz) else 0.0))
                self.load_pz_alpha_vars.append(tk.DoubleVar(value=old_pz_alpha[i] if i < len(old_pz_alpha) else 0.5))
                self.load_ned_vars.append(tk.DoubleVar(value=old_ned[i] if i < len(old_ned) else DEFAULT_NED_KN))

            self.edit_span_var.set(selected)

            topbar = ttk.Frame(self.spans_loads_holder)
            topbar.grid(row=0, column=0, sticky="ew", padx=4, pady=(2, 6))
            ttk.Label(topbar, text="Travée à éditer").pack(side="left")
            edit_combo = ttk.Combobox(topbar, textvariable=self.edit_span_var, values=list(range(1, n + 1)), state="readonly", width=8)
            edit_combo.pack(side="left", padx=(8, 0))
            edit_combo.bind("<<ComboboxSelected>>", lambda e: self._rebuild_span_load_ui(initial=True))

            i = selected - 1
            card = ttk.LabelFrame(self.spans_loads_holder, text=f"Travée {selected}", padding=6)
            card.grid(row=1, column=0, sticky="ew", padx=4, pady=4)

            ttk.Label(card, text="L [m]").grid(row=0, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.span_vars[i], width=10).grid(row=0, column=1, sticky="w", padx=2, pady=2)

            ttk.Label(card, text="qz [kN/m] -> My").grid(row=1, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_qz_vars[i], width=10).grid(row=1, column=1, sticky="w", padx=2, pady=2)

            ttk.Label(card, text="qy [kN/m] -> Mz").grid(row=2, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_qy_vars[i], width=10).grid(row=2, column=1, sticky="w", padx=2, pady=2)

            ttk.Label(card, text="mx [kNm/m] -> Tx").grid(row=3, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_mx_vars[i], width=10).grid(row=3, column=1, sticky="w", padx=2, pady=2)

            ttk.Label(card, text="my [kNm/m] -> My").grid(row=4, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_my_vars[i], width=10).grid(row=4, column=1, sticky="w", padx=2, pady=2)

            ttk.Label(card, text="mz [kNm/m] -> Mz").grid(row=5, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_mz_vars[i], width=10).grid(row=5, column=1, sticky="w", padx=2, pady=2)

            ttk.Separator(card, orient="horizontal").grid(row=6, column=0, columnspan=2, sticky="ew", pady=(6, 2))
            ttk.Label(card, text="Pz [kN] -> My").grid(row=7, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_pz_vars[i], width=10).grid(row=7, column=1, sticky="w", padx=2, pady=2)
            ttk.Label(card, text="pos. Pz (0-1)").grid(row=8, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_pz_alpha_vars[i], width=10).grid(row=8, column=1, sticky="w", padx=2, pady=2)
            ttk.Label(card, text="Py [kN] -> Mz").grid(row=9, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_py_vars[i], width=10).grid(row=9, column=1, sticky="w", padx=2, pady=2)
            ttk.Label(card, text="pos. Py (0-1)").grid(row=10, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_py_alpha_vars[i], width=10).grid(row=10, column=1, sticky="w", padx=2, pady=2)

            ttk.Separator(card, orient="horizontal").grid(row=11, column=0, columnspan=2, sticky="ew", pady=(6, 2))
            ttk.Label(card, text="Ned [kN] (+ tract., - comp.)").grid(row=12, column=0, sticky="w", padx=2, pady=2)
            ttk.Entry(card, textvariable=self.load_ned_vars[i], width=10).grid(row=12, column=1, sticky="w", padx=2, pady=2)
            if not initial:
                self.after(10, self.compute_all)

        def rebuild_support_ui(self, initial=False):
            for w in self.supports_frame.winfo_children():
                w.destroy()

            try:
                n = int(self.vars["n_spans"].get()) + 1
            except Exception:
                n = 2

            old = [{k: sv[k].get() for k in ("ux", "uy", "uz", "rx", "ry", "rz")} for sv in self.support_vars]
            self.support_vars = []

            for i in range(n):
                lf = ttk.LabelFrame(self.supports_frame, text=f"Appui {i}", padding=6)
                lf.grid(row=0, column=i, sticky="nw", padx=4, pady=4)

                default = old[i] if i < len(old) else {"ux": False, "uy": False, "uz": True, "rx": False, "ry": False, "rz": False}
                ux = tk.BooleanVar(value=default["ux"])
                uy = tk.BooleanVar(value=default["uy"])
                uz = tk.BooleanVar(value=default["uz"])
                rx = tk.BooleanVar(value=default["rx"])
                ry = tk.BooleanVar(value=default["ry"])
                rz = tk.BooleanVar(value=default["rz"])

                ttk.Checkbutton(lf, text="ux", variable=ux, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="uy", variable=uy, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="uz", variable=uz, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="rx", variable=rx, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="ry", variable=ry, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="rz", variable=rz, command=self._refresh_input_beam_only).pack(anchor="w")

                self.support_vars.append({"ux": ux, "uy": uy, "uz": uz, "rx": rx, "ry": ry, "rz": rz})

            if not initial:
                self.after(10, self.compute_all)

        def gather_inputs(self):
            spans = [float(v.get()) for v in self.span_vars]
            qz = [float(v.get()) for v in self.load_qz_vars]
            qy = [float(v.get()) for v in self.load_qy_vars]
            mx = [float(v.get()) for v in self.load_mx_vars]
            my = [float(v.get()) for v in self.load_my_vars]
            mz = [float(v.get()) for v in self.load_mz_vars]
            py = [float(v.get()) for v in self.load_py_vars]
            py_alpha = [min(max(float(v.get()), 0.0), 1.0) for v in self.load_py_alpha_vars]
            pz = [float(v.get()) for v in self.load_pz_vars]
            pz_alpha = [min(max(float(v.get()), 0.0), 1.0) for v in self.load_pz_alpha_vars]
            ned = [float(v.get()) for v in self.load_ned_vars]
            supports = [{k: bool(v[k].get()) for k in ("ux", "uy", "uz", "rx", "ry", "rz")} for v in self.support_vars]

            return spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports

        def compute_all(self):
            try:
                spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports = self.gather_inputs()

                if any(L <= 0 for L in spans):
                    raise ValueError("Toutes les portées doivent être positives.")
                if any(not np.isfinite(L) for L in spans):
                    raise ValueError("Les portées doivent être numériques.")
                if any(not np.isfinite(v) for v in qz + qy + mx + my + mz + py + pz):
                    raise ValueError("Les charges doivent être numériques.")

                if all(not s["uz"] for s in supports) and any(abs(v) > 1e-12 for v in qz + my + pz):
                    raise ValueError("Il faut au moins un blocage uz si des charges qz, my ou des forces ponctuelles Pz sont appliquées.")
                if all(not s["uy"] for s in supports) and any(abs(v) > 1e-12 for v in qy + mz + py):
                    raise ValueError("Il faut au moins un blocage uy si des charges qy, mz ou des forces ponctuelles Py sont appliquées.")
                if all(not s["rx"] for s in supports) and any(abs(v) > 1e-12 for v in mx):
                    raise ValueError("Il faut au moins un blocage rx si des couples mx sont appliqués.")

                fy = float(self.vars["fy"].get())
                e_mpa = float(self.vars["E_mpa"].get())
                if fy <= 0:
                    raise ValueError("fy doit être strictement positif.")
                if e_mpa <= 0:
                    raise ValueError("E doit être strictement positif.")

                self.calc = EC3BeamCalculator(
                    section_name=self.vars["section"].get(),
                    lengths_m=spans,
                    loads_qz_kN_m=qz,
                    loads_qy_kN_m=qy,
                    torsion_mx_kNm_m=mx,
                    moments_my_kNm_m=my,
                    moments_mz_kNm_m=mz,
                    loads_py_kN=py,
                    loads_py_alpha=py_alpha,
                    loads_pz_kN=pz,
                    loads_pz_alpha=pz_alpha,
                    supports=supports,
                    fy=fy,
                    e_mpa=e_mpa,
                    load_height_mm=float(self.vars["zg_mm"].get()),
                    n_ed_kN=ned,
                )
                self.class_data = self.calc.classify_section()
                self.major, self.minor, self.torsion = self.calc.run_all()
                (
                    self.checks_data,
                    self.span_deflection_checks_major,
                    self.span_deflection_checks_minor,
                    self.ltb,
                    self.biax_chk,
                    self.torsion_chk,
                    self.span_interaction_details,
                ) = self.calc.checks(self.major, self.minor, self.torsion)
                self.note_text = self.calc.note_de_calcul(
                    self.major,
                    self.minor,
                    self.torsion,
                    self.checks_data,
                    self.span_deflection_checks_major,
                    self.span_deflection_checks_minor,
                    self.ltb,
                )
                self.current_supports = supports
                self.refresh_all_tabs()
            except Exception as exc:
                messagebox.showerror("Erreur de calcul", str(exc))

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
            spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports = self.gather_inputs()

            res = self.calc.resistances()
            eff = self.calc.effective_section_properties()

            txt = [
                f"Nombre de travées : {len(spans)}",
                f"Portées [m] : {', '.join(f'{x:.2f} m' for x in spans)}",
                f"Charges qz [kN/m] -> My : {', '.join(f'{q:.2f}' for q in qz)}",
                f"Charges qy [kN/m] -> Mz : {', '.join(f'{q:.2f}' for q in qy)}",
                f"Forces Pz [kN] -> My : {', '.join(f'{p:.2f} @{a:.2f}L' for p, a in zip(pz, pz_alpha))}",
                f"Forces Py [kN] -> Mz : {', '.join(f'{p:.2f} @{a:.2f}L' for p, a in zip(py, py_alpha))}",
                f"Moments my [kNm/m] -> My : {', '.join(f'{m:.2f}' for m in my)}",
                f"Moments mz [kNm/m] -> Mz : {', '.join(f'{m:.2f}' for m in mz)}",
                f"Couples mx [kNm/m] : {', '.join(f'{m:.2f}' for m in mx)}",
                f"Section : {self.vars['section'].get()} ; fy = {self.vars['fy'].get():.1f} MPa ; E = {self.vars['E_mpa'].get():.1f} MPa ; z_g = {self.vars['zg_mm'].get():.1f} mm",
                "",
                "Conventions d'axes cohérentes avec le dessin :",
                "- y = axe fort, horizontal sur la figure de section, perpendiculaire à l'âme",
                "- z = axe faible, vertical sur la figure de section, perpendiculaire aux semelles",
                "- ux = blocage longitudinal disponible ; sans charge axiale Nx, il n'influence pas les efforts actuels",
                "",
                "Propriétés du profil",
            ]
            for key in ["h", "b", "tw", "tf", "r", "A", "Av", "Iy", "Wel", "Wpl", "Iz", "It", "Iw"]:
                txt.append(f"- {key:<4} = {sec[key]}")

            txt.append("")
            txt.append(
                f"Max axe fort : Vz={self.major.max_abs_v:.2f} kN ; My={self.major.max_abs_m:.2f} kNm ; uz={self.major.max_abs_defl_mm:.2f} mm"
            )
            txt.append(
                f"Max axe faible : Vy={self.minor.max_abs_v:.2f} kN ; Mz={self.minor.max_abs_m:.2f} kNm ; uy={self.minor.max_abs_defl_mm:.2f} mm"
            )
            txt.append(
                f"Max torsion : Tx={self.torsion.max_abs_t:.2f} kNm ; phi={self.torsion.max_abs_phi:.6f} rad"
            )
            txt.append(f"Moment résistant fort : {res['moment_label_y']} = {res['My_Rd_kNm']:.2f} kNm")
            txt.append(f"Moment résistant faible : {res['moment_label_z']} = {res['Mz_Rd_kNm']:.2f} kNm")
            txt.append(f"Courbe LT utilisée : {self.ltb['curve']['curve_name']} (alphaLT = {self.ltb['curve']['alpha_lt']:.2f})")
            txt.append(f"Effort normal Ned par travée [kN] : {', '.join(f'{n:.2f}' for n in self.calc.n_ed_kN_per_span)}")

            if eff["is_effective"]:
                txt.extend(
                    [
                        "",
                        "Section effective classe 4 (axe fort)",
                        f"- Aeff = {eff['Aeff_mm2']:.1f} mm2",
                        f"- Ieff,y = {eff['Ieff_y_mm4']:.1f} mm4",
                        f"- Weff,top = {eff['Weff_top_mm3']:.1f} mm3",
                        f"- rho semelle = {eff['rho_flange']:.3f}",
                        f"- rho âme = {eff['rho_web']:.3f}",
                    ]
                )

            txt.append("")
            txt.append("Flèches par travée - axe fort")
            for d in self.span_deflection_checks_major:
                txt.append(f"- Travée {d['span']} : wmax={d['wmax_mm']:.2f} mm ; wlim={d['wlim_mm']:.2f} mm ; taux={d['ratio']:.3f}")
            txt.append("")
            txt.append("Flèches par travée - axe faible")
            for d in self.span_deflection_checks_minor:
                txt.append(f"- Travée {d['span']} : wmax={d['wmax_mm']:.2f} mm ; wlim={d['wlim_mm']:.2f} mm ; taux={d['ratio']:.3f}")

            self.input_detail_text.delete("1.0", "end")
            self.input_detail_text.insert("1.0", "\n".join(txt))

            for child in self.summary_container.winfo_children():
                child.destroy()

            for chk in self.checks_data:
                frame = ttk.Frame(self.summary_container, padding=8)
                frame.pack(fill="x", pady=3)

                dot = tk.Canvas(frame, width=16, height=16, highlightthickness=0, bg="#f3f4f6")
                dot.pack(side="left", padx=(0, 8))
                dot.create_oval(2, 2, 14, 14, fill="#16a34a" if chk.ok else "#dc2626", outline="")

                tframe = ttk.Frame(frame)
                tframe.pack(side="left", fill="x", expand=True)
                ttk.Label(tframe, text=chk.name).pack(anchor="w")
                ttk.Label(tframe, text=chk.detail).pack(anchor="w")
                ttk.Label(tframe, text=f"Taux = {chk.ratio:.3f}", style="Good.TLabel" if chk.ok else "Bad.TLabel").pack(anchor="e")

            self._on_summary_configure()
            self._draw_beam_input(spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports)
            self._draw_scheme_section_2d()

        def _refresh_input_beam_only(self):
            try:
                spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports = self.gather_inputs()
                self._draw_beam_input(spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports)
                self._draw_scheme_section_2d()
            except Exception:
                pass

        def _draw_beam_input(self, spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha, ned, supports):
            ax = self.ax_beam_input
            ax.clear()
            ax.set_title("Poutre en cours de définition - vue 3D rotative", pad=10)

            

            sec = SECTION_CATALOG[self.vars["section"].get()]
            total_L = max(sum(spans), 1.0)
            load_scale = float(self.scheme_load_scale_var.get())
            support_scale = float(self.scheme_support_scale_var.get())

            name_up = self.vars["section"].get().upper().strip()
            is_ch_beam = any(name_up.startswith(p) for p in CHANNEL_SECTION_PREFIXES)
            if not is_ch_beam and name_up.startswith("C") and len(name_up) > 1 and (name_up[1:2].isdigit() or name_up[1:2] in (" ", "-", "/")):
                is_ch_beam = True

            h_m = sec["h"] / 1000.0
            b_m = sec["b"] / 1000.0
            tw_m = sec["tw"] / 1000.0
            tf_m = sec["tf"] / 1000.0

            yL, yR = -b_m / 2.0, b_m / 2.0
            ywl, ywr = -tw_m / 2.0, tw_m / 2.0
            zT, zB = h_m / 2.0, -h_m / 2.0
            ztf, zbf = zT - tf_m, zB + tf_m

            if is_ch_beam:
                yL, yR = 0.0, b_m
                ywl, ywr = 0.0, tw_m

            base = max(total_L, 1.0)

            arrow_h = max(0.030 * base * load_scale, 0.14)
            arrow_y = max(0.030 * base * load_scale, 0.14)
            loop_r = max(0.016 * base * load_scale, 0.08)
            support_h = max(0.018 * base * support_scale, 0.10)
            support_w = max(0.012 * base * support_scale, 0.06)
            label_gap = max(0.015 * base, 0.10)

            x_left = -0.05 * total_L
            x_right = 1.05 * total_L
            x_span = x_right - x_left

            y_half = max(1.4 * b_m, arrow_y * 1.05, loop_r * 1.5, 0.14)
            z_top = zT + max(arrow_h * 1.05, loop_r * 1.1, 0.10)
            z_bot = zB - max(support_h + 0.04, label_gap + 0.02, 0.12)
            z_span = z_top - z_bot

            def draw_segment(x1, y1, z1, x2, y2, z2, **kwargs):
                ax.plot([x1, x2], [y1, y2], [z1, z2], **kwargs)

            def draw_outline_at_x(xc, color="#111827", lw=1.2):
                """Dessine le contour de la section à la position x donnée (I ou U)."""
                if is_ch_beam:
                    # U/C : âme à y=0..tw, semelles de 0 à b
                    pts = [
                        (xc, 0.0, zT), (xc, b_m, zT), (xc, b_m, ztf),
                        (xc, tw_m, ztf), (xc, tw_m, zbf),
                        (xc, b_m, zbf), (xc, b_m, zB), (xc, 0.0, zB),
                        (xc, 0.0, zT),
                    ]
                else:
                    pts = [
                        (xc, yL, zT), (xc, yR, zT), (xc, yR, ztf), (xc, ywr, ztf),
                        (xc, ywr, zbf), (xc, yR, zbf), (xc, yR, zB), (xc, yL, zB),
                        (xc, yL, zbf), (xc, ywl, zbf), (xc, ywl, ztf), (xc, yL, ztf),
                        (xc, yL, zT),
                    ]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                zs = [p[2] for p in pts]
                ax.plot(xs, ys, zs, color=color, lw=lw)

            def draw_profile_along_length(x0, x1):
                """Dessine les arêtes longitudinales du profil (I ou U)."""
                if is_ch_beam:
                    # Arêtes extérieures
                    for yy in [0.0, b_m]:
                        draw_segment(x0, yy, zT, x1, yy, zT, color="black", lw=2.4)
                        draw_segment(x0, yy, zB, x1, yy, zB, color="black", lw=2.4)
                    # Arêtes intérieures (âme)
                    draw_segment(x0, tw_m, ztf, x1, tw_m, ztf, color="black", lw=0.9)
                    draw_segment(x0, tw_m, zbf, x1, tw_m, zbf, color="black", lw=0.9)
                else:
                    for yy in [yL, yR]:
                        draw_segment(x0, yy, zT, x1, yy, zT, color="black", lw=2.4)
                        draw_segment(x0, yy, zB, x1, yy, zB, color="black", lw=2.4)
                    for yy in [ywl, ywr]:
                        draw_segment(x0, yy, ztf, x1, yy, ztf, color="black", lw=0.9)
                        draw_segment(x0, yy, zbf, x1, yy, zbf, color="black", lw=0.9)
                    draw_segment(x0, 0.0, ztf, x1, 0.0, ztf, color="black", lw=1.0)
                    draw_segment(x0, 0.0, zbf, x1, 0.0, zbf, color="black", lw=1.0)
 
                draw_outline_at_x(x0, color="black", lw=1.1)
                draw_outline_at_x(x1, color="black", lw=1.1)
 
                xnode_tmp = 0.0
                for L in spans[:-1]:
                    xnode_tmp += L
                    draw_outline_at_x(xnode_tmp, color="#6b7280", lw=0.8)

            def draw_vector(origin, vec, color, lw=1.0, ratio=0.18):
                ax.quiver(
                    origin[0], origin[1], origin[2],
                    vec[0], vec[1], vec[2],
                    color=color, linewidth=lw, arrow_length_ratio=ratio
                )

            def draw_loop(center, axis_name, positive, color, radius):
                a = np.linspace(np.radians(35), np.radians(330), 72)
                if not positive:
                    a = a[::-1]

                if axis_name == "x":
                    xs = np.full_like(a, center[0])
                    ys = center[1] + radius * np.cos(a)
                    zs = center[2] + radius * np.sin(a)
                elif axis_name == "y":
                    xs = center[0] + radius * np.cos(a)
                    ys = np.full_like(a, center[1])
                    zs = center[2] + radius * np.sin(a)
                else:
                    xs = center[0] + radius * np.cos(a)
                    ys = center[1] + radius * np.sin(a)
                    zs = np.full_like(a, center[2])

                ax.plot(xs, ys, zs, color=color, lw=1.1)
                draw_vector(
                    (xs[-2], ys[-2], zs[-2]),
                    (xs[-1] - xs[-2], ys[-1] - ys[-2], zs[-1] - zs[-2]),
                    color=color, lw=0.9, ratio=0.75
                )

            def draw_support(xnode, s, _idx):
                ux = s["ux"]; uy = s["uy"]; uz = s["uz"]
                rx = s["rx"]; ry = s["ry"]; rz = s["rz"]
                z_base = zB - support_h
                sw = support_w
                sh = support_h

                # ── Vertical constraint symbol ──────────────────────────
                if uz and ry:
                    # Encastrement: filled 3-D box
                    corners_x = [xnode - sw, xnode + sw, xnode + sw, xnode - sw, xnode - sw]
                    corners_z = [z_base, z_base, z_base + 0.60 * sh, z_base + 0.60 * sh, z_base]
                    # front face
                    ax.plot(corners_x, [0.0] * 5, corners_z, color="#111827", lw=1.3)
                    # back face
                    ax.plot(corners_x, [0.3 * sw] * 5, corners_z, color="#111827", lw=0.7, ls="--")
                    # hatching lines on face
                    for zz in np.linspace(z_base + 0.12 * sh, z_base + 0.52 * sh, 4):
                        ax.plot([xnode - sw, xnode + sw], [0.0, 0.0], [zz, zz], color="#6b7280", lw=0.6)
                    # ground plate
                    ax.plot(
                        [xnode - 1.2 * sw, xnode + 1.2 * sw],
                        [0.0, 0.0], [z_base, z_base], color="#111827", lw=2.0
                    )
                    ax.plot([xnode, xnode], [0.0, 0.0], [z_base + 0.60 * sh, zB], color="#6b7280", lw=0.7)

                elif uz:
                    # Pin or Roller — triangle symbol
                    tri_x = [xnode - sw, xnode + sw, xnode, xnode - sw]
                    tri_y = [0.0, 0.0, 0.0, 0.0]
                    tri_z = [z_base, z_base, zB, z_base]
                    ax.plot(tri_x, tri_y, tri_z, color="#111827", lw=1.3)
                    if ux:
                        # Pin: ground plate + hatch
                        ax.plot(
                            [xnode - 1.2 * sw, xnode + 1.2 * sw],
                            [0.0, 0.0], [z_base, z_base], color="#111827", lw=2.0
                        )
                        for xi in np.linspace(xnode - 0.9 * sw, xnode + 0.9 * sw, 5):
                            ax.plot([xi, xi - 0.15 * sw], [0.0, 0.0],
                                    [z_base, z_base - 0.20 * sh], color="#6b7280", lw=0.7)
                    else:
                        # Roller: small sphere below triangle tip
                        r_rol = 0.28 * sw
                        zc = z_base - r_rol * 0.8
                        theta = np.linspace(0, 2 * np.pi, 32)
                        ax.plot(xnode + r_rol * np.cos(theta),
                                np.zeros_like(theta), zc + r_rol * np.sin(theta),
                                color="#111827", lw=0.9)
                        # ground plate
                        ax.plot([xnode - 1.1 * sw, xnode + 1.1 * sw],
                                [0.0, 0.0], [zc - r_rol, zc - r_rol], color="#111827", lw=1.8)
                    ax.plot([xnode, xnode], [0.0, 0.0], [z_base, zB], color="#6b7280", lw=0.7)

                else:
                    # Free in z: open diamond marker
                    dm = 0.5 * sw
                    dia_x = [xnode, xnode + dm, xnode, xnode - dm, xnode]
                    dia_y = [0.0, 0.0, 0.0, 0.0, 0.0]
                    dia_z = [z_base + dm, z_base, z_base - dm, z_base, z_base + dm]
                    ax.plot(dia_x, dia_y, dia_z, color="#ef4444", lw=1.1)
                    ax.plot([xnode, xnode], [0.0, 0.0], [z_base + dm, zB], color="#6b7280", lw=0.7)

                # ── Additional DOF symbols ───────────────────────────────
                z_sym = z_base + 0.30 * sh  # reference height for extras

                # uy — lateral bracket (small bar in y direction)
                if uy:
                    ax.plot([xnode, xnode], [0.0, 0.8 * sw], [z_sym, z_sym],
                            color="#f59e0b", lw=1.4)
                    ax.plot([xnode - 0.3 * sw, xnode + 0.3 * sw],
                            [0.8 * sw, 0.8 * sw], [z_sym, z_sym],
                            color="#f59e0b", lw=1.4)

                # rx — torsion ring (loop around beam x-axis)
                if rx:
                    draw_loop((xnode, 0.0, z_sym + 0.15 * sh), "x", True, "#7c3aed", 0.38 * sw)

                # rz — lateral rotation: small loop around z
                if rz:
                    draw_loop((xnode, 0.0, z_sym - 0.10 * sh), "z", True, "#8c564b", 0.30 * sw)

            draw_profile_along_length(0.0, total_L)

            # xyz repère — upper-left corner of the 3D scene, rotates with view
            xr = x_left + 0.02 * x_span
            yr = 0.0
            zr = z_top - 0.04 * z_span
            ar_x = 0.07 * x_span
            ar_y = 0.26 * y_half
            ar_z = 0.20 * z_span

            draw_vector((xr, yr, zr), (ar_x, 0.0, 0.0), "#d62728", lw=1.5)
            draw_vector((xr, yr, zr), (0.0, ar_y, 0.0), "#9467bd", lw=1.5)
            draw_vector((xr, yr, zr), (0.0, 0.0, ar_z), "#2ca02c", lw=1.5)

            ax.text(xr + ar_x * 1.10, yr, zr, "x", color="#d62728", fontsize=9, fontweight="bold")
            ax.text(xr, yr + ar_y * 1.15, zr, "y", color="#9467bd", fontsize=9, fontweight="bold")
            ax.text(xr, yr, zr + ar_z * 1.10, "z", color="#2ca02c", fontsize=9, fontweight="bold")

            x = 0.0
            for i, (L, qzi, qyi, mxi, myi, mzi, pyi, pyi_a, pzi, pzi_a) in enumerate(
                zip(spans, qz, qy, mx, my, mz, py, py_alpha, pz, pz_alpha), start=1
            ):
                xs = np.linspace(x + 0.12 * L, x + 0.88 * L, 7)

                if abs(qzi) > 1e-12:
                    z0 = zT + arrow_h
                    vec_z = -arrow_h if qzi >= 0 else arrow_h
                    for xa in xs:
                        draw_vector((xa, 0.0, z0), (0.0, 0.0, vec_z), color="#1f77b4", lw=1.0)
                    ax.text(x + 0.5 * L, 0.0, z0 + 0.035, f"qz{i} = {qzi:.1f} kN/m", color="#1f77b4", fontsize=8.5, ha="center")

                if abs(qyi) > 1e-12:
                    y0 = -arrow_y if qyi >= 0 else arrow_y
                    sign = 1.0 if qyi >= 0 else -1.0
                    for xa in xs:
                        draw_vector((xa, y0, 0.0), (0.0, sign * arrow_y, 0.0), color="#ff7f0e", lw=1.0)
                    ytxt = y0 - 0.035 if qyi >= 0 else y0 + 0.035
                    ax.text(x + 0.5 * L, ytxt, 0.0, f"qy{i} = {qyi:.1f} kN/m", color="#ff7f0e", fontsize=8.5, ha="center")

                if abs(mxi) > 1e-12:
                    for xa in np.linspace(x + 0.24 * L, x + 0.76 * L, 4):
                        draw_loop((xa, 0.0, 0.0), "x", mxi >= 0, "#9467bd", loop_r)
                    ax.text(x + 0.5 * L, 0.045, 0.040, f"mx{i} = {mxi:.1f} kNm/m", color="#9467bd", fontsize=8.5, ha="center")

                if abs(myi) > 1e-12:
                    for xa in np.linspace(x + 0.24 * L, x + 0.76 * L, 4):
                        draw_loop((xa, 0.0, 0.0), "y", myi >= 0, "#2ca02c", loop_r)
                    ax.text(x + 0.5 * L, -0.045, 0.040, f"my{i} = {myi:.1f} kNm/m", color="#2ca02c", fontsize=8.5, ha="center")

                if abs(mzi) > 1e-12:
                    for xa in np.linspace(x + 0.24 * L, x + 0.76 * L, 4):
                        draw_loop((xa, 0.0, 0.0), "z", mzi >= 0, "#8c564b", loop_r)
                    ax.text(x + 0.5 * L, 0.045, -0.040, f"mz{i} = {mzi:.1f} kNm/m", color="#8c564b", fontsize=8.5, ha="center")

                # Force ponctuelle Pz (direction z, -> My)
                if abs(pzi) > 1e-12:
                    xa_pz = x + pzi_a * L
                    z0_pz = zT + arrow_h
                    vec_pz = -arrow_h if pzi >= 0 else arrow_h
                    draw_vector((xa_pz, 0.0, z0_pz), (0.0, 0.0, vec_pz * 1.4), color="#0891b2", lw=1.8)
                    ax.text(xa_pz, 0.0, z0_pz + 0.055, f"Pz{i}={pzi:.1f}kN\n@{pzi_a:.2f}L", color="#0891b2", fontsize=8, ha="center")

                # Force ponctuelle Py (direction y, -> Mz)
                if abs(pyi) > 1e-12:
                    xa_py = x + pyi_a * L
                    y0_py = -arrow_y if pyi >= 0 else arrow_y
                    sign_py = 1.0 if pyi >= 0 else -1.0
                    draw_vector((xa_py, y0_py, 0.0), (0.0, sign_py * arrow_y * 1.4, 0.0), color="#dc2626", lw=1.8)
                    ytxt_py = y0_py - 0.055 if pyi >= 0 else y0_py + 0.055
                    ax.text(xa_py, ytxt_py, 0.0, f"Py{i}={pyi:.1f}kN\n@{pyi_a:.2f}L", color="#dc2626", fontsize=8, ha="center")

                ax.text(x + 0.5 * L, 0.0, z_bot + 0.04 * z_span, f"L{i} = {L:.2f} m",
                        ha="center", va="bottom", fontsize=8.5, color="#374151")

                if i <= len(spans) - 1:
                    ax.plot(
                        [x + L, x + L],
                        [0, 0],
                        [zB - 0.010, zT + 0.010],
                        color="#9ca3af", ls="--", lw=0.7
                    )
                 # Force axiale Ned (direction x)
                ned_i = ned[i - 1] if (i - 1) < len(ned) else 0.0
                if abs(ned_i) > 1e-12:
                    xa_ned = x + 0.5 * L
                    # + traction → flèche dans le sens +x ; - compression → sens -x
                    vec_x = 0.12 * total_L * (1.0 if ned_i > 0 else -1.0) * load_scale
                    draw_vector((xa_ned - vec_x / 2, 0.0, 0.0), (vec_x, 0.0, 0.0), color="#b91c1c", lw=2.0)
                    ax.text(xa_ned, 0.0, zB - 0.06 * z_span,
                            f"N{i}={ned_i:.1f}kN",
                            color="#b91c1c", fontsize=8, ha="center", va="top")
                x += L

            xnode = 0.0
            for i, s in enumerate(supports):
                draw_support(xnode, s, i)
                if i < len(spans):
                    xnode += spans[i]

            ax.set_xlim(x_left, x_right)
            ax.set_ylim(-y_half, y_half)
            ax.set_zlim(z_bot, z_top)

            # Aspect aplati mais moins extrême pour que la poutre remplisse mieux l'espace
            ax.set_box_aspect((x_span, 0.10 * x_span, 0.13 * x_span))
            ax.view_init(elev=self.beam_view_elev, azim=self.beam_view_azim)
            ax.set_proj_type("persp", focal_length=9.0)

            ax.grid(False)
            ax.set_axis_off()
            self.canvas_beam_input.draw_idle()

        def refresh_mnv_tab(self):
            for ax in [self.axVz, self.axMy, self.axUz, self.axVy, self.axMz, self.axUy]:
                ax.clear()
                for sx in self.major.support_x:
                    ax.axvline(sx, color="#9ca3af", lw=0.8, ls="--")
                ax.grid(True, alpha=0.3)

            x = self.major.x_global
            self.axVz.plot(x, self.major.shear_global_kN, lw=2)
            self.axVz.fill_between(x, 0, self.major.shear_global_kN, alpha=0.15)
            self.axVz.set_ylabel("Vz [kN]")
            self.axVz.set_title("Axe fort y : qz -> Vz / My / uz")

            self.axMy.plot(x, self.major.moment_global_kNm, lw=2)
            self.axMy.fill_between(x, 0, self.major.moment_global_kNm, alpha=0.15)
            self.axMy.set_ylabel("My [kNm]")

            self.axUz.plot(x, self.major.disp_global_mm, lw=2)
            self.axUz.fill_between(x, 0, self.major.disp_global_mm, alpha=0.15)
            self.axUz.set_ylabel("uz [mm]")
            self.axUz.set_xlabel("x [m]")

            x2 = self.minor.x_global
            self.axVy.plot(x2, self.minor.shear_global_kN, lw=2, color="tab:orange")
            self.axVy.fill_between(x2, 0, self.minor.shear_global_kN, alpha=0.15, color="tab:orange")
            self.axVy.set_ylabel("Vy [kN]")
            self.axVy.set_title("Axe faible z : qy -> Vy / Mz / uy")

            self.axMz.plot(x2, self.minor.moment_global_kNm, lw=2, color="tab:orange")
            self.axMz.fill_between(x2, 0, self.minor.moment_global_kNm, alpha=0.15, color="tab:orange")
            self.axMz.set_ylabel("Mz [kNm]")

            self.axUy.plot(x2, self.minor.disp_global_mm, lw=2, color="tab:orange")
            self.axUy.fill_between(x2, 0, self.minor.disp_global_mm, alpha=0.15, color="tab:orange")
            self.axUy.set_ylabel("uy [mm]")
            self.axUy.set_xlabel("x [m]")

            self.mnv_fig.tight_layout(pad=1.3)
            self.mnv_canvas.draw_idle()

        def refresh_ndc_tab(self):
            if not hasattr(self, "calc") or self.calc is None:
                return

            try:
                items = self._build_ndc_items()
                self._draw_ndc_figure(items)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                messagebox.showerror("Erreur rendu NDC", str(exc))

        # ── NDC helpers ────────────────────────────────────────────────────────

        def _draw_ndc_figure(self, items):
            LINE_H = {
                "h1": 0.54,
                "h2": 0.37,
                "h3": 0.30,
                "text": 0.24,
                "eq": 0.60,
                "eq_sm": 0.44,
                "sep": 0.20,
                "blank": 0.16,
                "data": 0.24,
                "result": 0.28,
                "warn": 0.28,
                "mono": 0.22,
            }

            total_h = max(sum(LINE_H.get(k, 0.24) for k, _ in items) + 1.2, 6.0)
            DPI = 96
            FIG_W = 10.0
            ML = 0.70
            MR = 0.30
            MT = 0.50

            w_px = int(FIG_W * DPI)
            h_px = int(total_h * DPI)

            self.ndc_fig.set_size_inches(FIG_W, total_h, forward=True)
            self.ndc_fig.clear()
            self.ndc_fig.patch.set_facecolor("white")

            y_in = total_h - MT

            for kind, content in items:
                h = LINE_H.get(kind, 0.24)
                y_c = (y_in - h / 2) / total_h

                if kind == "h1":
                    self.ndc_fig.add_artist(
                        Rectangle(
                            [0.0, (y_in - h) / total_h],
                            1.0,
                            h / total_h,
                            transform=self.ndc_fig.transFigure,
                            facecolor="#dbeafe",
                            edgecolor="none",
                            zorder=0,
                            clip_on=False,
                        )
                    )
                    self.ndc_fig.text(
                        ML / FIG_W,
                        y_c,
                        content,
                        fontsize=13,
                        fontweight="bold",
                        color="#1e3a5f",
                        va="center",
                        ha="left",
                        zorder=1,
                    )

                elif kind == "h2":
                    self.ndc_fig.text(
                        ML / FIG_W,
                        y_c,
                        content,
                        fontsize=11,
                        fontweight="bold",
                        color="#374151",
                        va="center",
                        ha="left",
                    )

                elif kind == "sep":
                    self.ndc_fig.add_artist(
                        Line2D(
                            [ML / FIG_W, (FIG_W - MR) / FIG_W],
                            [y_c, y_c],
                            transform=self.ndc_fig.transFigure,
                            color="#9ca3af",
                            linewidth=0.8,
                            clip_on=False,
                        )
                    )

                elif kind in ("eq", "eq_sm"):
                    fs = 13 if kind == "eq" else 11
                    try:
                        self.ndc_fig.text(
                            0.5,
                            y_c,
                            content,
                            fontsize=fs,
                            va="center",
                            ha="center",
                        )
                    except Exception:
                        plain = str(content).replace("$", "").replace("\\", "")
                        self.ndc_fig.text(
                            ML / FIG_W,
                            y_c,
                            plain,
                            fontsize=fs - 1,
                            va="center",
                            ha="left",
                            color="#374151",
                        )

                elif kind == "mono":
                    self.ndc_fig.text(
                        ML / FIG_W,
                        y_c,
                        content,
                        fontsize=9.5,
                        va="center",
                        ha="left",
                        color="#374151",
                        fontfamily="monospace",
                    )

                elif kind in ("result", "warn"):
                    col = "#1d7a2f" if kind == "result" else "#b42318"
                    if content:
                        self.ndc_fig.text(
                            ML / FIG_W,
                            y_c,
                            content,
                            fontsize=10.5,
                            va="center",
                            ha="left",
                            color=col,
                            fontweight="bold",
                        )

                elif content:
                    mono = kind == "data"
                    self.ndc_fig.text(
                        ML / FIG_W,
                        y_c,
                        content,
                        fontsize=10,
                        va="center",
                        ha="left",
                        color="#374151",
                        fontfamily=("monospace" if mono else "sans-serif"),
                    )

                y_in -= h

            self._ndc_mpl_canvas.draw()

            # On redimensionne le vrai widget Matplotlib
            self._ndc_mpl_widget.configure(width=w_px, height=h_px)
            self._ndc_mpl_widget.update_idletasks()
            self._ndc_inner_frame.update_idletasks()

            # Très important : on ne force plus la hauteur du window item
            bbox = self._ndc_tk_canvas.bbox("all")
            if bbox is not None:
                self._ndc_tk_canvas.configure(scrollregion=bbox)

        def _build_ndc_items(self):
            """
            NDC items with LaTeX compatible with ALL matplotlib versions.
            Avoids: \\tfrac, \\begin{bmatrix}, \\text{}, {,} decimal separator.
            Uses only: \\frac, \\dfrac, \\sqrt, \\left, \\right, Greek, \\bar, \\mathrm, ^, _
            """
            A = []
            add = A.append
 
            calc = self.calc
            sec = calc.sec
            cls = calc.classify_section()
            eff = calc.effective_section_properties()
            res = calc.resistances()
            major = self.major
            minor = self.minor
            torsion = self.torsion
            checks = self.checks_data
            ltb = self.ltb
            eps = calc.eps
            fy = calc.fy
            E = calc.e_mpa
            is_ch = cls.get("is_channel", False)
            wz = calc.wel_z_mm3()
            wt = calc.torsional_modulus_sv_approx_mm3()
 
            def eq(s):  add(("eq", s))
            def eqs(s): add(("eq_sm", s))
            def txt(s): add(("text", s))
            def dat(s): add(("data", s))
            def blank(): add(("blank", ""))
            def h1(s):  add(("h1", s))
            def h2(s):  add(("h2", s))
 
            # ── EN-TÊTE ───────────────────────────────────────────────
            h1("NOTE DE CALCUL EC3 — POUTRE BI-AXIALE + TORSION")
            txt(f"Profil : {calc.section_name}    Type : {'U/C' if is_ch else 'I/H'}")
            txt(f"fy = {fy:.1f} MPa    E = {E:.0f} MPa    G = {G_MPA:.0f} MPa    "
                f"γM0 = {GAMMA_M0:.2f}    γM1 = {GAMMA_M1:.2f}")
            txt(f"Travées : {len(calc.lengths_m)}   Portées : "
                f"{', '.join(f'{L:.2f} m' for L in calc.lengths_m)}")
            txt(f"Ned par travée [kN] : "
                f"{', '.join(f'{n:.2f}' for n in calc.n_ed_kN_per_span)}")
            blank()
 
            # ── 1) PROPRIÉTÉS ─────────────────────────────────────────
            h1("1) PROPRIÉTÉS GÉOMÉTRIQUES DU PROFIL")
            dat(f"  h = {sec['h']:.1f}    b = {sec['b']:.1f}    "
                f"tw = {sec['tw']:.1f}    tf = {sec['tf']:.1f}    r = {sec['r']:.1f} mm")
            dat(f"  A = {sec['A']:.0f} mm²    Av = {sec['Av']:.0f} mm²")
            dat(f"  Iy = {sec['Iy']:.4e} mm⁴    Iz = {sec['Iz']:.4e} mm⁴")
            dat(f"  Wel,y = {sec['Wel']:.0f}    Wpl,y = {sec['Wpl']:.0f}    "
                f"Wel,z = {wz:.0f} mm³")
            dat(f"  It = {sec['It']:.4e} mm⁴    Iw = {sec['Iw']:.4e} mm⁶")
            blank()
 
            # ── 2) CLASSIFICATION ─────────────────────────────────────
            h1("2) CLASSIFICATION (EN 1993-1-1 §5.5)")
            eq(r"$\varepsilon = \sqrt{\dfrac{235}{f_y}} = \sqrt{\dfrac{235}{"
               + f"{fy:.1f}" + r"}} = " + f"{eps:.4f}$")
            blank()
 
            h2("  Semelle :")
            if is_ch:
                txt(f"    c = b - tw - r = {sec['b']:.1f} - {sec['tw']:.1f}"
                    f" - {sec['r']:.1f} = {cls['c_flange']:.2f} mm")
            else:
                txt(f"    c = b/2 - tw/2 - r = {cls['c_flange']:.2f} mm")
            eqs(r"$\dfrac{c}{t_f} = " + f"{cls['ratio_flange']:.3f}$")
            txt(f"    Cl.1 <= 9e = {9*eps:.3f}  |  Cl.2 <= 10e = {10*eps:.3f}"
                f"  |  Cl.3 <= 14e = {14*eps:.3f}")
            add(("result" if cls["class_flange"] <= 2 else "warn",
                 f"    -> Classe semelle = {cls['class_flange']}"))
            blank()
 
            h2("  Âme :")
            txt(f"    c = {cls['c_web']:.2f} mm")
            eqs(r"$\dfrac{c}{t_w} = " + f"{cls['ratio_web']:.3f}$")
            txt(f"    Cl.1 <= 72e = {72*eps:.3f}  |  Cl.2 <= 83e = {83*eps:.3f}"
                f"  |  Cl.3 <= 124e = {124*eps:.3f}")
            add(("result" if cls["class_web"] <= 2 else "warn",
                 f"    -> Classe ame = {cls['class_web']}"))
            blank()
            add(("result" if cls["class_section"] <= 2 else "warn",
                 f"  => CLASSE = max({cls['class_flange']}, {cls['class_web']})"
                 f" = {cls['class_section']}"))
            blank()
 
            if eff["is_effective"]:
                h2("  Section efficace - Classe 4 (EN 1993-1-5 §4.4)")
                eq(r"$\bar{\lambda}_p = \dfrac{c/t}{28.4 \cdot \varepsilon"
                   r" \cdot \sqrt{k_\sigma}}$")
                eq(r"$\rho = \dfrac{\bar{\lambda}_p - 0.188}"
                   r"{\bar{\lambda}_p^2}$")
                dat(f"    rho_semelle = {eff['rho_flange']:.4f}    "
                    f"rho_ame = {eff['rho_web']:.4f}")
                dat(f"    Aeff = {eff['Aeff_mm2']:.1f} mm²    "
                    f"Weff,top = {eff['Weff_top_mm3']:.1f} mm³")
                blank()
 
            # ── 3) RÉSISTANCES ────────────────────────────────────────
            h1("3) RÉSISTANCES DE SECTION (EN 1993-1-1 §6.2)")
 
            # 3a) Effort normal
            h2("  3a) Effort normal (§6.2.4) :")
            eq(r"$N_{pl,Rd} = \dfrac{A \cdot f_y}{\gamma_{M0}} = \dfrac{"
               + f"{sec['A']:.0f}" + r" \times " + f"{fy:.1f}" + r"}{"
               + f"{GAMMA_M0}" + r"} = " + f"{res['Npl_Rd_kN']:.2f}"
               + r"\ \mathrm{kN}$")
            if res["effective_axial"]["is_effective"]:
                eq(r"$N_{c,Rd} = \dfrac{A_{eff} \cdot f_y}{\gamma_{M0}} = "
                   + f"{res['Nc_Rd_kN']:.2f}" + r"\ \mathrm{kN}$")
            eq(r"$\dfrac{N_{Ed}}{N_{Rd}} \leq 1.0$")
            dat(f"    Ned,env = {calc.n_ed_kN_envelope:.2f} kN  ->  "
                f"taux = {abs(calc.n_ed_kN_envelope)/max(res['Nc_Rd_kN'],1e-9):.4f}")
            blank()
 
            # 3b) Flexion My
            if cls["class_section"] <= 2:
                W_tex = r"W_{pl,y}"; W_val = sec["Wpl"]
                M_tex = r"M_{pl,y,Rd}"
            elif cls["class_section"] == 3:
                W_tex = r"W_{el,y}"; W_val = sec["Wel"]
                M_tex = r"M_{el,y,Rd}"
            else:
                W_tex = r"W_{eff,y}"; W_val = eff["Weff_top_mm3"]
                M_tex = r"M_{eff,y,Rd}"
 
            h2("  3b) Flexion axe fort My (§6.2.5) :")
            eq(r"$" + M_tex + r" = \dfrac{" + W_tex
               + r" \cdot f_y}{\gamma_{M0}} = \dfrac{"
               + f"{W_val:.0f}" + r" \times " + f"{fy:.1f}" + r"}{"
               + f"{GAMMA_M0}" + r"} = " + f"{res['My_Rd_kNm']:.2f}"
               + r"\ \mathrm{kNm}$")
            blank()
 
            # 3c) Flexion Mz
            h2("  3c) Flexion axe faible Mz (§6.2.5) :")
            eq(r"$M_{el,z,Rd} = \dfrac{W_{el,z} \cdot f_y}{\gamma_{M0}}"
               + r" = \dfrac{" + f"{wz:.0f}" + r" \times " + f"{fy:.1f}"
               + r"}{" + f"{GAMMA_M0}" + r"} = "
               + f"{res['Mz_Rd_kNm']:.2f}" + r"\ \mathrm{kNm}$")
            blank()
 
            # 3d) Cisaillement Vz
            h2("  3d) Cisaillement Vz (§6.2.6) :")
            eq(r"$V_{z,Rd} = \dfrac{A_v \cdot f_y}{\sqrt{3} \cdot \gamma_{M0}}"
               + r" = \dfrac{" + f"{sec['Av']:.0f}" + r" \times " + f"{fy:.1f}"
               + r"}{\sqrt{3} \times " + f"{GAMMA_M0}" + r"} = "
               + f"{res['Vz_Rd_kN']:.2f}" + r"\ \mathrm{kN}$")
            eq(r"$\dfrac{V_{z,Ed}}{V_{z,Rd}} = \dfrac{"
               + f"{major.max_abs_v:.2f}" + r"}{" + f"{res['Vz_Rd_kN']:.2f}"
               + r"} = " + f"{major.max_abs_v/max(res['Vz_Rd_kN'],1e-9):.4f}"
               + r" \leq 1.0$")
            blank()
 
            # 3e) Cisaillement Vy
            avy = calc.avy_mm2_approx()
            h2("  3e) Cisaillement Vy (§6.2.6, approche) :")
            eq(r"$A_{v,y} \approx 2 \cdot b \cdot t_f = 2 \times "
               + f"{sec['b']:.1f}" + r" \times " + f"{sec['tf']:.1f}"
               + r" = " + f"{avy:.0f}" + r"\ \mathrm{mm}^2$")
            eq(r"$V_{y,Rd} = \dfrac{A_{v,y} \cdot f_y}{\sqrt{3}"
               + r" \cdot \gamma_{M0}} = " + f"{res['Vy_Rd_kN_approx']:.2f}"
               + r"\ \mathrm{kN}$")
            blank()
 
            # 3f) Torsion SV
            h2("  3f) Torsion Saint-Venant (§6.2.7, approche) :")
            eq(r"$\tau_{t,Ed} = \dfrac{T_{Ed} \cdot t}{I_t}$")
            eq(r"$T_{Rd} \approx \dfrac{W_t \cdot f_y}{\sqrt{3}"
               + r" \cdot \gamma_{M0}} = \dfrac{" + f"{wt:.0f}"
               + r" \times " + f"{fy:.1f}" + r"}{\sqrt{3} \times "
               + f"{GAMMA_M0}" + r"} = " + f"{res['T_Rd_kNm_approx']:.2f}"
               + r"\ \mathrm{kNm}$")
            eq(r"$\dfrac{T_{Ed}}{T_{Rd}} = \dfrac{"
               + f"{torsion.max_abs_t:.3f}" + r"}{"
               + f"{res['T_Rd_kNm_approx']:.2f}" + r"} = "
               + f"{torsion.max_abs_t/max(res['T_Rd_kNm_approx'],1e-9):.4f}"
               + r" \leq 1.0$")
            blank()
 
            # ── 4) ANALYSE FEM ────────────────────────────────────────
            h1("4) ANALYSE FEM — BERNOULLI-EULER")
            txt("  Matrice de rigidite (1 element / travee) :")
            add(("mono", "    ke = EI/L^3 x [ 12    6L   -12    6L  ]"))
            add(("mono", "                   [  6L  4L^2  -6L   2L^2 ]"))
            add(("mono", "                   [-12   -6L    12   -6L  ]"))
            add(("mono", "                   [  6L  2L^2  -6L   4L^2 ]"))
            blank()
            txt("  Vecteur charge repartie :")
            eqs(r"$f_{e,q} = [-qL/2,\; -qL^2/12,\; -qL/2,\; +qL^2/12]^T$")
            blank()
            txt("  Force ponctuelle P a position aL (b = (1-a)L) :")
            eqs(r"$f_{e,P} = [-Pb^2(3a+b)/L^3,\; -Pab^2/L^2,"
                r"\; -Pa^2(3b+a)/L^3,\; +Pa^2b/L^2]^T$")
            blank()
 
            h2("  Resultats axe fort :")
            dat(f"    EIy = {E*sec['Iy']:.4e} N.mm²")
            dat(f"    My,max = {major.max_abs_m:.3f} kNm    "
                f"Vz,max = {major.max_abs_v:.3f} kN    "
                f"uz,max = {major.max_abs_defl_mm:.3f} mm")
            h2("  Resultats axe faible :")
            dat(f"    EIz = {E*sec['Iz']:.4e} N.mm²")
            dat(f"    Mz,max = {minor.max_abs_m:.3f} kNm    "
                f"Vy,max = {minor.max_abs_v:.3f} kN    "
                f"uy,max = {minor.max_abs_defl_mm:.3f} mm")
            h2("  Resultats torsion :")
            dat(f"    GIt = {G_MPA*sec['It']:.4e} N.mm²")
            dat(f"    Tx,max = {torsion.max_abs_t:.3f} kNm    "
                f"phi,max = {torsion.max_abs_phi:.6f} rad")
            blank()
 
            # ── 5) CONTRAINTES COMBINÉES ──────────────────────────────
            h1("5) CONTRAINTES COMBINÉES SUR LA SECTION")
            h2("  Contrainte normale totale :")
            eq(r"$\sigma_x(y,z) = \dfrac{N_{Ed}}{A}"
               r" - \dfrac{M_y \cdot z}{I_y}"
               r" + \dfrac{M_z \cdot y}{I_z}$")
            blank()
            h2("  Contrainte de cisaillement totale :")
            eq(r"$\tau_{tot} = \tau_{V_z} + \tau_{V_y} + \tau_{T_x}$")
            txt("  avec :")
            eqs(r"$\tau_{V_z}(z) \approx \dfrac{V_z}{A_v}"
                r"\left(1 - \left(\dfrac{2z}{h_w}\right)^2\right)$")
            eqs(r"$\tau_{T_x} = \dfrac{T_x \cdot t}{I_t}$")
            blank()
            h2("  Critere de Von Mises (§6.2.1) :")
            eq(r"$\sigma_{VM} = \sqrt{\sigma_x^2 + 3\,\tau^2}"
               r" \leq \dfrac{f_y}{\gamma_{M0}}$")
            blank()
 
            # Calcul numérique
            sigma_max = 0.0
            tau_max_val = 0.0
            vm_max = 0.0
            sec_A = sec["A"]
            for pt_name in ["TL", "TR", "BL", "BR", "WM"]:
                if pt_name == "TL":
                    y = -sec["b"]/2 if not is_ch else 0
                    z = sec["h"]/2 - sec["tf"]/2
                elif pt_name == "TR":
                    y = sec["b"]/2 if not is_ch else sec["b"]
                    z = sec["h"]/2 - sec["tf"]/2
                elif pt_name == "BL":
                    y = -sec["b"]/2 if not is_ch else 0
                    z = -sec["h"]/2 + sec["tf"]/2
                elif pt_name == "BR":
                    y = sec["b"]/2 if not is_ch else sec["b"]
                    z = -sec["h"]/2 + sec["tf"]/2
                else:
                    y, z = 0.0, 0.0
 
                sn = calc.n_ed_kN_envelope * 1e3 / sec_A
                smy = -major.max_abs_m * 1e6 * z / max(sec["Iy"], 1e-9)
                smz = minor.max_abs_m * 1e6 * y / max(sec["Iz"], 1e-9)
                s_tot = sn + smy + smz
                sigma_max = max(sigma_max, abs(s_tot))
 
                if pt_name == "WM":
                    t_vz = abs(major.max_abs_v * 1e3) / max(sec["Av"], 1e-9)
                    t_tx = (abs(torsion.max_abs_t * 1e6) * sec["tw"]
                            / max(sec["It"], 1e-9))
                    tau_max_val = max(tau_max_val, t_vz + t_tx)
 
                vm = math.sqrt(s_tot**2 + 3 * tau_max_val**2)
                vm_max = max(vm_max, vm)
 
            srd = fy / GAMMA_M0
            dat(f"    sigma_max = {sigma_max:.1f} MPa    "
                f"tau_max = {tau_max_val:.1f} MPa")
            dat(f"    sigma_VM,max = {vm_max:.1f} MPa    "
                f"fy/gM0 = {srd:.1f} MPa")
            add(("result" if vm_max <= srd else "warn",
                 f"    {'OK' if vm_max <= srd else 'NOK'}  "
                 f"sigma_VM / (fy/gM0) = {vm_max/srd:.4f}"))
            blank()
 
            # ── 6) DÉVERSEMENT ────────────────────────────────────────
            h1("6) DÉVERSEMENT (EN 1993-1-1 §6.3.2 + SN003)")
            curve = ltb["curve"]
            txt(f"  h/b = {curve['h_over_b']:.3f}  ->  Courbe "
                f"'{curve['curve_name']}'    aLT = {curve['alpha_lt']:.2f}")
            blank()
            txt("  Moment critique Mcr (SN003, bi-symetrique) :")
            eq(r"$M_{cr} = C_1\dfrac{\pi^2 EI_z}{(k_z L)^2}"
               r"\left[\sqrt{\left(\dfrac{k_z}{k_w}\right)^{2}"
               r"\dfrac{I_w}{I_z}+\dfrac{(k_z L)^2 G I_t}"
               r"{\pi^2 EI_z}+(C_2 z_g)^2}"
               r"\;-C_2 z_g\right]$")
            blank()
            txt("  Reduction au deversement :")
            eqs(r"$\bar{\lambda}_{LT}=\sqrt{\dfrac{W \cdot f_y}{M_{cr}}}$")
            eqs(r"$\Phi_{LT}=\dfrac{1}{2}\left[1+\alpha_{LT}"
                r"(\bar{\lambda}_{LT}-0.2)"
                r"+\bar{\lambda}_{LT}^2\right]$")
            eqs(r"$\chi_{LT}=\dfrac{1}{\Phi_{LT}"
                r"+\sqrt{\Phi_{LT}^2-\bar{\lambda}_{LT}^2}}"
                r" \leq 1.0$")
            eq(r"$M_{b,Rd}=\dfrac{\chi_{LT} \cdot W \cdot f_y}{\gamma_{M1}}$")
            blank()
 
            for d in ltb["spans"]:
                if cls["class_section"] <= 2:
                    W_u = sec["Wpl"]; W_lt = "Wpl,y"
                elif cls["class_section"] == 3:
                    W_u = sec["Wel"]; W_lt = "Wel,y"
                else:
                    W_u = eff["Weff_top_mm3"]; W_lt = "Weff,top"
 
                h2(f"  Travee {d['span']} (L = {d['L_m']:.2f} m)"
                   f" - {d['load_case']} :")
                dat(f"    C1 = {d['C1']:.3f}   C2 = {d['C2']:.3f}"
                    f"   zg = {d['zg_mm']:.1f} mm")
                dat(f"    Mcr = {d['Mcr_kNm']:.3f} kNm")
 
                L_mm = d['L_m'] * 1000.0
                t1 = ((curve['kz']/curve['kw'])**2
                      * sec['Iw'] / max(sec['Iz'], 1e-9))
                t2 = ((curve['kz'] * L_mm)**2 * G_MPA * sec['It']
                      / (math.pi**2 * E * max(sec['Iz'], 1e-9)))
                t3 = (d['C2'] * d['zg_mm'])**2
                dat(f"    Termes sqrt : Iw/Iz = {t1:.4f}  |  "
                    f"GIt term = {t2:.4f}  |  (C2.zg)^2 = {t3:.4f}")
 
                eqs(r"$\bar{\lambda}_{LT} = " + f"{d['lambda_lt']:.4f}"
                    + r",\quad \Phi_{LT} = " + f"{d['phi_lt']:.4f}"
                    + r",\quad \chi_{LT} = " + f"{d['chi_lt']:.4f}$")
                dat(f"    Mb,Rd = {d['Mb_Rd_kNm']:.3f} kNm")
                k = "result" if d["ok"] else "warn"
                sym = "OK" if d["ok"] else "NOK"
                add((k, f"    {sym}  My,Ed/Mb,Rd = "
                        f"{d['MEd_span_kNm']:.3f}/{d['Mb_Rd_kNm']:.3f}"
                        f" = {d['ratio']:.4f}"))
                blank()
 
            # ── 7) INTERACTIONS ───────────────────────────────────────
            h1("7) INTERACTIONS (EN 1993-1-1 §6.2.8/§6.2.9)")
 
            h2("  7a) Interaction V-M (§6.2.8) :")
            eq(r"$\rho_V = \left(\dfrac{2V_{Ed}}{V_{pl,Rd}}-1\right)^{2}$")
            eq(r"$M_{V,Rd} = W_y\,(1-\rho_V)\,"
               r"\dfrac{f_y}{\gamma_{M0}}$")
            eq(r"$\dfrac{M_{y,Ed}}{M_{V,Rd}} \leq 1.0$")
            blank()
 
            h2("  7b) Interaction N-M (§6.2.9) :")
            txt("    Classe 1-2 :")
            eq(r"$M_{N,Rd} = M_{pl,Rd}\left(1-n^2\right),"
               r"\quad n = \dfrac{N_{Ed}}{N_{pl,Rd}}$")
            txt("    Classe 3 :")
            eq(r"$\dfrac{N_{Ed}}{N_{c,Rd}} + \dfrac{M_{Ed}}{M_{c,Rd}}"
               r" \leq 1.0$")
            txt("    Classe 4 :")
            eq(r"$\dfrac{N_{Ed}}{N_{c,Rd}} + \dfrac{M_{Ed}+N_{Ed}"
               r"\cdot e_N}{M_{eff,Rd}} \leq 1.0$")
            blank()
 
            h2("  7c) Flexion bi-axiale + N (§6.2.1) :")
            eq(r"$\sigma_{max} = \dfrac{N_{Ed}}{A_{eff}}"
               r" + \dfrac{M_{y,Ed}}{W_{el,y}}"
               r" + \dfrac{M_{z,Ed}}{W_{el,z}}"
               r" \leq \dfrac{f_y}{\gamma_{M0}}$")
            blank()
 
            h2("  7d) Von Mises combine (§6.2.1(5)) :")
            eq(r"$\sqrt{\sigma_{x,Ed}^2 + 3\left(\tau_{V,Ed}"
               r" + \tau_{T,Ed}\right)^2}"
               r" \leq \dfrac{f_y}{\gamma_{M0}}$")
            blank()
 
            # Détail par travée
            h2("  Resultats par travee :")
            for sid in self.span_interaction_details:
                i = sid["span"]
                txt(f"    -- Travee {i} : Ned = {sid['Ned']:.2f} kN --")
                mv = sid["mv"]
                dat(f"      V-M : {mv.detail}")
                add(("result" if mv.ok else "warn",
                     f"        taux = {mv.ratio:.4f}"))
                mny = sid["mn_y"]
                dat(f"      N-My : {mny.detail}")
                add(("result" if mny.ok else "warn",
                     f"        taux = {mny.ratio:.4f}"))
                mnz = sid["mn_z"]
                dat(f"      N-Mz : {mnz.detail}")
                add(("result" if mnz.ok else "warn",
                     f"        taux = {mnz.ratio:.4f}"))
            blank()
 
            # ── 8) VÉRIFICATIONS ELU ──────────────────────────────────
            h1("8) VERIFICATIONS ELU — RESUME")
            for chk in checks:
                k = "result" if chk.ok else "warn"
                sym = "OK" if chk.ok else "NOK"
                add((k, f"  {sym}  {chk.name:<46}  "
                        f"taux = {chk.ratio:.4f}"))
                txt(f"       {chk.detail}")
            blank()
 
            # ── 9) ELS — DÉFORMATIONS ─────────────────────────────────
            h1("9) ELS — DEFORMATIONS (L/300)")
            eq(r"$w_{max} \leq w_{lim} = \dfrac{L}{300}$")
            blank()
 
            h2("  Axe fort (uz) :")
            for d in self.span_deflection_checks_major:
                k = "result" if d["ok"] else "warn"
                sym = "OK" if d["ok"] else "NOK"
                eqs(r"$w_{max} = " + f"{d['wmax_mm']:.3f}"
                    + r"\ \mathrm{mm} \leq \dfrac{"
                    + f"{d['L_m']*1000:.0f}" + r"}{300} = "
                    + f"{d['wlim_mm']:.3f}" + r"\ \mathrm{mm}$")
                add((k, f"    {sym}  Travee {d['span']}  "
                        f"taux = {d['ratio']:.4f}"))
            blank()
 
            h2("  Axe faible (uy) :")
            for d in self.span_deflection_checks_minor:
                k = "result" if d["ok"] else "warn"
                sym = "OK" if d["ok"] else "NOK"
                eqs(r"$w_{max} = " + f"{d['wmax_mm']:.3f}"
                    + r"\ \mathrm{mm} \leq \dfrac{"
                    + f"{d['L_m']*1000:.0f}" + r"}{300} = "
                    + f"{d['wlim_mm']:.3f}" + r"\ \mathrm{mm}$")
                add((k, f"    {sym}  Travee {d['span']}  "
                        f"taux = {d['ratio']:.4f}"))
            blank()
 
            # ── 10) SYNTHÈSE ──────────────────────────────────────────
            h1("10) SYNTHESE")
            all_ok = all(c.ok for c in checks) if checks else True
            add(("result" if all_ok else "warn",
                 "  OK  TOUTES LES VERIFICATIONS PASSEES" if all_ok
                 else "  NOK  AU MOINS UNE VERIFICATION NON SATISFAITE"))
            if checks:
                worst = max(checks, key=lambda c: c.ratio)
                txt(f"  Taux le plus defavorable : {worst.name}"
                    f"  ->  {worst.ratio:.4f}")
            blank()
 
            # ── 11) HYPOTHÈSES ────────────────────────────────────────
            h1("11) HYPOTHESES ET LIMITES")
            for s in [
                "Analyse elastique 1er ordre (pas d'effets P-delta).",
                "Poutre de Bernoulli-Euler (cisaillement transversal neglige).",
                "1 element FEM / travee (exact pour charge uniforme).",
                "Mcr pour sections bi-symetriques (zj = 0).",
                "Mz verifie avec Wel,z (elastique, conservatif cl. 1/2).",
                "Av,y = 2.b.tf (approche, conservatif).",
                "Torsion = Saint-Venant GIt uniquement (sans gauchissement).",
                "Von Mises approche aux points caracteristiques.",
                "gM0 = gM1 = 1.0 (a adapter selon NDP).",
            ]:
                txt(f"  - {s}")
            if is_ch:
                txt("  - Profile U/C : zj != 0 non pris en compte.")
            blank()
 
            return A



        def _chi_curve(self, lambda_vals: np.ndarray, alpha: float) -> np.ndarray:
            phi = 0.5 * (1.0 + alpha * (lambda_vals - 0.2) + lambda_vals ** 2)
            chi = 1.0 / (phi + np.sqrt(np.maximum(phi ** 2 - lambda_vals ** 2, 1e-12)))
            return np.minimum(1.0, chi)

        def refresh_deversement_tab(self):
            overall = self.ltb["overall"]
            curve = self.ltb["curve"]
            txt = []
            txt.append("DEVERSEMENT - SYNTHESE")
            txt.append("")
            txt.append(self.ltb["note"])
            txt.append("")
            txt.append(f"Courbe LT retenue : {curve['curve_name']}")
            txt.append(f"alpha_LT = {curve['alpha_lt']:.2f}")
            txt.append(f"h/b = {curve['h_over_b']:.3f}")
            txt.append(f"z_g = {self.calc.load_height_mm:.1f} mm")
            txt.append("")
            txt.append(f"Travée critique : {overall['span']}")
            txt.append(f"My,Ed = {overall['MEd_span_kNm']:.2f} kNm")
            txt.append(f"Mcr = {overall['Mcr_kNm']:.2f} kNm")
            txt.append(f"Cas de charge = {overall['load_case']}")
            txt.append(f"C1 = {overall['C1']:.3f} ; C2 = {overall['C2']:.3f} ; C3 = {overall['C3']:.3f}")
            txt.append(f"Source coeffs = {overall['coeff_source']}")
            txt.append(f"lambda_LT = {overall['lambda_lt']:.3f}")
            txt.append(f"phi_LT = {overall['phi_lt']:.3f}")
            txt.append(f"chi_LT = {overall['chi_lt']:.3f}")
            txt.append(f"Mb,Rd = {overall['Mb_Rd_kNm']:.2f} kNm")
            txt.append(f"Taux = {overall['ratio']:.3f}")
            txt.append("")
            for d in self.ltb["spans"]:
                txt.append(
                    f"Travée {d['span']} : Mcr={d['Mcr_kNm']:.2f} kNm ; lambdaLT={d['lambda_lt']:.3f} ; "
                    f"chiLT={d['chi_lt']:.3f} ; Mb,Rd={d['Mb_Rd_kNm']:.2f} kNm"
                )

            self.deversement_text.delete("1.0", "end")
            self.deversement_text.insert("1.0", "\n".join(txt))

            ax = self.dev_ax
            ax.clear()

            lambda_vals = np.linspace(0.2, 2.0, 300)
            curves = {"LT a": 0.21, "LT b": 0.34, "LT c": 0.49, "LT d": 0.76}

            for label, alpha in curves.items():
                ax.plot(lambda_vals, self._chi_curve(lambda_vals, alpha), label=label)

            case_lambda = overall["lambda_lt"]
            case_chi = overall["chi_lt"]
            ax.scatter([case_lambda], [case_chi], s=90, label="cas étudié")
            ax.axhline(case_chi, linestyle="--")

            ax.set_title(f"Déversement simplifié - courbe {curve['curve_name']} - Mb,Rd = {overall['Mb_Rd_kNm']:.1f} kNm")
            ax.set_xlabel("Slenderness réduite λLT")
            ax.set_ylabel("Facteur χLT")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0.2, 2.0)
            ax.set_ylim(0.15, 1.05)
            ax.legend()
            self.dev_fig.tight_layout()
            self.dev_canvas.draw_idle()

        def refresh_class_tab(self):
            self.class_text.delete("1.0", "end")
            c = self.class_data
            eff = self.calc.effective_section_properties()
            is_ch = c.get("is_channel", False)
            effN = self.calc.effective_section_properties_axial()
            effM = self.calc.effective_section_properties_major_bending()

            # ── Class colour map ───────────────────────────────────────
            CL_COLOR = {1: "#16a34a", 2: "#84cc16", 3: "#f59e0b", 4: "#ef4444"}
            CL_NAME  = {1: "Classe 1 (plastique)", 2: "Classe 2 (compact)",
                        3: "Classe 3 (élastique)", 4: "Classe 4 (efficace)"}
 
            # ── Left text panel ────────────────────────────────────────
            sep = "─" * 38
            lines = [
                sep, "CLASSIFICATION (EN 1993-1-1 §5.5)", sep,
                f"ε = √(235/fy) = {c['eps']:.4f}", "",
                "SEMELLE :",
                f"  c = {c['c_flange']:.2f} mm",
                f"  c/tf = {c['ratio_flange']:.3f}",
                f"  ≤ 9ε={9*c['eps']:.3f}(cl1) / 10ε={10*c['eps']:.3f}(cl2) / 14ε={14*c['eps']:.3f}(cl3)",
                f"  => Classe semelle : {c['class_flange']}", "",
                "ÂME :",
                f"  c = {c['c_web']:.2f} mm",
                f"  c/tw = {c['ratio_web']:.3f}",
                f"  ≤ 72ε={72*c['eps']:.3f}(cl1) / 83ε={83*c['eps']:.3f}(cl2) / 124ε={124*c['eps']:.3f}(cl3)",
                f"  => Classe âme : {c['class_web']}", "",
                f"=> CLASSE SECTION : {c['class_section']}",
            ]
            if eff["is_effective"]:
                lines += [
                    "", sep, "SECTION EFFICACE – Classe 4", sep,
                    f"  ρ semelle = {eff['rho_flange']:.4f}",
                    f"  c_eff     = {eff['c_eff_mm']:.2f} mm",
                    f"  ρ âme     = {eff['rho_web']:.4f}",
                    f"  beff,web  = {eff['beff_web_mm']:.2f} mm",
                    "",
                    f"  Aeff      = {eff['Aeff_mm2']:.1f} mm²",
                    f"  Ieff,y    = {eff['Ieff_y_mm4']:.4e} mm⁴",
                    f"  Weff,top  = {eff['Weff_top_mm3']:.1f} mm³",
                    f"  zG,eff    = {eff.get('zG_eff_mm', 0):.2f} mm",
                ]
            if effN["is_effective"]:
                dN = effN["details"]
                lines += [
                    "", sep, "SECTION EFFICACE – COMPRESSION AXIALE", sep,
                    f"  Semelle : rho = {dN['flange']['rho']:.4f}",
                    f"  Semelle : beff = {dN['b_eff_flange_mm']:.2f} mm",
                    f"  Âme : rho = {dN['web']['rho']:.4f}",
                    f"  Âme : beff = {dN['h_eff_web_mm']:.2f} mm",
                    f"  Aeff,N = {effN['Aeff_mm2']:.1f} mm²",
                ]

            if effM["is_effective"]:
                dM = effM["details"]
                lines += [
                    "", sep, "SECTION EFFICACE – FLEXION AXE FORT", sep,
                    f"  Semelle comprimée : rho = {dM['flange_top']['rho']:.4f}",
                    f"  Semelle comprimée : beff = {dM['b_eff_top_mm']:.2f} mm",
                    f"  Âme comprimée : rho = {dM['web_comp']['rho']:.4f}",
                    f"  Âme comprimée : beff = {dM['h_eff_web_comp_mm']:.2f} mm",
                    f"  Aeff,M = {effM['Aeff_mm2']:.1f} mm²",
                    f"  Ieff,y = {effM['Ieff_y_mm4']:.4e} mm⁴",
                    f"  Weff,top = {effM['Weff_top_mm3']:.1f} mm³",
                    f"  zG,eff = {effM['zG_eff_mm']:.2f} mm",
                ]

            self.class_text.insert("1.0", "\n".join(lines))
 
            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
            r = sec.get("r", 0)
            hw = max(h - 2 * tf - 2 * r, 1e-3)
 
            is_ch_cls = c.get("is_channel", False)
 
            # Offsets géométriques selon type de section
            #   I/H : centré sur y=0  → semelle de -b/2 à +b/2, âme de -tw/2 à +tw/2
            #   U/C : âme à gauche    → semelle de 0 à b, âme de 0 à tw
            if is_ch_cls:
                ox_b = 0.0          # offset x semelle
                ox_w = 0.0          # offset x âme
                cx   = b / 2.0     # centre x pour textes
            else:
                ox_b = -b / 2.0
                ox_w = -tw / 2.0
                cx   = 0.0
 
            # ══════════════════════════════════════════════════════════
            # LEFT SUBPLOT — classification with coloured elements
            # ══════════════════════════════════════════════════════════
            ax = self.class_ax
            ax.clear()
 
            col_fl = CL_COLOR[c["class_flange"]]
            col_wb = CL_COLOR[c["class_web"]]
 
            # Semelle basse
            ax.add_patch(Rectangle(
                (ox_b, -h / 2), b, tf,
                facecolor=col_fl, edgecolor="black", alpha=0.50, lw=1.0))
            # Âme
            ax.add_patch(Rectangle(
                (ox_w, -h / 2 + tf), tw, h - 2 * tf,
                facecolor=col_wb, edgecolor="black", alpha=0.50, lw=1.0))
            # Semelle haute
            ax.add_patch(Rectangle(
                (ox_b, h / 2 - tf), b, tf,
                facecolor=col_fl, edgecolor="black", alpha=0.50, lw=1.0))
 
            # Contour noir
            for x0_, y0_, w_, h_ in [
                (ox_b, -h / 2, b, tf),
                (ox_w, -h / 2 + tf, tw, h - 2 * tf),
                (ox_b, h / 2 - tf, b, tf),
            ]:
                ax.add_patch(Rectangle(
                    (x0_, y0_), w_, h_,
                    facecolor="none", edgecolor="black", lw=1.0))
 
            # ── Cotations c_flange et c_web ────────────────────────
            cfl = c["c_flange"]
            cwb = c["c_web"]
 
            if is_ch_cls:
                # U/C : c_flange va du bord droit de l'âme (tw) vers la droite
                cfl_x0 = tw
                cfl_x1 = tw + cfl
                cwb_x  = tw * 1.2
            else:
                # I/H : c_flange part du bord droit de la demi-âme
                cfl_x0 = tw / 2
                cfl_x1 = tw / 2 + cfl
                cwb_x  = tw / 2 + tw * 0.2
 
            # Flèche c_flange (semelle haute, saillie)
            ax.annotate(
                "",
                xy=(cfl_x1, h / 2 - tf / 2),
                xytext=(cfl_x0, h / 2 - tf / 2),
                arrowprops=dict(arrowstyle="<->", color="#374151", lw=1.0),
            )
            ax.text((cfl_x0 + cfl_x1) / 2, h / 2 - tf * 1.9,
                    f"c={cfl:.1f}", ha="center", va="top",
                    fontsize=7, color="#374151")
 
            # Flèche c_web (hauteur d'âme)
            ax.annotate(
                "",
                xy=(cwb_x, -cwb / 2),
                xytext=(cwb_x, cwb / 2),
                arrowprops=dict(arrowstyle="<->", color="#374151", lw=1.0),
            )
            ax.text(cwb_x + tw * 0.3, 0, f"c={cwb:.1f}",
                    ha="left", va="center", fontsize=7, color="#374151")
 
            # Legend patches
            legend_handles = [
                Patch(facecolor=CL_COLOR[1], alpha=0.6, label=CL_NAME[1]),
                Patch(facecolor=CL_COLOR[2], alpha=0.6, label=CL_NAME[2]),
                Patch(facecolor=CL_COLOR[3], alpha=0.6, label=CL_NAME[3]),
                Patch(facecolor=CL_COLOR[4], alpha=0.6, label=CL_NAME[4]),
            ]
            ax.legend(handles=legend_handles, loc="lower center",
                      fontsize=7, ncol=2, framealpha=0.8)
 
            ax.set_title(
                f"Classification — {self.vars['section'].get()}\n"
                f"Semelle: {CL_NAME[c['class_flange']]}   Âme: {CL_NAME[c['class_web']]}\n"
                f"Section: Classe {c['class_section']}",
                fontsize=9,
            )
            ax.set_aspect("equal", adjustable="box")
            if is_ch_cls:
                ax.set_xlim(-0.3 * b, b * 1.55)
            else:
                ax.set_xlim(-b * 1.1, b * 1.55)
            ax.set_ylim(-h * 0.80, h * 0.80)
            ax.axis("off")
 
            # ══════════════════════════════════════════════════════════
            # RIGHT SUBPLOT — section efficace (Class 4) or full green
            # ══════════════════════════════════════════════════════════
            ax2 = self.class_ax_eff
            ax2.clear()
 
            BLUE   = "#3b82f6"
            GRAY   = "#9ca3af"
            RED_EF = "#fca5a5"
 
            if not eff["is_effective"]:
                # ── Section entièrement efficace (Classe ≤ 3) ──────
                for x0_, y0_, w_, h_ in [
                    (ox_b, -h / 2, b, tf),
                    (ox_w, -h / 2 + tf, tw, h - 2 * tf),
                    (ox_b, h / 2 - tf, b, tf),
                ]:
                    ax2.add_patch(Rectangle(
                        (x0_, y0_), w_, h_,
                        facecolor="#22c55e", edgecolor="black",
                        alpha=0.60, lw=1.0))
 
                ax2.text(cx, 0,
                         "Section entièrement efficace\n(Classe ≤ 3)",
                         ha="center", va="center", fontsize=9,
                         fontweight="bold", color="#15803d",
                         bbox=dict(boxstyle="round,pad=0.4",
                                   facecolor="white", alpha=0.85))
                ax2.set_title("Section efficace — Classe ≤ 3", fontsize=9)
 
            else:
                # ── Classe 4 : section efficace détaillée ──────────
                rho_f   = eff["rho_flange"]
                rho_w   = eff["rho_web"]
                c_eff   = eff["c_eff_mm"]
                beff_w  = eff["beff_web_mm"]
                b_eff_t = eff.get("b_eff_top_mm", tw + 2 * c_eff)
                zG_eff  = eff.get("zG_eff_mm", 0.0)
                bc_web  = hw / 2.0
 
                z_web_top = h / 2 - tf
                z_web_bot = -(h / 2 - tf)
 
                # Offset pour semelle efficace haute (centrée sur la section)
                if is_ch_cls:
                    ox_beff_t = 0.0
                else:
                    ox_beff_t = -b_eff_t / 2.0
 
                # ── Ghost: section brute en gris clair ─────────────
                for x0_, y0_, w_, h_ in [
                    (ox_b, -h / 2, b, tf),
                    (ox_w, -h / 2 + tf, tw, h - 2 * tf),
                    (ox_b, h / 2 - tf, b, tf),
                ]:
                    ax2.add_patch(Rectangle(
                        (x0_, y0_), w_, h_,
                        facecolor=GRAY, edgecolor="#6b7280",
                        alpha=0.20, lw=0.6))
 
                # ── Semelle basse efficace (tension → toujours pleine)
                ax2.add_patch(Rectangle(
                    (ox_b, -h / 2), b, tf,
                    facecolor=BLUE, edgecolor="black", alpha=0.70, lw=0.8,
                    label="Efficace (tension / cl.≤3)"))
 
                # ── Semelle haute efficace ──────────────────────────
                if rho_f < 0.999:
                    ax2.add_patch(Rectangle(
                        (ox_beff_t, h / 2 - tf), b_eff_t, tf,
                        facecolor=BLUE, edgecolor="black", alpha=0.70, lw=0.8,
                        label=f"Efficace semelle (ρ={rho_f:.3f})"))
 
                    # Bandes inefficaces
                    if is_ch_cls:
                        # U/C : une seule bande inefficace à droite
                        c_ineff = b - b_eff_t
                        if c_ineff > 1e-3:
                            ax2.add_patch(Rectangle(
                                (b_eff_t, h / 2 - tf), c_ineff, tf,
                                facecolor=RED_EF, edgecolor="#ef4444",
                                alpha=0.55, lw=0.6, ls="--",
                                label="Inefficace"))
                    else:
                        # I/H : deux bandes symétriques
                        c_ineff = (b - b_eff_t) / 2
                        if c_ineff > 1e-3:
                            for x0_ in [ox_b, b_eff_t / 2]:
                                ax2.add_patch(Rectangle(
                                    (x0_, h / 2 - tf), c_ineff, tf,
                                    facecolor=RED_EF, edgecolor="#ef4444",
                                    alpha=0.55, lw=0.6, ls="--",
                                    label="Inefficace" if x0_ == ox_b else "_"))
                else:
                    ax2.add_patch(Rectangle(
                        (ox_b, h / 2 - tf), b, tf,
                        facecolor=BLUE, edgecolor="black", alpha=0.70, lw=0.8))
 
                # ── Âme efficace (zone de compression en haut) ─────
                ax2.add_patch(Rectangle(
                    (ox_w, z_web_top - beff_w), tw, beff_w,
                    facecolor=BLUE, edgecolor="black", alpha=0.70, lw=0.8,
                    label=f"Efficace âme compression (ρ={rho_w:.3f})"))
 
                # Bande inefficace de l'âme
                ineff_h = z_web_top - beff_w
                if ineff_h > 1e-3:
                    ax2.add_patch(Rectangle(
                        (ox_w, 0.0), tw, ineff_h,
                        facecolor=RED_EF, edgecolor="#ef4444",
                        alpha=0.55, lw=0.6, ls="--"))
 
                # Âme efficace (zone de tension en bas)
                ax2.add_patch(Rectangle(
                    (ox_w, z_web_bot), tw, bc_web,
                    facecolor=BLUE, edgecolor="black", alpha=0.70, lw=0.8))
 
                # ── Lignes de centroïde ────────────────────────────
                ax2.axhline(0.0, color="#6b7280", ls=":", lw=0.8,
                            label="zG brut = 0")
                ax2.axhline(zG_eff, color="#7c3aed", ls="--", lw=1.0,
                            label=f"zG,eff = {zG_eff:.1f} mm")
 
                # ── Boîte d'annotation ─────────────────────────────
                txt_x = b * 0.55 if not is_ch_cls else b * 1.05
                ax2.text(
                txt_x, h * 0.38,
                (
                    f"AXIAL\n"
                    f"flange beff = {effN['details']['b_eff_flange_mm']:.1f} mm\n"
                    f"web beff    = {effN['details']['h_eff_web_mm']:.1f} mm\n"
                    f"Aeff,N      = {effN['Aeff_mm2']:.0f} mm²\n\n"
                    f"BENDING My\n"
                    f"top flange beff = {effM['details']['b_eff_top_mm']:.1f} mm\n"
                    f"comp. web beff  = {effM['details']['h_eff_web_comp_mm']:.1f} mm\n"
                    f"Weff,top        = {effM['Weff_top_mm3']:.0f} mm³\n"
                    f"zG,eff          = {effM['zG_eff_mm']:.1f} mm"
                ),
                fontsize=7.5, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88)
                )
 
                ax2.set_title(
                    f"Section efficace — Classe 4\n"
                    f"Aeff = {eff['Aeff_mm2']:.0f} mm²   "
                    f"Weff,top = {eff['Weff_top_mm3']:.0f} mm³",
                    fontsize=9)
                ax2.legend(loc="lower right", fontsize=6.5, framealpha=0.85)
 
            ax2.set_aspect("equal", adjustable="box")
            if is_ch_cls:
                ax2.set_xlim(-0.3 * b, b * 1.6)
            else:
                ax2.set_xlim(-b * 1.0, b * 1.6)
            ax2.set_ylim(-h * 0.80, h * 0.80)
            ax2.axis("off")
 
            self.class_canvas.draw_idle()

        
        def refresh_section_tab(self):
            if self.calc is None:
                return
        
            n_spans = len(self.calc.lengths_m)
            values = list(range(1, n_spans + 1))
            self.section_span_combo["values"] = values
            if int(self.section_span_var.get()) not in values:
                self.section_span_var.set(1)
        
            span_idx = self._section_selected_span_index()
            data = self._get_section_span_forces(span_idx)
            sec = self.calc.sec
            is_ch = self.calc._is_channel()
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
            Iy, Iz, It = sec["Iy"], sec["Iz"], sec["It"]
            A_sec = sec["A"]
            Av = sec["Av"]
            hw = h - 2 * tf
        
            My = data["My_kNm"]
            Mz = data["Mz_kNm"]
            Vz = data["Vz_kN"]
            Vy = data["Vy_kN"]
            Tx = data["Tx_kNm"]
            Ned = data.get("Ned_kN", 0.0)
            fy = self.calc.fy
        
            # ── Section geometry ──
            if is_ch:
                fl_yL, fl_yR = 0.0, b
                wb_yL, wb_yR = 0.0, tw
            else:
                fl_yL, fl_yR = -b / 2, b / 2
                wb_yL, wb_yR = -tw / 2, tw / 2
        
            zT, zB = h / 2, -h / 2
            ztf, zbf = zT - tf, zB + tf
        
            if is_ch:
                A_web_ch = hw * tw
                A_fl_ch = 2 * b * tf
                ey = (A_fl_ch * b / 2 + A_web_ch * tw / 2) / max(A_sec, 1e-9)
            else:
                ey = 0.0
        
            # ── Stress functions ──
            def sigma_N_val():
                return Ned * 1e3 / A_sec
        
            def sigma_My_z(z):
                return -My * 1e6 * z / Iy
        
            def sigma_Mz_y(y_c):
                return Mz * 1e6 * y_c / Iz
        
            def sigma_tot(y_c, z):
                return sigma_N_val() + sigma_My_z(z) + sigma_Mz_y(y_c)
        
            def tau_Vz_web(z):
                if abs(z) > hw / 2:
                    return 0.0
                tau_max = abs(Vz * 1e3) / max(Av, 1e-9)
                return tau_max * (1.0 - (2 * z / max(hw, 1e-9)) ** 2)
        
            def tau_Vy_flange(y_draw):
                if is_ch:
                    c = b - tw
                    if c < 1e-9:
                        return 0.0
                    dist = b - y_draw
                    dist = max(0, min(dist, c))
                    t_max = abs(Vy * 1e3) * c * tf / (2 * max(Iz, 1e-9) * max(tf, 1e-9))
                    return t_max * dist / max(c, 1e-9)
                else:
                    half_c = (b - tw) / 2
                    if half_c < 1e-9:
                        return 0.0
                    dist = max(0, b / 2 - abs(y_draw))
                    t_max = abs(Vy * 1e3) * half_c * tf / (2 * max(Iz, 1e-9) * max(tf, 1e-9))
                    return t_max * dist / max(half_c, 1e-9)
        
            def tau_Tx_f():
                return abs(Tx * 1e6) * tf / max(It, 1e-9)
        
            def tau_Tx_w():
                return abs(Tx * 1e6) * tw / max(It, 1e-9)
        
            diag_scale = 0.35 * b
        
            # ── Drawing helpers ──
            COL_T = "#dc2626"
            COL_C = "#2563eb"
            COL_TAU = "#15803d"
            COL_TX = "#7c3aed"
            COL_VM = "#ea580c"
        
            def draw_outline(ax, lw=1.4):
                kw = dict(fc="#f0f4f8", ec="#334155", lw=lw)
                ax.add_patch(Rectangle((fl_yL, zB), b, tf, **kw))
                ax.add_patch(Rectangle((wb_yL, zbf), tw, hw, **kw))
                ax.add_patch(Rectangle((fl_yL, ztf), b, tf, **kw))
        
            def set_ax(ax, title):
                ax.set_title(title, fontsize=8.5, fontweight="bold", pad=5)
                ax.set_aspect("equal")
                ax.axis("off")
                m = 0.55 * b
                if is_ch:
                    ax.set_xlim(-m * 0.4, b + m)
                else:
                    ax.set_xlim(-b / 2 - m, b / 2 + m)
                ax.set_ylim(zB - 0.22 * h, zT + 0.22 * h)
        
            # ── σ diagram on web (perpendicular to web, drawn to the right) ──
            def draw_sigma_on_web(ax, func_z, scale, c_pos=COL_T, c_neg=COL_C):
                nz = 60
                zs = np.linspace(zbf, ztf, nz)
                vals = np.array([func_z(z) for z in zs])
                if np.max(np.abs(vals)) < 1e-9:
                    return
                mx = np.max(np.abs(vals))
                offs = vals / mx * scale
                xb = wb_yR
                for i in range(nz - 1):
                    c = c_pos if (offs[i] + offs[i + 1]) >= 0 else c_neg
                    ax.fill([xb, xb + offs[i], xb + offs[i + 1], xb],
                            [zs[i], zs[i], zs[i + 1], zs[i + 1]], color=c, alpha=0.32, lw=0)
                ax.plot([xb + o for o in offs], zs, color="#1e293b", lw=1.3)
                ax.plot([xb, xb], [zbf, ztf], color="#9ca3af", lw=0.5, ls=":")
                # Labels
                for idx_z, va in [(-1, "bottom"), (0, "top")]:
                    ax.text(xb + offs[idx_z] + 0.02 * b, zs[idx_z],
                            f"{vals[idx_z]:+.1f}", fontsize=6.5, va=va, ha="left",
                            color=c_pos if vals[idx_z] >= 0 else c_neg, fontweight="bold")
        
            # ── σ diagram on flange (perpendicular to flange) ──
            def draw_sigma_on_flange(ax, func_y, z_mid, scale, dirn=1, c_pos=COL_T, c_neg=COL_C):
                ny = 40
                ys = np.linspace(fl_yL, fl_yR, ny)
                vals = np.array([func_y(y) for y in ys])
                if np.max(np.abs(vals)) < 1e-9:
                    return
                mx = np.max(np.abs(vals))
                offs = vals / mx * scale * dirn
                for i in range(ny - 1):
                    c = c_pos if (vals[i] + vals[i + 1]) >= 0 else c_neg
                    ax.fill([ys[i], ys[i], ys[i + 1], ys[i + 1]],
                            [z_mid, z_mid + offs[i], z_mid + offs[i + 1], z_mid],
                            color=c, alpha=0.32, lw=0)
                ax.plot(ys, [z_mid + o for o in offs], color="#1e293b", lw=1.1)
        
            # ── τ diagram on web (perpendicular, drawn to the LEFT) ──
            def draw_tau_on_web(ax, func_z, scale, color=COL_TAU):
                nz = 60
                zs = np.linspace(zbf, ztf, nz)
                vals = np.array([func_z(z) for z in zs])
                if np.max(np.abs(vals)) < 1e-9:
                    return
                mx = np.max(np.abs(vals))
                offs = -vals / mx * scale
                xb = wb_yL
                for i in range(nz - 1):
                    ax.fill([xb, xb + offs[i], xb + offs[i + 1], xb],
                            [zs[i], zs[i], zs[i + 1], zs[i + 1]], color=color, alpha=0.28, lw=0)
                ax.plot([xb + o for o in offs], zs, color=color, lw=1.4)
                ax.plot([xb, xb], [zbf, ztf], color="#9ca3af", lw=0.5, ls=":")
                mid = nz // 2
                ax.text(xb + offs[mid] - 0.02 * b, 0,
                        f"τ={vals[mid]:.1f}", fontsize=6.5, va="center", ha="right",
                        color=color, fontweight="bold")
        
            # ── τ diagram on flanges (perpendicular, triangular) ──
            def draw_tau_on_flange(ax, func_y, z_mid, scale, color=COL_TAU, dirn=1):
                ny = 40
                ys = np.linspace(fl_yL, fl_yR, ny)
                vals = np.array([func_y(y) for y in ys])
                if np.max(np.abs(vals)) < 1e-9:
                    return
                mx = np.max(np.abs(vals))
                offs = vals / mx * scale * dirn
                for i in range(ny - 1):
                    ax.fill([ys[i], ys[i], ys[i + 1], ys[i + 1]],
                            [z_mid, z_mid + offs[i], z_mid + offs[i + 1], z_mid],
                            color=color, alpha=0.28, lw=0)
                ax.plot(ys, [z_mid + o for o in offs], color=color, lw=1.2)
        
            # ── Constant τ on web (torsion) ──
            def draw_tau_const_web(ax, val, scale, color=COL_TX):
                if abs(val) < 1e-9:
                    return
                off = -scale
                xb = wb_yL
                ax.fill([xb, xb + off, xb + off, xb], [zbf, zbf, ztf, ztf],
                        color=color, alpha=0.22, lw=0)
                ax.plot([xb + off, xb + off], [zbf, ztf], color=color, lw=1.4)
                ax.text(xb + off - 0.02 * b, 0, f"τ={val:.1f}", fontsize=6.5,
                        va="center", ha="right", color=color, fontweight="bold")
        
            # ── Constant τ on flanges (torsion) ──
            def draw_tau_const_flange(ax, val, z_mid, scale, color=COL_TX, dirn=1):
                if abs(val) < 1e-9:
                    return
                off = scale * dirn
                ax.fill([fl_yL, fl_yL, fl_yR, fl_yR],
                        [z_mid, z_mid + off, z_mid + off, z_mid],
                        color=color, alpha=0.22, lw=0)
                ax.plot([fl_yL, fl_yR], [z_mid + off, z_mid + off], color=color, lw=1.2)
        
            # ════════════════════════════════════════════════════════════
            # Compute reference values
            y_wc = (wb_yL + wb_yR) / 2 - ey if is_ch else 0.0
            sN = sigma_N_val()
            fl_scale = diag_scale * 0.55
            tau_scale = diag_scale
            tau_fl_scale = diag_scale * 0.5
        
            # ════════════ PANEL 1: σ(N) ════════════
            ax = self.section_axes["sigma_N"]
            ax.clear(); draw_outline(ax)
            if abs(sN) > 1e-9:
                draw_sigma_on_web(ax, lambda z: sN, diag_scale)
                draw_sigma_on_flange(ax, lambda y: sN, zT - tf / 2, fl_scale, dirn=1)
                draw_sigma_on_flange(ax, lambda y: sN, zB + tf / 2, fl_scale, dirn=-1)
            set_ax(ax, f"σ(N) = N/A = {sN:+.1f} MPa\nN = {Ned:.1f} kN")
        
            # ════════════ PANEL 2: σ(My) ════════════
            ax = self.section_axes["sigma_My"]
            ax.clear(); draw_outline(ax)
            if abs(My) > 1e-9:
                draw_sigma_on_web(ax, sigma_My_z, diag_scale)
                s_top = sigma_My_z(zT - tf / 2)
                s_bot = sigma_My_z(zB + tf / 2)
                draw_sigma_on_flange(ax, lambda y: s_top, zT - tf / 2, fl_scale, dirn=1)
                draw_sigma_on_flange(ax, lambda y: s_bot, zB + tf / 2, fl_scale, dirn=-1)
            set_ax(ax, f"σ(My) = −My·z/Iy\nMy = {My:.2f} kNm")
        
            # ════════════ PANEL 3: σ(Mz) ════════════
            ax = self.section_axes["sigma_Mz"]
            ax.clear(); draw_outline(ax)
            if abs(Mz) > 1e-9:
                s_w = sigma_Mz_y(y_wc)
                draw_sigma_on_web(ax, lambda z: s_w, diag_scale)
                draw_sigma_on_flange(ax, lambda y: sigma_Mz_y(y - ey if is_ch else y),
                                    zT - tf / 2, fl_scale, dirn=1)
                draw_sigma_on_flange(ax, lambda y: sigma_Mz_y(y - ey if is_ch else y),
                                    zB + tf / 2, fl_scale, dirn=-1)
            set_ax(ax, f"σ(Mz) = Mz·y/Iz\nMz = {Mz:.2f} kNm")
        
            # ════════════ PANEL 4: σ_total ════════════
            ax = self.section_axes["sigma_tot"]
            ax.clear(); draw_outline(ax)
            has_s = abs(sN) > 1e-9 or abs(My) > 1e-9 or abs(Mz) > 1e-9
            if has_s:
                draw_sigma_on_web(ax, lambda z: sN + sigma_My_z(z) + sigma_Mz_y(y_wc), diag_scale)
                draw_sigma_on_flange(ax,
                    lambda y: sigma_tot(y - ey if is_ch else y, zT - tf / 2),
                    zT - tf / 2, fl_scale, dirn=1)
                draw_sigma_on_flange(ax,
                    lambda y: sigma_tot(y - ey if is_ch else y, zB + tf / 2),
                    zB + tf / 2, fl_scale, dirn=-1)
            # σ_max
            pts = [(fl_yL, zT - tf / 2), (fl_yR, zT - tf / 2),
                (fl_yL, zB + tf / 2), (fl_yR, zB + tf / 2)]
            svals = [sigma_tot(y - ey if is_ch else y, z) for y, z in pts]
            s_max = max(abs(v) for v in svals)
            set_ax(ax, f"σ_total = N/A − My·z/Iy + Mz·y/Iz\nσ_max = {s_max:.1f} MPa | fy = {fy:.0f}")
        
            # ════════════ PANEL 5: τ(V) ════════════
            ax = self.section_axes["tau_V"]
            ax.clear(); draw_outline(ax)
            if abs(Vz) > 1e-9:
                draw_tau_on_web(ax, tau_Vz_web, tau_scale, color=COL_TAU)
            if abs(Vy) > 1e-9:
                draw_tau_on_flange(ax, tau_Vy_flange, zT - tf / 2, tau_fl_scale, color="#d97706", dirn=1)
                draw_tau_on_flange(ax, tau_Vy_flange, zB + tf / 2, tau_fl_scale, color="#d97706", dirn=-1)
            set_ax(ax, f"τ(V) — Cisaillement\nVz = {Vz:.1f} kN   Vy = {Vy:.1f} kN")
        
            # ════════════ PANEL 6: τ(Tx) ════════════
            ax = self.section_axes["tau_Tx"]
            ax.clear(); draw_outline(ax)
            ttxf = tau_Tx_f()
            ttxw = tau_Tx_w()
            if abs(Tx) > 1e-9:
                draw_tau_const_web(ax, ttxw, tau_scale, color=COL_TX)
                draw_tau_const_flange(ax, ttxf, zT - tf / 2, tau_fl_scale, color=COL_TX, dirn=1)
                draw_tau_const_flange(ax, ttxf, zB + tf / 2, tau_fl_scale, color=COL_TX, dirn=-1)
            set_ax(ax, f"τ(Tx) = T·t/It — Torsion SV\nTx = {Tx:.2f} kNm | τ_f={ttxf:.1f} τ_w={ttxw:.1f}")
        
            # ════════════ PANEL 7: τ_total ════════════
            ax = self.section_axes["tau_tot"]
            ax.clear(); draw_outline(ax)
            has_t = abs(Vz) > 1e-9 or abs(Vy) > 1e-9 or abs(Tx) > 1e-9
            if has_t:
                draw_tau_on_web(ax, lambda z: tau_Vz_web(z) + tau_Tx_w(), tau_scale, color="#0f766e")
                draw_tau_on_flange(ax, lambda y: tau_Vy_flange(y) + tau_Tx_f(),
                                zT - tf / 2, tau_fl_scale, color="#0f766e", dirn=1)
                draw_tau_on_flange(ax, lambda y: tau_Vy_flange(y) + tau_Tx_f(),
                                zB + tf / 2, tau_fl_scale, color="#0f766e", dirn=-1)
            t_max = tau_Vz_web(0) + tau_Tx_w()
            set_ax(ax, f"τ_total = τ(V) + τ(Tx)\nτ_max = {t_max:.1f} MPa")
        
            # ════════════ PANEL 8: Von Mises ════════════
            ax = self.section_axes["vonmises"]
            ax.clear(); draw_outline(ax)
            def vm_web(z):
                s = sN + sigma_My_z(z) + sigma_Mz_y(y_wc)
                t = tau_Vz_web(z) + tau_Tx_w()
                return math.sqrt(s ** 2 + 3 * t ** 2)
            def vm_fl_top(y):
                yc = y - ey if is_ch else y
                s = sigma_tot(yc, zT - tf / 2)
                t = tau_Vy_flange(y) + tau_Tx_f()
                return math.sqrt(s ** 2 + 3 * t ** 2)
            if has_s or has_t:
                nz = 60
                zs = np.linspace(zbf, ztf, nz)
                vm_w = np.array([vm_web(z) for z in zs])
                mx_w = max(np.max(vm_w), 1e-9)
                offs_w = -vm_w / mx_w * tau_scale
                xb = wb_yL
                for i in range(nz - 1):
                    ax.fill([xb, xb + offs_w[i], xb + offs_w[i + 1], xb],
                            [zs[i], zs[i], zs[i + 1], zs[i + 1]], color=COL_VM, alpha=0.28, lw=0)
                ax.plot([xb + o for o in offs_w], zs, color=COL_VM, lw=1.4)
                # Flanges
                ny = 40
                ys = np.linspace(fl_yL, fl_yR, ny)
                vm_t = np.array([vm_fl_top(y) for y in ys])
                mx_f = max(np.max(vm_t), 1e-9)
                offs_f = vm_t / mx_f * tau_fl_scale
                for i in range(ny - 1):
                    ax.fill([ys[i], ys[i], ys[i + 1], ys[i + 1]],
                            [zT - tf / 2, zT - tf / 2 + offs_f[i], zT - tf / 2 + offs_f[i + 1], zT - tf / 2],
                            color=COL_VM, alpha=0.25, lw=0)
                ax.plot(ys, [zT - tf / 2 + o for o in offs_f], color=COL_VM, lw=1.2)
        
            vm_max_w = max(vm_web(z) for z in np.linspace(zbf, ztf, 30))
            vm_max_f = max(vm_fl_top(y) for y in np.linspace(fl_yL, fl_yR, 20)) if b > tw else 0
            vm_max = max(vm_max_w, vm_max_f)
            ok = "✓" if vm_max <= fy else "✗"
            set_ax(ax, f"Von Mises √(σ² + 3τ²)\nσ_VM = {vm_max:.1f} MPa {ok} fy = {fy:.0f}")
        
            self.section_canvas.draw_idle()


        def _format_cm2(self, value_mm2: float) -> str:
            return f"{value_mm2 / 100.0:.2f} cm²"

        def _format_cm3(self, value_mm3: float) -> str:
            return f"{value_mm3 / 1000.0:.1f} cm³"

        def refresh_reference_tab(self):
            self.reference_tree.delete(*self.reference_tree.get_children())

            sec = SECTION_CATALOG[self.vars["section"].get()]
            cls = self.calc.classify_section()
            res = self.calc.resistances()
            eff = self.calc.effective_section_properties()
            ltb = self.ltb
            curve = ltb["curve"]
            overall = ltb["overall"]

            if cls["class_section"] <= 2:
                wy_name = "Wpl,y"
            elif cls["class_section"] == 3:
                wy_name = "Wel,y"
            else:
                wy_name = "Weff,y"

            rows = [
                ("A", self._format_cm2(sec["A"]), "A = 2 b tf + (h - 2 tf) tw (approx sans congés)", "EC3 géométrie"),
                ("Wel,y", self._format_cm3(sec["Wel"]), "Wel,y = Iy / (h/2)", "EN 1993-1-1 §6.2.5"),
                ("Wpl,y", self._format_cm3(sec["Wpl"]), "Wpl,y catalogue", "EN 1993-1-1 §6.2.5"),
                ("Wel,z", self._format_cm3(self.calc.wel_z_mm3()), "Wel,z = Iz / (b/2) = 2 Iz / b", "approx élastique conservatif"),
                ("Classe section", f"{cls['class_section']}", "max(classe semelle, classe âme)", "EN 1993-1-1 §5.5"),
                ("Npl,Rd", f"{res['Nc_Rd_kN']:.1f} kN", "A fy / gammaM0", "EN 1993-1-1 §6.2.4"),
                ("Vz,Rd", f"{res['Vz_Rd_kN']:.1f} kN", "Av,z fy / (sqrt(3) gammaM0)", "EN 1993-1-1 §6.2.6"),
                ("Vy,Rd,approx", f"{res['Vy_Rd_kN_approx']:.1f} kN", "Av,y,approx fy / (sqrt(3) gammaM0)", "approx conservatrice"),
                ("My,Rd", f"{res['My_Rd_kNm']:.1f} kNm", f"{wy_name} fy / gammaM0", "EN 1993-1-1 §6.2.5"),
                ("Mz,Rd", f"{res['Mz_Rd_kNm']:.1f} kNm", "Wel,z fy / gammaM0", "approx élastique conservatif"),
                ("Courbe LT", curve["curve_name"], "selon h/b pour profil I laminé", "EN 1993-1-1 Table 6.4"),
                ("alpha_LT", f"{curve['alpha_lt']:.2f}", "facteur d'imperfection", "EN 1993-1-1 Table 6.3"),
                ("Cas charge Mcr", overall["load_case"], overall["coeff_source"], "Hoeckman / SN003"),
                ("lambda_LT", f"{overall['lambda_lt']:.3f}", "sqrt(Wy fy / Mcr)", "EN 1993-1-1 eq. 6.56"),
                ("chi_LT", f"{overall['chi_lt']:.3f}", "réduction au déversement", "EN 1993-1-1 eq. 6.56"),
                ("Mb,Rd", f"{overall['Mb_Rd_kNm']:.1f} kNm", "chiLT Wy fy / gammaM1", "EN 1993-1-1 §6.3.2.2"),
                ("z_g", f"{self.calc.load_height_mm:.1f} mm", "z_g = z_a - z_s", "Hoeckman Eq. (1)"),
                ("Mcr", f"{overall['Mcr_kNm']:.1f} kNm", "formule générale bi-symétrique avec C1/C2/C3", "Hoeckman Eq. (1)/(8)/(9)"),
                ("TRd,approx", f"{res['T_Rd_kNm_approx']:.1f} kNm", "Wt,SV approx fy / (sqrt(3) gammaM0)", "Saint-Venant approx seulement"),
            ]

            if eff["is_effective"]:
                rows.insert(4, ("Aeff", self._format_cm2(eff["Aeff_mm2"]), "section efficace", "EN 1993-1-5"))
                rows.insert(5, ("Weff,y", self._format_cm3(eff["Weff_top_mm3"]), "module efficace axe fort", "EN 1993-1-5"))

            for name, result, formula, reference in rows:
                self.reference_tree.insert("", "end", text=name, values=(result, formula, reference))

    app = EC3BeamApp()
    app.mainloop()
