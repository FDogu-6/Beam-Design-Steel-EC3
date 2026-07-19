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
from matplotlib.patches import Circle, Polygon, Rectangle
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


class EC3BeamCalculator:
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
        fy: float = DEFAULT_FY,
        e_mpa: float = DEFAULT_E_MPA,
        load_height_mm: float = 0.0,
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
        self.supports = supports
        self.fy = fy
        self.e_mpa = e_mpa
        self.load_height_mm = load_height_mm
        self.eps = math.sqrt(235.0 / fy)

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

        c_flange = sec["b"] / 2.0 - sec["tw"] / 2.0 - sec["r"]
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

        c_flange = b / 2.0 - tw / 2.0 - r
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

    def resistances(self) -> Dict[str, float]:
        sec = self.sec
        cls = self.classify_section()["class_section"]
        eff = self.effective_section_properties()

        if cls <= 2:
            Wy = sec["Wpl"]
            moment_label_y = "Mpl,y,Rd"
        elif cls == 3:
            Wy = sec["Wel"]
            moment_label_y = "Mel,y,Rd"
        else:
            Wy = eff["Weff_top_mm3"]
            moment_label_y = "Meff,y,Rd"

        Wz = self.wel_z_mm3()

        return {
            "My_Rd_kNm": Wy * self.fy / GAMMA_M0 / 1e6,
            "Mz_Rd_kNm": Wz * self.fy / GAMMA_M0 / 1e6,
            "Vz_Rd_kN": sec["Av"] * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
            "Vy_Rd_kN_approx": self.avy_mm2_approx() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
            "N_Rd_kN": sec["A"] * self.fy / GAMMA_M0 / 1e3,
            "T_Rd_kNm_approx": self.torsional_modulus_sv_approx_mm3() * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e6,
            "moment_label_y": moment_label_y,
            "moment_label_z": "Mel,z,Rd (élastique conservatif)",
            "Wy_used_mm3": Wy,
            "Wz_used_mm3": Wz,
            "effective": eff,
        }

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
    ) -> PlaneFEMResult:
        moments_kNm_per_m = moments_kNm_per_m or [0.0] * len(self.lengths_m)

        has_load = self._plane_has_any_load(loads_kN_per_m, moments_kNm_per_m)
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
            fe = fe_q + fe_m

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
            fe = fe_q + fe_m
            endf = ke @ ue - fe

            npts = max(60, int(L_m * 40))
            xs = np.linspace(0.0, L, npts)
            xi = xs / L

            v1, th1, v2, th2 = ue
            N1 = 1 - 3 * xi ** 2 + 2 * xi ** 3
            N2 = L * (xi - 2 * xi ** 2 + xi ** 3)
            N3 = 3 * xi ** 2 - 2 * xi ** 3
            N4 = L * (-xi ** 2 + xi ** 3)
            w_h = N1 * v1 + N2 * th1 + N3 * v2 + N4 * th2

            w_p = -q * xs ** 2 * (L - xs) ** 2 / (24.0 * EI)
            wloc = w_h + w_p

            V1 = endf[0] / 1000.0
            M1 = -endf[1] / 1e6
            V = V1 - q * xs / 1000.0
            M = M1 + V1 * xs / 1000.0 - q * (xs / 1000.0) ** 2 / 2.0 - mbar * xs / 1e6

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
        )
        minor = self.run_fem_plane(
            I_mm4=self.sec["Iz"],
            loads_kN_per_m=self.loads_qy_kN_m,
            disp_locks=[s["uy"] for s in self.supports],
            rot_locks=[s["rz"] for s in self.supports],
            moments_kNm_per_m=self.moments_mz_kNm_m,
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

        biax = self.biaxial_bending_check(my_ed_kNm=major.max_abs_m, mz_ed_kNm=minor.max_abs_m, n_ed_kN=0.0)
        torsion_chk = self.torsion_sv_check(torsion)

        checks = [
            CheckResult("Classe de section", cls["class_section"] / 4.0, True, f"Classe = {cls['class_section']}"),
            CheckResult(
                f"Flexion axe fort y ({res['moment_label_y']})",
                major.max_abs_m / res["My_Rd_kNm"] if res["My_Rd_kNm"] else 0.0,
                major.max_abs_m <= res["My_Rd_kNm"],
                f"My,Ed = {major.max_abs_m:.2f} kNm ; My,Rd = {res['My_Rd_kNm']:.2f} kNm",
            ),
            CheckResult(
                f"Flexion axe faible z ({res['moment_label_z']})",
                minor.max_abs_m / res["Mz_Rd_kNm"] if res["Mz_Rd_kNm"] else 0.0,
                minor.max_abs_m <= res["Mz_Rd_kNm"],
                f"Mz,Ed = {minor.max_abs_m:.2f} kNm ; Mz,Rd = {res['Mz_Rd_kNm']:.2f} kNm",
            ),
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
        return checks, span_deflection_checks_major, span_deflection_checks_minor, ltb, biax, torsion_chk

    def note_de_calcul(
        self,
        major: PlaneFEMResult,
        minor: PlaneFEMResult,
        torsion: TorsionResult,
        checks: List[CheckResult],
        span_deflection_checks_major: List[dict],
        span_deflection_checks_minor: List[dict],
        ltb: dict,
    ) -> str:
        cls = self.classify_section()
        res = self.resistances()
        eff = self.effective_section_properties()

        lines = []
        lines.append("NOTE DE CALCUL - EC3 poutre acier bi-axiale")
        lines.append("")
        lines.append(f"Section choisie : {self.section_name}")
        lines.append(
            f"Acier : fy = {self.fy:.1f} MPa ; E = {self.e_mpa:.0f} MPa ; G = {G_MPA:.0f} MPa ; "
            f"gamma_M0 = {GAMMA_M0:.2f} ; gamma_M1 = {GAMMA_M1:.2f}"
        )
        lines.append(f"Travées : {len(self.lengths_m)} ; portées = {', '.join(f'{x:.2f} m' for x in self.lengths_m)}")
        lines.append(f"Charges qz -> My : {', '.join(f'{q:.2f} kN/m' for q in self.loads_qz_kN_m)}")
        lines.append(f"Charges qy -> Mz : {', '.join(f'{q:.2f} kN/m' for q in self.loads_qy_kN_m)}")
        lines.append(f"Moments répartis my -> My : {', '.join(f'{m:.2f} kNm/m' for m in self.moments_my_kNm_m)}")
        lines.append(f"Moments répartis mz -> Mz : {', '.join(f'{m:.2f} kNm/m' for m in self.moments_mz_kNm_m)}")
        lines.append(f"Couples mx : {', '.join(f'{m:.2f} kNm/m' for m in self.torsion_mx_kNm_m)}")
        lines.append("")
        lines.append("1) AXES ET CONVENTIONS")
        lines.append("- axe x : axe de la poutre")
        lines.append("- axe y : axe fort de section, horizontal dans la vue de section, perpendiculaire à l'âme")
        lines.append("- axe z : axe faible de section, vertical dans la vue de section, perpendiculaire aux semelles")
        lines.append("- qz produit Vz et My")
        lines.append("- qy produit Vy et Mz")
        lines.append("- my agit directement sur My")
        lines.append("- mz agit directement sur Mz")
        lines.append("- mx produit la torsion Tx")
        lines.append("- ux est une condition d'appui longitudinale disponible ; sans chargement axial Nx, elle n'influence pas les résultats actuels")
        lines.append("")
        lines.append("2) CLASSIFICATION")
        lines.append(f"epsilon = {cls['eps']:.3f}")
        lines.append(f"Classe section = {cls['class_section']}")
        lines.append("")
        lines.append("3) RESISTANCES")
        lines.append(f"{res['moment_label_y']} = {res['My_Rd_kNm']:.2f} kNm")
        lines.append(f"{res['moment_label_z']} = {res['Mz_Rd_kNm']:.2f} kNm")
        lines.append(f"Vz,Rd = {res['Vz_Rd_kN']:.2f} kN")
        lines.append(f"Vy,Rd,approx = {res['Vy_Rd_kN_approx']:.2f} kN")
        lines.append(f"T,Rd,approx = {res['T_Rd_kNm_approx']:.2f} kNm")
        lines.append(f"Npl,Rd = {res['N_Rd_kN']:.2f} kN")
        if eff["is_effective"]:
            lines.append("Section effective classe 4 (axe fort) :")
            lines.append(f"Aeff = {eff['Aeff_mm2']:.1f} mm2")
            lines.append(f"Ieff,y = {eff['Ieff_y_mm4']:.1f} mm4")
            lines.append(f"Weff,top = {eff['Weff_top_mm3']:.1f} mm3")
        lines.append("")
        lines.append("4) EFFORTS FEM")
        lines.append(f"My,Ed,max = {major.max_abs_m:.2f} kNm ; Vz,Ed,max = {major.max_abs_v:.2f} kN ; uz,max = {major.max_abs_defl_mm:.2f} mm")
        lines.append(f"Mz,Ed,max = {minor.max_abs_m:.2f} kNm ; Vy,Ed,max = {minor.max_abs_v:.2f} kN ; uy,max = {minor.max_abs_defl_mm:.2f} mm")
        lines.append(f"Tx,Ed,max = {torsion.max_abs_t:.2f} kNm ; phi,max = {torsion.max_abs_phi:.6f} rad")
        lines.append("")
        lines.append("5) DEVERSEMENT")
        lines.append(ltb["note"])
        lines.append(
            f"Courbe LT = {ltb['curve']['curve_name']} ; alpha_LT = {ltb['curve']['alpha_lt']:.2f} ; h/b = {ltb['curve']['h_over_b']:.3f}"
        )
        for d in ltb["spans"]:
            lines.append(
                f"Travée {d['span']} : Mcr = {d['Mcr_kNm']:.2f} kNm ; lambda_LT = {d['lambda_lt']:.3f} ; "
                f"chi_LT = {d['chi_lt']:.3f} ; Mb,Rd = {d['Mb_Rd_kNm']:.2f} kNm ; taux = {d['ratio']:.3f}"
            )
        lines.append("")
        lines.append("6) ELS")
        for d in span_deflection_checks_major:
            lines.append(
                f"Axe fort / travée {d['span']} : wmax = {d['wmax_mm']:.2f} mm ; wlim = {d['wlim_mm']:.2f} mm ; taux = {d['ratio']:.3f} ; {'OK' if d['ok'] else 'NOK'}"
            )
        for d in span_deflection_checks_minor:
            lines.append(
                f"Axe faible / travée {d['span']} : wmax = {d['wmax_mm']:.2f} mm ; wlim = {d['wlim_mm']:.2f} mm ; taux = {d['ratio']:.3f} ; {'OK' if d['ok'] else 'NOK'}"
            )
        lines.append("")
        lines.append("7) SYNTHESE")
        for chk in checks:
            lines.append(f"- {chk.name}: {'OK' if chk.ok else 'NOK'} ; taux = {chk.ratio:.3f} ; {chk.detail}")
        lines.append("")
        lines.append("8) LIMITES")
        lines.append("- Vérification Mz faite en contrainte élastique conservative avec Wel,z = 2 Iz / b.")
        lines.append("- Vérification Vy faite avec Av,y approché = 2 b tf.")
        lines.append("- Vérification torsion limitée à la torsion de Saint-Venant, sans warping ni bimoment.")
        lines.append("- Interaction torsion + flexion non modélisée au niveau des contraintes de warping.")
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

            self._build_ui()
            self._rebuild_span_load_ui(initial=True)
            self.rebuild_support_ui(initial=True)
            # Dessiner la section dès le démarrage, avant le premier compute_all
            self._draw_scheme_section_2d()
            self.compute_all()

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
            self.scheme_section_frame.configure(width=235)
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
                self.fig_beam_input.subplots_adjust(left=0.00, right=1.00, bottom=0.00, top=0.95)
                self.ax_beam_input.set_position([0.00, 0.00, 1.00, 0.95])
                self.canvas_beam_input.draw_idle()
            except Exception:
                pass

        def _draw_scheme_section_2d(self):
            ax = self.ax_scheme_section
            ax.clear()
            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf, r = sec["h"], sec["b"], sec["tw"], sec["tf"], sec["r"]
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
            outline_y.extend(ay.tolist())
            outline_z.extend(az.tolist())

            outline_y.extend([ywr, ywr])
            outline_z.extend([ztf - r, zbf + r])

            ay, az = arc_points(ywr + r, zbf + r, r, 180, 270)
            outline_y.extend(ay.tolist())
            outline_z.extend(az.tolist())

            outline_y.extend([yR, yR, yL, yL, ywl - r])
            outline_z.extend([zbf, zB, zB, zbf, zbf])

            ay, az = arc_points(ywl - r, zbf + r, r, 270, 360)
            outline_y.extend(ay.tolist())
            outline_z.extend(az.tolist())

            outline_y.extend([ywl, ywl])
            outline_z.extend([zbf + r, ztf - r])

            ay, az = arc_points(ywl - r, ztf - r, r, 0, 90)
            outline_y.extend(ay.tolist())
            outline_z.extend(az.tolist())

            outline_y.extend([yL, yL])
            outline_z.extend([ztf, zT])

            ax.plot(outline_y, outline_z, color="#334155", lw=1.3)

            dim_gap = max(35.0, 0.18 * max(h, b))

            z_dim_b = zT + dim_gap
            ax.plot([yL, yR], [z_dim_b, z_dim_b], color="#6b7280", lw=1.0)
            ax.plot([yL, yL], [zT, z_dim_b], color="#6b7280", lw=1.0)
            ax.plot([yR, yR], [zT, z_dim_b], color="#6b7280", lw=1.0)
            ax.annotate("", xy=(yL, z_dim_b), xytext=(yR, z_dim_b), arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
            ax.text(0.0, z_dim_b + 0.35 * dim_gap, f"b = {b:.0f} mm", ha="center", va="bottom", fontsize=9)

            y_dim_h = yR + dim_gap
            ax.plot([y_dim_h, y_dim_h], [zB, zT], color="#6b7280", lw=1.0)
            ax.plot([yR, y_dim_h], [zB, zB], color="#6b7280", lw=1.0)
            ax.plot([yR, y_dim_h], [zT, zT], color="#6b7280", lw=1.0)
            ax.annotate("", xy=(y_dim_h, zB), xytext=(y_dim_h, zT), arrowprops=dict(arrowstyle="<->", color="#6b7280", lw=1.0))
            ax.text(y_dim_h + 0.35 * dim_gap, 0.0, f"h = {h:.0f} mm", rotation=90, ha="left", va="center", fontsize=9)

            z_mid = 0.0
            ax.plot([-tw / 2.0, tw / 2.0], [z_mid, z_mid], color="#ef4444", lw=1.4)
            ax.annotate("", xy=(-tw / 2.0, z_mid), xytext=(tw / 2.0, z_mid), arrowprops=dict(arrowstyle="<->", color="#ef4444", lw=1.0))
            ax.text(0.0, z_mid + 0.08 * h, f"tw = {tw:.1f} mm", color="#ef4444", ha="center", va="bottom", fontsize=8)

            y_tf = yL - 0.55 * dim_gap
            ax.plot([y_tf, y_tf], [zT - tf, zT], color="#10b981", lw=1.0)
            ax.annotate("", xy=(y_tf, zT - tf), xytext=(y_tf, zT), arrowprops=dict(arrowstyle="<->", color="#10b981", lw=1.0))
            ax.text(y_tf - 0.18 * dim_gap, zT - tf / 2.0, f"tf = {tf:.1f} mm", color="#10b981", rotation=90, ha="right", va="center", fontsize=8)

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
                color="#374151",
                fontsize=9,
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color="#374151", lw=1.0),
            )

            ax.text(0.0, zB - 0.28 * dim_gap, self.vars["section"].get(), ha="center", va="top", fontsize=10, fontweight="bold")
            ax.text(0.0, zB - 0.52 * dim_gap, f"A = {sec['A']:.0f} mm²", ha="center", va="top", fontsize=8)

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

        def _build_tab_ndc(self):
            self.ndc_text = tk.Text(self.tab_ndc, wrap="word", font=("Consolas", 10), bg="#ffffff", relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.ndc_text.pack(fill="both", expand=True)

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
            pane.add(right, weight=3)

            self.class_text = tk.Text(left, wrap="word", font=("Consolas", 10), width=50, bg="#ffffff", relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.class_text.pack(fill="both", expand=True)

            fig = Figure(figsize=(8, 6), dpi=100)
            self.class_ax = fig.add_subplot(111)
            fig.tight_layout()
            self.class_canvas = FigureCanvasTkAgg(fig, master=right)
            self.class_canvas.get_tk_widget().pack(fill="both", expand=True)
            self.class_fig = fig

        def _build_tab_section(self):
            fig = Figure(figsize=(9, 7), dpi=100)
            self.section_ax = fig.add_subplot(111)
            fig.tight_layout()
            self.section_canvas = FigureCanvasTkAgg(fig, master=self.tab_section)
            self.section_canvas.get_tk_widget().pack(fill="both", expand=True)
            self.section_fig = fig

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

            for i in range(n):
                self.span_vars.append(tk.DoubleVar(value=old_spans[i] if i < len(old_spans) else 6.0))
                self.load_qz_vars.append(tk.DoubleVar(value=old_qz[i] if i < len(old_qz) else DEFAULT_QZ_KN_M))
                self.load_qy_vars.append(tk.DoubleVar(value=old_qy[i] if i < len(old_qy) else DEFAULT_QY_KN_M))
                self.load_mx_vars.append(tk.DoubleVar(value=old_mx[i] if i < len(old_mx) else DEFAULT_MX_KNM_M))
                self.load_my_vars.append(tk.DoubleVar(value=old_my[i] if i < len(old_my) else DEFAULT_MY_KNM_M))
                self.load_mz_vars.append(tk.DoubleVar(value=old_mz[i] if i < len(old_mz) else DEFAULT_MZ_KNM_M))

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

            if not initial:
                self.after(10, self.compute_all)

        def rebuild_support_ui(self, initial=False):
            for w in self.supports_frame.winfo_children():
                w.destroy()

            try:
                n = int(self.vars["n_spans"].get()) + 1
            except Exception:
                n = 2

            old = [{k: sv[k].get() for k in ("ux", "uz", "ry", "uy", "rz", "rx")} for sv in self.support_vars]
            self.support_vars = []

            for i in range(n):
                lf = ttk.LabelFrame(self.supports_frame, text=f"Appui {i}", padding=6)
                lf.grid(row=0, column=i, sticky="nw", padx=4, pady=4)

                default = old[i] if i < len(old) else {"ux": False, "uz": True, "ry": False, "uy": False, "rz": False, "rx": False}
                ux = tk.BooleanVar(value=default["ux"])
                uz = tk.BooleanVar(value=default["uz"])
                ry = tk.BooleanVar(value=default["ry"])
                uy = tk.BooleanVar(value=default["uy"])
                rz = tk.BooleanVar(value=default["rz"])
                rx = tk.BooleanVar(value=default["rx"])

                ttk.Checkbutton(lf, text="ux", variable=ux, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="uz", variable=uz, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="ry", variable=ry, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="uy", variable=uy, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="rz", variable=rz, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="rx", variable=rx, command=self._refresh_input_beam_only).pack(anchor="w")

                self.support_vars.append({"ux": ux, "uz": uz, "ry": ry, "uy": uy, "rz": rz, "rx": rx})

            if not initial:
                self.after(10, self.compute_all)

        def gather_inputs(self):
            spans = [float(v.get()) for v in self.span_vars]
            qz = [float(v.get()) for v in self.load_qz_vars]
            qy = [float(v.get()) for v in self.load_qy_vars]
            mx = [float(v.get()) for v in self.load_mx_vars]
            my = [float(v.get()) for v in self.load_my_vars]
            mz = [float(v.get()) for v in self.load_mz_vars]
            supports = [{k: bool(v[k].get()) for k in ("ux", "uz", "ry", "uy", "rz", "rx")} for v in self.support_vars]
            return spans, qz, qy, mx, my, mz, supports

        def compute_all(self):
            try:
                spans, qz, qy, mx, my, mz, supports = self.gather_inputs()

                if any(L <= 0 for L in spans):
                    raise ValueError("Toutes les portées doivent être positives.")
                if any(not np.isfinite(L) for L in spans):
                    raise ValueError("Les portées doivent être numériques.")
                if any(not np.isfinite(v) for v in qz + qy + mx + my + mz):
                    raise ValueError("Les charges doivent être numériques.")

                if all(not s["uz"] for s in supports) and any(abs(v) > 1e-12 for v in qz + my):
                    raise ValueError("Il faut au moins un blocage uz si des charges qz ou des moments répartis my sont appliqués.")
                if all(not s["uy"] for s in supports) and any(abs(v) > 1e-12 for v in qy + mz):
                    raise ValueError("Il faut au moins un blocage uy si des charges qy ou des moments répartis mz sont appliqués.")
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
                    supports=supports,
                    fy=fy,
                    e_mpa=e_mpa,
                    load_height_mm=float(self.vars["zg_mm"].get()),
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
            spans, qz, qy, mx, my, mz, supports = self.gather_inputs()
            res = self.calc.resistances()
            eff = self.calc.effective_section_properties()

            txt = [
                f"Nombre de travées : {len(spans)}",
                f"Portées [m] : {', '.join(f'{x:.2f} m' for x in spans)}",
                f"Charges qz [kN/m] -> My : {', '.join(f'{q:.2f}' for q in qz)}",
                f"Charges qy [kN/m] -> Mz : {', '.join(f'{q:.2f}' for q in qy)}",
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
            self._draw_beam_input(spans, qz, qy, mx, my, mz, supports)
            self._draw_scheme_section_2d()

        def _refresh_input_beam_only(self):
            try:
                spans, qz, qy, mx, my, mz, supports = self.gather_inputs()
                self._draw_beam_input(spans, qz, qy, mx, my, mz, supports)
                self._draw_scheme_section_2d()
            except Exception:
                pass

        def _draw_beam_input(self, spans, qz, qy, mx, my, mz, supports):
            ax = self.ax_beam_input
            ax.clear()
            ax.set_title("Poutre en cours de définition - vue 3D rotative", pad=10)

            sec = SECTION_CATALOG[self.vars["section"].get()]
            total_L = max(sum(spans), 1.0)
            load_scale = float(self.scheme_load_scale_var.get())
            support_scale = float(self.scheme_support_scale_var.get())

            h_m = sec["h"] / 1000.0
            b_m = sec["b"] / 1000.0
            tw_m = sec["tw"] / 1000.0
            tf_m = sec["tf"] / 1000.0

            yL, yR = -b_m / 2.0, b_m / 2.0
            ywl, ywr = -tw_m / 2.0, tw_m / 2.0
            zT, zB = h_m / 2.0, -h_m / 2.0
            ztf, zbf = zT - tf_m, zB + tf_m

            base = max(total_L, 1.0)

            arrow_h = max(0.030 * base * load_scale, 0.14)
            arrow_y = max(0.030 * base * load_scale, 0.14)
            loop_r = max(0.016 * base * load_scale, 0.08)
            support_h = max(0.018 * base * support_scale, 0.10)
            support_w = max(0.012 * base * support_scale, 0.06)
            label_gap = max(0.015 * base, 0.10)

            x_left = -0.12 * total_L
            x_right = 1.12 * total_L
            x_span = x_right - x_left

            y_half = max(1.8 * b_m, arrow_y * 1.15, loop_r * 1.8, 0.18)
            z_top = zT + max(arrow_h * 1.15, loop_r * 1.2, 0.12)
            z_bot = zB - max(support_h + 0.06, label_gap + 0.04, 0.16)
            z_span = z_top - z_bot

            def draw_segment(x1, y1, z1, x2, y2, z2, **kwargs):
                ax.plot([x1, x2], [y1, y2], [z1, z2], **kwargs)

            def draw_outline_at_x(xc, color="#111827", lw=1.2):
                pts = [
                    (xc, yL, zT), (xc, yR, zT), (xc, yR, ztf), (xc, ywr, ztf),
                    (xc, ywr, zbf), (xc, yR, zbf), (xc, yR, zB), (xc, yL, zB),
                    (xc, yL, zbf), (xc, ywl, zbf), (xc, ywl, ztf), (xc, yL, ztf), (xc, yL, zT)
                ]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                zs = [p[2] for p in pts]
                ax.plot(xs, ys, zs, color=color, lw=lw)

            def draw_profile_along_length(x0, x1):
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

            def draw_support(xnode, s, idx):
                ux, uz, ry, uy, rz, rx = s["ux"], s["uz"], s["ry"], s["uy"], s["rz"], s["rx"]
                z_base = zB - support_h

                if uz and ry:
                    ax.plot(
                        [xnode - support_w, xnode + support_w, xnode + support_w, xnode - support_w, xnode - support_w],
                        [0, 0, 0, 0, 0],
                        [z_base, z_base, z_base + 0.55 * support_h, z_base + 0.55 * support_h, z_base],
                        color="black", lw=1.0
                    )
                elif uz:
                    tri_x = [xnode - support_w, xnode + support_w, xnode, xnode - support_w]
                    tri_y = [0.0, 0.0, 0.0, 0.0]
                    tri_z = [z_base, z_base, zB, z_base]
                    ax.plot(tri_x, tri_y, tri_z, color="black", lw=1.0)
                else:
                    ax.scatter([xnode], [0.0], [z_base], marker="o", s=18, facecolors="white", edgecolors="red", depthshade=False)

                ax.plot([xnode, xnode], [0.0, 0.0], [z_base, zB], color="#6b7280", lw=0.7)

                if ux:
                    ax.plot(
                        [xnode - 0.7 * support_w, xnode - 0.2 * support_w],
                        [0.0, 0.0],
                        [z_base + 0.22 * support_h, z_base + 0.22 * support_h],
                        color="#d62728", lw=0.9
                    )

                if uy:
                    ax.plot(
                        [xnode, xnode],
                        [0.0, 0.7 * support_w],
                        [z_base + 0.08 * support_h, z_base + 0.08 * support_h],
                        color="#f59e0b", lw=0.8
                    )

                if rx:
                    draw_loop((xnode, 0.0, z_base + 0.30 * support_h), "x", True, "#7c3aed", 0.36 * support_w)

                ax.text(
                    xnode, -0.58 * y_half, z_base - 0.045,
                    f"A{idx}\nux:{'✓' if ux else '✗'} uz:{'✓' if uz else '✗'}\nry:{'✓' if ry else '✗'} uy:{'✓' if uy else '✗'}\nrz:{'✓' if rz else '✗'} rx:{'✓' if rx else '✗'}",
                    fontsize=7.5, ha="center", va="top"
                )

            draw_profile_along_length(0.0, total_L)

            xr = x_left + 0.08 * x_span
            yr = -0.72 * y_half
            zr = z_top - 0.18 * z_span

            draw_vector((xr, yr, zr), (0.06 * x_span, 0.0, 0.0), "#d62728", lw=1.3)
            draw_vector((xr, yr, zr), (0.0, 0.22 * y_half, 0.0), "#9467bd", lw=1.3)
            draw_vector((xr, yr, zr), (0.0, 0.0, 0.22 * z_span), "#2ca02c", lw=1.3)

            ax.text(xr + 0.065 * x_span, yr, zr, "x", color="#d62728", fontsize=8.5)
            ax.text(xr, yr + 0.25 * y_half, zr, "y", color="#9467bd", fontsize=8.5)
            ax.text(xr, yr, zr + 0.25 * z_span, "z", color="#2ca02c", fontsize=8.5)

            x = 0.0
            for i, (L, qzi, qyi, mxi, myi, mzi) in enumerate(zip(spans, qz, qy, mx, my, mz), start=1):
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

                ax.text(x + 0.5 * L, 0.0, zB - 0.06, f"L{i} = {L:.2f} m", ha="center", fontsize=8.5)

                if i <= len(spans) - 1:
                    ax.plot(
                        [x + L, x + L],
                        [0, 0],
                        [zB - 0.010, zT + 0.010],
                        color="#9ca3af", ls="--", lw=0.7
                    )

                x += L

            xnode = 0.0
            for i, s in enumerate(supports):
                draw_support(xnode, s, i)
                if i < len(spans):
                    xnode += spans[i]

            ax.set_xlim(x_left, x_right)
            ax.set_ylim(-y_half, y_half)
            ax.set_zlim(z_bot, z_top)

            # Ratio très aplati : la poutre est longue et fine, on écrase les axes y/z
            # pour qu'elle occupe tout l'espace horizontal disponible.
            ax.set_box_aspect((x_span, 0.07 * x_span, 0.06 * x_span))
            ax.view_init(elev=self.beam_view_elev, azim=self.beam_view_azim)
            ax.set_proj_type("persp", focal_length=6.0)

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
            self.ndc_text.delete("1.0", "end")
            self.ndc_text.insert("1.0", self.note_text)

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

            lines = [
                "JUSTIFICATION DE CLASSE",
                "",
                f"epsilon = {c['eps']:.3f}",
                "",
                "Semelle (outstand en flexion):",
                f"c = b/2 - tw/2 - r = {c['c_flange']:.2f} mm",
                f"c/tf = {c['ratio_flange']:.2f}",
                f"Limites: C1={c['limits_flange'][1]:.2f}, C2={c['limits_flange'][2]:.2f}, C3={c['limits_flange'][3]:.2f}",
                f"=> Classe semelle = {c['class_flange']}",
                "",
                "Âme (en flexion pure):",
                f"c = h - 2tf - 2r = {c['c_web']:.2f} mm",
                f"c/tw = {c['ratio_web']:.2f}",
                f"Limites: C1={c['limits_web'][1]:.2f}, C2={c['limits_web'][2]:.2f}, C3={c['limits_web'][3]:.2f}",
                f"=> Classe âme = {c['class_web']}",
                "",
                f"Classe section = max(semelle, âme) = {c['class_section']}",
            ]

            if eff["is_effective"]:
                lines.extend(
                    [
                        "",
                        "SECTION EFFECTIVE CLASSE 4 - axe fort y",
                        f"Aeff = {eff['Aeff_mm2']:.1f} mm2",
                        f"Ieff,y = {eff['Ieff_y_mm4']:.1f} mm4",
                        f"Weff,top = {eff['Weff_top_mm3']:.1f} mm3",
                        f"rho semelle = {eff['rho_flange']:.3f}",
                        f"rho âme = {eff['rho_web']:.3f}",
                    ]
                )

            self.class_text.insert("1.0", "\n".join(lines))

            ax = self.class_ax
            ax.clear()

            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            ax.add_patch(Rectangle((-b / 2, -h / 2), b, tf, facecolor="#dbeafe", edgecolor="black"))
            ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor="#bfdbfe", edgecolor="black"))
            ax.add_patch(Rectangle((-b / 2, h / 2 - tf), b, tf, facecolor="#dbeafe", edgecolor="black"))

            cfl = c["c_flange"]
            cweb = c["c_web"]

            ax.add_patch(Rectangle((tw / 2, h / 2 - tf), cfl, tf, facecolor="#fca5a5", alpha=0.6, edgecolor="red"))
            ax.add_patch(Rectangle((-tw / 2, -cweb / 2), tw, cweb, facecolor="#86efac", alpha=0.6, edgecolor="green"))

            ax.annotate(
                f"c semelle = {cfl:.1f} mm\nclasse {c['class_flange']}",
                xy=(tw / 2 + cfl / 2, h / 2 - tf / 2),
                xytext=(b * 0.15, h * 0.35),
                arrowprops=dict(arrowstyle="->"),
            )
            ax.annotate(
                f"c âme = {cweb:.1f} mm\nclasse {c['class_web']}",
                xy=(0, 0),
                xytext=(-b * 0.75, 0),
                arrowprops=dict(arrowstyle="->"),
            )

            ax.set_title(f"Illustration de classification - {self.vars['section'].get()} (classe {c['class_section']})")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-b, b)
            ax.set_ylim(-h * 0.7, h * 0.7)
            ax.axis("off")
            self.class_canvas.draw_idle()

        def refresh_section_tab(self):
            ax = self.section_ax
            ax.clear()

            sec = SECTION_CATALOG[self.vars["section"].get()]
            h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]

            ax.add_patch(Rectangle((-b / 2, -h / 2), b, tf, facecolor="#cbd5e1", edgecolor="black"))
            ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor="#94a3b8", edgecolor="black"))
            ax.add_patch(Rectangle((-b / 2, h / 2 - tf), b, tf, facecolor="#cbd5e1", edgecolor="black"))

            ax.plot([-b * 0.95, b * 0.95], [0, 0], color="#15803d", lw=1.4, ls="--")
            ax.text(b * 0.98, 8, "Axe y (fort)", color="#15803d", ha="left", va="bottom")

            ax.plot([0, 0], [-h * 0.72, h * 0.72], color="#1d4ed8", lw=1.4, ls="--")
            ax.text(8, h * 0.76, "Axe z (faible)", color="#1d4ed8", va="bottom")

            My = self.major.max_abs_m
            Mz = self.minor.max_abs_m
            Vz = self.major.max_abs_v
            Vy = self.minor.max_abs_v
            Tx = self.torsion.max_abs_t

            stress_scale = b * 0.34
            tri_right = Polygon([(b / 2 + 12, -h / 2), (b / 2 + 12 + stress_scale, -h / 2), (b / 2 + 12, h / 2)], closed=True, facecolor="#fecaca", edgecolor="#b91c1c", alpha=0.85)
            tri_left = Polygon([(-b / 2 - 12, -h / 2), (-b / 2 - 12 - stress_scale, h / 2), (-b / 2 - 12, h / 2)], closed=True, facecolor="#bfdbfe", edgecolor="#1d4ed8", alpha=0.85)
            ax.add_patch(tri_right)
            ax.add_patch(tri_left)
            ax.text(b / 2 + stress_scale * 0.55 + 12, 0, "σx(My)", rotation=90, ha="center", va="center", fontsize=10)

            tauz_width = b * 0.25
            web_poly = Polygon(
                [
                    (-tw / 2 - 18, -h / 2 + tf),
                    (-tw / 2 - 18 - tauz_width, -h / 4),
                    (-tw / 2 - 18 - tauz_width, h / 4),
                    (-tw / 2 - 18, h / 2 - tf),
                ],
                closed=True,
                facecolor="#bbf7d0",
                edgecolor="#15803d",
                alpha=0.85,
            )
            ax.add_patch(web_poly)
            ax.text(-tw / 2 - 18 - tauz_width * 0.55, 0, "τ(Vz)", color="#047857", ha="center", va="center", fontsize=10)

            tauy_height = h * 0.18
            flange_poly = Polygon(
                [
                    (-b / 2, h / 2 + 18),
                    (b / 2, h / 2 + 18),
                    (b / 3, h / 2 + 18 + tauy_height),
                    (-b / 3, h / 2 + 18 + tauy_height),
                ],
                closed=True,
                facecolor="#fde68a",
                edgecolor="#d97706",
                alpha=0.85,
            )
            ax.add_patch(flange_poly)
            ax.text(0, h / 2 + 18 + tauy_height * 0.55, "τ(Vy)", color="#b45309", ha="center", va="center", fontsize=10)

            ax.add_patch(Circle((0, -h * 0.62), h * 0.08, fill=False, edgecolor="#7c3aed", lw=1.8))
            ax.annotate("", xy=(h * 0.04, -h * 0.56), xytext=(h * 0.08, -h * 0.66), arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.3))
            ax.text(h * 0.12, -h * 0.62, "Tx", color="#7c3aed", va="center")

            ax.text(
                b * 1.02,
                h * 0.56,
                f"Efforts internes max\n"
                f"My,Ed = {My:.2f} kNm\n"
                f"Mz,Ed = {Mz:.2f} kNm\n"
                f"Vz,Ed = {Vz:.2f} kN\n"
                f"Vy,Ed = {Vy:.2f} kN\n"
                f"Tx,Ed = {Tx:.2f} kNm\n\n"
                f"Axes cohérents :\n"
                f"- y fort = horizontal\n"
                f"- z faible = vertical",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1"),
                va="top",
            )

            ax.set_title(f"Section - axes principaux et efforts internes - {self.vars['section'].get()}")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-b * 2.0, b * 2.3)
            ax.set_ylim(-h * 0.95, h * 1.15)
            ax.axis("off")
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
                ("Npl,Rd", f"{res['N_Rd_kN']:.1f} kN", "A fy / gammaM0", "EN 1993-1-1 §6.2.4"),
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
