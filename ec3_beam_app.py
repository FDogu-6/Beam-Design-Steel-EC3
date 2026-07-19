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

# UPE, PFC,UPN 
# L, 
SECTION_CATALOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections_catalog.json")

GAMMA_M0 = 1.0
GAMMA_M1 = 1.0
DEFAULT_E_MPA = 210000.0
G_MPA = 81000.0
DEFAULT_FY = 355.0
DEFAULT_Q_KN_M = 25.0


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
class FEMResult:
    x_global: np.ndarray
    n_global: np.ndarray
    v_global: np.ndarray
    m_global: np.ndarray
    w_global_mm: np.ndarray
    reactions_kN: np.ndarray
    end_forces_local: List[np.ndarray]
    support_x: np.ndarray
    span_w_max_mm: List[float]
    span_x_ranges: List[Tuple[float, float]]
    max_abs_m: float
    max_abs_v: float
    max_abs_n: float
    max_abs_defl_mm: float


class EC3BeamCalculator:
    def __init__(
        self,
        section_name: str,
        lengths_m: List[float],
        loads_kNm: List[float],
        fy: float = DEFAULT_FY,
        e_mpa: float = DEFAULT_E_MPA,
        left_fixed: bool = False,
        right_fixed: bool = False,
        load_height_mm: float = 0.0,
    ):
        self.section_name = section_name
        self.sec = SECTION_CATALOG[section_name]
        self.lengths_m = lengths_m
        self.loads_kNm = loads_kNm
        self.fy = fy
        self.e_mpa = e_mpa
        self.left_fixed = left_fixed
        self.right_fixed = right_fixed
        self.load_height_mm = load_height_mm
        self.eps = math.sqrt(235.0 / fy)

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

        y_top_flange = h / 2.0 - tf / 2.0
        y_web_top = h / 2.0 - tf
        y_bot_flange = -h / 2.0 + tf / 2.0
        y_web_centroid = y_web_top - beff_web / 2.0

        A_top = b_eff_top * tf
        A_web_c = tw * beff_web
        A_bot = b_bot * tf
        A_web_t = tw * (hw - bc_web)

        y_web_t_centroid = (-h / 2.0 + tf) + (hw - bc_web) / 2.0

        areas = np.array([A_top, A_web_c, A_bot, A_web_t], dtype=float)
        ys = np.array([y_top_flange, y_web_centroid, y_bot_flange, y_web_t_centroid], dtype=float)

        Aeff = float(np.sum(areas))
        yG = float(np.sum(areas * ys) / Aeff)

        I_top = b_eff_top * tf ** 3 / 12.0 + A_top * (y_top_flange - yG) ** 2
        I_web_c = tw * beff_web ** 3 / 12.0 + A_web_c * (y_web_centroid - yG) ** 2
        I_bot = b_bot * tf ** 3 / 12.0 + A_bot * (y_bot_flange - yG) ** 2
        I_web_t = tw * (hw - bc_web) ** 3 / 12.0 + A_web_t * (y_web_t_centroid - yG) ** 2

        Ieff_y = float(I_top + I_web_c + I_bot + I_web_t)
        y_top_ext = h / 2.0 - yG
        y_bot_ext = yG + h / 2.0
        Weff_top = Ieff_y / max(y_top_ext, 1e-9)
        Weff_bot = Ieff_y / max(y_bot_ext, 1e-9)

        return {
            "Aeff_mm2": Aeff,
            "Ieff_y_mm4": Ieff_y,
            "Weff_top_mm3": Weff_top,
            "Weff_bot_mm3": Weff_bot,
            "yG_eff_mm": yG,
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
            W = sec["Wpl"]
            moment_label = "Mpl,Rd"
        elif cls == 3:
            W = sec["Wel"]
            moment_label = "Mel,Rd"
        else:
            W = eff["Weff_top_mm3"]
            moment_label = "Meff,Rd"

        return {
            "M_Rd_kNm": W * self.fy / GAMMA_M0 / 1e6,
            "V_Rd_kN": sec["Av"] * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3,
            "N_Rd_kN": sec["A"] * self.fy / GAMMA_M0 / 1e3,
            "moment_label": moment_label,
            "W_used_mm3": W,
            "effective": eff,
        }

    @staticmethod
    def _interpolate_linear(x: float, xs: List[float], ys: List[float]) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= x <= xs[i + 1]:
                t = (x - xs[i]) / (xs[i + 1] - xs[i])
                return ys[i] + t * (ys[i + 1] - ys[i])
        return ys[-1]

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

        # Approximation for combined end moments + UDL:
        # C1 from end-moment Eq. (2); C2/C3 from Table 2 UDL row.
        # This keeps the general Mcr formula active without inventing digitized curves.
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

    def ltb_sn003(self, fem: FEMResult) -> Dict[str, object]:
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

        Iz = sec["Iz"]
        It = sec["It"]
        Iw = sec["Iw"]
        alpha_lt = curve["alpha_lt"]
        kz = curve["kz"]
        kw = curve["kw"]

        # For IPE sections used here: bi-symmetric sections -> psi_f = 0 and zj = 0
        zj_mm = 0.0
        x = fem.x_global
        m = fem.m_global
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
            q = self.loads_kNm[i]

            coeffs = self._ltb_load_case_coeffs(q=q, L_m=L_m, M0=M0, M4=M4)
            C1 = coeffs["C1"]
            C2 = coeffs["C2"]
            C3 = coeffs["C3"]
            zg_mm = self.load_height_mm

            prefactor = C1 * (math.pi ** 2 * self.e_mpa * Iz) / ((kz * L_mm) ** 2)
            sqrt_term = ((kz / kw) ** 2) * (Iw / Iz) + (((kz * L_mm) ** 2) * G_MPA * It) / (math.pi ** 2 * self.e_mpa * Iz) + (C2 * zg_mm - C3 * zj_mm) ** 2
            mcr_nmm = prefactor * (math.sqrt(max(sqrt_term, 1e-18)) - (C2 * zg_mm - C3 * zj_mm))

            lambda_lt = math.sqrt(max(W * self.fy / max(mcr_nmm, 1e-9), 1e-12))
            phi_lt = 0.5 * (1.0 + alpha_lt * (lambda_lt - 0.2) + lambda_lt ** 2)
            chi_lt = min(1.0, 1.0 / (phi_lt + math.sqrt(max(phi_lt ** 2 - lambda_lt ** 2, 1e-12))))
            mb_rd_knm = chi_lt * W * self.fy / GAMMA_M1 / 1e6
            ratio = 0.0 if mb_rd_knm <= 1e-12 else med_span / mb_rd_knm

            detail = {
                "span": i + 1,
                "L_m": L_m,
                "q_kNm": self.loads_kNm[i],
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
                "Pour les cas combinés end moments + UDL, les figures du document donnent les coefficients sous forme graphique ; "
                "l'application utilise ici une approximation explicite et l'indique dans le détail de la travée."
            ),
        }

    def run_fem(self) -> FEMResult:
        n_elem = len(self.lengths_m)
        n_nodes = n_elem + 1
        dof = 2 * n_nodes

        K = np.zeros((dof, dof), dtype=float)
        F = np.zeros(dof, dtype=float)
        end_forces = []

        EI = self.e_mpa * self.sec["Iy"]

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            q = self.loads_kNm[e]

            ke = EI / (L ** 3) * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
                ],
                dtype=float,
            )
            fe = np.array(
                [
                    -q * L / 2.0,
                    -q * L ** 2 / 12.0,
                    -q * L / 2.0,
                    q * L ** 2 / 12.0,
                ],
                dtype=float,
            )

            idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            for i in range(4):
                F[idx[i]] += fe[i]
                for j in range(4):
                    K[idx[i], idx[j]] += ke[i, j]

        restrained = [2 * node for node in range(n_nodes)]
        if self.left_fixed:
            restrained.append(1)
        if self.right_fixed:
            restrained.append(2 * (n_nodes - 1) + 1)

        restrained = sorted(set(restrained))
        free = [i for i in range(dof) if i not in restrained]

        Kff = K[np.ix_(free, free)]
        Ff = F[free]
        uf = np.linalg.solve(Kff, Ff) if len(free) else np.array([])
        U = np.zeros(dof, dtype=float)
        U[free] = uf
        reactions = K @ U - F

        x_list, n_list, v_list, m_list, w_list = [], [], [], [], []
        span_w_max_mm: List[float] = []
        span_x_ranges: List[Tuple[float, float]] = []

        cumulative_x = 0.0
        max_m = max_v = max_n = max_w = 0.0

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            q = self.loads_kNm[e]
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
            fe = np.array(
                [
                    -q * L / 2.0,
                    -q * L ** 2 / 12.0,
                    -q * L / 2.0,
                    q * L ** 2 / 12.0,
                ],
                dtype=float,
            )
            endf = ke @ ue - fe
            end_forces.append(endf)

            npts = max(60, int(L_m * 40))
            xs = np.linspace(0.0, L, npts)

            V1 = endf[0] / 1000.0
            M1 = -endf[1] / 1e6
            v1, th1, v2, th2 = ue

            xi = xs / L
            N1 = 1 - 3 * xi ** 2 + 2 * xi ** 3
            N2 = L * (xi - 2 * xi ** 2 + xi ** 3)
            N3 = 3 * xi ** 2 - 2 * xi ** 3
            N4 = L * (-xi ** 2 + xi ** 3)
            wloc = N1 * v1 + N2 * th1 + N3 * v2 + N4 * th2

            V = V1 - q * xs / 1000.0
            M = M1 + V1 * xs / 1000.0 - q * (xs / 1000.0) ** 2 / 2.0
            N = np.zeros_like(xs)

            x_global = cumulative_x + xs / 1000.0

            span_w_max = float(np.max(np.abs(wloc)))
            span_w_max_mm.append(span_w_max)
            span_x_ranges.append((cumulative_x, cumulative_x + L_m))

            if e > 0:
                x_global = x_global[1:]
                N = N[1:]
                V = V[1:]
                M = M[1:]
                wloc = wloc[1:]

            x_list.append(x_global)
            n_list.append(N)
            v_list.append(V)
            m_list.append(M)
            w_list.append(wloc)

            cumulative_x += L_m
            max_m = max(max_m, float(np.max(np.abs(M))))
            max_v = max(max_v, float(np.max(np.abs(V))))
            max_n = max(max_n, float(np.max(np.abs(N))))
            max_w = max(max_w, span_w_max)

        support_x = np.cumsum([0.0] + self.lengths_m)

        return FEMResult(
            x_global=np.concatenate(x_list),
            n_global=np.concatenate(n_list),
            v_global=np.concatenate(v_list),
            m_global=np.concatenate(m_list),
            w_global_mm=np.concatenate(w_list),
            reactions_kN=np.array([reactions[2 * i] / 1000.0 for i in range(n_nodes)]),
            end_forces_local=end_forces,
            support_x=np.array(support_x),
            span_w_max_mm=span_w_max_mm,
            span_x_ranges=span_x_ranges,
            max_abs_m=max_m,
            max_abs_v=max_v,
            max_abs_n=max_n,
            max_abs_defl_mm=max_w,
        )

    def checks(self, fem: FEMResult):
        cls = self.classify_section()
        res = self.resistances()
        ltb = self.ltb_sn003(fem)

        span_deflection_checks = []
        worst_defl_ratio = -1.0
        worst_span = None

        for i, (L_m, wmax) in enumerate(zip(self.lengths_m, fem.span_w_max_mm), start=1):
            wlim = L_m * 1000.0 / 300.0
            ratio = 0.0 if wlim <= 1e-12 else wmax / wlim
            item = {
                "span": i,
                "L_m": L_m,
                "wmax_mm": wmax,
                "wlim_mm": wlim,
                "ratio": ratio,
                "ok": ratio <= 1.0,
            }
            span_deflection_checks.append(item)
            if ratio > worst_defl_ratio:
                worst_defl_ratio = ratio
                worst_span = item

        checks = [
            CheckResult("Classe de section", cls["class_section"] / 4.0, True, f"Classe = {cls['class_section']}"),
            CheckResult(
                f"Flexion ({res['moment_label']})",
                fem.max_abs_m / res["M_Rd_kNm"] if res["M_Rd_kNm"] else 0.0,
                fem.max_abs_m <= res["M_Rd_kNm"],
                f"MEd = {fem.max_abs_m:.2f} kNm ; MRd = {res['M_Rd_kNm']:.2f} kNm",
            ),
            CheckResult(
                "Cisaillement",
                fem.max_abs_v / res["V_Rd_kN"] if res["V_Rd_kN"] else 0.0,
                fem.max_abs_v <= res["V_Rd_kN"],
                f"VEd = {fem.max_abs_v:.2f} kN ; VRd = {res['V_Rd_kN']:.2f} kN",
            ),
            CheckResult(
                "Déformation ELS par travée",
                worst_span["ratio"] if worst_span else 0.0,
                bool(worst_span["ok"]) if worst_span else True,
                (
                    f"Travée critique = {worst_span['span']} ; "
                    f"wmax = {worst_span['wmax_mm']:.2f} mm ; "
                    f"wlim = L/300 = {worst_span['wlim_mm']:.2f} mm"
                    if worst_span
                    else "Aucune travée"
                ),
            ),
            CheckResult(
                "Déversement",
                ltb["overall"]["ratio"],
                ltb["overall"]["ok"],
                (
                    f"Travée critique = {ltb['overall']['span']} ; "
                    f"MEd = {ltb['overall']['MEd_span_kNm']:.2f} kNm ; "
                    f"Mb,Rd = {ltb['overall']['Mb_Rd_kNm']:.2f} kNm"
                ),
            ),
        ]
        return checks, span_deflection_checks, ltb

    def note_de_calcul(
        self,
        fem: FEMResult,
        checks: List[CheckResult],
        span_deflection_checks: List[dict],
        ltb: dict,
    ) -> str:
        cls = self.classify_section()
        res = self.resistances()
        eff = self.effective_section_properties()

        lines = []
        lines.append("NOTE DE CALCUL - EC3 poutre acier")
        lines.append("")
        lines.append(f"Section choisie : {self.section_name}")
        lines.append(
            f"Acier : fy = {self.fy:.1f} MPa ; E = {self.e_mpa:.0f} MPa ; "
            f"gamma_M0 = {GAMMA_M0:.2f} ; gamma_M1 = {GAMMA_M1:.2f}"
        )
        lines.append(f"Travées : {len(self.lengths_m)} ; portées = {', '.join(f'{x:.2f} m' for x in self.lengths_m)}")
        lines.append(f"Charges uniformes : {', '.join(f'{q:.2f} kN/m' for q in self.loads_kNm)}")
        lines.append("")
        lines.append("1) CLASSIFICATION")
        lines.append(f"epsilon = {cls['eps']:.3f}")
        lines.append(f"Classe section = {cls['class_section']}")
        lines.append("")
        lines.append("2) RESISTANCES")
        lines.append(f"{res['moment_label']} = {res['M_Rd_kNm']:.2f} kNm")
        lines.append(f"Vpl,Rd = {res['V_Rd_kN']:.2f} kN")
        lines.append(f"Npl,Rd = {res['N_Rd_kN']:.2f} kN")
        if eff["is_effective"]:
            lines.append("Section effective classe 4 :")
            lines.append(f"Aeff = {eff['Aeff_mm2']:.1f} mm2")
            lines.append(f"Ieff,y = {eff['Ieff_y_mm4']:.1f} mm4")
            lines.append(f"Weff,top = {eff['Weff_top_mm3']:.1f} mm3")
        lines.append("")
        lines.append("3) EFFORTS FEM")
        lines.append(f"NEd,max = {fem.max_abs_n:.2f} kN")
        lines.append(f"VEd,max = {fem.max_abs_v:.2f} kN")
        lines.append(f"MEd,max = {fem.max_abs_m:.2f} kNm")
        lines.append(f"wmax global = {fem.max_abs_defl_mm:.2f} mm")
        lines.append("")
        lines.append("4) DEVERSEMENT")
        lines.append(ltb["note"])
        lines.append(
            f"Courbe LT = {ltb['curve']['curve_name']} ; "
            f"alpha_LT = {ltb['curve']['alpha_lt']:.2f} ; "
            f"h/b = {ltb['curve']['h_over_b']:.3f}"
        )
        for d in ltb["spans"]:
            lines.append(
                f"Travée {d['span']} : Mcr = {d['Mcr_kNm']:.2f} kNm ; "
                f"lambda_LT = {d['lambda_lt']:.3f} ; "
                f"chi_LT = {d['chi_lt']:.3f} ; "
                f"Mb,Rd = {d['Mb_Rd_kNm']:.2f} kNm ; "
                f"taux = {d['ratio']:.3f}"
            )
        lines.append("")
        lines.append("5) ELS")
        for d in span_deflection_checks:
            lines.append(
                f"Travée {d['span']} : wmax = {d['wmax_mm']:.2f} mm ; "
                f"wlim = {d['wlim_mm']:.2f} mm ; taux = {d['ratio']:.3f} ; "
                f"{'OK' if d['ok'] else 'NOK'}"
            )
        lines.append("")
        lines.append("6) SYNTHESE")
        for chk in checks:
            lines.append(f"- {chk.name}: {'OK' if chk.ok else 'NOK'} ; taux = {chk.ratio:.3f} ; {chk.detail}")
        return "\n".join(lines)


if __name__ == "__main__":
    class EC3BeamApp(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Poutre acier selon Eurocode 3")
            self.geometry("1540x980")
            self.minsize(1360, 860)

            self.support_vars: List[Dict[str, tk.BooleanVar]] = []
            self.vars = {
                "section": tk.StringVar(value=list(SECTION_CATALOG.keys())[0]),
                "fy": tk.DoubleVar(value=355.0),
                "E_mpa": tk.DoubleVar(value=DEFAULT_E_MPA),
                "zg_mm": tk.DoubleVar(value=0.0),
                "n_spans": tk.IntVar(value=2),
            }
            self.span_vars: List[tk.DoubleVar] = []
            self.load_vars: List[tk.DoubleVar] = []

            self.calc: Optional[EC3BeamCalculator] = None
            self.fem: Optional[FEMResult] = None
            self.checks_data: Optional[List[CheckResult]] = None
            self.note_text = ""
            self.class_data = None
            self.ltb = None
            self.span_deflection_checks = []
            self.current_supports = []

            self._build_ui()
            self._rebuild_span_load_ui(initial=True)
            self.rebuild_support_ui(initial=True)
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
            self.nb.add(self.tab_mnv, text="2. MNV")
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

            for c in range(4):
                grid.columnconfigure(c, weight=1 if c < 2 else 2)
            for r in range(3):
                grid.rowconfigure(r, weight=1)

            col0_top = ttk.Frame(grid)
            col0_top.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
            col1_top = ttk.Frame(grid)
            col1_top.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
            col01_bottom = ttk.Frame(grid)
            col01_bottom.grid(row=1, column=0, columnspan=2, rowspan=2, sticky="nsew", padx=6, pady=6)
            right_top = ttk.Frame(grid)
            right_top.grid(row=0, column=2, columnspan=2, sticky="nsew", padx=6, pady=6)
            right_bottom = ttk.Frame(grid)
            right_bottom.grid(row=1, column=2, columnspan=2, rowspan=2, sticky="nsew", padx=6, pady=6)

            self.lf_beam = ttk.LabelFrame(col0_top, text="Poutre acier", padding=8)
            self.lf_beam.pack(fill="x", padx=4, pady=4)

            self.supports_frame = ttk.LabelFrame(col0_top, text="Conditions d'appuis (X, Y, Z)", padding=8)
            self.supports_frame.pack(fill="x", padx=4, pady=4)

            self.lf_section = ttk.LabelFrame(col1_top, text="Section", padding=8)
            self.lf_section.pack(fill="x", padx=4, pady=4)

            self.lf_material = ttk.LabelFrame(col1_top, text="Matériau / hypothèses", padding=8)
            self.lf_material.pack(fill="both", expand=True, padx=4, pady=4)

            syn_frame = ttk.LabelFrame(col01_bottom, text="Synthèse rapide", padding=8)
            syn_frame.pack(fill="both", expand=True, padx=4, pady=4)

            lf_beam_draw = ttk.LabelFrame(right_top, text="Schéma poutre + appuis", padding=6)
            lf_beam_draw.pack(fill="both", expand=True, padx=4, pady=4)

            lf_input_detail = ttk.LabelFrame(right_bottom, text="Données d'entrée de calcul", padding=6)
            lf_input_detail.pack(fill="both", expand=True, padx=4, pady=4)

            ttk.Label(self.lf_beam, text="Nombre de travées").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            nspin = ttk.Spinbox(self.lf_beam, from_=1, to=6, textvariable=self.vars["n_spans"], width=8, command=self._on_n_spans_change)
            nspin.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            self.vars["n_spans"].trace_add("write", self._on_n_spans_change)

            self.spans_loads_holder = ttk.Frame(self.lf_beam)
            self.spans_loads_holder.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=2, pady=(8, 4))

            ttk.Label(self.lf_section, text="Profil catalogue").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            sec_combo = ttk.Combobox(self.lf_section, textvariable=self.vars["section"], values=list(SECTION_CATALOG.keys()), state="readonly", width=12)
            sec_combo.grid(row=0, column=1, sticky="w", padx=4, pady=4)
            sec_combo.bind("<<ComboboxSelected>>", lambda e: self.compute_all())

            ttk.Label(self.lf_material, text="fy [MPa]").grid(row=0, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["fy"], width=10).grid(row=0, column=1, sticky="w", padx=4, pady=4)

            ttk.Label(self.lf_material, text="E [MPa]").grid(row=1, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["E_mpa"], width=10).grid(row=1, column=1, sticky="w", padx=4, pady=4)

            ttk.Label(self.lf_material, text="Catalogue sections : JSON local du dossier").grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="z_g = z_a - z_s [mm]").grid(row=3, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(self.lf_material, textvariable=self.vars["zg_mm"], width=10).grid(row=3, column=1, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="Classe 4 : propriétés effectives en flexion majeure").grid(row=4, column=0, columnspan=2, sticky="w", padx=4, pady=4)
            ttk.Label(self.lf_material, text="Déversement : Mcr formule générale bi-symétrique").grid(row=5, column=0, columnspan=2, sticky="w", padx=4, pady=4)

            self.fig_beam_input = Figure(figsize=(10.5, 3.6), dpi=100)
            self.ax_beam_input = self.fig_beam_input.add_subplot(111)
            self.canvas_beam_input = FigureCanvasTkAgg(self.fig_beam_input, master=lf_beam_draw)
            self.canvas_beam_input.get_tk_widget().pack(fill="both", expand=True)

            self.input_detail_text = tk.Text(lf_input_detail, wrap="word", font=("Consolas", 10), bg="#ffffff", relief="flat", highlightthickness=1, highlightbackground="#d0d0d0")
            self.input_detail_text.pack(fill="both", expand=True)

            self.summary_container = ttk.Frame(syn_frame)
            self.summary_container.pack(fill="both", expand=True)

        def _build_tab_mnv(self):
            fig = Figure(figsize=(11, 8), dpi=100)
            self.axN = fig.add_subplot(411)
            self.axV = fig.add_subplot(412)
            self.axM = fig.add_subplot(413)
            self.axW = fig.add_subplot(414)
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

            self.reference_tree.column("#0", width=180, anchor="w")
            self.reference_tree.column("resultat", width=170, anchor="w")
            self.reference_tree.column("formule", width=470, anchor="w")
            self.reference_tree.column("reference", width=210, anchor="w")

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
            old_loads = [v.get() for v in self.load_vars]

            for w in self.spans_loads_holder.winfo_children():
                w.destroy()

            self.span_vars = []
            self.load_vars = []

            for i in range(n):
                card = ttk.LabelFrame(self.spans_loads_holder, text=f"Travée {i + 1}", padding=6)
                card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)

                vL = tk.DoubleVar(value=old_spans[i] if i < len(old_spans) else 6.0)
                vq = tk.DoubleVar(value=old_loads[i] if i < len(old_loads) else DEFAULT_Q_KN_M)

                self.span_vars.append(vL)
                self.load_vars.append(vq)

                ttk.Label(card, text="L [m]").grid(row=0, column=0, sticky="w", padx=2, pady=2)
                ttk.Entry(card, textvariable=vL, width=8).grid(row=0, column=1, sticky="w", padx=2, pady=2)

                ttk.Label(card, text="q [kN/m]").grid(row=1, column=0, sticky="w", padx=2, pady=2)
                ttk.Entry(card, textvariable=vq, width=8).grid(row=1, column=1, sticky="w", padx=2, pady=2)

            if not initial:
                self.after(10, self.compute_all)

        def rebuild_support_ui(self, initial=False):
            for w in self.supports_frame.winfo_children():
                w.destroy()

            try:
                n = int(self.vars["n_spans"].get()) + 1
            except Exception:
                n = 2

            old = [{k: sv[k].get() for k in ("x", "y", "z")} for sv in self.support_vars]
            self.support_vars = []

            for i in range(n):
                lf = ttk.LabelFrame(self.supports_frame, text=f"Appui {i}", padding=6)
                lf.grid(row=0, column=i, sticky="nw", padx=4, pady=4)

                default = old[i] if i < len(old) else {"x": False, "y": True, "z": False}
                vx = tk.BooleanVar(value=default["x"])
                vy = tk.BooleanVar(value=default["y"])
                vz = tk.BooleanVar(value=default["z"])

                ttk.Checkbutton(lf, text="X", variable=vx, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="Y", variable=vy, command=self._refresh_input_beam_only).pack(anchor="w")
                ttk.Checkbutton(lf, text="Z", variable=vz, command=self._refresh_input_beam_only).pack(anchor="w")

                self.support_vars.append({"x": vx, "y": vy, "z": vz})

            if not initial:
                self.after(10, self.compute_all)

        def gather_inputs(self):
            spans = [float(v.get()) for v in self.span_vars]
            loads = [float(v.get()) for v in self.load_vars]
            supports = [{k: bool(v[k].get()) for k in ("x", "y", "z")} for v in self.support_vars]
            return spans, loads, supports

        def compute_all(self):
            try:
                spans, loads, supports = self.gather_inputs()

                if any(L <= 0 for L in spans):
                    raise ValueError("Toutes les portées doivent être positives.")
                if any(not np.isfinite(L) for L in spans):
                    raise ValueError("Les portées doivent être numériques.")
                if any(not np.isfinite(q) for q in loads):
                    raise ValueError("Les charges doivent être numériques.")
                if not any(s["y"] for s in supports):
                    raise ValueError("Au moins un appui doit bloquer Y.")

                fy = float(self.vars["fy"].get())
                e_mpa = float(self.vars["E_mpa"].get())
                if fy <= 0:
                    raise ValueError("fy doit être strictement positif.")
                if e_mpa <= 0:
                    raise ValueError("E doit être strictement positif.")

                self.calc = EC3BeamCalculator(
                    section_name=self.vars["section"].get(),
                    lengths_m=spans,
                    loads_kNm=loads,
                    fy=fy,
                    e_mpa=e_mpa,
                    left_fixed=supports[0]["z"],
                    right_fixed=supports[-1]["z"],
                    load_height_mm=float(self.vars["zg_mm"].get()),
                )
                self.class_data = self.calc.classify_section()
                self.fem = self.calc.run_fem()
                self.checks_data, self.span_deflection_checks, self.ltb = self.calc.checks(self.fem)
                self.note_text = self.calc.note_de_calcul(self.fem, self.checks_data, self.span_deflection_checks, self.ltb)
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
            spans, loads, supports = self.gather_inputs()
            res = self.calc.resistances()
            eff = self.calc.effective_section_properties()

            scheme = (
                "isostatique"
                if len(spans) == 1 and not supports[0]["z"] and not supports[-1]["z"]
                else "hyperstatique / continu"
            )

            txt = [
                f"Schéma : {scheme}",
                f"Nombre de travées : {len(spans)}",
                f"Portées [m] : {', '.join(f'{x:.2f} m' for x in spans)}",
                f"Charges q [kN/m] : {', '.join(f'{q:.2f}' for q in loads)}",
                f"Section : {self.vars['section'].get()} ; fy = {self.vars['fy'].get():.1f} MPa ; E = {self.vars['E_mpa'].get():.1f} MPa ; z_g = {self.vars['zg_mm'].get():.1f} mm",
                "",
                "Propriétés du profil",
            ]
            for key in ["h", "b", "tw", "tf", "r", "A", "Av", "Iy", "Wel", "Wpl", "Iz", "It", "Iw"]:
                txt.append(f"- {key:<4} = {sec[key]}")

            txt.append("")
            txt.append(
                f"Max FEM : N={self.fem.max_abs_n:.2f} kN ; "
                f"V={self.fem.max_abs_v:.2f} kN ; "
                f"M={self.fem.max_abs_m:.2f} kNm ; "
                f"w={self.fem.max_abs_defl_mm:.2f} mm"
            )
            txt.append(f"Moment résistant utilisé : {res['moment_label']} = {res['M_Rd_kNm']:.2f} kNm")
            txt.append(f"Courbe LT utilisée : {self.ltb['curve']['curve_name']} (alphaLT = {self.ltb['curve']['alpha_lt']:.2f})")

            if eff["is_effective"]:
                txt.extend(
                    [
                        "",
                        "Section effective classe 4",
                        f"- Aeff = {eff['Aeff_mm2']:.1f} mm2",
                        f"- Ieff,y = {eff['Ieff_y_mm4']:.1f} mm4",
                        f"- Weff,top = {eff['Weff_top_mm3']:.1f} mm3",
                        f"- rho semelle = {eff['rho_flange']:.3f}",
                        f"- rho âme = {eff['rho_web']:.3f}",
                    ]
                )

            txt.append("")
            txt.append("Flèches par travée")
            for d in self.span_deflection_checks:
                txt.append(
                    f"- Travée {d['span']} : "
                    f"wmax={d['wmax_mm']:.2f} mm ; "
                    f"wlim={d['wlim_mm']:.2f} mm ; "
                    f"taux={d['ratio']:.3f}"
                )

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

            self._draw_beam_input(spans, loads, supports)

        def _refresh_input_beam_only(self):
            try:
                spans, loads, supports = self.gather_inputs()
                self._draw_beam_input(spans, loads, supports)
            except Exception:
                pass

        def _draw_beam_input(self, spans, loads, supports):
            ax = self.ax_beam_input
            ax.clear()
            ax.set_title("Poutre en cours de définition")
            ax.axis("off")

            total_L = sum(spans)
            ax.plot([0, total_L], [0, 0], lw=4, color="black")

            x0 = -0.8
            y0 = 0.7
            alen = max(total_L * 0.12, 0.8)
            ax.annotate("", xy=(x0 + alen, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.6, color="tab:red"))
            ax.annotate("", xy=(x0, y0 + 0.40), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.6, color="tab:green"))
            ax.text(x0 + alen + 0.06, y0, "x", color="tab:red", va="center")
            ax.text(x0, y0 + 0.48, "y", color="tab:green", ha="center")
            ax.text(x0 + 0.24, y0 - 0.18, "⊙ z", color="tab:purple", va="center")

            x = 0.0
            for i, (L, q) in enumerate(zip(spans, loads)):
                for xa in np.linspace(x + 0.12 * L, x + 0.88 * L, 7):
                    ax.arrow(xa, 0.55, 0, -0.34, head_width=max(total_L / 120, 0.06), head_length=0.08, length_includes_head=True, color="tab:blue")
                ax.text(x + 0.5 * L, 0.63, f"q{i + 1} = {q:.1f} kN/m", ha="center", fontsize=9, color="tab:blue")
                if i < len(spans) - 1:
                    ax.axvline(x + L, color="#9ca3af", ls="--", lw=0.8)
                ax.text(x + 0.5 * L, -0.48, f"L{i + 1} = {L:.2f} m", ha="center", fontsize=9)
                x += L

            xnode = 0.0
            for i, s in enumerate(supports):
                xb, yb, zb = s["x"], s["y"], s["z"]

                if xb and yb and zb:
                    ax.add_patch(Rectangle((xnode - 0.11, -0.22), 0.22, 0.22, fill=False, lw=1.8))
                elif xb and yb:
                    tri = Polygon([[xnode - 0.18, -0.22], [xnode + 0.18, -0.22], [xnode, -0.02]], closed=True, fill=False, lw=1.8)
                    ax.add_patch(tri)
                elif yb and not xb and not zb:
                    ax.add_patch(Circle((xnode, -0.12), 0.09, fill=False, lw=1.8))
                elif yb and zb and not xb:
                    ax.add_patch(Rectangle((xnode - 0.10, -0.22), 0.20, 0.20, fill=False, lw=1.7))
                elif zb and not xb and not yb:
                    ax.add_patch(Circle((xnode, -0.12), 0.08, fill=False, lw=1.7))
                else:
                    ax.plot([xnode], [-0.12], marker="o", mfc="white", mec="red", ms=6)

                ax.text(
                    xnode,
                    -0.70,
                    f"A{i}\nX:{'✓' if xb else '✗'} Y:{'✓' if yb else '✗'} Z:{'✓' if zb else '✗'}",
                    ha="center",
                    va="top",
                    fontsize=8,
                )

                if i < len(spans):
                    xnode += spans[i]

            ax.set_xlim(-1.2, total_L + 0.5)
            ax.set_ylim(-1.0, 1.0)
            self.canvas_beam_input.draw_idle()

        def refresh_mnv_tab(self):
            x = self.fem.x_global
            for ax in [self.axN, self.axV, self.axM, self.axW]:
                ax.clear()
                for sx in self.fem.support_x:
                    ax.axvline(sx, color="#9ca3af", lw=0.8, ls="--")
                ax.grid(True, alpha=0.3)

            self.axN.plot(x, self.fem.n_global, lw=2)
            self.axN.fill_between(x, 0, self.fem.n_global, alpha=0.15)
            self.axN.set_ylabel("N [kN]")
            self.axN.set_title("Courbes MNV + déformée (FEM)")

            self.axV.plot(x, self.fem.v_global, lw=2)
            self.axV.fill_between(x, 0, self.fem.v_global, alpha=0.15)
            self.axV.set_ylabel("V [kN]")

            self.axM.plot(x, self.fem.m_global, lw=2)
            self.axM.fill_between(x, 0, self.fem.m_global, alpha=0.15)
            self.axM.set_ylabel("M [kNm]")

            self.axW.plot(x, self.fem.w_global_mm, lw=2)
            self.axW.fill_between(x, 0, self.fem.w_global_mm, alpha=0.15)
            self.axW.set_ylabel("w [mm]")
            self.axW.set_xlabel("x [m]")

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
            txt.append(f"MEd = {overall['MEd_span_kNm']:.2f} kNm")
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
                    f"Travée {d['span']} : "
                    f"Mcr={d['Mcr_kNm']:.2f} kNm ; "
                    f"lambdaLT={d['lambda_lt']:.3f} ; "
                    f"chiLT={d['chi_lt']:.3f} ; "
                    f"Mb,Rd={d['Mb_Rd_kNm']:.2f} kNm"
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
                        "SECTION EFFECTIVE CLASSE 4",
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
            x0, y0 = -b / 2, -h / 2

            ax.add_patch(Rectangle((x0, y0), b, tf, facecolor="#dbeafe", edgecolor="black"))
            ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor="#bfdbfe", edgecolor="black"))
            ax.add_patch(Rectangle((x0, h / 2 - tf), b, tf, facecolor="#dbeafe", edgecolor="black"))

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

            ax.plot([0, 0], [-h * 0.72, h * 0.72], color="#15803d", lw=1.4, ls="--")
            ax.plot([-b * 0.95, b * 0.95], [0, 0], color="#1d4ed8", lw=1.4, ls="--")
            ax.text(8, h * 0.76, "Axe Y (majeur)", color="#15803d", va="bottom")
            ax.text(b * 0.98, 8, "Axe Z (mineur)", color="#1d4ed8", ha="left", va="bottom")

            M = self.fem.max_abs_m
            V = self.fem.max_abs_v
            N = self.fem.max_abs_n

            stress_scale = b * 0.34
            tri_right = Polygon([(b / 2 + 12, -h / 2), (b / 2 + 12 + stress_scale, -h / 2), (b / 2 + 12, h / 2)], closed=True, facecolor="#fecaca", edgecolor="#b91c1c", alpha=0.85)
            tri_left = Polygon([(-b / 2 - 12, -h / 2), (-b / 2 - 12 - stress_scale, h / 2), (-b / 2 - 12, h / 2)], closed=True, facecolor="#bfdbfe", edgecolor="#1d4ed8", alpha=0.85)
            ax.add_patch(tri_right)
            ax.add_patch(tri_left)
            ax.text(b / 2 + stress_scale * 0.55 + 12, 0, "σx(My)", rotation=90, ha="center", va="center", fontsize=10)

            y_vals = np.linspace(-h / 2 + tf * 0.75, h / 2 - tf * 0.75, 17)
            web_half = tw / 2
            tau_max_width = b * 0.34
            tau_widths = tau_max_width * np.sqrt(np.maximum(0.0, 1.0 - (2 * y_vals / h) ** 2))
            x_left = -b / 2 - 18

            poly_pts = [(x_left, y_vals[0])]
            poly_pts += [(x_left - w, y) for w, y in zip(tau_widths, y_vals)]
            poly_pts += [(x_left, y_vals[-1])]
            tau_poly = Polygon(poly_pts, closed=True, facecolor="#bbf7d0", edgecolor="#15803d", alpha=0.85)
            ax.add_patch(tau_poly)

            for y in np.linspace(-h / 2 + tf * 0.9, h / 2 - tf * 0.9, 13):
                ax.annotate("", xy=(-web_half - 28, y + 6), xytext=(-web_half - 28, y - 6), arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4))

            ax.text(x_left - tau_max_width * 0.55, 0, "τmax", color="#047857", ha="center", va="center", fontsize=10)
            ax.annotate("", xy=(x_left, -h * 0.64), xytext=(x_left - tau_max_width, -h * 0.64), arrowprops=dict(arrowstyle="<->", color="#047857", lw=1.2))
            ax.text(x_left - tau_max_width * 0.5, -h * 0.69, "τavm", color="#047857", ha="center", va="top", fontsize=10)
            ax.text(-b * 0.95, -h * 0.78, "Effort tranchant Vz dans l'âme", color="#047857", ha="left")

            ax.annotate("", xy=(0, h / 2 + 58), xytext=(0, h / 2 + 18), arrowprops=dict(arrowstyle="->", lw=2, color="#7c3aed"))
            ax.annotate("", xy=(0, -h / 2 - 58), xytext=(0, -h / 2 - 18), arrowprops=dict(arrowstyle="->", lw=2, color="#7c3aed"))
            ax.text(18, h / 2 + 42, "Nx", color="#7c3aed")

            ax.text(
                b * 1.02,
                h * 0.56,
                f"Efforts internes max\n"
                f"Nx,Ed = {N:.2f} kN\n"
                f"Vz,Ed = {V:.2f} kN\n"
                f"My,Ed = {M:.2f} kNm\n\n"
                f"Répartition illustrée :\n"
                f"- flexion selon axe Y majeur\n"
                f"- cisaillement selon axe Z mineur\n"
                f"- effort normal uniforme Nx",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1"),
                va="top",
            )

            ax.set_title(f"Section - axes principaux et efforts internes - {self.vars['section'].get()}")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-b * 2.0, b * 2.3)
            ax.set_ylim(-h * 0.95, h * 0.95)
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
                ("A", self._format_cm2(sec["A"]), "A = 2 b tf + (h - 2 tf) tw", "EC3 géométrie"),
                ("Wel,y", self._format_cm3(sec["Wel"]), "Wel = I / ymax", "EN 1993-1-1 §6.2.5"),
                ("Wpl,y", self._format_cm3(sec["Wpl"]), "Wpl via 1er moment plastique", "EN 1993-1-1 §6.2.5"),
                ("Classe section", f"{cls['class_section']}", "max(classe semelle, classe âme)", "EN 1993-1-1 §5.5"),
                ("Npl,Rd", f"{res['N_Rd_kN']:.1f} kN", "A fy / gammaM0", "EN 1993-1-1 §6.2.4"),
                ("Vpl,Rd", f"{res['V_Rd_kN']:.1f} kN", "Av fy / (sqrt(3) gammaM0)", "EN 1993-1-1 §6.2.6"),
                ("My,Rd", f"{res['M_Rd_kNm']:.1f} kNm", f"{wy_name} fy / gammaM0", "EN 1993-1-1 §6.2.5"),
                ("Courbe LT", curve["curve_name"], "selon h/b pour profil I laminé", "EN 1993-1-1 Table 6.4"),
                ("alpha_LT", f"{curve['alpha_lt']:.2f}", "facteur d'imperfection", "EN 1993-1-1 Table 6.3"),
                ("Cas charge Mcr", overall["load_case"], overall["coeff_source"], "Hoeckman Table 1/Table 2/Fig. 3-10"),
                ("lambda_LT", f"{overall['lambda_lt']:.3f}", "sqrt(Wy fy / Mcr)", "EN 1993-1-1 eq. 6.56"),
                ("chi_LT", f"{overall['chi_lt']:.3f}", "réduction au déversement", "EN 1993-1-1 eq. 6.56"),
                ("Mb,Rd", f"{overall['Mb_Rd_kNm']:.1f} kNm", "chiLT Wy fy / gammaM1", "EN 1993-1-1 §6.3.2.2"),
                ("z_g", f"{self.calc.load_height_mm:.1f} mm", "z_g = z_a - z_s", "Hoeckman Eq. (1)"),
                ("Mcr", f"{overall['Mcr_kNm']:.1f} kNm", "formule générale bi-symétrique avec C1/C2/C3", "Hoeckman Eq. (1)/(8)/(9)"),
            ]

            if eff["is_effective"]:
                rows.insert(3, ("Aeff", self._format_cm2(eff["Aeff_mm2"]), "section efficace", "EN 1993-1-5"))
                rows.insert(4, ("Weff,y", self._format_cm3(eff["Weff_top_mm3"]), "module efficace", "EN 1993-1-5"))

            for name, result, formula, reference in rows:
                self.reference_tree.insert("", "end", text=name, values=(result, formula, reference))

    app = EC3BeamApp()
    app.mainloop()
