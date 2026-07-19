import math
import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Polygon

# -----------------------------------------------------------------------------
# Section catalog (extensible)
# Source basis: EN 10365 profile properties as tabulated by EurocodeApplied.
# Units stored in mm, mm2, mm3, mm4.
# -----------------------------------------------------------------------------
SECTION_CATALOG: Dict[str, Dict[str, float]] = {
    "IPE160": {
        "h": 160.0, "b": 82.0, "tw": 5.0, "tf": 7.4, "r": 9.0,
        "A": 2009.0, "Av": 966.0, "Iy": 8.693e6, "Wel": 108.7e3, "Wpl": 123.9e3,
        "Iz": 0.6831e6, "It": 4.770e3, "Iw": 3889e6,
    },
    "IPE200": {
        "h": 200.0, "b": 100.0, "tw": 5.6, "tf": 8.5, "r": 12.0,
        "A": 2848.0, "Av": 1400.0, "Iy": 19.43e6, "Wel": 194.3e3, "Wpl": 220.6e3,
        "Iz": 1.424e6, "It": 8.054e3, "Iw": 12746e6,
    },
    "IPE240": {
        "h": 240.0, "b": 120.0, "tw": 6.2, "tf": 9.8, "r": 15.0,
        "A": 3912.0, "Av": 1914.0, "Iy": 38.92e6, "Wel": 324.3e3, "Wpl": 366.6e3,
        "Iz": 2.836e6, "It": 13.00e3, "Iw": 36680e6,
    },
    "IPE300": {
        "h": 300.0, "b": 150.0, "tw": 7.1, "tf": 10.7, "r": 15.0,
        "A": 5381.0, "Av": 2568.0, "Iy": 83.56e6, "Wel": 557.1e3, "Wpl": 628.4e3,
        "Iz": 6.038e6, "It": 18.46e3, "Iw": 124260e6,
    },
    "IPE360": {
        "h": 360.0, "b": 170.0, "tw": 8.0, "tf": 12.7, "r": 18.0,
        "A": 7273.0, "Av": 3514.0, "Iy": 162.7e6, "Wel": 903.6e3, "Wpl": 1019.0e3,
        "Iz": 10.43e6, "It": 29.20e3, "Iw": 309370e6,
    },
}

GAMMA_M0 = 1.0
GAMMA_M1 = 1.0
E_MPA = 210000.0  # N/mm²
G_MPA = 81000.0
DEFAULT_FY = 355.0  # MPa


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
    max_abs_m: float
    max_abs_v: float
    max_abs_n: float
    max_abs_defl_mm: float


class EC3BeamCalculator:
    def __init__(self, section_name: str, lengths_m: List[float], loads_kNm: List[float],
                 fy: float = DEFAULT_FY, left_fixed: bool = False, right_fixed: bool = False):
        self.section_name = section_name
        self.sec = SECTION_CATALOG[section_name]
        self.lengths_m = lengths_m
        self.loads_kNm = loads_kNm
        self.fy = fy
        self.left_fixed = left_fixed
        self.right_fixed = right_fixed
        self.eps = math.sqrt(235.0 / fy)

    def classify_section(self):
        sec = self.sec
        c_flange = sec["b"] / 2.0 - sec["tw"] / 2.0 - sec["r"]
        ratio_flange = c_flange / sec["tf"]
        lims_flange = {1: 9 * self.eps, 2: 10 * self.eps, 3: 14 * self.eps}
        class_flange = 4
        for c, lim in lims_flange.items():
            if ratio_flange <= lim:
                class_flange = c
                break

        c_web = sec["h"] - 2 * sec["tf"] - 2 * sec["r"]
        ratio_web = c_web / sec["tw"]
        lims_web = {1: 72 * self.eps, 2: 83 * self.eps, 3: 124 * self.eps}
        class_web = 4
        for c, lim in lims_web.items():
            if ratio_web <= lim:
                class_web = c
                break

        sec_class = max(class_flange, class_web)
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
            "class_section": sec_class,
        }

    def resistances(self):
        sec = self.sec
        cls = self.classify_section()["class_section"]
        if cls <= 2:
            W = sec["Wpl"]
            m_label = "Mpl,Rd"
        else:
            W = sec["Wel"]
            m_label = "Mel,Rd"
        M_Rd_kNm = W * self.fy / GAMMA_M0 / 1e6
        V_Rd_kN = sec["Av"] * self.fy / (math.sqrt(3) * GAMMA_M0) / 1e3
        N_Rd_kN = sec["A"] * self.fy / GAMMA_M0 / 1e3
        return {
            "M_Rd_kNm": M_Rd_kNm,
            "V_Rd_kN": V_Rd_kN,
            "N_Rd_kN": N_Rd_kN,
            "moment_label": m_label,
        }

    def _interpolate_linear(self, x: float, xs: List[float], ys: List[float]) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= x <= xs[i + 1]:
                t = (x - xs[i]) / (xs[i + 1] - xs[i])
                return ys[i] + t * (ys[i + 1] - ys[i])
        return ys[-1]

    def ltb_sn003(self, fem: FEMResult):
        sec = self.sec
        cls = self.classify_section()["class_section"]
        W = sec["Wpl"] if cls <= 2 else sec["Wel"]
        Iz = sec["Iz"]
        It = sec["It"]
        Iw = sec["Iw"]
        alpha_lt = 0.34
        c1_table_psi = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
        c1_table_vals = [2.55, 2.57, 2.33, 2.05, 1.77, 1.52, 1.31, 1.14, 1.00]

        span_details = []
        overall = None
        x = fem.x_global
        m = fem.m_global

        for i, L_m in enumerate(self.lengths_m):
            x0 = sum(self.lengths_m[:i])
            x1 = x0 + L_m
            mask = (x >= x0 - 1e-12) & (x <= x1 + 1e-12)
            xs = x[mask]
            ms = m[mask]
            if len(xs) < 2:
                continue

            L_mm = L_m * 1000.0
            MEd_span = float(np.max(np.abs(ms)))
            M0 = float(np.interp(x0, xs, ms))
            M1 = float(np.interp(x0 + 0.25 * L_m, xs, ms))
            M2 = float(np.interp(x0 + 0.50 * L_m, xs, ms))
            M3 = float(np.interp(x0 + 0.75 * L_m, xs, ms))
            M4 = float(np.interp(x1, xs, ms))
            q = abs(self.loads_kNm[i])

            # SN003b Table 3.1 may be used for end-moment loading only.
            # For spans loaded by UDL, this implementation stays conservative and takes C1 = 1.0.
            # This still uses the true SN003b elastic critical moment expression, span by span.
            if q < 1e-9 and max(abs(M0), abs(M4)) > 1e-9:
                Mmax_end = max(abs(M0), abs(M4))
                psi = (M4 / M0) if abs(M0) >= abs(M4) and abs(M0) > 1e-9 else (M0 / M4 if abs(M4) > 1e-9 else 1.0)
                psi = max(-1.0, min(1.0, psi))
                C1 = self._interpolate_linear(psi, c1_table_psi, c1_table_vals)
                c1_source = f"Table 3.1 SN003b interpolée avec psi = {psi:.3f}"
            else:
                psi = None
                C1 = 1.0
                c1_source = "C1 = 1.0 conservatif (travée avec charge transversale, courbes C1/C2 non paramétrées)"

            # General SN003b expression with zg = 0 because the UI does not yet define the load level.
            # This reduces exactly to Eq. (3) of SN003b for doubly symmetric I/H sections.
            sqrt_term = max(Iw / Iz + (L_mm ** 2 * G_MPA * It) / (math.pi ** 2 * E_MPA * Iz), 1e-18)
            Mcr_Nmm = C1 * (math.pi ** 2 * E_MPA * Iz / (L_mm ** 2)) * math.sqrt(sqrt_term)

            lambda_lt = math.sqrt(max(W * self.fy / max(Mcr_Nmm, 1e-9), 1e-12))
            phi_lt = 0.5 * (1.0 + alpha_lt * (lambda_lt - 0.2) + lambda_lt ** 2)
            chi_lt = min(1.0, 1.0 / (phi_lt + math.sqrt(max(phi_lt ** 2 - lambda_lt ** 2, 1e-12))))
            Mb_Rd_kNm = chi_lt * W * self.fy / GAMMA_M1 / 1e6
            ratio = 0.0 if Mb_Rd_kNm <= 1e-12 else MEd_span / Mb_Rd_kNm
            detail = {
                "span": i + 1,
                "L_m": L_m,
                "q_kNm": self.loads_kNm[i],
                "M_samples_kNm": [M0, M1, M2, M3, M4],
                "MEd_span_kNm": MEd_span,
                "C1": C1,
                "C1_source": c1_source,
                "psi": psi,
                "zg_mm": 0.0,
                "Mcr_kNm": Mcr_Nmm / 1e6,
                "lambda_lt": lambda_lt,
                "phi_lt": phi_lt,
                "chi_lt": chi_lt,
                "Mb_Rd_kNm": Mb_Rd_kNm,
                "ratio": ratio,
                "ok": ratio <= 1.0,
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
                "C1": 1.0,
                "C1_source": "Aucune travée disponible",
                "psi": None,
                "zg_mm": 0.0,
                "Mcr_kNm": 0.0,
                "lambda_lt": 0.0,
                "phi_lt": 0.0,
                "chi_lt": 1.0,
                "Mb_Rd_kNm": 0.0,
                "ratio": 0.0,
                "ok": True,
            }
        return {
            "overall": overall,
            "spans": span_details,
            "note": "Mcr calculé travée par travée avec l'expression SN003b (section I/H doublement symétrique, k = kw = 1, zg = 0 faute de saisie du niveau d'application de charge).",
        }

    def run_fem(self) -> FEMResult:
        n_elem = len(self.lengths_m)
        n_nodes = n_elem + 1
        dof = 2 * n_nodes  # v, theta per node
        K = np.zeros((dof, dof), dtype=float)
        F = np.zeros(dof, dtype=float)
        end_forces = []

        I = self.sec["Iy"]
        EI = E_MPA * I

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0  # mm
            q = self.loads_kNm[e]  # kN/m downward
            qNmm = q  # 1 kN/m = 1 N/mm
            ke = EI / (L ** 3) * np.array([
                [12, 6 * L, -12, 6 * L],
                [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
                [-12, -6 * L, 12, -6 * L],
                [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
            ], dtype=float)
            # positive upward dof; q downward => negative equivalent nodal load
            fe = np.array([
                -qNmm * L / 2.0,
                -qNmm * L ** 2 / 12.0,
                -qNmm * L / 2.0,
                qNmm * L ** 2 / 12.0,
            ], dtype=float)
            idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            for i in range(4):
                F[idx[i]] += fe[i]
                for j in range(4):
                    K[idx[i], idx[j]] += ke[i, j]

        restrained = []
        for node in range(n_nodes):
            restrained.append(2 * node)  # vertical support at all nodes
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

        # Post-process diagrams
        x_list, n_list, v_list, m_list, w_list = [], [], [], [], []
        cumulative_x = 0.0
        max_m = max_v = max_n = max_w = 0.0

        for e, L_m in enumerate(self.lengths_m):
            L = L_m * 1000.0
            q = self.loads_kNm[e]
            qNmm = q
            idx = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            ue = U[idx]
            ke = EI / (L ** 3) * np.array([
                [12, 6 * L, -12, 6 * L],
                [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
                [-12, -6 * L, 12, -6 * L],
                [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
            ], dtype=float)
            fe = np.array([
                -qNmm * L / 2.0,
                -qNmm * L ** 2 / 12.0,
                -qNmm * L / 2.0,
                qNmm * L ** 2 / 12.0,
            ], dtype=float)
            endf = ke @ ue - fe
            end_forces.append(endf)

            npts = max(40, int(L_m * 30))
            xs = np.linspace(0.0, L, npts)
            V1 = endf[0] / 1000.0  # kN
            M1 = -endf[1] / 1e6    # kNm, sign adjusted for sagging positive display
            v1 = ue[0]
            th1 = ue[1]
            v2 = ue[2]
            th2 = ue[3]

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
            max_w = max(max_w, float(np.max(np.abs(wloc))))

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
            max_abs_m=max_m,
            max_abs_v=max_v,
            max_abs_n=max_n,
            max_abs_defl_mm=max_w,
        )

    def checks(self, fem: FEMResult):
        cls = self.classify_section()
        res = self.resistances()
        total_L_mm = sum(self.lengths_m) * 1000.0
        defl_lim_mm = total_L_mm / 300.0
        ltb = self.ltb_sn003(fem)
        checks = [
            CheckResult(
                name="Classe de section",
                ratio=cls["class_section"] / 3.0,
                ok=cls["class_section"] <= 3,
                detail=f"Classe = {cls['class_section']}"
            ),
            CheckResult(
                name=f"Flexion ({res['moment_label']})",
                ratio=fem.max_abs_m / res["M_Rd_kNm"],
                ok=fem.max_abs_m <= res["M_Rd_kNm"],
                detail=f"MEd = {fem.max_abs_m:.2f} kNm ; MRd = {res['M_Rd_kNm']:.2f} kNm"
            ),
            CheckResult(
                name="Cisaillement",
                ratio=fem.max_abs_v / res["V_Rd_kN"],
                ok=fem.max_abs_v <= res["V_Rd_kN"],
                detail=f"VEd = {fem.max_abs_v:.2f} kN ; VRd = {res['V_Rd_kN']:.2f} kN"
            ),
            CheckResult(
                name="Déformation ELS",
                ratio=fem.max_abs_defl_mm / defl_lim_mm if defl_lim_mm else 0.0,
                ok=fem.max_abs_defl_mm <= defl_lim_mm,
                detail=f"wmax = {fem.max_abs_defl_mm:.2f} mm ; wlim = L/300 = {defl_lim_mm:.2f} mm"
            ),
            CheckResult(
                name="Déversement",
                ratio=ltb["overall"]["ratio"],
                ok=ltb["overall"]["ok"],
                detail=f"Travée critique = {ltb['overall']['span']} ; MEd = {ltb['overall']['MEd_span_kNm']:.2f} kNm ; Mb,Rd = {ltb['overall']['Mb_Rd_kNm']:.2f} kNm"
            ),
        ]
        return checks, defl_lim_mm, ltb

    def note_de_calcul(self, fem: FEMResult, checks: List[CheckResult], defl_lim_mm: float, ltb: dict):
        sec = self.sec
        cls = self.classify_section()
        res = self.resistances()
        lines = []
        lines.append("NOTE DE CALCUL - EC3 poutre acier\n")
        lines.append(f"Section choisie : {self.section_name}")
        lines.append(f"Acier : fy = {self.fy:.1f} MPa ; E = {E_MPA:.0f} MPa ; gamma_M0 = {GAMMA_M0:.2f} ; gamma_M1 = {GAMMA_M1:.2f}")
        lines.append(f"Travées : {len(self.lengths_m)} ; portées = {', '.join(f'{x:.2f} m' for x in self.lengths_m)}")
        lines.append(f"Charges uniformes : {', '.join(f'{q:.2f} kN/m' for q in self.loads_kNm)}")
        lines.append("")
        lines.append("1) CLASSIFICATION")
        lines.append(f"epsilon = sqrt(235/fy) = sqrt(235/{self.fy:.1f}) = {cls['eps']:.3f}")
        lines.append(f"Flange: c = b/2 - tw/2 - r = {sec['b']/2:.2f} - {sec['tw']/2:.2f} - {sec['r']:.2f} = {cls['c_flange']:.2f} mm")
        lines.append(f"Flange ratio c/tf = {cls['c_flange']:.2f}/{sec['tf']:.2f} = {cls['ratio_flange']:.2f}")
        lines.append(f"Limits flange: C1={cls['limits_flange'][1]:.2f}, C2={cls['limits_flange'][2]:.2f}, C3={cls['limits_flange'][3]:.2f} => classe {cls['class_flange']}")
        lines.append(f"Âme: c = h - 2tf - 2r = {sec['h']:.2f} - 2x{sec['tf']:.2f} - 2x{sec['r']:.2f} = {cls['c_web']:.2f} mm")
        lines.append(f"Web ratio c/tw = {cls['c_web']:.2f}/{sec['tw']:.2f} = {cls['ratio_web']:.2f}")
        lines.append(f"Limits web bending: C1={cls['limits_web'][1]:.2f}, C2={cls['limits_web'][2]:.2f}, C3={cls['limits_web'][3]:.2f} => classe {cls['class_web']}")
        lines.append(f"Classe de section = max(classe semelle, classe âme) = {cls['class_section']}")
        lines.append("")
        lines.append("2) RESISTANCES DE SECTION")
        lines.append(f"Moment résistant {res['moment_label']} = W * fy / gamma_M0 = { (sec['Wpl'] if cls['class_section'] <=2 else sec['Wel']):.1f} * {self.fy:.1f} / {GAMMA_M0:.2f} / 1e6 = {res['M_Rd_kNm']:.2f} kNm")
        lines.append(f"Cisaillement Vpl,Rd = Av * fy / (sqrt(3)*gamma_M0) = {sec['Av']:.1f} * {self.fy:.1f} / (1.732*{GAMMA_M0:.2f}) / 1000 = {res['V_Rd_kN']:.2f} kN")
        lines.append(f"Effort normal Npl,Rd = A * fy / gamma_M0 = {sec['A']:.1f} * {self.fy:.1f} / {GAMMA_M0:.2f} / 1000 = {res['N_Rd_kN']:.2f} kN")
        lines.append("")
        lines.append("3) EFFORTS FEM")
        lines.append(f"NEd,max = {fem.max_abs_n:.2f} kN")
        lines.append(f"VEd,max = {fem.max_abs_v:.2f} kN")
        lines.append(f"MEd,max = {fem.max_abs_m:.2f} kNm")
        lines.append(f"Déformée max = {fem.max_abs_defl_mm:.2f} mm")
        lines.append(f"Réactions d'appui [kN] = {', '.join(f'{r:.2f}' for r in fem.reactions_kN)}")
        lines.append("")
        lines.append("4) DEVERSEMENT (SN003b / EC3)")
        lines.append("Formule utilisée par travée non contreventée :")
        lines.append("Mcr = C1 * (pi^2 * E * Iz / L^2) * sqrt(Iw/Iz + (L^2 * G * It)/(pi^2 * E * Iz))")
        lines.append("Hypothèses de cette version : k = 1 ; kw = 1 ; zg = 0 mm")
        lines.append(f"{ltb['note']}")
        for d in ltb['spans']:
            lines.append("")
            lines.append(f"Travée {d['span']} : L = {d['L_m']:.2f} m ; q = {d['q_kNm']:.2f} kN/m")
            lines.append(f"Moments échantillonnés [x=0, L/4, L/2, 3L/4, L] = {', '.join(f'{v:.2f}' for v in d['M_samples_kNm'])} kNm")
            lines.append(f"C1 = {d['C1']:.3f} ({d['C1_source']})")
            lines.append(f"Mcr = {d['Mcr_kNm']:.2f} kNm")
            lines.append(f"lambda_LT = sqrt(W*fy/Mcr) = {d['lambda_lt']:.3f}")
            lines.append(f"phi_LT = {d['phi_lt']:.3f}")
            lines.append(f"chi_LT = {d['chi_lt']:.3f}")
            lines.append(f"Mb,Rd = chi_LT * W * fy / gamma_M1 = {d['Mb_Rd_kNm']:.2f} kNm")
            lines.append(f"Taux travée = MEd/Mb,Rd = {d['ratio']:.3f}")
        lines.append("")
        lines.append(f"Travée critique au déversement = {ltb['overall']['span']}")
        lines.append("")
        lines.append("5) ELS")
        lines.append(f"wlim = Ltot/300 = {sum(self.lengths_m)*1000:.1f}/300 = {defl_lim_mm:.2f} mm")
        lines.append("")
        lines.append("6) SYNTHESE")
        for chk in checks:
            lines.append(f"- {chk.name}: {'OK' if chk.ok else 'NOK'} ; taux = {chk.ratio:.3f} ; {chk.detail}")
        return "\n".join(lines)


class EC3BeamApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EC3 Beam Designer - Démo pédagogique")
        self.geometry("1380x900")
        self.minsize(1200, 780)

        self.vars = {
            "section": tk.StringVar(value="IPE240"),
            "fy": tk.DoubleVar(value=355.0),
            "spans": tk.StringVar(value="6,6"),
            "loads": tk.StringVar(value="25,25"),
            "left_fixed": tk.BooleanVar(value=False),
            "right_fixed": tk.BooleanVar(value=False),
        }

        self.calc = None
        self.fem = None
        self.checks_data = None
        self.note_text = ""
        self.class_data = None
        self.ltb = None

        self._build_ui()
        self.compute_all()

    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("default")
        except Exception:
            pass

        bg = "#f4f5f7"
        panel = "#ffffff"
        muted = "#e6e8ec"
        tab_idle = "#eef0f3"
        tab_sel = panel

        self.configure(bg=bg)
        style.configure("TFrame", background=bg)
        style.configure("Panel.TFrame", background=panel)
        style.configure("TLabelframe", background=bg, borderwidth=1, relief="solid")
        style.configure("TLabelframe.Label", background=bg, foreground="#222222", font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background=bg, foreground="#222222")
        style.configure("TButton", padding=(10, 6), relief="flat")
        style.configure("TCheckbutton", background=bg, foreground="#222222")
        style.configure("TCombobox", padding=4)
        style.configure("TEntry", padding=4)

        style.configure("TNotebook", background=bg, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.layout("TNotebook.Tab", [
            ("Notebook.tab", {"sticky": "nswe", "children": [
                ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
                    ("Notebook.focus", {"side": "top", "sticky": "nswe", "children": [
                        ("Notebook.label", {"side": "top", "sticky": ""})
                    ]})
                ]})
            ]})
        ])
        style.configure(
            "TNotebook.Tab",
            padding=(16, 8),
            font=("Segoe UI", 10),
            background=tab_idle,
            foreground="#30343a",
            borderwidth=0,
            relief="flat"
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", tab_sel), ("active", "#f1f3f5")],
            foreground=[("selected", "#111111")],
            expand=[("selected", [0, 0, 0, 0])]
        )

        style.configure("Good.TLabel", background=bg, foreground="#0b7a29", font=("Segoe UI", 10, "bold"))
        style.configure("Bad.TLabel", background=bg, foreground="#b31b1b", font=("Segoe UI", 10, "bold"))
        style.configure("Head.TLabel", background=bg, foreground="#111111", font=("Segoe UI", 11, "bold"))

        top = ttk.Frame(self, padding=8)
        top.pack(side="top", fill="x")

        ttk.Label(top, text="Section", style="Head.TLabel").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        sec_combo = ttk.Combobox(top, textvariable=self.vars["section"], values=list(SECTION_CATALOG.keys()), state="readonly", width=12)
        sec_combo.grid(row=0, column=1, sticky="w", padx=4)

        ttk.Label(top, text="fy [MPa]", style="Head.TLabel").grid(row=0, column=2, sticky="w", padx=10)
        ttk.Entry(top, textvariable=self.vars["fy"], width=10).grid(row=0, column=3, sticky="w")

        ttk.Label(top, text="Travées [m]", style="Head.TLabel").grid(row=0, column=4, sticky="w", padx=10)
        ttk.Entry(top, textvariable=self.vars["spans"], width=18).grid(row=0, column=5, sticky="w")

        ttk.Label(top, text="Charges q [kN/m]", style="Head.TLabel").grid(row=0, column=6, sticky="w", padx=10)
        ttk.Entry(top, textvariable=self.vars["loads"], width=18).grid(row=0, column=7, sticky="w")

        ttk.Checkbutton(top, text="Encastrement gauche", variable=self.vars["left_fixed"], command=self.compute_all).grid(row=0, column=8, padx=10)
        ttk.Checkbutton(top, text="Encastrement droite", variable=self.vars["right_fixed"], command=self.compute_all).grid(row=0, column=9, padx=10)
        ttk.Button(top, text="Calculer / Mettre à jour", command=self.compute_all).grid(row=0, column=10, padx=10)

        info = ttk.Label(
            top,
            text="Entrer les portées et charges sous forme de listes séparées par des virgules. Exemple iso: 6 | hyper: 6,6,5",
            foreground="#4b5563"
        )
        info.grid(row=1, column=0, columnspan=11, sticky="w", padx=4, pady=(6, 2))

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.tab_input = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
        self.tab_mnv = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
        self.tab_ndc = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
        self.tab_class = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
        self.tab_section = ttk.Frame(self.nb, padding=8, style="Panel.TFrame")
        self.nb.add(self.tab_input, text="1. Input + Synthèse")
        self.nb.add(self.tab_mnv, text="2. MNV")
        self.nb.add(self.tab_ndc, text="3. NDC")
        self.nb.add(self.tab_class, text="4. Class")
        self.nb.add(self.tab_section, text="5. Section")

        self._build_tab_input()
        self._build_tab_mnv()
        self._build_tab_ndc()
        self._build_tab_class()
        self._build_tab_section()

    def _build_tab_input(self):
        left = ttk.LabelFrame(self.tab_input, text="Données d'entrée", padding=10)
        right = ttk.LabelFrame(self.tab_input, text="Synthèse des vérifications", padding=10)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))

        self.input_text = tk.Text(left, wrap="word", font=("Consolas", 11), width=60)
        self.input_text.pack(fill="both", expand=True)

        self.summary_container = ttk.Frame(right)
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
        self.ndc_text = tk.Text(self.tab_ndc, wrap="word", font=("Consolas", 10))
        self.ndc_text.pack(fill="both", expand=True)

    def _build_tab_class(self):
        pane = ttk.Panedwindow(self.tab_class, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=2)
        pane.add(right, weight=3)

        self.class_text = tk.Text(left, wrap="word", font=("Consolas", 10), width=50)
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

    def parse_list(self, s: str) -> List[float]:
        vals = []
        for part in s.replace(";", ",").split(","):
            p = part.strip()
            if p:
                vals.append(float(p))
        return vals

    def compute_all(self):
        try:
            spans = self.parse_list(self.vars["spans"].get())
            loads = self.parse_list(self.vars["loads"].get())
            if not spans:
                raise ValueError("Au moins une travée est requise.")
            if len(loads) == 1 and len(spans) > 1:
                loads = loads * len(spans)
            if len(loads) != len(spans):
                raise ValueError("Le nombre de charges doit être égal au nombre de travées, ou une seule charge globale.")
            section = self.vars["section"].get()
            fy = float(self.vars["fy"].get())
            self.calc = EC3BeamCalculator(section, spans, loads, fy, self.vars["left_fixed"].get(), self.vars["right_fixed"].get())
            self.class_data = self.calc.classify_section()
            self.fem = self.calc.run_fem()
            self.checks_data, defl_lim, self.ltb = self.calc.checks(self.fem)
            self.note_text = self.calc.note_de_calcul(self.fem, self.checks_data, defl_lim, self.ltb)
            self.refresh_all_tabs()
        except Exception as exc:
            messagebox.showerror("Erreur de calcul", str(exc))

    def refresh_all_tabs(self):
        self.refresh_input_tab()
        self.refresh_mnv_tab()
        self.refresh_ndc_tab()
        self.refresh_class_tab()
        self.refresh_section_tab()

    def refresh_input_tab(self):
        self.input_text.delete("1.0", "end")
        sec = SECTION_CATALOG[self.vars["section"].get()]
        spans = self.parse_list(self.vars["spans"].get())
        loads = self.parse_list(self.vars["loads"].get())
        if len(loads) == 1 and len(spans) > 1:
            loads = loads * len(spans)
        scheme = "isostatique" if len(spans) == 1 and not self.vars["left_fixed"].get() and not self.vars["right_fixed"].get() else "hyperstatique / continu"
        txt = []
        txt.append(f"Schéma : {scheme}")
        txt.append(f"Nombre de travées : {len(spans)}")
        txt.append(f"Portées [m] : {', '.join(f'{x:.2f}' for x in spans)}")
        txt.append(f"Charges q [kN/m] : {', '.join(f'{q:.2f}' for q in loads)}")
        txt.append(f"Section : {self.vars['section'].get()}")
        txt.append(f"fy = {self.vars['fy'].get():.1f} MPa")
        txt.append(f"Encastrement gauche = {self.vars['left_fixed'].get()}")
        txt.append(f"Encastrement droite = {self.vars['right_fixed'].get()}")
        txt.append("")
        txt.append("Catalogue section (modifiable dans SECTION_CATALOG du code)")
        for k, v in sec.items():
            txt.append(f"  {k:>4s} = {v}")
        txt.append("")
        txt.append(f"Résultats max : N={self.fem.max_abs_n:.2f} kN ; V={self.fem.max_abs_v:.2f} kN ; M={self.fem.max_abs_m:.2f} kNm ; w={self.fem.max_abs_defl_mm:.2f} mm")
        self.input_text.insert("1.0", "\n".join(txt))

        for child in self.summary_container.winfo_children():
            child.destroy()
        for i, chk in enumerate(self.checks_data):
            frame = ttk.Frame(self.summary_container, padding=8)
            frame.pack(fill="x", pady=4)
            canvas = tk.Canvas(frame, width=18, height=18, highlightthickness=0)
            canvas.pack(side="left", padx=(0, 8))
            canvas.create_oval(2, 2, 16, 16, fill="#16a34a" if chk.ok else "#dc2626", outline="")
            txt_frame = ttk.Frame(frame)
            txt_frame.pack(side="left", fill="x", expand=True)
            ttk.Label(txt_frame, text=chk.name, style="Head.TLabel").pack(anchor="w")
            ttk.Label(txt_frame, text=chk.detail).pack(anchor="w")
            ttk.Label(txt_frame, text=f"Taux = {chk.ratio:.3f}", style="Good.TLabel" if chk.ok else "Bad.TLabel").pack(anchor="e")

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

    def refresh_class_tab(self):
        self.class_text.delete("1.0", "end")
        c = self.class_data
        text = []
        text.append("JUSTIFICATION DE CLASSE\n")
        text.append(f"epsilon = {c['eps']:.3f}\n")
        text.append("Semelle (outstand en flexion):")
        text.append(f"c = b/2 - tw/2 - r = {c['c_flange']:.2f} mm")
        text.append(f"c/tf = {c['ratio_flange']:.2f}")
        text.append(f"Limites: C1={c['limits_flange'][1]:.2f}, C2={c['limits_flange'][2]:.2f}, C3={c['limits_flange'][3]:.2f}")
        text.append(f"=> Classe semelle = {c['class_flange']}\n")
        text.append("Âme (en flexion pure):")
        text.append(f"c = h - 2tf - 2r = {c['c_web']:.2f} mm")
        text.append(f"c/tw = {c['ratio_web']:.2f}")
        text.append(f"Limites: C1={c['limits_web'][1]:.2f}, C2={c['limits_web'][2]:.2f}, C3={c['limits_web'][3]:.2f}")
        text.append(f"=> Classe âme = {c['class_web']}\n")
        text.append(f"Classe section = max(semelle, âme) = {c['class_section']}")
        self.class_text.insert("1.0", "\n".join(text))

        ax = self.class_ax
        ax.clear()
        sec = SECTION_CATALOG[self.vars["section"].get()]
        h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
        x0, y0 = -b / 2, -h / 2
        ax.add_patch(Rectangle((x0, y0), b, tf, facecolor="#dbeafe", edgecolor="black"))
        ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor="#bfdbfe", edgecolor="black"))
        ax.add_patch(Rectangle((x0, h / 2 - tf), b, tf, facecolor="#dbeafe", edgecolor="black"))

        # Highlight classification lengths
        cfl = c["c_flange"]
        cweb = c["c_web"]
        ax.add_patch(Rectangle((tw / 2, h / 2 - tf), cfl, tf, facecolor="#fca5a5", alpha=0.6, edgecolor="red"))
        ax.add_patch(Rectangle((-tw / 2, -cweb / 2), tw, cweb, facecolor="#86efac", alpha=0.6, edgecolor="green"))
        ax.annotate(f"c semelle = {cfl:.1f} mm\nclasse {c['class_flange']}", xy=(tw/2 + cfl/2, h/2 - tf/2), xytext=(b*0.15, h*0.35),
                    arrowprops=dict(arrowstyle="->"))
        ax.annotate(f"c âme = {cweb:.1f} mm\nclasse {c['class_web']}", xy=(0, 0), xytext=(-b*0.75, 0),
                    arrowprops=dict(arrowstyle="->"))
        ax.set_title(f"Illustration de classification - {self.vars['section'].get()} (classe {c['class_section']})")
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-b, b)
        ax.set_ylim(-h * 0.7, h * 0.7)
        ax.axis("off")
        self.class_canvas.draw_idle()

    def refresh_section_tab(self):
        ax = self.section_ax
        ax.clear()
        sec = SECTION_CATALOG[self.vars["section"].get()]
        h, b, tw, tf = sec["h"], sec["b"], sec["tw"], sec["tf"]
        scale = 1.0
        # Draw I section
        ax.add_patch(Rectangle((-b / 2, -h / 2), b, tf, facecolor="#cbd5e1", edgecolor="black"))
        ax.add_patch(Rectangle((-tw / 2, -h / 2 + tf), tw, h - 2 * tf, facecolor="#94a3b8", edgecolor="black"))
        ax.add_patch(Rectangle((-b / 2, h / 2 - tf), b, tf, facecolor="#cbd5e1", edgecolor="black"))

        # Neutral axis
        ax.plot([-b * 0.7, b * 0.7], [0, 0], color="#1d4ed8", lw=1.2, ls="--")
        ax.text(b * 0.73, 0, "axe neutre", va="center", color="#1d4ed8")

        # Stress block from moment
        M = self.fem.max_abs_m
        V = self.fem.max_abs_v
        N = self.fem.max_abs_n
        stress_scale = b * 0.35
        tri = Polygon([
            (b/2 + 10, -h/2),
            (b/2 + 10 + stress_scale, -h/2),
            (b/2 + 10, h/2),
        ], closed=True, facecolor="#fecaca", edgecolor="#b91c1c", alpha=0.85)
        ax.add_patch(tri)
        tri2 = Polygon([
            (-b/2 - 10, -h/2),
            (-b/2 - 10 - stress_scale, h/2),
            (-b/2 - 10, h/2),
        ], closed=True, facecolor="#bfdbfe", edgecolor="#1d4ed8", alpha=0.85)
        ax.add_patch(tri2)
        ax.text(b/2 + stress_scale * 0.55 + 10, 0, "σ(M)", rotation=90, ha="center", va="center")

        # Shear arrows on web
        for yy in np.linspace(-h/3, h/3, 5):
            ax.annotate("", xy=(tw/2 + 40, yy+10), xytext=(tw/2 + 40, yy-10), arrowprops=dict(arrowstyle="->", color="#047857", lw=1.8))
            ax.annotate("", xy=(-tw/2 - 40, yy-10), xytext=(-tw/2 - 40, yy+10), arrowprops=dict(arrowstyle="->", color="#047857", lw=1.8))
        ax.text(0, -h*0.62, "τ(V) dans l'âme", color="#047857", ha="center")

        # Axial force arrows if any (always zero here but keep illustrative)
        ax.annotate("", xy=(0, h/2 + 60), xytext=(0, h/2 + 20), arrowprops=dict(arrowstyle="->", lw=2, color="#7c3aed"))
        ax.annotate("", xy=(0, -h/2 - 60), xytext=(0, -h/2 - 20), arrowprops=dict(arrowstyle="->", lw=2, color="#7c3aed"))
        ax.text(20, h/2 + 45, "N", color="#7c3aed")

        ax.text(-b*1.2, h*0.58, f"Efforts max\nNEd = {N:.2f} kN\nVEd = {V:.2f} kN\nMEd = {M:.2f} kNm",
                fontsize=11, bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1"))
        ax.set_title(f"Illustration de la section et des efforts - {self.vars['section'].get()}")
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-b * 1.8, b * 1.8)
        ax.set_ylim(-h * 0.95, h * 0.95)
        ax.axis("off")
        self.section_canvas.draw_idle()


if __name__ == "__main__":
    app = EC3BeamApp()
    app.mainloop()
