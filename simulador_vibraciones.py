"""Simulador de vibraciones mecánicas de 1 y 2 GDL con interfaz gráfica."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


@dataclass
class SistemaVibratorio:
    """Modelo físico de un sistema vibratorio de 1 GDL o 2 GDL."""

    m: float = 10.0
    k: float = 4000.0
    c: float = 20.0
    # Parámetros 2 GDL (cuarto de vehículo de referencia)
    m1: float = 350.0
    m2: float = 45.0
    k1: float = 22000.0
    k2: float = 180000.0
    c1: float = 1800.0
    c2: float = 100.0

    def __post_init__(self) -> None:
        self.validar()

    def validar(self) -> None:
        """Valida que los parámetros físicos sean coherentes."""
        if self.m <= 0 or self.k <= 0:
            raise ValueError("La masa 'm' y la rigidez 'k' deben ser mayores que cero.")
        if self.c < 0:
            raise ValueError("El coeficiente de amortiguamiento 'c' no puede ser negativo.")
        if min(self.m1, self.m2, self.k1, self.k2) <= 0:
            raise ValueError("En 2 GDL, m1, m2, k1 y k2 deben ser mayores que cero.")
        if self.c1 < 0 or self.c2 < 0:
            raise ValueError("En 2 GDL, c1 y c2 no pueden ser negativos.")

    @property
    def omega_n(self) -> float:
        """Frecuencia natural no amortiguada wn (rad/s)."""
        return float(np.sqrt(self.k / self.m))

    @property
    def fn(self) -> float:
        """Frecuencia natural fn (Hz)."""
        return float(self.omega_n / (2.0 * np.pi))

    @property
    def tn(self) -> float:
        """Periodo natural Tn (s)."""
        return float(1.0 / self.fn)

    @property
    def c_critico(self) -> float:
        """Amortiguamiento crítico cc (N·s/m)."""
        return float(2.0 * np.sqrt(self.k * self.m))

    @property
    def zeta(self) -> float:
        """Razón de amortiguamiento adimensional ζ."""
        return float(self.c / self.c_critico)

    @property
    def omega_d(self) -> float:
        """Frecuencia natural amortiguada wd (rad/s), válida para 0 <= ζ < 1."""
        if self.zeta < 1.0:
            return float(self.omega_n * np.sqrt(max(0.0, 1.0 - self.zeta**2)))
        return 0.0

    def tipo_amortiguamiento(self) -> str:
        """Clasifica el tipo de amortiguamiento según ζ."""
        z = self.zeta
        if np.isclose(z, 0.0, atol=1e-9):
            return "Sin amortiguamiento (ζ = 0)"
        if z < 1.0:
            return "Subamortiguado (0 < ζ < 1)"
        if np.isclose(z, 1.0, atol=1e-7):
            return "Críticamente amortiguado (ζ = 1)"
        return "Sobreamortiguado (ζ > 1)"

    def matrices_2gdl(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna matrices M, C y K del sistema de 2 GDL."""
        M = np.array([[self.m1, 0.0], [0.0, self.m2]], dtype=float)
        C = np.array(
            [[self.c1 + self.c2, -self.c2], [-self.c2, self.c2]], dtype=float
        )
        K = np.array(
            [[self.k1 + self.k2, -self.k2], [-self.k2, self.k2]], dtype=float
        )
        return M, C, K

    def modos_2gdl(self) -> tuple[np.ndarray, np.ndarray]:
        """Calcula frecuencias naturales (rad/s) y modos propios de 2 GDL."""
        M, _, K = self.matrices_2gdl()
        autovalores, autovectores = eigh(K, M)
        autovalores = np.maximum(autovalores, 0.0)
        freqs = np.sqrt(autovalores)
        for j in range(autovectores.shape[1]):
            idx_max = int(np.argmax(np.abs(autovectores[:, j])))
            if abs(autovectores[idx_max, j]) > 0:
                autovectores[:, j] /= autovectores[idx_max, j]
        return freqs, autovectores


class Solucionador:
    """Solucionador analítico y numérico (solve_ivp y RK4) para vibraciones."""

    def __init__(self, sistema: SistemaVibratorio) -> None:
        self.sistema = sistema

    @staticmethod
    def rk4(
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_eval: np.ndarray,
        y0: np.ndarray,
    ) -> np.ndarray:
        """Implementación explícita de Runge-Kutta de 4.º orden."""
        y_sol = np.zeros((len(y0), len(t_eval)), dtype=float)
        y_sol[:, 0] = y0
        for i in range(len(t_eval) - 1):
            t_i = float(t_eval[i])
            h = float(t_eval[i + 1] - t_eval[i])
            y_i = y_sol[:, i]
            k1 = fun(t_i, y_i)
            k2 = fun(t_i + 0.5 * h, y_i + 0.5 * h * k1)
            k3 = fun(t_i + 0.5 * h, y_i + 0.5 * h * k2)
            k4 = fun(t_i + h, y_i + h * k3)
            y_sol[:, i + 1] = y_i + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_sol

    def vibracion_libre_analitica(
        self, t: np.ndarray, x0: float, v0: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solución analítica x(t) y velocidad v(t) en vibración libre."""
        s = self.sistema
        wn = s.omega_n
        z = s.zeta

        if np.isclose(z, 0.0, atol=1e-9):
            x = x0 * np.cos(wn * t) + (v0 / wn) * np.sin(wn * t)
            v = -x0 * wn * np.sin(wn * t) + v0 * np.cos(wn * t)
        elif z < 1.0:
            wd = s.omega_d
            exp_term = np.exp(-z * wn * t)
            c_cos = x0
            c_sin = (v0 + z * wn * x0) / wd
            x = exp_term * (c_cos * np.cos(wd * t) + c_sin * np.sin(wd * t))
            dx_cos_sin = -c_cos * wd * np.sin(wd * t) + c_sin * wd * np.cos(wd * t)
            v = -z * wn * x + exp_term * dx_cos_sin
        elif np.isclose(z, 1.0, atol=1e-7):
            c2 = v0 + wn * x0
            x = (x0 + c2 * t) * np.exp(-wn * t)
            v = (c2 - wn * (x0 + c2 * t)) * np.exp(-wn * t)
        else:
            rad = np.sqrt(z**2 - 1.0)
            r1 = -wn * (z - rad)
            r2 = -wn * (z + rad)
            c1 = (v0 - r2 * x0) / (r1 - r2)
            c2 = (r1 * x0 - v0) / (r1 - r2)
            x = c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)
            v = c1 * r1 * np.exp(r1 * t) + c2 * r2 * np.exp(r2 * t)

        return x, v

    def vibracion_libre_numerica(
        self, t_eval: np.ndarray, x0: float, v0: float, usar_rk4: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resuelve vibración libre con solve_ivp o RK4 propio y calcula energía."""
        s = self.sistema
        m, c, k = s.m, s.c, s.k

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], (-c * y[1] - k * y[0]) / m], dtype=float)

        y0_vec = np.array([x0, v0], dtype=float)
        if usar_rk4:
            y_arr = self.rk4(rhs, t_eval, y0_vec)
        else:
            sol = solve_ivp(
                rhs,
                (float(t_eval[0]), float(t_eval[-1])),
                y0_vec,
                t_eval=t_eval,
                method="RK45",
                rtol=1e-8,
                atol=1e-10,
            )
            y_arr = sol.y

        x_num = y_arr[0]
        v_num = y_arr[1]
        energia = 0.5 * m * v_num**2 + 0.5 * k * x_num**2
        return x_num, v_num, energia

    def parametros_forzada(
        self, tipo_excitacion: str, omega: float, amp_param: float
    ) -> dict[str, float]:
        """Calcula razón de frecuencias r, amplitud estacionaria X y fase phi."""
        s = self.sistema
        k = s.k
        wn = s.omega_n
        z = s.zeta
        r = omega / wn
        denom = np.sqrt((1.0 - r**2) ** 2 + (2.0 * z * r) ** 2)
        phi = float(np.arctan2(2.0 * z * r, 1.0 - r**2))

        if tipo_excitacion == "Fuerza armónica":
            f0 = amp_param
            x_est = f0 / k
            x_amp = x_est / denom
            m_amp = 1.0 / denom
        elif tipo_excitacion == "Desbalance rotatorio":
            m0_e = amp_param
            x_amp = (m0_e * (omega**2) / k) / denom
            x_est = m0_e * (wn**2) / k
            m_amp = (r**2) / denom
        else:
            y_amp = amp_param
            num_tr = np.sqrt(1.0 + (2.0 * z * r) ** 2)
            tr = num_tr / denom
            x_amp = y_amp * tr
            x_est = y_amp
            m_amp = tr

        tr_base = float(np.sqrt(1.0 + (2.0 * z * r) ** 2) / denom)
        return {
            "r": float(r),
            "X": float(x_amp),
            "X_est": float(x_est),
            "M": float(m_amp),
            "TR": tr_base,
            "phi": phi,
        }

    def vibracion_forzada_numerica(
        self,
        t_eval: np.ndarray,
        x0: float,
        v0: float,
        tipo_excitacion: str,
        omega: float,
        amp_param: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resuelve vibración forzada en el tiempo usando solve_ivp."""
        s = self.sistema
        m, c, k = s.m, s.c, s.k

        def fuerza_ext(t: float) -> float:
            if tipo_excitacion == "Fuerza armónica":
                return amp_param * np.cos(omega * t)
            if tipo_excitacion == "Desbalance rotatorio":
                return amp_param * (omega**2) * np.sin(omega * t)
            y_base = amp_param * np.sin(omega * t)
            vy_base = amp_param * omega * np.cos(omega * t)
            return c * vy_base + k * y_base

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], (fuerza_ext(t) - c * y[1] - k * y[0]) / m], dtype=float)

        sol = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            np.array([x0, v0], dtype=float),
            t_eval=t_eval,
            method="RK45",
            rtol=1e-8,
            atol=1e-10,
        )
        x_num = sol.y[0]
        v_num = sol.y[1]
        energia = 0.5 * m * v_num**2 + 0.5 * k * x_num**2
        return x_num, v_num, energia

    def simular_2gdl(
        self, t_eval: np.ndarray, y0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Simula sistema de 2 GDL con solve_ivp. Retorna x1, v1, x2, v2."""
        s = self.sistema
        M, C, K = s.matrices_2gdl()
        M_inv = np.linalg.inv(M)

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            x = y[:2]
            v = y[2:]
            a = -M_inv @ (C @ v + K @ x)
            return np.concatenate([v, a])

        sol = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            y0.astype(float),
            t_eval=t_eval,
            method="RK45",
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.y[0], sol.y[2], sol.y[1], sol.y[3]

    @staticmethod
    def calcular_rmse(x_num: np.ndarray, x_ana: np.ndarray) -> float:
        """Calcula la raíz del error cuadrático medio (RMSE)."""
        return float(np.sqrt(np.mean((x_num - x_ana) ** 2)))


class VentanaPrincipal(tk.Tk):
    """Interfaz gráfica principal del simulador de vibraciones mecánicas."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Simulador de Vibraciones Mecánicas (1 y 2 GDL) - IMEC")
        self.geometry("1280x780")
        self.minsize(1050, 680)

        self.curvas_guardadas: list[dict] = []
        self._construir_menu()
        self._construir_layout()
        self.simular()

    def _construir_menu(self) -> None:
        barra = tk.Menu(self)
        menu_archivo = tk.Menu(barra, tearoff=0)
        menu_archivo.add_command(label="Guardar resultados (CSV)", command=self.exportar_csv)
        menu_archivo.add_command(label="Guardar gráfica (PNG)", command=self.exportar_png)
        menu_archivo.add_separator()
        menu_archivo.add_command(label="Salir", command=self.destroy)
        barra.add_cascade(label="Archivo", menu=menu_archivo)

        menu_ayuda = tk.Menu(barra, tearoff=0)
        menu_ayuda.add_command(label="Instrucciones de uso", command=self._mostrar_instrucciones)
        menu_ayuda.add_command(label="Acerca de", command=self._mostrar_acerca_de)
        barra.add_cascade(label="Ayuda", menu=menu_ayuda)
        self.config(menu=barra)

    def _mostrar_instrucciones(self) -> None:
        msg = (
            "1. Seleccione la pestaña del módulo (Vibración Libre, Forzada o 2 GDL).\n"
            "2. Ajuste los parámetros físicos en el panel izquierdo (campos o deslizador).\n"
            "3. Marque 'Superponer comparación' para comparar con simulaciones anteriores.\n"
            "4. Presione 'Simular' para actualizar, 'Limpiar' para borrar comparaciones o "
            "'Exportar' para guardar CSV."
        )
        messagebox.showinfo("Instrucciones de uso", msg)

    def _mostrar_acerca_de(self) -> None:
        msg = (
            "Simulador de Vibraciones Mecánicas con GUI\n"
            "Departamento de Ingeniería Mecánica - Universidad de Córdoba\n"
            "Programación para Ingenieros"
        )
        messagebox.showinfo("Acerca de", msg)

    def _construir_layout(self) -> None:
        panel_izq = ttk.Frame(self, padding=10, width=375)
        panel_izq.pack(side=tk.LEFT, fill=tk.Y)
        panel_izq.pack_propagate(False)

        panel_der = ttk.Frame(self, padding=10)
        panel_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(panel_izq)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self.simular())

        # --- Pestaña 1: Vibración Libre ---
        self.tab_libre = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_libre, text="1. Libre")
        self.vars_libre = self._crear_campos(
            self.tab_libre,
            [
                ("m", "Masa m (kg):", "10.0"),
                ("k", "Rigidez k (N/m):", "4000.0"),
                ("c", "Amortiguamiento c (N·s/m):", "20.0"),
                ("x0", "Desplazamiento inicial x0 (m):", "0.05"),
                ("v0", "Velocidad inicial v0 (m/s):", "0.0"),
                ("t_max", "Tiempo de simulación (s):", "5.0"),
            ],
        )
        self.usar_rk4_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self.tab_libre,
            text="Usar solucionador RK4 propio (vs solve_ivp)",
            variable=self.usar_rk4_var,
        ).pack(anchor=tk.W, pady=(6, 0))

        # --- Pestaña 2: Vibración Forzada ---
        self.tab_forzada = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_forzada, text="2. Forzada")
        self.vars_forzada = self._crear_campos(
            self.tab_forzada,
            [
                ("m", "Masa m (kg):", "10.0"),
                ("k", "Rigidez k (N/m):", "4000.0"),
                ("c", "Amortiguamiento c (N·s/m):", "25.0"),
                ("w", "Frecuencia excitación ω (rad/s):", "18.0"),
                ("amp", "Amplitud F0 (N) / m0·e / Y (m):", "50.0"),
                ("t_max", "Tiempo de simulación (s):", "8.0"),
            ],
        )
        ttk.Label(self.tab_forzada, text="Tipo de excitación:").pack(anchor=tk.W, pady=(6, 0))
        self.tipo_exc_var = tk.StringVar(value="Fuerza armónica")
        combo_exc = ttk.Combobox(
            self.tab_forzada,
            textvariable=self.tipo_exc_var,
            values=["Fuerza armónica", "Desbalance rotatorio", "Movimiento de la base"],
            state="readonly",
        )
        combo_exc.pack(fill=tk.X, pady=2)

        # --- Pestaña 3: 2 GDL ---
        self.tab_2gdl = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_2gdl, text="3. 2 GDL")
        self.vars_2gdl = self._crear_campos(
            self.tab_2gdl,
            [
                ("m1", "Masa suspendida m1 (kg):", "350.0"),
                ("m2", "Masa no suspendida m2 (kg):", "45.0"),
                ("k1", "Rigidez suspensión k1 (N/m):", "22000.0"),
                ("k2", "Rigidez neumático k2 (N/m):", "180000.0"),
                ("c1", "Amortiguamiento c1 (N·s/m):", "1800.0"),
                ("c2", "Amortiguamiento c2 (N·s/m):", "100.0"),
                ("x1_0", "x1(0) inicial (m):", "0.02"),
                ("x2_0", "x2(0) inicial (m):", "0.0"),
                ("t_max", "Tiempo de simulación (s):", "3.0"),
            ],
        )
        ttk.Label(self.tab_2gdl, text="Excitar modo propio:").pack(anchor=tk.W, pady=(6, 0))
        self.modo_var = tk.StringVar(value="Condiciones directas")
        ttk.Radiobutton(
            self.tab_2gdl,
            text="Condiciones directas",
            variable=self.modo_var,
            value="Condiciones directas",
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            self.tab_2gdl,
            text="Modo 1 (en fase)",
            variable=self.modo_var,
            value="Modo 1",
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            self.tab_2gdl,
            text="Modo 2 (contrafase)",
            variable=self.modo_var,
            value="Modo 2",
        ).pack(anchor=tk.W)

        # Controles comunes
        ttk.Label(panel_izq, text="Factor multiplicador de amortiguamiento:").pack(
            anchor=tk.W, pady=(8, 0)
        )
        self.escala_c_var = tk.DoubleVar(value=1.0)
        ttk.Scale(
            panel_izq,
            from_=0.0,
            to=3.0,
            variable=self.escala_c_var,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X, pady=2)

        self.superponer_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            panel_izq,
            text="Superponer con simulación anterior",
            variable=self.superponer_var,
        ).pack(anchor=tk.W, pady=(6, 4))

        frame_btn = ttk.Frame(panel_izq)
        frame_btn.pack(fill=tk.X, pady=4)
        ttk.Button(frame_btn, text="Simular", command=self.simular).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )
        ttk.Button(frame_btn, text="Limpiar", command=self.limpiar).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )
        ttk.Button(frame_btn, text="Exportar", command=self.exportar_csv).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )

        self.lbl_resumen = ttk.Label(
            panel_izq, text="", justify=tk.LEFT, wraplength=350, font=("Consolas", 9)
        )
        self.lbl_resumen.pack(fill=tk.X, pady=(6, 0))

        self.fig, self.axes = plt.subplots(2, 2, figsize=(8.5, 6.2), dpi=100)
        self.fig.tight_layout(pad=2.5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=panel_der)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, panel_der)
        toolbar.update()

        self.ultimo_csv_data: dict[str, np.ndarray] = {}

    @staticmethod
    def _crear_campos(
        parent: ttk.Frame, campos: list[tuple[str, str, str]]
    ) -> dict[str, tk.StringVar]:
        vars_dict: dict[str, tk.StringVar] = {}
        for clave, etiqueta, defecto in campos:
            fila = ttk.Frame(parent)
            fila.pack(fill=tk.X, pady=2)
            ttk.Label(fila, text=etiqueta, width=28, anchor=tk.W).pack(side=tk.LEFT)
            var = tk.StringVar(value=defecto)
            ttk.Entry(fila, textvariable=var, width=10).pack(side=tk.RIGHT)
            vars_dict[clave] = var
        return vars_dict

    @staticmethod
    def _leer_floats(vars_dict: dict[str, tk.StringVar]) -> dict[str, float]:
        valores: dict[str, float] = {}
        for k, var in vars_dict.items():
            try:
                val = float(var.get().strip().replace(",", "."))
            except ValueError as exc:
                raise ValueError(f"El campo '{k}' debe ser un número válido.") from exc
            if not np.isfinite(val):
                raise ValueError(f"El campo '{k}' debe ser finito.")
            valores[k] = val
        return valores

    def limpiar(self) -> None:
        """Limpia curvas superpuestas y restablece el historial."""
        self.curvas_guardadas.clear()
        self.superponer_var.set(False)
        self.simular()

    def simular(self) -> None:
        """Ejecuta la simulación según la pestaña activa."""
        try:
            pestana = self.notebook.index(self.notebook.select())
            escala = float(self.escala_c_var.get())

            if pestana == 0:
                self._simular_libre(escala)
            elif pestana == 1:
                self._simular_forzada(escala)
            else:
                self._simular_2gdl(escala)
        except ValueError as err:
            messagebox.showerror("Error de entrada", str(err))

    def _preparar_ejes(self) -> None:
        for ax in self.axes.flat:
            ax.clear()
            ax.grid(True, linestyle="--", alpha=0.4)

    def _simular_libre(self, escala_c: float) -> None:
        d = self._leer_floats(self.vars_libre)
        if d["t_max"] <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")

        sis = SistemaVibratorio(m=d["m"], k=d["k"], c=d["c"] * escala_c)
        sol = Solucionador(sis)
        t = np.linspace(0.0, d["t_max"], 800)

        x_ana, _ = sol.vibracion_libre_analitica(t, d["x0"], d["v0"])
        usar_rk4 = bool(self.usar_rk4_var.get())
        x_num, v_num, energia = sol.vibracion_libre_numerica(t, d["x0"], d["v0"], usar_rk4=usar_rk4)
        x_ivp, _, _ = sol.vibracion_libre_numerica(t, d["x0"], d["v0"], usar_rk4=False)
        rmse = sol.calcular_rmse(x_num, x_ana)
        rmse_metodos = sol.calcular_rmse(x_num, x_ivp)

        if self.superponer_var.get():
            metodo_tag = "RK4" if usar_rk4 else "ivp"
            self.curvas_guardadas.append(
                {"t": t, "x": x_num, "label": f"{metodo_tag} c={sis.c:.1f}"}
            )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        nombre_num = "RK4 propio" if usar_rk4 else "Numérica solve_ivp"
        ax00.plot(t, x_ana, label="Analítica x(t)", linewidth=1.8)
        ax00.plot(t, x_num, "--", label=nombre_num, linewidth=1.3)
        for prev in self.curvas_guardadas[-3:]:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title("Desplazamiento x(t)")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("x (m)")
        ax00.legend(fontsize=8)

        ax01.plot(x_num, v_num)
        ax01.set_title("Diagrama de fase (x vs dx/dt)")
        ax01.set_xlabel("x (m)")
        ax01.set_ylabel("v (m/s)")

        ax10.plot(t, energia)
        ax10.set_title("Energía mecánica total E(t)")
        ax10.set_xlabel("Tiempo (s)")
        ax10.set_ylabel("E (J)")

        ax11.plot(t, np.abs(x_num - x_ana))
        ax11.set_title("Error absoluto |x_num - x_ana|")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("|Error| (m)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        self.lbl_resumen.config(
            text=(
                f"Tipo: {sis.tipo_amortiguamiento()}\n"
                f"wn = {sis.omega_n:.2f} rad/s | fn = {sis.fn:.2f} Hz\n"
                f"Tn = {sis.tn:.3f} s | ζ = {sis.zeta:.4f} | wd = {sis.omega_d:.2f} rad/s\n"
                f"RMSE(num-ana) = {rmse:.2e} m | Δ(RK4-ivp) = {rmse_metodos:.2e} m"
            )
        )
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "desplazamiento_m": x_num,
            "velocidad_ms": v_num,
            "energia_J": energia,
        }

    def _simular_forzada(self, escala_c: float) -> None:
        d = self._leer_floats(self.vars_forzada)
        if d["t_max"] <= 0 or d["w"] < 0:
            raise ValueError("El tiempo y la frecuencia ω deben ser válidos.")

        sis = SistemaVibratorio(m=d["m"], k=d["k"], c=d["c"] * escala_c)
        sol = Solucionador(sis)
        tipo = self.tipo_exc_var.get()
        params = sol.parametros_forzada(tipo, d["w"], d["amp"])
        r = params["r"]

        t = np.linspace(0.0, d["t_max"], 800)
        x_num, v_num, energia = sol.vibracion_forzada_numerica(
            t, 0.0, 0.0, tipo, d["w"], d["amp"]
        )

        if self.superponer_var.get():
            self.curvas_guardadas.append(
                {"t": t, "x": x_num, "label": f"r={r:.2f} c={sis.c:.1f}"}
            )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        ax00.plot(t, x_num, label=f"Actual r = {r:.2f}")
        for prev in self.curvas_guardadas[-3:]:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title(f"Respuesta temporal ({tipo})")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("x(t) (m)")
        ax00.legend(fontsize=8)

        r_vec = np.linspace(0.01, 2.5, 400)
        for z_test in [0.1, 0.25, 0.5, max(0.02, min(1.5, sis.zeta))]:
            denom = np.sqrt((1.0 - r_vec**2) ** 2 + (2.0 * z_test * r_vec) ** 2)
            m_curva = (r_vec**2 / denom) if tipo == "Desbalance rotatorio" else (1.0 / denom)
            ax01.plot(r_vec, m_curva, label=f"ζ={z_test:.2f}")
        ax01.plot(r, params["M"], "ro", label="Punto actual")
        ax01.set_title("Curva de amplificación vs r")
        ax01.set_xlabel("r = ω / ωn")
        ax01.set_ylabel("Magnitud")
        ax01.legend(fontsize=7)

        denom_tr = np.sqrt((1.0 - r_vec**2) ** 2 + (2.0 * sis.zeta * r_vec) ** 2)
        tr_vec = np.sqrt(1.0 + (2.0 * sis.zeta * r_vec) ** 2) / denom_tr
        ax10.plot(r_vec, tr_vec, label="TR(r)")
        ax10.axhline(1.0, color="gray", linestyle=":", label="TR = 1 (aislamiento si r > √2)")
        ax10.plot(r, params["TR"], "ro", label="Operación")
        ax10.set_title("Transmisibilidad TR vs r")
        ax10.set_xlabel("r = ω / ωn")
        ax10.set_ylabel("TR")
        ax10.legend(fontsize=7)

        ax11.plot(t, energia)
        ax11.set_title("Energía del sistema E(t)")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("E (J)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        alerta = " ¡ADVERTENCIA: Cerca de resonancia (0.8 < r < 1.2)!" if (0.8 < r < 1.2) else ""
        self.lbl_resumen.config(
            text=(
                f"r = {r:.3f} | X_estac = {params['X']:.4f} m\n"
                f"ϕ = {np.degrees(params['phi']):.1f}° | TR = {params['TR']:.3f}\n"
                f"fn = {sis.fn:.2f} Hz | ζ = {sis.zeta:.3f}{alerta}"
            )
        )
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "desplazamiento_m": x_num,
            "velocidad_ms": v_num,
            "energia_J": energia,
        }

    def _simular_2gdl(self, escala_c: float) -> None:
        d = self._leer_floats(self.vars_2gdl)
        if d["t_max"] <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")

        sis = SistemaVibratorio(
            m1=d["m1"],
            m2=d["m2"],
            k1=d["k1"],
            k2=d["k2"],
            c1=d["c1"] * escala_c,
            c2=d["c2"] * escala_c,
        )
        sol = Solucionador(sis)
        freqs, modos = sis.modos_2gdl()

        modo_sel = self.modo_var.get()
        if modo_sel == "Modo 1":
            y0 = np.array([0.05 * modos[0, 0], 0.05 * modos[1, 0], 0.0, 0.0])
        elif modo_sel == "Modo 2":
            y0 = np.array([0.05 * modos[0, 1], 0.05 * modos[1, 1], 0.0, 0.0])
        else:
            y0 = np.array([d["x1_0"], d["x2_0"], 0.0, 0.0])

        t = np.linspace(0.0, d["t_max"], 800)
        x1, v1, x2, v2 = sol.simular_2gdl(t, y0)
        e_tot = 0.5 * sis.m1 * v1**2 + 0.5 * sis.m2 * v2**2

        if self.superponer_var.get():
            self.curvas_guardadas.append(
                {"t": t, "x": x1, "label": f"x1 prev c1={sis.c1:.0f}"}
            )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        ax00.plot(t, x1, label="Masa suspendida x1(t)")
        ax00.plot(t, x2, label="Masa no suspendida x2(t)")
        for prev in self.curvas_guardadas[-3:]:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title("Respuesta temporal (2 GDL)")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("Desplazamiento (m)")
        ax00.legend(fontsize=8)

        nodos = [1, 2]
        ax01.plot(nodos, modos[:, 0], "o-", label=f"Modo 1 (w1={freqs[0]:.2f} rad/s)")
        ax01.plot(nodos, modos[:, 1], "s--", label=f"Modo 2 (w2={freqs[1]:.2f} rad/s)")
        ax01.set_xticks([1, 2])
        ax01.set_xticklabels(["m1 (carrocería)", "m2 (rueda)"])
        ax01.set_title("Modos de vibración")
        ax01.set_ylabel("Amplitud normalizada")
        ax01.legend(fontsize=8)

        ax10.plot(x1, x2)
        ax10.set_title("Acoplamiento x1 vs x2")
        ax10.set_xlabel("x1 (m)")
        ax10.set_ylabel("x2 (m)")

        ax11.plot(t, e_tot)
        ax11.set_title("Energía cinética total (2 GDL)")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("Ec (J)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        f1_hz = freqs[0] / (2.0 * np.pi)
        f2_hz = freqs[1] / (2.0 * np.pi)
        self.lbl_resumen.config(
            text=(
                f"f1 = {f1_hz:.2f} Hz ({freqs[0]:.2f} rad/s)\n"
                f"f2 = {f2_hz:.2f} Hz ({freqs[1]:.2f} rad/s)\n"
                f"Modo 1: [{modos[0,0]:.2f}, {modos[1,0]:.2f}]\n"
                f"Modo 2: [{modos[0,1]:.2f}, {modos[1,1]:.2f}]"
            )
        )
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "x1_m": x1,
            "v1_ms": v1,
            "x2_m": x2,
            "v2_ms": v2,
            "energia_cinetica_J": e_tot,
        }

    def exportar_csv(self) -> None:
        """Exporta los resultados numéricos actuales a un archivo CSV."""
        if not self.ultimo_csv_data:
            messagebox.showwarning("Sin datos", "Primero ejecute una simulación.")
            return
        ruta = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv")],
            title="Guardar resultados en CSV",
        )
        if not ruta:
            return
        encabezados = list(self.ultimo_csv_data.keys())
        matriz = np.column_stack([self.ultimo_csv_data[k] for k in encabezados])
        np.savetxt(
            Path(ruta),
            matriz,
            delimiter=",",
            header=",".join(encabezados),
            comments="",
        )
        messagebox.showinfo("Exportado", f"Datos guardados en:\n{ruta}")

    def exportar_png(self) -> None:
        """Exporta la figura actual de Matplotlib a PNG."""
        ruta = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("Imagen PNG", "*.png")],
            title="Guardar gráfica en PNG",
        )
        if not ruta:
            return
        self.fig.savefig(Path(ruta), dpi=300)
        messagebox.showinfo("Exportado", f"Gráfica guardada en:\n{ruta}")


if __name__ == "__main__":
    app = VentanaPrincipal()
    app.mainloop()
