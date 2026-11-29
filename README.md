# Simulador de Vibraciones Mecánicas (1 y 2 GDL)

Aplicación de escritorio con interfaz gráfica desarrollada en Python para el curso **Programación para Ingenieros** (Departamento de Ingeniería Mecánica, Universidad de Córdoba).

## Módulos de simulación

1. **Vibración libre (1 GDL):**
   - Cálculo automático de frecuencia natural ($\omega_n$, $f_n$), periodo natural ($T_n$), razón de amortiguamiento ($\zeta$), frecuencia amortiguada ($\omega_d$) y clasificación del régimen de amortiguamiento.
   - Superposición de solución analítica y numérica (`scipy.integrate.solve_ivp`) con cálculo de error cuadrático medio (`RMSE`).
   - Gráficas de desplazamiento $x(t)$, diagrama de fase ($x$ vs. $\dot{x}$) y energía mecánica total $E(t)$.

2. **Vibración forzada (1 GDL):**
   - Excitación seleccionable: fuerza armónica, desbalance rotatorio o movimiento de la base.
   - Respuesta temporal completa (transitoria + estacionaria), curva de factor de amplificación $M$ vs. $r$ y curva de transmisibilidad $TR$ vs. $r$ con punto de operación.
   - Advertencia visual al operar cerca de la resonancia ($0.8 < r < 1.2$).

3. **Sistema de 2 GDL (Cuarto de vehículo):**
   - Cálculo de frecuencias naturales y modos propios mediante `scipy.linalg.eigh`.
   - Gráficas de modos de vibración y respuesta temporal de la masa suspendida ($m_1$) y no suspendida ($m_2$), con opción de excitar modos individuales.

## Requisitos e instalación

Asegúrate de tener Python 3.10 o superior instalado y ejecuta:

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python simulador_vibraciones.py
```

## Estructura del código

- `SistemaVibratorio`: modela los parámetros físicos, validación de entradas y propiedades modales de 1 y 2 GDL.
- `Solucionador`: implementa las soluciones analíticas y numéricas (`solve_ivp` y `RK4`), cálculo de energía y `RMSE`.
- `VentanaPrincipal`: interfaz gráfica en `Tkinter`/`ttk` con gráficas incrustadas de `Matplotlib`, superposición de simulaciones y exportación a CSV y PNG.