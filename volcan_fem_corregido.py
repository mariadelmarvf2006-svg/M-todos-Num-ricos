import time
import warnings

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MultipleLocator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

warnings.filterwarnings("ignore")

# ============================================================================
# ESTILO GLOBAL
# ============================================================================
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.constrained_layout.use": True,
    }
)

FS_PANEL = 11
FS_LEGEND = 10
FS_CBAR = 11
MOSTRAR_FIGURAS = True


def guardar_figura(fig, nombre):
    """Guarda una figura sin cortar etiquetas y, opcionalmente, la muestra."""
    fig.savefig(nombre, dpi=300, bbox_inches="tight", pad_inches=0.08)
    if MOSTRAR_FIGURAS:
        plt.show()
    plt.close(fig)
    print(f"    OK {nombre}")


def formato_colorbar(cbar, label):
    cbar.set_label(label, fontsize=FS_CBAR, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)


def panel_label(ax, txt):
    ax.text(
        0.02,
        0.96,
        txt,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FS_PANEL,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.55),
    )


# ============================================================================
# CONSTANTES GLOBALES
# ============================================================================
km_to_m = 1000.0
seg_por_ano = 365.25 * 24 * 3600

L = 30.0 * km_to_m
H = 30.0 * km_to_m
A_VOL = 3.0 * km_to_m
SIGMA = 4.0 * km_to_m
XC = L / 2.0
H1 = 10.0 * km_to_m
H2 = 20.0 * km_to_m
A1 = 1.5 * km_to_m
A2 = 0.5 * km_to_m

MAT = {
    1: {"name": "Granito", "rho": 2700, "cp": 850, "k": 3.0, "alpha": 1.31e-6, "Q": 2.5e-6},
    2: {"name": "Basalto", "rho": 2900, "cp": 850, "k": 2.1, "alpha": 0.85e-6, "Q": 0.6e-6},
    3: {"name": "Peridotita", "rho": 3300, "cp": 1100, "k": 3.5, "alpha": 0.96e-6, "Q": 0.0},
}


# ============================================================================
# GEOMETRIA
# ============================================================================
def f_superficie(x):
    return A_VOL * np.exp(-((x - XC) ** 2) / (2 * SIGMA**2))


def g1_conrad(x):
    return -H1 - A1 * np.exp(-((x - XC) ** 2) / (2 * SIGMA**2))


def g2_moho(x):
    return -H2 - A2 * np.exp(-((x - XC) ** 2) / (2 * SIGMA**2))


# ============================================================================
# NUCLEO FEM
# ============================================================================
def build_mesh(nx, ny):
    x_coord = np.linspace(0, L, nx)
    y_logical = np.linspace(0, 1, ny)
    X, _ = np.meshgrid(x_coord, y_logical)
    Y_fis = np.zeros_like(X)

    for i in range(nx):
        surf = f_superficie(x_coord[i])
        Y_fis[:, i] = -H + y_logical * (surf + H)

    return x_coord, X, Y_fis


def classify_nodes(X_flat, Y_flat, x_coord, nx, ny):
    col_idx = np.tile(np.arange(nx), ny)
    lim_c = g1_conrad(x_coord[col_idx])
    lim_m = g2_moho(x_coord[col_idx])

    capas = np.full(nx * ny, 3, dtype=int)
    capas[Y_flat > lim_m] = 2
    capas[Y_flat > lim_c] = 1
    return capas


def shape_Q4(xi, eta):
    N = 0.25 * np.array(
        [
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ]
    )
    dN = 0.25 * np.array(
        [
            [-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
            [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)],
        ]
    )
    return N, dN


def assemble(nx, ny, X_flat, Y_flat, alpha_n, Q_n, rhocp_n):
    n_nd = nx * ny
    gp = 1.0 / np.sqrt(3.0)
    GPs = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    M_g = lil_matrix((n_nd, n_nd))
    K_g = lil_matrix((n_nd, n_nd))
    F_g = np.zeros(n_nd)

    def nd(j, i):
        return j * nx + i

    for ej in range(ny - 1):
        for ei in range(nx - 1):
            en = [nd(ej, ei), nd(ej, ei + 1), nd(ej + 1, ei + 1), nd(ej + 1, ei)]
            xe = X_flat[en]
            ye = Y_flat[en]
            ae = np.mean(alpha_n[en])
            Se = np.mean(Q_n[en]) / np.mean(rhocp_n[en])
            Ke = np.zeros((4, 4))
            Me = np.zeros((4, 4))
            Fe = np.zeros(4)

            for xi, eta in GPs:
                N, dN = shape_Q4(xi, eta)
                J = dN @ np.column_stack((xe, ye))
                detJ = np.linalg.det(J)
                if abs(detJ) < 1e-14:
                    continue
                dNx = np.linalg.inv(J) @ dN
                Ke += ae * (dNx.T @ dNx) * detJ
                Me += np.outer(N, N) * detJ
                Fe += Se * N * detJ

            for a in range(4):
                F_g[en[a]] += Fe[a]
                for b in range(4):
                    K_g[en[a], en[b]] += Ke[a, b]
                    M_g[en[a], en[b]] += Me[a, b]

    return M_g.tocsr(), K_g.tocsr(), F_g


def neumann_basal(F_g, nx, ny, X_flat, rhocp_n, q0):
    gp = 1.0 / np.sqrt(3.0)

    def nd(j, i):
        return j * nx + i

    for ei in range(nx - 1):
        n0 = nd(0, ei)
        n1 = nd(0, ei + 1)
        fac = q0 / (0.5 * (rhocp_n[n0] + rhocp_n[n1]))
        length = X_flat[n1] - X_flat[n0]

        for xi, w in [(-gp, 1.0), (gp, 1.0)]:
            N_e = 0.5 * np.array([1 - xi, 1 + xi])
            ds = w * length / 2
            F_g[n0] += fac * N_e[0] * ds
            F_g[n1] += fac * N_e[1] * ds

    return F_g


def dirichlet_penalty(A_mat, nodes, penalty=1e30):
    A_lil = lil_matrix(A_mat)
    for n in nodes:
        A_lil[n, :] = 0.0
        A_lil[n, n] = penalty
    return A_lil.tocsr()


def run_simulation(
    nx=60,
    ny=80,
    dt_anos=20000,
    nt=50,
    q0=0.065,
    deltaT=800.0,
    r=2e3,
    x0=15e3,
    y0=-5e3,
    Ts=15.0,
    G=25.0 / km_to_m,
    snapshots=None,
    verbose=True,
):
    t0 = time.time()
    dt = dt_anos * seg_por_ano

    x_coord, X, Y_fis = build_mesh(nx, ny)
    Xf = X.ravel()
    Yf = Y_fis.ravel()

    capas = classify_nodes(Xf, Yf, x_coord, nx, ny)
    alpha_n = np.array([MAT[c]["alpha"] for c in capas])
    Q_n = np.array([MAT[c]["Q"] for c in capas])
    rhocp_n = np.array([MAT[c]["rho"] * MAT[c]["cp"] for c in capas])
    k_n = np.array([MAT[c]["k"] for c in capas])

    T = Ts + G * np.maximum(-Yf, 0.0) + deltaT * np.exp(-((Xf - x0) ** 2 + (Yf - y0) ** 2) / r**2)

    M_g, K_g, F_g = assemble(nx, ny, Xf, Yf, alpha_n, Q_n, rhocp_n)
    F_g = neumann_basal(F_g, nx, ny, Xf, rhocp_n, q0)

    def nd(j, i):
        return j * nx + i

    dir_nd = [nd(ny - 1, i) for i in range(nx)]
    A_bc = dirichlet_penalty(M_g + dt * K_g, dir_nd)

    if snapshots is None:
        snapshots = {0, nt // 4, nt // 2, nt - 1}

    T_hist = {}
    t_hist = {}
    delta_hist = []
    energy_hist = []

    for paso in range(nt):
        T_old = T.copy()
        b = M_g @ T + dt * F_g
        b[dir_nd] = 1e30 * Ts
        T = spsolve(A_bc, b)

        delta = np.max(np.abs(T - T_old)) / (np.max(np.abs(T)) + 1e-10)
        delta_hist.append(float(delta))
        t_act = (paso + 1) * dt_anos
        energy_hist.append(float(np.dot(rhocp_n, T)))

        if paso in snapshots:
            T_hist[paso] = T.copy()
            t_hist[paso] = t_act

        if verbose and (paso == 0 or (paso + 1) % 10 == 0):
            print(
                f"  Paso {paso + 1:3d}/{nt} | t = {t_act / 1e6:.3f} Ma | "
                f"T_max = {T.max():.1f} C | T_min = {T.min():.1f} C | "
                f"dT_rel = {delta:.2e}"
            )

    if verbose:
        print(f"  Computo: {time.time() - t0:.1f} s")

    return {
        "T": T,
        "T_hist": T_hist,
        "tiempo_anos": t_hist,
        "delta_hist": delta_hist,
        "energy_hist": energy_hist,
        "X": X,
        "Y_fisico": Y_fis,
        "x_coord": x_coord,
        "capas": capas,
        "rhocp_n": rhocp_n,
        "k_n": k_n,
        "nx": nx,
        "ny": ny,
        "dt_anos": dt_anos,
        "nt": nt,
        "q0": q0,
        "deltaT": deltaT,
        "r": r,
    }


# ============================================================================
# UTILIDADES DE GRAFICACION
# ============================================================================
def _lineas_geol(ax, x_coord, labels=False):
    xk = x_coord / km_to_m
    ax.plot(xk, f_superficie(x_coord) / km_to_m, color="#9be7c0", lw=1.3, label="Superficie" if labels else None)
    ax.plot(xk, g1_conrad(x_coord) / km_to_m, color="white", lw=1.0, ls="--", label="Conrad" if labels else None)
    ax.plot(xk, g2_moho(x_coord) / km_to_m, color="#f4d03f", lw=1.0, ls=":", label="Moho" if labels else None)


def _format_map_axis(ax, ylabel=True):
    ax.set_xlim(0, L / km_to_m)
    ax.set_ylim(-H / km_to_m, A_VOL / km_to_m + 0.5)
    ax.set_xlabel("x (km)", fontsize=12, fontweight="bold")
    if ylabel:
        ax.set_ylabel("z (km)", fontsize=12, fontweight="bold")
    else:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.18, linestyle=":")


def _safe_contour(ax, X_km, Y_km, T_2d, step=150):
    tmin = float(np.nanmin(T_2d))
    tmax = float(np.nanmax(T_2d))
    levels = np.arange(np.ceil(tmin / step) * step, tmax, step)
    if len(levels) >= 2:
        cs = ax.contour(X_km, Y_km, T_2d, levels=levels, colors="white", linewidths=0.45, alpha=0.55)
        ax.clabel(cs, fmt="%d C", fontsize=8, inline=True)


# ============================================================================
# FIGURAS
# ============================================================================
def figura1_capas(res):
    nx, ny = res["nx"], res["ny"]
    capas_2d = res["capas"].reshape(ny, nx)
    X_km = res["X"] / km_to_m
    Y_km = res["Y_fisico"] / km_to_m
    xc = res["x_coord"]

    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    cmap_c = ListedColormap(["#f6d365", "#b87333", "#59412b"])
    norm_c = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap_c.N)
    pcm = ax.pcolormesh(X_km, Y_km, capas_2d, cmap=cmap_c, norm=norm_c, shading="auto")

    _lineas_geol(ax, xc, labels=True)
    cbar = fig.colorbar(pcm, ax=ax, ticks=[1, 2, 3], pad=0.015, shrink=0.92)
    cbar.ax.set_yticklabels(["Granito", "Basalto", "Peridotita"])
    formato_colorbar(cbar, "Litologia")

    ax.text(28.5, -5, "Granito", color="white", fontsize=9, ha="right", fontweight="bold")
    ax.text(28.5, -15, "Basalto", color="white", fontsize=9, ha="right", fontweight="bold")
    ax.text(28.5, -25, "Peridotita", color="white", fontsize=9, ha="right", fontweight="bold")
    _format_map_axis(ax)
    ax.yaxis.set_minor_locator(MultipleLocator(2))
    ax.legend(loc="lower left", framealpha=0.85, fontsize=FS_LEGEND)
    guardar_figura(fig, "fig1_capas_geologicas.png")


def figura2_evolucion(res):
    nx, ny = res["nx"], res["ny"]
    T_hist = res["T_hist"]
    t_anos = res["tiempo_anos"]
    X_km = res["X"] / km_to_m
    Y_km = res["Y_fisico"] / km_to_m
    xc = res["x_coord"]

    snap_keys = sorted(T_hist.keys())
    T_all = np.concatenate([T_hist[k] for k in snap_keys])
    vmin, vmax = float(T_all.min()), float(T_all.max())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.ravel()
    cf = None

    for ax, paso in zip(axes, snap_keys):
        T_2d = T_hist[paso].reshape(ny, nx)
        t_ma = t_anos[paso] / 1e6
        cf = ax.pcolormesh(X_km, Y_km, T_2d, cmap="magma", shading="auto", vmin=vmin, vmax=vmax)
        _safe_contour(ax, X_km, Y_km, T_2d, step=150)
        _lineas_geol(ax, xc)
        ax.plot(15, -5, "c*", ms=8, zorder=5)
        _format_map_axis(ax)
        panel_label(ax, f"t = {t_ma:.2f} Ma")

    cbar = fig.colorbar(cf, ax=axes, location="right", shrink=0.86, pad=0.02)
    formato_colorbar(cbar, "Temperatura (C)")
    guardar_figura(fig, "fig2_evolucion_temporal.png")


def figura3_campo_final(res):
    nx, ny = res["nx"], res["ny"]
    T_fin = res["T"].reshape(ny, nx)
    X_km = res["X"] / km_to_m
    Y_km = res["Y_fisico"] / km_to_m
    xc = res["x_coord"]
    ix_mid = nx // 2

    fig, (ax_m, ax_p) = plt.subplots(
        1,
        2,
        figsize=(12, 5.3),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )

    cf = ax_m.pcolormesh(X_km, Y_km, T_fin, cmap="magma", shading="auto")
    _safe_contour(ax_m, X_km, Y_km, T_fin, step=120)
    _lineas_geol(ax_m, xc, labels=True)
    ax_m.plot(15, -5, "c*", ms=10, label="Camara magmatica", zorder=5)
    _format_map_axis(ax_m)
    ax_m.legend(loc="lower left", framealpha=0.85, fontsize=FS_LEGEND)
    cbar = fig.colorbar(cf, ax=ax_m, pad=0.015, shrink=0.92)
    formato_colorbar(cbar, "Temperatura (C)")

    ax_p.plot(T_fin[:, ix_mid], Y_km[:, ix_mid], color="#e74c3c", lw=2.0)
    ax_p.axhline(g1_conrad(xc[ix_mid]) / km_to_m, color="#3498db", ls="--", lw=1.1, label="Conrad")
    ax_p.axhline(g2_moho(xc[ix_mid]) / km_to_m, color="#f39c12", ls=":", lw=1.1, label="Moho")
    ax_p.set_xlabel("Temperatura (C)")
    ax_p.set_ylabel("Profundidad (km)")
    ax_p.set_ylim(Y_km.min(), Y_km.max())
    ax_p.grid(alpha=0.25, linestyle=":")
    ax_p.legend(fontsize=FS_LEGEND, framealpha=0.85)
    guardar_figura(fig, "fig3_campo_final.png")


def figura4_convergencia(res):
    delta = np.asarray(res["delta_hist"])
    dt_a = res["dt_anos"]
    nt = res["nt"]

    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    ax.semilogy(np.arange(1, nt + 1), delta, color="#3498db", lw=2.0, marker="o", ms=3.5, markevery=5)
    ax.set_xlabel(f"Paso de tiempo (dt = {dt_a / 1e3:.0f} ka)")
    ax.set_ylabel("Cambio relativo")
    ax.grid(alpha=0.3, which="both", linestyle=":")
    ax.set_xlim(1, nt)
    ax.annotate(
        f"Final: {delta[-1]:.2e}",
        xy=(nt, delta[-1]),
        xytext=(nt * 0.62, delta[-1] * 7),
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=8,
    )
    guardar_figura(fig, "fig4_convergencia.png")


def figura6_convergencia_malla():
    meshes = [(15, 20), (30, 40), (60, 80)]
    dt_anos = 20000
    nt_half = 25

    T_cam = []
    T_max_v = []
    n_nd_v = []
    hx_v = []

    print("\n  Ejecutando convergencia de malla...")
    for nx, ny in meshes:
        print(f"    Malla {nx}x{ny}...", end="", flush=True)
        res = run_simulation(nx=nx, ny=ny, dt_anos=dt_anos, nt=nt_half, snapshots={nt_half - 1}, verbose=False)
        Tf = res["T"]
        Xf = res["X"].ravel()
        Yf = res["Y_fisico"].ravel()
        idx = np.argmin((Xf - 15e3) ** 2 + (Yf + 5e3) ** 2)
        T_cam.append(float(Tf[idx]))
        T_max_v.append(float(Tf.max()))
        n_nd_v.append(nx * ny)
        hx_v.append(L / (nx - 1) / km_to_m)
        print(f" T_camara = {Tf[idx]:.2f} C")

    T_ref = T_cam[-1]
    errores = [abs(T - T_ref) / (abs(T_ref) + 1e-10) for T in T_cam]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    ax1, ax2 = axes

    ax1.plot(n_nd_v, T_cam, "o-", color="#e74c3c", lw=2.2, ms=7, label="T camara")
    ax1.plot(n_nd_v, T_max_v, "s--", color="#3498db", lw=1.8, ms=6, label="T maxima")
    for n, T, m in zip(n_nd_v, T_cam, meshes):
        ax1.annotate(f"{m[0]}x{m[1]}", (n, T), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax1.set_xlabel("Nodos totales")
    ax1.set_ylabel("T (C)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    err_pct = [max(e * 100, 1e-5) for e in errores]
    ax2.loglog(hx_v, err_pct, "o-", color="#2ecc71", lw=2.2, ms=7, label="Error relativo")
    if len(hx_v) >= 2:
        h_arr = np.array(hx_v)
        ref = err_pct[-2] * (h_arr / h_arr[-2]) ** 2
        ax2.loglog(h_arr[:-1], ref[:-1], "k--", alpha=0.55, label="O(h^2)")
    for h, e, m in zip(hx_v, err_pct, meshes):
        ax2.annotate(f"{m[0]}x{m[1]}", (h, e), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax2.set_xlabel("Tamano de elemento hx (km)")
    ax2.set_ylabel("Error (%)")
    ax2.legend()
    ax2.grid(alpha=0.3, which="both")

    guardar_figura(fig, "fig6_convergencia_malla.png")
    return hx_v, T_cam, errores


def figura7_parametrico_q0():
    q0_lst = [0.040, 0.065, 0.090]
    colors = ["#3498db", "#e74c3c", "#f39c12"]
    labels = ["q0 = 0.040 W/m2", "q0 = 0.065 W/m2", "q0 = 0.090 W/m2"]
    nx, ny = 60, 80

    print("\n  Ejecutando parametrico q0...")
    sims = {}
    for q0 in q0_lst:
        print(f"    q0 = {q0:.3f} W/m2...", end="", flush=True)
        sims[q0] = run_simulation(nx=nx, ny=ny, dt_anos=20000, nt=50, q0=q0, verbose=False)
        print(" OK")

    xc = sims[q0_lst[0]]["x_coord"]
    ix_mid = nx // 2
    T_all = np.concatenate([sims[q]["T"] for q in q0_lst])
    vmin, vmax = float(T_all.min()), float(T_all.max())

    fig = plt.figure(figsize=(13.5, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    axes_map = [fig.add_subplot(gs[0, j]) for j in range(3)]
    ax_per = fig.add_subplot(gs[1, 0])
    ax_con = fig.add_subplot(gs[1, 1])
    ax_tmax = fig.add_subplot(gs[1, 2])

    cf_ref = None
    for ax, q0, lbl in zip(axes_map, q0_lst, labels):
        res = sims[q0]
        T_2d = res["T"].reshape(ny, nx)
        Xk = res["X"] / km_to_m
        Yk = res["Y_fisico"] / km_to_m
        cf_ref = ax.pcolormesh(Xk, Yk, T_2d, cmap="magma", vmin=vmin, vmax=vmax, shading="auto")
        _safe_contour(ax, Xk, Yk, T_2d, step=180)
        _lineas_geol(ax, xc)
        ax.plot(15, -5, "c*", ms=7)
        _format_map_axis(ax)
        panel_label(ax, lbl)

    cbar = fig.colorbar(cf_ref, ax=axes_map, location="right", shrink=0.82, pad=0.015)
    formato_colorbar(cbar, "Temperatura (C)")

    for q0, color, lbl in zip(q0_lst, colors, labels):
        res = sims[q0]
        T_2d = res["T"].reshape(ny, nx)
        Yk = res["Y_fisico"] / km_to_m
        ax_per.plot(T_2d[:, ix_mid], Yk[:, ix_mid], color=color, lw=2.0, label=lbl)
        ax_con.semilogy(range(1, 51), res["delta_hist"], color=color, lw=1.7, label=lbl)
        sk = sorted(res["T_hist"].keys())
        Tmx = [res["T_hist"][k].max() for k in sk]
        t_ma = [res["tiempo_anos"][k] / 1e6 for k in sk]
        ax_tmax.plot(t_ma, Tmx, "o-", color=color, lw=1.8, ms=5, label=lbl)

    y_con = g1_conrad(xc[ix_mid]) / km_to_m
    y_mho = g2_moho(xc[ix_mid]) / km_to_m
    ax_per.axhline(y_con, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax_per.axhline(y_mho, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax_per.set_xlabel("T (C)")
    ax_per.set_ylabel("z (km)")
    ax_per.grid(alpha=0.3)
    ax_per.legend(fontsize=FS_LEGEND)

    ax_con.set_xlabel("Paso de tiempo")
    ax_con.set_ylabel("Cambio relativo")
    ax_con.grid(alpha=0.3, which="both")
    ax_con.legend(fontsize=FS_LEGEND)

    ax_tmax.set_xlabel("Tiempo (Ma)")
    ax_tmax.set_ylabel("Tmax (C)")
    ax_tmax.grid(alpha=0.3)
    ax_tmax.legend(fontsize=FS_LEGEND)

    guardar_figura(fig, "fig7_parametrico_q0.png")
    return sims


def figura8_parametrico_camara():
    r_lst = [1e3, 2e3, 3e3]
    dT_lst = [400.0, 800.0, 1200.0]
    col_r = ["#3498db", "#e74c3c", "#f39c12"]
    col_dT = ["#2ecc71", "#9b59b6", "#c0392b"]
    lab_r = ["r = 1 km", "r = 2 km", "r = 3 km"]
    lab_dT = ["dT = 400 C", "dT = 800 C", "dT = 1200 C"]
    nx, ny = 60, 80

    print("\n  Ejecutando parametrico camara magmatica...")
    sims_r = {}
    sims_dT = {}
    for r in r_lst:
        print(f"    r = {r / 1e3:.0f} km...", end="", flush=True)
        sims_r[r] = run_simulation(nx=nx, ny=ny, dt_anos=20000, nt=50, r=r, verbose=False)
        print(" OK")
    for dT in dT_lst:
        print(f"    dT = {dT:.0f} C...", end="", flush=True)
        sims_dT[dT] = run_simulation(nx=nx, ny=ny, dt_anos=20000, nt=50, deltaT=dT, verbose=False)
        print(" OK")

    xc = sims_r[r_lst[0]]["x_coord"]
    ix_mid = nx // 2

    fig = plt.figure(figsize=(14, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.95])

    def map_row(sims, vals, labels, row, cmap):
        axes = [fig.add_subplot(gs[row, j]) for j in range(3)]
        T_all = np.concatenate([sims[v]["T"] for v in vals])
        vmin, vmax = float(T_all.min()), float(T_all.max())
        cf_ref = None
        for j, (ax, v, lbl) in enumerate(zip(axes, vals, labels)):
            res = sims[v]
            T_2d = res["T"].reshape(ny, nx)
            Xk = res["X"] / km_to_m
            Yk = res["Y_fisico"] / km_to_m
            cf_ref = ax.pcolormesh(Xk, Yk, T_2d, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
            _safe_contour(ax, Xk, Yk, T_2d, step=180)
            _lineas_geol(ax, xc)
            ax.plot(15, -5, "c*", ms=7)
            _format_map_axis(ax, ylabel=(j == 0))
            panel_label(ax, lbl)
        cbar = fig.colorbar(cf_ref, ax=axes, location="right", shrink=0.80, pad=0.015)
        formato_colorbar(cbar, "Temperatura (C)")
        return axes

    map_row(sims_r, r_lst, lab_r, 0, "magma")
    map_row(sims_dT, dT_lst, lab_dT, 1, "inferno")

    ax_r = fig.add_subplot(gs[2, 0])
    ax_dT = fig.add_subplot(gs[2, 1])
    ax_ev = fig.add_subplot(gs[2, 2])

    y_con = g1_conrad(xc[ix_mid]) / km_to_m
    y_mho = g2_moho(xc[ix_mid]) / km_to_m

    for v, col, lbl in zip(r_lst, col_r, lab_r):
        T_2d = sims_r[v]["T"].reshape(ny, nx)
        Yk = sims_r[v]["Y_fisico"] / km_to_m
        ax_r.plot(T_2d[:, ix_mid], Yk[:, ix_mid], color=col, lw=1.8, label=lbl)
    ax_r.axhline(y_con, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax_r.axhline(y_mho, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax_r.set_xlabel("T (C)")
    ax_r.set_ylabel("z (km)")
    ax_r.grid(alpha=0.3)
    ax_r.legend(fontsize=FS_LEGEND)

    for v, col, lbl in zip(dT_lst, col_dT, lab_dT):
        T_2d = sims_dT[v]["T"].reshape(ny, nx)
        Yk = sims_dT[v]["Y_fisico"] / km_to_m
        ax_dT.plot(T_2d[:, ix_mid], Yk[:, ix_mid], color=col, lw=1.8, label=lbl)
    ax_dT.axhline(y_con, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax_dT.axhline(y_mho, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax_dT.set_xlabel("T (C)")
    ax_dT.set_ylabel("")
    ax_dT.tick_params(labelleft=False)
    ax_dT.grid(alpha=0.3)
    ax_dT.legend(fontsize=FS_LEGEND)

    combos = [
        (1e3, 400, "#3498db", "r=1 km, dT=400 C"),
        (2e3, 800, "#e74c3c", "r=2 km, dT=800 C"),
        (3e3, 1200, "#f39c12", "r=3 km, dT=1200 C"),
    ]
    print("    Simulando combinaciones extremas...", end="", flush=True)
    for r_c, dT_c, col, lbl in combos:
        rc = run_simulation(nx=nx, ny=ny, dt_anos=20000, nt=50, r=r_c, deltaT=dT_c, verbose=False)
        sk = sorted(rc["T_hist"].keys())
        Tmx = [rc["T_hist"][k].max() for k in sk]
        t_ma = [rc["tiempo_anos"][k] / 1e6 for k in sk]
        ax_ev.plot(t_ma, Tmx, "o-", color=col, lw=1.8, ms=5, label=lbl)
    print(" OK")

    ax_ev.set_xlabel("t (Ma)")
    ax_ev.set_ylabel("Tmax (C)")
    ax_ev.grid(alpha=0.3)
    ax_ev.legend(fontsize=FS_LEGEND)

    guardar_figura(fig, "fig8_parametrico_camara.png")
    return sims_r, sims_dT


def figura11_perfiles_multiples(res):
    nx, ny = res["nx"], res["ny"]
    T_fin = res["T"].reshape(ny, nx)
    Y_km = res["Y_fisico"] / km_to_m
    xc = res["x_coord"]
    ix_mid = nx // 2

    y_con = g1_conrad(xc[ix_mid]) / km_to_m
    y_mho = g2_moho(xc[ix_mid]) / km_to_m

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    ax1, ax2 = axes

    x_pos = [5, 10, 15, 20, 25]
    cmap1 = plt.colormaps["viridis"]
    for i, x_km_p in enumerate(x_pos):
        ix = np.argmin(np.abs(xc - x_km_p * km_to_m))
        col = cmap1(i / (len(x_pos) - 1))
        ax1.plot(T_fin[:, ix], Y_km[:, ix], color=col, lw=1.9, label=f"x = {x_km_p} km")

    ax1.axhline(y_con, color="#3498db", ls="--", lw=1.0, alpha=0.8, label="Conrad")
    ax1.axhline(y_mho, color="#f39c12", ls=":", lw=1.0, alpha=0.8, label="Moho")
    ax1.set_xlabel("T (C)")
    ax1.set_ylabel("z (km)")
    ax1.legend(fontsize=FS_LEGEND, ncol=2, framealpha=0.85)
    ax1.grid(alpha=0.3)

    depths = [-2, -5, -10, -15, -20, -25]
    cmap2 = plt.colormaps["plasma"]
    x_range = xc / km_to_m

    for i, d_km in enumerate(depths):
        T_h = []
        for ix in range(nx):
            Ycol = Y_km[:, ix]
            Tcol = T_fin[:, ix]
            if d_km < Ycol.min() or d_km > Ycol.max():
                T_h.append(np.nan)
            else:
                # Ycol ya esta ordenado de menor a mayor. np.interp necesita ese orden.
                T_h.append(float(np.interp(d_km, Ycol, Tcol)))
        col = cmap2(0.1 + 0.8 * i / (len(depths) - 1))
        ax2.plot(x_range, T_h, color=col, lw=1.9, label=f"y = {d_km} km")

    ax2.axvline(x=15, color="cyan", ls="--", lw=1.0, alpha=0.8, label="Eje volcanico")
    ax2.set_xlabel("x (km)")
    ax2.set_ylabel("T (C)")
    ax2.legend(fontsize=FS_LEGEND, ncol=2, framealpha=0.85)
    ax2.grid(alpha=0.3)

    guardar_figura(fig, "fig11_perfiles_multiples.png")


# ============================================================================
# PROGRAMA PRINCIPAL
# ============================================================================
if __name__ == "__main__":
    SEP = "=" * 68

    print(SEP)
    print("  SIMULACION FEM - DISTRIBUCION DE TEMPERATURA EN UN VOLCAN")
    print("  Version corregida: figuras limpias y sin superposicion")
    print(SEP)

    print("\n" + "-" * 68)
    print("  [1/5] SIMULACION BASE (60x80 nodos, 1.0 Ma, dt = 20 ka)")
    print("-" * 68 + "\n")
    res_base = run_simulation(
        nx=60,
        ny=80,
        dt_anos=20000,
        nt=50,
        q0=0.065,
        deltaT=800.0,
        r=2e3,
        x0=15e3,
        y0=-5e3,
        snapshots={0, 12, 24, 49},
        verbose=True,
    )

    print("\n  Generando figuras base 1-4...")
    figura1_capas(res_base)
    figura2_evolucion(res_base)
    figura3_campo_final(res_base)
    figura4_convergencia(res_base)

    print("\n" + "-" * 68)
    print("  [2/5] CONVERGENCIA DE MALLA")
    print("-" * 68)
    figura6_convergencia_malla()

    print("\n" + "-" * 68)
    print("  [3/5] ESTUDIO PARAMETRICO - FLUJO BASAL q0")
    print("-" * 68)
    figura7_parametrico_q0()

    print("\n" + "-" * 68)
    print("  [4/5] ESTUDIO PARAMETRICO - CAMARA MAGMATICA")
    print("-" * 68)
    figura8_parametrico_camara()

    print("\n" + "-" * 68)
    print("  [5/5] POST-PROCESAMIENTO FINAL - PERFILES")
    print("-" * 68)
    figura11_perfiles_multiples(res_base)

    print("\n" + SEP)
    print("  SIMULACION COMPLETA - 8 figuras generadas")
    print(SEP)
    for f in [
        "fig1_capas_geologicas.png",
        "fig2_evolucion_temporal.png",
        "fig3_campo_final.png",
        "fig4_convergencia.png",
        "fig6_convergencia_malla.png",
        "fig7_parametrico_q0.png",
        "fig8_parametrico_camara.png",
        "fig11_perfiles_multiples.png",
    ]:
        print(f"    {f}")
    print(SEP)
