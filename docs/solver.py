import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable
import numpy as np
import sympy as sp
from scipy.integrate import cumulative_trapezoid
import scipy.linalg as sla

x_sym, t_sym = sp.symbols("x t")

def parse_function(expr: str, vars_):
    return sp.lambdify(
        vars_,
        sp.sympify(expr),
        modules=[{"heaviside": lambda z: np.heaviside(z, 1.0)}, "numpy"],
    )


def phi0(z):
    return np.exp(-(np.asarray(z, dtype=float) ** 2))


def iinterp(xg, yg, q):
    q = np.asarray(q, dtype=float)
    return np.interp(q.ravel(), xg, yg).reshape(q.shape)


def inv_mono_interp(xg, yg, q):
    q = np.asarray(q, dtype=float)
    if yg[0] <= yg[-1]:
        yy, xx = yg, xg
    else:
        yy, xx = yg[::-1], xg[::-1]
    qf = q.ravel()
    out = np.interp(qf, yy, xx)
    if len(yy) >= 2:
        dyl = yy[1] - yy[0]
        dyr = yy[-1] - yy[-2]
        sl = 0.0 if abs(dyl) < 1e-14 else (xx[1] - xx[0]) / dyl
        sr = 0.0 if abs(dyr) < 1e-14 else (xx[-1] - xx[-2]) / dyr
        ml = qf < yy[0]
        mr = qf > yy[-1]
        out[ml] = xx[0] + (qf[ml] - yy[0]) * sl
        out[mr] = xx[-1] + (qf[mr] - yy[-1]) * sr
    return out.reshape(q.shape)


@dataclass
class Ctx:
    x: np.ndarray
    t: np.ndarray
    a: Callable[[np.ndarray, float], np.ndarray]
    u: Callable[[np.ndarray, np.ndarray], np.ndarray]
    const: bool
    aval: float


def make_ctx(mode, aexpr, axt, x, t, phi, alpha=0.0, beta=0.0, d=0.0):
    if mode == "a = const":
        a0 = float(aexpr)
        af = lambda xx, tt: np.full_like(np.asarray(xx, dtype=float), a0, dtype=float)
        uf = lambda xx, tt: phi(np.asarray(xx, dtype=float) - a0 * np.asarray(tt, dtype=float))
        return Ctx(x, t, af, uf, True, a0)
    if mode == "a = a(x)":
        ax = parse_function(aexpr, x_sym)
        av = np.asarray(ax(x), dtype=float)
        if np.any(~np.isfinite(av)):
            raise ValueError("Для a(x) получены нечисловые значения на сетке")
        if np.any(np.isclose(av, 0)):
            raise ValueError("Для a(x) есть точки с a = 0")
        if not (np.all(av > 0) or np.all(av < 0)):
            raise ValueError("Для a(x) коэффициент должен сохранять знак на сетке")
        fv = cumulative_trapezoid(1.0 / av, x, initial=0.0)
        af = lambda xx, tt: np.asarray(ax(np.asarray(xx, dtype=float)), dtype=float)
        def uf(xx, tt):
            xx = np.asarray(xx, dtype=float)
            tt = np.asarray(tt, dtype=float)
            fxx = iinterp(x, fv, xx)
            xi = inv_mono_interp(x, fv, fxx - tt)
            return phi(xi)
        return Ctx(x, t, af, uf, False, 0.0)
    if mode == "a = a(t)":
        at = parse_function(aexpr, t_sym)
        av = np.asarray(at(t), dtype=float)
        sv = cumulative_trapezoid(av, t, initial=0.0)
        def af(xx, tt):
            xx = np.asarray(xx, dtype=float)
            tt = np.asarray(tt, dtype=float)
            return np.ones_like(xx, dtype=float) * np.asarray(at(tt), dtype=float)
        uf = lambda xx, tt: phi(np.asarray(xx, dtype=float) - iinterp(t, sv, tt))
        return Ctx(x, t, af, uf, False, 0.0)

    def af(xx, tt):
        xx = np.asarray(xx, dtype=float)
        tt = np.asarray(tt, dtype=float)
        if xx.ndim == 1 and tt.ndim == 1:
            xx = xx[None, :]
            tt = tt[:, None]
        if axt == "a = x - t":
            return xx - tt
        if axt == "a = x + t":
            return xx + tt
        if axt == "a = x * t":
            return xx * tt
        if axt == "a = x * exp(-t)":
            return xx * np.exp(-tt)
        if axt == "a = alpha*x + beta*t":
            return alpha * xx + beta * tt
        return alpha * xx + beta * tt + d

    def uf(xx, tt):
        xx = np.asarray(xx, dtype=float)
        tt = np.asarray(tt, dtype=float)
        if axt == "a = x - t":
            xi = np.exp(-tt) * (xx - tt - 1) + 1
        elif axt == "a = x + t":
            xi = np.exp(-tt) * (xx + tt + 1) - 1
        elif axt == "a = x * t":
            xi = xx * np.exp(-0.5 * tt**2)
        elif axt == "a = x * exp(-t)":
            xi = xx * np.exp(np.exp(-tt) - 1)
        else:
            c0 = 0.0 if axt == "a = alpha*x + beta*t" else d
            if abs(alpha) < 1e-12:
                xi = xx - 0.5 * beta * tt**2 - c0 * tt
            else:
                ea = np.exp(-alpha * tt)
                shift = beta / alpha + c0
                xi = (ea * (alpha * xx + beta * tt + shift) - shift) / alpha
        return phi(xi)

    return Ctx(x, t, af, uf, False, 0.0)


def dxdt(ctx):
    return float(ctx.x[1] - ctx.x[0]), float(ctx.t[1] - ctx.t[0])


def u0(ctx):
    U = np.zeros((len(ctx.t), len(ctx.x)), dtype=float)
    U[0] = np.asarray(ctx.u(ctx.x, ctx.t[0]), dtype=float)
    return U


def us(ctx, xv, tv):
    return float(np.asarray(ctx.u(np.array([xv]), np.array([tv])), dtype=float)[0])


def tdma(l, d, u, r):
    n = len(d)
    l, d, u, r = np.array(l, float), np.array(d, float), np.array(u, float), np.array(r, float)
    for i in range(1, n):
        if abs(d[i - 1]) < 1e-14:
            raise ValueError("Сингулярная матрица в методе прогонки")
        m = l[i - 1] / d[i - 1]
        d[i] -= m * u[i - 1]
        r[i] -= m * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (r[i] - u[i] * x[i + 1]) / d[i]
    return x


def bnd(u_next, ctx, tnext):
    u_next[0] = us(ctx, float(ctx.x[0]), tnext)
    u_next[-1] = us(ctx, float(ctx.x[-1]), tnext)


def lim_minmod(r):
    return max(0.0, min(1.0, r))


def lim_mc(r):
    return max(0.0, min(2.0 * r, 1.0), min(r, 2.0))


def s_up(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        c = (dt / dx) * ctx.a(ctx.x, float(ctx.t[n])); p, q = U[n], U[n + 1]
        for i in range(1, nx - 1):
            if c[i] >= 0:
                q[i] = p[i] - c[i] * (p[i] - p[i - 1])
            else:
                q[i] = p[i] - c[i] * (p[i + 1] - p[i])
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def s_lf(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        c = (dt / dx) * ctx.a(ctx.x, float(ctx.t[n])); p, q = U[n], U[n + 1]
        for i in range(1, nx - 1):
            q[i] = 0.5 * (p[i + 1] + p[i - 1]) - 0.5 * c[i] * (p[i + 1] - p[i - 1])
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def s_lw(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        c = (dt / dx) * ctx.a(ctx.x, float(ctx.t[n])); p, q = U[n], U[n + 1]
        for i in range(1, nx - 1):
            q[i] = p[i] - 0.5 * c[i] * (p[i + 1] - p[i - 1]) + 0.5 * c[i] ** 2 * (p[i + 1] - 2 * p[i] + p[i - 1])
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def s_mc(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        c = (dt / dx) * ctx.a(ctx.x, float(ctx.t[n])); p, q = U[n], U[n + 1]; s = p.copy()
        for i in range(1, nx - 1):
            s[i] = p[i] - c[i] * (p[i + 1] - p[i])
        for i in range(1, nx - 1):
            q[i] = 0.5 * (p[i] + s[i] - c[i] * (s[i] - s[i - 1]))
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U

def s_visc(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        p, q = U[n], U[n + 1]
        a_vals = ctx.a(ctx.x, float(ctx.t[n]))
        for i in range(1, nx - 1):
            central = -0.5 * a_vals[i] * (dt / dx) * (p[i + 1] - p[i - 1])
            diff = p[i + 1] - 2.0 * p[i] + p[i - 1]
            q[i] = p[i] + central + 0.5 * diff
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def s_rusanov(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        p, q = U[n], U[n + 1]
        a_vals = ctx.a(ctx.x, float(ctx.t[n]))
        for i in range(1, nx - 1):
            if a_vals[i] >= 0:
                flux_r = a_vals[i] * p[i]
                flux_l = a_vals[i] * p[i - 1]
            else:
                flux_r = a_vals[i] * p[i + 1]
                flux_l = a_vals[i] * p[i]
            q[i] = p[i] - (dt / dx) * (flux_r - flux_l)
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def s_godunov(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        p, q = U[n], U[n + 1]
        a_vals = ctx.a(ctx.x, float(ctx.t[n]))
        for i in range(1, nx - 1):
            if a_vals[i] >= 0:
                flux_r = a_vals[i] * p[i]
                flux_l = a_vals[i] * p[i - 1]
            else:
                flux_r = a_vals[i] * p[i + 1]
                flux_l = a_vals[i] * p[i]
            q[i] = p[i] - (dt / dx) * (flux_r - flux_l)
        bnd(q, ctx, float(ctx.t[n + 1]))
    return U


def _s_tvd_like(ctx, limiter):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        p, q = U[n], U[n + 1]
        c = (dt / dx) * ctx.a(ctx.x, float(ctx.t[n]))
        for i in range(2, nx - 2):
            ci = c[i]
            if ci >= 0:
                delm = p[i] - p[i - 1]
                dp = p[i + 1] - p[i]
                dml = p[i - 1] - p[i - 2]
                dpl = delm
            else:
                delm = p[i] - p[i + 1]
                dp = p[i - 1] - p[i]
                dml = p[i + 1] - p[i + 2]
                dpl = delm
            r = 0.0 if abs(dp) < 1e-14 else delm / dp
            rl = 0.0 if abs(dpl) < 1e-14 else dml / dpl
            ph, phl = limiter(r), limiter(rl)
            corr = ph * dp - phl * delm
            coeff = 0.5 * abs(ci) * max(0.0, 1.0 - abs(ci))
            q[i] = p[i] - abs(ci) * delm - coeff * corr
        bnd(q, ctx, float(ctx.t[n + 1]))
        q[1] = q[2]
        q[-2] = q[-3]
    return U


def s_tvd(ctx):
    return _s_tvd_like(ctx, lim_minmod)


def s_muscl(ctx):
    return _s_tvd_like(ctx, lim_mc)


def simpl(ctx, mode):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx)
    for n in range(len(ctx.t) - 1):
        tn = float(ctx.t[n + 1]); c = (dt / dx) * ctx.a(ctx.x, tn); av = ctx.a(ctx.x, tn)
        l, d, u, r = np.zeros(nx - 1), np.ones(nx), np.zeros(nx - 1), U[n].copy()
        for i in range(1, nx - 1):
            if mode == "314":
                if c[i] >= 0: d[i], l[i - 1] = 1 + c[i], -c[i]
                else: d[i], u[i] = 1 - c[i], c[i]
            elif mode == "lw":
                d[i], l[i - 1], u[i] = 1 + c[i] ** 2, -0.5 * c[i] - 0.5 * c[i] ** 2, 0.5 * c[i] - 0.5 * c[i] ** 2
            elif mode == "cn":
                if c[i] >= 0:
                    d[i], l[i - 1], r[i] = 1 + 0.5 * c[i], -0.5 * c[i], (1 - 0.5 * c[i]) * U[n, i] + 0.5 * c[i] * U[n, i - 1]
                else:
                    d[i], u[i], r[i] = 1 - 0.5 * c[i], 0.5 * c[i], (1 + 0.5 * c[i]) * U[n, i] - 0.5 * c[i] * U[n, i + 1]
            elif mode == "317":
                a, b = (1.0 if c[i] < 0 else 0.0), (1.0 if c[i] >= 0 else 0.0)
                d[i], l[i - 1], u[i] = 1 + abs(c[i]), -b * c[i], a * c[i]
            elif mode == "320":
                w = 0.2; d[i], l[i - 1], u[i] = 1 + 2 * w, -0.5 * c[i] - w, 0.5 * c[i] - w
            elif mode == "319r":
                k = 0.5 * dt * av[i] ** 2 / (dx ** 2); d[i], l[i - 1], u[i] = 1 + 2 * k, -0.5 * c[i] - k, 0.5 * c[i] - k
            elif mode == "gen":
                d[i], l[i - 1], u[i] = 1.0, -0.5 * c[i], 0.5 * c[i]
        d[0] = d[-1] = 1.0; u[0] = 0.0; l[-1] = 0.0; r[0], r[-1] = us(ctx, float(ctx.x[0]), tn), us(ctx, float(ctx.x[-1]), tn)
        U[n + 1] = tdma(l, d, u, r)
    return U


def s_318(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx); w = 0.3
    for n in range(len(ctx.t) - 1):
        tn = float(ctx.t[n + 1]); c = (dt / dx) * ctx.a(ctx.x, tn); A = np.zeros((nx, nx)); r = U[n].copy()
        for i in range(nx):
            A[i, i] = 1 + 6 * w * dt / 8
            if i + 1 < nx: A[i, i + 1] = 0.5 * c[i] - 4 * w * dt / 8
            if i - 1 >= 0: A[i, i - 1] = -0.5 * c[i] - 4 * w * dt / 8
            if i + 2 < nx: A[i, i + 2] = w * dt / 8
            if i - 2 >= 0: A[i, i - 2] = w * dt / 8
        A[0, :], A[-1, :] = 0.0, 0.0; A[0, 0], A[-1, -1] = 1.0, 1.0
        r[0], r[-1] = us(ctx, float(ctx.x[0]), tn), us(ctx, float(ctx.x[-1]), tn)
        U[n + 1] = np.linalg.solve(A, r)
    return U


def s_321(ctx):
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx); w = 0.5
    for n in range(len(ctx.t) - 1):
        tn = float(ctx.t[n + 1]); c = (dt / dx) * ctx.a(ctx.x, tn); a = ctx.a(ctx.x, tn); p = U[n]
        ux = (np.roll(p, -1) - np.roll(p, 1)) / (2 * dx); k = w * dt * (a ** 2) * np.abs(ux) / (dx ** 2)
        l, d, u, r = np.zeros(nx - 1), np.ones(nx), np.zeros(nx - 1), p.copy()
        for i in range(1, nx - 1):
            d[i], l[i - 1], u[i] = 1 + 2 * k[i], -0.5 * c[i] - k[i], 0.5 * c[i] - k[i]
        d[0] = d[-1] = 1.0; r[0], r[-1] = us(ctx, float(ctx.x[0]), tn), us(ctx, float(ctx.x[-1]), tn)
        U[n + 1] = tdma(l, d, u, r)
    return U


def s_315(ctx):
    if not ctx.const: raise ValueError("Доступно только для a = const")
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx); c = ctx.aval * dt / dx
    l0, d0, u0_ = np.full(nx - 1, -3 * c / 4), np.full(nx, 1 + c / 2), np.full(nx - 1, c / 4)
    for n in range(len(ctx.t) - 1):
        l, d, u, r = l0.copy(), d0.copy(), u0_.copy(), U[n].copy()
        d[0] = d[-1] = 1.0; u[0] = 0.0; l[-1] = 0.0
        r[0], r[-1] = us(ctx, float(ctx.x[0]), float(ctx.t[n + 1])), us(ctx, float(ctx.x[-1]), float(ctx.t[n + 1]))
        U[n + 1] = tdma(l, d, u, r)
    return U


def s_316(ctx):
    if not ctx.const: raise ValueError("Доступно только для a = const")
    U = u0(ctx); nx = len(ctx.x); dx, dt = dxdt(ctx); c = ctx.aval * dt / dx
    l0, d0 = np.full(nx - 1, -0.5 * c), np.full(nx, 1 + 0.5 * c)
    for n in range(len(ctx.t) - 1):
        r = np.zeros(nx); r[1:-1] = (1 + 0.5 * c) * U[n, 1:-1] - 0.5 * c * U[n, 2:]
        r[0], r[-1] = us(ctx, float(ctx.x[0]), float(ctx.t[n + 1])), us(ctx, float(ctx.x[-1]), float(ctx.t[n + 1]))
        l, d, u = l0.copy(), d0.copy(), np.zeros(nx - 1); d[0] = d[-1] = 1.0; l[-1] = 0.0
        U[n + 1] = tdma(l, d, u, r)
    return U


# ==================== Схемы для переменного a(x,t) ====================
# Уравнение u_t + a(x,t) u_x = 0. Направление "против потока" выбирается
# в каждом узле по знаку a. На обоих концах, как и в остальных схемах
# программы, задаётся точное решение.

def _check_cfl(ctx):
    """Для явных схем: понятная ошибка вместо развала решения."""
    dx, dt = dxdt(ctx)
    amax = max(float(np.max(np.abs(ctx.a(ctx.x, float(tn))))) for tn in ctx.t)
    if amax * dt / dx > 1.0 + 1e-9:
        need = int(np.ceil(amax * (ctx.t[-1] - ctx.t[0]) / dx)) + 1
        raise ValueError(f"число Куранта {amax * dt / dx:.2f} > 1, увеличьте Nt до {need} или больше")


def s_cabaret(ctx):
    """КАБАРЕ: потоковые (узлы) и консервативные (центры ячеек) переменные."""
    _check_cfl(ctx)
    U = u0(ctx); x = ctx.x; dx, dt = dxdt(ctx)
    xc = 0.5 * (x[1:] + x[:-1])
    v = np.asarray(ctx.u(xc, ctx.t[0]), dtype=float)
    for n in range(len(ctx.t) - 1):
        u, tn, t1 = U[n], float(ctx.t[n]), float(ctx.t[n + 1])
        th = 0.5 * (tn + t1)
        # форма u_t + (a u)_x = u a_x
        ax = np.diff(ctx.a(x, th)) / dx
        vh = v + 0.5 * dt * (-np.diff(ctx.a(x, tn) * u) / dx + v * ax)
        # коррекция по принципу максимума
        Q = (vh - v) / (0.5 * dt) + ctx.a(xc, tn) * np.diff(u) / dx
        lo = np.minimum(np.minimum(u[:-1], u[1:]), v) + dt * Q
        hi = np.maximum(np.maximum(u[:-1], u[1:]), v) + dt * Q
        from_left = np.clip(2 * vh - u[:-1], lo, hi)   # в правый узел ячейки
        from_right = np.clip(2 * vh - u[1:], lo, hi)   # в левый узел ячейки
        s = ctx.a(x, th)
        q = U[n + 1]
        q[1:] = from_left
        q[:-1] = np.where(s[:-1] < 0, from_right, q[:-1])
        bnd(q, ctx, t1)
        ax1 = np.diff(ctx.a(x, t1)) / dx
        v = (vh - 0.5 * dt * np.diff(ctx.a(x, t1) * q) / dx) / (1 - 0.5 * dt * ax1)
    return U


def s_cabaret_upwind(ctx):
    """КАБАРЕ против потока: трёхслойная upwind leapfrog."""
    _check_cfl(ctx)
    U = u0(ctx); x = ctx.x; dx, dt = dxdt(ctx); i = np.arange(len(x))
    U[1] = _cn6_step(ctx, U[0], 0)                      # разгонный шаг
    for n in range(1, len(ctx.t) - 1):
        u, um, tn = U[n], U[n - 1], float(ctx.t[n])
        s = np.where(ctx.a(x, tn) >= 0, 1, -1); s[0], s[-1] = -1, 1
        k = i - s
        am = ctx.a(0.5 * (x + x[k]), tn)
        U[n + 1] = u - (u[k] - um[k]) - 2 * dt / dx * am * s * (u - u[k])
        bnd(U[n + 1], ctx, float(ctx.t[n + 1]))
    return U


def _weno5(v1, v2, v3, v4, v5):
    p1 = v1 / 3 - 7 * v2 / 6 + 11 * v3 / 6
    p2 = -v2 / 6 + 5 * v3 / 6 + v4 / 3
    p3 = v3 / 3 + 5 * v4 / 6 - v5 / 6
    b1 = 13 / 12 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - 4 * v2 + 3 * v3) ** 2
    b2 = 13 / 12 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (v2 - v4) ** 2
    b3 = 13 / 12 * (v3 - 2 * v4 + v5) ** 2 + 0.25 * (3 * v3 - 4 * v4 + v5) ** 2
    w1, w2, w3 = 0.1 / (1e-6 + b1) ** 2, 0.6 / (1e-6 + b2) ** 2, 0.3 / (1e-6 + b3) ** 2
    return (w1 * p1 + w2 * p2 + w3 * p3) / (w1 + w2 + w3)


def s_weno(ctx):
    """WENO5 по пространству + SSP Рунге-Кутта 3 по времени."""
    _check_cfl(ctx)
    U = u0(ctx); x = ctx.x; dx, dt = dxdt(ctx); nx = len(x)

    def rhs(w, tt):
        # фиктивные узлы берутся из точного решения
        gl = x[0] - dx * np.arange(3, 0, -1)
        gr = x[-1] + dx * np.arange(1, 4)
        e = np.r_[ctx.u(gl, np.full(3, tt)).ravel(), w, ctx.u(gr, np.full(3, tt)).ravel()]
        d = np.diff(e) / dx
        q = [d[k:k + nx] for k in range(6)]
        s = ctx.a(x, tt)
        return -s * np.where(s >= 0, _weno5(*q[:5]), _weno5(*q[:0:-1]))

    for n in range(len(ctx.t) - 1):
        u, tn, t1 = U[n], float(ctx.t[n]), float(ctx.t[n + 1])
        th = 0.5 * (tn + t1)
        u1 = u + dt * rhs(u, tn); bnd(u1, ctx, t1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1, t1)); bnd(u2, ctx, th)
        U[n + 1] = u / 3 + 2 / 3 * (u2 + dt * rhs(u2, th)); bnd(U[n + 1], ctx, t1)
    return U


def _cn6_step(ctx, u, n):
    """Шаг Кранка-Николсон на шаблоне из 6 точек (центральные разности)."""
    x, nx = ctx.x, len(ctx.x); dx, dt = dxdt(ctx)
    tn, t1 = float(ctx.t[n]), float(ctx.t[n + 1])
    c = dt / dx * ctx.a(x, 0.5 * (tn + t1))
    ab = np.zeros((3, nx)); ab[1] = 1.0
    ab[0, 2:] = 0.25 * c[1:-1]
    ab[2, :-2] = -0.25 * c[1:-1]
    r = u.copy()
    r[1:-1] = u[1:-1] - 0.25 * c[1:-1] * (u[2:] - u[:-2])
    bnd(r, ctx, t1)
    return sla.solve_banded((1, 1), ab, r)


def s_cn6(ctx):
    U = u0(ctx)
    for n in range(len(ctx.t) - 1):
        U[n + 1] = _cn6_step(ctx, U[n], n)
    return U


def _tvd_derivs(u, s, dx):
    """(производная 1-го порядка, TVD-производная с van Leer) против потока."""
    d = np.diff(u)
    l, r = d[:-1], d[1:]
    slope = np.zeros_like(u)
    same = l * r > 0
    slope[1:-1][same] = 2 * l[same] * r[same] / (l[same] + r[same])
    slope[0], slope[-1] = d[0], d[-1]
    low = np.where(s >= 0, np.r_[d[0], d], np.r_[d, d[-1]])
    ds = np.diff(slope)
    high = low + 0.5 * np.where(s >= 0, np.r_[0, ds], -np.r_[ds, 0])
    return low / dx, high / dx


def s_tvd_implicit(ctx, theta=0.5):
    """Неявная TVD (theta-схема). theta=1 даёт полностью неявную, 1-й порядок по t."""
    U = u0(ctx); x = ctx.x; dx, dt = dxdt(ctx); nx = len(x)
    for n in range(len(ctx.t) - 1):
        u, tn, t1 = U[n], float(ctx.t[n]), float(ctx.t[n + 1])
        s0, s1 = ctx.a(x, tn), ctx.a(x, t1)
        c = theta * dt / dx * s1
        cp, cm = np.maximum(c, 0), np.minimum(c, 0)
        ab = np.zeros((3, nx))
        ab[1] = 1 + cp - cm
        ab[0, 2:] = cm[1:-1]
        ab[2, :-2] = -cp[1:-1]
        ab[1, 0] = ab[1, -1] = 1.0
        rhs = u - (1 - theta) * dt * s0 * _tvd_derivs(u, s0, dx)[1]
        w = u.copy()
        for _ in range(50):             # итерации по нелинейной поправке
            low, high = _tvd_derivs(w, s1, dx)
            b = rhs - theta * dt * s1 * (high - low)
            bnd(b, ctx, t1)
            new = sla.solve_banded((1, 1), ab, b)
            done = np.max(np.abs(new - w)) < 1e-8
            w = new
            if done:
                break
        U[n + 1] = w
    return U


def s_semi_lagrange(ctx):
    """Перенос вдоль характеристик (RK4 назад) + кубическая интерполяция."""
    U = u0(ctx); x = ctx.x; dx, dt = dxdt(ctx); nx = len(x)
    for n in range(len(ctx.t) - 1):
        u, t1 = U[n], float(ctx.t[n + 1])
        th = t1 - 0.5 * dt
        k1 = ctx.a(x, t1)
        k2 = ctx.a(x - 0.5 * dt * k1, th)
        k3 = ctx.a(x - 0.5 * dt * k2, th)
        k4 = ctx.a(x - dt * k3, t1 - dt)
        xd = x - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs = np.clip(xd, x[0], x[-1])
        cell = np.clip(((xs - x[0]) / dx).astype(int), 0, nx - 2)
        j = np.clip(cell - 1, 0, nx - 4)
        q = (xs - x[j]) / dx
        new = (-u[j] * (q - 1) * (q - 2) * (q - 3) / 6 + u[j + 1] * q * (q - 2) * (q - 3) / 2
               - u[j + 2] * q * (q - 1) * (q - 3) / 2 + u[j + 3] * q * (q - 1) * (q - 2) / 6)
        # ограничитель только у резких фронтов, гладкие экстремумы не срезаются
        d = np.diff(u)
        smooth = np.r_[False, np.diff(d) ** 2 < 0.25 * (np.abs(d[:-1]) + np.abs(d[1:])) ** 2, False]
        keep = smooth[cell] | smooth[cell + 1]
        lo, hi = np.minimum(u[cell], u[cell + 1]), np.maximum(u[cell], u[cell + 1])
        U[n + 1] = np.where(keep, new, np.clip(new, lo, hi))
        # характеристика пришла из-за границы: берём точное значение
        out = xd != xs
        if np.any(out):
            U[n + 1, out] = ctx.u(x[out], np.full(out.sum(), t1))
        bnd(U[n + 1], ctx, t1)
    return U


EXACT_NAME = "Аналитическое решение"

EXP = OrderedDict({
    "Явная против потока": s_up,
    "Явная Лакс-Фридрихс": s_lf,
    "Явная Лакс-Вендрофф": s_lw,
    "Явная вязкость": s_visc,
    "Явная Мак-Кормак": s_mc,
    "Явная TVD (minmod)": s_tvd,
    "Явная MUSCL (MC)": s_muscl,
    "Явная Русанов": s_rusanov,
    "Явная Годунов": s_godunov,
    "КАБАРЕ": s_cabaret,
    "КАБАРЕ против потока": s_cabaret_upwind,
    "WENO5 (RK3)": s_weno,
    "Полулагранжева": s_semi_lagrange,
})
IMP = OrderedDict({
    "Неявная против потока (3.14)": lambda c: simpl(c, "314"),
    "Неявная центральная gen": lambda c: simpl(c, "gen"),
    "Неявная Лакс-Вендрофф (3.19)": lambda c: simpl(c, "lw"),
    "Кранк-Николсон (3.15)": lambda c: simpl(c, "cn"),
    "Неявная апвинд (3.17)": lambda c: simpl(c, "317"),
    "Линейная вязкость (3.20)": lambda c: simpl(c, "320"),
    "Вязкость 4-го порядка (3.18)": s_318,
    "Нелинейная вязкость (3.21)": s_321,
    "Регуляриз. Лакс-Вендрофф (3.19)": lambda c: simpl(c, "319r"),
    "Кранк-Николсон 6 точек": s_cn6,
    "Неявная TVD": s_tvd_implicit,
})
COL = {
    EXACT_NAME: "#ffd700",
    "Явная против потока": "#d62728",
    "Явная Лакс-Фридрихс": "#1f77b4",
    "Явная Лакс-Вендрофф": "#9467bd",
    "Явная вязкость": "#8c564b",
    "Явная Мак-Кормак": "#17becf",
    "Явная TVD (minmod)": "#7f7f7f",
    "Явная MUSCL (MC)": "#ff7f0e",
    "Явная Русанов": "#2ca02c",
    "Явная Годунов": "#111111",
    "Неявная против потока (3.14)": "#ff4d4d",
    "Неявная центральная gen": "#4f9dff",
    "Неявная Лакс-Вендрофф (3.19)": "#cc00ff",
    "Кранк-Николсон (3.15)": "#ff9900",
    "Неявная апвинд (3.17)": "#2ca02c",
    "Линейная вязкость (3.20)": "#8c564b",
    "Вязкость 4-го порядка (3.18)": "#00c8ff",
    "Нелинейная вязкость (3.21)": "#7f3fbf",
    "Регуляриз. Лакс-Вендрофф (3.19)": "#8b4513",
    "КАБАРЕ": "#e60073",
    "КАБАРЕ против потока": "#00a86b",
    "WENO5 (RK3)": "#0033cc",
    "Полулагранжева": "#b8860b",
    "Кранк-Николсон 6 точек": "#ff66cc",
    "Неявная TVD": "#006666",
}

USER_SCHEMES = {}  # name: (code, type)

SCHEME_FORMULAS = {
    "Явная против потока": "u_i^{n+1} = u_i^n - λ (u_i^n - u_{i-1}^n)",
    "Явная Лакс-Фридрихс": "u_i^{n+1} = 0.5 (u_{i+1}^n + u_{i-1}^n) - 0.5 λ (u_{i+1}^n - u_{i-1}^n)",
    "Явная Лакс-Вендрофф": "u_i^{n+1} = u_i^n - 0.5 λ (u_{i+1}^n - u_{i-1}^n) + 0.5 λ² (u_{i+1}^n - 2u_i^n + u_{i-1}^n)",
    "Явная вязкость": "u_i^{n+1} = u_i^n - 0.5 λ (u_{i+1}^n - u_{i-1}^n) + τ * 0.5 (u_{i+1}^n - 2u_i^n + u_{i-1}^n)",
    "Явная Мак-Кормак": "Predictor: u_i^* = u_i^n - λ (u_{i+1}^n - u_i^n)\nCorrector: u_i^{n+1} = 0.5 (u_i^n + u_i^* - λ (u_i^* - u_{i-1}^*))",
    "Явная TVD (minmod)": "u_i^{n+1} = u_i^n - λ Δu_i - (λ(1-λ)/2) * (φ(r) Δu_{i+1} - φ(r_l) Δu_i)",
    "Явная MUSCL (MC)": "Аналогично TVD с limiter MC: φ(r) = max(0, min(2r, 1), min(r, 2))",
    "Явная Русанов": "u_i^{n+1} = u_i^n - (τ/h) (a u_i^n - a u_{i-1}^n)",
    "Явная Годунов": "Аналогично Русанов для a > 0",
    "Неявная против потока (3.14)": "Матрица: диагональ 1+λ, поддиагональ -λ",
    "Неявная центральная gen": "Матрица: диагональ 1, поддиагональ -λ/2, наддиагональ λ/2",
    "Неявная Лакс-Вендрофф (3.19)": "Диагональ 1+λ², поддиагональ -λ/2 - λ²/2, наддиагональ λ/2 - λ²/2",
    "Кранк-Николсон (3.15)": "Диагональ 1+λ/2, поддиагональ -λ/2",
    "Неявная апвинд (3.17)": "Диагональ 1+|λ|, поддиагональ -λ H(-λ), наддиагональ λ H(λ)",
    "Линейная вязкость (3.20)": "Диагональ 1+2ω, поддиагональ -λ/2 - ω, наддиагональ λ/2 - ω",
    "Вязкость 4-го порядка (3.18)": "Пентодиагональная матрица с искусственной вязкостью",
    "Нелинейная вязкость (3.21)": "Аналогично линейной, но ω зависит от градиента",
    "Регуляриз. Лакс-Вендрофф (3.19)": "Диагональ 1+2k, поддиагональ -λ/2 - k, наддиагональ λ/2 - k, где k = τ a²/(2 h²)",
    "КАБАРЕ": "1) U^{n+1/2} = U^n - (τ/2h) Δ(a u)^n + (τ/2) U a_x\n2) u^{n+1} = 2U^{n+1/2} - u^n (из ячейки против потока), коррекция по принципу максимума\n3) U^{n+1} = U^{n+1/2} - (τ/2h) Δ(a u)^{n+1} + (τ/2) U^{n+1} a_x",
    "КАБАРЕ против потока": "a>0: (u_i^{n+1} - u_i^n + u_{i-1}^n - u_{i-1}^{n-1}) / (2τ) + a_{i-1/2}^n (u_i^n - u_{i-1}^n) / h = 0; при a<0 шаблон отражается",
    "WENO5 (RK3)": "u_t = -a (u_x)_WENO5 (выбор стороны по знаку a), время: SSP Рунге-Кутта 3",
    "Полулагранжева": "u_i^{n+1} = I3[u^n](x*), x* - основание характеристики dx/dt = a(x,t) (RK4 назад)",
    "Кранк-Николсон 6 точек": "(u_i^{n+1} - u_i^n)/τ + a_i^{n+1/2} [δu^{n+1} + δu^n]/2 = 0, δu = (u_{i+1} - u_{i-1})/(2h)",
    "Неявная TVD": "θ-схема (θ=0.5): против потока + поправка van Leer, нелинейность решается итерациями",
}


def normalize_user_scheme_entry(data, type_):
    if type_ == "Неявная":
        if isinstance(data, dict) and "diagonals" in data and "rhs" in data:
            return data, "Неявная (Матричная)"
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return tuple(data), "Неявная (Режимы)"
    return data, type_


def format_user_scheme_formula(name, data, type_):
    data, type_ = normalize_user_scheme_entry(data, type_)

    if type_ == "Явная":
        return f"Пользовательская схема: {name}\n\nТип: Явная\n\nФормула:\n{data}"

    if type_ == "Неявная (Режимы)":
        if isinstance(data, (list, tuple)) and len(data) == 2:
            mode, rhs = data
            return (
                f"Пользовательская схема: {name}\n\n"
                f"Тип: Неявная\n\n"
                f"Шаблон матрицы: {mode}\n\n"
                f"Правая часть (RHS):\n{rhs}"
            )
        return f"Пользовательская схема: {name}\n\nТип: Неявная\n\nОписание:\n{data}"

    if type_ == "Неявная (Матричная)":
        diagonals = data.get("diagonals", {}) if isinstance(data, dict) else {}
        rhs = data.get("rhs", "") if isinstance(data, dict) else ""
        diag_lines = []
        for offset in sorted(diagonals, key=lambda value: int(value)):
            diag_lines.append(f"Смещение {offset}: {diagonals[offset]}")
        diag_text = "\n".join(diag_lines) if diag_lines else "Диагонали не заданы"
        return (
            f"Пользовательская схема: {name}\n\n"
            f"Тип: Неявная матричная\n\n"
            f"Диагонали матрицы:\n{diag_text}\n\n"
            f"Правая часть (RHS):\n{rhs}"
        )

    return f"Пользовательская схема: {name}\n\nТип: {type_}\n\nОписание:\n{data}"


def norms(UN, UE, dx):
    # UN - численное (Nt, Nx), UE - аналитическое (Nt, Nx)
    e = UN - UE
    return {
        "L1": dx * np.sum(np.abs(e), axis=1), 
        "L2": np.sqrt(dx * np.sum(e * e, axis=1)), 
        "Linf": np.max(np.abs(e), axis=1)
    }


def fmt_norm(nn, tg, title):
    ii = sorted(set([0, len(tg) // 10, len(tg) // 4, len(tg) // 2, 3 * len(tg) // 4, len(tg) - 1]))
    out = [title, "-" * len(title)]
    for i in ii:
        out.append(f"t={tg[i]:.4g} | L1={nn['L1'][i]:.3e} | L2={nn['L2'][i]:.3e} | Linf={nn['Linf'][i]:.3e}")
    return "\n".join(out)


def norm_summary_rows(nd):
    rows = []
    for name, values in sorted(nd.items(), key=lambda kv: kv[1]["L2"][-1]):
        rows.append(
            (
                name,
                values["L1"][-1],
                values["L2"][-1],
                values["Linf"][-1],
                float(np.max(values["L2"])),
            )
        )
    return rows


def norm_formulas_text(dx, t_end):
    return (
        "Нормы считаются корректно для равномерной пространственной сетки:\n"
        "L1 = h * sum_i |u_num - u_exact|\n"
        "L2 = sqrt(h * sum_i (u_num - u_exact)^2)\n"
        "Linf = max_i |u_num - u_exact|\n"
        f"Здесь h = {dx:.4g}, итоговая таблица отсортирована по L2 в момент t = {t_end:.4g}."
    )



def _make_custom_scheme(expr):
    def custom_scheme(c):
        U = u0(c)
        nx = len(c.x)
        dx, dt = dxdt(c)
        for nn in range(len(c.t) - 1):
            p, q = U[nn], U[nn + 1]
            a_vals = c.a(c.x, float(c.t[nn]))
            for i in range(1, nx - 1):
                context = {
                    "u": p[i], "u_left": p[i - 1], "u_right": p[i + 1],
                    "a": a_vals[i], "dt": dt, "dx": dx, "np": np,
                }
                q[i] = eval(expr, {"__builtins__": None}, context)
            bnd(q, c, float(c.t[nn + 1]))
        return U
    return custom_scheme


def run_case_json(raw_options):
    opts = json.loads(raw_options)
    xmin, xmax = float(opts["xmin"]), float(opts["xmax"])
    tmin, tmax = float(opts["tmin"]), float(opts["tmax"])
    nx, nt = int(opts["nx"]), int(opts["nt"])
    if xmax <= xmin or tmax <= tmin:
        raise ValueError("Требуется x_max > x_min и t_max > t_min.")
    if nx < 11 or nt < 11:
        raise ValueError("Размеры сетки должны быть не меньше 11.")
    if nx * nt > 150000:
        raise ValueError("Для браузерной версии nx × nt должно быть не больше 150000. Уменьшите сетку.")
    selected = list(opts.get("selected", []))
    custom = opts.get("custom_schemes", [])
    if len(selected) > 10:
        raise ValueError("За один запуск можно выбрать не более 10 схем.")
    if not selected and not opts.get("exact", True):
        raise ValueError("Выберите хотя бы одну схему или включите аналитическое решение.")

    phi_expr = str(opts.get("phi", "exp(-x**2)")).strip() or "exp(-x**2)"
    try:
        phi_fn = sp.lambdify(x_sym, sp.sympify(phi_expr),
            modules=[{"heaviside": lambda z: np.heaviside(z, 1.0)}, "numpy"])
        phi = lambda z: np.asarray(phi_fn(z), dtype=float)
    except Exception as exc:
        raise ValueError(f"Ошибка в начальном условии phi0(x): {exc}")

    x = np.linspace(xmin, xmax, nx)
    t = np.linspace(tmin, tmax, nt)
    mode = opts.get("mode", "a = const")
    if mode == "a = a(x,t)":
        ctx = make_ctx(mode, "", opts.get("axt", "a = alpha*x + beta*t"),
            x, t, phi, float(opts.get("alpha", 1)), float(opts.get("beta", 0)),
            float(opts.get("d", 0)))
    else:
        ctx = make_ctx(mode, str(opts.get("coefficient", "1")), "", x, t, phi)

    dx, dt = dxdt(ctx)
    avals = np.asarray(ctx.a(x[None, :], t[:, None]), dtype=float)
    max_speed = float(np.nanmax(np.abs(avals)))
    cfl = dt / dx * max_speed

    X, T = np.meshgrid(ctx.x, ctx.t)
    uex = np.asarray(ctx.u(X, T), dtype=float)
    solutions = OrderedDict()
    skipped = []
    custom_map = {item["name"]: item["expr"] for item in custom
                  if item.get("name") and item.get("expr")}
    for name in selected:
        try:
            scheme = EXP.get(name) or IMP.get(name)
            if scheme is None and name in custom_map:
                scheme = _make_custom_scheme(custom_map[name])
            if scheme is None:
                skipped.append(f"{name}: схема не найдена")
                continue
            values = np.asarray(scheme(ctx), dtype=float)
            if values.shape != (nt, nx) or not np.all(np.isfinite(values)):
                skipped.append(f"{name}: расчёт вернул некорректные значения (возможно, схема неустойчива)")
                continue
            solutions[name] = values
        except Exception as exc:
            skipped.append(f"{name}: {exc}")

    if opts.get("exact", True):
        if not np.all(np.isfinite(uex)):
            raise ValueError("Аналитическое решение содержит некорректные значения.")
        solutions[EXACT_NAME] = uex
    if not solutions:
        raise ValueError("Не удалось получить результаты. Проверьте параметры и выбранные схемы.")

    norm_data = {}
    rows = []
    for name, values in solutions.items():
        if name == EXACT_NAME:
            continue
        nd = norms(values, uex, dx)
        norm_data[name] = {key: np.asarray(val, dtype=float).tolist()
                           for key, val in nd.items()}
        rows.append({
            "name": name,
            "L1": float(nd["L1"][-1]),
            "L2": float(nd["L2"][-1]),
            "Linf": float(nd["Linf"][-1]),
            "maxL2": float(np.max(nd["L2"])),
        })
    rows.sort(key=lambda row: row["L2"])
    frame_index = max(0, min(nt - 1, int(opts.get("frame", nt - 1))))
    return json.dumps({
        "x": x.tolist(), "t": t.tolist(), "frame": frame_index,
        "solutions": {name: values.tolist() for name, values in solutions.items()},
        "norms": norm_data, "errors": rows, "skipped": skipped,
        "cfl": cfl, "dx": dx, "dt": dt, "max_speed": max_speed,
    }, ensure_ascii=False, allow_nan=False)


def run_convergence_json(raw_options, scheme_name):
    opts = json.loads(raw_options)
    base_nx = int(opts["nx"])
    sizes = sorted(set(max(11, n) for n in
        (base_nx // 4, base_nx // 2, base_nx, base_nx * 2)))
    points = []
    for nx in sizes:
        case = dict(opts)
        case["nx"] = nx
        case["selected"] = [scheme_name]
        case["exact"] = False
        data = json.loads(run_case_json(json.dumps(case, ensure_ascii=False)))
        row = next((item for item in data["errors"] if item["name"] == scheme_name), None)
        if row is not None:
            points.append({"nx": nx, "h": data["dx"], "L2": row["L2"]})
    if len(points) < 2:
        raise ValueError("Недостаточно успешных расчётов для анализа сходимости.")
    return json.dumps({"scheme": scheme_name, "points": points}, ensure_ascii=False)
