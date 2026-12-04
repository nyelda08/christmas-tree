" Keys: SPACE pause   R restart   C code panel on/off   S screenshot   ESC quit"

import argparse
import math
import os
import re
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

COLS, ROWS = 170, 68        
FPS = 30
SPIN_DEG_PER_SEC = 17.2       
MESSAGE = "MERRY CHRISTMAS"
T_MSG = 17.0                 
BG = (5, 7, 15)
RAMP = " .:-=+*xo%&#WX@"     
TABLE = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz<>{}[]()/\\|=+-*&%$#@!?;:~^"
TABLE_CP = np.array([ord(c) for c in TABLE], np.int64)
PITCH = 0.30                  
SCALE = 36.0                  
Y0, HT = 0.10, 1.00           
YC = 0.55                   
RED, GOLD, GREEN = (235, 60, 60), (245, 200, 70), (70, 200, 90)
LIGHT_COLORS = [(1.0, .85, .30), (1.0, .30, .30), (.40, .70, 1.0), (.50, 1.0, .50), (1.0, .60, .90)]
ORN_COLORS = [(.90, .15, .20), (.95, .75, .20), (.20, .40, .90), (.90, .40, .70), (.75, .78, .85)]
GIFTS = [  # angle, radius, w, h, d, yaw, box colour, ribbon colour
    (0.3, .55, .20, .16, .20, 0.4, (.85, .15, .18), (.95, .80, .30)),
    (1.2, .58, .18, .22, .18, 0.9, (.20, .40, .90), (.95, .95, .95)),
    (2.0, .50, .22, .14, .22, 0.2, (.15, .65, .30), (.95, .20, .25)),
    (2.8, .57, .16, .20, .16, 1.1, (.60, .25, .75), (.95, .80, .30)),
    (3.6, .52, .20, .18, .20, 0.6, (.95, .55, .15), (.20, .40, .90)),
    (4.3, .60, .17, .14, .17, 0.3, (.90, .30, .60), (.95, .95, .95)),
    (5.0, .50, .22, .20, .22, 0.8, (.80, .15, .15), (.30, .80, .40)),
    (5.7, .58, .15, .18, .15, 1.3, (.20, .60, .85), (.95, .80, .30)),
]


def layer_radius(h):
    base = 0.44 * (1 - h) ** 0.9 + 0.015
    frac = (h * 6.0) % 1.0
    return base * (0.62 + 0.38 * (1 - frac) ** 0.7)


class Scene:

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self._g = []
        self.build()
        keys = ["pos", "col", "nrm", "t0", "t1", "base", "tw", "phase", "bias", "jit", "fix", "shiny"]
        for k in keys:
            setattr(self, k, np.concatenate([g[k] for g in self._g]))
        self.bg_x = self.rng.random(190) * COLS
        self.bg_y = self.rng.random(190) * ROWS
        self.bg_ph = self.rng.random(190) * 6.28
        self.sn_x = self.rng.random(420) * COLS
        self.sn_y = self.rng.random(420) * ROWS
        self.sn_v = 1.5 + 3.0 * self.rng.random(420)
        self.sn_ph = self.rng.random(420) * 6.28
        self.sn_c = self.rng.integers(0, 4, 420)

    def add(self, pos, col, nrm, t0, t1, base=(0, 0.08, 0), tw=0, bias=1.0, fix=0, shiny=0.0):
        n = len(pos)
        full = lambda v, shape=None: np.broadcast_to(np.asarray(v, float), (n,) + (shape or ())).copy()
        self._g.append(dict(
            pos=np.asarray(pos, float), col=np.asarray(col, float), nrm=np.asarray(nrm, float),
            t0=full(t0), t1=full(t1), base=np.broadcast_to(np.asarray(base, float), (n, 3)).copy(),
            tw=np.full(n, tw, int), phase=self.rng.random(n) * 6.28, bias=full(bias),
            jit=self.rng.random(n), fix=np.full(n, fix, int), shiny=full(shiny)))

    def build(self):
        rng = self.rng
        n = 36000
        h = rng.random(n) ** 0.9
        R = layer_radius(h)
        r = R * (0.55 + 0.45 * np.sqrt(rng.random(n)))
        a = rng.random(n) * 2 * np.pi
        x, z = r * np.cos(a), r * np.sin(a)
        y = Y0 + h * HT - 0.06 * (r / R) ** 2
        nrm = np.stack([np.cos(a) * .9, np.full(n, .45), np.sin(a) * .9], 1)
        gc = rng.random(n)
        col = np.stack([.10 + .12 * rng.random(n), .45 + .35 * gc, .14 + .10 * rng.random(n)], 1)
        frost = rng.random(n) < 0.06         
        col[frost] = [.85, .92, 1.0]
        self.add(np.stack([x, y, z], 1), col, nrm, 0.8, 6.5, bias=0.55 + 0.45 * (r / R))
        n = 500
        a = rng.random(n) * 2 * np.pi
        r = 0.045 * np.sqrt(rng.random(n))
        self.add(np.stack([r * np.cos(a), rng.random(n) * 0.2, r * np.sin(a)], 1),
                 np.tile([.45, .28, .12], (n, 1)), np.tile([0, 0, 1.], (n, 1)), 0.2, 1.5)
        n = 4800
        a = rng.random(n) * 2 * np.pi
        r = 0.74 * np.sqrt(rng.random(n)) * (1 + 0.04 * np.sin(a * 14))
        ring = 0.8 + 0.2 * np.sin(r * 60)
        c = np.stack([.62 * ring, .68 * ring, .78 * ring], 1)
        self.add(np.stack([r * np.cos(a), rng.random(n) * 0.012, r * np.sin(a)], 1), c,
                 np.tile([0, 1., 0], (n, 1)), 0.2, 2.5, bias=1.0)
        n = 900
        a = rng.random(n) * 2 * np.pi
        r = 0.74 * (1 + 0.04 * np.sin(a * 14))
        self.add(np.stack([r * np.cos(a), -rng.random(n) * 0.04, r * np.sin(a)], 1),
                 np.tile([.45, .50, .60], (n, 1)),
                 np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1), 0.2, 2.5)
        n = 1600
        u = rng.random(n)
        hh = 0.08 + 0.84 * u
        a = u * 5.5 * 2 * np.pi
        rad = layer_radius(hh) * 1.0 + 0.008
        p = np.stack([rad * np.cos(a), Y0 + hh * HT - 0.06, rad * np.sin(a)], 1) + rng.normal(0, .003, (n, 3))
        bead = (u * 5.5 * 60).astype(int) % 2
        c = np.where(bead[:, None] == 0, [.90, .12, .18], [.95, .75, .20])
        self.add(p, c, np.stack([np.cos(a), np.full(n, .3), np.sin(a)], 1), 6.0 + u * 3.0, 6.0 + u * 3.0)
        n = 2200
        u = rng.random(n)
        hh = 0.06 + 0.88 * u
        a = -u * 7.5 * 2 * np.pi + 1.0
        rad = layer_radius(hh) * 1.0 + 0.012
        p = np.stack([rad * np.cos(a), Y0 + hh * HT - 0.055, rad * np.sin(a)], 1) + rng.normal(0, .003, (n, 3))
        bead = (u * 7.5 * 80).astype(int) % 3
        c = np.where(bead[:, None] == 0, [.97, .97, 1.0], np.where(bead[:, None] == 1, [.95, .78, .25], [.97, .97, 1.0]))
        self.add(p, c, np.stack([np.cos(a), np.full(n, .3), np.sin(a)], 1), 7.0 + u * 3.0, 7.0 + u * 3.0, shiny=0.4)
        self.n_lights = 520
        lt0 = 9 + rng.random(self.n_lights) * 5
        self.light_t0 = lt0
        hh = 0.05 + 0.90 * rng.random(self.n_lights)
        a = rng.random(self.n_lights) * 2 * np.pi
        rad = layer_radius(hh) + 0.01
        cen = np.stack([rad * np.cos(a), Y0 + hh * HT - 0.05, rad * np.sin(a)], 1)
        k = 1
        p = np.repeat(cen, k, 0) + rng.normal(0, .002, (self.n_lights * k, 3))
        pal = np.array(LIGHT_COLORS)[rng.integers(0, len(LIGHT_COLORS), self.n_lights)]
        self.add(p, np.repeat(pal, k, 0), np.tile([0, 0, 1.], (len(p), 1)), np.repeat(lt0, k), np.repeat(lt0, k), tw=1)
        nb, k = 38, 30
        hh = 0.08 + 0.80 * rng.random(nb)
        a = rng.random(nb) * 2 * np.pi
        rad = layer_radius(hh) * 0.98 + 0.012
        cen = np.stack([rad * np.cos(a), Y0 + hh * HT - 0.05, rad * np.sin(a)], 1)
        d = rng.normal(size=(nb * k, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cc = np.repeat(cen, k, 0)
        t0 = np.repeat(10 + rng.random(nb) * 6, k)
        pal = np.repeat(np.array(ORN_COLORS)[rng.integers(0, len(ORN_COLORS), nb)], k, 0)
        self.add(cc + d * 0.019, pal, d, t0, t0 + 0.5, base=cc, shiny=1.0)
        top = np.array([0, Y0 + HT + 0.065, 0.])
        ang = np.pi / 2 + np.arange(10) * np.pi / 5
        rr = np.where(np.arange(10) % 2 == 0, 0.085, 0.036)
        poly = np.stack([rr * np.cos(ang), rr * np.sin(ang)], 1)
        n = 3200
        tri = rng.integers(0, 10, n)
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        pa, pb = poly[tri], poly[(tri + 1) % 10]
        sp = u[:, None] * pa + v[:, None] * pb
        hgt = 0.032
        side = np.where(rng.random(n) < .5, 1.0, -1.0)
        z = side * hgt * (1 - (u + v))
        p = top + np.stack([sp[:, 0], sp[:, 1], z], 1)
        A = np.concatenate([pa, np.full((n, 1), -hgt)], 1)
        B = np.concatenate([pb, np.full((n, 1), -hgt)], 1)
        nf = np.cross(A, B)
        nf[nf[:, 2] < 0] *= -1
        nf /= np.linalg.norm(nf, axis=1, keepdims=True)
        nf[:, 2] *= side
        warm = np.where((tri % 2 == 0)[:, None], [1., .88, .35], [1., .66, .16])
        self.add(p, warm, nf, 8.5, 9.5, base=top, tw=3, fix=1)
        rays, rbias = [], []
        for Lr in np.linspace(-0.22, 0.22, 56):
            fade = 1 - abs(Lr) / 0.23
            rays += [[Lr, 0, 0], [0, Lr * 1.2, 0], [Lr * .7, Lr * .7, 0], [Lr * .7, -Lr * .7, 0]]
            rbias += [fade] * 4
        rays = top + np.array(rays)
        self.add(rays, np.tile([1., .95, .75], (len(rays), 1)), np.tile([0, 0, 1.], (len(rays), 1)),
                 9.3, 9.3, tw=2, fix=2, bias=np.array(rbias))
        for i in range(12):
            hh = 0.10 + 0.75 * rng.random()
            a = rng.random() * 2 * np.pi
            rad = layer_radius(hh) + 0.02
            c0 = np.array([rad * math.cos(a), Y0 + hh * HT - 0.02, rad * math.sin(a)])
            tg = np.array([-math.sin(a), 0, math.cos(a)])
            m = 70
            Ls = rng.random(m)
            tot = 0.10 + math.pi * 0.03
            Lm = Ls * tot
            in_shaft = Lm < 0.10
            th = np.clip((Lm - 0.10) / 0.03, 0, math.pi)
            uu = np.where(in_shaft, 0.0, 0.03 - 0.03 * np.cos(th))
            yy = np.where(in_shaft, -(0.10 - Lm), 0.03 * np.sin(th))
            P = c0 + np.outer(uu, tg) + np.outer(yy, [0, 1, 0]) + rng.normal(0, .0025, (m, 3))
            stripe = (Lm * 55).astype(int) % 2
            col = np.where(stripe[:, None] == 0, [.95, .12, .15], [.98, .98, .98])
            nn = np.tile([math.cos(a), .2, math.sin(a)], (m, 1))
            t0 = 12 + rng.random() * 5
            self.add(P, col, nn, t0, t0 + 0.4, base=c0, shiny=0.6)
        for i, (ang, rad, w, h, d, yaw, bc, rc) in enumerate(GIFTS):
            n = 900
            area = np.array([w * d, h * d, h * d, h * w, h * w])
            face = rng.choice(5, n, p=area / area.sum())
            u, v = rng.random(n) - .5, rng.random(n)
            s = np.where((face == 1) | (face == 3), 1.0, -1.0)
            x = np.zeros(n); y = np.zeros(n); z = np.zeros(n)
            nx = np.zeros(n); ny = np.zeros(n); nz = np.zeros(n)
            m = face == 0
            x[m], z[m], y[m], ny[m] = u[m] * w, (v[m] - .5) * d, h, 1
            m = (face == 1) | (face == 2)
            x[m], y[m], z[m], nx[m] = s[m] * w / 2, v[m] * h, u[m] * d, s[m]
            m = (face == 3) | (face == 4)
            z[m], y[m], x[m], nz[m] = s[m] * d / 2, v[m] * h, u[m] * w, s[m]
            rw = 0.025
            rib = np.where(face == 0, (abs(x) < rw) | (abs(z) < rw),
                           np.where((face == 1) | (face == 2), abs(z) < rw, abs(x) < rw))
            col = np.where(rib[:, None], rc, bc)
            # bow
            kb = 60
            bd = rng.normal(size=(kb, 3)); bd /= np.linalg.norm(bd, axis=1, keepdims=True)
            x = np.r_[x, bd[:, 0] * .035]; y = np.r_[y, h + .02 + bd[:, 1] * .03]; z = np.r_[z, bd[:, 2] * .035]
            nx = np.r_[nx, bd[:, 0]]; ny = np.r_[ny, bd[:, 1]]; nz = np.r_[nz, bd[:, 2]]
            col = np.vstack([col, np.tile(rc, (kb, 1))])
            cy, sy = math.cos(yaw), math.sin(yaw)
            X, Z = x * cy + z * sy, -x * sy + z * cy
            NX, NZ = nx * cy + nz * sy, -nx * sy + nz * cy
            cx, cz = rad * math.cos(ang), rad * math.sin(ang)
            t0 = 3.5 + i * 0.9
            self.add(np.stack([X + cx, y, Z + cz], 1), col, np.stack([NX, ny, NZ], 1),
                     t0, t0 + 0.7, base=(cx, 0, cz))


LIGHT_DIR = np.array([-0.35, 0.55, 0.75])
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)
RAMP_CP = np.array([ord(c) for c in RAMP], np.uint16)


def hsv(h):
    k = (h * 6.0) % 6.0
    return np.stack([np.clip(abs(k - 3) - 1, 0, 1), np.clip(2 - abs(k - 2), 0, 1), np.clip(2 - abs(k - 4), 0, 1)], 1)


def project(scene, t, rot, aspect):
    """Return (cells, chars, colors, glow, npoints) for the 3D scene at time t."""
    S = scene
    dt = t - S.t0
    s = np.where(S.t1 > S.t0, np.clip(dt / np.maximum(S.t1 - S.t0, 1e-6), 0, 1), (dt >= 0).astype(float))
    s = s * s * (3 - 2 * s)
    idx = np.nonzero(s > 0.002)[0]
    if len(idx) == 0:
        return None
    base, sc = S.base[idx], s[idx, None]
    p = base + (S.pos[idx] - base) * sc
    n3 = S.nrm[idx]
    fx = S.fix[idx]
    ang = np.where(fx == 0, rot, np.where(fx == 1, t * 0.9, 0.0))
    ca, sa = np.cos(ang), np.sin(ang)
    X = p[:, 0] * ca + p[:, 2] * sa
    Z = -p[:, 0] * sa + p[:, 2] * ca
    Y = p[:, 1] - YC
    NX = n3[:, 0] * ca + n3[:, 2] * sa
    NZ = -n3[:, 0] * sa + n3[:, 2] * ca
    NY = n3[:, 1]
    cp_, sp_ = math.cos(PITCH), math.sin(PITCH)
    Ys, D = Y * cp_ - Z * sp_, Z * cp_ + Y * sp_
    NYs, NZs = NY * cp_ - NZ * sp_, NZ * cp_ + NY * sp_
    raw = NX * LIGHT_DIR[0] + NYs * LIGHT_DIR[1] + NZs * LIGHT_DIR[2]
    lam = np.clip(np.where(fx == 1, abs(raw), raw), 0, 1)
    tw = S.tw[idx]
    bias = S.bias[idx]
    lit = bias * (0.30 + 0.85 * lam)
    lit = np.where(tw == 2, bias * (0.9 + 0.1 * np.sin(t * 6)),
                   np.where(tw == 3, 0.45 + 0.55 * lam + 0.08 * np.sin(t * 6 + S.phase[idx]), lit))
    rgb = S.col[idx] * np.clip(lit * 1.1 + 0.12, 0, 1)[:, None]
    rgb = rgb + (S.shiny[idx] * lam ** 14 * 0.65)[:, None]
    ci = np.clip(((lit * 0.75 + S.jit[idx] * 0.35) * (len(RAMP) - 1)).astype(int), 1, len(RAMP) - 1)
    # star and rays use their own density
    ci = np.where(tw == 3, np.clip(((lit * 0.8 + 0.25) * (len(RAMP) - 1)).astype(int), 8, len(RAMP) - 1), ci)
    ci = np.where(tw == 2, np.clip((lit * (len(RAMP) - 1)).astype(int), 1, len(RAMP) - 1), ci)
    m1 = np.nonzero(tw == 1)[0]
    if len(m1):
        ly, ph = p[m1, 1], S.phase[idx][m1]
        la = np.arctan2(p[m1, 2], p[m1, 0])
        pat = int(t / 5.0) % 4
        own = S.col[idx][m1]
        if pat == 0:
            b, lc = 0.5 + 0.5 * np.sin(t * 4 + ph * 3), own
        elif pat == 1:
            b, lc = np.clip(0.5 + 0.9 * np.sin(t * 6 - ly * 16), 0, 1), own
        elif pat == 2:
            b, lc = 0.65 + 0.35 * np.sin(t * 3 + ph), hsv((ly * 1.6 + la / (2 * np.pi) + t * 0.35) % 1.0)
        else:
            breathe = 0.5 + 0.5 * np.sin(t * 2.5)
            b = np.full(len(m1), 0.35 + 0.65 * breathe)
            lc = np.tile([1., .85, .5], (len(m1), 1))
        rgb[m1] = lc * (0.30 + 0.70 * b)[:, None]
        ci[m1] = np.clip(((0.30 + 0.70 * b) * (len(RAMP) - 1)).astype(int), 4, len(RAMP) - 1)
    rgb = np.clip(rgb, 0, 1) * 255
    cpc = RAMP_CP[ci].astype(np.int64)
    settle = S.t1[idx] + 0.5 + S.jit[idx] * 2.5
    settling = (t < settle) & (tw != 2)
    sweep = np.zeros(len(idx), bool)
    if t > 19.0:
        cyc = 7.0
        wy = -0.10 + ((t - 19.0) % cyc) / cyc * 1.5
        sweep = (abs(p[:, 1] - wy) < 0.06) & (tw != 2)
    hx = idx.astype(np.int64) * 2654435761 + int(t * 20) * 97000291
    hx ^= (hx >> 13)
    hx = np.abs(hx)
    flick = ((hx // 7) % 1000 < 10) & (tw != 2)
    scr = settling | sweep | flick
    cpc = np.where(scr, TABLE_CP[hx % len(TABLE_CP)], cpc)
    mixf = np.maximum.reduce([settling * 0.5, sweep * 0.75, flick * 0.45])
    mixc = np.where(sweep[:, None], [150., 255., 235.], [110., 255., 150.])
    rgb = rgb * (1 - mixf[:, None]) + mixc * mixf[:, None]
    f = 4.0 / (4.0 - D)
    c = np.rint(COLS / 2 + X * f * SCALE * aspect).astype(int)
    r = np.rint(ROWS * 0.45 - Ys * f * SCALE).astype(int)
    ok = (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS)
    order = np.argsort(D[ok])                     
    cell = (r * COLS + c)[ok][order]
    fl = (tw == 1) & (Z > 0.0) & ok
    glow = (c[fl], r[fl], rgb[fl])
    return cell, cpc[ok][order].astype(np.uint16), rgb[ok][order].astype(np.uint8), glow, len(idx)


def star_cell(aspect):
    yc = Y0 + HT + 0.065 - YC
    cp_, sp_ = math.cos(PITCH), math.sin(PITCH)
    f = 4.0 / (4.0 - yc * sp_)
    return COLS / 2, ROWS * 0.45 - yc * cp_ * f * SCALE


def compose(scene, t, rot, aspect):
    chars = np.zeros(ROWS * COLS, np.uint16)
    cols = np.zeros((ROWS * COLS, 3), np.uint8)

    def put(cx, cy, ch, color):
        ok = (cx >= 0) & (cx < COLS) & (cy >= 0) & (cy < ROWS)
        cell = (cy * COLS + cx)[ok]
        chars[cell] = ch[ok]
        cols[cell] = color[ok]

    # background stars
    b = 0.35 + 0.35 * np.sin(t * 1.3 + scene.bg_ph)
    col = np.stack([b * 200, b * 215, b * 255], 1).astype(np.uint8)
    ch = np.where(scene.bg_ph > 3.5, ord('+'), ord('.')).astype(np.uint16)
    put(scene.bg_x.astype(int), scene.bg_y.astype(int), ch, col)
    period = 3.2
    k = int(t / period)
    lt = t - k * period
    if t > 2 and lt < 0.7:
        rg = np.random.default_rng(k)
        x0, y0 = rg.random() * COLS * 0.8 + COLS * 0.1, rg.random() * ROWS * 0.3
        dx, dy = 70 * rg.choice([-1, 1]), 26
        prog = lt / 0.7
        for j in range(16):
            q = prog - j * 0.02
            if q < 0:
                continue
            x, y = int(x0 + dx * q), int(y0 + dy * q)
            if 0 <= x < COLS and 0 <= y < ROWS:
                v = max(60, 255 - j * 14)
                chars[y * COLS + x] = ord('*' if j == 0 else '-' if j < 5 else '.')
                cols[y * COLS + x] = (v, v, min(255, v + 20))
    sx = ((scene.sn_x + np.sin(t * 0.7 + scene.sn_ph) * 2 + t * 0.6) % COLS).astype(int)
    sy = ((scene.sn_y + scene.sn_v * t) % ROWS).astype(int)
    snow_ch = np.array([ord(c) for c in ".*+'"], np.uint16)[scene.sn_c]
    br = 170 + 85 * (scene.sn_v - 1.5) / 3.0
    put(sx, sy, snow_ch, np.stack([br, br, br], 1).astype(np.uint8))
    npts = 0
    res = project(scene, t, rot, aspect)
    if res is not None:
        cell, cc, rgb, glow, npts = res
        chars[cell] = cc
        cols[cell] = rgb
        gc, gr, gcol = glow
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a_, b_ = gc + dc, gr + dr
            okg = (a_ >= 0) & (a_ < COLS) & (b_ >= 0) & (b_ < ROWS)
            cl = (b_ * COLS + a_)[okg]
            e = chars[cl] == 0
            chars[cl[e]] = ord('.')
            cols[cl] = np.clip(cols[cl].astype(np.int16) + (gcol[okg] * 0.30).astype(np.int16), 0, 255).astype(np.uint8)
    if t > 9.5:
        scx, scy = star_cell(aspect)
        glints = "*+x*+."
        for kk in range(8):
            a = t * 1.5 + kk * math.pi / 4
            rad = 5.5 + 2.5 * math.sin(t * 3 + kk)
            x, y = int(scx + math.cos(a) * rad * aspect), int(scy + math.sin(a) * rad)
            if 0 <= x < COLS and 0 <= y < ROWS and chars[y * COLS + x] == 0:
                chars[y * COLS + x] = ord(glints[(kk + int(t * 6)) % len(glints)])
                cols[y * COLS + x] = (255, 235, 150)
        flare = max(0.0, math.sin(t * 2.5)) ** 8
        for j in range(1, int(flare * 11) + 1):
            for (x, y, chr_) in ((scx + j * 2, scy, '-'), (scx - j * 2, scy, '-'), (scx, scy + j * 0.6, '|'), (scx, scy - j * 0.8, '|')):
                x, y = int(x), int(y)
                if 0 <= x < COLS and 0 <= y < ROWS and chars[y * COLS + x] in (0, ord('.'), ord('*'), ord("'")):
                    v = int(255 * (1 - j / 12))
                    chars[y * COLS + x] = ord(chr_)
                    cols[y * COLS + x] = (v, v, int(v * .8))

    if t > T_MSG:
        text = " ".join(MESSAGE)
        n_in = int((t - T_MSG) * 10)
        x0 = (COLS - len(text)) // 2
        row = ROWS - 2
        pal = [RED, GOLD, GREEN]
        for i, chh in enumerate(text[:min(n_in, len(text))]):
            if chh == " ":
                continue
            locked = n_in - i > 7
            if not locked:
                chh = TABLE[(i * 31 + int(t * 25) * 17) % len(TABLE)]
            kk = (i // 2 + int(t * 1.5)) % 3
            v = 0.85 + 0.15 * math.sin(t * 5 + i)
            chars[row * COLS + x0 + i] = ord(chh)
            cols[row * COLS + x0 + i] = (110, 255, 150) if not locked else [min(255, int(q * v)) for q in pal[kk]]
    return chars, cols, npts


KEYWORDS = r"def|return|for|in|if|import|from|class|while|else|elif|and|or|not|True|False|None|as|with|lambda"
TOKEN = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|\b(%s)\b|(\d+\.?\d*)|(\s+|\w+|.)" % KEYWORDS)


class App:
    def __init__(self, font_size, panel, handle):
        pygame.init()
        pygame.display.set_caption("Christmas Tree")
        names = "consolas,menlo,dejavusansmono,couriernew,liberationmono,monospace"
        self.font = pygame.font.SysFont(names, font_size, bold=True)
        self.small = pygame.font.SysFont(names, max(10, font_size - 1))
        self.cw = self.font.size("M")[0]
        self.ch = self.font.get_linesize()
        self.sh = self.small.get_linesize()
        self.aspect = self.ch / self.cw
        self.panel = panel
        self.handle = handle
        self.scene = Scene()
        self.cache = {}
        try:
            self.src = open(__file__, encoding="utf-8").read().splitlines()
        except OSError:
            self.src = ["# christmas_tree.py"]
        self.set_mode()

    def set_mode(self):
        self.art_h = ROWS * self.ch
        self.panel_h = (26 + 9 * self.sh) if self.panel else 0
        self.screen = pygame.display.set_mode((COLS * self.cw, self.art_h + self.panel_h))

    def glyph(self, code, color):
        key = (code, color[0] >> 3, color[1] >> 3, color[2] >> 3)
        g = self.cache.get(key)
        if g is None:
            q = (min(255, (color[0] >> 3 << 3) + 4), min(255, (color[1] >> 3 << 3) + 4), min(255, (color[2] >> 3 << 3) + 4))
            g = self.cache[key] = self.font.render(chr(code), True, q)
        return g

    def draw(self, t, fps):
        rot = math.radians(SPIN_DEG_PER_SEC * t)
        chars, cols, npts = compose(self.scene, t, rot, self.aspect)
        scr = self.screen
        scr.fill(BG)
        nz = np.nonzero(chars)[0]
        cw, ch, W = self.cw, self.ch, COLS
        blits = [(self.glyph(c, tuple(k)), ((i % W) * cw, (i // W) * ch))
                 for i, c, k in zip(nz.tolist(), chars[nz].tolist(), cols[nz].tolist())]
        scr.blits(blits, False)
        # HUD
        hud = self.small.render("t %.2fs" % t, True, (235, 190, 90))
        scr.blit(hud, (COLS * cw - hud.get_width() - 12, 8))
        lights = int((self.scene.light_t0 <= t).sum())
        pat = ["sparkle", "chase", "rainbow", "breathe"][int(t / 5.0) % 4]
        for k, line in enumerate(["@" + self.handle, "rotation %.2f\u00b0" % (math.degrees(rot) % 360),
                                  "lights %d \u00b7 %s" % (lights, pat), "points {:,}".format(npts),
                                  "letters {:,}".format(int((chars > 0).sum()))]):
            s = self.small.render(line, True, (110, 120, 140))
            scr.blit(s, (10, self.art_h - 5 * self.sh - 6 + k * self.sh))
        if self.panel:
            self.draw_panel(t, fps)
        pygame.display.flip()

    def draw_panel(self, t, fps):
        scr, y0 = self.screen, self.art_h
        pygame.draw.rect(scr, (10, 12, 20), (0, y0, scr.get_width(), self.panel_h))
        pygame.draw.line(scr, (35, 40, 60), (0, y0), (scr.get_width(), y0))
        scr.blit(self.small.render("christmas_tree.py", True, (200, 205, 220)), (10, y0 + 6))
        r = self.small.render("\u25cf running \u00b7 %d fps" % fps, True, (235, 190, 90))
        scr.blit(r, (scr.get_width() - r.get_width() - 12, y0 + 6))
        start = int(t * 5) % max(1, len(self.src) - 9)
        palette = [(110, 120, 140), (230, 150, 90), (110, 160, 255), (240, 200, 110), (205, 210, 225)]
        for row in range(9):
            ln = start + row
            if ln >= len(self.src):
                break
            x, y = 10, y0 + 26 + row * self.sh
            scr.blit(self.small.render("%3d" % (ln + 1), True, (70, 78, 100)), (x, y))
            x += 34
            for m in TOKEN.finditer(self.src[ln]):
                k = m.lastindex - 1
                txt = m.group(0).replace("\t", "    ")
                if txt.strip():
                    scr.blit(self.small.render(txt, True, palette[k]), (x, y))
                x += self.small.size(txt)[0]

    def run(self):
        clock, t, paused, n = pygame.time.Clock(), 0.0, False, 0
        while True:
            dt = clock.tick(FPS) / 1000.0
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_SPACE:
                        paused = not paused
                    elif e.key == pygame.K_r:
                        t = 0.0
                    elif e.key == pygame.K_c:
                        self.panel = not self.panel
                        self.set_mode()
                    elif e.key == pygame.K_s:
                        n += 1
                        pygame.image.save(self.screen, "screenshot_%d.png" % n)
            if not paused:
                t += dt
            self.draw(t, int(clock.get_fps()) or FPS)


def main():
    ap = argparse.ArgumentParser(description="ASCII 3D Christmas tree")
    ap.add_argument("--font", type=int, default=9, help="font size (default 9; lower = smaller window)")
    ap.add_argument("--no-code", action="store_true", help="hide the scrolling code panel")
    ap.add_argument("--handle", default="christmas.ascii", help="name shown in the HUD")
    ap.add_argument("--shot", help="render one frame to this PNG and exit")
    ap.add_argument("--time", type=float, default=20.0, help="time (s) for --shot")
    a = ap.parse_args()
    app = App(a.font, not a.no_code, a.handle)
    if a.shot:
        app.draw(a.time, FPS)
        pygame.image.save(app.screen, a.shot)
        return
    app.run()


if __name__ == "__main__":
    main()
