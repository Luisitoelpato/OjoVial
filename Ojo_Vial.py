"""
Ojo Vial v4.0 - Análisis vectorial cinemático (Calibrar primero -> Analizar después)
====================================================================================
Flujo de trabajo:
  1. Cargar video o cámara.
  2. Calibrar (manual en m/px o con 2 clics sobre el primer fotograma).
  3. Presionar "Analizar Video" para procesar todo con barra de progreso y generar
     el video renderizado con vectores y etiquetas grandes.
  4. Reproducir con gráficas sincronizadas en tiempo real y exportar CSV en m/s.
"""

import csv
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
    from tkinter import font as tkfont
    from PIL import Image, ImageDraw, ImageTk
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError:
    tk = None


# =============================================================================
# PARÁMETROS
# =============================================================================
@dataclass
class Config:
    min_width: int = 640
    min_height: int = 360
    min_fps: float = 15.0
    strict_validation: bool = False

    process_width: int = 640
    blur_kernel: int = 7
    mog_history: int = 500
    mog_var_threshold: float = 40.0
    detect_shadows: bool = True
    binary_threshold: int = 215
    morph_open: int = 5
    morph_close: int = 19           # Cierre más firme para unir techo, chasis y ventanas del auto

    min_area_px: int = 260          # Área mínima en resolución de proceso (640p)
    min_solidity: float = 0.45      # Solidez mínima para descartar contornos huecos/irregulares
    max_distance: float = 48.0
    max_missing: int = 8
    min_track_len: int = 10
    min_displacement_px: float = 25.0

    # Filtrado de ruido en el rastro
    max_step_jump_px: float = 36.0
    min_straightness: float = 0.65

    smooth_window: int = 5
    arrow_seconds: float = 0.45
    acc_arrow_scale: float = 0.12
    trail_length: int = 45
    min_vehicle_sep_m: float = 2.4

    # Tipografía grande en video
    font_scale: float = 1.55
    font_thickness: int = 4


# =============================================================================
# CINEMÁTICA Y FILTRADO DE RASTRO
# =============================================================================
@dataclass
class Track:
    tid: int
    tipo: str = "Auto"
    frames: list = field(default_factory=list)
    t: list = field(default_factory=list)
    px: list = field(default_factory=list)
    r: list = field(default_factory=list)
    v: list = field(default_factory=list)
    a: list = field(default_factory=list)
    missing: int = 0

    def speed(self):
        return float(np.hypot(*self.v[-1])) if self.v and self.v[-1] is not None else None

    def desplazamiento_neto_px(self):
        if len(self.px) < 2:
            return 0.0
        return math.hypot(self.px[-1][0] - self.px[0][0], self.px[-1][1] - self.px[0][1])

    def longitud_rastro_px(self):
        if len(self.px) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(self.px)):
            total += math.hypot(self.px[i][0] - self.px[i - 1][0], self.px[i][1] - self.px[i - 1][1])
        return total

    def indice_rectitud(self):
        long_total = self.longitud_rastro_px()
        if long_total <= 1e-6:
            return 0.0
        return self.desplazamiento_neto_px() / long_total

    def es_rastro_limpio(self, cfg: Config):
        if len(self.t) < cfg.min_track_len:
            return False
        if self.desplazamiento_neto_px() < cfg.min_displacement_px:
            return False
        if self.indice_rectitud() < cfg.min_straightness:
            return False
        return True


class VectorModel:
    def __init__(self, cfg: Config, scale: float = 1.0):
        self.cfg, self.scale = cfg, scale

    def update(self, tr: Track, k: int, dt: float, cx: float, cy: float):
        if tr.px:
            prev_x, prev_y = tr.px[-1]
            cx = 0.75 * cx + 0.25 * prev_x
            cy = 0.75 * cy + 0.25 * prev_y

        tr.frames.append(k)
        tr.t.append(k * dt)
        tr.px.append((cx, cy))
        tr.tipo = "Auto"

        raw = np.array(tr.px[-self.cfg.smooth_window:], dtype=float) * self.scale
        tr.r.append(tuple(raw.mean(axis=0)))

        v = a = None
        if len(tr.r) >= 2:
            h = tr.t[-1] - tr.t[-2]
            v_curr = (np.array(tr.r[-1]) - np.array(tr.r[-2])) / h
            if tr.v and tr.v[-1] is not None:
                v_curr = 0.6 * v_curr + 0.4 * np.array(tr.v[-1])
            v = tuple(v_curr)

            if tr.v and tr.v[-1] is not None:
                a_curr = (np.array(v) - np.array(tr.v[-1])) / h
                if tr.a and tr.a[-1] is not None:
                    a_curr = 0.5 * a_curr + 0.5 * np.array(tr.a[-1])
                a = tuple(a_curr)

        tr.v.append(v)
        tr.a.append(a)


# =============================================================================
# DETECCIÓN MEJORADA DE AUTOS
# =============================================================================
class VehicleDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog_history,
            varThreshold=cfg.mog_var_threshold,
            detectShadows=cfg.detect_shadows
        )
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_open, cfg.morph_open))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_close, cfg.morph_close))
        self.k_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    def _fusionar_cajas_cercanas(self, boxes, dist_min_px):
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        fusionadas = []
        for (x, y, w, h) in boxes:
            cx, cy = x + w / 2.0, y + h / 2.0
            absorbido = False
            for i, (fx, fy, fw, fh) in enumerate(fusionadas):
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                se_tocan = not (x > fx + fw + 8 or x + w + 8 < fx or y > fy + fh + 8 or y + h + 8 < fy)
                if math.hypot(cx - fcx, cy - fcy) < dist_min_px or se_tocan:
                    nx = min(x, fx)
                    ny = min(y, fy)
                    nw = max(x + w, fx + fw) - nx
                    nh = max(y + h, fy + fh) - ny
                    fusionadas[i] = (nx, ny, nw, nh)
                    absorbido = True
                    break
            if not absorbido:
                fusionadas.append((x, y, w, h))
        return fusionadas

    def detect(self, frame, m_per_px: float):
        h_orig, w_orig = frame.shape[:2]
        ratio = self.cfg.process_width / float(w_orig)
        w_proc = self.cfg.process_width
        h_proc = int(h_orig * ratio)

        small = cv2.resize(frame, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.cfg.blur_kernel, self.cfg.blur_kernel), 0)

        mask = self.bg.apply(gray)
        _, mask = cv2.threshold(mask, self.cfg.binary_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        mask = cv2.dilate(mask, self.k_dilate, iterations=1)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.cfg.min_area_px:
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = (area / hull_area) if hull_area > 0 else 0.0
            if solidity < self.cfg.min_solidity:
                continue

            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = w / float(h)
            if aspect_ratio < 0.25 or aspect_ratio > 4.2:
                continue

            raw_boxes.append((x, y, w, h))

        if m_per_px != 1.0 and m_per_px > 0:
            dist_fusion_proc = (self.cfg.min_vehicle_sep_m / m_per_px) * ratio
        else:
            dist_fusion_proc = 50.0

        merged_boxes = self._fusionar_cajas_cercanas(raw_boxes, dist_fusion_proc)

        inv_ratio = 1.0 / ratio
        found = []
        for (x, y, w, h) in merged_boxes:
            ox, oy, ow, oh = x * inv_ratio, y * inv_ratio, w * inv_ratio, h * inv_ratio
            found.append((ox + ow / 2.0, oy + oh / 2.0, (int(ox), int(oy), int(ow), int(oh))))

        return found, mask


class CentroidTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.next_id = 1
        self.active, self.last_xy, self.finished = {}, {}, []

    def match(self, detections, scale_ratio=1.0):
        max_dist_orig = self.cfg.max_distance * scale_ratio
        max_jump_orig = self.cfg.max_step_jump_px * scale_ratio
        pairs, used_t, used_d, cand = [], set(), set(), []

        for tid, (px, py) in self.last_xy.items():
            for j, (cx, cy, _) in enumerate(detections):
                d = math.hypot(cx - px, cy - py)
                if d <= min(max_dist_orig, max_jump_orig):
                    cand.append((d, tid, j))

        for d, tid, j in sorted(cand):
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            tr = self.active[tid]
            tr.missing = 0
            self.last_xy[tid] = detections[j][:2]
            pairs.append((tr, detections[j]))

        for j, det in enumerate(detections):
            if j not in used_d:
                tr = Track(self.next_id)
                self.active[tr.tid] = tr
                self.last_xy[tr.tid] = det[:2]
                self.next_id += 1
                pairs.append((tr, det))

        for tid in list(self.active):
            if tid not in used_t and all(tid != p[0].tid for p in pairs):
                self.active[tid].missing += 1
                if self.active[tid].missing > self.cfg.max_missing:
                    self.finished.append(self.active.pop(tid))
                    self.last_xy.pop(tid, None)
        return pairs

    def all_tracks(self):
        return self.finished + list(self.active.values())


class Pipeline:
    def __init__(self, cfg: Config, fps: float, scale: float = 1.0):
        self.cfg, self.dt, self.k, self.scale = cfg, 1.0 / fps, 0, scale
        self.detector = VehicleDetector(cfg)
        self.tracker = CentroidTracker(cfg)
        self.model = VectorModel(cfg, scale)

    @property
    def unit(self):
        return "m" if self.scale != 1.0 else "px"

    def valid_tracks(self):
        return [t for t in self.tracker.all_tracks() if t.es_rastro_limpio(self.cfg)]

    def track_en_frame(self, k_frame: int):
        candidatos = [tr for tr in self.valid_tracks() if tr.frames[0] <= k_frame <= tr.frames[-1]]
        return max(candidatos, key=lambda t: len(t.t)) if candidatos else None

    def main_track(self):
        act = [t for t in self.tracker.active.values()
               if t.missing == 0 and t.r and t.desplazamiento_neto_px() >= self.cfg.min_displacement_px
               and t.indice_rectitud() >= self.cfg.min_straightness]
        return max(act, key=lambda t: len(t.t)) if act else None

    def process(self, frame):
        w_orig = frame.shape[1]
        scale_ratio = w_orig / float(self.cfg.process_width)
        detections, mask = self.detector.detect(frame, self.scale)

        for tr, (cx, cy, _) in self.tracker.match(detections, scale_ratio):
            self.model.update(tr, self.k, self.dt, cx, cy)

        out = self.render(frame.copy(), detections)
        self.k += 1
        return out, mask

    def render(self, img, detections):
        cfg = self.cfg
        for _, _, (x, y, w, h) in detections:
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2)

        for tr in self.tracker.active.values():
            if (tr.missing or len(tr.px) < 5
                    or tr.desplazamiento_neto_px() < cfg.min_displacement_px
                    or tr.indice_rectitud() < cfg.min_straightness):
                continue

            cx, cy = map(int, tr.px[-1])
            pts = np.array(tr.px[-cfg.trail_length:], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (246, 181, 100), 4)
            cv2.circle(img, (cx, cy), 7, (255, 255, 255), -1)
            cv2.circle(img, (cx, cy), 10, (118, 230, 0), 2)

            label = f"Auto #{tr.tid}"
            if tr.v[-1] is not None:
                vpx = np.array(tr.v[-1]) / self.scale
                end = (int(cx + vpx[0] * cfg.arrow_seconds), int(cy + vpx[1] * cfg.arrow_seconds))
                cv2.arrowedLine(img, (cx, cy), end, (118, 230, 0), 5, tipLength=0.25)
                s = tr.speed()
                label += f" | {s * 3.6:.1f} km/h ({s:.1f} m/s)" if self.unit == "m" else f" | {s:.0f} px/s"

            if tr.a[-1] is not None:
                apx = np.array(tr.a[-1]) / self.scale
                end = (int(cx + apx[0] * cfg.acc_arrow_scale), int(cy + apx[1] * cfg.acc_arrow_scale))
                cv2.arrowedLine(img, (cx, cy), end, (255, 121, 41), 5, tipLength=0.25)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, cfg.font_thickness
            )
            pad = 10
            x1 = max(10, min(img.shape[1] - tw - pad * 2, cx + 12))
            y1 = max(th + pad * 2, cy - 15)
            cv2.rectangle(img, (x1 - pad, y1 - th - pad), (x1 + tw + pad, y1 + baseline), (57, 34, 10), -1)
            cv2.rectangle(img, (x1 - pad, y1 - th - pad), (x1 + tw + pad, y1 + baseline), (118, 230, 0), 2)
            cv2.putText(img, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX,
                        cfg.font_scale, (255, 255, 255), cfg.font_thickness, cv2.LINE_AA)
        return img

    def export_csv(self, path):
        u = self.unit
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow([
                "id_vehiculo",
                "tipo",
                "fotograma",
                "segundo_video_s",
                f"pos_x_{u}",
                f"pos_y_{u}",
                "pos_x_px",
                "pos_y_px",
                f"vel_x_{u}_s",
                f"vel_y_{u}_s",
                f"velocidad_magnitud_{u}_s",
                "velocidad_km_h",
                f"acel_x_{u}_s2",
                f"acel_y_{u}_s2",
                f"aceleracion_magnitud_{u}_s2",
                "calidad_rastro_rectitud"
            ])
            for tr in self.valid_tracks():
                rectitud = f"{tr.indice_rectitud():.3f}"
                for i, t in enumerate(tr.t):
                    v, a = tr.v[i], tr.a[i]
                    if v is not None:
                        vx_str, vy_str = f"{v[0]:.4f}", f"{v[1]:.4f}"
                        v_mag = math.hypot(*v)
                        vmag_str = f"{v_mag:.4f}"
                        vkmh_str = f"{v_mag * 3.6:.2f}" if u == "m" else ""
                    else:
                        vx_str = vy_str = vmag_str = vkmh_str = ""

                    if a is not None:
                        ax_str, ay_str = f"{a[0]:.4f}", f"{a[1]:.4f}"
                        amag_str = f"{math.hypot(*a):.4f}"
                    else:
                        ax_str = ay_str = amag_str = ""

                    wr.writerow([
                        tr.tid,
                        tr.tipo,
                        tr.frames[i],
                        f"{t:.4f}",
                        f"{tr.r[i][0]:.4f}",
                        f"{tr.r[i][1]:.4f}",
                        f"{tr.px[i][0]:.1f}",
                        f"{tr.px[i][1]:.1f}",
                        vx_str,
                        vy_str,
                        vmag_str,
                        vkmh_str,
                        ax_str,
                        ay_str,
                        amag_str,
                        rectitud
                    ])


# =============================================================================
# TEMA VISUAL: verde, azul y blanco
# =============================================================================
def _mezclar(c1, c2, t):
    """Mezcla dos colores hex (t=0 -> c1, t=1 -> c2)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


class Tema:
    BLANCO = "#FFFFFF"
    FONDO = "#E9F3FB"
    NAVY = "#0B2E4F"
    NAVY_OSCURO = "#0A2239"
    AZUL = "#1565C0"
    AZUL_MEDIO = "#1E88E5"
    AZUL_CLARO = "#90CAF9"
    AZUL_PALIDO = "#E3F2FD"
    VERDE = "#2E9E5B"
    VERDE_OSCURO = "#1B7F45"
    VERDE_CLARO = "#8EDCA9"
    VERDE_PALIDO = "#E6F7EE"
    TEAL = "#00897B"
    ALERTA = "#C62828"
    ALERTA_PALIDO = "#FDECEC"
    SERIES = ["#1565C0", "#2E9E5B", "#42A5F5", "#00796B", "#7BD389", "#0D47A1"]
    F = {}  # fuentes; se resuelven al crear la ventana


def _resolver_fuentes(root):
    disponibles = set(tkfont.families(root))

    def elegir(*candidatas):
        for nombre in candidatas:
            if nombre in disponibles:
                return nombre
        return "Arial"

    titulo = elegir("Bahnschrift", "Trebuchet MS", "Segoe UI Semibold", "Verdana", "DejaVu Sans")
    cuerpo = elegir("Segoe UI", "Calibri", "Helvetica Neue", "DejaVu Sans")
    serif = elegir("Georgia", "Cambria", "DejaVu Serif", "Times New Roman")
    mono = elegir("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New")
    Tema.F.update({
        "marca": (titulo, 24, "bold"),
        "sub": (serif, 10, "italic"),
        "seccion": (titulo, 12, "bold"),
        "insignia": (titulo, 9, "bold"),
        "cuerpo": (cuerpo, 10),
        "boton": (titulo, 11, "bold"),
        "dato": (mono, 11, "bold"),
        "dato_chico": (mono, 9),
        "estado": (serif, 10, "italic"),
        "porcentaje": (cuerpo, 9, "bold"),
        "entrada": (mono, 13, "bold"),
        "tip": (cuerpo, 9),
        "vacio_t": (titulo, 20, "bold"),
        "vacio_s": (serif, 12, "italic"),
    })


# =============================================================================
# ICONOS DIBUJADOS CON PIL (sin archivos externos)
# =============================================================================
def hacer_icono(nombre, tam=22, color="#FFFFFF", acento="#0B2E4F"):
    k = 4  # supermuestreo para bordes suaves
    N = tam * k
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = N / 100.0
    CL = (0, 0, 0, 0)

    def P(*v):
        return [x * u for x in v]

    def circ(cx, cy, r, fill):
        d.ellipse(P(cx - r, cy - r, cx + r, cy + r), fill=fill)

    def lin(pts, w, fill):
        d.line(P(*[c for p in pts for c in p]), fill=fill, width=max(1, int(w * u)), joint="curve")
        for x, y in pts:
            circ(x, y, w / 2.0, fill)

    def rr(x1, y1, x2, y2, r, fill):
        d.rounded_rectangle(P(x1, y1, x2, y2), radius=r * u, fill=fill)

    def poly(*v, fill):
        d.polygon(P(*v), fill=fill)

    if nombre == "carpeta":
        rr(8, 20, 44, 44, 5, color)
        rr(8, 30, 92, 84, 8, color)
    elif nombre == "camara":
        rr(6, 28, 62, 76, 9, color)
        poly(66, 42, 94, 26, 94, 78, 66, 62, fill=color)
        circ(34, 52, 14, CL)
        circ(34, 52, 7, color)
    elif nombre == "check":
        lin([(20, 54), (42, 76), (80, 28)], 14, color)
    elif nombre == "dospuntos":
        lin([(24, 74), (76, 26)], 7, color)
        circ(24, 74, 16, color)
        circ(76, 26, 16, color)
        circ(24, 74, 6, CL)
        circ(76, 26, 6, CL)
    elif nombre == "play":
        poly(28, 16, 28, 84, 86, 50, fill=color)
        lin([(28, 16), (28, 84), (86, 50), (28, 16)], 8, color)
    elif nombre == "pausa":
        rr(22, 16, 42, 84, 5, color)
        rr(58, 16, 78, 84, 5, color)
    elif nombre == "reinicio":
        d.arc(P(14, 14, 86, 86), start=40, end=330, fill=color, width=max(1, int(12 * u)))
        r, ang = 30.0, math.radians(330)
        px, py = 50 + r * math.cos(ang), 50 + r * math.sin(ang)
        tx, ty = -math.sin(ang), math.cos(ang)
        nx, ny = math.cos(ang), math.sin(ang)
        poly(px + tx * 22, py + ty * 22, px + nx * 19, py + ny * 19, px - nx * 19, py - ny * 19, fill=color)
    elif nombre == "descarga":
        lin([(50, 12), (50, 52)], 12, color)
        poly(24, 42, 76, 42, 50, 74, fill=color)
        lin([(16, 62), (16, 86), (84, 86), (84, 62)], 9, color)
    elif nombre == "analizar":
        rr(12, 54, 32, 88, 5, color)
        rr(40, 32, 60, 88, 5, color)
        rr(68, 10, 88, 88, 5, color)
    elif nombre == "auto":
        rr(6, 50, 94, 76, 9, color)
        poly(22, 50, 33, 24, 67, 24, 80, 50, fill=color)
        poly(31, 47, 38, 30, 48, 30, 48, 47, fill=CL)
        poly(52, 47, 52, 30, 63, 30, 70, 47, fill=CL)
        for cx in (28, 72):
            circ(cx, 78, 16, CL)
            circ(cx, 78, 12, color)
            circ(cx, 78, 4, CL)
    elif nombre == "pin":
        circ(50, 38, 28, color)
        poly(26, 52, 74, 52, 50, 94, fill=color)
        circ(50, 38, 11, CL)
    elif nombre == "velocimetro":
        d.arc(P(10, 24, 90, 104), start=180, end=360, fill=color, width=max(1, int(12 * u)))
        lin([(50, 64), (72, 40)], 9, color)
        circ(50, 64, 9, color)
    elif nombre == "rayo":
        poly(58, 6, 22, 56, 46, 56, 38, 94, 78, 40, 54, 40, fill=color)
    elif nombre == "info":
        circ(50, 50, 44, color)
        lin([(50, 46), (50, 72)], 10, CL)
        circ(50, 28, 6.5, CL)
    elif nombre == "pelicula":
        rr(8, 16, 92, 84, 10, color)
        for x in (18, 34, 50, 66, 82):
            rr(x - 4, 22, x + 4, 31, 2, CL)
            rr(x - 4, 69, x + 4, 78, 2, CL)
        poly(42, 38, 42, 62, 64, 50, fill=CL)
    elif nombre == "ojo":
        pts = []
        for i in range(41):
            t = i / 40.0
            pts += [6 + 88 * t, 50 - 27 * math.sin(math.pi * t)]
        for i in range(40, -1, -1):
            t = i / 40.0
            pts += [6 + 88 * t, 50 + 27 * math.sin(math.pi * t)]
        poly(*pts, fill=color)
        circ(50, 50, 19, acento)
        circ(50, 50, 8, Tema.NAVY)
        circ(57, 43, 4, "#FFFFFF")

    img = img.resize((tam, tam), Image.LANCZOS)
    return ImageTk.PhotoImage(img)


def hacer_banner(ancho=400, alto=78):
    x = np.linspace(0.0, 1.0, ancho)[None, :, None]
    c1 = np.array([11, 78, 153], dtype=float)
    c2 = np.array([36, 160, 96], dtype=float)
    arr = np.repeat(c1 * (1 - x) + c2 * x, alto, axis=0)
    img = Image.fromarray(arr.astype("uint8"), "RGB").convert("RGBA")
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dd = ImageDraw.Draw(capa)
    dd.ellipse((210, -50, 370, 110), fill=(255, 255, 255, 28))
    dd.ellipse((150, 40, 250, 140), fill=(255, 255, 255, 20))
    return ImageTk.PhotoImage(Image.alpha_composite(img, capa).convert("RGB"))


# =============================================================================
# COMPONENTES VISUALES
# =============================================================================
_BaseCanvas = tk.Canvas if tk is not None else object


class Tooltip:
    def __init__(self, widget, texto):
        self.widget, self.texto = widget, texto
        self.ventana = self.job = None
        widget.bind("<Enter>", self._programar, add="+")
        widget.bind("<Leave>", self._ocultar, add="+")
        widget.bind("<ButtonPress>", self._ocultar, add="+")

    def _programar(self, _e=None):
        self._ocultar()
        self.job = self.widget.after(450, self._mostrar)

    def _mostrar(self):
        self.job = None
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 2
        if y + 34 > self.widget.winfo_screenheight():
            y = self.widget.winfo_rooty() - 34
        self.ventana = tk.Toplevel(self.widget)
        self.ventana.wm_overrideredirect(True)
        self.ventana.wm_geometry(f"+{x}+{y}")
        marco = tk.Frame(self.ventana, bg=Tema.VERDE, padx=1, pady=1)
        marco.pack()
        tk.Label(marco, text=self.texto, bg=Tema.NAVY, fg="white", font=Tema.F["tip"],
                 padx=8, pady=3, bd=0).pack()

    def _ocultar(self, _e=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.ventana:
            self.ventana.destroy()
            self.ventana = None


class BotonIcono(_BaseCanvas):
    """Botón redondeado con icono, texto corto opcional y sombra del mismo color."""
    SOMBRA = 6

    def __init__(self, parent, comando, icono=None, texto="", color=Tema.AZUL, fg="white",
                 alto=38, ancho=60, tooltip=None, fuente=None):
        self._bg_padre = parent.cget("bg")
        super().__init__(parent, width=ancho, height=alto + self.SOMBRA + 1, bg=self._bg_padre,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.comando, self.icono, self.texto = comando, icono, texto
        self.color, self.fg = color, fg
        self.fuente = fuente or Tema.F["boton"]
        self.hover = self.presionado = False
        self.c_hover = _mezclar(color, "#FFFFFF", 0.18)
        self.c_sombra1 = _mezclar(color, self._bg_padre, 0.50)
        self.c_sombra2 = _mezclar(color, self._bg_padre, 0.78)
        self._ancho_texto = tkfont.Font(root=parent, font=self.fuente).measure(texto) if texto else 0
        self.bind("<Configure>", lambda _e: self._dibujar())
        self.bind("<Enter>", self._entrar)
        self.bind("<Leave>", self._salir)
        self.bind("<ButtonPress-1>", self._presionar)
        self.bind("<ButtonRelease-1>", self._soltar)
        if tooltip:
            Tooltip(self, tooltip)

    def _redondo(self, x1, y1, x2, y2, r, color):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        self.create_polygon(pts, smooth=True, fill=color, outline=color)

    def _dibujar(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20 or h < 20:
            return
        s = self.SOMBRA
        x2, y2 = w - s - 1, h - s - 1
        r = min(12, (y2 - 1) // 2)
        if self.presionado:
            self._redondo(4, 4, x2 + 3, y2 + 3, r, self.c_sombra1)
            o = 2
        else:
            self._redondo(1 + s, 1 + s, x2 + s, y2 + s, r, self.c_sombra2)
            self._redondo(4, 4, x2 + 3, y2 + 3, r, self.c_sombra1)
            o = 0
        self._redondo(1 + o, 1 + o, x2 + o, y2 + o, r, self.c_hover if self.hover else self.color)

        cx, cy = (1 + x2) / 2.0 + o, (1 + y2) / 2.0 + o
        ai = self.icono.width() if self.icono else 0
        sep = 8 if (self.icono and self.texto) else 0
        x = cx - (ai + sep + self._ancho_texto) / 2.0
        if self.icono:
            self.create_image(x, cy, image=self.icono, anchor="w")
            x += ai + sep
        if self.texto:
            self.create_text(x, cy, text=self.texto, anchor="w", fill=self.fg, font=self.fuente)

    def _entrar(self, _e):
        self.hover = True
        self._dibujar()

    def _salir(self, _e):
        self.hover = self.presionado = False
        self._dibujar()

    def _presionar(self, _e):
        self.presionado = True
        self._dibujar()

    def _soltar(self, e):
        era = self.presionado
        self.presionado = False
        self._dibujar()
        if era and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self.comando()


def tarjeta(parent, color_sombra, bg=Tema.BLANCO, pad=10, grosor=6):
    """Tarjeta con sombra de color en dos capas. Devuelve (contenedor, interior)."""
    fondo = parent.cget("bg")
    ext = tk.Frame(parent, bg=fondo)
    s2 = tk.Frame(ext, bg=_mezclar(color_sombra, fondo, 0.75))
    s1 = tk.Frame(ext, bg=_mezclar(color_sombra, fondo, 0.45))
    s2.place(x=grosor, y=grosor, relwidth=1, relheight=1, width=-grosor, height=-grosor)
    s1.place(x=grosor // 2, y=grosor // 2, relwidth=1, relheight=1, width=-grosor, height=-grosor)
    interior = tk.Frame(ext, bg=bg, padx=pad, pady=pad)
    interior.pack(fill="both", expand=True, padx=(0, grosor), pady=(0, grosor))
    return ext, interior


def encabezado(parent, num, texto, color):
    bg = parent.cget("bg")
    fr = tk.Frame(parent, bg=bg)
    insignia = tk.Canvas(fr, width=24, height=24, bg=bg, highlightthickness=0)
    if num is None:
        insignia.create_oval(6, 6, 18, 18, fill=color, outline=_mezclar(color, bg, 0.6), width=3)
    else:
        insignia.create_oval(1, 1, 23, 23, fill=color, outline="")
        insignia.create_text(12, 12, text=str(num), fill="white", font=Tema.F["insignia"])
    insignia.pack(side="left")
    tk.Label(fr, text=texto, bg=bg, fg=color, font=Tema.F["seccion"]).pack(side="left", padx=8)
    return fr


def fila_dato(parent, icono, texto, color, fuente):
    bg = parent.cget("bg")
    fr = tk.Frame(parent, bg=bg)
    fr.pack(fill="x", pady=2)
    tk.Label(fr, image=icono, bg=bg).pack(side="left")
    lbl = tk.Label(fr, text=texto, bg=bg, fg=color, font=fuente, anchor="w",
                   justify="left", wraplength=262)
    lbl.pack(side="left", padx=(8, 0), fill="x", expand=True)
    return lbl


# =============================================================================
# INTERFAZ GRÁFICA
# =============================================================================
class AplicacionCinematica:
    def __init__(self, root):
        self.root = root
        self.root.title("Ojo Vial")
        self.root.geometry("1320x820")

        self.ruta_video = None
        self.ruta_video_procesado = os.path.join(tempfile.gettempdir(), "ojo_vial_renderizado.mp4")
        self.captura = None
        self.es_camara = False
        self.reproduciendo = False
        self.analizando = False
        self.video_listo = False

        self.calibracion_metros = 1.0
        self.velocidad_max_kmh = None
        self.cfg = Config()
        self.fps = 30.0
        self.total_frames = 0
        self.frame_actual_idx = 0
        self.frame_size = (1, 1)
        self.primer_frame_original = None
        self.pipeline = None
        self.calibrando, self.puntos_calib = False, []
        self.vista = (1.0, 0, 0)

        # Referencias para la ventana ampliada de la trayectoria 3D
        self.ventana_3d = None
        self.figura_3d_ampliada = None
        self.ax_3d_ampliada = None
        self.canvas_3d_ampliada = None
        self.ultimo_k_graficas = 0

        self.preparar_estilo()

        self.root.columnconfigure(0, weight=0, minsize=340)
        self.root.columnconfigure(1, weight=3)
        self.root.columnconfigure(2, weight=2)
        self.root.rowconfigure(0, weight=1)

        self.construir_panel_izquierdo()
        self.construir_panel_central()
        self.construir_panel_derecho()

    def preparar_estilo(self):
        _resolver_fuentes(self.root)
        self.root.configure(bg=Tema.FONDO)

        estilo = ttk.Style(self.root)
        try:
            estilo.theme_use("clam")
        except tk.TclError:
            pass
        estilo.configure("Ojo.Horizontal.TProgressbar", troughcolor=Tema.AZUL_PALIDO,
                         background=Tema.VERDE, bordercolor=Tema.AZUL_CLARO,
                         lightcolor=Tema.VERDE_CLARO, darkcolor=Tema.VERDE, thickness=14)

        b = Tema.BLANCO
        self.ic = {
            "carpeta": hacer_icono("carpeta", 22, b),
            "camara": hacer_icono("camara", 24, b),
            "check": hacer_icono("check", 22, b),
            "dospuntos": hacer_icono("dospuntos", 22, b),
            "analizar": hacer_icono("analizar", 24, b),
            "play": hacer_icono("play", 22, b),
            "pausa": hacer_icono("pausa", 22, b),
            "reinicio": hacer_icono("reinicio", 22, b),
            "descarga": hacer_icono("descarga", 22, b),
            "auto": hacer_icono("auto", 24, Tema.NAVY),
            "pin": hacer_icono("pin", 24, Tema.AZUL),
            "velocimetro": hacer_icono("velocimetro", 24, Tema.VERDE),
            "rayo": hacer_icono("rayo", 24, Tema.TEAL),
            "info": hacer_icono("info", 20, Tema.VERDE),
            "pelicula": hacer_icono("pelicula", 96, Tema.AZUL_MEDIO),
            "logo": hacer_icono("ojo", 48, b, Tema.AZUL),
            "ventana": hacer_icono("ojo", 64, Tema.AZUL, Tema.VERDE),
        }
        self.img_banner = hacer_banner()
        try:
            self.root.iconphoto(True, self.ic["ventana"])
        except tk.TclError:
            pass

    def construir_panel_izquierdo(self):
        izq = tk.Frame(self.root, bg=Tema.FONDO)
        izq.grid(row=0, column=0, sticky="nsew", padx=(10, 4), pady=10)
        F, ic = Tema.F, self.ic

        # ---- Banner
        ext, c = tarjeta(izq, Tema.VERDE, bg=Tema.AZUL, pad=0)
        ext.pack(fill="x")
        banner = tk.Canvas(c, height=78, bg=Tema.AZUL, highlightthickness=0)
        banner.pack(fill="x")
        banner.create_image(0, 0, image=self.img_banner, anchor="nw")
        banner.create_image(38, 39, image=ic["logo"])
        banner.create_text(70, 32, text="Ojo Vial", anchor="w", fill="white", font=F["marca"])
        banner.create_text(72, 58, text="Análisis vectorial", anchor="w", fill="#D6F5E3", font=F["sub"])

        # ---- 1 · Fuente
        ext, c = tarjeta(izq, Tema.AZUL, pad=8)
        ext.pack(fill="x", pady=(8, 0))
        encabezado(c, 1, "Fuente", Tema.AZUL).pack(anchor="w", pady=(0, 6))
        fila = tk.Frame(c, bg=Tema.BLANCO)
        fila.pack(fill="x")
        fila.columnconfigure((0, 1), weight=1, uniform="fuente")
        BotonIcono(fila, self.cargar_video, ic["carpeta"], "Video", Tema.AZUL,
                   tooltip="Cargar un video").grid(row=0, column=0, sticky="ew", padx=(0, 4))
        BotonIcono(fila, self.usar_camara, ic["camara"], "Cámara", Tema.VERDE,
                   tooltip="Usar cámara web").grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # ---- 2 · Escala y Límite
        ext, c = tarjeta(izq, Tema.VERDE, pad=8)
        ext.pack(fill="x", pady=(8, 0))
        encabezado(c, 2, "Calibración (m/px y Límite)", Tema.VERDE).pack(anchor="w", pady=(0, 6))

        fila_escala = tk.Frame(c, bg=Tema.BLANCO)
        fila_escala.pack(fill="x")
        self.entry_calibracion = tk.Entry(
            fila_escala, font=F["entrada"], justify="center", relief="flat", bg="#F1F8FF", fg=Tema.NAVY,
            insertbackground=Tema.VERDE, highlightthickness=2,
            highlightbackground=Tema.AZUL_CLARO, highlightcolor=Tema.VERDE)
        self.entry_calibracion.insert(0, "1.0")
        self.entry_calibracion.pack(side="left", fill="x", expand=True, ipady=5, padx=(0, 8), pady=(0, 6))
        BotonIcono(fila_escala, self.aplicar_calibracion, ic["check"], "", Tema.VERDE, ancho=46,
                   tooltip="Aplicar calibración y límite").pack(side="left", padx=(0, 4))
        BotonIcono(fila_escala, self.iniciar_calibracion_clics, ic["dospuntos"], "", Tema.AZUL, ancho=46,
                   tooltip="Calibrar con 2 clics sobre el video").pack(side="left")

        fila_limite = tk.Frame(c, bg=Tema.BLANCO)
        fila_limite.pack(fill="x")
        tk.Label(fila_limite, text="Vel. máx. (km/h):", bg=Tema.BLANCO, fg=Tema.NAVY,
                 font=F["cuerpo"]).pack(side="left", padx=(0, 6))
        self.entry_vel_max = tk.Entry(
            fila_limite, font=F["dato"], width=10, justify="center", relief="flat",
            bg="#F1F8FF", fg=Tema.NAVY, insertbackground=Tema.VERDE, highlightthickness=2,
            highlightbackground=Tema.AZUL_CLARO, highlightcolor=Tema.VERDE)
        self.entry_vel_max.pack(side="left", ipady=3)
        tk.Label(fila_limite, text="(opcional)", bg=Tema.BLANCO, fg=Tema.TEAL,
                 font=F["tip"]).pack(side="left", padx=(6, 0))

        # ---- 3 · Análisis
        ext, c = tarjeta(izq, Tema.AZUL, pad=8)
        ext.pack(fill="x", pady=(8, 0))
        encabezado(c, 3, "Análisis", Tema.AZUL).pack(anchor="w", pady=(0, 4))
        self.var_sombras = tk.BooleanVar(value=self.cfg.detect_shadows)
        tk.Checkbutton(c, text="Descartar sombras", variable=self.var_sombras, bg=Tema.BLANCO,
                       fg=Tema.NAVY, font=F["cuerpo"], selectcolor=Tema.BLANCO,
                       activebackground=Tema.BLANCO, activeforeground=Tema.VERDE,
                       highlightthickness=0, bd=0, command=self.cambiar_sombras).pack(anchor="w", pady=(0, 4))
        self.btn_analizar = BotonIcono(c, self.iniciar_preanalisis, ic["analizar"], "Analizar",
                                       Tema.VERDE_OSCURO, alto=42, tooltip="Analizar el video completo")
        self.btn_analizar.pack(fill="x", pady=(0, 4))
        self.barra_progreso = ttk.Progressbar(c, orient="horizontal", mode="determinate", maximum=100,
                                              style="Ojo.Horizontal.TProgressbar")
        self.barra_progreso.pack(fill="x", pady=(2, 4))
        self.lbl_porcentaje = tk.Label(c, text="0% - Sin analizar", fg=Tema.VERDE_OSCURO,
                                       bg=Tema.BLANCO, font=F["porcentaje"])
        self.lbl_porcentaje.pack(anchor="w")

        # ---- Datos en vivo
        ext, c = tarjeta(izq, Tema.VERDE, pad=8)
        ext.pack(fill="x", pady=(8, 0))
        encabezado(c, None, "Datos en vivo", Tema.VERDE_OSCURO).pack(anchor="w", pady=(0, 4))
        self.lbl_vehiculo = fila_dato(c, ic["auto"], "Vehículo: Ninguno", Tema.NAVY, F["dato"])
        self.lbl_posicion = fila_dato(c, ic["pin"], "Posición (x, y): (0, 0) px", Tema.AZUL, F["dato_chico"])
        self.lbl_velocidad = fila_dato(c, ic["velocimetro"], "Velocidad: 0.0 px/s", Tema.VERDE_OSCURO, F["dato_chico"])
        self.lbl_aceleracion = fila_dato(c, ic["rayo"], "Aceleración: 0.0 px/s²", Tema.TEAL, F["dato_chico"])
        self.lbl_alerta_velocidad = tk.Label(
            c, text="Límite de velocidad: Sin configurar", bg=Tema.AZUL_PALIDO, fg=Tema.NAVY,
            font=F["porcentaje"], anchor="w", justify="left", wraplength=286, padx=8, pady=4
        )
        self.lbl_alerta_velocidad.pack(fill="x", pady=(4, 0))

        # ---- Estado
        ext, c = tarjeta(izq, Tema.AZUL, bg=Tema.VERDE_PALIDO, pad=8)
        ext.pack(fill="x", pady=(8, 0))
        tk.Label(c, image=ic["info"], bg=Tema.VERDE_PALIDO).pack(side="left", anchor="n", padx=(0, 8))
        self.lbl_estado = tk.Label(c, text="Paso 1: Carga un video y calibra antes de analizar.",
                                   bg=Tema.VERDE_PALIDO, fg=Tema.NAVY, wraplength=250,
                                   justify="left", anchor="nw", height=3, font=F["estado"])
        self.lbl_estado.pack(side="left", fill="x", expand=True)

    def construir_panel_central(self):
        p = tk.Frame(self.root, bg=Tema.FONDO)
        p.grid(row=0, column=1, sticky="nsew", padx=4, pady=10)
        ic = self.ic

        ext, c = tarjeta(p, Tema.VERDE, pad=5)
        ext.pack(fill="both", expand=True)
        self.canvas_video = tk.Canvas(c, bg=Tema.NAVY_OSCURO, highlightthickness=0, width=1, height=1)
        self.canvas_video.pack(fill="both", expand=True)
        self.canvas_video.bind("<Button-1>", self.clic_lienzo)
        self.canvas_video.bind("<Configure>", self.dibujar_vacio)

        # Barra de reproducción (solo iconos)
        ext, c = tarjeta(p, Tema.AZUL, pad=6)
        ext.pack(fill="x", pady=(8, 0))
        c.columnconfigure(3, weight=1)
        BotonIcono(c, self.iniciar_reproduccion, ic["play"], "", Tema.VERDE, ancho=72,
                   tooltip="Reproducir").grid(row=0, column=0, padx=(0, 6))
        BotonIcono(c, self.pausar_reproduccion, ic["pausa"], "", Tema.AZUL, ancho=72,
                   tooltip="Pausar").grid(row=0, column=1, padx=(0, 6))
        BotonIcono(c, self.reiniciar_reproduccion, ic["reinicio"], "", Tema.AZUL_MEDIO, ancho=72,
                   tooltip="Reiniciar al inicio").grid(row=0, column=2)
        BotonIcono(c, self.exportar_csv, ic["descarga"], "CSV", Tema.NAVY, ancho=120,
                   tooltip="Exportar resultados a CSV (m/s)").grid(row=0, column=4, sticky="e")

    def dibujar_vacio(self, _ev=None):
        if self.ruta_video or self.captura is not None:
            return
        c = self.canvas_video
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50:
            return
        c.delete("all")
        c.create_image(w // 2, h // 2 - 44, image=self.ic["pelicula"])
        c.create_text(w // 2, h // 2 + 26, text="Carga un video para comenzar", width=w - 40,
                      justify="center", fill="white", font=Tema.F["vacio_t"])
        c.create_text(w // 2, h // 2 + 60, text="o conecta la cámara web",
                      fill=Tema.VERDE_CLARO, font=Tema.F["vacio_s"])

    def construir_panel_derecho(self):
        p = tk.Frame(self.root, bg=Tema.FONDO)
        p.grid(row=0, column=2, sticky="nsew", padx=(4, 10), pady=10)
        ext, c = tarjeta(p, Tema.AZUL, pad=4)
        ext.pack(fill="both", expand=True)

        # Encabezado y botón para abrir la trayectoria 3D en una ventana grande
        encabezado_graficas = tk.Frame(c, bg=Tema.BLANCO)
        encabezado_graficas.pack(fill="x", padx=4, pady=(2, 5))
        tk.Label(
            encabezado_graficas, text="Gráficas de análisis",
            bg=Tema.BLANCO, fg=Tema.NAVY, font=Tema.F["seccion"]
        ).pack(side="left")
        tk.Button(
            encabezado_graficas, text="Ampliar 3D",
            command=self.abrir_grafica_3d,
            bg=Tema.VERDE, fg="white", activebackground=Tema.VERDE_OSCURO,
            activeforeground="white", relief="flat", cursor="hand2",
            font=Tema.F["boton"], padx=9, pady=4
        ).pack(side="right")

        self.figura = Figure(figsize=(4, 6.4), dpi=100, facecolor=Tema.BLANCO)
        self.ax_vel = self.figura.add_subplot(311)
        self.ax_acc = self.figura.add_subplot(312)
        self.ax_3d = self.figura.add_subplot(313, projection="3d")
        self.titular_graficas()
        self.figura.tight_layout(pad=2.5)
        self.canvas_graficas = FigureCanvasTkAgg(self.figura, master=c)
        self.canvas_graficas.get_tk_widget().configure(width=1, height=1)
        self.canvas_graficas.get_tk_widget().pack(fill="both", expand=True)

    def abrir_grafica_3d(self):
        if self.ventana_3d is not None and self.ventana_3d.winfo_exists():
            self.ventana_3d.lift()
            self.ventana_3d.focus_force()
            return

        self.ventana_3d = tk.Toplevel(self.root)
        self.ventana_3d.title("Ojo Vial - Trayectoria 3D ampliada")
        self.ventana_3d.geometry("1050x780")
        self.ventana_3d.minsize(700, 550)
        self.ventana_3d.configure(bg=Tema.FONDO)
        self.ventana_3d.protocol("WM_DELETE_WINDOW", self.cerrar_grafica_3d)

        marco = tk.Frame(self.ventana_3d, bg=Tema.BLANCO, padx=8, pady=8)
        marco.pack(fill="both", expand=True, padx=10, pady=10)

        self.figura_3d_ampliada = Figure(
            figsize=(10, 7), dpi=100, facecolor=Tema.BLANCO
        )
        self.ax_3d_ampliada = self.figura_3d_ampliada.add_subplot(
            111, projection="3d"
        )
        self.canvas_3d_ampliada = FigureCanvasTkAgg(
            self.figura_3d_ampliada, master=marco
        )
        self.canvas_3d_ampliada.get_tk_widget().pack(fill="both", expand=True)

        self.actualizar_grafica_3d_ampliada(self.ultimo_k_graficas)

    def cerrar_grafica_3d(self):
        if self.ventana_3d is not None:
            self.ventana_3d.destroy()
        self.ventana_3d = None
        self.figura_3d_ampliada = None
        self.ax_3d_ampliada = None
        self.canvas_3d_ampliada = None

    def actualizar_grafica_3d_ampliada(self, k_limite):
        if (self.ventana_3d is None or not self.ventana_3d.winfo_exists()
                or self.ax_3d_ampliada is None):
            return

        ax = self.ax_3d_ampliada
        ax.clear()
        u = self.unidad()
        ax.set_title(
            "Trayectoria 3D de los vehículos (X, Y, tiempo)",
            fontsize=15, fontweight="bold", color=Tema.NAVY, pad=18
        )
        ax.set_xlabel(f"X [{u}]", fontsize=11, color=Tema.AZUL, labelpad=10)
        ax.set_ylabel(f"Y [{u}]", fontsize=11, color=Tema.AZUL, labelpad=10)
        ax.set_zlabel("Tiempo [s]", fontsize=11, color=Tema.AZUL, labelpad=10)
        ax.tick_params(colors=Tema.NAVY, labelsize=9)
        ax.set_facecolor("#F5FAFF")
        ax.grid(True)

        if self.pipeline is not None:
            for n_serie, tr in enumerate(self.pipeline.valid_tracks()):
                indices = [
                    i for i, fk in enumerate(tr.frames) if fk <= k_limite
                ]
                if not indices:
                    continue

                puntos = np.array([tr.r[i] for i in indices])
                tiempos = [tr.t[i] for i in indices]
                color = Tema.SERIES[n_serie % len(Tema.SERIES)]

                ax.plot(
                    puntos[:, 0], puntos[:, 1], tiempos,
                    color=color, linewidth=2.5, label=f"Auto #{tr.tid}"
                )

                ax.scatter(
                    puntos[-1, 0], puntos[-1, 1], tiempos[-1],
                    color=color, s=35
                )

            if self.pipeline.valid_tracks():
                ax.legend(
                    fontsize=10, loc="upper left",
                    facecolor="white", edgecolor=Tema.AZUL_CLARO
                )

        if not self.es_camara and self.total_frames > 0 and self.fps > 0:
            ax.set_zlim(0, max(1.0, self.total_frames / self.fps))

        ax.invert_yaxis()
        self.figura_3d_ampliada.tight_layout()
        self.canvas_3d_ampliada.draw_idle()

    def unidad(self):
        return "m" if self.calibracion_metros != 1.0 else "px"

    def titular_graficas(self):
        u = self.unidad()
        tit = dict(fontsize=10, fontweight="bold", color=Tema.NAVY)
        etq = dict(fontsize=8, color=Tema.AZUL, style="italic")
        self.ax_vel.set_title("Velocidad vs Tiempo", **tit)
        self.ax_vel.set_xlabel("t [s]", **etq); self.ax_vel.set_ylabel(f"|v| [{u}/s]", **etq)
        self.ax_acc.set_title("Aceleración vs Tiempo", **tit)
        self.ax_acc.set_xlabel("t [s]", **etq); self.ax_acc.set_ylabel(f"|a| [{u}/s²]", **etq)
        self.ax_3d.set_title("Trayectoria 3D (x, y, t)", **tit)
        self.ax_3d.set_xlabel(f"X [{u}]", fontsize=7, color=Tema.AZUL)
        self.ax_3d.set_ylabel(f"Y [{u}]", fontsize=7, color=Tema.AZUL)
        self.ax_3d.set_zlabel("t [s]", fontsize=7, color=Tema.AZUL)
        self.estilizar_ejes()

    def estilizar_ejes(self):
        for ax in (self.ax_vel, self.ax_acc):
            ax.set_facecolor("#F5FAFF")
            ax.grid(True, color="#CFE3F3", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=Tema.NAVY, labelsize=7)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color(Tema.AZUL_CLARO)
        self.ax_3d.tick_params(colors=Tema.NAVY, labelsize=6)
        try:
            for eje in (self.ax_3d.xaxis, self.ax_3d.yaxis, self.ax_3d.zaxis):
                eje.set_pane_color((0.94, 0.97, 1.0, 1.0))
        except Exception:
            pass

    # ------------------------------------------------------------------ carga, calibración y análisis
    def cargar_video(self):
        if self.analizando:
            return
        ruta = filedialog.askopenfilename(title="Seleccionar Video",
                                          filetypes=[("Archivos de Video", "*.mp4 *.avi *.mov *.mkv")])
        if not ruta:
            return
        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir el video.")
            return

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ret, primer_frame = cap.read()
        cap.release()

        if self.captura is not None:
            self.captura.release()
            self.captura = None

        self.reproduciendo = False
        self.es_camara = False
        self.ruta_video = ruta
        self.fps = fps
        self.total_frames = max(1, total)
        self.frame_size = (w, h)
        self.primer_frame_original = primer_frame
        self.pipeline = None
        self.video_listo = False
        self.barra_progreso["value"] = 0
        self.lbl_porcentaje.config(text="0% - Listo para calibrar")
        self._actualizar_estado_alerta(None)

        if ret:
            self.mostrar_frame_en_canvas(primer_frame)

        self.actualizar_graficas_hasta(0)
        self.lbl_estado.config(
            text=f"Video cargado ({w}x{h}, {fps:.1f} FPS). Calibra y luego presiona «Analizar»."
        )

    def iniciar_preanalisis(self):
        if self.es_camara:
            self.iniciar_reproduccion()
            return
        if not self.ruta_video or self.analizando:
            messagebox.showinfo("Analizar Video", "Primero carga un video.")
            return

        self.reproduciendo = False
        self.analizando = True
        self.video_listo = False
        self.barra_progreso["value"] = 0
        self.lbl_porcentaje.config(text="0% - Analizando fotogramas...")
        self.lbl_estado.config(text="Analizando video completo en segundo plano...")

        hilo = threading.Thread(target=self._worker_preanalisis, daemon=True)
        hilo.start()

    def _worker_preanalisis(self):
        cap = cv2.VideoCapture(self.ruta_video)
        w, h = self.frame_size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.ruta_video_procesado, fourcc, self.fps, (w, h))

        pipeline_local = Pipeline(self.cfg, self.fps, self.calibracion_metros)
        idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_render, _ = pipeline_local.process(frame)
            writer.write(frame_render)
            idx += 1

            if idx % 5 == 0 or idx == self.total_frames:
                pct = min(100, int((idx / self.total_frames) * 100))
                self.root.after(0, self._actualizar_barra_progreso, pct, idx)

        cap.release()
        writer.release()
        self.root.after(0, self._finalizar_preanalisis, pipeline_local)

    def _actualizar_barra_progreso(self, pct, idx):
        self.barra_progreso["value"] = pct
        self.lbl_porcentaje.config(text=f"{pct}% ({idx}/{self.total_frames} frames)")

    def _finalizar_preanalisis(self, pipeline_listo):
        self.pipeline = pipeline_listo
        self.analizando = False
        self.video_listo = True
        self.barra_progreso["value"] = 100
        self.lbl_porcentaje.config(text="100% - Análisis completado")
        self.lbl_estado.config(text="Análisis listo. Presiona ▶ para ver resultados y gráficas.")

        if self.captura is not None:
            self.captura.release()
        self.captura = cv2.VideoCapture(self.ruta_video_procesado)
        self.frame_actual_idx = 0
        ret, frame = self.captura.read()
        if ret:
            self.mostrar_frame_en_canvas(frame)
            self.captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.actualizar_graficas_hasta(0)

    def usar_camara(self):
        if self.analizando:
            return
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir la cámara web.")
            return
        if self.captura is not None:
            self.captura.release()
        self.reproduciendo = False
        self.es_camara = True
        self.ruta_video = None
        self.captura = cap
        self.fps = 30.0
        self.pipeline = Pipeline(self.cfg, self.fps, self.calibracion_metros)
        self.video_listo = True
        self.lbl_porcentaje.config(text="Modo Cámara en Vivo")
        self.lbl_estado.config(text="Cámara lista. Presiona ▶.")

    def _leer_velocidad_maxima(self):
        texto = self.entry_vel_max.get().strip()
        if not texto:
            return None
        valor = float(texto.replace(",", "."))
        if valor <= 0:
            raise ValueError
        return valor

    def aplicar_calibracion(self):
        if self.analizando:
            return
        try:
            valor = float(self.entry_calibracion.get().strip().replace(",", "."))
            if valor <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Calibración", "Ingresa un número mayor que cero (metros por píxel).")
            return

        try:
            vel_max = self._leer_velocidad_maxima()
        except ValueError:
            messagebox.showwarning("Velocidad máxima", "Ingresa una velocidad máxima mayor que cero (km/h) o deja el campo vacío.")
            return

        self.calibracion_metros = valor
        self.velocidad_max_kmh = vel_max
        self.video_listo = False
        self.pipeline = None
        if self.es_camara:
            self.pipeline = Pipeline(self.cfg, self.fps, self.calibracion_metros)
            self.video_listo = True

        texto_limite = f" | Vel. máx.: {vel_max:.1f} km/h" if vel_max is not None else ""
        self._actualizar_estado_alerta(None)
        self.actualizar_graficas_hasta(0)
        self.lbl_estado.config(
            text=f"Calibración: {valor:.6f} m/px{texto_limite}. Presiona «Analizar»."
        )

    def iniciar_calibracion_clics(self):
        if self.analizando or (not self.ruta_video and not self.es_camara):
            messagebox.showinfo("Calibración", "Primero carga un video.")
            return
        self.reproduciendo = False
        if self.primer_frame_original is not None and not self.es_camara:
            self.mostrar_frame_en_canvas(self.primer_frame_original)
        self.calibrando, self.puntos_calib = True, []
        self.lbl_estado.config(text="Haz clic en 2 puntos cuya distancia real conozcas.")

    def clic_lienzo(self, ev):
        if not self.calibrando:
            return
        esc, ox, oy = self.vista
        self.puntos_calib.append(((ev.x - ox) / esc, (ev.y - oy) / esc))
        self.canvas_video.create_oval(ev.x - 4, ev.y - 4, ev.x + 4, ev.y + 4, fill="red", outline="white")
        if len(self.puntos_calib) == 2:
            self.calibrando = False
            d_px = math.dist(*self.puntos_calib)
            real = simpledialog.askfloat("Calibración", "Distancia real entre los puntos (metros):", minvalue=0.001)
            if real and d_px > 0:
                self.entry_calibracion.delete(0, "end")
                self.entry_calibracion.insert(0, f"{real / d_px:.6f}")
                self.aplicar_calibracion()
            else:
                self.lbl_estado.config(text="Calibración cancelada.")

    def cambiar_sombras(self):
        self.cfg.detect_shadows = self.var_sombras.get()
        if not self.es_camara and self.ruta_video and not self.analizando:
            self.video_listo = False
            self.lbl_estado.config(text="Opción de sombras cambiada. Presiona «Analizar».")

    # ------------------------------------------------------------------ reproducción sincronizada
    def iniciar_reproduccion(self):
        if self.analizando:
            return
        if not self.es_camara and not self.video_listo:
            messagebox.showinfo("Analizar primero", "Primero presiona «Analizar» para procesar el video.")
            return
        if self.captura is None or self.reproduciendo:
            return
        if not self.es_camara and self.frame_actual_idx >= self.total_frames - 1:
            self.reiniciar_reproduccion()
            return
        self.reproduciendo = True
        self.lbl_estado.config(text="Reproduciendo video analizado + gráficas en tiempo real.")
        self.procesar_video_loop()

    def pausar_reproduccion(self):
        self.reproduciendo = False
        self.lbl_estado.config(text="Reproducción pausada.")

    def reiniciar_reproduccion(self):
        if self.analizando or self.es_camara or not self.video_listo or self.captura is None:
            return
        self.reproduciendo = False
        self.captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.frame_actual_idx = 0
        self._actualizar_estado_alerta(None)
        ret, frame = self.captura.read()
        if ret:
            self.mostrar_frame_en_canvas(frame)
            self.captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.actualizar_graficas_hasta(0)
        self.lbl_estado.config(text="Video reiniciado al inicio.")

    def procesar_video_loop(self):
        if not (self.reproduciendo and self.captura.isOpened()):
            return
        t0 = time.perf_counter()
        ret, frame = self.captura.read()

        if ret:
            if self.es_camara:
                procesado, _ = self.pipeline.process(frame)
                self.mostrar_frame_en_canvas(procesado)
                self.actualizar_datos_camara()
                if self.pipeline.k % 8 == 0:
                    self.actualizar_graficas_hasta(self.pipeline.k)
            else:
                self.mostrar_frame_en_canvas(frame)
                self.actualizar_datos_en_frame(self.frame_actual_idx)
                if self.frame_actual_idx % 4 == 0:
                    self.actualizar_graficas_hasta(self.frame_actual_idx)
                self.frame_actual_idx += 1

            espera = max(1, int(1000 / self.fps - (time.perf_counter() - t0) * 1000))
            self.root.after(espera, self.procesar_video_loop)
        else:
            self.reproduciendo = False
            if not self.es_camara:
                self.actualizar_graficas_hasta(self.total_frames)
            self.lbl_estado.config(text="Fin de reproducción. Usa ↻ para repetir al instante.")

    # ------------------------------------------------------------------ alerta y datos en tiempo real
    def _velocidad_en_kmh(self, vel_vector, unit: str):
        if vel_vector is None:
            return None
        mag = math.hypot(*vel_vector)
        return mag * 3.6 if unit == "m" else mag

    def _actualizar_estado_alerta(self, infractores):
        if self.velocidad_max_kmh is None:
            self.lbl_alerta_velocidad.config(
                text="Límite de velocidad: Sin configurar",
                bg=Tema.AZUL_PALIDO, fg=Tema.NAVY
            )
            return

        unidad_vel = "km/h" if self.calibracion_metros != 1.0 else "px/s"
        if not infractores:
            self.lbl_alerta_velocidad.config(
                text=f"Límite: {self.velocidad_max_kmh:.1f} {unidad_vel} — Sin excesos",
                bg=Tema.VERDE_PALIDO, fg=Tema.VERDE_OSCURO
            )
            return

        resumen = ", ".join(f"Auto #{tid} ({vel:.1f} {unidad_vel})" for tid, vel in infractores)
        self.lbl_alerta_velocidad.config(
            text=f"¡EXCESO DE VELOCIDAD! Máx {self.velocidad_max_kmh:.1f} {unidad_vel} -> {resumen}",
            bg=Tema.ALERTA_PALIDO, fg=Tema.ALERTA
        )
        if self.reproduciendo:
            self.lbl_estado.config(text=f"Alerta: {resumen} superó {self.velocidad_max_kmh:.1f} {unidad_vel}.")

    def _evaluar_excesos_en_frame(self, k_frame: int):
        if self.pipeline is None or self.velocidad_max_kmh is None:
            self._actualizar_estado_alerta(None)
            return

        u = self.pipeline.unit
        infractores = []
        for tr in self.pipeline.valid_tracks():
            indices = [i for i, fk in enumerate(tr.frames) if fk <= k_frame and tr.v[i] is not None]
            if not indices:
                continue
            max_vel = max(self._velocidad_en_kmh(tr.v[i], u) for i in indices)
            if max_vel is not None and max_vel > self.velocidad_max_kmh:
                infractores.append((tr.tid, max_vel))

        self._actualizar_estado_alerta(infractores)

    def _evaluar_excesos_camara(self):
        if self.pipeline is None or self.velocidad_max_kmh is None:
            self._actualizar_estado_alerta(None)
            return

        u = self.pipeline.unit
        infractores = []
        for tr in self.pipeline.valid_tracks():
            if tr.v and tr.v[-1] is not None:
                vel_actual = self._velocidad_en_kmh(tr.v[-1], u)
                if vel_actual is not None and vel_actual > self.velocidad_max_kmh:
                    infractores.append((tr.tid, vel_actual))

        self._actualizar_estado_alerta(infractores)

    def actualizar_datos_en_frame(self, k_frame: int):
        if self.pipeline is None:
            return
        self._evaluar_excesos_en_frame(k_frame)
        u = self.pipeline.unit
        tr = self.pipeline.track_en_frame(k_frame)
        if tr is None:
            return
        idx = min(range(len(tr.frames)), key=lambda i: abs(tr.frames[i] - k_frame))
        self.lbl_vehiculo.config(text=f"Vehículo: Auto #{tr.tid}")
        x, y = tr.r[idx]
        self.lbl_posicion.config(text=f"Posición (x, y): ({x:.2f}, {y:.2f}) {u}")
        v, a = tr.v[idx], tr.a[idx]
        if v:
            kmh = f" ({math.hypot(*v) * 3.6:.1f} km/h)" if u == "m" else ""
            self.lbl_velocidad.config(text=f"Velocidad: {math.hypot(*v):.2f} {u}/s{kmh}")
        if a:
            self.lbl_aceleracion.config(text=f"Aceleración: {math.hypot(*a):.2f} {u}/s²")

    def actualizar_datos_camara(self):
        if self.pipeline is None:
            return
        self._evaluar_excesos_camara()
        u, tr = self.pipeline.unit, self.pipeline.main_track()
        if tr is None:
            return
        self.lbl_vehiculo.config(text=f"Vehículo: Auto #{tr.tid}")
        x, y = tr.r[-1]
        self.lbl_posicion.config(text=f"Posición (x, y): ({x:.2f}, {y:.2f}) {u}")
        v, a = tr.v[-1], tr.a[-1]
        if v:
            kmh = f" ({math.hypot(*v) * 3.6:.1f} km/h)" if u == "m" else ""
            self.lbl_velocidad.config(text=f"Velocidad: {math.hypot(*v):.2f} {u}/s{kmh}")
        if a:
            self.lbl_aceleracion.config(text=f"Aceleración: {math.hypot(*a):.2f} {u}/s²")

    def actualizar_graficas_hasta(self, k_limite: int):
        self.ultimo_k_graficas = k_limite
        for ax in (self.ax_vel, self.ax_acc, self.ax_3d):
            ax.clear()

        if self.pipeline is not None:
            tracks_limpios = self.pipeline.valid_tracks()
            hay_datos = False
            for n_serie, tr in enumerate(tracks_limpios):
                color = Tema.SERIES[n_serie % len(Tema.SERIES)]
                indices = [i for i, fk in enumerate(tr.frames) if fk <= k_limite]
                if not indices:
                    continue
                hay_datos = True
                tv = [(tr.t[i], math.hypot(*tr.v[i])) for i in indices if tr.v[i] is not None]
                ta = [(tr.t[i], math.hypot(*tr.a[i])) for i in indices if tr.a[i] is not None]
                lbl = f"Auto #{tr.tid}"

                if tv:
                    self.ax_vel.plot(*zip(*tv), label=lbl, color=color, linewidth=1.8)
                if ta:
                    self.ax_acc.plot(*zip(*ta), label=lbl, color=color, linewidth=1.8)

                pts_r = np.array([tr.r[i] for i in indices])
                pts_t = [tr.t[i] for i in indices]
                self.ax_3d.plot(pts_r[:, 0], pts_r[:, 1], pts_t, color=color, linewidth=1.8)

            if hay_datos:
                self.ax_vel.legend(fontsize=7, loc="upper right", frameon=True,
                                   facecolor="white", edgecolor=Tema.AZUL_CLARO)

        t_max = max(1.0, self.total_frames / self.fps) if not self.es_camara and self.total_frames > 0 else None
        if t_max:
            self.ax_vel.set_xlim(0, t_max)
            self.ax_acc.set_xlim(0, t_max)
            self.ax_3d.set_zlim(0, t_max)

        self.titular_graficas()
        self.ax_3d.invert_yaxis()
        self.canvas_graficas.draw_idle()
        self.actualizar_grafica_3d_ampliada(k_limite)

    def exportar_csv(self):
        if self.pipeline is None or self.analizando:
            messagebox.showinfo("Exportar", "Primero analiza el video antes de exportar.")
            return
        if self.calibracion_metros == 1.0:
            messagebox.showwarning(
                "Sin calibrar",
                "Aún no has calibrado el video (m/px = 1.0). Los valores se exportarán en píxeles hasta que establezcas la calibración."
            )
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if ruta:
            self.pipeline.export_csv(ruta)
            self.lbl_estado.config(text=f"CSV guardado: {ruta}")

    def mostrar_frame_en_canvas(self, frame_cv2):
        cw, ch = self.canvas_video.winfo_width(), self.canvas_video.winfo_height()
        fh, fw = frame_cv2.shape[:2]
        if cw > 10 and ch > 10:
            esc = min(cw / fw, ch / fh)
            dw, dh = int(fw * esc), int(fh * esc)
            resized = cv2.resize(frame_cv2, (dw, dh), interpolation=cv2.INTER_LINEAR)
        else:
            esc, dw, dh = 1.0, fw, fh
            resized = frame_cv2

        img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        self.vista = (esc, cw // 2 - dw / 2, ch // 2 - dh / 2)
        self.img_tk = ImageTk.PhotoImage(image=img)
        self.canvas_video.delete("all")
        self.canvas_video.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self.img_tk)


def main():
    if tk is None:
        raise SystemExit("Faltan dependencias: pip install opencv-python numpy matplotlib pillow")
    root = tk.Tk()
    AplicacionCinematica(root)
    root.mainloop()


if __name__ == "__main__":
    main()