"""
Orbit Wars: аппроксимация пространства состояний.

Содержит:
- PlanetRaw, FleetRaw, GlobalRaw — сырые сущности
- Normalizer — нормировка признаков
- feature builders (planet / fleet / global)
- mask builder
- Observation — тензорный контракт для сети
- build_observation(state, norm) — сборщик
- EntityEncoder — entity transformer (permutation-invariant)

State — duck-typed, ожидаются атрибуты:
    planets: list[PlanetRaw]
    fleets:  list[FleetRaw]
    t, T_max, map_w, map_h: float
    num_owners: int
"""

from dataclasses import dataclass, replace
from typing import Optional
import math

import numpy as np
import torch
import torch.nn as nn

# ============================================================
# Constants
# ============================================================

F_P = 19           # planet features +dist_to_sun, +blocked_from_me, +blocked_from_enemy
F_F = 10             # fleet features +dist_to_sun
F_G = 9              # global features
MAX_PLAYERS = 4.0
MAX_PLANETS = 64     # target embedding uses this
NO_TARGET = MAX_PLANETS


# ============================================================
# Raw dataclasses
# ============================================================

@dataclass
class PlanetRaw:
    id: int
    x: float
    y: float
    radius: float
    production: float
    owner: int
    ships: float
    is_rotating: bool
    orbit_cx: float
    orbit_cy: float
    orbit_radius: float
    angular_velocity: float
    orbit_phase: float
    last_ships: Optional[float] = None


@dataclass
class FleetRaw:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    owner: int
    ships: float
    target_planet_id: int
    eta: float


@dataclass
class GlobalRaw:
    t: float
    T_max: float
    map_w: float
    map_h: float
    num_owners: int
    my_total_ships: float
    enemy_total_ships: float
    my_num_planets: float
    enemy_num_planets: float
    my_production: float
    enemy_production: float


# ============================================================
# Normalizer
# ============================================================

class Normalizer:
    def __init__(self, map_w, map_h, T_max, T_spawn,
                 max_prod, max_ships, max_speed, max_orbit,
                 sun_x=None, sun_y=None, sun_radius=10.0):
        self.cx = map_w / 2.0
        self.cy = map_h / 2.0
        self.diag = math.hypot(map_w, map_h)
        self.half_diag = max(self.diag / 2.0, 1e-6)
        self.T_max = max(float(T_max), 1e-6)
        self.T_spawn = max(float(T_spawn), 1e-6)
        self.log_max_prod = max(math.log1p(max(max_prod, 0.0)), 1e-6)
        self.log_max_ships = max(math.log1p(max(max_ships, 0.0)), 1e-6)
        self.max_speed = max(float(max_speed), 1e-6)
        self.max_orbit = max(float(max_orbit), 1e-6)

        # --- солнце ---
        self.sun_x = float(sun_x) if sun_x is not None else self.cx
        self.sun_y = float(sun_y) if sun_y is not None else self.cy
        self.sun_radius = float(sun_radius)
        self.sun_radius_norm = self.sun_radius / self.half_diag

    # ... существующие xy, ships, prod, radius, dist, time без изменений ...

    # ---- базовые нормировки ----

    def xy(self, x, y):
        return (x - self.cx) / self.half_diag, (y - self.cy) / self.half_diag

    def ships(self, n):
        return math.log1p(max(n, 0.0)) / self.log_max_ships

    def prod(self, p):
        return math.log1p(max(p, 0.0)) / self.log_max_prod

    def radius(self, r):
        return max(r, 0.0) / self.half_diag

    def dist(self, dx, dy):
        return math.hypot(dx, dy) / max(self.diag, 1e-6)

    def time(self, t):
        return t / self.T_max
    
    # --- геометрия солнца ---

    def dist_to_sun(self, x, y):
        return math.hypot(x - self.sun_x, y - self.sun_y)

    def dist_to_sun_norm(self, x, y):
        """Расстояние до центра солнца, нормированное на диагональ карты."""
        return self.dist_to_sun(x, y) / max(self.diag, 1e-6)

    def path_crosses_sun(self, x1, y1, x2, y2, margin=0.0):
        """
        True если отрезок (x1,y1)-(x2,y2) пересекает диск солнца
        радиуса (sun_radius + margin). Все координаты — в пикселях карты.
        """
        R = self.sun_radius + margin
        cx, cy = self.sun_x, self.sun_y
        dx = x2 - x1
        dy = y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-12:
            # вырожденный отрезок — проверяем точку
            return (x1 - cx) ** 2 + (y1 - cy) ** 2 < R * R
        # ближайшая точка на отрезке
        t = ((cx - x1) * dx + (cy - y1) * dy) / len2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        px = x1 + t * dx
        py = y1 + t * dy
        return (px - cx) ** 2 + (py - cy) ** 2 < R * R

    def paths_cross_sun_vec(self, x1, y1, x2, y2, margin=0.0):
        """
        Векторизованная версия path_crosses_sun.
        x1, y1, x2, y2 — torch-тензоры одинаковой формы.
        Возвращает bool-тензор той же формы.
        """
        import torch
        R = self.sun_radius + margin
        cx, cy = self.sun_x, self.sun_y
        dx = x2 - x1
        dy = y2 - y1
        len2 = dx * dx + dy * dy
        len2_safe = torch.clamp(len2, min=1e-12)
        t = ((cx - x1) * dx + (cy - y1) * dy) / len2_safe
        t = t.clamp(0.0, 1.0)
        px = x1 + t * dx
        py = y1 + t * dy
        dist2 = (px - cx) ** 2 + (py - cy) ** 2
        return dist2 < R * R


# ============================================================
# Feature builders
# ============================================================

def planet_features(p: PlanetRaw, norm: Normalizer,
                    my_cx, my_cy, enemy_cx, enemy_cy,
                    threat_in, reinforce_in,
                    blocked_from_me = False, blocked_from_enemy = False) -> np.ndarray:
    x, y = norm.xy(p.x, p.y)
    dxm, dym = p.x - my_cx, p.y - my_cy
    dxe, dye = p.x - enemy_cx, p.y - enemy_cy

    if p.last_ships is None:
        delta = 0.0
    else:
        denom = max(1.0, p.production * 10.0)
        delta = math.tanh((p.ships - p.last_ships) / denom)

    phase = p.orbit_phase if p.is_rotating else 0.0
    ang = p.angular_velocity if p.is_rotating else 0.0
    orb = p.orbit_radius if p.is_rotating else 0.0

    return np.array([
        x, y,                                    # 0, 1
        norm.radius(p.radius),                   # 2
        norm.prod(p.production),                 # 3
        norm.ships(p.ships),                     # 4
        float(p.is_rotating),                    # 5
        math.tanh(ang),                          # 6
        norm.radius(orb),                        # 7
        math.sin(phase), math.cos(phase),        # 8, 9
        0.0,                                     # 10: TODO time_to_next_spawn
        delta,                                   # 11
        norm.dist(dxm, dym),                     # 12
        norm.dist(dxe, dye),                     # 13
        norm.ships(threat_in),                   # 14
        norm.ships(reinforce_in),                # 15
        norm.dist_to_sun_norm(p.x, p.y),         # 16: dist to sun
        float(blocked_from_me),                  # 17: sun on path my-centroid→p
        float(blocked_from_enemy),               # 18: sun on path enemy-centroid→p
    ], dtype=np.float32)


def fleet_aggregates(fleets, planet_by_id, my_owner=1):
    threat = {pid: 0.0 for pid in planet_by_id}
    reinforce = {pid: 0.0 for pid in planet_by_id}
    for f in fleets:
        pid = f.target_planet_id
        if pid not in threat:
            continue
        if f.owner == my_owner:
            reinforce[pid] += f.ships
        else:
            threat[pid] += f.ships
    return threat, reinforce


def fleet_features(f: FleetRaw, target: Optional[PlanetRaw],
                   norm: Normalizer, my_owner=1) -> np.ndarray:
    x, y = norm.xy(f.x, f.y)
    vx = f.vx / norm.max_speed
    vy = f.vy / norm.max_speed
    if target is None:
        tdx, tdy = 0.0, 0.0
    else:
        tdx, tdy = target.x - f.x, target.y - f.y
    return np.array([
        x, y,                                       # 0, 1
        vx, vy,                                     # 2, 3
        norm.ships(f.ships),                        # 4
        f.eta / norm.T_max,                         # 5
        float(f.owner == my_owner),                 # 6
        math.copysign(1.0, tdx) * norm.dist(abs(tdx), 0.0),  # 7
        math.copysign(1.0, tdy) * norm.dist(abs(tdy), 0.0),  # 8
        norm.dist_to_sun_norm(f.x, f.y),            # 9: dist to sun
    ], dtype=np.float32)


def global_features(g: GlobalRaw, norm: Normalizer) -> np.ndarray:
    return np.array([
        g.t / norm.T_max,                                        # 0
        norm.ships(g.my_total_ships),                            # 1
        norm.ships(g.enemy_total_ships),                         # 2
        g.my_num_planets / max(g.num_owners, 1),                 # 3
        g.enemy_num_planets / max(g.num_owners, 1),              # 4
        norm.prod(g.my_production),                              # 5
        norm.prod(g.enemy_production),                           # 6
        (g.my_num_planets - g.enemy_num_planets)
        / max(g.my_num_planets + g.enemy_num_planets, 1.0),      # 7
        float(g.num_owners) / MAX_PLAYERS,                       # 8
    ], dtype=np.float32)


# ============================================================
# Masks
# ============================================================
def build_sun_pair_mask(planets, norm: Normalizer) -> torch.Tensor:
    """
    Возвращает [N_p, N_p] bool.
    sun_blocked[i, j] = True  =>  путь от планеты i к планете j пересекает солнце.
    i — источник (строка), j — цель (столбец).

    Используются текущие позиции планет. Для вращающихся целей это приближение:
    цель движется во время полёта, и точная точка перехвата отличается от текущей.
    Но радиус солнца мал по сравнению с орбитой, поэтому ошибка невелика.
    Точную проверку (с предсказанием позиции цели) можно добавить позже.
    """
    N = len(planets)
    if N == 0:
        return torch.zeros((0, 0), dtype=torch.bool)
    xs = torch.tensor([p.x for p in planets], dtype=torch.float32)
    ys = torch.tensor([p.y for p in planets], dtype=torch.float32)
    x1 = xs.unsqueeze(1).expand(N, N).contiguous()
    y1 = ys.unsqueeze(1).expand(N, N).contiguous()
    x2 = xs.unsqueeze(0).expand(N, N).contiguous()
    y2 = ys.unsqueeze(0).expand(N, N).contiguous()
    return norm.paths_cross_sun_vec(x1, y1, x2, y2)

def build_masks(planets, fleets, my_owner=1):
    planet_mask = np.array([True] * len(planets), dtype=bool)
    fleet_mask = np.array([True] * len(fleets), dtype=bool)
    owner_is_me = np.array([p.owner == my_owner for p in planets], dtype=bool)
    owner_is_enemy = np.array(
        [p.owner != my_owner and p.owner != 0 for p in planets], dtype=bool)
    owner_is_neutral = np.array([p.owner == 0 for p in planets], dtype=bool)
    ships_positive = np.array([p.ships > 0 for p in planets], dtype=bool)
    can_act = owner_is_me & ships_positive
    target_ok = owner_is_enemy | owner_is_neutral | owner_is_me
    return dict(
        planet_mask=planet_mask,
        fleet_mask=fleet_mask,
        owner_is_me=owner_is_me,
        owner_is_enemy=owner_is_enemy,
        owner_is_neutral=owner_is_neutral,
        can_act=can_act,
        target_ok=target_ok,
    )


def build_global(state, my_owner=1) -> GlobalRaw:
    planets = state.planets
    mine = [p for p in planets if p.owner == my_owner]
    enemy = [p for p in planets if p.owner not in (0, my_owner)]
    return GlobalRaw(
        t=float(state.t),
        T_max=float(state.T_max),
        map_w=float(state.map_w),
        map_h=float(state.map_h),
        num_owners=int(state.num_owners),
        my_total_ships=float(sum(p.ships for p in mine)),
        enemy_total_ships=float(sum(p.ships for p in enemy)),
        my_num_planets=float(len(mine)),
        enemy_num_planets=float(len(enemy)),
        my_production=float(sum(p.production for p in mine)),
        enemy_production=float(sum(p.production for p in enemy)),
    )


# ============================================================
# Observation
# ============================================================

@dataclass
class Observation:
    planet_feats: torch.Tensor        # [N_p, F_P]
    planet_owner: torch.Tensor        # [N_p]
    fleet_feats: torch.Tensor         # [N_f, F_F]
    fleet_owner: torch.Tensor         # [N_f]
    fleet_target: torch.Tensor        # [N_f]
    global_feats: torch.Tensor        # [F_G]

    planet_mask: torch.Tensor         # [N_p]
    fleet_mask: torch.Tensor          # [N_f]
    owner_is_me: torch.Tensor         # [N_p]
    owner_is_enemy: torch.Tensor      # [N_p]
    owner_is_neutral: torch.Tensor    # [N_p]
    target_ok: torch.Tensor           # [N_p]
    can_act: torch.Tensor             # [N_p]

    sun_blocked_pair: torch.Tensor    # [N_p, N_p] bool


# ============================================================
# Helpers
# ============================================================

def _centroid(planets, fallback=(0.0, 0.0)):
    if not planets:
        return fallback
    xs = np.array([p.x for p in planets], dtype=np.float64)
    ys = np.array([p.y for p in planets], dtype=np.float64)
    return float(xs.mean()), float(ys.mean())


def pid_index(planet_id, planets) -> int:
    """Индекс планеты в списке по её id, или -1."""
    for i, p in enumerate(planets):
        if p.id == planet_id:
            return i
    return -1


def build_pid_lookup(planets) -> dict:
    return {p.id: i for i, p in enumerate(planets)}


def _by_id_or_none(planets, pid):
    for p in planets:
        if p.id == pid:
            return p
    return None


# ============================================================
# Build observation
# ============================================================

def build_observation(state, norm: Normalizer, my_owner: int = 1) -> Observation:
    planets = state.planets
    fleets = state.fleets
    g = build_global(state, my_owner)

    planet_by_id = {p.id: p for p in planets}
    threat, reinforce = fleet_aggregates(fleets, planet_by_id, my_owner)

    mine = [p for p in planets if p.owner == my_owner]
    enemy = [p for p in planets if p.owner not in (0, my_owner)]
    my_cx, my_cy = _centroid(mine, fallback=(norm.cx, norm.cy))
    enemy_cx, enemy_cy = _centroid(enemy, fallback=(norm.cx, norm.cy))

    # --- солнце: за один проход по планетам ---
    blocked_me = []
    blocked_enemy = []
    for p in planets:
        blocked_me.append(norm.path_crosses_sun(my_cx, my_cy, p.x, p.y))
        blocked_enemy.append(norm.path_crosses_sun(enemy_cx, enemy_cy, p.x, p.y))

    planet_feats = (
        np.stack([
            planet_features(p, norm, my_cx, my_cy, enemy_cx, enemy_cy,
                            threat[p.id], reinforce[p.id],
                            blocked_me[i], blocked_enemy[i])
            for i, p in enumerate(planets)
        ])
        if planets else np.zeros((0, F_P), dtype=np.float32)
    )

    fleet_feats = (
        np.stack([
            fleet_features(f, _by_id_or_none(planets, f.target_planet_id),
                           norm, my_owner)
            for f in fleets
        ])
        if fleets else np.zeros((0, F_F), dtype=np.float32)
    )

    gf = global_features(g, norm)
    masks = build_masks(planets, fleets, my_owner)
    sun_blocked_pair = build_sun_pair_mask(planets, norm)   # ← новое

    pid_lookup = build_pid_lookup(planets)
    fleet_target = (
        torch.tensor(
            [pid_lookup.get(f.target_planet_id, NO_TARGET) for f in fleets],
            dtype=torch.long,
        ) if fleets else torch.zeros(0, dtype=torch.long)
    )
    planet_owner = (
        torch.tensor([p.owner for p in planets], dtype=torch.long)
        if planets else torch.zeros(0, dtype=torch.long)
    )
    fleet_owner = (
        torch.tensor([f.owner for f in fleets], dtype=torch.long)
        if fleets else torch.zeros(0, dtype=torch.long)
    )

    return Observation(
        planet_feats=torch.from_numpy(planet_feats),
        planet_owner=planet_owner,
        fleet_feats=torch.from_numpy(fleet_feats),
        fleet_owner=fleet_owner,
        fleet_target=fleet_target,
        global_feats=torch.from_numpy(gf),
        **{k: torch.from_numpy(v) for k, v in masks.items()},
        sun_blocked_pair=sun_blocked_pair,
    )


# ============================================================
# Dummies / clone (для тестов и отладки)
# ============================================================

def make_dummy_obs(N_planets=10, N_fleets=5,
                   F_p=F_P, F_f=F_F, F_g=F_G, n_owners=3):
    planet_feats = torch.randn(N_planets, F_p)
    planet_owner = (torch.randint(0, n_owners + 1, (N_planets,))
                    if N_planets > 0 else torch.zeros(0, dtype=torch.long))
    fleet_feats = (torch.randn(N_fleets, F_f)
                   if N_fleets > 0 else torch.zeros(0, F_f))
    fleet_owner = (torch.randint(0, n_owners + 1, (N_fleets,))
                   if N_fleets > 0 else torch.zeros(0, dtype=torch.long))
    fleet_target = (torch.randint(0, MAX_PLANETS, (N_fleets,))
                    if N_fleets > 0 else torch.zeros(0, dtype=torch.long))
    global_feats = torch.randn(F_g)

    planet_mask = torch.ones(N_planets, dtype=torch.bool)
    fleet_mask = (torch.ones(N_fleets, dtype=torch.bool)
                  if N_fleets > 0 else torch.zeros(0, dtype=torch.bool))
    owner_is_me = planet_owner == 1
    owner_is_enemy = (planet_owner != 1) & (planet_owner != 0)
    owner_is_neutral = planet_owner == 0
    can_act = owner_is_me & (torch.rand(N_planets) > 0.3)
    target_ok = owner_is_enemy | owner_is_neutral | owner_is_me

    sun_blocked_pair = torch.zeros(N_planets, N_planets, dtype=torch.bool)

    return Observation(
        planet_feats=planet_feats, planet_owner=planet_owner,
        fleet_feats=fleet_feats, fleet_owner=fleet_owner,
        fleet_target=fleet_target, global_feats=global_feats,
        planet_mask=planet_mask, fleet_mask=fleet_mask,
        owner_is_me=owner_is_me, owner_is_enemy=owner_is_enemy,
        owner_is_neutral=owner_is_neutral, target_ok=target_ok,
        can_act=can_act,
        sun_blocked_pair=sun_blocked_pair,
    )


def clone_obs(obs: Observation) -> Observation:
    return replace(
        obs,
        planet_feats=obs.planet_feats.clone(),
        planet_owner=obs.planet_owner.clone(),
        fleet_feats=obs.fleet_feats.clone(),
        fleet_owner=obs.fleet_owner.clone(),
        fleet_target=obs.fleet_target.clone(),
        global_feats=obs.global_feats.clone(),
        planet_mask=obs.planet_mask.clone(),
        fleet_mask=obs.fleet_mask.clone(),
        owner_is_me=obs.owner_is_me.clone(),
        owner_is_enemy=obs.owner_is_enemy.clone(),
        owner_is_neutral=obs.owner_is_neutral.clone(),
        target_ok=obs.target_ok.clone(),
        can_act=obs.can_act.clone(),
        sun_blocked_pair=obs.sun_blocked_pair.clone(),
    )


# ============================================================
# Entity encoder
# ============================================================

class TypeEmbed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.e = nn.Parameter(torch.randn(3, d) * 0.02)  # 0=planet, 1=fleet, 2=cls

    def forward(self, h, t: int):
        return h + self.e[t]


class EntityEncoder(nn.Module):
    """
    Permutation-invariant энкодер сущностей.

    Вход: Observation (batch=1, разные N_p, N_f).
    Выход: (h_planets [N_p, d], h_fleets [N_f, d], h_cls [d]).
    """

    def __init__(self, F_p=F_P, F_f=F_F, F_g=F_G,
                 n_owners=4, max_planets=MAX_PLANETS,
                 d=128, n_heads=4, n_layers=3, d_owner=8):
        super().__init__()
        self.owner_emb = nn.Embedding(n_owners + 1, d_owner)
        self.target_emb = nn.Embedding(max_planets + 1, d_owner)

        self.proj_p = nn.Sequential(
            nn.Linear(F_p + d_owner, d), nn.LayerNorm(d), nn.GELU())
        self.proj_f = nn.Sequential(
            nn.Linear(F_f + 2 * d_owner, d), nn.LayerNorm(d), nn.GELU())
        self.proj_g = nn.Sequential(
            nn.Linear(F_g, d), nn.LayerNorm(d), nn.GELU())

        self.type_emb = TypeEmbed(d)

        layer = nn.TransformerEncoderLayer(
            d, n_heads, 4 * d, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, obs: Observation):
        device = obs.global_feats.device

        hp = self.proj_p(torch.cat(
            [obs.planet_feats, self.owner_emb(obs.planet_owner)], dim=-1))
        hf = self.proj_f(torch.cat(
            [obs.fleet_feats,
             self.owner_emb(obs.fleet_owner),
             self.target_emb(obs.fleet_target)], dim=-1))
        hg = self.proj_g(obs.global_feats.unsqueeze(0))  # [1, d]

        Np, Nf = hp.shape[0], hf.shape[0]

        hp = self.type_emb(hp, 0)
        hf = self.type_emb(hf, 1)
        hg = self.type_emb(hg, 2)

        tokens = torch.cat([hg, hp, hf], dim=0).unsqueeze(0)  # [1, 1+Np+Nf, d]
        pad_mask = torch.cat([
            torch.zeros(1, dtype=torch.bool, device=device),
            ~obs.planet_mask.to(device),
            ~obs.fleet_mask.to(device),
        ]).unsqueeze(0)  # [1, 1+Np+Nf]

        h = self.transformer(
            tokens, src_key_padding_mask=pad_mask).squeeze(0)

        h_cls = h[0]
        h_planets = h[1:1 + Np]
        h_fleets = h[1 + Np:1 + Np + Nf]
        return h_planets, h_fleets, h_cls