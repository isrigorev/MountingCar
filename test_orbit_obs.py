import math

import numpy as np
import pytest
import torch

from orbit_obs import (
    PlanetRaw, FleetRaw, GlobalRaw, Normalizer,
    F_P, F_F, F_G, MAX_PLANETS, NO_TARGET,
    planet_features, fleet_features, fleet_aggregates, global_features,
    build_masks, build_sun_pair_mask, build_global, build_observation,   # ← добавить
    Observation, _centroid, pid_index, build_pid_lookup, _by_id_or_none,
    make_dummy_obs, clone_obs,
    EntityEncoder,
)


# ---------- helpers ----------

def make_planet(pid=0, x=500, y=500, radius=20, production=10,
                owner=1, ships=100, rotating=False, phase=0.0,
                ang_vel=0.0, orb_r=0.0, last_ships=None):
    return PlanetRaw(
        id=pid, x=x, y=y, radius=radius, production=production,
        owner=owner, ships=ships, is_rotating=rotating,
        orbit_cx=500, orbit_cy=500, orbit_radius=orb_r,
        angular_velocity=ang_vel, orbit_phase=phase,
        last_ships=last_ships,
    )


def make_fleet(fid=0, x=400, y=500, vx=10.0, vy=0.0,
               owner=1, ships=50, target_id=0, eta=10.0):
    return FleetRaw(id=fid, x=x, y=y, vx=vx, vy=vy, owner=owner,
                    ships=ships, target_planet_id=target_id, eta=eta)


class FakeState:
    def __init__(self, planets, fleets, t=0.0, T_max=1000.0,
                 map_w=1000.0, map_h=1000.0, num_owners=2):
        self.planets = planets
        self.fleets = fleets
        self.t = t
        self.T_max = T_max
        self.map_w = map_w
        self.map_h = map_h
        self.num_owners = num_owners


@pytest.fixture
def norm():
    return Normalizer(
        map_w=1000, map_h=1000, T_max=1000,
        T_spawn=10, max_prod=50, max_ships=1000,
        max_speed=50, max_orbit=300,
    )


# ============================================================
# Normalizer
# ============================================================

class TestNormalizer:

    def test_xy_center(self, norm):
        x, y = norm.xy(norm.cx, norm.cy)
        assert abs(x) < 1e-6
        assert abs(y) < 1e-6

    def test_xy_corner(self, norm):
        x, y = norm.xy(0.0, 0.0)
        # half_diag = 1000*sqrt(2)/2 ≈ 707.1, (0-500)/707.1 ≈ -0.707
        assert -0.72 < x < -0.70
        assert -0.72 < y < -0.70

    def test_xy_symmetry(self, norm):
        x1, y1 = norm.xy(0.0, 0.0)
        x2, y2 = norm.xy(1000.0, 1000.0)
        assert abs(x1 + x2) < 1e-6
        assert abs(y1 + y2) < 1e-6

    def test_ships_zero(self, norm):
        assert norm.ships(0) == 0.0

    def test_ships_max(self, norm):
        assert abs(norm.ships(1000) - 1.0) < 1e-6

    def test_ships_negative_clipped(self, norm):
        assert norm.ships(-10) == 0.0

    def test_ships_monotone(self, norm):
        assert norm.ships(10) < norm.ships(100) < norm.ships(1000)

    def test_prod_zero(self, norm):
        assert norm.prod(0) == 0.0

    def test_prod_max(self, norm):
        assert abs(norm.prod(50) - 1.0) < 1e-6

    def test_prod_monotone(self, norm):
        assert norm.prod(5) < norm.prod(25) < norm.prod(50)

    def test_radius(self, norm):
        r = norm.radius(norm.half_diag)
        assert abs(r - 1.0) < 1e-6

    def test_dist_zero(self, norm):
        assert norm.dist(0.0, 0.0) == 0.0

    def test_dist_diag(self, norm):
        assert abs(norm.dist(norm.diag, 0.0) - 1.0) < 1e-6

    def test_time(self, norm):
        assert norm.time(0) == 0.0
        assert abs(norm.time(1000) - 1.0) < 1e-6

    def test_zero_max_prod_guarded(self):
        n = Normalizer(map_w=100, map_h=100, T_max=100, T_spawn=1,
                       max_prod=0, max_ships=0, max_speed=1, max_orbit=1)
        # не должно падать
        assert math.isfinite(n.prod(0))
        assert math.isfinite(n.ships(0))


# ============================================================
# planet_features
# ============================================================

class TestPlanetFeatures:

    def test_shape(self, norm):
        p = make_planet()
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        assert f.shape == (F_P,)
        assert f.dtype == np.float32

    def test_no_nan(self, norm):
        p = make_planet()
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        assert not np.isnan(f).any()

    def test_non_rotating_defaults(self, norm):
        p = make_planet(rotating=False)
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        assert f[5] == 0.0                  # is_rotating
        assert f[6] == 0.0                  # ang (tanh(0))
        assert f[7] == 0.0                  # orb
        assert f[8] == 0.0                  # sin(0)
        assert abs(f[9] - 1.0) < 1e-6       # cos(0)

    def test_rotating_uses_phase(self, norm):
        p = make_planet(rotating=True, phase=math.pi / 2,
                        ang_vel=0.5, orb_r=100)
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        assert abs(f[8] - 1.0) < 1e-6       # sin(π/2)
        assert abs(f[9] - 0.0) < 1e-6       # cos(π/2)
        assert abs(f[6] - math.tanh(0.5)) < 1e-6
        assert abs(f[7] - norm.radius(100)) < 1e-6

    def test_delta_computed(self, norm):
        p = make_planet(ships=100, production=10, last_ships=90)
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        expected = math.tanh((100 - 90) / max(1.0, 10 * 10))
        assert abs(f[11] - expected) < 1e-6

    def test_delta_none(self, norm):
        p = make_planet(last_ships=None)
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0)
        assert f[11] == 0.0

    def test_threat_and_reinforce(self, norm):
        p = make_planet()
        f = planet_features(p, norm, 0, 0, 0, 0, 500.0, 200.0)
        assert abs(f[14] - norm.ships(500)) < 1e-6
        assert abs(f[15] - norm.ships(200)) < 1e-6

    def test_centroid_distances(self, norm):
        p = make_planet(x=500, y=500)
        f = planet_features(p, norm, 400, 500, 600, 500, 0, 0)
        # dist to (400,500) = 100, to (600,500) = 100
        assert abs(f[12] - norm.dist(100, 0)) < 1e-6
        assert abs(f[13] - norm.dist(-100, 0)) < 1e-6


# ============================================================
# fleet_features
# ============================================================

class TestFleetFeatures:

    def test_shape(self, norm):
        f = fleet_features(make_fleet(), make_planet(), norm)
        assert f.shape == (F_F,)
        assert f.dtype == np.float32

    def test_no_nan(self, norm):
        f = fleet_features(make_fleet(), make_planet(), norm)
        assert not np.isnan(f).any()

    def test_none_target(self, norm):
        f = fleet_features(make_fleet(), None, norm)
        assert not np.isnan(f).any()
        assert f[7] == 0.0
        assert f[8] == 0.0

    def test_owner_flag(self, norm):
        f = fleet_features(make_fleet(owner=1), make_planet(), norm, my_owner=1)
        assert f[6] == 1.0

        f2 = fleet_features(make_fleet(owner=2), make_planet(), norm, my_owner=1)
        assert f2[6] == 0.0

    def test_signed_target_vector(self, norm):
        # цель справа (x=600), флот слева (x=400), dx = +200
        f = fleet_features(make_fleet(x=400, y=500), make_planet(x=600, y=500), norm)
        assert f[7] > 0
        assert abs(f[8]) < 1e-6

        # цель слева, флот справа, dx = -200
        f2 = fleet_features(make_fleet(x=600, y=500), make_planet(x=400, y=500), norm)
        assert f2[7] < 0


# ============================================================
# fleet_aggregates
# ============================================================

class TestFleetAggregates:

    def test_simple(self):
        p0 = make_planet(pid=0)
        fleets = [
            make_fleet(fid=0, owner=1, ships=100, target_id=0),
            make_fleet(fid=1, owner=2, ships=50, target_id=0),
            make_fleet(fid=2, owner=3, ships=30, target_id=0),
        ]
        threat, reinforce = fleet_aggregates(fleets, {0: p0}, my_owner=1)
        assert reinforce[0] == 100
        assert threat[0] == 80

    def test_unknown_target_ignored(self):
        p0 = make_planet(pid=0)
        fleets = [make_fleet(fid=0, owner=1, ships=100, target_id=999)]
        threat, reinforce = fleet_aggregates(fleets, {0: p0}, my_owner=1)
        assert reinforce[0] == 0
        assert threat[0] == 0

    def test_multiple_planets(self):
        p0 = make_planet(pid=0)
        p1 = make_planet(pid=1)
        fleets = [
            make_fleet(fid=0, owner=2, ships=20, target_id=0),
            make_fleet(fid=1, owner=2, ships=30, target_id=0),
            make_fleet(fid=2, owner=1, ships=40, target_id=1),
        ]
        threat, reinforce = fleet_aggregates(fleets, {0: p0, 1: p1}, my_owner=1)
        assert threat[0] == 50
        assert reinforce[0] == 0
        assert threat[1] == 0
        assert reinforce[1] == 40


# ============================================================
# global_features
# ============================================================

class TestGlobalFeatures:

    def _g(self, **kw):
        defaults = dict(
            t=500, T_max=1000, map_w=1000, map_h=1000, num_owners=2,
            my_total_ships=500, enemy_total_ships=300,
            my_num_planets=5, enemy_num_planets=3,
            my_production=30, enemy_production=20,
        )
        defaults.update(kw)
        return GlobalRaw(**defaults)

    def test_shape(self, norm):
        f = global_features(self._g(), norm)
        assert f.shape == (F_G,)
        assert f.dtype == np.float32

    def test_no_nan(self, norm):
        f = global_features(self._g(), norm)
        assert not np.isnan(f).any()

    def test_planet_diff_ratio(self, norm):
        f = global_features(self._g(my_num_planets=5, enemy_num_planets=3), norm)
        assert abs(f[7] - 0.25) < 1e-6

    def test_planet_diff_empty(self, norm):
        f = global_features(
            self._g(my_num_planets=0, enemy_num_planets=0), norm)
        assert f[7] == 0.0
        assert not np.isnan(f).any()

    def test_time_progress(self, norm):
        f = global_features(self._g(t=0), norm)
        assert f[0] == 0.0
        f2 = global_features(self._g(t=1000), norm)
        assert abs(f2[0] - 1.0) < 1e-6


# ============================================================
# build_masks
# ============================================================

class TestBuildMasks:

    def test_basic(self):
        planets = [
            make_planet(pid=0, owner=1, ships=100),
            make_planet(pid=1, owner=2, ships=100),
            make_planet(pid=2, owner=0, ships=50),
        ]
        masks = build_masks(planets, [], my_owner=1)
        assert masks["owner_is_me"].tolist() == [True, False, False]
        assert masks["owner_is_enemy"].tolist() == [False, True, False]
        assert masks["owner_is_neutral"].tolist() == [False, False, True]
        assert masks["can_act"].tolist() == [True, False, False]
        assert masks["target_ok"].tolist() == [True, True, True]
        assert masks["planet_mask"].tolist() == [True, True, True]

    def test_zero_ships_cannot_act(self):
        p = make_planet(owner=1, ships=0)
        masks = build_masks([p], [], my_owner=1)
        assert masks["can_act"].tolist() == [False]

    def test_empty(self):
        masks = build_masks([], [], my_owner=1)
        assert masks["planet_mask"].shape == (0,)
        assert masks["fleet_mask"].shape == (0,)


# ============================================================
# helpers
# ============================================================

class TestCentroid:

    def test_empty(self):
        assert _centroid([], fallback=(100, 200)) == (100, 200)

    def test_single(self):
        p = make_planet(x=10, y=20)
        assert _centroid([p]) == (10.0, 20.0)

    def test_multiple(self):
        ps = [make_planet(pid=i, x=float(i), y=float(2 * i)) for i in range(3)]
        cx, cy = _centroid(ps)
        assert abs(cx - 1.0) < 1e-6
        assert abs(cy - 2.0) < 1e-6


class TestPidLookup:

    def test_pid_index(self):
        ps = [make_planet(pid=5), make_planet(pid=10)]
        assert pid_index(5, ps) == 0
        assert pid_index(10, ps) == 1
        assert pid_index(99, ps) == -1

    def test_lookup(self):
        ps = [make_planet(pid=5), make_planet(pid=10)]
        lookup = build_pid_lookup(ps)
        assert lookup[5] == 0
        assert lookup[10] == 1
        assert 99 not in lookup

    def test_by_id_or_none(self):
        ps = [make_planet(pid=5)]
        assert _by_id_or_none(ps, 5) is not None
        assert _by_id_or_none(ps, 99) is None


# ============================================================
# build_observation
# ============================================================

class TestBuildObservation:

    def test_empty_state(self, norm):
        st = FakeState([], [])
        obs = build_observation(st, norm, my_owner=1)
        assert obs.planet_feats.shape == (0, F_P)
        assert obs.fleet_feats.shape == (0, F_F)
        assert obs.planet_owner.shape == (0,)
        assert obs.fleet_owner.shape == (0,)
        assert obs.fleet_target.shape == (0,)
        assert obs.global_feats.shape == (F_G,)
        assert obs.planet_mask.shape == (0,)
        assert obs.fleet_mask.shape == (0,)

    def test_normal_state(self, norm):
        st = FakeState(
            planets=[make_planet(pid=0, owner=1), make_planet(pid=1, owner=2)],
            fleets=[make_fleet(fid=0, owner=1, target_id=1)],
        )
        obs = build_observation(st, norm, my_owner=1)
        assert obs.planet_feats.shape == (2, F_P)
        assert obs.fleet_feats.shape == (1, F_F)
        assert obs.planet_owner.tolist() == [1, 2]
        assert obs.fleet_owner.tolist() == [1]
        # цель — планета с id=1 → индекс 1
        assert obs.fleet_target.tolist() == [1]

    def test_fleet_unknown_target_uses_NO_TARGET(self, norm):
        st = FakeState(
            planets=[make_planet(pid=0, owner=1)],
            fleets=[make_fleet(fid=0, owner=1, target_id=999)],
        )
        obs = build_observation(st, norm, my_owner=1)
        assert obs.fleet_target.tolist() == [NO_TARGET]

    def test_fleets_only_no_planets(self, norm):
        st = FakeState(
            planets=[],
            fleets=[make_fleet(fid=0, owner=1, target_id=42)],
        )
        obs = build_observation(st, norm, my_owner=1)
        assert obs.planet_feats.shape == (0, F_P)
        assert obs.fleet_feats.shape == (1, F_F)
        assert obs.fleet_target.tolist() == [NO_TARGET]

    def test_planets_only_no_fleets(self, norm):
        st = FakeState(planets=[make_planet(pid=0)], fleets=[])
        obs = build_observation(st, norm, my_owner=1)
        assert obs.planet_feats.shape == (1, F_P)
        assert obs.fleet_feats.shape == (0, F_F)
        assert obs.fleet_target.shape == (0,)

    def test_all_tensors_finite(self, norm):
        st = FakeState(
            planets=[make_planet(pid=i, owner=(i % 3)) for i in range(5)],
            fleets=[make_fleet(fid=i, owner=(i % 2)) for i in range(3)],
        )
        obs = build_observation(st, norm, my_owner=1)
        for t in (obs.planet_feats, obs.fleet_feats, obs.global_feats):
            assert torch.isfinite(t).all()


# ============================================================
# EntityEncoder
# ============================================================

class TestEntityEncoder:

    @pytest.fixture
    def enc(self):
        torch.manual_seed(0)
        e = EntityEncoder(
            F_p=F_P, F_f=F_F, F_g=F_G,
            n_owners=3, max_planets=MAX_PLANETS,
            d=32, n_heads=4, n_layers=2, d_owner=4,
        )
        e.eval()
        return e

    def test_forward_shapes(self, enc):
        obs = make_dummy_obs(N_planets=10, N_fleets=5)
        hp, hf, hcls = enc(obs)
        assert hp.shape == (10, 32)
        assert hf.shape == (5, 32)
        assert hcls.shape == (32,)

    def test_empty_planets(self, enc):
        obs = make_dummy_obs(N_planets=0, N_fleets=3)
        hp, hf, hcls = enc(obs)
        assert hp.shape == (0, 32)
        assert hf.shape == (3, 32)
        assert hcls.shape == (32,)
        assert torch.isfinite(hcls).all()

    def test_empty_fleets(self, enc):
        obs = make_dummy_obs(N_planets=5, N_fleets=0)
        hp, hf, hcls = enc(obs)
        assert hp.shape == (5, 32)
        assert hf.shape == (0, 32)
        assert hcls.shape == (32,)

    def test_all_empty(self, enc):
        obs = make_dummy_obs(N_planets=0, N_fleets=0)
        hp, hf, hcls = enc(obs)
        assert hp.shape == (0, 32)
        assert hf.shape == (0, 32)
        assert hcls.shape == (32,)
        assert torch.isfinite(hcls).all()

    def test_permutation_invariance_planets(self, enc):
        torch.manual_seed(1)
        obs = make_dummy_obs(N_planets=8, N_fleets=0)
        with torch.no_grad():
            hp1, _, hcls1 = enc(obs)

        perm = torch.tensor([3, 0, 7, 1, 5, 2, 6, 4])
        obs2 = clone_obs(obs)
        obs2.planet_feats = obs.planet_feats[perm]
        obs2.planet_owner = obs.planet_owner[perm]
        obs2.planet_mask = obs.planet_mask[perm]

        with torch.no_grad():
            hp2, _, hcls2 = enc(obs2)

        assert torch.allclose(hcls1, hcls2, atol=1e-4), \
            f"h_cls broke invariance: diff={(hcls1 - hcls2).abs().max().item()}"
        assert torch.allclose(hp1[perm], hp2, atol=1e-4), \
            f"h_planets broke equivariance: diff={(hp1[perm] - hp2).abs().max().item()}"

    def test_variable_N(self, enc):
        for N in [1, 3, 10, 30, 64]:
            obs = make_dummy_obs(N_planets=N, N_fleets=N // 2)
            hp, hf, hcls = enc(obs)
            assert hp.shape[0] == N
            assert hf.shape[0] == N // 2
            assert torch.isfinite(hcls).all()

    def test_gradient_flow(self, enc):
        obs = make_dummy_obs(N_planets=5, N_fleets=3)
        hp, hf, hcls = enc(obs)
        loss = hcls.sum() + hp.sum() + hf.sum()
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in enc.parameters()
        )
        assert has_grad, "No gradients flowing through encoder"

    def test_differentiable_after_empty(self, enc):
        # forward на пустых не должен ломать автоград на следующем шаге
        obs_empty = make_dummy_obs(N_planets=0, N_fleets=0)
        enc(obs_empty)
        obs = make_dummy_obs(N_planets=3, N_fleets=2)
        hp, hf, hcls = enc(obs)
        hcls.sum().backward()
        assert any(p.grad is not None for p in enc.parameters())


# ============================================================
# Integration
# ============================================================

class TestIntegration:

    def test_pipeline(self, norm):
        planets = [
            make_planet(pid=i, x=100.0 * i, y=100.0 * i,
                        owner=(i % 3), ships=50 + 10 * i,
                        production=5, last_ships=40 + 10 * i)
            for i in range(5)
        ]
        fleets = [
            make_fleet(fid=0, x=200, y=200, vx=5, vy=5,
                       owner=1, ships=30, target_id=1, eta=20),
            make_fleet(fid=1, x=300, y=300, vx=-5, vy=5,
                       owner=2, ships=40, target_id=0, eta=15),
        ]
        st = FakeState(planets=planets, fleets=fleets,
                       t=100, T_max=1000, map_w=1000, map_h=1000,
                       num_owners=3)

        obs = build_observation(st, norm, my_owner=1)
        assert obs.planet_feats.shape == (5, F_P)
        assert obs.fleet_feats.shape == (2, F_F)

        torch.manual_seed(0)
        enc = EntityEncoder(
            F_p=F_P, F_f=F_F, F_g=F_G,
            n_owners=3, max_planets=MAX_PLANETS,
            d=32, n_heads=4, n_layers=2, d_owner=4,
        )
        with torch.no_grad():
            hp, hf, hcls = enc(obs)

        assert torch.isfinite(hp).all()
        assert torch.isfinite(hf).all()
        assert torch.isfinite(hcls).all()
        
# ============================================================
# Sun geometry
# ============================================================

class TestSunGeometry:

    def test_normalizer_default_sun_at_center(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        assert n.sun_x == 500.0
        assert n.sun_y == 500.0
        assert n.sun_radius == 10.0

    def test_normalizer_custom_sun(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300,
                       sun_x=400, sun_y=600, sun_radius=20)
        assert n.sun_x == 400.0
        assert n.sun_y == 600.0
        assert n.sun_radius == 20.0

    def test_dist_to_sun(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        assert abs(n.dist_to_sun(500, 500) - 0.0) < 1e-6
        assert abs(n.dist_to_sun(510, 500) - 10.0) < 1e-6
        assert abs(n.dist_to_sun(500, 530) - 30.0) < 1e-6

    def test_dist_to_sun_norm(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        d = n.dist_to_sun_norm(510, 500)
        assert abs(d - 10.0 / n.diag) < 1e-9

    def test_path_crosses_sun_through_center(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # отрезок через центр (500,500) → пересекает
        assert n.path_crosses_sun(400, 500, 600, 500) is True
        # вертикальный через центр
        assert n.path_crosses_sun(500, 400, 500, 600) is True
        # диагональный через центр
        assert n.path_crosses_sun(400, 400, 600, 600) is True

    def test_path_crosses_sun_away_from_center(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # отрезок далеко от солнца
        assert n.path_crosses_sun(100, 100, 200, 200) is False
        # горизонтальный на y=550 — расстояние 50 > R
        assert n.path_crosses_sun(400, 550, 600, 550) is False

    def test_path_crosses_sun_tangent(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # точно касательный: y=510, x∈[400,600] — проходит по границе R=10
        # ближайшая точка — (500,510), dist=10 = R, не внутри (строго <)
        assert n.path_crosses_sun(400, 510, 600, 510) is False
        # чуть ближе: y=509, dist=9 < R → пересекает
        assert n.path_crosses_sun(400, 509, 600, 509) is True

    def test_path_crosses_sun_endpoint_inside(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # конец внутри солнца
        assert n.path_crosses_sun(400, 400, 500, 500) is True

    def test_path_crosses_sun_zero_length(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # точка внутри солнца
        assert n.path_crosses_sun(500, 500, 500, 500) is True
        # точка снаружи
        assert n.path_crosses_sun(100, 100, 100, 100) is False

    def test_path_crosses_sun_margin(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # касательный без margin — False, с margin=5 — ближайшая точка dist=10,
        # теперь R_eff=15 → True
        assert n.path_crosses_sun(400, 510, 600, 510, margin=0.0) is False
        assert n.path_crosses_sun(400, 510, 600, 510, margin=5.0) is True

    def test_paths_cross_sun_vec_matches_scalar(self):
        import torch
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        cases = [
            (400, 500, 600, 500),   # через центр
            (100, 100, 200, 200),   # мимо
            (400, 509, 600, 509),   # почти касательная, внутри
            (400, 510, 600, 510),   # касательная, снаружи
            (500, 400, 500, 600),   # вертикально через центр
        ]
        xs1 = torch.tensor([c[0] for c in cases], dtype=torch.float32)
        ys1 = torch.tensor([c[1] for c in cases], dtype=torch.float32)
        xs2 = torch.tensor([c[2] for c in cases], dtype=torch.float32)
        ys2 = torch.tensor([c[3] for c in cases], dtype=torch.float32)

        vec_results = n.paths_cross_sun_vec(xs1, ys1, xs2, ys2).tolist()
        scalar_results = [n.path_crosses_sun(*c) for c in cases]
        assert vec_results == scalar_results


class TestSunPairMask:

    def test_empty(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        mask = build_sun_pair_mask([], n)
        assert mask.shape == (0, 0)
        assert mask.dtype == torch.bool

    def test_simple_pairs(self):
        n = Normalizer(1000, 1000, 1000, 10, 50, 1000, 50, 300)
        # планета слева, планета справа — путь через центр → блокирован
        # планета сверху, планета справа — путь мимо → не блокирован
        planets = [
            make_planet(pid=0, x=400, y=500),   # слева от центра
            make_planet(pid=1, x=600, y=500),   # справа от центра
            make_planet(pid=2, x=100, y=100),   # в углу
        ]
        mask = build_sun_pair_mask(planets, n)
        # 0 ↔ 1: путь через центр → True в обе стороны
        assert mask[0, 1].item() is True
        assert mask[1, 0].item() is True
        # 0 ↔ 2: от (400,500) к (100,100), путь мимо солнца
        assert mask[0, 2].item() is False
        # 1 ↔ 2: от (600,500) к (100,100), путь мимо
        assert mask[1, 2].item() is False
        # диагональ: путь нулевой длины, планеты снаружи → False
        assert mask[0, 0].item() is False
        assert mask[2, 2].item() is False


class TestPlanetFeaturesWithSun:

    def test_new_features_shape(self, norm):
        p = make_planet()
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0, False, False)
        assert f.shape == (F_P,)
        assert F_P == 19

    def test_dist_to_sun_feature(self, norm):
        p = make_planet(x=510, y=500)
        f = planet_features(p, norm, 0, 0, 0, 0, 0, 0, False, False)
        # 510, 500 → расстояние до центра 10
        assert abs(f[16] - 10.0 / norm.diag) < 1e-6

    def test_blocked_flags(self, norm):
        p = make_planet()
        f1 = planet_features(p, norm, 0, 0, 0, 0, 0, 0, True, False)
        assert f1[17] == 1.0
        assert f1[18] == 0.0

        f2 = planet_features(p, norm, 0, 0, 0, 0, 0, 0, False, True)
        assert f2[17] == 0.0
        assert f2[18] == 1.0


class TestFleetFeaturesWithSun:

    def test_new_feature_shape(self, norm):
        f = fleet_features(make_fleet(), make_planet(), norm)
        assert f.shape == (F_F,)
        assert F_F == 10

    def test_dist_to_sun_feature(self, norm):
        # флот на (510, 500) → 10 от центра
        fl = make_fleet(x=510, y=500)
        f = fleet_features(fl, make_planet(x=900, y=900), norm)
        assert abs(f[9] - 10.0 / norm.diag) < 1e-6


class TestBuildObservationWithSun:

    def test_sun_blocked_pair_present(self, norm):
        st = FakeState(
            planets=[
                make_planet(pid=0, x=400, y=500, owner=1),
                make_planet(pid=1, x=600, y=500, owner=2),
            ],
            fleets=[],
        )
        obs = build_observation(st, norm, my_owner=1)
        assert obs.sun_blocked_pair.shape == (2, 2)
        assert obs.sun_blocked_pair.dtype == torch.bool
        # путь между ними через центр → заблокирован
        assert obs.sun_blocked_pair[0, 1].item() is True

    def test_empty_state_sun_mask(self, norm):
        st = FakeState(planets=[], fleets=[])
        obs = build_observation(st, norm)
        assert obs.sun_blocked_pair.shape == (0, 0)

    def test_planet_features_include_sun_features(self, norm):
        st = FakeState(
            planets=[
                make_planet(pid=0, x=400, y=500, owner=1),
                make_planet(pid=1, x=600, y=500, owner=2),
            ],
            fleets=[],
        )
        obs = build_observation(st, norm, my_owner=1)
        # planet_feats должен иметь F_P столбцов
        assert obs.planet_feats.shape == (2, F_P)
        # признак dist_to_sun для обеих планет = 100/диагональ
        assert abs(obs.planet_feats[0, 16].item() - 100.0 / norm.diag) < 1e-5