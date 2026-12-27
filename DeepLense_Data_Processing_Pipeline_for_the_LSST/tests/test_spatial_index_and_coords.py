import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def mock_lsst_modules(monkeypatch):
    mock_modules = {
        "lsst": MagicMock(),
        "lsst.geom": MagicMock(),
        "lsst.skymap": MagicMock(),
        "lsst.daf": MagicMock(),
        "lsst.daf.butler": MagicMock(),
        "lsst.afw": MagicMock(),
        "lsst.afw.image": MagicMock(),
        "lsst.afw.table": MagicMock(),
    }
    for name, mod in mock_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_grid_spatial_index_query_region_and_radius_return_matching_regions():
    from ripple.data_access.spatial_index import (
        GridSpatialIndex,
        SpatialBounds,
        SpatialRegion,
    )

    idx = GridSpatialIndex(grid_size=1.0)
    r1 = SpatialRegion(
        bounds=SpatialBounds(10.2, 11.8, 2.2, 2.8),
        tract=1,
        patch="0,0",
        data={"tract_id": 1},
    )
    r2 = SpatialRegion(
        bounds=SpatialBounds(20.1, 20.9, 5.1, 5.9),
        tract=2,
        patch="0,0",
        data={"tract_id": 2},
    )
    idx.add_region(r1)
    idx.add_region(r2)

    hits = idx.query_region(SpatialBounds(10.0, 12.0, 2.0, 3.0))
    assert len(hits) == 1
    assert hits[0].tract == 1
    assert hits[0].patch == "0,0"

    radius_hits = idx.query_radius(11.0, 2.5, 0.5)
    assert len(radius_hits) == 1
    assert radius_hits[0].tract == 1


def test_grid_spatial_index_negative_dec_uses_floor_not_truncation():
    from ripple.data_access.spatial_index import (
        GridSpatialIndex,
        SpatialBounds,
        SpatialRegion,
    )

    idx = GridSpatialIndex(grid_size=1.0)
    assert idx._get_grid_key(10.5, -0.5) == (10, -1)
    assert idx._get_grid_key(10.5, 0.5) == (10, 0)
    assert idx._get_grid_keys_for_bounds(SpatialBounds(10.2, 10.8, -0.8, -0.2)) == [
        (10, -1)
    ]

    south_region = SpatialRegion(
        bounds=SpatialBounds(10.2, 10.8, -0.8, -0.2),
        tract=100,
        patch="0,0",
    )
    north_region = SpatialRegion(
        bounds=SpatialBounds(10.2, 10.8, 0.2, 0.8),
        tract=101,
        patch="0,0",
    )
    idx.add_region(south_region)
    idx.add_region(north_region)

    assert len(idx.grid[(10, -1)]) == 1
    assert idx.grid[(10, -1)][0].tract == 100
    assert len(idx.grid[(10, 0)]) == 1
    assert idx.grid[(10, 0)][0].tract == 101


def test_grid_spatial_index_invalid_grid_size_raises_value_error():
    from ripple.data_access.spatial_index import GridSpatialIndex

    with pytest.raises(ValueError):
        GridSpatialIndex(grid_size=0.0)
    with pytest.raises(ValueError):
        GridSpatialIndex(grid_size=-1.0)


def test_quadtree_query_region_and_point_deduplicate_cross_boundary_regions():
    from ripple.data_access.spatial_index import (
        QuadTreeSpatialIndex,
        SpatialBounds,
        SpatialRegion,
    )

    qt = QuadTreeSpatialIndex(
        SpatialBounds(0.0, 360.0, -90.0, 90.0), max_depth=4, max_regions=1
    )
    crossing = SpatialRegion(
        bounds=SpatialBounds(179.0, 181.0, -1.0, 1.0),
        tract=10,
        patch="0,0",
        data={"crosses_center": True},
    )
    other = SpatialRegion(
        bounds=SpatialBounds(10.0, 12.0, 10.0, 12.0),
        tract=11,
        patch="0,0",
    )
    qt.add_region(crossing)
    qt.add_region(other)

    region_hits = qt.query_region(SpatialBounds(178.0, 182.0, -2.0, 2.0))
    assert len(region_hits) == 1
    assert region_hits[0].tract == 10

    point_hits = qt.query_point(180.0, 0.0)
    assert len(point_hits) == 1
    assert point_hits[0].tract == 10


def test_spatial_index_manager_grid_queries_return_regions_and_neighbors():
    from ripple.data_access.spatial_index import SpatialIndexManager, SpatialIndexType

    patch0 = MagicMock()
    patch0.index = (0, 0)
    patch1 = MagicMock()
    patch1.index = (0, 1)

    tract = MagicMock()
    tract.tract_id = 42
    tract.patch_info = [patch0, patch1]

    bounds_map = {
        (42, "0,0"): (149.8, 150.2, -2.2, -1.8),
        (42, "0,1"): (150.2, 150.6, -2.2, -1.8),
    }

    conv = MagicMock()
    conv.skymap = [tract]
    conv.get_tract_patch_bounds.side_effect = lambda t, p: bounds_map[(t, p)]
    conv.tract_patch_to_radec.side_effect = lambda t, p: (
        (bounds_map[(t, p)][0] + bounds_map[(t, p)][1]) / 2.0,
        (bounds_map[(t, p)][2] + bounds_map[(t, p)][3]) / 2.0,
    )

    mgr = SpatialIndexManager(conv, index_type=SpatialIndexType.GRID, grid_size=1.0)

    in_region = mgr.find_tract_patches_in_region(149.9, 150.5, -2.1, -1.9)
    assert set(in_region) == {(42, "0,0"), (42, "0,1")}

    in_radius = mgr.find_tract_patches_in_radius(150.0, -2.0, 0.5)
    assert set(in_radius) == {(42, "0,0"), (42, "0,1")}

    neighbors = mgr.get_neighboring_regions(42, "0,0", radius=0.6)
    assert neighbors == [(42, "0,1")]


@pytest.mark.parametrize("index_kind", ["grid", "quadtree"])
def test_query_radius_handles_ra_zero_360_wraparound(index_kind):
    from ripple.data_access.spatial_index import (
        GridSpatialIndex,
        QuadTreeSpatialIndex,
        SpatialBounds,
        SpatialRegion,
    )

    if index_kind == "grid":
        index = GridSpatialIndex(grid_size=1.0)
    else:
        index = QuadTreeSpatialIndex(
            SpatialBounds(0.0, 360.0, -90.0, 90.0), max_depth=4, max_regions=2
        )

    west_wrap = SpatialRegion(
        bounds=SpatialBounds(359.6, 360.0, -0.2, 0.2), tract=1, patch="0,0"
    )
    east_edge = SpatialRegion(
        bounds=SpatialBounds(0.0, 0.4, -0.2, 0.2), tract=2, patch="0,0"
    )
    index.add_region(west_wrap)
    index.add_region(east_edge)

    hits = index.query_radius(0.1, 0.0, 0.5)
    assert {(r.tract, r.patch) for r in hits} == {(1, "0,0"), (2, "0,0")}


def test_radec_to_tract_patch_radius_samples_circle_wraps_ra_and_scales_cos_dec():
    from ripple.data_access.coordinate_utils import CoordinateConverter
    from ripple.data_access.exceptions import CoordinateConversionError

    conv = CoordinateConverter(MagicMock())
    recorded = []

    def fake_radec_to_tract_patch(ra, dec):
        recorded.append((ra, dec))
        return (1, f"{round(ra, 3)},{round(dec, 3)}")

    conv.radec_to_tract_patch = fake_radec_to_tract_patch
    conv.radec_to_tract_patch_radius(ra=0.5, dec=0.0, radius=1.0)

    ring_points = recorded[1:]
    assert len(ring_points) == 8
    assert all(0.0 <= ra < 360.0 for ra, _ in ring_points)
    # Cardinal directions at (0, pi/2, pi, 3pi/2) must be present
    assert any(math.isclose(ra, 1.5, abs_tol=1e-6) and math.isclose(dec, 0.0, abs_tol=1e-6) for ra, dec in ring_points)
    assert any(math.isclose(ra, 0.5, abs_tol=1e-6) and math.isclose(dec, 1.0, abs_tol=1e-6) for ra, dec in ring_points)
    assert any(math.isclose(ra, 359.5, abs_tol=1e-6) and math.isclose(dec, 0.0, abs_tol=1e-6) for ra, dec in ring_points)
    assert any(math.isclose(ra, 0.5, abs_tol=1e-6) and math.isclose(dec, -1.0, abs_tol=1e-6) for ra, dec in ring_points)

    # At dec=60 deg, cos(dec)=0.5 so angular radius 1.0 deg spans +/-2.0 deg in RA
    recorded.clear()
    conv.radec_to_tract_patch_radius(ra=10.0, dec=60.0, radius=1.0)
    high_dec_ring = recorded[1:]
    ras = [ra for ra, _ in high_dec_ring]
    assert math.isclose(max(ras), 12.0, rel_tol=1e-5)
    assert math.isclose(min(ras), 8.0, rel_tol=1e-5)

    with pytest.raises(CoordinateConversionError):
        conv.radec_to_tract_patch_radius(ra=10.0, dec=0.0, radius=-0.5)


def test_calculate_bbox_from_radec_rejects_nonpositive_size():
    from ripple.data_access.coordinate_utils import CoordinateConverter
    from ripple.data_access.exceptions import CoordinateConversionError

    conv = CoordinateConverter(MagicMock())
    conv.sky_to_pixel = lambda ra, dec, wcs: (100.0, 100.0)

    with pytest.raises(CoordinateConversionError):
        conv.calculate_bbox_from_radec(10.0, 0.0, 0, MagicMock())
    with pytest.raises(CoordinateConversionError):
        conv.calculate_bbox_from_radec(10.0, 0.0, -32, MagicMock())
