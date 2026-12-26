import copy
import json

import numpy as np
import pytest

from monocarta.cloud import CleanupConfig, clean_cloud, scene_size
from monocarta.config import load_config
from monocarta.export import camera_source, export_results, write_ply
from monocarta.matching import DescriptorMatcher
from monocarta.paths import WORKSPACE as REPO
from monocarta.sources import Frame
from monocarta.system import Slam
from synthetic import CAMERA, SyntheticExtractor, image_of, make_scene


def read_header(path):
    header, body = path.read_bytes().split(b"end_header\n", 1)
    return header.decode("ascii").splitlines(), body


def read_ply(path):
    """An independent reader that trusts only the header."""
    lines, body = read_header(path)
    assert lines[:2] == ["ply", "format binary_little_endian 1.0"]
    count = int(next(line for line in lines if line.startswith("element vertex")).split()[-1])
    types = {"float": "<f4", "uchar": "u1"}
    fields = [line.split()[1:] for line in lines if line.startswith("property")]
    vertices = np.frombuffer(body, [(name, types[kind]) for kind, name in fields])
    assert len(vertices) == count
    points = np.column_stack([vertices[n] for n in ("x", "y", "z")])
    return points, np.column_stack([vertices[n] for n in ("red", "green", "blue")])


def sheet(spacing=0.02):
    """A flat grid of points with one stray point."""
    x, y = np.meshgrid(np.arange(0, 1, spacing), np.arange(0, 1, spacing))
    points = np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()])
    points = np.vstack([points, [0.5, 0.5, 3.0]])
    return points, np.full((len(points), 3), 100, np.uint8)


@pytest.fixture(scope="module")
def slam():
    scene = make_scene(num_points=400, num_frames=60, noise_px=0.3)
    slam = Slam(CAMERA, SyntheticExtractor(scene), DescriptorMatcher())
    for m, t in enumerate(scene.trajectory.timestamps):
        slam.process(Frame(m, t, image_of(m)))
    return slam


def test_ply_keeps_positions_and_colors(tmp_path):
    rng = np.random.default_rng(0)
    points, colors = rng.normal(size=(50, 3)), rng.integers(0, 256, (50, 3), np.uint8)
    write_ply(tmp_path / "a.ply", points, colors)
    read_points, read_colors = read_ply(tmp_path / "a.ply")
    np.testing.assert_array_equal(read_points, points.astype(np.float32))
    np.testing.assert_array_equal(read_colors, colors)
    with pytest.raises(ValueError, match="expected"):
        write_ply(tmp_path / "b.ply", points, colors[:10])


def test_cleanup_is_off_by_default():
    points, colors = sheet()
    result = clean_cloud(points, colors, CleanupConfig())
    assert result.points is points and result.colors is colors and result.removed == {}


@pytest.mark.parametrize("config", [CleanupConfig(outlier_std=3), CleanupConfig(radius=0.1)])
def test_filters_remove_only_the_stray_point(config):
    points, colors = sheet()
    result = clean_cloud(points, colors, config)
    assert sum(result.removed.values()) == 1
    np.testing.assert_array_equal(result.points, points[:-1])


def test_voxels_average_positions_and_colors():
    points = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [5.5, 5.5, 5.5]])
    colors = np.array([[0, 0, 0], [100, 0, 0], [7, 7, 7]], np.uint8)
    config = CleanupConfig(voxel=1.0 / scene_size(points))  # cubes of side 1
    result = clean_cloud(points, colors, config)
    np.testing.assert_allclose(result.points, [[0.2, 0.1, 0.1], [5.5, 5.5, 5.5]])
    np.testing.assert_array_equal(result.colors, [[50, 0, 0], [7, 7, 7]])
    assert result.removed == {"voxel": 1}


def test_cleanup_does_not_depend_on_the_scale():
    """A monocular map can have any scale, so the same options must do the same thing."""
    points, colors = sheet()
    config = CleanupConfig(outlier_std=3, radius=0.1, voxel=0.137)
    small = clean_cloud(points, colors, config)
    large = clean_cloud(1024 * points, colors, config)
    assert small.removed == large.removed
    np.testing.assert_allclose(1024 * small.points, large.points)


def test_cleanup_survives_tiny_clouds_and_refuses_bad_values():
    config = CleanupConfig(outlier_std=2, radius=0.1, voxel=0.1)
    for count in (0, 1, 3):
        cloud = np.zeros((count, 3)), np.zeros((count, 3), np.uint8)
        assert len(clean_cloud(*cloud, config).points) <= count
    with pytest.raises(ValueError, match="voxel must be positive"):
        CleanupConfig(voxel=0)


def test_export_writes_raw_and_cleaned_files_and_leaves_the_map_alone(slam, tmp_path):
    before = copy.deepcopy((slam.map.positions, slam.map.alive, slam.trajectory().poses_cw))
    detailed = sheet()
    config = {"seed": 3, "camera_source": "guessed", "frontend": {"type": "orb"}}
    cleanup = CleanupConfig(outlier_std=1.0, voxel=0.2)
    export_results(tmp_path, slam, config, detailed, cleanup)
    metadata = json.loads((tmp_path / "metadata.json").read_text())

    assert len(read_ply(tmp_path / "map.ply")[0]) == slam.map.num_points
    for name in ("map", "detailed"):
        cloud = metadata["clouds"][name]
        assert len(read_ply(tmp_path / f"{name}.ply")[0]) == cloud["points"]
        cleaned = cloud["cleaned"]
        assert len(read_ply(tmp_path / f"{name}_cleaned.ply")[0]) == cleaned["points"]
        assert cloud["points"] - sum(cleaned["removed"].values()) == cleaned["points"]
        assert cleaned["points"] < cloud["points"]
    assert metadata["frames"]["total"] == 60
    assert metadata["frames"]["tracked"] == len(slam.trajectory().timestamps)
    assert metadata["keyframes"] == len(slam.map.keyframes)
    assert (metadata["seed"], metadata["frontend"]) == (3, "orb")
    assert metadata["camera"]["source"] == "guessed"
    assert metadata["camera"]["fx"] == CAMERA.fx
    assert metadata["cleanup"]["voxel"] == 0.2
    assert metadata["config"] == config
    assert "arbitrary" in metadata["scale"]

    np.testing.assert_array_equal(before[0], slam.map.positions)
    np.testing.assert_array_equal(before[1], slam.map.alive)
    np.testing.assert_array_equal(before[2], slam.trajectory().poses_cw)


def test_export_without_a_map_still_describes_the_run(tmp_path):
    slam = Slam(CAMERA, SyntheticExtractor(make_scene()), DescriptorMatcher())
    metadata = export_results(tmp_path, slam, {})
    assert metadata["clouds"] == {"map": {"points": 0, "file": None}}
    assert metadata["camera"]["source"] == "unknown"
    assert [p.name for p in tmp_path.iterdir()] == ["metadata.json"]


def test_camera_source_is_checked_and_set_in_all_configs():
    with pytest.raises(ValueError, match="camera_source"):
        camera_source({"camera_source": "perfect"})
    for path in (REPO / "configs").glob("*.yaml"):
        assert camera_source(load_config(path)) in ("calibrated", "estimated")
