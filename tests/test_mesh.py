import numpy as np
import pytest

pytest.importorskip("skimage")

from monocarta.mesh import EMPTY, MeshConfig, build_mesh  # noqa: E402
from test_export import read_header  # noqa: E402


def sphere(count=20000, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(count, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return points * (1 + rng.normal(0, noise, (count, 1)))


def cameras(count=60, distance=4.0):
    return distance * sphere(count, seed=1)


def face_normals(mesh):
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    return np.cross(b - a, c - a), (a + b + c) / 3


def test_a_sphere_becomes_a_closed_surface_that_faces_the_cameras():
    points = sphere(noise=0.004)
    colors = np.where(points[:, :1] > 0, [[200, 0, 0]], [[0, 0, 200]]).astype(np.uint8)
    mesh = build_mesh(points, colors, cameras(), MeshConfig(cell=0.06))
    assert np.abs(np.linalg.norm(mesh.vertices, axis=1) - 1).max() < 0.03
    normals, middles = face_normals(mesh)
    assert np.mean(np.sum(normals * middles, axis=1) > 0) > 0.999
    assert np.linalg.norm(normals, axis=1).sum() / 2 == pytest.approx(4 * np.pi, rel=0.03)
    edges = np.sort(
        np.vstack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    )
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)  # no holes
    right = mesh.vertices[:, 0] > 0.1
    assert (mesh.colors[right, 0] > 190).all() and (mesh.colors[right, 2] < 10).all()


def test_holes_stay_open_and_loose_points_are_trimmed():
    points = sphere()
    points = points[points[:, 2] < 0.5]  # cut the top off
    stray = np.random.default_rng(3).normal([0, 0, 3], 0.05, (40, 3))
    cloud = np.vstack([points, stray, [[5, 5, 5]]])
    mesh = build_mesh(cloud, np.zeros_like(cloud, np.uint8), cameras(), MeshConfig(cell=0.06))
    assert len(mesh.faces) > 1000
    assert mesh.vertices[:, 2].max() < 0.5 + 0.06 * 1.5
    assert mesh.faces.max() == len(mesh.vertices) - 1  # no unused vertices


def test_the_result_does_not_depend_on_the_scale():
    points, colors = sphere(5000), np.zeros((5000, 3), np.uint8)
    small = build_mesh(points, colors, cameras(), MeshConfig(cell=0.12))
    large = build_mesh(1024 * points, colors, 1024 * cameras(), MeshConfig(cell=0.12))
    assert len(small.faces) == pytest.approx(len(large.faces), rel=0.02)


def test_the_grid_is_limited():
    points = sphere(5000)
    config = MeshConfig(cell=0.0001, max_nodes=50_000)
    mesh = build_mesh(points, np.zeros((5000, 3), np.uint8), cameras(), config)
    assert 0 < len(mesh.faces) < 50_000


def test_too_few_points_give_an_empty_mesh():
    for count in (0, 5, 30):
        points = np.random.default_rng(0).normal(size=(count, 3))
        mesh = build_mesh(points, np.zeros((count, 3), np.uint8), cameras())
        assert len(mesh.faces) == len(EMPTY.faces) == 0


def test_mesh_file_has_vertices_and_faces(tmp_path):
    from monocarta.export import write_ply

    mesh = build_mesh(sphere(5000), np.zeros((5000, 3), np.uint8), cameras(), MeshConfig(cell=0.12))
    write_ply(tmp_path / "mesh.ply", mesh.vertices, mesh.colors, mesh.faces)
    header, body = read_header(tmp_path / "mesh.ply")
    assert f"element face {len(mesh.faces)}" in header
    vertex_bytes = 15 * len(mesh.vertices)
    faces = np.frombuffer(body[vertex_bytes:], [("count", "u1"), ("rows", "<i4", 3)])
    np.testing.assert_array_equal(faces["rows"], mesh.faces)
    assert (faces["count"] == 3).all()
