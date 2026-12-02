#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "numpy>=1.22",
#     "scipy>=1.10",
#     "triangle>=20230923",
# ]
# ///
"""Synthetic end-to-end test for mesh_munger.py.

Builds a faceted, triangle-soup "island" (a Gaussian hill on a square grid,
rotated 25 degrees, edges dipping below the no-back threshold), runs the
full pipeline, and checks every output:

  * the bounding rectangle recovers the grid's size and rotation
  * welding collapses the soup to one vertex per grid point
  * _no_back keeps only faces at/above the threshold
  * _extended is watertight against _no_back (one open loop: the outer rim),
    has no folded triangles, slopes down outward, and 'ease' ends higher
    than 'linear'
  * skirt UVs continue the model's mapping (outside 0..1)
  * --max-triangle-area / --min-angle keep every original _no_back vertex,
    put new vertices on the original surface, and meet both limits

Run:  python selftest.py   (or: uv run selftest.py)
"""

import contextlib
import io
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_munger as mm  # noqa: E402

SIZE, N, ANGLE = 1000.0, 41, 25.0


def make_island(path):
    """A closed print model: Gaussian-hill top, vertical walls, flat bottom at
    Y=0, written as triangle soup with flat normals and vertex colours."""
    g = np.linspace(-SIZE / 2, SIZE / 2, N)
    X, Z = np.meshgrid(g, g)
    Y = 20.0 + 250.0 * np.exp(-(X ** 2 + Z ** 2) / (2 * 250.0 ** 2))
    a = math.radians(ANGLE)
    rot = lambda x, z: (x * math.cos(a) - z * math.sin(a) + 300,
                        x * math.sin(a) + z * math.cos(a) - 200)
    Xr, Zr = rot(X, Z)
    top = np.stack([Xr, Y, Zr], -1).reshape(-1, 3)
    bottom = top.copy()
    bottom[:, 1] = 0.0
    P = np.vstack([top, bottom])
    idx = np.arange(N * N).reshape(N, N)
    q = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    grid = np.concatenate([np.stack([q[0], q[3], q[2]], 1), np.stack([q[0], q[2], q[1]], 1)])
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])
    walls = []
    for i, j in zip(ring, np.roll(ring, -1)):
        walls += [(i, j, j + N * N), (i, j + N * N, i + N * N)]
    center = np.array(rot(0.0, 0.0))
    groups = [(grid, "up"), (grid + N * N, "down"), (np.array(walls), "out")]

    with open(path, "w") as f:
        f.write("o island\n")
        k = 0
        for tris, want in groups:
            for t in tris:
                pa, pb, pc = P[t]
                n = np.cross(pb - pa, pc - pa)
                c = (pa + pb + pc) / 3
                facing = {"up": n[1], "down": -n[1],
                          "out": np.dot(n[[0, 2]], c[[0, 2]] - center)}[want]
                if facing < 0:
                    pb, pc, n = pc, pb, -n
                n /= np.linalg.norm(n)
                for p in (pa, pb, pc):
                    f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0.5 0.5 0.5\n")
                for _ in range(3):
                    f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
                f.write(f"f {k+1}//{k+1} {k+2}//{k+2} {k+3}//{k+3}\n")
                k += 3
    return len(grid), 2 * len(grid) + len(walls)


def run(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        mm.main(args)
    return out.getvalue()


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        check.failed = True


check.failed = False


def main():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "island.obj")
        n_top, n_tris = make_island(src)
        log = run([src, "--extend-distance", "80"])
        base = os.path.join(d, "island")

        print("measurements")
        mesh = mm.read_obj(src)
        rect = mm.min_bounding_rectangle(mm.convex_hull(mm.weld(mesh).v[:, [0, 2]]))
        check(abs(rect.width - SIZE) < 1e-3 and abs(rect.height - SIZE) < 1e-3,
              f"rectangle {rect.width:.3f} x {rect.height:.3f} (expect {SIZE:g})")
        check(abs(rect.angle - ANGLE) < 1e-6 or abs(rect.angle - (90 - ANGLE)) < 1e-6,
              f"rotation {rect.angle:.3f} deg (expect {ANGLE:g} or {90 - ANGLE:g})")

        print("welding")
        welded = mm.weld(mesh)
        check(len(mesh.v) == 3 * n_tris, f"read soup: {len(mesh.v)} vertices")
        expect = 2 * N * N + 8 * N                # grids + split rim/foot (corners x2)
        check(len(welded.v) == expect, f"welded to {len(welded.v)} (expect {expect}: "
              "smooth top and bottom, sharp rim kept split)")
        check(len(mm.weld(mesh, 0).v) > expect, "--smooth-angle 0 keeps facets split")

        print("outputs")
        rot = mm.read_obj(base + "_rotated_uvs.obj")
        check(len(rot.faces) == n_tris, "_rotated_uvs keeps every face")
        check(np.allclose(rot.v[:, [0, 2]].min(0), -SIZE / 2, atol=1e-3)
              and np.allclose(rot.v[:, [0, 2]].max(0), SIZE / 2, atol=1e-3),
              "_rotated_uvs is axis-aligned and centered")
        nb = mm.read_obj(base + "_no_back.obj")
        fn = nb.face_normals()
        check(len(nb.faces) == n_top and (fn[:, 1] > 0).all(),
              f"_no_back is exactly the top surface ({len(nb.faces)} of {n_tris} faces)")
        check(nb.v[:, 1].min() > 20.0 - 1e-6, "no wall or bottom vertices left")
        hull = mm.read_obj(base + "_hull.obj")
        check(len(hull.v) == 4 and abs(hull.v[0, 1]) < 1e-9 and (hull.face_normals()[:, 1] > 0).all(),
              "_hull is a 4-corner, upward-facing quad")
        inv = mm.read_obj(base + "_inverse_hull.obj")
        m = 100.0                                   # default --inverse-hull-margin
        fn = inv.face_normals()
        tri_area = 0.5 * np.abs(fn[:, 1]).sum()
        expect = (SIZE + 2 * m) ** 2 - SIZE ** 2
        check(len(inv.v) == 8 and (fn[:, 1] > 0).all() and np.allclose(inv.v[:, 1], hull.v[0, 1]),
              "_inverse_hull: 4 outer + 4 hole vertices, flat, upward-facing")
        check(np.allclose(np.sort(inv.v[4:], 0), np.sort(hull.v, 0)),
              "_inverse_hull's hole vertices are exactly _hull's")
        check(np.allclose(inv.v[:4, [0, 2]].max(0), SIZE / 2 + m)
              and np.allclose(inv.v[:4, [0, 2]].min(0), -SIZE / 2 - m),
              f"_inverse_hull extends {m:g} mm beyond the hull")
        check(abs(tri_area - expect) < 1e-3,
              f"_inverse_hull area {tri_area:.1f} = rectangle minus hull ({expect:.1f})")
        F = inv.faces
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(E[:, 0] * len(inv.v) + E[:, 1], return_counts=True)
        check((cnt == 1).sum() == 8 and cnt.max() == 2,
              "_inverse_hull is a clean annulus (8 border edges, no overlaps)")
        log_m = run([src, "--inverse-hull-margin", "250", "--no-extend"])
        inv2 = mm.read_obj(base + "_inverse_hull.obj")
        check(np.allclose(inv2.v[:4, [0, 2]].max(0), SIZE / 2 + 250) and "1500.00 x 1500.00" in log_m,
              "--inverse-hull-margin 250 grows the rectangle to 1500 x 1500")

        print("extension")
        ext = mm.read_obj(base + "_extended.obj")
        P, loop, _e, _n, n_loops = mm.outer_border(ext)
        check(n_loops == 1, f"_extended has a single open border ({n_loops})")
        skirt_faces = ext.faces[len(nb.faces):]
        shared = np.unique(skirt_faces[skirt_faces < len(nb.v)])
        border_n = len(mm.outer_border(nb)[1])
        check(len(shared) == border_n, f"skirt reuses all {border_n} border vertices "
              f"of the model ({len(shared)} shared)")
        new_xz = np.round(ext.v[len(nb.v):] / 1e-4)
        border_xz = np.round(nb.v[shared] / 1e-4)
        dup = len(np.unique(np.vstack([new_xz, border_xz]), axis=0)) < len(new_xz) + len(border_xz)
        check(not dup, "no duplicate vertices along the seam")
        F = ext.faces
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(E[:, 0] * len(ext.v) + E[:, 1], return_counts=True)
        check((cnt == 1).sum() == len(loop) and cnt.max() == 2,
              f"watertight by index: only the outer rim is open "
              f"({(cnt == 1).sum()} open edges, rim {len(loop)})")
        skirt = mm.Mesh(ext.v, ext.faces[len(nb.faces):])
        check((skirt.face_normals()[:, 1] > 0).all(), "no folded skirt triangles")
        nbP, nbl = mm.outer_border(nb)[:2]
        border = nbP[nbl][:, [0, 2]]
        rim = P[loop][:, [0, 2]]
        bx, bz = border[:, 0], border[:, 1]
        bx2, bz2 = np.roll(bx, -1), np.roll(bz, -1)
        cross = ((bz[None] > rim[:, 1:2]) != (bz2[None] > rim[:, 1:2])) & \
            (rim[:, :1] < bx[None] + (rim[:, 1:2] - bz[None]) * (bx2 - bx)[None]
             / np.where(bz2 == bz, 1e-300, bz2 - bz)[None])
        inside = cross.sum(1) % 2 == 1
        check(not inside.any(), f"whole rim lies outside the model's border "
              f"({int(inside.sum())} rim points inside)")
        from scipy.spatial import cKDTree
        _, near = cKDTree(border).query(rim)
        check((P[loop][:, 1] < nbP[nbl][near, 1]).all(),
              "skirt slopes down outward (rim below nearest border point)")
        rim_y_linear = P[loop][:, 1].mean()
        txt = open(base + "_extended.obj").read()
        vts = np.array([l.split()[1:3] for l in txt.splitlines() if l.startswith("vt ")], float)
        check(vts.min() < 0 or vts.max() > 1, "skirt UVs extend past 0..1")
        check("WARNING" not in log, "no fold warning printed")

        run([src, "--extend-distance", "80", "--extend-profile", "ease"])
        e2 = mm.read_obj(base + "_extended.obj")
        P2, l2 = mm.outer_border(e2)[:2]
        check(P2[l2][:, 1].mean() > rim_y_linear,
              f"ease rim Y {P2[l2][:, 1].mean():.1f} > linear rim Y {rim_y_linear:.1f}")

        print("refining")
        coarse = mm.read_obj(base + "_no_back.obj")
        MAX_AREA, MIN_ANGLE = 60.0, 28.0
        log = run([src, "--max-triangle-area", str(MAX_AREA), "--min-angle", str(MIN_ANGLE)])
        fine = mm.read_obj(base + "_no_back.obj")
        check(len(fine.faces) > len(coarse.faces),
              f"refined {len(coarse.faces)} -> {len(fine.faces)} triangles")
        key = lambda v: set(map(tuple, np.round(v / 1e-4).astype(np.int64).tolist()))
        check(key(coarse.v) <= key(fine.v), "every original vertex kept, same position")
        loc = mm.TriLocator(coarse.v[:, [0, 2]], coarse.faces)
        f, b, inside = loc.locate(fine.v[:, [0, 2]], eps=1e-6)
        y = np.einsum("ij,ij->i", b, coarse.v[coarse.faces[f], 1])
        check(inside.all() and np.abs(y - fine.v[:, 1]).max() < 1e-4,
              f"new vertices lie on the original surface (max off "
              f"{np.abs(y - fine.v[:, 1]).max():.2e} mm)")
        area, _ = mm.triangle_quality(fine.v, fine.faces)
        flat = fine.v.copy()
        flat[:, 1] = 0
        _, ang2 = mm.triangle_quality(flat, fine.faces)
        check(area.max() <= MAX_AREA * (1 + 1e-6), f"3D area <= {MAX_AREA:g} (max {area.max():.2f})")
        check(ang2.min() >= MIN_ANGLE - 1e-3, f"X/Z angles >= {MIN_ANGLE:g} (min {ang2.min():.2f})")
        check((fine.face_normals()[:, 1] > 0).all(), "refined faces all face +Y")
        F = fine.faces
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(E[:, 0] * len(fine.v) + E[:, 1], return_counts=True)
        check(cnt.max() == 2 and mm.outer_border(fine)[4] == 1,
              "refined surface is manifold with one border loop")
        txt = open(base + "_no_back.obj").read()
        vts = np.array([l.split()[1:3] for l in txt.splitlines() if l.startswith("vt ")], float)
        check(len(vts) == len(fine.v) and vts.min() >= -1e-6 and vts.max() <= 1 + 1e-6,
              "refined UVs present and inside 0..1")
        check("before refining" in log and "after refining" in log and "largest height change" in log,
              "triangle stats printed before and after")

        print("flipping")
        log = run([src, "--max-triangle-area", str(MAX_AREA), "--min-angle", str(MIN_ANGLE),
                   "--flip-edges"])
        flipped = mm.read_obj(base + "_no_back.obj")
        _, ang_before = mm.triangle_quality(fine.v, fine.faces)
        area_f, ang_after = mm.triangle_quality(flipped.v, flipped.faces)
        n_flips = int(log.split("Flipped ")[1].split()[0]) if "Flipped " in log else -1
        check(n_flips > 0, f"flip count printed ({n_flips} flips)")
        check(np.array_equal(flipped.v, fine.v) and len(flipped.faces) == len(fine.faces),
              "flipping keeps every vertex and the triangle count")
        check(ang_after.min() >= ang_before.min() - 1e-6 and
              ang_after.min(1).mean() > ang_before.min(1).mean(),
              f"smallest 3D angle {ang_before.min():.2f} -> {ang_after.min():.2f}, "
              f"avg smallest {ang_before.min(1).mean():.2f} -> {ang_after.min(1).mean():.2f}")
        check(area_f.max() <= MAX_AREA * (1 + 1e-6), "flips respect the area limit")
        check((flipped.face_normals()[:, 1] > 0).all(), "flipped faces all face +Y")
        F = flipped.faces
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(E[:, 0] * len(flipped.v) + E[:, 1], return_counts=True)
        check(cnt.max() == 2 and mm.outer_border(flipped)[4] == 1,
              "flipped surface is manifold with one border loop")
        run([src, "--flip-edges", "--flip-max-change", "0"])
        flat_only = mm.read_obj(base + "_no_back.obj")
        check(np.allclose(np.sort(flat_only.v, axis=0), np.sort(coarse.v, axis=0)),
              "--flip-edges without refining keeps the original vertices")

    print("\nFAILED" if check.failed else "\nall checks passed")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
