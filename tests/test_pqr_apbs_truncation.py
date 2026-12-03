"""Regression checks for PQR formatting at 10,000+ and 100,000+ atoms and APBS atom counts."""

import shutil
from pathlib import Path
from subprocess import CompletedProcess

import numpy as np
import pytest

import pystarc.pipeline.run_apbs as ra
from pystarc.analysis.fhpd import write_fhpd
from pystarc.pipeline.prepare_bd_surface import (
    PQRAtom,
    _col8,
    inject_gho,
    read_pqr,
    write_pqr as write_surface_pqr,
)
from pystarc.structures.molecules import Atom, Molecule
from pystarc.structures.pqr_io import (
    parse_pqr,
    parse_pqr_records,
    write_pqr as write_mol_pqr,
)


@pytest.mark.parametrize(
    "serial", [1, 9999, 10000, 19736, 99999, 100000, 123456]
)
def test_pqr_atom_serials_roundtrip_with_whitespace(tmp_path, serial):
    atom = PQRAtom(
        serial=serial,
        name="CA",
        resname="ALA",
        resid=42,
        x=12.345,
        y=-25.678,
        z=4.321,
        charge=-0.25,
        radius=1.85,
    )
    line = atom.to_pqr_line()
    tokens = line.split()
    assert len(tokens) == 10
    assert tokens[0] == "ATOM"
    assert tokens[1] == str(serial)
    p = tmp_path / "atom.pqr"
    p.write_text(line + "END\n")
    rec = parse_pqr_records(p)[0]
    assert rec.serial == serial
    assert (rec.name, rec.resname, rec.resid) == ("CA", "ALA", 42)
    assert (rec.x, rec.y, rec.z) == pytest.approx((12.345, -25.678, 4.321))
    assert (rec.charge, rec.radius) == pytest.approx((-0.25, 1.85))


@pytest.mark.parametrize(
    "resname,resid,x,y,z",
    [
        ("NTHR", 9999, 1.234, -99.999, 5.678),
        ("NTHR", 10000, -150.123, -100.123, -999.999),
        ("CLYS", 100000, -1234.567, -1000.25, -500.5),
        ("CLYS", -1000, 10.0, -200.5, -300.25),
        ("HIP1", -10000, 0.0, -1000000.0, 2.0),
    ],
)
def test_pqr_atom_four_char_resname_resid_and_negative_coords(
    tmp_path, resname, resid, x, y, z
):
    atom = PQRAtom(
        serial=100005,
        name="1HG2",
        resname=resname,
        resid=resid,
        x=x,
        y=y,
        z=z,
        charge=-0.6761,
        radius=1.721,
    )
    line = atom.to_pqr_line()
    assert len(line.split()) == 10
    p = tmp_path / "edge.pqr"
    p.write_text(line + "END\n")
    rec = parse_pqr_records(p)[0]
    assert rec.serial == 100005
    assert rec.name == "1HG2"
    assert rec.resname == resname
    assert rec.resid == resid
    assert (rec.x, rec.y, rec.z) == pytest.approx((x, y, z), abs=1.0)
    assert (rec.charge, rec.radius) == pytest.approx((-0.6761, 1.721))
    assert _col8(-1000000.0).startswith(" ")


@pytest.mark.parametrize("n_physical", [19736, 100005])
def test_large_receptor_pqr_roundtrip_and_apbs_normalization(tmp_path, n_physical):
    atoms = [
        PQRAtom(
            serial=i + 1,
            name="CA",
            resname="NTHR" if i == 0 else "ALA",
            resid=(i // 10) + 1,
            x=float((i % 200) - 100),
            y=-100.5 if i % 97 == 0 else float((i % 50) - 25),
            z=float((i % 40) - 20),
            charge=0.1 if i % 2 == 0 else -0.1,
            radius=1.7,
        )
        for i in range(n_physical)
    ]
    atoms = inject_gho(atoms)
    p = tmp_path / "receptor.pqr"
    write_surface_pqr(atoms, p)

    atom_lines = [l for l in p.read_text().splitlines() if l.startswith("ATOM")]
    assert len(atom_lines) == n_physical + 1
    assert all(len(l.split()) == 10 for l in atom_lines)

    parsed = read_pqr(p)
    assert len(parsed) == n_physical + 1
    assert parsed[-1].name == "GHO"
    assert parsed[-1].serial == n_physical + 1

    apbs_bytes, count = ra._prepare_apbs_pqr(p)
    assert count == n_physical
    apbs_lines = [
        l for l in apbs_bytes.decode("utf-8").splitlines() if l.startswith("ATOM")
    ]
    assert len(apbs_lines) == n_physical
    assert all(len(l.split()) == 10 for l in apbs_lines)
    assert "GHO" not in apbs_bytes.decode("utf-8")


def test_pqr_io_write_pqr_negative_coords_and_large_serials(tmp_path):
    n_atoms = 10005
    atoms = [
        Atom(
            index=i,
            name="1HG2" if i == n_atoms - 1 else "CA",
            residue_name="NTHR" if i == n_atoms - 1 else "ALA",
            residue_index=10000 + i if i >= n_atoms - 2 else i + 1,
            chain="A",
            x=-150.123 if i >= n_atoms - 2 else 1.0,
            y=-100.123 if i >= n_atoms - 2 else 2.0,
            z=-999.999 if i >= n_atoms - 2 else 3.0,
            charge=-0.25,
            radius=1.9,
        )
        for i in range(n_atoms)
    ]
    p = tmp_path / "mol.pqr"
    write_mol_pqr(Molecule(name="big", atoms=atoms), p)

    atom_lines = [l for l in p.read_text().splitlines() if l.startswith("ATOM")]
    assert len(atom_lines) == n_atoms
    assert all(len(l.split()) == 10 for l in atom_lines)

    recs = parse_pqr_records(p)
    assert len(recs) == n_atoms
    last = recs[-1]
    assert last.serial == n_atoms
    assert last.name == "1HG2"
    assert last.resname == "NTHR"
    assert last.resid == 10000 + n_atoms - 1
    assert (last.x, last.y, last.z) == pytest.approx((-150.123, -100.123, -999.999))


def test_parse_pqr_records_handles_legacy_glued_fields(tmp_path):
    lines = [
        "HETATM10000 CA   ALA     1      10.000  20.000  30.000  0.1000  1.7000\n",
        "HETATM100000 CA   ALA     2      11.000  21.000  31.000 -0.2000  1.8000\n",
        "HETATM100000 CA   ALA A   3      12.000  22.000  32.000  0.3000  1.9000\n",
        "ATOM100000 CA   NTHR10000   -112.540-108.818 -10.179 -0.6761  1.7210\n",
        "HETATM10001 CA   CLYS-1000  -112.540-108.818-200.456-0.5000  1.5000 C\n",
        "HETATM    4 CA   ALA 10234       1.000   2.000   3.000  0.4000  1.6000\n",
        "HETATM    5 CA   ALA -1000       4.000   5.000   6.000 -0.4000  1.6000\n",
        "ATOM      6 CA   ALA A10005     12.345   2.000   3.000  0.5000  1.8000\n",
        "ATOM      7 CA   ALA A 603-12.345  6.789  1.000  0.2500  1.5000\n",
        "ATOM      8 CA   ALA A -5-12.345  6.789  1.000 -0.2500  1.5000\n",
        "ATOM      9 CA   ALA    42 -10000  2.000  3.000  0.5000  1.8000 C\n",
        "END\n",
    ]
    p = tmp_path / "legacy.pqr"
    p.write_text("".join(lines))
    recs = parse_pqr_records(p)
    assert len(recs) == 11

    assert (recs[0].serial, recs[0].x) == (10000, 10.0)
    assert (recs[1].serial, recs[1].x) == (100000, 11.0)
    assert (recs[2].serial, recs[2].name, recs[2].resname, recs[2].chain, recs[2].resid) == (
        100000,
        "CA",
        "ALA",
        "A",
        3,
    )
    assert (recs[3].serial, recs[3].resname, recs[3].resid) == (100000, "NTHR", 10000)
    assert (recs[3].x, recs[3].y, recs[3].z) == pytest.approx((-112.54, -108.818, -10.179))
    assert (recs[4].serial, recs[4].resname, recs[4].resid, recs[4].element) == (
        10001,
        "CLYS",
        -1000,
        "C",
    )
    assert (recs[4].x, recs[4].y, recs[4].z, recs[4].charge) == pytest.approx(
        (-112.54, -108.818, -200.456, -0.5)
    )
    assert (recs[5].chain, recs[5].resid) == ("", 10234)
    assert (recs[6].chain, recs[6].resid) == ("", -1000)
    assert (recs[7].chain, recs[7].resid, recs[7].x) == ("A", 10005, 12.345)
    assert (recs[8].chain, recs[8].resid, recs[8].x) == ("A", 603, -12.345)
    assert (recs[9].chain, recs[9].resid, recs[9].x) == ("A", -5, -12.345)
    assert (recs[10].chain, recs[10].resid, recs[10].x, recs[10].element) == (
        "",
        42,
        -10000.0,
        "C",
    )


def test_strip_ghost_normalizes_precomputed_glued_pqr_and_rejects_bad_line(tmp_path):
    p = tmp_path / "precomputed.pqr"
    p.write_text(
        "HETATM10000 CA   NTHR10000   -112.540-108.818 -10.179 -0.6761  1.7210\n"
        "HETATM10001 CB   ALA  10000     1.000   2.000   3.000  0.6761  1.7000\n"
        "HETATM100000 GHO  GHO  10001     0.000   0.000   0.000  0.0000  0.0000\n"
        "HETATM1000000 PKT  PKT  10002     5.000   5.000   5.000  0.0000  0.0000\n"
        "END\n"
    )
    data, count = ra._prepare_apbs_pqr(p)
    assert count == 2
    text = data.decode("utf-8")
    assert "GHO" not in text and "PKT" not in text
    atom_lines = [l for l in text.splitlines() if l.startswith("ATOM")]
    assert len(atom_lines) == 2
    assert all(len(l.split()) == 10 for l in atom_lines)
    assert sum(r.charge for r in parse_pqr_records(p) if r.name not in ("GHO", "PKT")) == pytest.approx(0.0)

    bad = tmp_path / "bad.pqr"
    bad.write_text(
        "ATOM      1  CA  ALA     1       0.000   0.000   0.000  0.1000  1.5000\n"
        "ATOM      2  CA  ALA     2       not_a_float\n"
    )
    with pytest.raises(RuntimeError, match="Parsed 1 atom records"):
        ra._prepare_apbs_pqr(bad)


def test_adversarial_pqr_edge_cases_and_non_record_lines(tmp_path):
    lines = [
        "ATOMS     1  CA  ALA     1       1.000   2.000   3.000  0.1000  1.7000\n",
        "HETATMS   2  CA  ALA     1       1.000   2.000   3.000  0.1000  1.7000\n",
        "ATOM      1  CA  ALA     1      12345.678        2.000   3.000  0.1000  1.7000\n",
        "ATOM      2  CA  ALA     1       1.000  12345.678        3.000  0.1000  1.7000\n",
        "ATOM      3  CA  ALA     1    -120.3451005.123  10.000 -0.6761  1.7210\n",
        "ATOM      4  CA  ALA A 100A      1.000   2.000   3.000  0.1000  1.7000\n",
        "ATOM      5  CA  ALA10000        1.000   2.000   3.000  0.1000  1.7000\n",
        "ATOM      6  CA  ALA-1000        1.000   2.000   3.000  0.1000  1.7000\n",
        "ATOM      7  CA  LIG01           1.000   2.000   3.000  0.1000  1.7000\n",
        "ATOM 100000  CA  NTHR10000      -10000   2.000   3.000  0.1000  1.7000 C\n",
        "ATOM      8  N   NTHRA10000     -2.787  73.833  11.760 -0.3000  1.8500\n",
        "ATOM      9  CA  ALA A10005     -10000   2.000   3.000  0.5000  1.8000\n",
        "ATOM     10  CA  ALA A 603-10000  6.789  1.000  0.2500  1.5000\n",
        "ATOM     11  CA  ALA A 603-.500   6.789  1.000  0.2500  1.5000\n",
        "ATOM     12  CA  ALA     1      1.23e-04-2e+02 -3.00e-01 -1.5e-02  1.70e+00\n",
        "ATOM     13  CA  ALA     1       0       2.000   3.000  0.1000  1.7000 NaN\n",
        "END\n",
    ]
    p = tmp_path / "adversarial.pqr"
    p.write_text("".join(lines))
    recs = parse_pqr_records(p)
    # Non-record ATOMS/HETATMS and malformed LIG01 (missing resid) are skipped.
    assert len(recs) == 13
    assert (recs[0].x, recs[0].y, recs[0].z) == pytest.approx((12345.678, 2.0, 3.0))
    assert (recs[1].x, recs[1].y, recs[1].z) == pytest.approx((1.0, 12345.678, 3.0))
    assert (recs[2].x, recs[2].y, recs[2].z) == pytest.approx((-120.345, 1005.123, 10.0))
    assert (recs[3].chain, recs[3].resid) == ("A", 100)
    assert (recs[4].resname, recs[4].resid) == ("ALA", 10000)
    assert (recs[5].resname, recs[5].resid) == ("ALA", -1000)
    assert (recs[6].serial, recs[6].resname, recs[6].resid, recs[6].x, recs[6].element) == (
        100000,
        "NTHR",
        10000,
        -10000.0,
        "C",
    )
    assert (recs[7].resname, recs[7].chain, recs[7].resid) == ("NTHR", "A", 10000)
    assert (recs[8].chain, recs[8].resid, recs[8].x) == ("A", 10005, -10000.0)
    assert (recs[9].chain, recs[9].resid, recs[9].x) == ("A", 603, -10000.0)
    assert (recs[10].chain, recs[10].resid, recs[10].x) == ("A", 603, -0.5)
    assert (recs[11].x, recs[11].y, recs[11].z, recs[11].charge, recs[11].radius) == pytest.approx(
        (1.23e-4, -200.0, -0.3, -0.015, 1.7)
    )
    assert (recs[12].chain, recs[12].resid, recs[12].x, recs[12].radius) == (
        "",
        1,
        0.0,
        1.7,
    )

    # Free-spaced line with resname PKT and non-ghost atom name C must stay physical.
    free = tmp_path / "free_pkt.pqr"
    free.write_text(
        "ATOMS 500\n"
        "ATOM 1000 C PKT 1 1.000 2.000 3.000 0.1000 1.7000\n"
        "ATOM      2 C 1  ALA A   1       4.000   5.000   6.000 -0.1000  1.5000\n"
        "END\n"
    )
    assert not ra._is_ghost_line("ATOM 1000 C PKT 1 1.000 2.000 3.000 0.1000 1.7000")
    data, count = ra._prepare_apbs_pqr(free)
    assert count == 2
    atom_lines = [l for l in data.decode("utf-8").splitlines() if l.startswith("ATOM")]
    assert len(atom_lines) == 2
    assert all(len(l.split()) == 10 for l in atom_lines)


def test_grid_format_bumped_and_apbs_atom_count_checked(tmp_path, monkeypatch):
    assert ra.GRID_FORMAT >= 3

    pqr = tmp_path / "receptor.pqr"
    pqr.write_text(
        "HETATM10000 CA   ALA     1       0.000   0.000   0.000  0.5000  1.7000\n"
        "HETATM10001 CB   ALA     1       2.000   0.000   0.000 -0.5000  1.7000\n"
        "HETATM10002 GHO  GHO     2       0.000   0.000   0.000  0.0000  0.0000\n"
        "END\n"
    )
    monkeypatch.setattr(ra, "_check_tool", lambda name: None)
    monkeypatch.setattr(
        ra,
        "_write_desolvation_grids",
        lambda pqr_path, mol_name, work_dir, *a, **k: [
            (work_dir / f"{mol_name}{i}_born.dx").write_text("dx")
            or (work_dir / f"{mol_name}{i}_born.dx")
            for i in (0, 1)
        ],
    )

    seen_pqr_lines = []

    def make_fake_run(counts):
        calls = iter(counts)

        def fake_run(cmd, cwd, step):
            apbs_pqr = Path(cwd) / "_apbs_receptor.pqr"
            if apbs_pqr.exists():
                seen_pqr_lines.append(
                    [l for l in apbs_pqr.read_text().splitlines() if l.startswith("ATOM")]
                )
            level = 0 if "coarse" in step else 1
            (Path(cwd) / f"receptor{level}.dx").write_text("dx")
            n = next(calls)
            stdout = (
                "Reading PQR-format atom data from _apbs_receptor.pqr.\n"
                + (f"  {n} atoms\n" if n is not None else "")
            )
            return CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        return fake_run

    # Equal counts on both coarse and fine runs succeed.
    monkeypatch.setattr(ra, "_run", make_fake_run([2, 2]))
    out = ra.run_apbs(pqr, "receptor", tmp_path, dime=33)
    assert len(out) == 4
    assert len(seen_pqr_lines) == 2
    assert all(len(l.split()) == 10 for l in seen_pqr_lines[0])

    # Mismatch on coarse raises RuntimeError.
    (tmp_path / "receptor_grids.key").unlink()
    monkeypatch.setattr(ra, "_run", make_fake_run([1, 2]))
    with pytest.raises(RuntimeError, match="parsed 1 atoms.*expected 2"):
        ra.run_apbs(pqr, "receptor", tmp_path, dime=33)

    # Mismatch on fine raises RuntimeError.
    monkeypatch.setattr(ra, "_run", make_fake_run([2, 1]))
    with pytest.raises(RuntimeError, match="parsed 1 atoms.*expected 2"):
        ra.run_apbs(pqr, "receptor", tmp_path, dime=33)

    # Missing atom count line raises RuntimeError.
    monkeypatch.setattr(ra, "_run", make_fake_run([None, 2]))
    with pytest.raises(RuntimeError, match="did not print a parsed atom count"):
        ra.run_apbs(pqr, "receptor", tmp_path, dime=33)


def test_fhpd_pdb_and_pqr_handle_four_char_resname_and_large_resid(tmp_path):
    lig = Molecule(
        name="ligand",
        atoms=[
            Atom(
                index=0,
                name="1HG2",
                residue_name="NTHR",
                residue_index=12345,
                chain="B",
                x=-150.123,
                y=-100.123,
                z=-200.456,
                charge=0.25,
                radius=1.7,
            ),
            Atom(
                index=1,
                name="CA",
                residue_name="CLYS",
                residue_index=12346,
                chain="B",
                x=-148.123,
                y=-100.123,
                z=-200.456,
                charge=-0.25,
                radius=1.8,
            ),
        ],
    )
    write_mol_pqr(lig, tmp_path / "ligand.pqr")
    (tmp_path / "encounters.csv").write_text(
        "traj_id,step,x,y,z,q0,q1,q2,q3,n_pairs_satisfied,bridge_only\n"
        "0,10,-149.123,-100.123,-200.456,1.0,0.0,0.0,0.0,1,0\n"
    )
    out_dir = tmp_path / "fhpd"
    n_poses = write_fhpd(tmp_path, out_dir=out_dir)
    assert n_poses == 1

    pdb_lines = [
        l for l in (out_dir / "fhpd.pdb").read_text().splitlines() if l.startswith("ATOM")
    ]
    assert len(pdb_lines) == 2
    assert pdb_lines[0][17:20] == "NTH"
    assert pdb_lines[0][21] == "A"
    assert int(pdb_lines[0][22:26]) == 2346
    assert float(pdb_lines[0][30:38]) == pytest.approx(-150.123, abs=0.002)
    assert float(pdb_lines[0][38:46]) == pytest.approx(-100.123, abs=0.002)
    assert float(pdb_lines[0][46:54]) == pytest.approx(-200.456, abs=0.002)

    pqr_out = parse_pqr(out_dir / "fhpd_00001.pqr")
    assert len(pqr_out.atoms) == 2
    assert np.allclose(
        pqr_out.atoms[0].position, [-150.123, -100.123, -200.456], atol=0.002
    )

    # Preserve explicit chain letter and wrap negative resid <= -1000 in fhpd.pdb.
    chain_dir = tmp_path / "chain_case"
    chain_dir.mkdir()
    (chain_dir / "ligand.pqr").write_text(
        "ATOM      1 1HG2 NTHR B -1005  -150.123 -100.123 -200.456  0.2500  1.7000\n"
        "END\n"
    )
    (chain_dir / "encounters.csv").write_text(
        "traj_id,step,x,y,z,q0,q1,q2,q3,n_pairs_satisfied,bridge_only\n"
        "0,5,-150.123,-100.123,-200.456,1.0,0.0,0.0,0.0,1,0\n"
    )
    chain_out = chain_dir / "fhpd"
    write_fhpd(chain_dir, out_dir=chain_out)
    clines = [
        l for l in (chain_out / "fhpd.pdb").read_text().splitlines() if l.startswith("ATOM")
    ]
    assert len(clines) == 1
    assert clines[0][21] == "B"
    assert -999 <= int(clines[0][22:26]) <= 9999
    assert float(clines[0][30:38]) == pytest.approx(-150.123, abs=0.002)


@pytest.mark.skipif(shutil.which("apbs") is None, reason="apbs not in PATH")
def test_live_apbs_parses_over_10000_atoms(tmp_path):
    n_physical = 10005
    atoms = [
        PQRAtom(
            serial=i + 1,
            name="CA",
            resname="ALA",
            resid=(i // 10) + 1,
            x=float((i % 25) - 12),
            y=float(((i // 25) % 25) - 12),
            z=float((i // 625) - 8),
            charge=0.01 if i % 2 == 0 else -0.01,
            radius=1.5,
        )
        for i in range(n_physical)
    ]
    atoms = inject_gho(atoms)
    p = tmp_path / "receptor.pqr"
    write_surface_pqr(atoms, p)
    dx = ra.run_apbs(p, "receptor", tmp_path, dime=33)
    assert len(dx) == 4
    assert all(f.exists() for f in dx)
