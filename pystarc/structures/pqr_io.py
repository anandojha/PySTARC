"""
PQR file input and output for PySTARC.

This module provides the single canonical PQR parser used by all library code
and example scripts.

It handles several variations of the PQR format. Both ATOM and HETATM records
are read. The chain identifier at PDB column 22 is optional, so files with or
without a chain column are both supported. Collapsed spacing between adjacent
numeric fields is tolerated through the whitespace fallback, for example a
negative x coordinate that runs into the space before y, or only a single space
separating the charge from the radius. A trailing element symbol is captured
when present. Four-character Amber residue names that extend into the chain
column, such as NTHR or CLYS, are handled. Blank lines and lines beginning with
REMARK or END are skipped.

The public interface consists of four pieces. PQRRecord is a dataclass holding
all eleven PQR fields plus the element symbol. parse_pqr_records returns a list
of PQRRecord objects and is the single source of truth for parsing. parse_pqr
returns a Molecule and is a backward-compatible wrapper. write_pqr writes a
Molecule out as a PQR file.

The parsing strategy is to try strict PDB-column parsing first, then fall back
to a whitespace split with chain-column auto-detection whenever the strict
parse fails. Lines that both modes reject are skipped silently, matching the
behavior of the earlier parser.
"""

from __future__ import annotations
from pystarc.structures.molecules import Atom, Molecule
from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path
import math
import re

_GLUED_NEG_FLOAT_RE = re.compile(r"(?<=\d)(?=-\d+\.\d+)")
_GLUED_NEG_NUM_RE = re.compile(
    r"(?<=\d)(?=-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_GLUED_RES_RESID_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]{2,3}?)(-?\d{4,})$")
_GLUED_RES_CHAIN_RESID_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9]{2,3}?)([A-Za-z])(-?\d{4,})$"
)


def _match_record_type(line: str) -> Optional[str]:
    """Return 'HETATM' or 'ATOM' when line begins with a valid record tag."""
    for rec in ("HETATM", "ATOM"):
        if line.startswith(rec):
            rest = line[len(rec) :]
            if not rest or rest[0].isspace() or rest[0].isdigit():
                return rec
    return None


# The public data type returned by the parser.
@dataclass
class PQRRecord:
    """A single atom record parsed from a PQR file.

    It holds the eleven standard PQR fields together with an optional trailing
    element symbol.
    """

    record_type: str
    serial: int
    name: str
    resname: str
    chain: str
    resid: int
    x: float
    y: float
    z: float
    charge: float
    radius: float
    element: str = ""


# The primary parser and single source of truth for reading PQR files.
def parse_pqr_records(path: str | Path) -> List[PQRRecord]:
    """Parse a PQR file into a list of PQRRecord objects.

    This reads the file line by line, skips blank lines and REMARK or END
    records, and keeps only ATOM and HETATM records, named by the start of the
    line so that a record written with single spaces (ATOM 1 N ...) is kept.
    Each kept line is parsed first by the strict column parser and then, if
    that fails, by the whitespace fallback. Lines that both parsers reject are
    skipped.
    """
    path = Path(path)
    records: List[PQRRecord] = []
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("REMARK") or stripped.startswith("END"):
                continue
            record_type = _match_record_type(line)
            if record_type is None:
                continue
            rec = _parse_strict(line, record_type)
            if rec is None:
                rec = _parse_whitespace(line, record_type)
            if rec is not None:
                records.append(rec)
    return records


# Strict parser based on the fixed PDB column positions.
def _coord_boundary_split(left_field: str, right_field: str) -> bool:
    """True when one coordinate crosses the boundary between two 8-char slices."""
    if not left_field or not right_field:
        return False
    left, right = left_field[-1], right_field[0]
    if not ((left.isdigit() or left == ".") and (right.isdigit() or right == ".")):
        return False
    return not ("." in left_field and "." in right_field)


def _parse_strict(line: str, record_type: str) -> Optional[PQRRecord]:
    """Parse one PQR line from fixed PDB column ranges.

    Returns None when the line is short, any column boundary moves from
    overflowed serials, residue numbers, or coordinates, or a numeric field
    fails to convert.
    """
    if (
        len(line) < 54
        or (record_type == "ATOM" and line[4:6].strip())
        or line[11:12].strip()
        or line[26:27].isdigit()
        or line[27:30].strip()
        or line[54:55].strip()
    ):
        return None
    if line[21:22].strip() and (line[21] == "-" or line[21].isdigit()):
        if not line[22:23].isspace() and _is_int(line[21:26].strip()):
            return None
    xs, ys, zs = line[30:38], line[38:46], line[46:54]
    if _coord_boundary_split(xs, ys) or _coord_boundary_split(ys, zs):
        return None
    try:
        serial = int(line[6:11])
        name = line[12:16].strip()
        resname = line[16:21].strip()
        if not name or not resname:
            return None
        chain = line[21:22].strip()
        resid = int(line[22:26])
        if len(xs.split()) != 1 or len(ys.split()) != 1 or len(zs.split()) != 1:
            return None
        x = float(xs)
        y = float(ys)
        z = float(zs)
        tail = line[54:].split()
        if len(tail) < 2:
            return None
        charge = float(tail[0])
        radius = float(tail[1])
        element = tail[2] if len(tail) >= 3 else ""
        return PQRRecord(
            record_type=record_type,
            serial=serial,
            name=name,
            resname=resname,
            chain=chain,
            resid=resid,
            x=x,
            y=y,
            z=z,
            charge=charge,
            radius=radius,
            element=element,
        )
    except (ValueError, IndexError):
        return None


# Whitespace fallback parser for lines outside fixed PDB columns.
def _parse_whitespace(line: str, record_type: str) -> Optional[PQRRecord]:
    """Parse one PQR line by splitting on whitespace and parsing an optional chain column."""
    parts = line.split()
    if not parts:
        return None
    if parts[0].startswith(record_type) and len(parts[0]) > len(record_type):
        suffix = parts[0][len(record_type) :]
        if suffix.isdigit():
            parts = [record_type, suffix] + parts[1:]
    if parts[0] != record_type:
        return None
    if len(parts) > 3:
        tail_parts: List[str] = list(_GLUED_NEG_FLOAT_RE.split(parts[3]))
        for tok in parts[4:]:
            tail_parts.extend(_GLUED_NEG_NUM_RE.split(tok))
        parts = parts[:3] + tail_parts
    # Split resname merged with resid (or resname+chain+resid) when 5 numeric fields sit at parts[4:9].
    if (
        len(parts) in (9, 10)
        and all(_is_finite_float(p) for p in parts[4:9])
        and (len(parts) == 9 or not _is_finite_float(parts[9]))
    ):
        m_rcr = _GLUED_RES_CHAIN_RESID_RE.match(parts[3])
        m_rr = _GLUED_RES_RESID_RE.match(parts[3])
        if m_rr is not None:
            parts = parts[:3] + [m_rr.group(1), m_rr.group(2)] + parts[4:]
        elif m_rcr is not None:
            parts = (
                parts[:3]
                + [m_rcr.group(1), m_rcr.group(2), m_rcr.group(3)]
                + parts[4:]
            )
    # Split chain letter merged with resid (e.g. A10005) when 5 numeric fields sit at parts[5:10].
    if (
        len(parts) in (10, 11)
        and all(_is_finite_float(p) for p in parts[5:10])
        and (len(parts) == 10 or not _is_finite_float(parts[10]))
        and not _is_int(parts[4])
        and len(parts[4]) >= 2
        and parts[4][0].isalpha()
        and _is_int(parts[4][1:])
    ):
        parts = parts[:4] + [parts[4][0], parts[4][1:]] + parts[5:]
    if len(parts) < 10:
        return None
    try:
        if (
            len(parts) >= 11
            and _is_int(parts[5])
            and all(_is_finite_float(p) for p in parts[6:11])
        ):
            chain = parts[4]
            resid = int(parts[5])
            off = 6
        elif _is_int(parts[4]):
            chain = ""
            resid = int(parts[4])
            off = 5
        else:
            return None
        serial = int(parts[1]) if _is_int(parts[1]) else 0
        name = parts[2]
        resname = parts[3]
        x = float(parts[off])
        y = float(parts[off + 1])
        z = float(parts[off + 2])
        charge = float(parts[off + 3])
        radius = float(parts[off + 4])
        element = parts[off + 5] if len(parts) > off + 5 else ""
        return PQRRecord(
            record_type=record_type,
            serial=serial,
            name=name,
            resname=resname,
            chain=chain,
            resid=resid,
            x=x,
            y=y,
            z=z,
            charge=charge,
            radius=radius,
            element=element,
        )
    except (ValueError, IndexError):
        return None


def _is_int(s: str) -> bool:
    """Return True if the string can be converted to an integer."""
    try:
        int(s)
        return True
    except ValueError:
        return False


def _is_finite_float(s: str) -> bool:
    """Return True when the string converts to a finite float."""
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def _sep_coord(v: float) -> str:
    """Format a coordinate with at least one leading space."""
    s = f"{v:8.3f}"
    return s if s.startswith(" ") else " " + s


# Backward-compatible parser that returns a Molecule.
def parse_pqr(path: str | Path) -> Molecule:
    """Parse a PQR file into a Molecule.

    This keeps the original signature for existing callers. Callers that need
    the chain identifier, element symbol, or record type should use
    parse_pqr_records instead. Atoms with no chain are assigned chain "A".
    """
    path = Path(path)
    mol = Molecule(name=path.stem)
    for i, rec in enumerate(parse_pqr_records(path)):
        mol.atoms.append(
            Atom(
                index=i,
                name=rec.name,
                residue_name=rec.resname,
                residue_index=rec.resid,
                chain=rec.chain or "A",
                x=rec.x,
                y=rec.y,
                z=rec.z,
                charge=rec.charge,
                radius=rec.radius,
            )
        )
    return mol


def write_pqr(mol: Molecule, path: str | Path) -> None:
    """Write a Molecule to a .pqr file.

    The output begins with a REMARK header naming the molecule, followed by one
    ATOM record per atom with its name, residue name, residue index, Cartesian
    coordinates in angstrom, charge, and radius, and closes with an END line.
    Atoms with an empty name or residue name are written as "X" and "UNK".
    """
    path = Path(path)
    with open(path, "w") as fh:
        fh.write(f"REMARK  Generated by PySTARC  molecule={mol.name}\n")
        for i, a in enumerate(mol.atoms):
            name = (a.name or "").strip() or "X"
            resname = (a.residue_name or "").strip() or "UNK"
            fh.write(
                f"ATOM  {i+1:5d} {name:<4s} {resname:<4s} "
                f"{a.residue_index:4d}    "
                f"{a.x:8.3f}{_sep_coord(a.y)}{_sep_coord(a.z)}  "
                f"{a.charge:7.4f} {a.radius:6.4f}\n"
            )
        fh.write("END\n")
