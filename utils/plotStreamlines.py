#!/usr/bin/env python3
"""
plotStreamlines.py - streamlines of an OpenFOAM velocity field on a cross-section plane.

Usage (run in an OpenFOAM case directory; writes <field without dots>.png, e.g. Uair.png)::

    plotStreamlines.py U.air                               # black lines, latest time
    plotStreamlines.py U.air --color --vectors             # coloured by |U.air|, with vectors
    plotStreamlines.py U.particles --color k               # coloured by k.particles / k.air
    plotStreamlines.py U.air --color alpha.particles       # coloured by any field of the step
    plotStreamlines.py U --plane xz --origin 0 0.2 0       # named plane through a point
    plotStreamlines.py U --normal 1 0 1 --origin 0 0 0.1   # arbitrary plane (point + normal)

Only numpy, scipy and matplotlib are needed; mesh and fields are read directly
(ascii or binary), no ParaView or OpenFOAM installation is required.

Settings: style and layout heuristics are read from plotStreamlines node in utils.cfg next to this
script (then from --config FILE, which needs only the keys to change; --print-config shows
all settings with their documentation).  All sizes are relative: [L] fractions of the
characteristic length L = sqrt(area) of the cross-section, [em] multiples of the font size.
Class diagrams: doc/plotStreamlines_uml.md.

How the streamlines are built
-----------------------------
1.  Cross-section: the polyMesh (any polyhedral cells) is cut by the plane.  Every cut
    cell becomes an exact polygon; cut boundary faces become boundary segments, tagged
    with their patch (walls = impermeable, other patches = inlets/outlets).
2.  Velocity on the section: in-plane components, piecewise linear on a triangulation of
    the polygons (cell values at the centroids, averaged values at the polygon vertices,
    boundary-condition values on inlets/outlets, no wall-normal velocity on walls).
3.  Stream function psi: least-squares fit  (d psi/d s2, -d psi/d s1) ~ (u1, u2),  with psi
    constant along every wall.  This is the divergence-free part of the in-plane
    velocity; the size of the remaining (non-solenoidal) part is reported.
4.  Streamlines are iso-lines of psi at equally spaced levels, therefore
      * the flux between two neighbouring streamlines is the same everywhere, so their
        offset is  delta_psi / |U|:  line density is proportional to the velocity;
      * every streamline is either a closed curve or runs from boundary to boundary
        (iso-lines of a continuous function cannot end inside the domain, and - psi
        being constant on walls - they cannot end on a wall either, only on openings).
5.  Optional black velocity vectors (length proportional to |U|) start on the
    streamlines and are placed by a greedy, collision-checked layout: no two arrows
    intersect, arrows follow their streamline and are spread evenly.

Colouring: black (default), or any field of the time step (--color FIELD: scalars by
value, vectors by magnitude; units taken from the field's dimensions); --color alone
colours by the magnitude of the plotted velocity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field as dataclass_field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

# Numerical tolerances (relative to the characteristic length of the section) - not settings
PLANE_DEGENERACY_TOLERANCE = 1e-9      # mesh points closer to the plane are nudged off it
ON_BOUNDARY_TOLERANCE = 1e-7           # a point this close to a boundary segment lies on it
CONFIG_FILE_NAME = "utils.cfg"   # shared settings file looked up next to this script

FIELD_FILE_COMPONENTS = {"scalar": 1, "label": 1, "vector": 3, "sphericalTensor": 1,
                         "symmTensor": 6, "tensor": 9}
NAMED_PLANES = {  # name -> (first in-plane axis, second in-plane axis)
    "xy": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "xz": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "yz": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}
BLACK_COLOR = "black"                  # --color black: no colouring (same as no --color)
VELOCITY_MAGNITUDE_COLOR = "magnitude" # --color magnitude: same as --color without a name


# --------------------------------------------------------------------------------------
# Settings (defaults below; overridden by plotStreamlines.cfg.json and --config files)
#
# Size convention - nothing is an absolute size except where stated:
#   [L]   fraction of the characteristic length L of the cross-section (sqrt of its area);
#         used for everything drawn in the plot: line widths, arrows, spacings, fonts
#   [em]  multiple of the font size; used for text layout (margins, gaps)
#   [-]   dimensionless (counts, ratios, angles, percentiles)
# --------------------------------------------------------------------------------------

def setting(default, doc: str):
    """Dataclass field with a documentation string (shown in the cfg file)."""
    if isinstance(default, (list, tuple)):
        return dataclass_field(default_factory=lambda: list(default), metadata={"doc": doc})
    return dataclass_field(default=default, metadata={"doc": doc})


class ConfigError(ValueError):
    """Invalid settings file."""


@dataclass
class FigureSettings:
    """Paper size and typography."""
    domain_length_inches: float = setting(5.0, "[in] paper size of the characteristic length L")
    max_side_inches: float = setting(16.0, "[in] upper limit for the longer side of the plot")
    dpi: int = setting(200, "[-] resolution of the written image")
    font_size: float = setting(0.0222, "[L] base font size (details text, vector key)")
    min_font_size_pt: float = setting(6.0, "[pt] readability floor for the base font size")
    title_font_scale: float = setting(1.25, "[-] title font size / base font size")
    axis_font_scale: float = setting(1.25, "[-] axis labels and tick labels / base font size")
    line_spacing: float = setting(1.35, "[-] line spacing of the detail text")
    margin_left_em: float = setting(8.1, "[em] space for the vertical axis labels")
    margin_right_em: float = setting(2.7, "[em] right margin")
    margin_bottom_em: float = setting(5.9, "[em] space for the horizontal axis labels")
    title_offset_em: float = setting(1.1, "[em] distance of the title from the top edge")
    title_gap_em: float = setting(2.1, "[em] distance from the title to the detail text")
    text_gap_em: float = setting(3.5, "[em] distance from the detail text to the plot")
    colorbar_gap_em: float = setting(1.8, "[em] gap between plot and colour bar")
    colorbar_width_em: float = setting(1.8, "[em] width of the colour bar")
    colorbar_label_em: float = setting(8.6, "[em] space for colour-bar ticks and label")
    vector_key_em: float = setting(3.2, "[em] extra bottom space for the vector key")
    vector_key_offset_em: float = setting(2.0, "[em] height of the vector key above the bottom")
    min_width_em: float = setting(54.0, "[em] minimal figure width (room for the title)")
    axes_padding: float = setting(0.02, "[L] white space between the section and the axes")


@dataclass
class StreamlineSettings:
    """Streamline count and style."""
    count: int = setting(40, "[-] number of equal-flux levels (command line: --lines)")
    line_width: float = setting(0.00222, "[L] width of black streamlines")
    colored_width_scale: float = setting(1.5, "[-] width of coloured streamlines / line_width")
    min_length: float = setting(0.01, "[L] shorter streamline fragments are not drawn")
    colormap: str = setting("viridis", "matplotlib colour map for coloured streamlines")


@dataclass
class BoundarySettings:
    """Section outline and which patches are treated as impermeable walls."""
    wall_width: float = setting(0.0039, "[L] line width of walls")
    opening_width: float = setting(0.0039, "[L] line width of inlets/outlets")
    wall_color: str = setting("black", "colour of walls")
    opening_color: str = setting("#d62728", "colour of inlets/outlets (non-wall patches)")
    fill_color: str = setting("#f4f4f4", "background colour of the section")
    impermeable_patch_types: list = setting(
        ["wall", "symmetryPlane", "symmetry", "empty", "wedge"],
        "patch types without flow through them (psi constant along them)")
    impermeable_velocity_conditions: list = setting(
        ["noSlip", "slip", "partialSlip", "JohnsonJacksonParticleSlip"],
        "velocity boundary conditions that make any patch impermeable")


@dataclass
class VectorSettings:
    """Velocity vectors (--vectors): size and layout heuristics."""
    reference_percentiles: list = setting(
        [80.0, 90.0, 95.0, 98.0, 99.5],
        "[-] area-weighted |U| percentiles tried as reference speed (best layout wins)")
    reference_length: float = setting(0.10, "[L] arrow length at the reference speed")
    shaft_width: float = setting(0.0036, "[L] arrow shaft width")
    head_width: float = setting(3.2, "[-] arrow head width / shaft width")
    head_length: float = setting(3.6, "[-] arrow head length / shaft width")
    head_axis_length: float = setting(3.2, "[-] head length at the shaft / shaft width")
    shrink_below_heads: float = setting(2.0, "[-] arrows shorter than this many head lengths "
                                             "are scaled down as a whole")
    min_length: float = setting(0.014, "[L] shorter arrows (very slow flow) are not drawn")
    spacing: float = setting(0.09, "[L] arc-length distance of candidate positions on a line")
    min_centre_distance: float = setting(0.07, "[L] minimal distance between arrow midpoints")
    clearance: float = setting(0.006, "[L] minimal gap between the outlines of two arrows")
    max_angle_deg: float = setting(10.0, "[deg] max. angle between velocity and streamline")
    max_tip_offset: float = setting(0.12, "[-] max. tip distance from the streamline / arrow "
                                          "length")
    halo_width: float = setting(0.0044, "[L] white outline separating arrows from lines")


@dataclass
class NumericsSettings:
    """Smoothing of the stream function before contouring (cost vs. smoothness)."""
    refined_triangle_budget: int = setting(600_000, "[-] max. triangles after refinement")
    max_refinement_level: int = setting(3, "[-] refinement levels (each splits triangles in 4)")
    smooth_interpolation_node_limit: int = setting(
        200_000, "[-] above this node count the cheaper 'geom' cubic interpolation is used")


@dataclass
class PlotSettings:
    """All settings; defaults are overridden by JSON files (see load)."""
    figure: FigureSettings = dataclass_field(default_factory=FigureSettings)
    streamlines: StreamlineSettings = dataclass_field(default_factory=StreamlineSettings)
    boundaries: BoundarySettings = dataclass_field(default_factory=BoundarySettings)
    vectors: VectorSettings = dataclass_field(default_factory=VectorSettings)
    numerics: NumericsSettings = dataclass_field(default_factory=NumericsSettings)

    @classmethod
    def default_file(cls) -> Path:
        return Path(__file__).resolve().with_name(CONFIG_FILE_NAME)

    @classmethod
    def load(cls, paths: Sequence[Path]) -> "PlotSettings":
        """Defaults, overridden by each existing file in turn (later files win)."""
        settings = cls()
        for path in paths:
            try:
                data = json.loads(Path(path).read_text())
            except json.JSONDecodeError as error:
                raise ConfigError(f"{path}: invalid JSON ({error})") from None
            if "plotStreamlines" in data:
                data = data["plotStreamlines"]
                if not isinstance(data, dict):
                    raise ConfigError(f"{path}: 'plotStreamlines' must be a settings group")
            settings.merge(data, str(path))
            log(f"settings read from {path}")
        return settings

    def merge(self, data: dict, source: str = "settings") -> None:
        """Apply {group: {key: value}}; keys starting with '_' are comments."""
        groups = {f.name: getattr(self, f.name) for f in fields(self)}
        for group_name, values in data.items():
            if group_name.startswith("_"):
                continue
            if group_name not in groups or not isinstance(values, dict):
                raise ConfigError(f"{source}: unknown settings group '{group_name}' "
                                  f"(valid: {', '.join(groups)})")
            group = groups[group_name]
            known = {f.name: f for f in fields(group)}
            for key, value in values.items():
                if key.startswith("_"):
                    continue
                if key not in known:
                    raise ConfigError(f"{source}: unknown setting '{group_name}.{key}' "
                                      f"(valid: {', '.join(known)})")
                setattr(group, key, self._checked(value, getattr(group, key),
                                                  f"{source}: {group_name}.{key}"))

    @staticmethod
    def _checked(value, default, name: str):
        if isinstance(default, bool) or isinstance(value, bool):
            raise ConfigError(f"{name}: boolean values are not supported")
        if isinstance(default, int):
            if isinstance(value, int):
                return value
        elif isinstance(default, float):
            if isinstance(value, (int, float)):
                return float(value)
        elif isinstance(default, str):
            if isinstance(value, str):
                return value
        elif isinstance(default, list):
            if isinstance(value, list):
                return value
        raise ConfigError(f"{name}: expected {type(default).__name__}, got {value!r}")

    def to_json(self, with_docs: bool = True) -> str:
        """The settings as JSON; with_docs adds a '_doc' entry to every group."""
        data: Dict[str, dict] = {}
        if with_docs:
            data["_doc"] = {
                "[L]": "fraction of the characteristic length L of the cross-section "
                       "(square root of its area); used for everything drawn in the plot",
                "[em]": "multiple of the font size; used for text layout",
                "[-]": "dimensionless",
                "keys": "keys starting with '_' are comments; missing keys keep the defaults"}
        for group_field in fields(self):
            group = getattr(self, group_field.name)
            values: Dict[str, object] = {}
            if with_docs:
                values["_doc"] = {f.name: f.metadata.get("doc", "") for f in fields(group)}
            values.update({f.name: getattr(group, f.name) for f in fields(group)})
            data[group_field.name] = values
        return json.dumps(data, indent=2) + "\n"


def log(message: str) -> None:
    """Progress and diagnostics go to stderr (stdout stays clean, e.g. for --print-config)."""
    print(f"plotStreamlines: {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------
# OpenFOAM file reading
# --------------------------------------------------------------------------------------

class FoamFormatError(RuntimeError):
    """Raised when an OpenFOAM file cannot be understood."""


class FoamFileReader:
    """Cursor-based reader for OpenFOAM files in ascii or binary format.

    Understands the FoamFile header, (compact) lists, and the internalField /
    boundaryField layout of volume fields including binary lists embedded in
    boundary-patch dictionaries.
    """

    _DELIMITERS = b"(){};[]"
    _WHITESPACE = b" \t\r\n\f\v"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = self.path.read_bytes()
        self.pos = 0
        self.header = self._read_header()
        self.is_binary = self.header.get("format", "ascii") == "binary"
        arch = self.header.get("arch", "")
        self.label_bytes = 8 if "label=64" in arch else 4
        self.scalar_bytes = 4 if "scalar=32" in arch else 8

    # ---- low-level tokenizer ---------------------------------------------------------
    def _skip_whitespace_and_comments(self) -> None:
        data, n = self.data, len(self.data)
        while self.pos < n:
            c = data[self.pos:self.pos + 1]
            if c in (b" ", b"\t", b"\r", b"\n", b"\f", b"\v"):
                self.pos += 1
            elif data.startswith(b"//", self.pos):
                end = data.find(b"\n", self.pos)
                self.pos = n if end < 0 else end + 1
            elif data.startswith(b"/*", self.pos):
                end = data.find(b"*/", self.pos + 2)
                self.pos = n if end < 0 else end + 2
            else:
                return

    def next_token(self) -> str:
        self._skip_whitespace_and_comments()
        if self.pos >= len(self.data):
            raise FoamFormatError(f"{self.path}: unexpected end of file")
        c = self.data[self.pos:self.pos + 1]
        if c in (b"(", b")", b"{", b"}", b";", b"[", b"]"):
            self.pos += 1
            return c.decode()
        if c == b'"':
            end = self.data.find(b'"', self.pos + 1)
            token = self.data[self.pos:end + 1]
            self.pos = end + 1
            return token.decode("latin1")
        start = self.pos
        while (self.pos < len(self.data) and self.data[self.pos] not in self._WHITESPACE
               and self.data[self.pos] not in self._DELIMITERS):
            self.pos += 1
        return self.data[start:self.pos].decode("latin1")

    def expect(self, expected: str) -> None:
        token = self.next_token()
        if token != expected:
            raise FoamFormatError(f"{self.path}: expected '{expected}', found '{token}'")

    # ---- header --------------------------------------------------------------------
    def _read_header(self) -> Dict[str, str]:
        start = self.data.find(b"FoamFile")
        if start < 0:
            raise FoamFormatError(f"{self.path}: no FoamFile header")
        self.pos = start + len(b"FoamFile")
        self.expect("{")
        header: Dict[str, str] = {}
        while True:
            key = self.next_token()
            if key == "}":
                return header
            words = []
            while (token := self.next_token()) != ";":
                words.append(token.strip('"'))
            header[key] = " ".join(words)

    # ---- lists -----------------------------------------------------------------------
    def read_list(self, element_type: str) -> np.ndarray:
        """Read '<N>(...)' (or 'N{value}') at the cursor; returns an (N,) or (N,ncomp) array."""
        ncomp = FIELD_FILE_COMPONENTS.get(element_type)
        if ncomp is None:
            raise FoamFormatError(f"{self.path}: unsupported list type '{element_type}'")
        is_label = element_type == "label"
        count = int(self.next_token())
        self._skip_whitespace_and_comments()
        opener = self.data[self.pos:self.pos + 1]
        if count == 0 and opener not in (b"(", b"{"):   # empty lists may be written as '0'
            return self._shape(np.zeros(0), 0, ncomp, is_label)
        if opener == b"{":  # uniform list shorthand  N{value}
            self.pos += 1
            value = self._read_ascii_value(ncomp)
            self.expect("}")
            return self._shape(np.tile(value, count), count, ncomp, is_label)
        if opener != b"(":
            raise FoamFormatError(f"{self.path}: expected '(' for list at byte {self.pos}")
        self.pos += 1
        if self.is_binary:
            array = self._read_binary_block(count * ncomp, is_label)
        else:
            array = self._read_ascii_block(count * ncomp)
        return self._shape(array, count, ncomp, is_label)

    @staticmethod
    def _shape(array: np.ndarray, count: int, ncomp: int, is_label: bool) -> np.ndarray:
        array = array.astype(np.int64 if is_label else np.float64)
        return array.reshape(count, ncomp) if ncomp > 1 else array.reshape(count)

    def _read_binary_block(self, n_values: int, is_label: bool) -> np.ndarray:
        preferred = self.label_bytes if is_label else self.scalar_bytes
        for size in (preferred, 12 - preferred):  # fall back to the other width (4 <-> 8)
            end = self.pos + n_values * size
            if self.data[end:end + 1] == b")":
                kind = "i" if is_label else "f"
                array = np.frombuffer(self.data, dtype=f"<{kind}{size}", count=n_values,
                                      offset=self.pos)
                self.pos = end + 1
                return array
        raise FoamFormatError(f"{self.path}: binary list of {n_values} values is malformed")

    def _read_ascii_block(self, n_values: int) -> np.ndarray:
        end = self._after_matching_parenthesis(self.pos)
        body = self.data[self.pos:end - 1].replace(b"(", b" ").replace(b")", b" ")
        self.pos = end
        array = np.array(body.split(), dtype=np.float64)
        if array.size != n_values:
            raise FoamFormatError(f"{self.path}: expected {n_values} values, read {array.size}")
        return array

    def _read_ascii_value(self, ncomp: int) -> np.ndarray:
        if ncomp == 1:
            return np.array([float(self.next_token())])
        self.expect("(")
        values = [float(self.next_token()) for _ in range(ncomp)]
        self.expect(")")
        return np.array(values)

    def read_face_list(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read 'faces' as (offsets, point labels) for faceList and faceCompactList."""
        if self.header.get("class") == "faceCompactList":
            offsets = self.read_list("label")
            labels = self.read_list("label")
            return offsets, labels
        count = int(self.next_token())
        self.expect("(")
        if self.is_binary:
            raise FoamFormatError(f"{self.path}: binary faceList is not supported")
        start, self.pos = self.pos, self._after_matching_parenthesis(self.pos)
        body = self.data[start:self.pos - 1].decode("latin1")
        sizes, labels = [], []
        for size, items in re.findall(r"(\d+)\s*\(([^)]*)\)", body):
            sizes.append(int(size))
            labels.extend(int(v) for v in items.split())
        if len(sizes) != count:
            raise FoamFormatError(f"{self.path}: expected {count} faces, read {len(sizes)}")
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        return offsets, np.asarray(labels, dtype=np.int64)

    def _after_matching_parenthesis(self, start: int) -> int:
        """Index just after the ')' closing a list whose '(' precedes `start`."""
        depth, i, data = 1, start, self.data
        while depth:
            j_open, j_close = data.find(b"(", i), data.find(b")", i)
            if j_close < 0:
                raise FoamFormatError(f"{self.path}: unterminated ascii list")
            if 0 <= j_open < j_close:
                depth, i = depth + 1, j_open + 1
            else:
                depth, i = depth - 1, j_close + 1
        return i

    # ---- fields ----------------------------------------------------------------------
    def read_internal_field(self, n_cells: int) -> Tuple[np.ndarray, str]:
        """Return (cell values, value type) of a volume field."""
        self.pos = self._find_keyword(b"internalField")
        kind = self.next_token()
        if kind == "uniform":
            ncomp = self._peek_component_count()
            value = self._read_ascii_value(ncomp)
            value_type = {1: "scalar", 3: "vector", 6: "symmTensor", 9: "tensor"}.get(ncomp, "")
            array = np.tile(value, (n_cells, 1)) if ncomp > 1 else np.full(n_cells, value[0])
            self.expect(";")
            return array, value_type
        if kind != "nonuniform":
            raise FoamFormatError(f"{self.path}: unsupported internalField '{kind}'")
        value_type = self._list_element_type(self.next_token())
        array = self.read_list(value_type)
        self.expect(";")
        if len(array) != n_cells:
            raise FoamFormatError(f"{self.path}: {len(array)} values for {n_cells} cells")
        return array, value_type

    def read_dimensions(self) -> Optional[List[float]]:
        """Exponents of [kg m s K mol A cd] from the 'dimensions' entry (None if absent)."""
        try:
            self.pos = self._find_keyword(b"dimensions")
            self.expect("[")
            exponents = []
            while (token := self.next_token()) != "]":
                exponents.append(float(token))
            return exponents
        except (FoamFormatError, ValueError):
            return None

    def read_boundary_values(self, patch_names: Sequence[str]) -> Dict[str, dict]:
        """Return {patch: {'type': str, 'value': ndarray|None}} (best effort)."""
        self.pos = self._find_keyword(b"boundaryField", after=self.pos)
        self.expect("{")
        result: Dict[str, dict] = {}
        while (name := self.next_token()) != "}":
            if name.startswith("#"):
                self.next_token()
                continue
            self.expect("{")
            entries = self._read_patch_dict()
            name = name.strip('"')
            targets = [name] if name in patch_names else \
                [p for p in patch_names if self._pattern_matches(name, p) and p not in result]
            for target in targets:
                result[target] = entries
        return result

    @staticmethod
    def _pattern_matches(pattern: str, patch_name: str) -> bool:
        """Patch entries may be regular expressions, e.g. "(inlet|outlet)"."""
        try:
            return re.fullmatch(pattern, patch_name) is not None
        except re.error:
            return False

    def _read_patch_dict(self) -> dict:
        entries: dict = {"type": None, "value": None}
        while (key := self.next_token()) != "}":
            if key.startswith("#"):
                self.next_token()
                continue
            value = self._read_entry_value()
            if key == "type" and isinstance(value, str):
                entries["type"] = value
            elif key == "value" and isinstance(value, np.ndarray):
                entries["value"] = value
        return entries

    def _read_entry_value(self):
        """Read the value of one dictionary entry up to its ';' (or a sub-dictionary)."""
        token = self.next_token()
        if token == "{":
            self._skip_dictionary()
            return None
        if token == "uniform":
            value = self._read_ascii_value(self._peek_component_count())
            self._skip_until_semicolon()
            return value[None, :] if value.size > 1 else value
        if token == "nonuniform":
            array = self.read_list(self._list_element_type(self.next_token()))
            self._skip_until_semicolon()
            return array
        if token == ";":
            return None
        self._skip_until_semicolon(already_read=token)
        return token

    def _skip_until_semicolon(self, already_read: Optional[str] = None) -> None:
        depth = 1 if already_read == "(" else 0
        while True:
            token = self.next_token()
            if token == "(":
                depth += 1
            elif token == ")":
                depth -= 1
            elif token == "{":
                self._skip_dictionary()
            elif token == ";" and depth <= 0:
                return

    def _skip_dictionary(self) -> None:
        while (key := self.next_token()) != "}":
            if key.startswith("#"):
                self.next_token()
                continue
            self._read_entry_value()

    def _peek_component_count(self) -> int:
        self._skip_whitespace_and_comments()
        if self.data[self.pos:self.pos + 1] != b"(":
            return 1
        end = self.data.find(b")", self.pos)
        return len(self.data[self.pos + 1:end].split())

    def _list_element_type(self, token: str) -> str:
        match = re.fullmatch(r"List<(\w+)>", token)
        if not match:
            raise FoamFormatError(f"{self.path}: unexpected list type '{token}'")
        return match.group(1)

    def _find_keyword(self, keyword: bytes, after: int = 0) -> int:
        for match in re.finditer(rb"(^|[\s;}])" + re.escape(keyword) + rb"[\s]", self.data[after:],
                                 flags=re.M):
            return after + match.end()
        raise FoamFormatError(f"{self.path}: keyword '{keyword.decode()}' not found")


@dataclass
class BoundaryPatch:
    name: str
    patch_type: str
    start_face: int
    n_faces: int
    velocity_condition: str = ""      # boundary condition type of the plotted velocity
    is_impermeable: bool = False      # no flow through the patch (see classified)

    def classified(self, velocity_condition: str, rules: "BoundarySettings") -> "BoundaryPatch":
        """Copy with the velocity condition and the impermeability decided by `rules`."""
        impermeable = (self.patch_type in rules.impermeable_patch_types
                       or velocity_condition in rules.impermeable_velocity_conditions)
        return replace(self, velocity_condition=velocity_condition, is_impermeable=impermeable)


class PolyMesh:
    """OpenFOAM polyMesh: points, faces (compact storage), owner, neighbour, patches."""

    def __init__(self, case_dir: Path):
        mesh_dir = Path(case_dir) / "constant" / "polyMesh"
        if not mesh_dir.is_dir():
            raise FileNotFoundError(f"no mesh found in {mesh_dir}")
        self.points = FoamFileReader(mesh_dir / "points").read_list("vector")
        self.face_offsets, self.face_labels = FoamFileReader(mesh_dir / "faces").read_face_list()
        self.owner = FoamFileReader(mesh_dir / "owner").read_list("label")
        self.neighbour = FoamFileReader(mesh_dir / "neighbour").read_list("label")
        self.patches = self._read_boundary(mesh_dir / "boundary")
        self.n_internal_faces = len(self.neighbour)
        self.n_faces = len(self.face_offsets) - 1
        self.n_cells = int(max(self.owner.max(), self.neighbour.max(initial=-1))) + 1
        self.face_patch = np.full(self.n_faces, -1, dtype=np.int64)
        for index, patch in enumerate(self.patches):
            self.face_patch[patch.start_face:patch.start_face + patch.n_faces] = index

    @staticmethod
    def _read_boundary(path: Path) -> List[BoundaryPatch]:
        reader = FoamFileReader(path)
        count = int(reader.next_token())
        reader.expect("(")
        patches = []
        for _ in range(count):
            name = reader.next_token()
            reader.expect("{")
            entries: Dict[str, str] = {}
            while (key := reader.next_token()) != "}":
                words = []
                while (token := reader.next_token()) != ";":
                    words.append(token)
                entries[key] = " ".join(words)
            patch = BoundaryPatch(name, entries.get("type", "patch"),
                                  int(entries["startFace"]), int(entries["nFaces"]))
            patches.append(patch.classified("", BoundarySettings()))
        return patches

    def face_points(self, face: int) -> np.ndarray:
        return self.face_labels[self.face_offsets[face]:self.face_offsets[face + 1]]

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)

    def empty_patch_normal(self) -> Optional[np.ndarray]:
        """Normal of the 'empty' patches of a 2D mesh (None for 3D meshes)."""
        for patch in self.patches:
            if patch.patch_type == "empty" and patch.n_faces:
                p = self.points[self.face_points(patch.start_face)]
                normal = np.cross(p[1] - p[0], p[2] - p[0])
                return normal / np.linalg.norm(normal)
        return None


@dataclass
class VolumeField:
    name: str
    cell_values: np.ndarray             # (n_cells,) or (n_cells, 3)
    boundary_face_values: np.ndarray    # (n_faces - n_internal, ncomp); NaN where unknown
    value_type: str
    boundary_conditions: Dict[str, str] = dataclass_field(default_factory=dict)  # patch -> type
    dimensions: Optional[List[float]] = None    # exponents of [kg m s K mol A cd]

    BASE_UNITS = ("kg", "m", "s", "K", "mol", "A", "cd")
    SUPERSCRIPTS = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")

    @property
    def n_components(self) -> int:
        return 1 if self.cell_values.ndim == 1 else self.cell_values.shape[1]

    @property
    def unit(self) -> str:
        """Unit string derived from the dimensions, e.g. 'm/s', 'm\u00b2/s\u00b2', 'kg/(m s\u00b2)'."""
        if not self.dimensions:
            return ""
        numerator, denominator = [], []
        for base, exponent in zip(self.BASE_UNITS, self.dimensions):
            if exponent == 0:
                continue
            power = abs(exponent)
            text = base if power == 1 else base + f"{power:g}".translate(self.SUPERSCRIPTS)
            (numerator if exponent > 0 else denominator).append(text)
        if not numerator and not denominator:
            return "-"
        result = " ".join(numerator) or "1"
        if denominator:
            result += "/" + (denominator[0] if len(denominator) == 1
                             else "(" + " ".join(denominator) + ")")
        return result


class CaseReader:
    """Access to time directories and volume fields of an OpenFOAM case."""

    def __init__(self, case_dir: Path):
        self.case_dir = Path(case_dir)
        self.mesh = PolyMesh(self.case_dir)

    def time_directories(self, field_name: str) -> List[str]:
        times = []
        for entry in self.case_dir.iterdir():
            try:
                value = float(entry.name)
            except ValueError:
                continue
            if (entry / field_name).is_file():
                times.append((value, entry.name))
        return [name for _, name in sorted(times)]

    def resolve_time(self, field_name: str, requested: str) -> str:
        times = self.time_directories(field_name)
        if not times:
            raise FileNotFoundError(f"field '{field_name}' not found in any time directory")
        if requested == "latest":
            return times[-1]
        matches = [t for t in times if math.isclose(float(t), float(requested), abs_tol=1e-12)]
        if not matches:
            raise FileNotFoundError(f"time '{requested}' not found for '{field_name}'; "
                                    f"available: {', '.join(times)}")
        return matches[0]

    def has_field(self, time: str, field_name: str) -> bool:
        return (self.case_dir / time / field_name).is_file()

    def read_field(self, time: str, field_name: str) -> VolumeField:
        mesh = self.mesh
        reader = FoamFileReader(self.case_dir / time / field_name)
        if reader.header.get("class", "").startswith("surface"):
            raise FoamFormatError(f"{field_name} is a face (surface) field, not a cell field")
        dimensions = reader.read_dimensions()
        cell_values, value_type = reader.read_internal_field(mesh.n_cells)
        ncomp = 1 if cell_values.ndim == 1 else cell_values.shape[1]
        n_boundary = mesh.n_faces - mesh.n_internal_faces
        boundary = np.full((n_boundary, ncomp), np.nan)
        try:
            patch_entries = reader.read_boundary_values([p.name for p in mesh.patches])
        except (FoamFormatError, ValueError, IndexError) as error:
            log(f"warning: boundary values of {field_name} not read ({error}); "
                f"using adjacent cell values")
            patch_entries = {}
        for patch in mesh.patches:
            if patch.n_faces == 0:
                continue
            entries = patch_entries.get(patch.name, {})
            rows = slice(patch.start_face - mesh.n_internal_faces,
                         patch.start_face - mesh.n_internal_faces + patch.n_faces)
            value = entries.get("value")
            if entries.get("type") == "noSlip":
                boundary[rows] = 0.0
            elif value is not None and len(value) in (1, patch.n_faces):
                boundary[rows] = value.reshape(len(value), -1)[:, :ncomp]
        conditions = {name: entries.get("type") or "" for name, entries in patch_entries.items()}
        return VolumeField(field_name, cell_values, boundary, value_type, conditions, dimensions)


# --------------------------------------------------------------------------------------
# Geometry: cross-section plane and mesh slicing
# --------------------------------------------------------------------------------------

class CrossSectionPlane:
    """A cutting plane with an orthonormal in-plane basis (axis1, axis2, normal).

    2D plot coordinates of a point p are (p . axis1, p . axis2), so for planes aligned
    with the global axes they are the true global coordinates.
    """

    AXIS_NAMES = ("x", "y", "z")

    def __init__(self, origin: Sequence[float], normal: Optional[Sequence[float]] = None,
                 up: Optional[Sequence[float]] = None,
                 axes: Optional[Tuple[Sequence[float], Sequence[float]]] = None):
        self.origin = np.asarray(origin, dtype=float)
        if axes is not None:
            self.axis1 = self._unit(axes[0])
            self.axis2 = self._unit(np.asarray(axes[1]) - np.dot(axes[1], self.axis1) * self.axis1)
            self.normal = np.cross(self.axis1, self.axis2)
            return
        self.normal = self._unit(normal)
        up_vector = self._default_up(self.normal) if up is None else np.asarray(up, dtype=float)
        in_plane_up = up_vector - np.dot(up_vector, self.normal) * self.normal
        if np.linalg.norm(in_plane_up) < 1e-8:
            raise ValueError("the 'up' direction must not be parallel to the plane normal")
        self.axis2 = self._unit(in_plane_up)
        self.axis1 = np.cross(self.axis2, self.normal)

    @classmethod
    def named(cls, name: str, origin: Sequence[float]) -> "CrossSectionPlane":
        return cls(origin, axes=NAMED_PLANES[name])

    @staticmethod
    def _unit(vector) -> np.ndarray:
        vector = np.asarray(vector, dtype=float)
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            raise ValueError("zero-length direction vector")
        return vector / norm

    @staticmethod
    def _default_up(normal: np.ndarray) -> np.ndarray:
        for candidate in np.eye(3)[[1, 2, 0]]:      # prefer y, then z, then x as 'up'
            if abs(np.dot(candidate, normal)) < 0.9:
                return candidate
        return np.eye(3)[0]

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.normal

    def to_plane_coordinates(self, points: np.ndarray) -> np.ndarray:
        return points @ np.column_stack([self.axis1, self.axis2])

    def in_plane_components(self, vectors: np.ndarray) -> np.ndarray:
        return vectors @ np.column_stack([self.axis1, self.axis2])

    def axis_label(self, index: int) -> str:
        axis = (self.axis1, self.axis2)[index]
        dominant = int(np.argmax(np.abs(axis)))
        if abs(abs(axis[dominant]) - 1.0) < 1e-9:
            sign = "" if axis[dominant] > 0 else "-"
            return f"{sign}{self.AXIS_NAMES[dominant]} [m]"
        return f"s{index + 1} [m]  along ({axis[0]:.3g}, {axis[1]:.3g}, {axis[2]:.3g})"

    def describe(self) -> str:
        o, n = self.origin, self.normal
        return (f"plane through ({o[0]:.4g}, {o[1]:.4g}, {o[2]:.4g}), "
                f"normal ({n[0]:.3g}, {n[1]:.3g}, {n[2]:.3g})")


class BoundaryTreatment(Enum):
    """How section vertices lying on the boundary get their values.

    FIELD_VALUES       boundary-condition values of the field where known (e.g. k wall
                       functions, inlet values), otherwise the adjacent cell values.
    IMPERMEABLE_BOUNDARIES
                       for in-plane velocity: on walls (impermeable patches) the adjacent
                       cell velocity with the wall-normal component removed (no flow through
                       walls, tangential velocity as resolved by the near-wall cells / wall
                       functions); on other patches (inlets, outlets) the boundary-condition
                       values.
    """
    FIELD_VALUES = "field values"
    IMPERMEABLE_BOUNDARIES = "impermeable boundaries"


@dataclass
class PlaneSection:
    """The intersection of a mesh with a plane, in 2D plane coordinates.

    vertices            (nV, 2) intersection points of mesh edges with the plane
    polygons            list of vertex-index arrays (counter-clockwise), one per cut cell
    cell_ids            (nP,) mesh cell of every polygon
    centroids, areas    (nP, 2), (nP,)
    boundary_segments   (nB, 2) vertex indices of segments on the section boundary
    boundary_faces      (nB,) mesh boundary face of every boundary segment
    boundary_patches    (nB,) patch index of every boundary segment
    first_boundary_face index of the first boundary face of the mesh
    """

    vertices: np.ndarray
    polygons: List[np.ndarray]
    cell_ids: np.ndarray
    centroids: np.ndarray
    areas: np.ndarray
    boundary_segments: np.ndarray
    boundary_faces: np.ndarray
    boundary_patches: np.ndarray
    patches: List[BoundaryPatch]
    first_boundary_face: int

    def __post_init__(self):
        self._triangulation = None
        self._trifinder = None

    def classify_boundaries(self, velocity_field: "VolumeField",
                            rules: Optional[BoundarySettings] = None) -> None:
        """Decide which patches are impermeable from patch types and velocity conditions."""
        rules = rules or BoundarySettings()
        self.patches = [p.classified(velocity_field.boundary_conditions.get(p.name, ""), rules)
                        for p in self.patches]

    # ---- geometry helpers ------------------------------------------------------------
    @property
    def lower_corner(self) -> np.ndarray:
        return self.vertices.min(axis=0)

    @property
    def upper_corner(self) -> np.ndarray:
        return self.vertices.max(axis=0)

    @property
    def extent(self) -> np.ndarray:
        return self.upper_corner - self.lower_corner

    @property
    def characteristic_length(self) -> float:
        """L = sqrt(section area): the unit of all relative sizes (settings marked [L])."""
        return float(np.sqrt(self.areas.sum()))

    @property
    def triangulation(self):
        """Fan triangulation of the polygons around their centroids.

        Nodes 0..nV-1 are the polygon vertices, nodes nV..nV+nP-1 are the centroids.
        """
        if self._triangulation is None:
            from matplotlib.tri import Triangulation
            n_vertices = len(self.vertices)
            triangles = []
            for index, polygon in enumerate(self.polygons):
                centre = n_vertices + index
                for a, b in zip(polygon, np.roll(polygon, -1)):
                    triangles.append((centre, a, b))
            nodes = np.vstack([self.vertices, self.centroids])
            self._triangulation = Triangulation(nodes[:, 0], nodes[:, 1], np.array(triangles))
        return self._triangulation

    @property
    def trifinder(self):
        if self._trifinder is None:
            self._trifinder = self.triangulation.get_trifinder()
        return self._trifinder

    def contains(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        return self.trifinder(points[:, 0], points[:, 1]) >= 0

    def distance_to_boundary(self, points: np.ndarray,
                             segment_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Distance of points to the (selected) boundary segments; inf if none selected."""
        segments = self.boundary_segments if segment_mask is None else \
            self.boundary_segments[segment_mask]
        points = np.atleast_2d(points)
        if len(segments) == 0:
            return np.full(len(points), np.inf)
        a, b = self.vertices[segments[:, 0]], self.vertices[segments[:, 1]]
        return np.array([GeometryTools.point_segments_distance(p, a, b).min() for p in points])

    # ---- fields on the section -------------------------------------------------------
    def nodal_values(self, field: VolumeField, transform: Callable[[np.ndarray], np.ndarray],
                     treatment: "BoundaryTreatment") -> np.ndarray:
        """Values at the triangulation nodes (vertices first, then centroids).

        Inner vertices take the inverse-distance-weighted mean of the surrounding cells.
        Boundary vertices are set according to `treatment` (see BoundaryTreatment).
        """
        cell_values = transform(field.cell_values)[self.cell_ids]
        cell_values = cell_values.reshape(len(self.cell_ids), -1)
        n_vertices, ncomp = len(self.vertices), cell_values.shape[1]
        sums = np.zeros((n_vertices, ncomp))
        weights = np.zeros(n_vertices)
        for index, polygon in enumerate(self.polygons):
            distance = np.linalg.norm(self.vertices[polygon] - self.centroids[index], axis=1)
            w = 1.0 / np.maximum(distance, 1e-300)
            sums[polygon] += w[:, None] * cell_values[index]
            weights[polygon] += w
        vertex_values = sums / np.maximum(weights, 1e-300)[:, None]

        use_field_values = ~np.isnan(self._boundary_values(field)).any(axis=1)
        if treatment is BoundaryTreatment.IMPERMEABLE_BOUNDARIES:
            use_field_values &= ~self.boundary_is_impermeable
        if use_field_values.any():
            face_values = transform(self._boundary_values(field)[use_field_values])
            face_values = face_values.reshape(int(use_field_values.sum()), -1)
            b_sums, b_counts = np.zeros((n_vertices, ncomp)), np.zeros(n_vertices)
            for segment, value in zip(self.boundary_segments[use_field_values], face_values):
                b_sums[segment] += value
                b_counts[segment] += 1
            fixed = b_counts > 0
            vertex_values[fixed] = b_sums[fixed] / b_counts[fixed, None]
        if treatment is BoundaryTreatment.IMPERMEABLE_BOUNDARIES:
            self._remove_normal_components_on_walls(vertex_values)
        nodal = np.vstack([vertex_values, cell_values])
        return nodal[:, 0] if ncomp == 1 else nodal

    @property
    def boundary_is_impermeable(self) -> np.ndarray:
        """Per boundary segment: True for walls and other no-flow patches."""
        return np.array([self.patches[p].is_impermeable for p in self.boundary_patches],
                        dtype=bool)

    def _boundary_values(self, field: VolumeField) -> np.ndarray:
        return field.boundary_face_values[self.boundary_faces - self.first_boundary_face]

    def opening_face_values(self, field: VolumeField,
                            transform: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """(nB, ncomp) boundary-condition values per boundary segment on inlets/outlets.

        NaN on impermeable segments and where the boundary value is unknown.
        """
        raw = self._boundary_values(field)
        n_components = transform(np.zeros((1, raw.shape[1]))).reshape(1, -1).shape[1]
        values = np.full((len(raw), n_components), np.nan)
        known = ~np.isnan(raw).any(axis=1) & ~self.boundary_is_impermeable
        if known.any():
            values[known] = transform(raw[known]).reshape(int(known.sum()), -1)
        return values

    def _remove_normal_components_on_walls(self, vectors: np.ndarray) -> None:
        """Make in-plane vectors at wall vertices tangential to all walls meeting there.

        This includes wall/opening corners, so the wall segment next to an inlet carries no
        flux; the flux through openings is taken from the face values (see StreamFunction).
        """
        wall_segments = self.boundary_segments[self.boundary_is_impermeable]
        direction = self.vertices[wall_segments[:, 1]] - self.vertices[wall_segments[:, 0]]
        normals = np.column_stack([-direction[:, 1], direction[:, 0]])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        vertex_normals: Dict[int, List[np.ndarray]] = {}
        for segment, normal in zip(wall_segments, normals):
            for vertex in segment:
                vertex_normals.setdefault(int(vertex), []).append(normal)
        for vertex, candidates in vertex_normals.items():
            basis: List[np.ndarray] = []                   # Gram-Schmidt over wall normals
            for normal in candidates:
                for b in basis:
                    normal = normal - np.dot(normal, b) * b
                if np.linalg.norm(normal) > 1e-6:
                    basis.append(normal / np.linalg.norm(normal))
            for b in basis:
                vectors[vertex] -= np.dot(vectors[vertex], b) * b


@dataclass
class FaceIntersections:
    """Raw result of intersecting the mesh faces with a plane (used by MeshSlicer)."""
    edges: List[Tuple[int, int]]                      # cut mesh edges (pairs of mesh points)
    cell_segments: Dict[int, List[Tuple[int, int]]]   # cell -> segments (pairs of edge ids)
    boundary_segments: List[Tuple[int, int]]          # segments of cut boundary faces
    boundary_faces: List[int]                         # ... their mesh face
    boundary_cells: List[int]                         # ... and owner cell


class MeshSlicer:
    """Cuts an OpenFOAM polyMesh with a plane into a PlaneSection."""

    def __init__(self, mesh: PolyMesh):
        self.mesh = mesh

    def cut(self, plane: CrossSectionPlane) -> PlaneSection:
        mesh = self.mesh
        size = float(np.linalg.norm(np.ptp(mesh.points, axis=0)))
        tolerance = PLANE_DEGENERACY_TOLERANCE * size
        distance = plane.signed_distance(mesh.points)
        distance = np.where(np.abs(distance) < tolerance, tolerance, distance)  # none on plane

        cut = self._intersect_faces(distance)
        if not cut.edges:
            raise ValueError(f"the {plane.describe()} does not cut the mesh")
        edges = np.array(cut.edges)
        da, db = distance[edges[:, 0]], distance[edges[:, 1]]
        points3d = mesh.points[edges[:, 0]] + (da / (da - db))[:, None] * (
            mesh.points[edges[:, 1]] - mesh.points[edges[:, 0]])
        vertices, weld = self._weld_vertices(plane.to_plane_coordinates(points3d), tolerance)

        polygons, cell_ids, centroids, areas = [], [], [], []
        for cell, segments in cut.cell_segments.items():
            polygon = self._chain_segments([(weld[a], weld[b]) for a, b in segments], vertices)
            if polygon is None or len(polygon) < 3:
                continue
            area, centroid = GeometryTools.polygon_area_centroid(vertices[polygon])
            if abs(area) <= 1e-14 * size * size:            # slivers of degenerate cuts
                continue
            if area < 0:
                polygon, area = polygon[::-1], -area
            polygons.append(polygon)
            cell_ids.append(cell)
            centroids.append(centroid)
            areas.append(area)

        # boundary segments of non-zero length whose cell produced a polygon
        boundary_segments = weld[np.array(cut.boundary_segments, dtype=np.int64).reshape(-1, 2)]
        kept_cells = set(cell_ids)
        keep = np.array([c in kept_cells for c in cut.boundary_cells], dtype=bool).reshape(-1)
        keep &= boundary_segments[:, 0] != boundary_segments[:, 1]
        boundary_faces = np.array(cut.boundary_faces, dtype=np.int64)[keep]

        # drop vertices that no polygon uses and renumber
        used = np.zeros(len(vertices), dtype=bool)
        for polygon in polygons:
            used[polygon] = True
        renumber = np.cumsum(used) - 1
        section = PlaneSection(
            vertices=vertices[used], polygons=[renumber[p] for p in polygons],
            cell_ids=np.array(cell_ids, dtype=np.int64),
            centroids=np.array(centroids), areas=np.array(areas),
            boundary_segments=renumber[boundary_segments[keep]],
            boundary_faces=boundary_faces,
            boundary_patches=mesh.face_patch[boundary_faces],
            patches=mesh.patches, first_boundary_face=mesh.n_internal_faces)
        self._report(section, plane)
        return section

    def _intersect_faces(self, distance: np.ndarray) -> "FaceIntersections":
        """Cut every face crossing the plane; each crossing gives one segment per face."""
        mesh = self.mesh
        labels, offsets = mesh.face_labels, mesh.face_offsets
        face_distance = distance[labels]
        starts = offsets[:-1]
        crossing = ((np.minimum.reduceat(face_distance, starts) < 0)
                    & (np.maximum.reduceat(face_distance, starts) > 0)
                    & (np.diff(offsets) > 0))
        edge_index: Dict[Tuple[int, int], int] = {}
        cut = FaceIntersections([], {}, [], [], [])
        for face in np.flatnonzero(crossing):
            points = labels[offsets[face]:offsets[face + 1]]
            d = distance[points]
            following = np.roll(np.arange(len(points)), -1)
            face_vertices = []
            for e in np.flatnonzero((d > 0) != (d[following] > 0)):
                a, b = int(points[e]), int(points[following[e]])
                key = (a, b) if a < b else (b, a)
                if key not in edge_index:
                    edge_index[key] = len(cut.edges)
                    cut.edges.append(key)
                face_vertices.append(edge_index[key])
            # a planar convex face is cut once; warped/concave faces may yield more pairs
            segments = [(face_vertices[i], face_vertices[i + 1])
                        for i in range(0, len(face_vertices) - 1, 2)]
            owner = int(mesh.owner[face])
            cut.cell_segments.setdefault(owner, []).extend(segments)
            if face < mesh.n_internal_faces:
                cut.cell_segments.setdefault(int(mesh.neighbour[face]), []).extend(segments)
            else:
                cut.boundary_segments.extend(segments)
                cut.boundary_faces.extend([int(face)] * len(segments))
                cut.boundary_cells.extend([owner] * len(segments))
        return cut

    @staticmethod
    def _weld_vertices(vertices: np.ndarray, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
        """Merge cut points closer than `tolerance` (planes through mesh points produce
        clusters of almost coincident points).  Returns (unique vertices, old -> new map)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        pairs = cKDTree(vertices).query_pairs(10.0 * tolerance, output_type="ndarray")
        if len(pairs) == 0:
            return vertices, np.arange(len(vertices))
        n = len(vertices)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, label = connected_components(graph, directed=False)
        counts = np.bincount(label)
        welded = np.column_stack([np.bincount(label, vertices[:, c]) / counts for c in range(2)])
        return welded, label

    @staticmethod
    def _chain_segments(segments: List[Tuple[int, int]], vertices: np.ndarray
                        ) -> Optional[np.ndarray]:
        """Order the cut segments of one cell into a closed polygon."""
        neighbours: Dict[int, List[int]] = {}
        for a, b in segments:
            if a == b:
                continue
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
        if not neighbours:
            return None
        if all(len(v) == 2 for v in neighbours.values()):
            start = next(iter(neighbours))
            loop, previous, current = [start], None, start
            while True:
                a, b = neighbours[current]
                nxt = b if a == previous else a
                if nxt == start:
                    break
                loop.append(nxt)
                previous, current = current, nxt
                if len(loop) > len(neighbours):
                    break
            if len(loop) == len(neighbours):
                return np.array(loop)
        # fallback for degenerate cells: sort the points by angle around their mean
        ids = np.array(sorted(neighbours))
        centre = vertices[ids].mean(axis=0)
        angle = np.arctan2(*(vertices[ids] - centre).T[::-1])
        return ids[np.argsort(angle)]

    def _report(self, section: PlaneSection, plane: CrossSectionPlane) -> None:
        log(f"{plane.describe()}: {len(section.polygons)} cut cells, "
            f"{len(section.boundary_segments)} boundary segments")
        empty = [p.name for i, p in enumerate(section.patches)
                 if p.patch_type == "empty" and np.any(section.boundary_patches == i)]
        if empty:
            raise ValueError(f"the plane crosses the empty patch(es) {', '.join(empty)} of a "
                             f"2D mesh; use --plane auto or a plane parallel to them")


class GeometryTools:
    """Small 2D geometry helpers."""

    @staticmethod
    def polygon_area_centroid(points: np.ndarray) -> Tuple[float, np.ndarray]:
        x, y = points[:, 0], points[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        area = 0.5 * cross.sum()
        if abs(area) < 1e-300:
            return 0.0, points.mean(axis=0)
        cx = ((x + xn) * cross).sum() / (6.0 * area)
        cy = ((y + yn) * cross).sum() / (6.0 * area)
        return float(area), np.array([cx, cy])

    @staticmethod
    def point_segments_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Distances from point p to the segments a[i]-b[i]."""
        ab = b - a
        length2 = np.einsum("ij,ij->i", ab, ab)
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(length2, 1e-300), 0.0, 1.0)
        return np.linalg.norm(a + t[:, None] * ab - p, axis=1)

    @staticmethod
    def segment_segment_distance(p1, q1, p2, q2) -> float:
        """Minimal distance between the 2D segments p1-q1 and p2-q2 (scalar, fast)."""
        if GeometryTools._segments_intersect(p1, q1, p2, q2):
            return 0.0
        return min(GeometryTools._point_segment_distance(p1, p2, q2),
                   GeometryTools._point_segment_distance(q1, p2, q2),
                   GeometryTools._point_segment_distance(p2, p1, q1),
                   GeometryTools._point_segment_distance(q2, p1, q1))

    @staticmethod
    def _point_segment_distance(p, a, b) -> float:
        ax, ay = float(a[0]), float(a[1])
        dx, dy = float(b[0]) - ax, float(b[1]) - ay
        px, py = float(p[0]) - ax, float(p[1]) - ay
        length2 = dx * dx + dy * dy
        t = 0.0 if length2 == 0.0 else min(max((px * dx + py * dy) / length2, 0.0), 1.0)
        return math.hypot(px - t * dx, py - t * dy)

    @staticmethod
    def _segments_intersect(p1, q1, p2, q2) -> bool:
        def orient(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        o1, o2 = orient(p1, q1, p2), orient(p1, q1, q2)
        o3, o4 = orient(p2, q2, p1), orient(p2, q2, q1)
        return (o1 * o2 < 0) and (o3 * o4 < 0)


# --------------------------------------------------------------------------------------
# Fields on the section
# --------------------------------------------------------------------------------------

class SectionFieldSampler:
    """Piecewise-linear interpolation of nodal values on the section triangulation."""

    def __init__(self, section: PlaneSection, nodal_values: np.ndarray):
        from matplotlib.tri import LinearTriInterpolator
        self.section = section
        self.nodal_values = nodal_values.reshape(len(nodal_values), -1)
        self.n_components = self.nodal_values.shape[1]
        self.value_range = (float(np.nanmin(self.nodal_values)),
                            float(np.nanmax(self.nodal_values)))
        self._interpolators = [LinearTriInterpolator(section.triangulation, self.nodal_values[:, c],
                                                     trifinder=section.trifinder)
                               for c in range(self.n_components)]

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """(N, n_components) values at 2D points; NaN outside the section."""
        points = np.atleast_2d(points)
        columns = [np.ma.filled(f(points[:, 0], points[:, 1]).astype(float), np.nan)
                   for f in self._interpolators]
        return np.column_stack(columns)


class StreamFunction:
    """Least-squares stream function psi on the nodes of the section triangulation.

    The triangulation fans every cut cell around its centroid, so the nodes are the
    polygon vertices and the cell centroids.  For every edge a-b the flux per unit depth
    through it is
        F_ab = u1 * (y_b - y_a) - u2 * (x_b - x_a)
    with the mean of the nodal velocities (on inlet/outlet segments: the boundary-face
    velocity, which is exact there).  psi minimises
        sum_edges  w_ab (psi_b - psi_a - F_ab)^2,     w_ab = (area share of the edge) / L_ab^2
    i.e. an area-weighted velocity misfit; the positive, area-consistent weights keep psi
    free of wiggles and of kinks where the cell size changes.  (d psi/d s2, -d psi/d s1) is
    then the divergence-free part of the in-plane velocity (u1, u2).

    All nodes of a connected impermeable boundary share a single unknown, so psi is
    exactly constant along walls - no streamline can enter or leave through a wall.
    """

    def __init__(self, section: PlaneSection, velocity: SectionFieldSampler,
                 opening_velocity: Optional[np.ndarray] = None):
        """opening_velocity: (nB, 2) in-plane face velocity per boundary segment (NaN = unknown)."""
        self.section = section
        self.values, self.fit_residual = self._solve(section, velocity.nodal_values,
                                                     opening_velocity)

    @classmethod
    def _solve(cls, section: PlaneSection, velocity: np.ndarray,
               opening_velocity: Optional[np.ndarray]) -> Tuple[np.ndarray, float]:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse.linalg import spsolve

        triangulation = section.triangulation
        nodes = np.column_stack([triangulation.x, triangulation.y])
        n_nodes = len(nodes)
        edges, edge_of_triangle_side = cls._edges(triangulation)
        a, b = edges[:, 0], edges[:, 1]
        delta = nodes[b] - nodes[a]
        length2 = np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-300)

        edge_velocity = 0.5 * (velocity[a] + velocity[b])
        if opening_velocity is not None:
            edge_index = {(int(p), int(q)): i for i, (p, q) in enumerate(edges)}
            for segment, face_velocity in zip(section.boundary_segments, opening_velocity):
                if not np.isnan(face_velocity).any():
                    key = (int(min(segment)), int(max(segment)))
                    edge_velocity[edge_index[key]] = face_velocity
        flux = edge_velocity[:, 0] * delta[:, 1] - edge_velocity[:, 1] * delta[:, 0]

        p0, p1, p2 = (nodes[triangulation.triangles[:, i]] for i in range(3))
        triangle_area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                                     - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
        area_share = np.bincount(edge_of_triangle_side.ravel(),
                                 np.repeat(triangle_area / 3.0, 3), minlength=len(edges))
        weight = area_share / length2

        # unknowns: one per node, but one per connected impermeable boundary
        walls = section.boundary_segments[section.boundary_is_impermeable]
        wall_graph = coo_matrix((np.ones(len(walls)), (walls[:, 0], walls[:, 1])),
                                shape=(n_nodes, n_nodes))
        _, unknown = connected_components(wall_graph, directed=False)
        n_unknowns = int(unknown.max()) + 1
        ua, ub = unknown[a], unknown[b]
        free = ua != ub
        ua, ub, w, f = ua[free], ub[free], weight[free], flux[free]

        system = coo_matrix((np.concatenate([w, w, -w, -w]),
                             (np.concatenate([ua, ub, ua, ub]), np.concatenate([ua, ub, ub, ua]))),
                            shape=(n_unknowns, n_unknowns)).tocsr()
        rhs = np.bincount(ub, w * f, minlength=n_unknowns) - np.bincount(ua, w * f,
                                                                          minlength=n_unknowns)
        n_regions, region = connected_components(system, directed=False)
        _, anchors = np.unique(region, return_index=True)
        anchor_fix = coo_matrix((np.ones(len(anchors)), (anchors, anchors)),
                                shape=(n_unknowns, n_unknowns))
        psi = spsolve((system + anchor_fix).tocsc(), rhs)[unknown]   # psi = 0 at one node/region

        residual = psi[b] - psi[a] - flux
        fit_residual = float(np.sqrt((weight * residual ** 2).sum()
                                     / max((weight * flux ** 2).sum(), 1e-300)))
        log(f"stream function on {n_nodes} nodes ({n_regions} region(s)); non-solenoidal "
            f"part of the in-plane velocity: {100 * fit_residual:.1f} %")
        return psi, fit_residual

    @staticmethod
    def _edges(triangulation) -> Tuple[np.ndarray, np.ndarray]:
        """Unique edges (nE, 2) with a < b, and the edge index of every triangle side (nT, 3)."""
        triangles = triangulation.triangles
        sides = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2).reshape(-1, 2)
        sides = np.sort(sides, axis=1)
        edges, inverse = np.unique(sides, axis=0, return_inverse=True)
        return edges, inverse.reshape(len(triangles), 3)

    @property
    def value_range(self) -> Tuple[float, float]:
        return float(self.values.min()), float(self.values.max())


@dataclass
class Streamline:
    """A polyline in plane coordinates; closed lines repeat their first point at the end."""

    points: np.ndarray
    is_closed: bool
    level: float

    def __post_init__(self):
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc_length = np.concatenate([[0.0], np.cumsum(steps)])

    @property
    def length(self) -> float:
        return float(self.arc_length[-1])

    def point_at(self, s: np.ndarray) -> np.ndarray:
        s = np.mod(s, self.length) if self.is_closed else np.clip(s, 0.0, self.length)
        return np.column_stack([np.interp(s, self.arc_length, self.points[:, 0]),
                                np.interp(s, self.arc_length, self.points[:, 1])])

    def tangent_at(self, s: float) -> np.ndarray:
        """Unit tangent (in the direction of increasing arc length) at arc position s."""
        step = max(1e-3 * self.length, 1e-12)
        ahead, behind = self.point_at(np.array([s + step, s - step]))
        if not self.is_closed:   # one-sided near the ends
            ahead, behind = self.point_at(np.array([min(s + step, self.length),
                                                    max(s - step, 0.0)]))
        direction = ahead - behind
        norm = np.linalg.norm(direction)
        return direction / norm if norm > 0 else np.array([1.0, 0.0])

    def portion(self, s_from: float, s_to: float) -> np.ndarray:
        """Points of the line between two arc-length positions (wrapping for closed lines)."""
        arc, points = self.arc_length, self.points
        if self.is_closed:
            shift = np.floor(s_from / self.length) * self.length
            s_from, s_to = s_from - shift, s_to - shift
            arc = np.concatenate([arc[:-1] - self.length, arc, arc[1:] + self.length])
            points = np.vstack([points[:-1], points, points[1:]])
        else:
            s_from, s_to = max(s_from, 0.0), min(s_to, self.length)
        inner = (arc > s_from) & (arc < s_to)
        ends = np.column_stack([np.interp([s_from, s_to], arc, points[:, 0]),
                                np.interp([s_from, s_to], arc, points[:, 1])])
        return np.vstack([ends[:1], points[inner], ends[1:]])


class StreamlineExtractor:
    """Streamlines as equally spaced iso-lines of the stream function (equal flux steps).

    psi is first refined with a smooth (C1 cubic) interpolation for smooth curves; the
    refined values on impermeable boundaries are reset to the exact wall constants.
    """

    def __init__(self, section: PlaneSection, stream_function: StreamFunction,
                 settings: Optional[StreamlineSettings] = None,
                 numerics: Optional[NumericsSettings] = None):
        self.section = section
        self.stream_function = stream_function
        self.settings = settings or StreamlineSettings()
        self.numerics = numerics or NumericsSettings()

    def levels(self, count: int) -> Tuple[np.ndarray, float]:
        low, high = self.stream_function.value_range
        step = (high - low) / count
        levels = low + (np.arange(count) + 0.5) * step
        # never contour exactly at a wall value (the line would run along the wall)
        wall_values = np.unique(self.stream_function.values[
            self.section.boundary_segments[self.section.boundary_is_impermeable].ravel()])
        for wall_value in wall_values:
            close = np.abs(levels - wall_value) < 1e-6 * step
            levels[close] += 1e-3 * step
        return levels, step

    def extract(self, count: Optional[int] = None) -> Tuple[List[Streamline], float]:
        """Streamlines at `count` (default: settings) equal-flux levels, and the flux step."""
        count = count or self.settings.count
        from matplotlib.figure import Figure
        low, high = self.stream_function.value_range
        if not high - low > 1e-12 * max(abs(low), abs(high), 1e-300):
            log("warning: no in-plane flow on this cross-section - nothing to draw")
            return [], 0.0
        triangulation, psi = self._smooth_stream_function()
        levels, step = self.levels(count)
        contours = Figure().add_subplot().tricontour(triangulation, psi, levels=levels)
        min_length = self.settings.min_length * self.section.characteristic_length
        streamlines = []
        for level, path in zip(contours.levels, contours.get_paths()):
            for points, closed in self._split_path(path):
                line = Streamline(points, closed, float(level))
                if line.length >= min_length:
                    streamlines.append(line)
        return streamlines, step

    @staticmethod
    def _split_path(path):
        """Split a matplotlib contour path into (points, is_closed) polylines."""
        from matplotlib.path import Path as MplPath
        vertices, codes = path.vertices, path.codes
        if len(vertices) == 0:
            return
        starts = np.flatnonzero(codes == MplPath.MOVETO)
        for start, end in zip(starts, list(starts[1:]) + [len(vertices)]):
            points = vertices[start:end].copy()
            closed = codes[end - 1] == MplPath.CLOSEPOLY
            if closed:
                points[-1] = points[0]
            elif np.allclose(points[0], points[-1]) and len(points) > 3:
                closed = True
            if len(points) >= 2:
                yield points, closed

    def _smooth_stream_function(self):
        from matplotlib.tri import CubicTriInterpolator, UniformTriRefiner
        triangulation, psi = self.section.triangulation, self.stream_function.values
        n_triangles = len(triangulation.triangles)
        level = 0
        numerics = self.numerics
        while (level < numerics.max_refinement_level
               and n_triangles * 4 ** (level + 1) <= numerics.refined_triangle_budget):
            level += 1
        if level == 0:
            return triangulation, psi
        kind = "min_E" if len(psi) <= numerics.smooth_interpolation_node_limit else "geom"
        interpolator = CubicTriInterpolator(triangulation, psi, kind=kind,
                                            trifinder=self.section.trifinder)
        refined, refined_psi = UniformTriRefiner(triangulation).refine_field(
            psi, triinterpolator=interpolator, subdiv=level)
        refined_psi = np.asarray(refined_psi, dtype=float)
        self._restore_wall_values(refined, refined_psi)
        return refined, refined_psi

    def _restore_wall_values(self, refined, refined_psi: np.ndarray) -> None:
        """Set refined nodes lying on impermeable boundary segments to the wall's psi."""
        from scipy.spatial import cKDTree
        section = self.section
        segments = section.boundary_segments
        impermeable = section.boundary_is_impermeable
        if not impermeable.any():
            return
        tri_index, edge_index = np.nonzero(refined.neighbors == -1)
        first = refined.triangles[tri_index, edge_index]
        second = refined.triangles[tri_index, (edge_index + 1) % 3]
        boundary_nodes = np.unique(np.concatenate([first, second]))
        points = np.column_stack([refined.x[boundary_nodes], refined.y[boundary_nodes]])
        a, b = section.vertices[segments[:, 0]], section.vertices[segments[:, 1]]
        tree = cKDTree(0.5 * (a + b))
        k = min(8, len(segments))
        _, candidates = tree.query(points, k=k)
        candidates = candidates.reshape(len(points), k)
        tolerance = ON_BOUNDARY_TOLERANCE * section.characteristic_length
        wall_psi = self.stream_function.values[segments[:, 0]]
        for node, point, options in zip(boundary_nodes, points, candidates):
            distance = GeometryTools.point_segments_distance(point, a[options], b[options])
            nearest = options[np.argmin(distance)]
            if distance.min() <= tolerance and impermeable[nearest]:
                refined_psi[node] = wall_psi[nearest]


class StreamlineQualityReport:
    """Checks the topology of the streamlines and their alignment with the velocity.

    * every streamline must be closed or have both ends on the section boundary;
    * open streamlines should end on inlets/outlets (not on impermeable boundaries);
    * angle between the streamline and the local (interpolated) velocity, flux-weighted.
    """

    def __init__(self, section: PlaneSection, streamlines: List[Streamline],
                 velocity_sampler: SectionFieldSampler):
        self.total = len(streamlines)
        self.closed = sum(line.is_closed for line in streamlines)
        open_lines = [line for line in streamlines if not line.is_closed]
        self.boundary_to_boundary = 0
        self.ends_on_impermeable = 0
        if open_lines:
            ends = np.vstack([line.points[[0, -1]] for line in open_lines])
            tolerance = ON_BOUNDARY_TOLERANCE * section.characteristic_length
            on_boundary = section.distance_to_boundary(ends) <= tolerance
            self.boundary_to_boundary = int(on_boundary.reshape(-1, 2).all(axis=1).sum())
            openings = ~section.boundary_is_impermeable
            on_opening = section.distance_to_boundary(ends, openings) <= tolerance
            self.ends_on_impermeable = int((on_boundary & ~on_opening).sum())
        self.invalid = self.total - self.closed - self.boundary_to_boundary
        self.median_angle, self.p95_angle = self._alignment(streamlines, velocity_sampler)

    @staticmethod
    def _alignment(streamlines, velocity_sampler) -> Tuple[float, float]:
        if not streamlines:
            return 0.0, 0.0
        midpoints = np.vstack([0.5 * (l.points[1:] + l.points[:-1]) for l in streamlines])
        tangents = np.vstack([np.diff(l.points, axis=0) for l in streamlines])
        velocity = velocity_sampler(midpoints)
        lengths = np.linalg.norm(tangents, axis=1)
        speed = np.linalg.norm(velocity, axis=1)
        valid = (lengths > 0) & (speed > 0) & np.isfinite(speed)
        if not valid.any():
            return 0.0, 0.0
        cosine = np.abs(np.einsum("ij,ij->i", tangents[valid], velocity[valid])) \
            / (lengths[valid] * speed[valid])
        angle = np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
        weights = lengths[valid] * speed[valid]            # flux-weighted
        order = np.argsort(angle)
        cumulative = np.cumsum(weights[order]) / weights.sum()
        pick = lambda q: float(angle[order][min(np.searchsorted(cumulative, q), len(angle) - 1)])
        return pick(0.5), pick(0.95)

    def summary(self) -> str:
        return (f"{self.total} streamlines: {self.closed} closed, {self.boundary_to_boundary} "
                f"boundary-to-boundary, {self.invalid} invalid; {self.ends_on_impermeable} ends "
                f"on walls; angle to local velocity: median {self.median_angle:.1f} deg, "
                f"95% {self.p95_angle:.1f} deg")


# --------------------------------------------------------------------------------------
# Velocity vectors along streamlines
# --------------------------------------------------------------------------------------

@dataclass
class VelocityVector:
    tail: np.ndarray        # point on the streamline where the arrow starts
    velocity: np.ndarray    # in-plane velocity at the tail
    tip: np.ndarray
    line_id: int            # index of the streamline carrying the arrow

    @property
    def centre(self) -> np.ndarray:
        return 0.5 * (self.tail + self.tip)

    @property
    def half_length(self) -> float:
        return 0.5 * math.hypot(self.tip[0] - self.tail[0], self.tip[1] - self.tail[1])


class VelocityVectorLayout:
    """Greedy, collision-free placement of velocity arrows along the streamlines.

    Arrow length is proportional to |U| with one scale for the whole plot (accurate
    vectors); the arrow at the reference speed is VectorSettings.reference_length * L long.
    All sizes are fractions of the characteristic length L of the section.  Candidate positions are spread evenly along every streamline and
    tried round-robin (first one position on every line, then a second, ...).  Every arrow
    starts ON its streamline (the tail is a point of the curve) and shows the velocity
    there.  A candidate is accepted only if
      * the arrow is long enough to show a shaft (very slow flow gets no arrows),
      * the velocity runs along the streamline (angle <= max_angle_deg); where the
        flow is locally non-solenoidal the true velocity crosses the streamlines and no
        arrow is drawn there rather than a misleading one,
      * the tip stays inside the section and close to the curve (the straight arrow does
        not leave its streamline on strongly curved parts),
      * it keeps a clearance from all arrows placed before (no arrow intersections) and a
        minimum distance between arrow midpoints (even distribution).
    """

    def __init__(self, section: PlaneSection, velocity_sampler: SectionFieldSampler,
                 reference_speed: float, settings: Optional[VectorSettings] = None):
        self.settings = settings = settings or VectorSettings()
        length = section.characteristic_length
        self.section = section
        self.velocity_sampler = velocity_sampler
        self.reference_speed = reference_speed
        self.rejected_misaligned = 0
        self.length_per_speed = settings.reference_length * length / reference_speed
        self.shaft_width = settings.shaft_width * length
        self.head_radius = 0.5 * settings.head_width * self.shaft_width
        self.min_length = settings.min_length * length
        self.spacing = settings.spacing * length
        self.min_centre_distance = settings.min_centre_distance * length
        self.clearance = settings.clearance * length
        self.min_alignment = math.cos(math.radians(settings.max_angle_deg))

    @staticmethod
    def speed_percentile(section: PlaneSection, velocity_sampler: SectionFieldSampler,
                         percentile: float) -> float:
        """Area-weighted percentile of the in-plane speed over the section."""
        n_vertices = len(section.vertices)
        speed = np.linalg.norm(velocity_sampler.nodal_values[n_vertices:], axis=1)
        order = np.argsort(speed)
        cumulative = np.cumsum(section.areas[order]) / section.areas.sum()
        index = min(np.searchsorted(cumulative, percentile / 100.0), len(order) - 1)
        return float(speed[order][index]) or float(speed.max()) or 1.0

    @classmethod
    def best_layout(cls, section: PlaneSection, velocity_sampler: SectionFieldSampler,
                    streamlines: List[Streamline], settings: Optional[VectorSettings] = None,
                    reference_speed: Optional[float] = None
                    ) -> Tuple["VelocityVectorLayout", List[VelocityVector]]:
        """Layout for the given reference speed or, if None, for the candidate reference
        speed that gives the most streamlines at least one arrow (then: most arrows)."""
        if reference_speed is not None:
            layout = cls(section, velocity_sampler, reference_speed, settings)
            return layout, layout.place(streamlines)
        best = None
        for percentile in (settings or VectorSettings()).reference_percentiles:
            speed = cls.speed_percentile(section, velocity_sampler, percentile)
            layout = cls(section, velocity_sampler, speed, settings)
            vectors = layout.place(streamlines, verbose=False)
            score = (len({v.line_id for v in vectors}), len(vectors))
            if best is None or score > best[0]:
                best = (score, layout, vectors)
        _, layout, vectors = best
        layout._report(len(vectors))
        return layout, vectors

    def place(self, streamlines: List[Streamline], verbose: bool = True) -> List[VelocityVector]:
        candidates = self._candidates(streamlines)
        if not candidates:
            return []
        velocities = self.velocity_sampler(np.array([c[3] for c in candidates]))
        self.rejected_misaligned = 0
        accepted: List[VelocityVector] = []
        buckets: Dict[Tuple[int, int], List[int]] = {}
        longest = self.length_per_speed * max(self.velocity_sampler.value_range[1],
                                              -self.velocity_sampler.value_range[0], 0.0)
        bucket_size = max(longest + 2.0 * self.head_radius + self.clearance,
                          self.min_centre_distance)
        for (rank, line_id, s, anchor), velocity in zip(candidates, velocities):
            vector = self._build_vector(streamlines[line_id], line_id, s, anchor, velocity)
            if vector is None:
                continue
            centre = vector.centre
            key = (int(centre[0] // bucket_size), int(centre[1] // bucket_size))
            nearby = (i for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      for i in buckets.get((key[0] + dx, key[1] + dy), ()))
            if any(self._conflict(vector, accepted[i]) for i in nearby):
                continue
            buckets.setdefault(key, []).append(len(accepted))
            accepted.append(vector)
        if verbose:
            self._report(len(accepted))
        return accepted

    def _report(self, count: int) -> None:
        log(f"{count} velocity vectors placed; {self.reference_speed:.3g} m/s is drawn "
            f"{self.length_per_speed * self.reference_speed:.3g} m long")
        if self.rejected_misaligned:
            log(f"{self.rejected_misaligned} candidate positions skipped: velocity crosses the "
                f"streamline by more than {self.settings.max_angle_deg:g} deg "
                f"(non-solenoidal flow)")

    def _candidates(self, streamlines: List[Streamline]):
        candidates = []
        for line_id, line in enumerate(streamlines):
            count = max(1, int(round(line.length / self.spacing)))
            positions = (np.arange(count) + 0.5) * line.length / count
            anchors = line.point_at(positions)
            for rank, k in enumerate(self._spread_order(count)):
                candidates.append((rank, line_id, positions[k], anchors[k]))
        candidates.sort(key=lambda c: c[0])
        return candidates

    @staticmethod
    def _spread_order(count: int) -> List[int]:
        """Indices 0..count-1: middle first, then progressively filling the largest gaps."""
        order, seen, i = [], set(), 0
        while len(order) < count and i < 64 * count:
            fraction, denominator, n = 0.0, 1.0, i       # van der Corput sequence
            while n:
                denominator *= 2.0
                fraction += (n % 2) / denominator
                n //= 2
            k = min(int(((fraction + 0.5) % 1.0) * count), count - 1)
            if k not in seen:
                seen.add(k)
                order.append(k)
            i += 1
        order.extend(k for k in range(count) if k not in seen)
        return order

    def _build_vector(self, line: Streamline, line_id: int, s: float, tail: np.ndarray,
                      velocity: np.ndarray) -> Optional[VelocityVector]:
        speed = float(np.linalg.norm(velocity))
        if not np.isfinite(speed) or speed == 0.0:
            return None
        length = speed * self.length_per_speed
        if length < self.min_length:
            return None
        direction = velocity / speed
        tangent = line.tangent_at(s)
        if abs(float(np.dot(direction, tangent))) < self.min_alignment:
            self.rejected_misaligned += 1
            return None
        tip = tail + length * direction
        if not self.section.contains(tip)[0]:
            return None
        nearby = line.portion(s - 2.0 * length, s + 2.0 * length)
        offset = GeometryTools.point_segments_distance(tip, nearby[:-1], nearby[1:]).min()
        if offset > self.settings.max_tip_offset * length:
            return None
        return VelocityVector(tail, velocity, tip, line_id)

    def _conflict(self, first: VelocityVector, second: VelocityVector) -> bool:
        centre_distance = math.hypot(first.centre[0] - second.centre[0],
                                     first.centre[1] - second.centre[1])
        if centre_distance < self.min_centre_distance:
            return True
        required_gap = 2.0 * self.head_radius + self.clearance
        if centre_distance > first.half_length + second.half_length + required_gap:
            return False
        gap = GeometryTools.segment_segment_distance(first.tail, first.tip, second.tail, second.tip)
        return gap < required_gap


# --------------------------------------------------------------------------------------
# Colouring and plotting
# --------------------------------------------------------------------------------------

class ColorScale(Enum):
    LINEAR = "linear"
    LOGARITHMIC = "log"


@dataclass
class LineColoring:
    """What the streamline colour shows: nothing (black lines) or a field on the section.

    Scalar fields are shown by value, vector/tensor fields by their magnitude.
    """

    label: str = ""
    sampler: Optional[SectionFieldSampler] = None
    scale: ColorScale = ColorScale.LINEAR
    value_range: Optional[Tuple[float, float]] = None   # None: full range of the field

    @classmethod
    def black(cls) -> "LineColoring":
        return cls()

    @classmethod
    def from_field(cls, section: PlaneSection, field: VolumeField, scale: ColorScale,
                   value_range: Optional[Tuple[float, float]]) -> "LineColoring":
        if field.n_components == 1:
            transform, name = (lambda v: v), field.name
        else:
            transform = lambda v: np.linalg.norm(v.reshape(len(v), -1), axis=1)
            name = f"|{field.name}|"
        values = section.nodal_values(field, transform, BoundaryTreatment.FIELD_VALUES)
        label = f"{name} [{field.unit}]" if field.unit else name
        return cls(label, SectionFieldSampler(section, values), scale, value_range)

    @property
    def is_colored(self) -> bool:
        return self.sampler is not None

    def norm(self):
        from matplotlib.colors import LogNorm, Normalize
        low, high = self.value_range or self.sampler.value_range
        if self.scale is ColorScale.LOGARITHMIC:
            positive = self.sampler.nodal_values[self.sampler.nodal_values > 0]
            floor = max(float(positive.min()) if positive.size else 1e-12, 1e-4 * high)
            return LogNorm(vmin=max(low, floor), vmax=high, clip=True)
        return Normalize(vmin=low, vmax=high, clip=True)


class ColorFieldResolver:
    """Finds the field file behind a --color name in a time directory.

    Tried in order: the name itself, name.<phase> (phase of the velocity field, so that
    '--color k' with U.air selects k.air), then any name.* field.
    """

    def __init__(self, case: CaseReader, time: str, velocity_field_name: str):
        self.case, self.time = case, time
        parts = velocity_field_name.split(".", 1)
        self.phase = parts[1] if len(parts) == 2 else None

    def available_fields(self) -> List[str]:
        folder = self.case.case_dir / self.time
        return sorted(p.name for p in folder.iterdir() if p.is_file())

    def resolve(self, name: str) -> str:
        candidates = [name] + ([f"{name}.{self.phase}"] if self.phase else [])
        candidates += sorted(p.name for p in (self.case.case_dir / self.time).glob(f"{name}.*"))
        for candidate in candidates:
            if self.case.has_field(self.time, candidate):
                if candidate != name:
                    log(f"colouring by {candidate} (for --color {name})")
                return candidate
        raise FileNotFoundError(f"no field '{name}' at t = {self.time}; available: "
                                f"{', '.join(self.available_fields())}")


@dataclass
class PlotAnnotation:
    """Texts shown around the plot."""
    title: str
    details: List[str]


class PlotScale:
    """Converts the relative sizes of the settings into data units, points and inches.

    [L]  sizes are fractions of the characteristic length L of the section;
    [em] sizes are multiples of the base font size, which is itself a fraction of L.
    The paper scale maps L to FigureSettings.domain_length_inches, reduced if the longer
    side of the plot would exceed FigureSettings.max_side_inches.
    """

    POINTS_PER_INCH = 72.0

    def __init__(self, section: PlaneSection, figure: FigureSettings):
        self.figure = figure
        self.length = section.characteristic_length
        self.padding = figure.axes_padding * self.length
        self.plotted_extent = section.extent + 2.0 * self.padding
        self.inches_per_unit = min(figure.domain_length_inches / self.length,
                                   figure.max_side_inches / float(self.plotted_extent.max()))
        self.font_size_pt = max(self.points(figure.font_size), figure.min_font_size_pt)

    def data(self, fraction: float) -> float:
        """[L] -> data units (metres)."""
        return fraction * self.length

    def points(self, fraction: float) -> float:
        """[L] -> typographic points on paper (line widths, fonts)."""
        return fraction * self.length * self.inches_per_unit * self.POINTS_PER_INCH

    def em_inches(self, ems: float) -> float:
        """[em] -> inches on paper."""
        return ems * self.font_size_pt / self.POINTS_PER_INCH

    @property
    def plot_size_inches(self) -> np.ndarray:
        return self.plotted_extent * self.inches_per_unit


class StreamlinePlotter:
    """Draws section outline, streamlines, optional velocity vectors and a colour bar.

    All sizes come from PlotSettings through PlotScale (no absolute sizes in here).
    """

    def __init__(self, section: PlaneSection, plane: CrossSectionPlane,
                 settings: Optional[PlotSettings] = None):
        self.section = section
        self.plane = plane
        self.settings = settings or PlotSettings()
        self.scale = PlotScale(section, self.settings.figure)

    def render(self, streamlines: List[Streamline], coloring: LineColoring,
               vectors: Sequence[VelocityVector], vector_layout: Optional[VelocityVectorLayout],
               annotation: PlotAnnotation, output: Optional[Path], show: bool = False,
               dpi: Optional[int] = None) -> None:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, scale = self.settings.figure, self.scale
        axis_font = scale.font_size_pt * figure.axis_font_scale
        fig, ax, cax = self._create_figure(plt, coloring.is_colored, bool(vectors),
                                           len(annotation.details))
        self._draw_domain(ax)
        mappable = self._draw_streamlines(ax, streamlines, coloring)
        if vectors:
            self._draw_vectors(fig, ax, vectors, vector_layout)
        if mappable is not None:
            colorbar = fig.colorbar(mappable, cax=cax)
            colorbar.set_label(coloring.label, fontsize=axis_font)
            colorbar.ax.tick_params(labelsize=axis_font)
        lower, upper = self.section.lower_corner, self.section.upper_corner
        ax.set_xlim(lower[0] - scale.padding, upper[0] + scale.padding)
        ax.set_ylim(lower[1] - scale.padding, upper[1] + scale.padding)
        ax.set_aspect("equal")
        ax.set_xlabel(self.plane.axis_label(0), fontsize=axis_font)
        ax.set_ylabel(self.plane.axis_label(1), fontsize=axis_font)
        ax.tick_params(labelsize=axis_font)
        self._draw_text(fig, annotation)
        if output is not None:
            fig.savefig(output, dpi=dpi or figure.dpi)
            log(f"written {output}")
        if show:
            plt.show()
        plt.close(fig)

    def _draw_text(self, fig, annotation: PlotAnnotation) -> None:
        figure, scale = self.settings.figure, self.scale
        height, left = fig.get_figheight(), scale.em_inches(figure.margin_right_em)
        title_y = scale.em_inches(figure.title_offset_em)
        details_y = title_y + scale.em_inches(figure.title_gap_em)
        fig.text(left / fig.get_figwidth(), 1.0 - title_y / height, annotation.title,
                 fontsize=scale.font_size_pt * figure.title_font_scale, fontweight="bold",
                 va="top", ha="left")
        fig.text(left / fig.get_figwidth(), 1.0 - details_y / height,
                 "\n".join(annotation.details), fontsize=scale.font_size_pt, va="top",
                 ha="left", linespacing=figure.line_spacing)

    def _create_figure(self, plt, with_colorbar: bool, with_vector_key: bool, detail_lines: int):
        figure, scale = self.settings.figure, self.scale
        em = scale.em_inches
        plot_w, plot_h = scale.plot_size_inches
        colorbar_space = em(figure.colorbar_gap_em + figure.colorbar_width_em
                            + figure.colorbar_label_em) if with_colorbar else 0.0
        top = em(figure.title_offset_em + figure.title_gap_em
                 + detail_lines * figure.line_spacing + figure.text_gap_em)
        bottom = em(figure.margin_bottom_em + (figure.vector_key_em if with_vector_key else 0.0))
        margin_left, margin_right = em(figure.margin_left_em), em(figure.margin_right_em)
        content_w = plot_w + colorbar_space
        fig_w = max(margin_left + content_w + margin_right, em(figure.min_width_em))
        left = margin_left + 0.5 * (fig_w - margin_left - content_w - margin_right)
        fig_h = bottom + plot_h + top
        fig = plt.figure(figsize=(fig_w, fig_h))
        ax = fig.add_axes([left / fig_w, bottom / fig_h, plot_w / fig_w, plot_h / fig_h])
        cax = None
        if with_colorbar:
            cax = fig.add_axes([(left + plot_w + em(figure.colorbar_gap_em)) / fig_w,
                                bottom / fig_h, em(figure.colorbar_width_em) / fig_w,
                                plot_h / fig_h])
        return fig, ax, cax

    def _draw_domain(self, ax) -> None:
        from matplotlib.collections import LineCollection, PolyCollection
        section, style = self.section, self.settings.boundaries
        ax.add_collection(PolyCollection([section.vertices[p] for p in section.polygons],
                                         facecolors=style.fill_color, edgecolors="none",
                                         zorder=0))
        segments = section.vertices[section.boundary_segments]
        is_wall = section.boundary_is_impermeable
        ax.add_collection(LineCollection(segments[is_wall], colors=style.wall_color,
                                         linewidths=self.scale.points(style.wall_width),
                                         zorder=3, capstyle="projecting"))
        if (~is_wall).any():
            ax.add_collection(LineCollection(segments[~is_wall], colors=style.opening_color,
                                             linewidths=self.scale.points(style.opening_width),
                                             zorder=3))

    def _draw_streamlines(self, ax, streamlines: List[Streamline], coloring: LineColoring):
        from matplotlib.collections import LineCollection
        if not streamlines:
            return None
        style = self.settings.streamlines
        width = self.scale.points(style.line_width)
        if not coloring.is_colored:
            ax.add_collection(LineCollection([l.points for l in streamlines], colors="black",
                                             linewidths=width, zorder=2))
            return None
        segments = np.concatenate([np.stack([l.points[:-1], l.points[1:]], axis=1)
                                   for l in streamlines])
        values = coloring.sampler(segments.mean(axis=1))[:, 0]
        collection = LineCollection(segments, cmap=style.colormap, norm=coloring.norm(),
                                    linewidths=width * style.colored_width_scale, zorder=2,
                                    capstyle="round")
        collection.set_array(np.ma.masked_invalid(values))
        ax.add_collection(collection)
        return collection

    def _draw_vectors(self, fig, ax, vectors: Sequence[VelocityVector],
                      layout: VelocityVectorLayout) -> None:
        style, scale = self.settings.vectors, self.scale
        tails = np.array([v.tail for v in vectors])
        velocity = np.array([v.velocity for v in vectors])
        arrow = dict(color="black", angles="xy", scale_units="xy",
                     scale=1.0 / layout.length_per_speed, units="xy", width=layout.shaft_width,
                     headwidth=style.head_width, headlength=style.head_length,
                     headaxislength=style.head_axis_length, minshaft=style.shrink_below_heads)
        # white copy with a thick outline underneath: a halo separating arrows from lines
        ax.quiver(tails[:, 0], tails[:, 1], velocity[:, 0], velocity[:, 1], pivot="tail",
                  zorder=4, edgecolor="white", linewidth=scale.points(style.halo_width),
                  **{**arrow, "color": "white"})
        quiver = ax.quiver(tails[:, 0], tails[:, 1], velocity[:, 0], velocity[:, 1],
                           pivot="tail", zorder=5, **arrow)
        key_speed = float(f"{layout.reference_speed:.1g}")
        key_y = scale.em_inches(self.settings.figure.vector_key_offset_em) / fig.get_figheight()
        ax.quiverkey(quiver, ax.get_position().x1, key_y, key_speed, f"{key_speed:g} m/s",
                     labelpos="W", coordinates="figure",
                     fontproperties={"size": scale.font_size_pt})


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------

class StreamlinePlotApplication:
    """Command-line front end: reads the case, builds the streamlines, writes the picture."""

    def __init__(self, options: argparse.Namespace):
        self.options = options
        self.settings = self.load_settings(options)
        self.case = CaseReader(Path(options.case))

    @staticmethod
    def load_settings(options: argparse.Namespace) -> PlotSettings:
        """Defaults <- plotStreamlines node in utils.cfg <- --config file."""
        paths = [PlotSettings.default_file()] if PlotSettings.default_file().is_file() else []
        if options.config:
            if not Path(options.config).is_file():
                raise FileNotFoundError(f"settings file {options.config} not found")
            paths.append(Path(options.config))
        return PlotSettings.load(paths)

    def run(self) -> Path:
        opts = self.options
        case, mesh = self.case, self.case.mesh
        time = case.resolve_time(opts.field, opts.time)
        plane = self._build_plane()
        section = MeshSlicer(mesh).cut(plane)

        velocity_field = case.read_field(time, opts.field)
        if velocity_field.value_type != "vector":
            raise ValueError(f"'{opts.field}' is not a vector field")
        section.classify_boundaries(velocity_field, self.settings.boundaries)
        velocity = SectionFieldSampler(section, section.nodal_values(
            velocity_field, plane.in_plane_components, BoundaryTreatment.IMPERMEABLE_BOUNDARIES))

        stream_function = StreamFunction(section, velocity, section.opening_face_values(
            velocity_field, plane.in_plane_components))
        streamlines, flux_step = StreamlineExtractor(
            section, stream_function, self.settings.streamlines,
            self.settings.numerics).extract(opts.lines)
        report = StreamlineQualityReport(section, streamlines, velocity)
        log(report.summary())

        coloring = self._build_coloring(section, velocity_field, time)
        vectors, layout = [], None
        if opts.vectors:
            layout, vectors = VelocityVectorLayout.best_layout(
                section, velocity, streamlines, self.settings.vectors, opts.vector_reference)

        output = Path(opts.output) if opts.output else \
            Path(opts.case) / f"{opts.field.replace('.', '')}.png"
        case_name = Path(opts.case).resolve().name
        annotation = PlotAnnotation(
            title=f"{case_name}:  {opts.field} streamlines,  t = {time} s",
            details=[f"cross-section: {plane.describe()}",
                     f"{len(streamlines)} streamlines, equal flux between neighbours "
                     f"\u0394\u03c8 = {flux_step:.3g} m\u00b2/s (line density \u221d |U|)",
                     f"lines show the divergence-free part of the in-plane velocity; "
                     f"non-solenoidal part: {100 * stream_function.fit_residual:.0f} %"])
        StreamlinePlotter(section, plane, self.settings).render(
            streamlines, coloring, vectors, layout, annotation, output, opts.show, opts.dpi)
        return output

    def _build_plane(self) -> CrossSectionPlane:
        opts, mesh = self.options, self.case.mesh
        low, high = mesh.bounding_box
        origin = opts.origin if opts.origin is not None else 0.5 * (low + high)
        if opts.normal is not None:
            return CrossSectionPlane(origin, normal=opts.normal, up=opts.up)
        if opts.plane in NAMED_PLANES:
            return CrossSectionPlane.named(opts.plane, origin)
        empty_normal = mesh.empty_patch_normal()   # 'auto': 2D mesh -> plane parallel to it
        if empty_normal is not None:
            dominant = int(np.argmax(np.abs(empty_normal)))
            if abs(abs(empty_normal[dominant]) - 1.0) < 1e-6:
                name = {0: "yz", 1: "xz", 2: "xy"}[dominant]
                return CrossSectionPlane.named(name, origin)
            return CrossSectionPlane(origin, normal=empty_normal, up=opts.up)
        return CrossSectionPlane.named("xy", origin)

    def _build_coloring(self, section: PlaneSection, velocity_field: VolumeField,
                        time: str) -> LineColoring:
        """--color absent: black; --color without a name or 'magnitude': |velocity field|;
        --color NAME: any field of the time step (scalars by value, vectors by magnitude)."""
        opts = self.options
        if opts.color is None or opts.color == BLACK_COLOR:
            return LineColoring.black()
        scale = ColorScale(opts.color_scale)
        value_range = tuple(opts.color_range) if opts.color_range else None
        if opts.color in ("", VELOCITY_MAGNITUDE_COLOR):
            return LineColoring.from_field(section, velocity_field, scale, value_range)
        name = ColorFieldResolver(self.case, time, opts.field).resolve(opts.color)
        return LineColoring.from_field(section, self.case.read_field(time, name), scale,
                                       value_range)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot streamlines of an OpenFOAM velocity field on a cross-section plane. "
                    "Streamlines are equal-flux iso-lines of the stream function: their spacing "
                    "is inversely proportional to the local speed, and every line is closed or "
                    "runs from boundary to boundary.")
    parser.add_argument("field", nargs="?", default="U", help="velocity field, e.g. U.air")
    parser.add_argument("--case", default=".", help="case directory (default: .)")
    parser.add_argument("--time", default="latest", help="time directory (default: latest)")
    plane = parser.add_argument_group("cross-section plane")
    plane.add_argument("--plane", choices=["auto"] + sorted(NAMED_PLANES), default="auto",
                       help="named plane; 'auto' = parallel to the empty patches of a 2D mesh, "
                            "otherwise xy (default: auto)")
    plane.add_argument("--origin", type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="point on the plane (default: mesh bounding-box centre)")
    plane.add_argument("--normal", type=float, nargs=3, metavar=("NX", "NY", "NZ"),
                       help="plane normal; overrides --plane")
    plane.add_argument("--up", type=float, nargs=3, metavar=("UX", "UY", "UZ"),
                       help="direction shown upwards in the plot (with --normal)")
    look = parser.add_argument_group("appearance")
    look.add_argument("--color", nargs="?", const="", metavar="FIELD",
                      help="colour the streamlines by a field of the time step: scalars by "
                           "value, vectors by magnitude (e.g. k.air, p, alpha.particles; "
                           "'k' with U.air selects k.air). --color without a field name: "
                           "|U| of the plotted velocity. Without --color: black lines")
    look.add_argument("--color-scale", choices=[c.value for c in ColorScale], default="linear",
                      help="colour scale (default: linear)")
    look.add_argument("--color-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                      help="colour range (default: full range of the field on the section)")
    look.add_argument("--vectors", action="store_true",
                      help="draw black velocity vectors along the streamlines")
    look.add_argument("--vector-reference", type=float, metavar="SPEED",
                      help="speed [m/s] drawn with the reference arrow length (default: chosen "
                           "automatically so that most streamlines get an arrow); lower values "
                           "give longer arrows")
    look.add_argument("--lines", type=int,
                      help="number of equal-flux levels (default: streamlines.count of the "
                           "settings)")
    look.add_argument("-o", "--output", help="output image (default: <field without dots>.png)")
    look.add_argument("--dpi", type=int, help="image resolution (default: figure.dpi)")
    look.add_argument("--show", action="store_true", help="also open an interactive window")
    config = parser.add_argument_group("settings")
    config.add_argument("--config", metavar="FILE",
                        help="JSON settings applied on top of utils.cfg (only the keys to "
                             "change are needed)")
    config.add_argument("--print-config", action="store_true",
                        help="print the effective settings (with documentation) and exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    options = build_argument_parser().parse_args(argv)
    try:
        if options.print_config:
            print(StreamlinePlotApplication.load_settings(options).to_json(), end="")
            return 0
        StreamlinePlotApplication(options).run()
    except (FileNotFoundError, ValueError, FoamFormatError) as error:
        log(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
