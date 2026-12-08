"""
Bike data module backed by authoritative Zwift game files.

Frame and wheel stats are sourced from data extracted directly from the Zwift
game install, stored in:

  * zwiftdata/game_frames.json  -- per-frameset weight (grams) and CdA bias (m^2)
  * zwiftdata/game_wheels.json  -- per-wheelset weight (grams) and CdA bias (m^2)

The game encodes aerodynamics as a *CdA bias*: a delta (m^2) applied to the
rider's baseline CdA.  Absolute CdA at the reference rider is therefore

    CdA = BASE_CDA + frame_cda_bias + wheel_cda_bias

Each bike combo exposes this absolute ``cda`` (m^2, at the reference rider)
alongside the raw per-frame/per-wheel biases.  The bike-vs-bike comparison and
best-bike search are differential (evaluated against recorded power), so
BASE_CDA cancels there; it only anchors absolute solo / pacing-planner
predictions.

Frame upgrades are computed from the packaged definitions in game_upgrades.json.
game_frames.json stores stock components and the assigned upgrade path only.
Aero and weight rewards reduce those frame stats; resistance rewards reduce Crr.
Wheels have no upgrade ladder.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .upgrades import load_upgrade_definitions, upgrade_effects

# Baseline absolute CdA (m^2) for a rider on a zero-bias bike at the reference
# rider.  Calibrated by tools/export_frame_stats.py from Zwift Insider flat and
# climb speed tests, with the authoritative game CdA biases kept at 1:1 scale.
# This anchor cancels out of differential comparisons but controls absolute
# solo, pacing-planner, and draft-savings predictions.
BASE_CDA = 0.3042

# Humans/Accessories/Socks/Socks_LightningAero.xml in Accessories.wad.
LIGHTNING_AERO_SOCKS_CDA_BIAS = -0.003

# Map Zwift game frame "type" tokens to the frametype strings used by
# shared.surface_lookup (which drives per-surface CRR selection).
_GAME_TYPE_TO_FRAME_TYPE = {
    'STANDARD': 'Standard',
    'TT': 'TT',
    'GRAVEL': 'Gravel',
    'MOUNTAIN': 'MTB',
    'CRUISER': 'Standard',
    'CONCEPT': 'Tron',
    'TRICYCLE': 'Standard',
    'HANDCYCLE': 'Hand',
    'RECUMBENT': 'Standard',
}

_WHEEL_FRAME_TYPES = {
    ('Cadex', 'Cadex_AR35'): 'Gravel',
    ('Enve', 'EnveG23'): 'Gravel',
    ('Reserve', 'Reserve25GR'): 'Gravel',
    ('Roval', 'RovalTerraAeroCLX'): 'Gravel',
    ('Roval', 'RovalTerraCLX'): 'Gravel',
    ('Zipp', 'Zipp303XPLR'): 'Gravel',
    ('Zwift', 'ZwiftGravel'): 'Gravel',
    ('Zwift', 'ZwiftMountain'): 'MTB',
    ('Zwift', 'ZwiftHandcycle'): 'Hand',
}


def _humanize(text: str, strip_prefix: Optional[str] = None) -> str:
    """Turn a CamelCase/PackedDigits identifier into spaced, readable text."""
    if not text:
        return ''
    text = text.replace('_', ' ')
    if strip_prefix:
        prefix = strip_prefix.replace('_', ' ').strip()
        if prefix and text.lower().lstrip().startswith(prefix.lower()):
            text = text.lstrip()[len(prefix):]
    s = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    s = re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', s)
    s = re.sub(r'(?<=\d)(?=[A-Z][a-z])', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def has_zero_frame_weight(frame: dict) -> bool:
    """Identify placeholder frame components using current-physics weight."""
    component = frame.get('components', {}).get('frame', {})
    weight = component.get('weight_g_v2')
    if weight is None:
        weight = component.get('weight_g')
    return weight == 0


@dataclass
class BikeSetup:
    """Complete bike setup with computed stats (from authoritative game data)."""
    frame_id: str
    frame_name: str
    wheel_id: str
    wheel_name: str
    upgrade_level: int
    cda: float  # Absolute CdA (m²) at the reference rider (BASE_CDA + biases)
    weight_kg: float  # Total bike weight (frame + wheels) in kg
    frame_type: str  # 'Standard', 'TT', 'Gravel', 'MTB', 'Tron', 'Hand'
    # Authoritative game values (base / stage 0)
    cda_bias: float = 0.0        # Total CdA bias (frame + wheels + accessories), m^2
    frame_weight_g: float = 0.0
    frame_cda_bias: float = 0.0
    wheel_weight_g: float = 0.0
    wheel_cda_bias: float = 0.0
    crr_reduction: float = 0.0  # Subtracted from the selected surface's base Crr
    lightning_aero_socks: bool = False

    def __str__(self):
        return f"{self.frame_name} + {self.wheel_name}"


class BikeDatabase:
    """Frames, wheels, and combined stats sourced from the Zwift game files."""

    DATA_DIR = Path(__file__).parent.parent / 'zwiftdata'
    GAME_FRAMES = 'game_frames.json'
    GAME_WHEELS = 'game_wheels.json'
    GAME_UPGRADES = 'game_upgrades.json'

    def __init__(self):
        self.frames: Dict[str, dict] = {}
        self.wheels: Dict[str, dict] = {}
        self.bikes: Dict[Tuple[str, str], dict] = {}  # (frame_id, wheel_id) -> {'cda':[...], 'weight':[...]}
        self._load_data()

    def _read_json(self, name: str):
        with open(self.DATA_DIR / name, encoding='utf-8-sig') as f:
            return json.load(f)

    def _load_data(self):
        self.upgrade_definitions = load_upgrade_definitions(self.DATA_DIR / self.GAME_UPGRADES)
        self._load_frames()
        self._load_wheels()
        self._build_combos()

    def _load_frames(self):
        raw = self._read_json(self.GAME_FRAMES)
        self.frames = {}
        for fr in raw:
            if not isinstance(fr, dict):
                continue
            folder = fr.get('folder')
            if not folder:
                continue
            if has_zero_frame_weight(fr):
                continue
            weight_g = fr.get('frameset_weight_g_effective')
            cda_bias = fr.get('frameset_cda_bias_effective')
            if weight_g is None or cda_bias is None:
                # Incomplete frameset (e.g. missing frame or fork) -- skip.
                continue
            make = fr.get('make') or ''
            display_name = fr.get('display_name')
            if display_name:
                model = display_name.strip()
                if make and model.lower().startswith(make.lower() + ' '):
                    model = model[len(make):].lstrip()
            else:
                model = _humanize(fr.get('name') or folder, strip_prefix=make)
            if not model:
                model = _humanize(folder)
            frame_type = _GAME_TYPE_TO_FRAME_TYPE.get(fr.get('type'), 'Standard')
            level = fr.get('level')
            effects = [upgrade_effects(self.upgrade_definitions, fr.get('level_up'), level)
                       for level in range(6)]
            cda_stages = [cda_bias - aero for aero, _, _ in effects]
            wt_stages = [weight_g - weight for _, weight, _ in effects]
            self.frames[folder] = {
                'frameid': folder,
                'framemake': make,
                'framemodel': model,
                'frametype': frame_type,
                'framewheeltype': 'any',
                'framelevel': int(level) if isinstance(level, (int, float)) else 0,
                'frameprice': fr.get('price'),      # whole-bike Drops price
                'frameupgradelevel': '',
                'frameweight_g': weight_g,
                'framecda_bias': cda_bias,
                'framecda_bias_stages': cda_stages[:6],
                'frameweight_g_stages': wt_stages[:6],
                'framecrr_reduction_stages': [resistance for _, _, resistance in effects],
                'frameyear': fr.get('year'),
                'frameclass': fr.get('class'),
                'halo_bike': fr.get('halo_bike', False),
                'custom_front_wheel': fr.get('custom_front_wheel'),
                'custom_rear_wheel': fr.get('custom_rear_wheel'),
            }

    def _load_wheels(self):
        raw = self._read_json(self.GAME_WHEELS)
        self.wheels = {}
        seen = set()
        for wh in raw:
            if not isinstance(wh, dict):
                continue
            is_integrated_wheel = str(wh.get('name') or '').startswith('LOC_BIKE_')
            matching_frames = [
                frame for frame in self.frames.values()
                if frame.get('custom_front_wheel') in wh.get('front_refs', [])
                and frame.get('custom_rear_wheel') in wh.get('rear_refs', [])
            ]
            if len(matching_frames) > 1 and any(frame['halo_bike'] for frame in matching_frames):
                raise ValueError(f"Shared custom wheelset on a Halo bike: {wh.get('model')}")
            owner_frame_id = (
                matching_frames[0]['frameid']
                if len(matching_frames) == 1
                and (matching_frames[0]['halo_bike'] or is_integrated_wheel)
                else None
            )
            # Keep mapped fixed-wheel bike configurations, but record their
            # sole legal owner. Other bike-integrated wheels remain unavailable
            # because they do not belong to a supported fixed-wheel configuration.
            if is_integrated_wheel and owner_frame_id is None:
                continue
            weight_g = wh.get('pair_weight_g_effective')
            cda_bias = wh.get('pair_cda_bias_effective')
            if weight_g is None or cda_bias is None:
                continue
            brand = wh.get('brand') or ''
            model = wh.get('model') or ''
            wheel_id = _slug(f'{brand}{model}')
            if not wheel_id or wheel_id in seen:
                # Ensure uniqueness for the rare duplicate slug.
                base = wheel_id or 'wheel'
                i = 2
                while f'{base}{i}' in seen:
                    i += 1
                wheel_id = f'{base}{i}'
            seen.add(wheel_id)
            level = wh.get('level')
            fits_frame = _WHEEL_FRAME_TYPES.get((brand, model), 'Standard,TT')
            if owner_frame_id in self.frames:
                fits_frame = self.frames[owner_frame_id]['frametype']
            self.wheels[wheel_id] = {
                'front': wh.get('front', {}),
                'rear': wh.get('rear', {}),
                'wheelid': wheel_id,
                'wheelmake': brand,
                'wheelmodel': _humanize(model, strip_prefix=brand),
                'wheelfitsframe': fits_frame,
                'wheelownerframeid': owner_frame_id,
                'wheellevel': int(level) if isinstance(level, (int, float)) else 0,
                'wheelprice': wh.get('price'),
                'wheelweight_g': weight_g,
                'wheelcda_bias': cda_bias,
                # TT-specific CdA bias (deep/disc wheels are more aero on a TT
                # bike); falls back to the road bias when the game omits it.
                'wheelcda_bias_tt': (wh.get('pair_cda_bias_tt')
                                     if wh.get('pair_cda_bias_tt') is not None else cda_bias),
            }
        for frame in self.frames.values():
            if frame['halo_bike'] and not any(
                    wheel['wheelownerframeid'] == frame['frameid'] for wheel in self.wheels.values()):
                raise ValueError(f"Missing custom wheelset for Halo bike: {frame['frameid']}")

    @staticmethod
    def _wheel_fits_frame(frame: dict, wheel: dict) -> bool:
        owner = wheel.get('wheelownerframeid')
        if owner and owner != frame['frameid']:
            return False
        fits = [value.strip() for value in wheel.get('wheelfitsframe', 'Standard,TT').split(',')]
        return frame.get('frametype', 'Standard') in fits

    @staticmethod
    def _wheel_bias_for_frame(frame: dict, wheel: Optional[dict]) -> float:
        """CdA bias a wheelset applies on a given frame. TT frames use the
        wheel's TT-specific bias (deep/disc wheels help TT bikes more)."""
        if not wheel:
            return 0.0
        if (frame.get('frametype') or '').upper() == 'TT' and wheel.get('wheelcda_bias_tt') is not None:
            return float(wheel.get('wheelcda_bias_tt') or 0.0)
        return float(wheel.get('wheelcda_bias') or 0.0)

    @staticmethod
    def _frame_stage(frame: dict, upgrade_level: int = 0) -> Tuple[float, float]:
        """(cda_bias, weight_g) for the frame at a given upgrade stage (0..5)."""
        level = max(0, min(5, int(upgrade_level or 0)))
        cda_stages = frame.get('framecda_bias_stages')
        wt_stages = frame.get('frameweight_g_stages')
        cda = cda_stages[level] if cda_stages else frame.get('framecda_bias', 0.0)
        wt = wt_stages[level] if wt_stages else frame.get('frameweight_g', 0.0)
        return float(cda or 0.0), float(wt or 0.0)

    def _combo_cda_weight(self, frame: dict, wheel: Optional[dict], upgrade_level: int = 0) -> Tuple[float, float]:
        frame_bias, frame_wt = self._frame_stage(frame, upgrade_level)
        wheel_bias = self._wheel_bias_for_frame(frame, wheel)
        wheel_wt = float(wheel.get('wheelweight_g') or 0.0) if wheel else 0.0
        cda = BASE_CDA + frame_bias + wheel_bias
        weight_kg = (frame_wt + wheel_wt) / 1000.0
        return cda, weight_kg

    def _build_combos(self):
        """Precompute (frame, wheel) combos with per-upgrade-stage cda/weight arrays."""
        self.bikes = {}
        for fid, frame in self.frames.items():
            is_halo_frame = any(w.get('wheelownerframeid') == fid for w in self.wheels.values())
            if not is_halo_frame:
                # Built-in / no separate wheelset option (wheel_id == '')
                builtin = [self._combo_cda_weight(frame, None, lvl) for lvl in range(6)]
                self.bikes[(fid, '')] = {
                    'cda': [c for c, _ in builtin],
                    'weight': [w for _, w in builtin],
                }
            for wid, wheel in self.wheels.items():
                if is_halo_frame != bool(wheel.get('wheelownerframeid') == fid):
                    continue
                if not self._wheel_fits_frame(frame, wheel):
                    continue
                stages = [self._combo_cda_weight(frame, wheel, lvl) for lvl in range(6)]
                self.bikes[(fid, wid)] = {
                    'cda': [c for c, _ in stages],
                    'weight': [w for _, w in stages],
                }

    def get_bike_stats(self, frame_id: str, wheel_id: Optional[str] = None, upgrade_level: int = 0,
                       lightning_aero_socks: bool = False) -> Optional[BikeSetup]:
        """Get complete bike stats for a frame/wheel combination (game data).

        Args:
            frame_id: Frame folder id (e.g. 'CanyonAeroad2024').
            wheel_id: Wheel id, or None/'' for the frame's built-in wheels.
            upgrade_level: Frame upgrade stage 0-5. Applies packaged rewards;
                wheels are unaffected (no wheel upgrade ladder).
            lightning_aero_socks: Apply the accessory's -0.003 m^2 CdA bias.
        """
        frame = self.frames.get(frame_id)
        if not frame:
            return None

        lookup_wheel_id = wheel_id if wheel_id else ''
        wheel = self.wheels.get(lookup_wheel_id) if lookup_wheel_id else None
        if lookup_wheel_id and wheel is None:
            return None
        owned_wheel = next((w for w in self.wheels.values()
                            if w.get('wheelownerframeid') == frame_id), None)
        if owned_wheel and wheel is not owned_wheel:
            return None
        if wheel and not self._wheel_fits_frame(frame, wheel):
            return None

        level = max(0, min(5, int(upgrade_level or 0)))
        cda, weight_kg = self._combo_cda_weight(frame, wheel, level)
        frame_bias, frame_wt = self._frame_stage(frame, level)
        wheel_bias = self._wheel_bias_for_frame(frame, wheel)
        accessory_bias = LIGHTNING_AERO_SOCKS_CDA_BIAS if lightning_aero_socks else 0.0

        return BikeSetup(
            frame_id=frame_id,
            frame_name=f"{frame['framemake']} {frame['framemodel']}".strip() or frame_id,
            wheel_id=lookup_wheel_id,
            wheel_name=(f"{wheel['wheelmake']} {wheel['wheelmodel']}".strip() if wheel else '(Built-in wheels)'),
            upgrade_level=level,
            cda=cda + accessory_bias,
            weight_kg=weight_kg,
            frame_type=frame.get('frametype', 'Standard'),
            cda_bias=frame_bias + wheel_bias + accessory_bias,
            frame_weight_g=frame_wt,
            frame_cda_bias=frame_bias,
            wheel_weight_g=(float(wheel.get('wheelweight_g') or 0.0) if wheel else 0.0),
            wheel_cda_bias=wheel_bias,
            crr_reduction=frame['framecrr_reduction_stages'][level],
            lightning_aero_socks=lightning_aero_socks,
        )

    def list_frames(self, frame_type: Optional[str] = None) -> List[dict]:
        """List all frames, optionally filtered by type."""
        frames = list(self.frames.values())
        if frame_type:
            frames = [f for f in frames if f.get('frametype', '').lower() == frame_type.lower()]
        return sorted(frames, key=lambda f: f"{f['framemake']} {f['framemodel']}")

    def list_wheels(self) -> List[dict]:
        """List all wheels."""
        return sorted(self.wheels.values(), key=lambda w: f"{w['wheelmake']} {w['wheelmodel']}")

    def get_all_upgrade_levels(self, frame_id: str, wheel_id: str) -> List[BikeSetup]:
        """Return the frame's 6 upgrade stages (0-5) for the given wheel."""
        return [self.get_bike_stats(frame_id, wheel_id, level) for level in range(6)]


# Singleton instance
_db: Optional[BikeDatabase] = None


def get_bike_database() -> BikeDatabase:
    """Get the singleton bike database instance."""
    global _db
    if _db is None:
        _db = BikeDatabase()
    return _db


def get_bike_stats(frame_id: str, wheel_id: str, upgrade_level: int = 0,
                   lightning_aero_socks: bool = False) -> Optional[BikeSetup]:
    """Convenience function to get bike stats."""
    return get_bike_database().get_bike_stats(frame_id, wheel_id, upgrade_level, lightning_aero_socks)


if __name__ == "__main__":
    db = get_bike_database()

    print(f"=== Frames: {len(db.frames)} ===")
    for frame in db.list_frames()[:10]:
        print(f"  {frame['frameid']}: {frame['framemake']} {frame['framemodel']} "
              f"({frame['frametype']}, {frame['frameweight_g']}g, bias {frame['framecda_bias']})")

    print(f"\n=== Wheels: {len(db.wheels)} ===")
    for wheel in db.list_wheels()[:10]:
        print(f"  {wheel['wheelid']}: {wheel['wheelmake']} {wheel['wheelmodel']} "
              f"({wheel['wheelweight_g']}g, bias {wheel['wheelcda_bias']})")

    print("\n=== Example combo ===")
    fid = next(iter(db.frames))
    wid = next(iter(db.wheels))
    setup = db.get_bike_stats(fid, wid)
    if setup:
        print(f"  {setup}")
        print(f"  Frame:  {setup.frame_weight_g}g, CdA bias {setup.frame_cda_bias}")
        print(f"  Wheels: {setup.wheel_weight_g}g, CdA bias {setup.wheel_cda_bias}")
        print(f"  Total:  {setup.weight_kg:.3f} kg, CdA bias {setup.cda_bias:+.4f}")
        print(f"  CdA={setup.cda:.4f} m² (abs @ref rider)")
