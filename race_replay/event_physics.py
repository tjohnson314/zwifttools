"""Event equipment overrides for replay physics; unassigned fields retain the reference bike."""

import math
from dataclasses import dataclass, replace

from bike_comparison.bike_data import BikeSetup, get_bike_database, get_bike_stats


OVERRIDE_KEYS = (
    'bike_grams', 'bike_cda_bias',
    'front_wheel_grams', 'front_wheel_cda_bias', 'front_wheel_crr',
    'rear_wheel_grams', 'rear_wheel_cda_bias', 'rear_wheel_crr',
)


@dataclass(frozen=True)
class ReplayEquipment:
    setup: BikeSetup
    crr: float | None = None
    assigned: bool = False

    @property
    def label(self) -> str:
        if self.assigned:
            crr = f'{self.crr:g}' if self.crr is not None else 'route surfaces'
            return (
                f'Event-assigned equipment: {self.setup.weight_kg:.3f} kg, '
                f'CdA bias {self.setup.cda_bias:+.4f} m^2, Crr {crr}; '
                f'upgrade level {self.setup.upgrade_level}. Unspecified fields use the reference bike'
            )
        return 'Reference bike: level 5 Tarmac SL9 + Princeton Wake'


def resolve_event_equipment(tags: list[str], reference: BikeSetup) -> ReplayEquipment:
    raw_values = {}
    for tag in tags:
        key, separator, raw = tag.partition('=')
        if separator and key in OVERRIDE_KEYS:
            raw_values[key] = raw
    values = {}
    for key, raw in raw_values.items():
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f'Invalid event equipment override: {key}={raw}') from None
        if not math.isfinite(value) or (
            (key.endswith('_grams') or key.endswith('_crr')) and value < 0
        ):
            raise ValueError(f'Invalid event equipment override: {key}={raw}')
        values[key] = value
    disabled = 'disable_bike_upgrade_physics' in tags
    if not values and not disabled:
        return ReplayEquipment(reference)
    if disabled:
        stock = get_bike_stats(reference.frame_id, reference.wheel_id, 0)
        if stock is None:
            raise ValueError('Stock reference bike unavailable for disabled upgrade physics')
        reference = stock

    frame_weight = values.get('bike_grams', reference.frame_weight_g)
    frame_bias = values.get('bike_cda_bias', reference.frame_cda_bias)
    wheel_weight = reference.wheel_weight_g
    wheel_bias = reference.wheel_cda_bias
    for suffix, attribute, current in [
        ('grams', 'weight_g', wheel_weight), ('cda_bias', 'cda_bias', wheel_bias),
    ]:
        front, rear = f'front_wheel_{suffix}', f'rear_wheel_{suffix}'
        if front not in values and rear not in values:
            continue
        if front in values and rear in values:
            updated = values[front] + values[rear]
        else:
            axle = 'front' if front in values else 'rear'
            wheel = get_bike_database().wheels[reference.wheel_id]
            component = wheel[axle]
            old = component.get(f'{attribute}_v2')
            if old is None:
                old = component.get(attribute)
            if old is None:
                raise ValueError(f'Reference {axle} wheel {attribute} unavailable for partial override')
            updated = current + values[f'{axle}_wheel_{suffix}'] - float(old)
        if suffix == 'grams':
            wheel_weight = updated
        else:
            wheel_bias = updated

    front_crr = values.get('front_wheel_crr')
    rear_crr = values.get('rear_wheel_crr')
    if front_crr != rear_crr:
        raise ValueError('Replay requires both wheel Crr overrides to be present and equal')
    bias = frame_bias + wheel_bias
    setup = replace(
        reference, weight_kg=(frame_weight + wheel_weight) / 1000,
        cda=reference.cda + bias - reference.cda_bias, cda_bias=bias,
        frame_weight_g=frame_weight, frame_cda_bias=frame_bias,
        wheel_weight_g=wheel_weight, wheel_cda_bias=wheel_bias,
    )
    return ReplayEquipment(setup, crr=front_crr, assigned=True)
