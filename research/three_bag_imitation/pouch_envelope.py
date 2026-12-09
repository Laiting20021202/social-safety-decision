"""Conservative compound boxes for the measured film and filling in MoveIt."""
import math


def padded_sections(size, radius):
    """Outer approximation of a rectangular cross-section plus a metric error disk.

    Width grows toward the side welds. The thickness of each overlapping box
    uses the largest possible thickness throughout the corresponding interval.
    The full longitudinal allowance is retained at both ends.
    """
    thickness, width, length = size
    core_x = thickness / 2 - radius
    core_y = width / 2 - radius
    if radius <= 0 or min(core_x, core_y, length) <= 0:
        raise ValueError("Invalid measured pouch cross-section")
    cuts = (0., .5, .8, .95, 1.)
    for start, end in zip(cuts, cuts[1:]):
        yield [2 * (core_x + radius * math.sqrt(1 - start*start)),
               2 * (core_y + radius * end), length]


def measured_sections(complete_weld, recent_weld=False):
    # The 118 mm wide seal and up to 16 mm thick, narrower filled portion
    # retain separate envelopes. The force solver uses a 5 mm thick weld.
    allowance = .006 if complete_weld else (.007 if recent_weld else .009)
    yield from padded_sections([.026, .118 + 2*allowance, .186], allowance)
    yield from padded_sections([.036, .128, .170], .009)
