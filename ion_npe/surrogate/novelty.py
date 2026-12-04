"""Novelty radius shared by the hybrid-search clouds."""


def elite_novelty_radius(scale):
    """Radius for the elite cloud, the same rule the local clouds already use.

    The elite pool is drawn at the widest proposal scale of the round. The
    radius follows that scale, capped at 0.03, so a shrunk trust region can
    still place mutually novel elite points.
    """
    return min(0.03, max(0.003, 0.06 * float(scale)))
