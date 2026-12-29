"""Only actuator units and joint limits used by the evaluation worker."""
from dataclasses import dataclass

LOWER = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0)
UPPER = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.039)


@dataclass(frozen=True)
class Config:
    horizon: int = 4
    execute: int = 1
    feedback: str = "measured"
    touch: str = "sequence"
    max_step: float = 0.05
    arm_scale: float = 0.05
    grip_scale: float = 0.039

    def __post_init__(self):
        if self.horizon != 4 or self.execute != 1:
            raise ValueError("expected 4 predictions and one executed target")
