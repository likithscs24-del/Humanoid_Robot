"""MDP terms for the OP3 velocity task.

Generic terms come from mjlab (mjlab.envs.mdp and mjlab.tasks.velocity.mdp).
The modules below add the terms unitree_rl_mjlab uses on top of those (gait phase,
feet-gait reward, stand-still, flat-ground foot height / clearance).
"""

from mjlab.envs.mdp import *  # noqa: F401, F403
from mjlab.tasks.velocity.mdp import *  # noqa: F401, F403

from .observations import *  # noqa: F401, F403
from .events import *  # noqa: F401, F403
from .lift_command import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .velocity_command import *  # noqa: F401, F403