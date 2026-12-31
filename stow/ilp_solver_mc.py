"""ILP heuristic for actions that select both a container and a crane."""

import numpy as np
from envs.stowage_crane_gym import MultiCraneStowageEnv
from ilp_solver import ILPStowageSolver, run_demo


class ILPStowageSolverMC(ILPStowageSolver):
    def _yard_index(self, action: int) -> int:
        yard_slot, _ = self.env._decode_action(action)
        return yard_slot

    def _estimate_future_valid_actions(self, step: int, initial_state: np.ndarray) -> list[int]:
        occupied = super()._estimate_future_valid_actions(step, initial_state)
        cranes = self.env.num_cranes
        return [slot * cranes + crane for slot in occupied for crane in range(cranes)]


def run_ilp_solver_demo(env_config: dict | None = None):
    if env_config is None:
        env_config = {
            "vessel_shape": (8, 5, 8),
            "yard_shape": (8, 5, 8),
            "num_containers": 200,
            "group_num": 8,
            "num_cranes": 3,
            "group_placement": "random",
            "seed": 4307,
            "time_penalty_coef": 0.002,
        }
    return run_demo(ILPStowageSolverMC, MultiCraneStowageEnv(config=env_config))


if __name__ == "__main__":
    run_ilp_solver_demo()
