"""Look-ahead ILP heuristic for yard retrieval with a fixed vessel sequence."""

import logging
from time import perf_counter

import numpy as np
import pulp
from envs.stowage_aec import StowageAEC
from envs.stowage_gym import StateIds

logger = logging.getLogger(__name__)


class ILPStowageSolver:
    def __init__(self, env, lookahead_steps: int = 3, time_limit: int = 10):
        self.env = env
        self.lookahead_steps = lookahead_steps
        self.time_limit = time_limit

    def solve_episode(self) -> tuple[float, list[int], dict]:
        self.env.reset()
        total_reward = 0.0
        actions = []
        episode_info = {"total_shifters": 0, "vessel_slots_filled": 0, "steps": 0, "ilp_solve_times": []}

        while True:
            valid_actions = self._get_current_valid_actions()
            if not valid_actions:
                logger.warning("Ending episode with no valid actions")
                break

            start = perf_counter()
            action = self._solve_step_ilp(valid_actions)
            if len(valid_actions) > 1:
                episode_info["ilp_solve_times"].append(perf_counter() - start)
            if action is None:
                raise RuntimeError(f"ILP returned no feasible action at step {len(actions)}")

            _, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            actions.append(action)
            episode_info.update(
                steps=len(actions),
                total_shifters=info.get("total_shifters", 0),
                vessel_slots_filled=info.get("vessel_slots_filled", 0),
            )
            if terminated or truncated:
                break

        return total_reward, actions, episode_info

    def _get_current_valid_actions(self) -> list[int]:
        return np.flatnonzero(self.env.action_masks()).tolist()

    def _yard_index(self, action: int) -> int:
        """Map an environment action to a physical yard slot."""
        return action

    def _solve_step_ilp(self, valid_actions: list[int]) -> int | None:
        if not valid_actions:
            return None
        if len(valid_actions) == 1:
            return valid_actions[0]
        return self._solve_multistep_ilp(valid_actions)

    def _solve_multistep_ilp(self, valid_actions: list[int]) -> int | None:
        occupied = np.count_nonzero(self.env.yard_state[:, StateIds.IS_OCCUPIED.value])
        horizon = max(1, min(self.lookahead_steps, occupied))
        return self._solve(valid_actions, horizon)

    def _solve_single_step_ilp(self, valid_actions: list[int]) -> int | None:
        return self._solve(valid_actions, 1)

    def _solve(self, valid_actions: list[int], horizon: int) -> int | None:
        """Require one move now. Future moves are optional and use the same yard snapshot."""
        if not valid_actions:
            return None
        yard = self.env.yard_state.copy()
        problem = pulp.LpProblem("Stowage", pulp.LpMinimize)
        objective = []
        first_step = {}
        for step in range(horizon):
            candidates = valid_actions if step == 0 else self._estimate_future_valid_actions(step, yard)
            variables = {
                action: pulp.LpVariable(f"step_{step}_action_{action}", cat="Binary") for action in candidates
            }
            if step == 0:
                first_step = variables
            # Keep the original constraint order so CBC breaks cost ties consistently.
            if horizon > 1 and variables:
                problem += pulp.lpSum(variables.values()) <= 1

            for action, variable in variables.items():
                shifters = self._calculate_shifters_needed(self._yard_index(action), yard, step)
                penalty = step * self.env.time_penalty_coef if step else 0
                objective.append((shifters + penalty) * (1.0 / (step + 1)) * variable)

        problem += pulp.lpSum(first_step.values()) == 1
        problem += pulp.lpSum(objective)
        solver = pulp.PULP_CBC_CMD(
            msg=False, timeLimit=self.time_limit * horizon, threads=4 if horizon > 1 else None
        )
        status = problem.solve(solver)
        if status == pulp.LpStatusOptimal or (horizon > 1 and status == pulp.LpStatusNotSolved):
            for action, variable in first_step.items():
                if variable.value() is not None and variable.value() > 0.5:
                    return action
        return None

    def _estimate_future_valid_actions(self, step: int, initial_state: np.ndarray) -> list[int]:
        return np.flatnonzero(initial_state[:, StateIds.IS_OCCUPIED.value] == 1).tolist()

    def _calculate_shifters_needed(self, action: int, yard_state: np.ndarray, step: int) -> int:
        """Count occupied tiers above the selected yard slot."""
        occupied = yard_state[:, StateIds.IS_OCCUPIED.value] == 1
        if not 0 <= action < len(yard_state) or not occupied[action]:
            return 999
        bay, row, tier = yard_state[action, :3]
        return int(
            np.count_nonzero(
                occupied
                & (yard_state[:, StateIds.BAY.value] == bay)
                & (yard_state[:, StateIds.ROW.value] == row)
                & (yard_state[:, StateIds.TIER.value] > tier)
            )
        )


def run_ilp_solver_demo(env_config: dict | None = None):
    if env_config is None:
        env_config = {
            "vessel_shape": (8, 5, 8),
            "yard_shape": (8, 5, 8),
            "num_containers": 200,
            "group_num": 5,
            "num_cranes": 3,
            "group_placement": "random",
            "seed": 4307,
            "time_penalty_coef": 0.002,
        }
    return run_demo(ILPStowageSolver, StowageAEC(config=env_config))


def run_demo(solver_class, env):
    solver = solver_class(env, lookahead_steps=200, time_limit=10000)
    total_reward, actions, info = solver.solve_episode()
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total steps: {info['steps']}")
    print(f"Total shifters: {info['total_shifters']}")
    print(f"Filled vessel slots: {info['vessel_slots_filled']}")
    print(f"Action sequence: {actions}")
    return total_reward, actions, info


if __name__ == "__main__":
    run_ilp_solver_demo()
