import json
from typing import Tuple, Dict, Any
from models import Observation, Action, PullRequest

class RepoReviewerEnv:
    def __init__(self, task_path: str):
        self.task_path = task_path
        self._done = False
        self._current_obs = None
        
        with open(self.task_path, 'r') as f:
            self.task_data = json.load(f)
            
        self._mock_file_system = self.task_data.get("file_system", {})
        self._target_solution = self.task_data.get("target_solution", {})
        self._ci_checks = self.task_data.get("ci_checks", {})
        
    def reset(self) -> Observation:
        pr_data = self.task_data["pr"]
        self._current_obs = Observation(
            current_pr=PullRequest(**pr_data),
            repo_rules=self.task_data.get("rules", []),
            terminal_output="System initialized. Awaiting review. Hint: Run the linter and tests."
        )
        self._done = False
        return self._current_obs

    def state(self) -> Observation:
        return self._current_obs

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        if self._done:
            return self._current_obs, 0.0, True, {"msg": "Environment already finished."}

        reward = 0.0
        info = {}

        if action.action_type == 'view_diff':
            if action.target_file in self._mock_file_system:
                file_content = self._mock_file_system[action.target_file]
                self._current_obs.terminal_output = f"--- {action.target_file} ---\n{file_content}"
                reward = 0.1 
            else:
                self._current_obs.terminal_output = f"Error: File '{action.target_file}' not found."
                reward = -0.1 

        elif action.action_type == 'run_linter':
            self._current_obs.terminal_output = f"Linter Output:\n{self._ci_checks.get('linter', 'No output.')}"
            reward = 0.1

        elif action.action_type == 'run_tests':
            self._current_obs.terminal_output = f"Test Output:\n{self._ci_checks.get('tests', 'No output.')}"
            reward = 0.1

        elif action.action_type in ['approve_pr', 'reject_pr', 'request_changes']:
            self._done = True
            expected_action = self._target_solution.get("action_type")
            
            if action.action_type != expected_action:
                reward = -1.0
                info['evaluation'] = f"Failure: Agent chose {action.action_type}, expected {expected_action}."
            else:
                is_correct = True
                
                expected_line = self._target_solution.get("line_number")
                if expected_line and action.line_number != expected_line:
                    is_correct = False
                    info['evaluation'] = f"Failure: Wrong line number. Expected {expected_line}, got {action.line_number}."
                    
                expected_keyword = self._target_solution.get("required_keyword")
                comment = (action.comment or "").lower()
                if expected_keyword and expected_keyword.lower() not in comment:
                    is_correct = False
                    info['evaluation'] = f"Failure: Missing context. Expected comment to mention '{expected_keyword}'."

                if is_correct:
                    reward = 1.0
                    info['evaluation'] = "Success: Correct action and correctly identified the root cause."
                else:
                    reward = -0.5 

        return self._current_obs, reward, self._done, info