import os
import json
import argparse
from pydantic import ValidationError

# Try to load Anthropic, but don't crash if the user hasn't installed it
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from openai import OpenAI
from models import Action
from env import RepoReviewerEnv

class UniversalClient:
    """A wrapper that standardizes calls to OpenAI, Gemini, Claude, and Ollama."""
    def __init__(self, provider: str, model: str, api_key: str):
        self.provider = provider
        self.model = model
        self.api_key = api_key
        
        if self.provider == "openai":
            self.client = OpenAI(api_key=self.api_key)
        elif self.provider == "gemini":
            # Secret Trick: Gemini has an OpenAI-compatible endpoint!
            self.client = OpenAI(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=self.api_key
            )
        elif self.provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                raise ImportError("You must `pip install anthropic` to use Claude.")
            self.client = anthropic.Anthropic(api_key=self.api_key)
        elif self.provider == "ollama":
            self.client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        else:
            # Fallback for custom endpoints (Groq, DeepSeek, Together, vLLM)
            self.client = OpenAI(base_url=self.provider, api_key=self.api_key)

    def generate_json(self, messages: list) -> str:
        """Sends the payload to the LLM and forces a JSON string response."""
        if self.provider == "anthropic":
            # Claude handles system prompts differently
            system_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
            user_msgs = [m for m in messages if m["role"] != "system"]
            
            response = self.client.messages.create(
                model=self.model,
                system=system_prompt,
                messages=user_msgs,
                max_tokens=1024,
                temperature=0.0
            )
            return response.content[0].text
        else:
            # Everyone else (OpenAI, Gemini, Ollama, Groq) uses this standard call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0
            )
            return response.choices[0].message.content

def detect_best_provider(args) -> tuple[str, str, str]:
    """Auto-detects the best model based on the user's environment variables."""
    # 1. If user passed explicit arguments, use those
    if args.provider and args.provider != "auto":
        return args.provider, args.model, args.key
        
    # 2. Auto-detect based on API Keys
    if os.environ.get("OPENAI_API_KEY"):
        print("\n[Auto-Detect] Found OPENAI_API_KEY. Using GPT-4o.")
        return "openai", "gpt-4o", os.environ.get("OPENAI_API_KEY")
    elif os.environ.get("ANTHROPIC_API_KEY") and ANTHROPIC_AVAILABLE:
        print("\n[Auto-Detect] Found ANTHROPIC_API_KEY. Using Claude 3.5 Sonnet.")
        return "anthropic", "claude-3-5-sonnet-20241022", os.environ.get("ANTHROPIC_API_KEY")
    elif os.environ.get("GEMINI_API_KEY"):
        print("\n[Auto-Detect] Found GEMINI_API_KEY. Using Gemini 2.5 Flash.")
        return "gemini", "gemini-2.5-flash", os.environ.get("GEMINI_API_KEY")
    else:
        print("\n[Auto-Detect] No API keys found. Defaulting to local Ollama (Llama 3).")
        return "ollama", "llama3", "dummy_key"

def evaluate_task(llm: UniversalClient, task_file: str):
    print(f"\n{'='*40}")
    print(f"Starting Task: {task_file}")
    print(f"{'='*40}")
    
    env = RepoReviewerEnv(task_path=f"tasks/{task_file}")
    obs = env.reset()
    schema_str = json.dumps(Action.model_json_schema(), indent=2)
    
    # --- THE FINAL BOSS PROMPT ---
    system_prompt = (
        "You are an automated code reviewer. You MUST follow this exact sequence:\n"
        "Step 1: run_linter\n"
        "Step 2: run_tests\n"
        "Step 3: view_diff (You MUST do this for every file in 'files_changed' before making a final decision! Do not skip this!)\n"
        "Step 4: Make a terminal decision (approve_pr, reject_pr, request_changes).\n\n"
        "STRICT JSON PARAMETER RULES (NEVER FORGET THESE):\n"
        "- If action is 'request_changes', your JSON MUST include BOTH 'line_number' (integer) and 'comment' (string).\n"
        "- If action is 'reject_pr', your JSON MUST include a 'comment' (string).\n"
        "- If action is 'view_diff', your JSON MUST include 'target_file' (string).\n\n"
        "EVALUATION RULES:\n"
        "- If you see a hardcoded secret/password, use 'reject_pr' and type 'secret' in the comment.\n"
        "- If tests fail due to a logic bug, find the exact line causing it, use 'request_changes', provide the line number, and explain the fix.\n\n"
        "You MUST respond ONLY with valid JSON matching this exact schema:\n"
        f"{schema_str}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    done = False
    total_reward = 0.0
    step_count = 0
    max_steps = 10 
    
    while not done and step_count < max_steps:
        print(f"\n--- Step {step_count + 1} ---")
        messages.append({
            "role": "user", 
            "content": f"Current State: {obs.model_dump_json()}\n\nWhat is your next action based on the SOP?"
        })
        
        try:
            raw_response = llm.generate_json(messages)
            action_dict = json.loads(raw_response)
            action = Action(**action_dict)
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"\n[Warning] Agent generated invalid JSON. Forcing linter fallback.")
            raw_response = '{"action_type":"run_linter"}'
            action = Action(action_type="run_linter")
        except Exception as e:
            print(f"\n[Error] API Connection failed: {e}")
            break
            
        print(f"Agent Action: {action.model_dump_json(exclude_none=True)}")
        messages.append({"role": "assistant", "content": raw_response})
        
        obs, reward, done, info = env.step(action)
        total_reward += reward
        
        print(f"Step Reward: {reward} | Cumulative: {total_reward}")
        if 'evaluation' in info:
            print(f"Result: {info['evaluation']}")
            
        step_count += 1
        
    if not done:
        print("\nFailed: Reached maximum steps without a terminal decision.")
    
    print(f"\nTask Complete. Final Score: {total_reward}")
    return total_reward

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RepoReviewer Benchmark")
    parser.add_argument("--provider", type=str, default="auto", help="openai, gemini, anthropic, ollama, or a custom base URL.")
    parser.add_argument("--model", type=str, default="llama3", help="The specific model ID to evaluate.")
    parser.add_argument("--key", type=str, default=None, help="Your API key (overrides environment variables).")
    
    args = parser.parse_args()
    provider, model, api_key = detect_best_provider(args)
    
    # Initialize the universal client
    llm = UniversalClient(provider=provider, model=model, api_key=api_key)
    
    tasks = ["easy_style.json", "medium_secret.json", "hard_logic.json"]
    total_benchmark_score = 0
    
    for task in tasks:
        total_benchmark_score += evaluate_task(llm, task)
        
    print(f"\n{'*'*40}")
    print(f"FINAL BENCHMARK SCORE for {model}: {total_benchmark_score}")
    print(f"{'*'*40}")