"""
╔══════════════════════════════════════════════════════════════════╗
║  SENTINEL COGNITIVE BRAIN — Neuromorphic SNN Engine v9.0       ║
║  Architecture: Spiking Neural Network inspired agent routing   ║
║  Learning: STDP (Spike-Timing-Dependent Plasticity) analog     ║
║  Self-Evolution: Measure → Score → Mutate → Select → Persist   ║
╚══════════════════════════════════════════════════════════════════╝

SNN Concepts mapped to Agent Architecture:
  Neuron     → Agent node
  Synapse    → Agent-to-agent routing connection
  Spike      → Task dispatch event
  STDP       → Weight update based on task success timing
  Threshold  → Minimum confidence to activate an agent
  Pruning    → Remove low-weight routes every N tasks
  Plasticity → Self-improving routing based on eval scores
"""

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

WEIGHTS_FILE = Path("/home/claude/data/snn_weights.json")
EVAL_LOG     = Path("/home/claude/data/eval_log.jsonl")

AGENTS = ["researcher", "writer", "editor", "designer", "marketing", "publisher"]
AGENT_THRESHOLD = 0.25     # Min weight to activate an agent
PRUNE_THRESHOLD = 0.15     # Below this: remove route
PRUNE_EVERY_N   = 10       # Tasks between pruning passes
TAU_PLUS        = 20.0     # STDP potentiation time constant (ms)
TAU_MINUS       = 20.0     # STDP depression time constant (ms)
LR_PLUS         = 0.01     # LTP learning rate
LR_MINUS        = 0.012    # LTD learning rate (slightly stronger than LTP)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _load_json(path: Path, default) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default

def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


# ════════════════════════════════════════════════════════════════════════════
# SNN WEIGHT MATRIX
# ════════════════════════════════════════════════════════════════════════════

class SNNWeightMatrix:
    """
    Maintains a weight matrix for agent routing.
    
    Dimensions:
      - task_class: category of incoming task (research, writing, coding, etc.)
      - agent_sequence: ordered list of agents to activate
      - weight: probability/confidence of this route for this task class
    
    STDP analog:
      - If agent A fires (dispatched) just before agent B, and the overall
        task scores well → strengthen A→B connection
      - If the sequence fails (low eval score) → weaken connections in that sequence
    
    This creates a self-organizing routing layer that learns which agent
    sequences work best for which task types.
    """

    # Default routes with initial weights
    DEFAULT_WEIGHTS = {
        "research_only"     : {"sequence": ["researcher"],                                    "weight": 0.8, "uses": 0, "avg_score": 5.0},
        "write_only"        : {"sequence": ["writer"],                                        "weight": 0.7, "uses": 0, "avg_score": 5.0},
        "research_write"    : {"sequence": ["researcher", "writer"],                          "weight": 0.75, "uses": 0, "avg_score": 5.0},
        "full_pipeline"     : {"sequence": ["researcher", "writer", "editor", "publisher"],   "weight": 0.85, "uses": 0, "avg_score": 5.0},
        "full_swarm"        : {"sequence": ["researcher", "writer", "editor", "designer", "marketing", "publisher"], "weight": 0.9, "uses": 0, "avg_score": 5.0},
        "design_only"       : {"sequence": ["designer"],                                      "weight": 0.7, "uses": 0, "avg_score": 5.0},
        "marketing_only"    : {"sequence": ["marketing"],                                     "weight": 0.7, "uses": 0, "avg_score": 5.0},
        "write_edit_publish": {"sequence": ["writer", "editor", "publisher"],                 "weight": 0.8, "uses": 0, "avg_score": 5.0},
    }

    def __init__(self):
        stored = _load_json(WEIGHTS_FILE, {"routes": self.DEFAULT_WEIGHTS, "task_count": 0})
        self.routes = stored.get("routes", self.DEFAULT_WEIGHTS)
        self.task_count = stored.get("task_count", 0)

    def save(self):
        _save_json(WEIGHTS_FILE, {"routes": self.routes, "task_count": self.task_count})

    def select_route(self, task_description: str, task_class: str = None) -> tuple[str, list[str], float]:
        """
        Selects the best agent sequence for a given task using SNN-inspired winner-take-all.
        
        Returns: (route_name, agent_sequence, confidence)
        
        Selection algorithm:
        1. Filter routes above activation threshold
        2. Weight by: base_weight × avg_score/10 × task_class_match
        3. Return highest-weighted route
        """
        if not task_class:
            task_class = self._classify_task(task_description)

        # Score each route
        candidates = []
        for route_name, route in self.routes.items():
            weight = route["weight"]
            if weight < AGENT_THRESHOLD:
                continue

            # Boost if route matches detected task class
            class_boost = 1.0
            if task_class == "research" and "researcher" in route["sequence"]:
                class_boost = 1.3
            elif task_class == "writing" and "writer" in route["sequence"]:
                class_boost = 1.2
            elif task_class == "full" and len(route["sequence"]) >= 4:
                class_boost = 1.4
            elif task_class == "design" and "designer" in route["sequence"]:
                class_boost = 1.3

            # Factor in historical performance
            performance = route.get("avg_score", 5.0) / 10.0

            score = weight * class_boost * (0.5 + performance * 0.5)
            candidates.append((score, route_name, route["sequence"]))

        if not candidates:
            # Fallback to full swarm
            return "full_swarm", AGENTS, 0.5

        candidates.sort(reverse=True)
        _, best_name, best_sequence = candidates[0]
        return best_name, best_sequence, candidates[0][0]

    def _classify_task(self, description: str) -> str:
        """Lightweight task classification from description keywords."""
        desc = description.lower()
        if any(w in desc for w in ["research", "find", "search", "investigate", "analyze data"]):
            return "research"
        if any(w in desc for w in ["write", "draft", "article", "blog", "whitepaper", "chapter"]):
            return "writing"
        if any(w in desc for w in ["design", "diagram", "infographic", "chart", "mermaid"]):
            return "design"
        if any(w in desc for w in ["sell", "market", "price", "funnel", "affiliate"]):
            return "marketing"
        if any(w in desc for w in ["full", "complete", "everything", "publish", "compile"]):
            return "full"
        return "general"

    def update_weights_stdp(self, route_name: str, eval_score: float,
                             pre_time: float = None, post_time: float = None):
        """
        STDP-inspired weight update after task completion.
        
        eval_score: 0-10 (from LLM-as-Judge)
        pre_time / post_time: timestamps of key agent firings (for true STDP)
        
        Simplified STDP:
          score >= 7.0 (pass) → LTP (Long-Term Potentiation): strengthen route
          score <  7.0 (fail) → LTD (Long-Term Depression): weaken route
        """
        if route_name not in self.routes:
            return

        route = self.routes[route_name]
        current_weight = route["weight"]

        if eval_score >= 7.0:
            # LTP: strengthen — use STDP potentiation formula analog
            delta_t = abs(post_time - pre_time) if (pre_time and post_time) else 10.0
            ltp = LR_PLUS * math.exp(-delta_t / TAU_PLUS)
            new_weight = min(1.0, current_weight + ltp + (eval_score - 7.0) * 0.01)
            print(f"  [SNN-STDP] LTP: route '{route_name}' {current_weight:.3f} → {new_weight:.3f} (score: {eval_score})")
        else:
            # LTD: weaken
            delta_t = abs(post_time - pre_time) if (pre_time and post_time) else 10.0
            ltd = LR_MINUS * math.exp(-delta_t / TAU_MINUS)
            new_weight = max(0.0, current_weight - ltd - (7.0 - eval_score) * 0.01)
            print(f"  [SNN-STDP] LTD: route '{route_name}' {current_weight:.3f} → {new_weight:.3f} (score: {eval_score})")

        route["weight"] = round(new_weight, 4)
        route["uses"] = route.get("uses", 0) + 1

        # Rolling average score
        n = route["uses"]
        route["avg_score"] = round(
            (route.get("avg_score", eval_score) * (n-1) + eval_score) / n, 2
        )

        self.task_count += 1
        self.save()

        # Prune every N tasks
        if self.task_count % PRUNE_EVERY_N == 0:
            self.prune()

    def prune(self):
        """
        Synaptic pruning: remove routes that have consistently underperformed.
        A route is pruned if:
          - weight < PRUNE_THRESHOLD AND
          - uses > 3 (give new routes a chance) AND
          - avg_score < 5.0
        """
        before = len(self.routes)
        self.routes = {
            name: route for name, route in self.routes.items()
            if route["weight"] >= PRUNE_THRESHOLD
            or route.get("uses", 0) <= 3
            or route.get("avg_score", 5.0) >= 5.0
        }
        pruned = before - len(self.routes)
        if pruned > 0:
            print(f"  [SNN] Pruned {pruned} underperforming routes. {len(self.routes)} remain.")
        self.save()

    def add_route(self, name: str, sequence: list[str], initial_weight: float = 0.5):
        """Add a new route (neuron pathway). Used by self-evolution engine."""
        if name not in self.routes:
            self.routes[name] = {
                "sequence" : sequence,
                "weight"   : initial_weight,
                "uses"     : 0,
                "avg_score": 5.0,
                "created"  : _now(),
                "evolved"  : True,
            }
            self.save()
            print(f"  [SNN] New evolved route added: '{name}' → {sequence}")

    def get_topology(self) -> dict:
        """Returns current network topology for visualization."""
        return {
            "routes": {
                name: {
                    "sequence"  : r["sequence"],
                    "weight"    : r["weight"],
                    "avg_score" : r.get("avg_score", 5.0),
                    "uses"      : r.get("uses", 0),
                }
                for name, r in self.routes.items()
            },
            "task_count": self.task_count,
        }


# ════════════════════════════════════════════════════════════════════════════
# SELF-EVOLUTION ENGINE
# ════════════════════════════════════════════════════════════════════════════

class SelfEvolutionEngine:
    """
    Implements the Measure → Score → Mutate → Select → Persist loop.
    
    This is the metacognitive self-improvement layer — the agent monitors its
    own performance and evolves its behavior based on what works.
    
    From Context Engineering PRIMITIVE 12 (self-evolution):
      "Measure → Score (LLM-as-Judge) → Analyze failures → 
       Mutate (adjust weights/routing) → Re-evaluate →
       If improved: persist → Else: discard mutation"
    
    From Metacognitive AI TRAP framework:
      Adaptability = f'(x; g(f(x), θ)) — adapted model based on metacognitive assessment
      EDCR = Error Detection and Correction Rules
    """

    def __init__(self, weights: SNNWeightMatrix):
        self.weights    = weights
        self.eval_log   = []
        self.evolution_history = []
        self._load_eval_log()

    def _load_eval_log(self):
        if EVAL_LOG.exists():
            for line in EVAL_LOG.read_text().strip().split("\n"):
                if line.strip():
                    try:
                        self.eval_log.append(json.loads(line))
                    except Exception:
                        pass

    def _append_eval(self, entry: dict):
        EVAL_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(EVAL_LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.eval_log.append(entry)

    def record_task_result(self, task_id: str, route_name: str,
                           task_description: str, eval_score: float,
                           output_summary: str, elapsed_seconds: float):
        """
        Records a completed task result to the eval log.
        Triggers weight update and checks for evolution conditions.
        """
        entry = {
            "task_id"        : task_id,
            "route_name"     : route_name,
            "task_description": task_description[:200],
            "eval_score"     : eval_score,
            "output_summary" : output_summary[:200],
            "elapsed_s"      : elapsed_seconds,
            "timestamp"      : _now(),
            "passed"         : eval_score >= 7.0,
        }
        self._append_eval(entry)

        # STDP weight update
        self.weights.update_weights_stdp(route_name, eval_score)

        # Check evolution triggers
        self._check_evolution_triggers()

        return entry

    def _check_evolution_triggers(self):
        """
        Checks for conditions that should trigger a self-evolution cycle.
        
        Triggers from SKILL.md:
        - 3 consecutive tasks scoring < 6.0 → prompt revision
        - New domain detected → load domain skill
        - Context poisoning → truncate + restart
        """
        if len(self.eval_log) < 3:
            return

        recent = self.eval_log[-3:]
        consecutive_fails = all(e["eval_score"] < 6.0 for e in recent)

        if consecutive_fails:
            print("\n  [EVOLUTION] ⚠️  3 consecutive failures detected. Triggering evolution cycle...")
            self._evolve_route(recent)

    def _evolve_route(self, failed_tasks: list[dict]):
        """
        Generates a new route variant by analyzing failure patterns.
        
        Simple heuristic mutation:
        - If research tasks fail: add researcher before writer
        - If output tasks fail: add editor before publisher
        - If all fail: try adding all agents (full swarm)
        """
        failed_routes = [t["route_name"] for t in failed_tasks]
        most_failed = max(set(failed_routes), key=failed_routes.count)

        if most_failed in self.weights.routes:
            existing_seq = self.weights.routes[most_failed]["sequence"]

            # Mutation: add an agent not in the sequence
            missing_agents = [a for a in AGENTS if a not in existing_seq]
            if missing_agents:
                mutant_seq = existing_seq + [missing_agents[0]]
                mutant_name = f"evolved_{most_failed}_{len(self.evolution_history)}"
                self.weights.add_route(mutant_name, mutant_seq, initial_weight=0.6)

                self.evolution_history.append({
                    "timestamp"   : _now(),
                    "trigger"     : "consecutive_failures",
                    "from_route"  : most_failed,
                    "new_route"   : mutant_name,
                    "mutation"    : f"Added agent: {missing_agents[0]}",
                })
                print(f"  [EVOLUTION] New route evolved: '{mutant_name}' → {mutant_seq}")

    def llm_as_judge(self, task_description: str, output: str,
                     tool_calls_made: int = 0, format_compliant: bool = True) -> float:
        """
        LLM-as-Judge rubric (PRIMITIVE 10 from Context Engineering):
        
        Dimensions (each 0-10):
        1. Factual accuracy
        2. Task completeness
        3. Tool call efficiency
        4. Process quality
        5. Output format compliance
        
        This is a heuristic approximation. In production, call Claude Haiku
        with a structured evaluation prompt.
        
        Returns: average score (0-10)
        """
        scores = {
            "factual_accuracy"     : 7.0,   # Default assumption; override with LLM eval
            "task_completeness"    : 0.0,
            "tool_efficiency"      : 0.0,
            "process_quality"      : 0.0,
            "format_compliance"    : 10.0 if format_compliant else 5.0,
        }

        # Completeness heuristic: output length relative to task complexity
        task_words = len(task_description.split())
        output_words = len(output.split())
        completeness = min(10.0, (output_words / max(task_words * 2, 50)) * 10)
        scores["task_completeness"] = round(completeness, 1)

        # Tool efficiency: penalize excessive tool calls
        ideal_calls = max(1, task_words // 30)
        if tool_calls_made <= ideal_calls * 1.5:
            scores["tool_efficiency"] = 9.0
        elif tool_calls_made <= ideal_calls * 3:
            scores["tool_efficiency"] = 6.0
        else:
            scores["tool_efficiency"] = 3.0

        # Process quality: did output contain structured sections?
        has_structure = any(marker in output for marker in ["##", "**", "1.", "-", "→"])
        scores["process_quality"] = 8.0 if has_structure else 5.0

        avg = sum(scores.values()) / len(scores)
        print(f"\n  [EVAL] LLM-as-Judge scores: {scores}")
        print(f"  [EVAL] Average: {avg:.2f}/10 — {'✅ PASS' if avg >= 7.0 else '❌ FAIL'}")
        return round(avg, 2)

    def get_performance_report(self) -> dict:
        """Returns a summary of system performance for the dashboard."""
        if not self.eval_log:
            return {"message": "No eval data yet."}

        scores = [e["eval_score"] for e in self.eval_log]
        passed = [e for e in self.eval_log if e["passed"]]

        return {
            "total_tasks"     : len(self.eval_log),
            "pass_rate"       : f"{len(passed)/len(self.eval_log)*100:.1f}%",
            "avg_score"       : f"{sum(scores)/len(scores):.2f}/10",
            "best_score"      : max(scores),
            "worst_score"     : min(scores),
            "evolution_cycles": len(self.evolution_history),
            "active_routes"   : len(self.weights.routes),
            "topology"        : self.weights.get_topology(),
        }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing Sentinel Neuromorphic SNN Engine...\n")

    weights = SNNWeightMatrix()
    evolution = SelfEvolutionEngine(weights)

    # Simulate task routing
    task = "Research neuromorphic AI and write a whitepaper for enterprise CTOs"
    route_name, sequence, confidence = weights.select_route(task)
    print(f"Selected route: '{route_name}'")
    print(f"Agent sequence: {sequence}")
    print(f"Confidence: {confidence:.3f}\n")

    # Simulate evaluation and weight update
    eval_score = evolution.llm_as_judge(
        task_description=task,
        output="## Neuromorphic AI Whitepaper\n**Executive Summary**\n1. Key finding...",
        tool_calls_made=3,
        format_compliant=True
    )

    evolution.record_task_result(
        task_id=str(uuid.uuid4()),
        route_name=route_name,
        task_description=task,
        eval_score=eval_score,
        output_summary="Neuromorphic AI whitepaper produced.",
        elapsed_seconds=45.2
    )

    print("\nPerformance Report:")
    print(json.dumps(evolution.get_performance_report(), indent=2))
