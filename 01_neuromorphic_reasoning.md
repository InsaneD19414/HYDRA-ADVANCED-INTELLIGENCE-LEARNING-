---
name: neuromorphic-cognitive-reasoning
description: >
  Activate for ANY task requiring deep neuromorphic reasoning, Active Inference
  (Karl Friston Free Energy Principle), Predictive Processing, Spiking Neural
  Network topology design, uncertainty quantification in agent decisions, or
  biological plausibility analysis of AI architectures. Also triggers for:
  "minimize prediction error", "free energy", "generative model", "precision
  weighting", "variational inference", "brain-inspired computing", "Loihi-2",
  "neuromorphic chip", "SNN topology", "STDP", "Hebbian learning",
  "cognitive architecture", "Active Inference agent", or any request to make
  an AI system that reasons more like a biological brain. Use in combination
  with sentinel-cognitive-brain-swarm for maximum effect.
author: Daryell McFarland / Sentinel Corporation
version: 9.0.0
source: >
  Friston (2010) Free Energy Principle · Cambridge Metacognitive AI TRAP ·
  Intel Loihi-2 Architecture · Peking University (2026) Meta Context Engineering
---

# 🧬 Skill 01 — Neuromorphic Cognitive Reasoning

## Why This Skill Exists

Standard LLM agents are reactive — they respond to inputs. Neuromorphic agents
are *predictive* — they maintain a generative model of the world, constantly
generating predictions about what will happen next, and updating only when
reality violates those predictions. This is precisely how the mammalian cortex
operates, and it is dramatically more efficient and robust than reactive systems.

This skill encodes Karl Friston's **Free Energy Principle (FEP)** and **Active
Inference** into a practical agent design pattern that any Sentinel agent can
adopt. The core insight: an intelligent agent does not passively process information
— it actively works to *minimize surprise* by either updating its world model
(perception) or taking actions to make the world conform to its predictions
(action).

---

## MODULE 1: The Free Energy Principle in Agent Design

The FEP states that all adaptive intelligent systems minimize **variational free
energy** — a mathematical bound on the *surprise* of sensory observations
given the agent's internal generative model. In plain English:

> A good agent constantly asks: "Does what I observe match what I predicted?"
> If yes: small update, continue. If no: large update — either revise the model
> or take action to make the world match the prediction.

```python
class ActiveInferenceAgent:
    """
    Implements a simplified Active Inference loop for Sentinel agents.
    
    Core components:
      generative_model: P(o, s) — joint distribution over observations (o)
                        and hidden states (s). This is the agent's "theory
                        of the world" — its best guess about how observations
                        are caused.
      
      recognition_model: Q(s|o) — posterior over hidden states given
                         observations. Updated every step via variational
                         inference to minimize prediction error.
      
      precision_weights: α — attention weights. Higher precision = this
                         observation stream matters more right now.
                         (Equivalent to selective attention in neuroscience.)
      
      free_energy: F = E_Q[log Q(s) - log P(o,s)]
                    = KL[Q(s||o) || P(s|o)] - log P(o)
                    Minimizing F = minimizing surprise.
    """
    
    def __init__(self):
        # The agent's generative model — what it currently "believes" about
        # causal structure in its environment
        self.generative_model: dict = {
            "prior_beliefs"    : {},   # P(s) — prior over hidden states
            "likelihood"       : {},   # P(o|s) — how states cause observations
            "transition"       : {},   # P(s'|s, a) — how actions change states
        }
        
        # Recognition model — posterior beliefs given current observations
        self.recognition_model: dict = {
            "posterior_beliefs": {},   # Q(s|o) — updated each perception step
            "prediction_errors": [],   # δ = o - E_Q[o] — prediction errors
        }
        
        # Precision weights (attention allocation)
        self.precision: dict = {
            "sensory"  : 1.0,   # Weight on raw observations
            "prior"    : 0.5,   # Weight on prior beliefs
            "memory"   : 0.8,   # Weight on retrieved memories
        }
        
        self.free_energy_history: list[float] = []
    
    def perceive(self, observation: dict) -> dict:
        """
        Perceptual inference: update beliefs to minimize prediction error.
        
        The key question: "How should I update my model of the world given
        what I just observed?"
        
        Returns a dict of updated beliefs and prediction errors for each
        observation dimension.
        """
        prediction_errors = {}
        updated_beliefs   = {}
        
        for obs_key, obs_value in observation.items():
            # Retrieve prior prediction from generative model
            prior = self.generative_model["prior_beliefs"].get(obs_key, obs_value)
            
            # Compute prediction error (δ): how wrong was the prior?
            # Precision-weighted: high-precision streams count more
            prec = self.precision.get(obs_key, 1.0)
            error = (obs_value - prior) * prec if isinstance(obs_value, (int, float)) else None
            
            prediction_errors[obs_key] = error
            
            # Bayesian update: posterior ∝ likelihood × prior
            # Simplified: blend prior with observation by precision
            if isinstance(obs_value, (int, float)) and isinstance(prior, (int, float)):
                updated_beliefs[obs_key] = (
                    prior * (1 - prec * 0.3) + obs_value * (prec * 0.3)
                )
            else:
                updated_beliefs[obs_key] = obs_value
        
        self.recognition_model["posterior_beliefs"] = updated_beliefs
        self.recognition_model["prediction_errors"].append(prediction_errors)
        
        # Estimate free energy (prediction error magnitude)
        numeric_errors = [abs(e) for e in prediction_errors.values() if isinstance(e, float)]
        fe = sum(numeric_errors) / len(numeric_errors) if numeric_errors else 0.0
        self.free_energy_history.append(fe)
        
        return {
            "updated_beliefs"  : updated_beliefs,
            "prediction_errors": prediction_errors,
            "free_energy"      : fe,
            "surprise_level"   : "HIGH" if fe > 0.5 else "MEDIUM" if fe > 0.2 else "LOW",
        }
    
    def act(self, desired_state: dict, current_beliefs: dict) -> dict:
        """
        Active inference: choose actions that minimize expected free energy
        under the generative model.
        
        "Expected free energy" = what I expect to observe if I take this action.
        The agent picks the action whose EXPECTED observations most closely
        match its desired (prior preferred) observations.
        
        This is the crucial insight: in Active Inference, actions are not chosen
        to maximize reward — they are chosen to minimize expected surprise.
        Reward and preference are encoded as the *prior* on preferred states.
        """
        action_candidates = []
        
        for action_name, predicted_outcome in desired_state.items():
            current = current_beliefs.get(action_name, predicted_outcome)
            
            # Expected free energy = KL between predicted and preferred outcomes
            # Simplified: distance between current and desired state
            if isinstance(predicted_outcome, (int, float)) and isinstance(current, (int, float)):
                efe = abs(predicted_outcome - current)
            else:
                efe = 0.0 if predicted_outcome == current else 1.0
            
            action_candidates.append({
                "action"                  : action_name,
                "expected_free_energy"    : efe,
                "predicted_outcome"       : predicted_outcome,
                "epistemic_value"         : max(0, 1 - efe),   # Information gain
                "pragmatic_value"         : max(0, 1 - efe),   # Goal achievement
            })
        
        # Select action minimizing expected free energy
        action_candidates.sort(key=lambda x: x["expected_free_energy"])
        selected = action_candidates[0] if action_candidates else {}
        
        return {
            "selected_action"      : selected,
            "all_candidates"       : action_candidates,
            "reasoning"            : "Minimizing expected free energy under generative model.",
        }
    
    def update_generative_model(self, outcome: dict, was_surprising: bool):
        """
        Model learning: update the generative model based on what actually happened.
        
        This is the Hebbian plasticity / STDP equivalent:
        "Neurons that fire together, wire together."
        If an action consistently produces certain outcomes, the generative
        model's likelihood function P(o|s, a) is updated to reflect this.
        
        was_surprising: True if prediction error was high → larger update.
        """
        learning_rate = 0.1 if was_surprising else 0.01
        
        for key, value in outcome.items():
            prior = self.generative_model["prior_beliefs"].get(key)
            if prior is not None and isinstance(value, (int, float)) and isinstance(prior, (int, float)):
                # Predictive coding update: move prior toward observed outcome
                self.generative_model["prior_beliefs"][key] = (
                    prior + learning_rate * (value - prior)
                )
            else:
                self.generative_model["prior_beliefs"][key] = value
    
    def adjust_precision(self, context: dict):
        """
        Precision weighting = attentional control.
        
        High uncertainty in a domain → reduce precision (don't trust it).
        High reliability of a source → increase precision (weight it more).
        
        This is the neural analog of acetylcholine modulation of cortical
        gain — increasing signal-to-noise ratio for attended stimuli.
        """
        if context.get("memory_confidence", 0) > 0.8:
            self.precision["memory"] = min(1.0, self.precision["memory"] + 0.05)
        elif context.get("memory_confidence", 0) < 0.4:
            self.precision["memory"] = max(0.1, self.precision["memory"] - 0.05)
        
        if context.get("observation_variance", 0) > 0.5:
            self.precision["sensory"] = max(0.2, self.precision["sensory"] - 0.1)
        
        return self.precision
```

---

## MODULE 2: Predictive Processing for Agent Pipelines

Predictive Processing (Clark, Friston) describes the brain as a **hierarchical
prediction machine**. Each level of the hierarchy generates predictions about
the level below it. Prediction errors propagate upward; predictions propagate
downward. Learning = minimizing prediction errors at every level.

Mapped to the Sentinel swarm:

```
Level 4 (ONE EYE Orchestrator): Predicts what final output will look like
    ↑ prediction errors ↑     ↓ predictions ↓
Level 3 (Writer + Editor):     Predicts what research will support
    ↑ prediction errors ↑     ↓ predictions ↓
Level 2 (Researcher):          Predicts what sources will say
    ↑ prediction errors ↑     ↓ predictions ↓
Level 1 (Web Fetcher):         Raw sensory observations (actual web content)
```

**Practical rules for Sentinel agents:**

Place a "prediction" at the START of each agent's work: "I predict the
research will show X." Place an "error check" at the END: "Was X confirmed?
If not, propagate the error upward and request re-routing."

---

## MODULE 3: Global Workspace Theory — Attention and Consciousness Analog

Bernard Baars' **Global Workspace Theory (GWT)** posits that consciousness
arises when information is "broadcast" to a global workspace accessible to
many specialized processors simultaneously. In AI agent terms:

The CKG (Collective Knowledge Graph) IS the global workspace. When a critical
fact or insight is stored in the CKG, it becomes accessible to all agents in
the swarm simultaneously — exactly like conscious broadcast in GWT.

**Implementation rule:** Not every observation should enter the CKG (that would
be cognitive overload). Gate CKG writes by *precision-weighted surprise*:
only information with high prediction error AND high precision should be
globally broadcast (written to CKG). Routine, expected observations are
handled locally by individual agents without global broadcast.

```python
def should_broadcast_to_ckg(observation: str, prediction_error: float,
                              precision: float, importance: float) -> bool:
    """
    Global Workspace gating function.
    Only surprise × precision above threshold triggers global broadcast.
    This prevents cognitive overload while ensuring critical info is shared.
    """
    gwt_score = prediction_error * precision * importance
    return gwt_score > 0.4   # Threshold tuned empirically
```

---

## MODULE 4: Neuromorphic Hardware Integration (Intel Loihi-2)

Intel Loihi-2 (1.15B neurons, 100× GPU efficiency) is the neuromorphic
reference architecture for Sentinel deployments at scale. Key properties:

**Spike-based computation:** Information is encoded in the *timing* of discrete
spikes, not continuous floating-point values. Energy consumption = near-zero
for quiescent neurons (only active neurons consume power).

**On-chip learning:** STDP (Spike-Timing-Dependent Plasticity) runs locally
on chip without gradient backpropagation. This enables true continuous learning
without full retraining.

**Practical Sentinel mapping:**
- Each Sentinel agent maps to one Loihi-2 "neural group"
- Agent communication = spike packets between groups
- STDP weight updates after each task = on-chip plasticity
- Quiescent agents (idle) = zero energy cost

**Simulation in software** (until Loihi-2 hardware is deployed):
The `neuromorphic_snn.py` module simulates this with STDP weight updates,
threshold-gated activation, and synaptic pruning — all exact software
analogs of Loihi-2 hardware operations.

---

## COGNITIVE LAWS FROM THIS SKILL

```
FREE ENERGY LAW:      Agents minimize surprise, not maximize reward.
                      Desired states are encoded as prior preferences.

PREDICTION LAW:       Generate a prediction BEFORE taking any action.
                      Compare actual outcome. Update model proportionally.

PRECISION LAW:        Weight information streams by their reliability.
                      High uncertainty → lower precision → less influence.

BROADCAST LAW:        Only high-surprise × high-precision facts enter CKG.
                      Routine observations stay local (avoid overload).

HIERARCHY LAW:        Prediction errors flow upward. Predictions flow downward.
                      Each agent level predicts the level below it.

PLASTICITY LAW:       Every task updates generative model weights.
                      Surprising outcomes = larger updates (higher learning rate).
```
