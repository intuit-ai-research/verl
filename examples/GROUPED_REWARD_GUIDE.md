# Guide: Computing Rewards Across Multiple Prompts (Grouped Rewards)

This guide shows you how to compute a single reward or group-aware rewards across multiple prompts using the `GroupedBatchRewardManager`.

## Overview

The `GroupedBatchRewardManager` allows you to:
- **Group prompts together** using a `group_id` field
- **Compute rewards considering all items in a group** at once
- **Implement group-level bonuses/penalties** (diversity, consistency, best-of-N, etc.)

## Use Cases

1. **Best-of-N Sampling**: Generate N responses per prompt and reward based on the entire set
2. **Diversity Rewards**: Encourage different solutions to related prompts
3. **Consistency Rewards**: Reward consistency across different phrasings of the same problem
4. **Multi-turn Conversations**: Compute rewards considering the entire conversation history
5. **Comparative Rewards**: Reward based on relative performance within a group

## Step-by-Step Setup

### Step 1: Preprocess Your Data with Group IDs

Add a `group_id` field to your data's `extra_info`:

```python
import datasets

def add_group_id(example, idx):
    """Add group_id to extra_info."""
    
    # Option 1: Group by index (every 3 prompts together)
    group_id = idx // 3
    
    # Option 2: Use an existing field from your data
    # group_id = example["problem_id"]
    
    # Option 3: Random grouping
    # import random
    # group_id = random.randint(0, 100)
    
    extra_info = example.get("extra_info", {})
    extra_info["group_id"] = group_id
    extra_info["index"] = idx
    example["extra_info"] = extra_info
    
    return example

# Load and process your dataset
dataset = datasets.load_dataset("your_dataset")
dataset = dataset.map(add_group_id, with_indices=True)

# Save to parquet
dataset.to_parquet("train_with_groups.parquet")
```

**Complete Example**: See `examples/data_preprocess/gsm8k.py` and modify the `example_map_fn`:

```python
def example_map_fn(example, idx, process_fn, data_source, ability, split):
    question, solution = process_fn(example)
    
    # Determine group_id (e.g., every 4 prompts in same group)
    group_id = idx // 4
    
    data = {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": question}],
        "ability": ability,
        "reward_model": {"style": "rule", "ground_truth": solution},
        "extra_info": {
            "split": split,
            "index": idx,
            "group_id": group_id,  # Add this!
        },
    }
    return data
```

### Step 2: Create Your Compute Score Function

Create a function that processes groups of prompts:

```python
def my_grouped_compute_score(
    group_id,           # The ID of the group being processed
    indices,            # List of indices in the original batch
    data_sources,       # List of data sources for each item
    solution_strs,      # List of solution strings
    ground_truths,      # List of ground truths
    extra_infos,        # List of extra_info dicts
    **kwargs            # Additional parameters from config
):
    """
    Compute scores for a group of prompts.
    
    Returns:
        List of scores (float or dict) for each item in the group
    """
    scores = []
    
    for i, (solution, gt) in enumerate(zip(solution_strs, ground_truths)):
        # 1. Base score (individual correctness)
        from verl.utils.reward_score import math_compute_score
        base_result = math_compute_score(solution, gt)
        base_score = base_result["score"] if isinstance(base_result, dict) else base_result
        
        # 2. Group-level adjustments
        # Example: Diversity bonus
        diversity_bonus = 0.0
        if len(solution_strs) > 1:
            # Reward if this solution is different from others
            other_solutions = [s for j, s in enumerate(solution_strs) if j != i]
            similarity = sum(
                jaccard_similarity(solution, other) 
                for other in other_solutions
            ) / len(other_solutions)
            diversity_bonus = (1 - similarity) * 0.1  # 10% weight
        
        # Example: Best-in-group bonus
        best_bonus = 0.0
        if base_score >= max(
            math_compute_score(s, g)["score"] if isinstance(math_compute_score(s, g), dict) 
            else math_compute_score(s, g)
            for s, g in zip(solution_strs, ground_truths)
        ):
            best_bonus = 0.2  # Extra 0.2 reward for being best in group
        
        final_score = base_score + diversity_bonus + best_bonus
        
        # Return dict to track components (optional but recommended)
        scores.append({
            "score": final_score,
            "base_score": base_score,
            "diversity_bonus": diversity_bonus,
            "best_bonus": best_bonus,
        })
    
    return scores

def jaccard_similarity(str1, str2):
    """Simple word-level Jaccard similarity."""
    words1 = set(str1.lower().split())
    words2 = set(str2.lower().split())
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / len(words1 | words2)
```

### Step 3: Configure Your Training

#### Option A: Using Config File

Create a config YAML (e.g., `my_config.yaml`):

```yaml
reward_model:
  reward_manager: grouped_batch  # Use the grouped batch reward manager
  use_group_id: true              # Enable grouping by group_id
  num_examine: 3                   # Number of examples to print
  reward_fn_key: data_source
  
  # Pass custom parameters to your compute_score function
  reward_kwargs:
    diversity_weight: 0.1
    consistency_weight: 0.05

data:
  train_files:
    - /path/to/train_with_groups.parquet
```

Then in your training script, the framework will automatically use your reward manager:

```python
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from my_reward_functions import my_grouped_compute_score

# The trainer will load the reward manager based on config
trainer = RayPPOTrainer(config)
trainer.fit()
```

#### Option B: Programmatic Configuration

```python
from verl.workers.reward_manager import GroupedBatchRewardManager
from my_reward_functions import my_grouped_compute_score

# Create the reward manager
reward_manager = GroupedBatchRewardManager(
    tokenizer=tokenizer,
    num_examine=3,
    compute_score=my_grouped_compute_score,
    reward_fn_key="data_source",
    use_group_id=True,
    # Additional kwargs passed to compute_score
    diversity_weight=0.1,
    consistency_weight=0.05,
)

# Use in training
# reward_tensor = reward_manager(data_batch)
```

### Step 4: Run Training

```bash
# Run your PPO training
python verl/trainer/main_ppo.py --config my_config.yaml
```

## Advanced Examples

### Example 1: Best-of-N Sampling

Generate N responses per prompt and reward based on the best one:

```python
def best_of_n_compute_score(group_id, indices, data_sources, solution_strs, ground_truths, extra_infos):
    scores = []
    
    # Compute all base scores
    base_scores = [
        compute_correctness(sol, gt) 
        for sol, gt in zip(solution_strs, ground_truths)
    ]
    
    # Find the best score in the group
    max_score = max(base_scores)
    
    for i, base_score in enumerate(base_scores):
        # Give bonus to the best, penalty to the worst
        if base_score == max_score:
            final_score = base_score + 0.5  # Bonus
        else:
            final_score = base_score - 0.1 * (max_score - base_score)  # Proportional penalty
        
        scores.append(final_score)
    
    return scores
```

### Example 2: Majority Vote Consistency

Reward consistency across the group:

```python
def consistency_compute_score(group_id, indices, data_sources, solution_strs, ground_truths, extra_infos):
    scores = []
    
    # Extract answers from solutions
    answers = [extract_answer(sol) for sol in solution_strs]
    
    # Count votes
    from collections import Counter
    vote_counts = Counter(answers)
    majority_answer, majority_count = vote_counts.most_common(1)[0]
    majority_ratio = majority_count / len(answers)
    
    for i, (solution, gt, answer) in enumerate(zip(solution_strs, ground_truths, answers)):
        # Base score
        base_score = 1.0 if answer == gt else 0.0
        
        # Consistency bonus
        consistency_bonus = 0.0
        if answer == majority_answer:
            # Reward if you agree with majority
            consistency_bonus = majority_ratio * 0.2
        
        scores.append({
            "score": base_score + consistency_bonus,
            "base_score": base_score,
            "consistency_bonus": consistency_bonus,
            "majority_ratio": majority_ratio,
        })
    
    return scores
```

### Example 3: Diversity Encouragement

Encourage exploring different solution approaches:

```python
def diversity_compute_score(group_id, indices, data_sources, solution_strs, ground_truths, extra_infos):
    scores = []
    
    # Compute pairwise similarities
    n = len(solution_strs)
    similarities = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(i + 1, n):
            sim = compute_similarity(solution_strs[i], solution_strs[j])
            similarities[i][j] = sim
            similarities[j][i] = sim
    
    for i, (solution, gt) in enumerate(zip(solution_strs, ground_truths)):
        # Base score
        base_score = compute_correctness(solution, gt)
        
        # Diversity bonus: reward if you're different from others
        avg_similarity = sum(similarities[i]) / (n - 1) if n > 1 else 0.0
        diversity_bonus = (1 - avg_similarity) * 0.15
        
        scores.append({
            "score": base_score + diversity_bonus,
            "base_score": base_score,
            "diversity_bonus": diversity_bonus,
            "avg_similarity": avg_similarity,
        })
    
    return scores
```

## Troubleshooting

### Issue: Groups not being formed correctly

**Solution**: Check that your `extra_info` field is properly formatted:
```python
# Correct format
extra_info = {"group_id": 0, "index": 5}

# Incorrect - group_id should be in extra_info, not at top level
data = {"group_id": 0, "extra_info": {"index": 5}}  # Wrong!
```

### Issue: compute_score function not receiving groups

**Solution**: Make sure you set `use_group_id: true` in your config and that your compute_score function signature matches:
```python
def compute_score(group_id, indices, data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    # Note: ALL parameters are required
    pass
```

### Issue: Performance is slow

**Solution**: The GroupedBatchRewardManager already uses batch decoding for efficiency. If you need more speed:
1. Reduce group sizes
2. Simplify your group-level computations
3. Use vectorized operations instead of loops where possible

## Summary

1. **Add `group_id`** to your data's `extra_info` field during preprocessing
2. **Create a compute_score function** that accepts group parameters
3. **Configure** to use `reward_manager: grouped_batch` with `use_group_id: true`
4. **Run training** as usual

For more examples, see:
- `examples/grouped_reward_example.py` - Complete working examples
- `examples/config_grouped_reward.yaml` - Configuration template
- `verl/workers/reward_manager/grouped_batch.py` - Implementation details


