# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Example of using grouped batch reward manager to compute rewards across multiple prompts.

This example shows how to:
1. Prepare data with group_id in extra_info
2. Create a custom compute_score function that leverages group information
3. Use the GroupedBatchRewardManager
"""


def example_grouped_compute_score(
    group_id,
    indices, 
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos,
    diversity_weight=0.1,
    consistency_weight=0.05,
    **kwargs
):
    """
    Example compute_score function for grouped batch reward manager.
    
    This function computes rewards considering relationships within a group.
    
    Args:
        group_id: The ID of the current group being processed
        indices: List of data indices in this group (in the original batch)
        data_sources: List of data sources for each item in the group
        solution_strs: List of solution strings for each item in the group
        ground_truths: List of ground truth values for each item in the group
        extra_infos: List of extra_info dicts for each item in the group
        diversity_weight: Weight for diversity bonus
        consistency_weight: Weight for consistency bonus
    
    Returns:
        List of scores (float or dict) for each item in the group
    """
    scores = []
    
    # Process each item in the group
    for i, (solution, gt, data_source) in enumerate(zip(solution_strs, ground_truths, data_sources)):
        # 1. Compute base score (individual correctness)
        base_score = compute_individual_score(solution, gt, data_source)
        
        # 2. Compute diversity bonus (reward different solutions)
        # This encourages the model to explore different approaches
        diversity_bonus = 0.0
        if len(solution_strs) > 1:
            # Measure how different this solution is from others in the group
            other_solutions = [s for j, s in enumerate(solution_strs) if j != i]
            diversity_bonus = compute_diversity_score(solution, other_solutions) * diversity_weight
        
        # 3. Compute consistency bonus (reward if majority agrees on the answer)
        # This can help reduce hallucinations
        consistency_bonus = 0.0
        if len(solution_strs) > 1 and all(gt is not None for gt in ground_truths):
            correct_count = sum(1 for s, g in zip(solution_strs, ground_truths) 
                              if is_correct(s, g, data_source))
            consistency_ratio = correct_count / len(solution_strs)
            # Bonus if this answer is correct and majority is correct
            if is_correct(solution, gt, data_source) and consistency_ratio > 0.5:
                consistency_bonus = consistency_ratio * consistency_weight
        
        # 4. Best-in-group bonus (optional)
        # You could give extra reward to the best response in the group
        
        # Combine all components
        final_score = base_score + diversity_bonus + consistency_bonus
        
        # Return as dict to track components
        scores.append({
            "score": final_score,
            "base_score": base_score,
            "diversity_bonus": diversity_bonus,
            "consistency_bonus": consistency_bonus,
            "group_id": group_id,
        })
    
    return scores


def compute_individual_score(solution_str, ground_truth, data_source):
    """Compute individual correctness score."""
    if data_source == "gsm8k" or data_source == "math":
        from verl.utils.reward_score import math_compute_score
        result = math_compute_score(solution_str, ground_truth)
        return result["score"] if isinstance(result, dict) else result
    else:
        # Default: exact match
        return 1.0 if solution_str.strip() == ground_truth.strip() else 0.0


def is_correct(solution_str, ground_truth, data_source):
    """Check if solution is correct."""
    return compute_individual_score(solution_str, ground_truth, data_source) > 0.5


def compute_diversity_score(solution, other_solutions):
    """
    Compute how diverse this solution is compared to others.
    
    Returns a score between 0 (identical to all others) and 1 (very different).
    """
    if not other_solutions:
        return 0.0
    
    # Simple approach: measure character-level differences
    # You could use more sophisticated methods like:
    # - Edit distance
    # - BLEU/ROUGE scores (inverted)
    # - Embedding similarity
    
    total_difference = 0.0
    for other in other_solutions:
        # Jaccard distance on words
        words1 = set(solution.lower().split())
        words2 = set(other.lower().split())
        if len(words1 | words2) > 0:
            similarity = len(words1 & words2) / len(words1 | words2)
            difference = 1.0 - similarity
        else:
            difference = 0.0
        total_difference += difference
    
    avg_difference = total_difference / len(other_solutions)
    return avg_difference


# Example usage in configuration
def get_reward_manager_config():
    """
    Example configuration for using the grouped batch reward manager.
    
    In your YAML config, you would set:
    
    ```yaml
    reward_model:
      reward_manager: grouped_batch
      use_group_id: true
      reward_kwargs:
        diversity_weight: 0.1
        consistency_weight: 0.05
    ```
    """
    from verl.workers.reward_manager import load_reward_manager
    
    # This would be called internally by the framework
    # reward_manager = load_reward_manager(
    #     config=config,
    #     tokenizer=tokenizer,
    #     num_examine=3,
    #     compute_score=example_grouped_compute_score,
    #     diversity_weight=0.1,
    #     consistency_weight=0.05,
    # )
    
    pass


# Example data preprocessing
def preprocess_data_with_groups():
    """
    Example of how to preprocess your data to include group_id.
    
    Use case 1: Multiple prompts belong to the same problem
    - You have the same problem with different phrasings
    - You want to reward consistency across phrasings
    
    Use case 2: Best-of-N sampling
    - You generate N responses for each prompt
    - You want to compute rewards considering all N responses together
    
    Use case 3: Multi-turn conversations
    - Multiple turns belong to the same conversation
    - You want to reward consistency across turns
    """
    import datasets
    
    # Example: Group every 3 consecutive prompts together
    def add_group_id(example, idx):
        group_id = idx // 3  # Prompts 0,1,2 -> group 0; 3,4,5 -> group 1, etc.
        
        # Add group_id to extra_info
        extra_info = example.get("extra_info", {})
        extra_info["group_id"] = group_id
        extra_info["index"] = idx
        example["extra_info"] = extra_info
        
        return example
    
    # Or: Use a field from your data to determine groups
    def add_group_id_from_field(example, idx):
        # If your dataset has a "problem_id" field
        group_id = example.get("problem_id", idx)
        
        extra_info = example.get("extra_info", {})
        extra_info["group_id"] = group_id
        extra_info["index"] = idx
        example["extra_info"] = extra_info
        
        return example
    
    # Apply to dataset
    # dataset = datasets.load_dataset("your_dataset")
    # dataset = dataset.map(add_group_id, with_indices=True)
    # dataset.to_parquet("train_with_groups.parquet")
    
    pass


if __name__ == "__main__":
    print("This is an example file showing how to use GroupedBatchRewardManager")
    print("\nKey steps:")
    print("1. Preprocess your data to add 'group_id' to extra_info field")
    print("2. Create a compute_score function that accepts group information")
    print("3. Configure your training to use 'grouped_batch' reward manager")
    print("\nSee the functions above for detailed examples.")


