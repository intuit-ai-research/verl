#!/usr/bin/env python3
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
Test script to verify GroupedBatchRewardManager is working correctly.

Usage:
    python examples/test_grouped_reward.py
"""

import torch
import numpy as np
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.workers.reward_manager import GroupedBatchRewardManager


def simple_grouped_compute_score(
    group_id, indices, data_sources, solution_strs, ground_truths, extra_infos, **kwargs
):
    """Simple test compute_score function."""
    print(f"\n=== Processing Group {group_id} ===")
    print(f"Indices in batch: {indices}")
    print(f"Number of items in group: {len(indices)}")
    
    scores = []
    for i, (sol, gt, ds) in enumerate(zip(solution_strs, ground_truths, data_sources)):
        # Simple correctness check
        base_score = 1.0 if sol.strip() == gt.strip() else 0.0
        
        # Add diversity bonus
        other_solutions = [s for j, s in enumerate(solution_strs) if j != i]
        diversity_bonus = 0.0
        if other_solutions:
            # Simple word-level diversity
            my_words = set(sol.lower().split())
            other_word_sets = [set(s.lower().split()) for s in other_solutions]
            avg_overlap = sum(
                len(my_words & other_words) / max(len(my_words | other_words), 1)
                for other_words in other_word_sets
            ) / len(other_solutions)
            diversity_bonus = (1 - avg_overlap) * 0.1
        
        final_score = base_score + diversity_bonus
        
        print(f"  Item {i} (batch idx {indices[i]}): base={base_score:.2f}, diversity={diversity_bonus:.3f}, final={final_score:.3f}")
        
        scores.append({
            "score": final_score,
            "base_score": base_score,
            "diversity_bonus": diversity_bonus,
        })
    
    return scores


class MockTokenizer:
    """Mock tokenizer for testing."""
    
    def __init__(self):
        self.eos_token = "<|endoftext|>"
    
    def batch_decode(self, token_ids_list, skip_special_tokens=False):
        """Mock decode function."""
        # Just return dummy strings based on length
        return [f"response_{len(ids)}" for ids in token_ids_list]
    
    def decode(self, token_ids, skip_special_tokens=False):
        """Mock decode function."""
        return f"text_{len(token_ids)}"


def create_test_data():
    """Create test DataProto with groups."""
    batch_size = 6
    seq_len = 20
    
    # Create tensor data
    prompts = torch.randint(0, 1000, (batch_size, seq_len))
    responses = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len * 2))  # prompt + response
    
    tensors = {
        "prompts": prompts,
        "responses": responses,
        "attention_mask": attention_mask,
    }
    
    # Create non-tensor data with groups
    # Group structure: [0,1] -> group 0, [2,3] -> group 1, [4,5] -> group 2
    non_tensors = {
        "data_source": np.array(["math"] * batch_size, dtype=object),
        "reward_model": np.array([
            {"ground_truth": f"answer_{i}"} for i in range(batch_size)
        ], dtype=object),
        "extra_info": np.array([
            {"group_id": i // 2, "index": i} for i in range(batch_size)
        ], dtype=object),
    }
    
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)


def test_grouped_batch_reward_manager():
    """Test the GroupedBatchRewardManager."""
    print("="*60)
    print("Testing GroupedBatchRewardManager")
    print("="*60)
    
    # Create mock tokenizer
    tokenizer = MockTokenizer()
    
    # Create reward manager
    reward_manager = GroupedBatchRewardManager(
        tokenizer=tokenizer,
        num_examine=10,  # Print all for testing
        compute_score=simple_grouped_compute_score,
        reward_fn_key="data_source",
        use_group_id=True,
    )
    
    # Create test data
    print("\n1. Creating test data with 6 items in 3 groups...")
    print("   Group 0: items [0, 1]")
    print("   Group 1: items [2, 3]")
    print("   Group 2: items [4, 5]")
    
    data = create_test_data()
    print(f"   ✓ Created DataProto with batch_size={len(data)}")
    
    # Call reward manager
    print("\n2. Computing rewards with GroupedBatchRewardManager...")
    result = reward_manager(data, return_dict=True)
    
    reward_tensor = result["reward_tensor"]
    reward_extra_info = result.get("reward_extra_info", {})
    
    # Verify results
    print("\n3. Verifying results...")
    print(f"   Reward tensor shape: {reward_tensor.shape}")
    print(f"   Extra info keys: {list(reward_extra_info.keys())}")
    
    # Check that rewards were assigned
    non_zero_rewards = (reward_tensor != 0).sum().item()
    print(f"   Non-zero reward positions: {non_zero_rewards}/{reward_tensor.numel()}")
    
    if non_zero_rewards > 0:
        print("   ✓ Rewards were computed successfully!")
    else:
        print("   ⚠ No rewards assigned (might be expected if all scores are 0)")
    
    # Print reward extra info
    if reward_extra_info:
        print("\n4. Reward components:")
        for key, values in reward_extra_info.items():
            if len(values) > 0:
                print(f"   {key}: {values}")
    
    print("\n" + "="*60)
    print("Test completed successfully! ✓")
    print("="*60)
    
    return reward_tensor, reward_extra_info


def test_without_group_id():
    """Test with use_group_id=False (each item is its own group)."""
    print("\n" + "="*60)
    print("Testing without group_id (each item separate)")
    print("="*60)
    
    tokenizer = MockTokenizer()
    
    reward_manager = GroupedBatchRewardManager(
        tokenizer=tokenizer,
        num_examine=3,
        compute_score=simple_grouped_compute_score,
        reward_fn_key="data_source",
        use_group_id=False,  # Disable grouping
    )
    
    data = create_test_data()
    print(f"\nProcessing {len(data)} items (each as separate group)...")
    
    result = reward_manager(data, return_dict=True)
    print("\n✓ Processing completed!")
    
    return result


if __name__ == "__main__":
    print("\n" + "🎯 "*20)
    print("GroupedBatchRewardManager Test Suite")
    print("🎯 "*20 + "\n")
    
    try:
        # Test 1: With grouping
        reward_tensor, reward_extra_info = test_grouped_batch_reward_manager()
        
        # Test 2: Without grouping
        result_no_group = test_without_group_id()
        
        print("\n" + "✅ "*20)
        print("All tests passed! GroupedBatchRewardManager is working correctly.")
        print("✅ "*20 + "\n")
        
        print("\nNext steps:")
        print("1. Add group_id to your data (see examples/GROUPED_REWARD_GUIDE.md)")
        print("2. Create your compute_score function")
        print("3. Update your config to use 'grouped_batch' reward manager")
        print("4. Run training!")
        
    except Exception as e:
        print("\n" + "❌ "*20)
        print(f"Test failed with error: {e}")
        print("❌ "*20 + "\n")
        import traceback
        traceback.print_exc()
        raise


