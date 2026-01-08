#!/usr/bin/env python3
"""
Test script to verify the dummy reward function is working correctly.
"""
import sys
import os

# Add verl to path
sys.path.insert(0, '/home/sagemaker-user/user-default-efs/verl')

print("=" * 80)
print("🧪 Testing Dummy Reward Function")
print("=" * 80)

# Test 1: Import the function directly
print("\n1️⃣ Testing direct import...")
try:
    from recipe.spin.dummy_reward import dummy_reward
    print("   ✅ Successfully imported dummy_reward")
except Exception as e:
    print(f"   ❌ Failed to import: {e}")
    sys.exit(1)

# Test 2: Call the function
print("\n2️⃣ Testing function call...")
try:
    test_response = "The answer is 42. This is because we need to calculate 2 + 2 = 4, and then multiply by 10."
    score = dummy_reward(
        data_source='test',
        solution_str=test_response,
        ground_truth=None,  # No ground truth needed!
        extra_info={}
    )
    print(f"   ✅ Function returned score: {score}")
    assert 0.0 <= score <= 1.0, f"Score {score} out of range [0, 1]"
    print(f"   ✅ Score is valid: {score:.3f}")
except Exception as e:
    print(f"   ❌ Function call failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Test with the reward loading mechanism (like SPIN does)
print("\n3️⃣ Testing VERL's reward loading mechanism...")
try:
    from omegaconf import DictConfig
    from verl.trainer.ppo.reward import get_custom_reward_fn
    
    # Simulate config
    config = DictConfig({
        'custom_reward_function': {
            'path': '/home/sagemaker-user/user-default-efs/verl/recipe/spin/dummy_reward.py',
            'name': 'dummy_reward',
            'reward_kwargs': {}
        }
    })
    
    reward_fn = get_custom_reward_fn(config)
    
    if reward_fn is None:
        print("   ❌ get_custom_reward_fn returned None")
        sys.exit(1)
    
    print("   ✅ Successfully loaded reward function via VERL mechanism")
    
    # Test it
    test_response_2 = "Let me solve this step by step. First, I'll analyze the problem..."
    score_2 = reward_fn(
        data_source='test',
        solution_str=test_response_2,
        ground_truth=None
    )
    print(f"   ✅ Function returned score: {score_2:.3f}")
    
except Exception as e:
    print(f"   ❌ VERL reward loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Multiple calls to verify counter
print("\n4️⃣ Testing call counter...")
try:
    for i in range(3):
        score = dummy_reward(
            data_source='test',
            solution_str=f"Test response {i+1}",
            ground_truth=None
        )
    print("   ✅ Counter working (check output above)")
except Exception as e:
    print(f"   ❌ Counter test failed: {e}")
    sys.exit(1)

print("\n" + "=" * 80)
print("✅ ALL TESTS PASSED!")
print("=" * 80)
print("\n📝 What to look for in SPIN training logs:")
print("   - Lines with: 🎯 DUMMY REWARD CALLED")
print("   - Call counter incrementing")
print("   - 'ground_truth: None (not used)' messages")
print("   - Response previews and scores")
print("\n💡 If you see these in your training logs, the dummy reward is working!")
print("=" * 80)



