"""
Dummy reward function for testing SPIN without ground truth.
This can be used as a template for your real reward function.
"""
import torch

# Global counter to track function calls
_call_count = 0

def dummy_reward(data_source, solution_str, ground_truth=None, extra_info=None, **kwargs):
    """
    Simple dummy reward function that doesn't require ground truth.
    
    Args:
        data_source: Source identifier for the data (e.g., 'gsm8k', 'math')
        solution_str: The generated response text
        ground_truth: Can be None - not used by this function
        extra_info: Additional metadata (optional)
        **kwargs: Additional keyword arguments
    
    Returns:
        float: Score between 0 and 1
    """
    global _call_count
    _call_count += 1
    
    # Example 1: Length-based reward (longer = better, up to a point)
    length = len(solution_str)
    length_score = min(length / 500.0, 1.0)  # Cap at 500 chars
    
    # Example 2: Check if response has some structure
    has_newlines = '\n' in solution_str
    structure_score = 0.2 if has_newlines else 0.0
    
    # Example 3: Check for keywords that might indicate a solution
    keywords = ['answer', 'result', 'therefore', 'so', 'thus']
    keyword_score = sum(0.1 for kw in keywords if kw.lower() in solution_str.lower())
    keyword_score = min(keyword_score, 0.3)  # Cap at 0.3
    
    # Combine scores
    total_score = length_score * 0.5 + structure_score + keyword_score
    
    # Normalize to 0-1
    final_score = min(max(total_score, 0.0), 1.0)
    
    # Print prominent debug info
    print("=" * 80)
    print(f"🎯 DUMMY REWARD CALLED (call #{_call_count})")
    print(f"   data_source: {data_source}")
    print(f"   length: {length} chars")
    print(f"   ground_truth: {ground_truth if ground_truth else 'None (not used)'}")
    print(f"   response preview: {solution_str[:100]}...")
    print(f"   SCORE: {final_score:.3f}")
    print("=" * 80)
    
    return final_score


def random_reward(data_source, solution_str, ground_truth=None, extra_info=None, **kwargs):
    """
    Pure random reward for testing - useful for checking if the system runs without errors.
    """
    import random
    score = random.random()
    print(f"[RANDOM REWARD] data_source={data_source}, random_score={score:.3f}")
    return score


def length_reward(data_source, solution_str, ground_truth=None, extra_info=None, **kwargs):
    """
    Simple length-based reward - rewards longer, more detailed responses.
    """
    length = len(solution_str)
    # Sigmoid-like scoring: reward responses between 100-800 chars
    if length < 50:
        score = 0.1
    elif length < 100:
        score = 0.3
    elif length < 300:
        score = 0.6
    elif length < 800:
        score = 0.9
    else:
        score = 0.7  # Penalize extremely long responses
    
    print(f"[LENGTH REWARD] length={length}, score={score:.3f}")
    return score