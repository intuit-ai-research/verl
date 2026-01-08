"""
Create minimal test data without ground truth for testing dummy reward.
"""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Sample prompts (no ground truth needed)
data = {
    'prompt': [
        'What is 2 + 2?',
        'Calculate 5 * 6.',
        'What is 10 - 3?',
        'Solve: 15 / 3',
        'What is 7 + 8?',
    ] * 4,  # Repeat to get 20 samples
    'data_source': ['math'] * 20,
}

df = pd.DataFrame(data)

# Save as parquet
train_path = '/home/sagemaker-user/data/gsm8k/train_no_gt.parquet'
test_path = '/home/sagemaker-user/data/gsm8k/test_no_gt.parquet'

df.to_parquet(train_path, index=False)
df.head(5).to_parquet(test_path, index=False)  # Small test set

print(f"✅ Created {train_path} with {len(df)} samples")
print(f"✅ Created {test_path} with 5 samples")
print("\nSample data:")
print(df.head())