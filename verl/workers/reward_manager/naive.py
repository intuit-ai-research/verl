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

from collections import defaultdict
from typing import Any

import torch
from concurrent.futures import ThreadPoolExecutor, as_completed

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source

    def _extract_and_decode_batch(self, data: DataProto):
        """Extract valid sequences and decode them in batch for efficiency."""
        batch_size = len(data)
        
        # Vectorized extraction of valid sequences
        all_prompt_strs = []
        all_response_strs = []
        all_valid_response_lengths = []
        
        # Collect all valid token sequences
        all_valid_prompt_ids = []
        all_valid_response_ids = []
        
        for i in range(batch_size):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            
            all_valid_prompt_ids.append(valid_prompt_ids)
            all_valid_response_ids.append(valid_response_ids)
            all_valid_response_lengths.append(valid_response_length)
        
        # Batch decode for efficiency
        all_prompt_strs = self.tokenizer.batch_decode(all_valid_prompt_ids, skip_special_tokens=True)
        all_response_strs = self.tokenizer.batch_decode(all_valid_response_ids, skip_special_tokens=True)
        
        return all_prompt_strs, all_response_strs, all_valid_response_lengths

    def _compute_score_worker(self, args):
        """Worker function for parallel score computation."""
        i, data_source, response_str, ground_truth, extra_info = args
        
        score = self.compute_score(
            data_source=data_source,
            solution_str=response_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )
        
        return i, score

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}
        
        # Step 1: Extract and decode all sequences in batch
        all_prompt_strs, all_response_strs, all_valid_response_lengths = self._extract_and_decode_batch(data)
        
        # Step 2: Prepare arguments for parallel score computation
        score_args = []
        for i in range(len(data)):
            data_item = data[i]
            
            # Optional debug print for data items
            print(data_item)
            
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns
            
            score_args.append((i, data_source, all_response_strs[i], ground_truth, extra_info))
        
        # Step 3: Compute scores in parallel
        scores_dict = {}
        with ThreadPoolExecutor(max_workers=min(len(data), 8)) as executor:
            future_to_args = {executor.submit(self._compute_score_worker, args): args for args in score_args}
            
            for future in as_completed(future_to_args):
                try:
                    i, score = future.result()
                    scores_dict[i] = score
                except Exception as exc:
                    args = future_to_args[future]
                    print(f'Score computation for item {args[0]} generated an exception: {exc}')
                    # Set a default score of 0.0 for failed computations
                    scores_dict[args[0]] = 0.0
        
        # Step 4: Process results and fill reward tensor
        for i in range(len(data)):
            score = scores_dict[i]
            valid_response_length = all_valid_response_lengths[i]
            data_item = data[i]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            
            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, valid_response_length - 1] = reward

            # Handle debug printing (keep the original logic for printing)
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", all_prompt_strs[i])
                print("[response]", all_response_strs[i])
                print("[ground_truth]", data_item.non_tensor_batch["reward_model"]["ground_truth"])
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor