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
import numpy as np

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager, RawRewardFn


@register("grouped_batch")
class GroupedBatchRewardManager(AbstractRewardManager):
    """
    A grouped batch reward manager that computes rewards for groups of prompts together.
    
    This manager groups data points by their 'group_id' field in extra_info, and computes
    rewards considering all items in the same group together. This is useful for:
    - Computing diversity rewards across multiple responses to related prompts
    - Computing consistency rewards across a group of prompts
    - Implementing best-of-N or worst-of-N strategies within groups
    
    Args:
        tokenizer (Tokenizer): The tokenizer to use for decoding the responses.
        num_examine (int): The number of responses to examine and print.
        compute_score (callable): The function to compute the rewards for each group.
            Signature: compute_score(group_id, indices, data_sources, solution_strs, 
                                     ground_truths, extra_infos, **kwargs) -> list[float|dict]
        reward_fn_key (str): The key to use for the reward function (default: "data_source").
        use_group_id (bool): Whether to group by group_id field. If False, treats each item as its own group.
        **reward_kwargs: Additional keyword arguments to pass to the reward function.
    
    Example compute_score function:
        def my_grouped_score(group_id, indices, data_sources, solution_strs, ground_truths, extra_infos):
            scores = []
            for i, (sol, gt) in enumerate(zip(solution_strs, ground_truths)):
                base_score = compute_base_score(sol, gt)
                # Add group-level adjustments
                diversity_bonus = compute_diversity(sol, solution_strs)
                scores.append(base_score + diversity_bonus)
            return scores
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score: RawRewardFn,
        reward_fn_key="data_source",
        use_group_id=True,
        **reward_kwargs
    ):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.use_group_id = use_group_id
        self.reward_kwargs = reward_kwargs

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        # If there is rm score, we directly return rm score
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
        prompt_ids = data.batch["prompts"]
        response_ids = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        # Step 1: Extract group_ids and organize data by groups
        group_to_indices = defaultdict(list)
        
        for i in range(len(data)):
            data_item = data[i]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            
            if self.use_group_id and isinstance(extra_info, dict):
                group_id = extra_info.get("group_id", i)
            else:
                # If no group_id, treat each item as its own group
                group_id = i
            
            group_to_indices[group_id].append(i)

        # Step 2: Decode all responses (batch decode for efficiency)
        all_response_strs = []
        all_prompt_strs = []
        
        # Collect all valid sequences
        all_valid_response_ids = []
        all_valid_prompt_ids = []
        
        for i in range(len(data)):
            valid_len = valid_response_lengths[i].item()
            valid_response_ids = response_ids[i][:valid_len]
            all_valid_response_ids.append(valid_response_ids)
            
            # Also decode prompts for debugging
            data_item = data[i]
            prompt_ids_item = data_item.batch["prompts"]
            prompt_length = prompt_ids_item.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids_item[-valid_prompt_length:]
            all_valid_prompt_ids.append(valid_prompt_ids)
        
        # Batch decode
        all_response_strs = self.tokenizer.batch_decode(all_valid_response_ids, skip_special_tokens=True)
        all_prompt_strs = self.tokenizer.batch_decode(all_valid_prompt_ids, skip_special_tokens=True)
        
        # Clean up EOS tokens
        eos_token = self.tokenizer.eos_token
        if eos_token:
            all_response_strs = [
                resp[:-len(eos_token)] if resp.endswith(eos_token) else resp
                for resp in all_response_strs
            ]

        # Step 3: Process each group
        already_printed = {}
        
        for group_id, indices in group_to_indices.items():
            # Gather all data for this group
            group_data_sources = []
            group_solution_strs = []
            group_ground_truths = []
            group_extra_infos = []
            
            for idx in indices:
                data_item = data[idx]
                group_data_sources.append(data_item.non_tensor_batch[self.reward_fn_key])
                group_solution_strs.append(all_response_strs[idx])
                group_ground_truths.append(data_item.non_tensor_batch["reward_model"]["ground_truth"])
                group_extra_infos.append(data_item.non_tensor_batch.get("extra_info", {}))

            # Compute scores for the entire group at once
            scores = self.compute_score(
                group_id=group_id,
                indices=indices,
                data_sources=group_data_sources,
                solution_strs=group_solution_strs,
                ground_truths=group_ground_truths,
                extra_infos=group_extra_infos,
                **self.reward_kwargs,
            )

            # Assign rewards back to the reward tensor
            for idx, score in zip(indices, scores):
                if isinstance(score, dict):
                    reward = score["score"]
                    for key, value in score.items():
                        reward_extra_info[key].append(value)
                else:
                    reward = score

                valid_len = valid_response_lengths[idx].item()
                reward_tensor[idx, valid_len - 1] = reward
                
                # Debug printing
                data_source = group_data_sources[indices.index(idx)]
                if already_printed.get(data_source, 0) < self.num_examine:
                    print(f"[group_id] {group_id}")
                    print(f"[prompt] {all_prompt_strs[idx]}")
                    print(f"[response] {all_response_strs[idx]}")
                    print(f"[ground_truth] {group_ground_truths[indices.index(idx)]}")
                    if isinstance(score, dict):
                        for key, value in score.items():
                            print(f"[{key}] {value}")
                    else:
                        print(f"[score] {score}")
                    print()
                    already_printed[data_source] = already_printed.get(data_source, 0) + 1

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor


