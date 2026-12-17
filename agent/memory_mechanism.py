import sys
import pickle
import os
import faiss
import numpy as np
import random
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import warnings

warnings.filterwarnings('ignore')


class MemoryMechanism_EASY:
    """
    Store and retrieve experiences using visual and task features.
    Add an experience only if its similarity to every stored experience is below the threshold.
    Store obs, RL_action, VLM_action, reward, next_obs, done, task_name, vis_feat and task_feat.
    """

    def __init__(
            self,
            max_memory_size: int = 10000,
            vis_similarity_threshold: float = 0.8,
            task_similarity_threshold: float = 0.9,
            merge_strategy: str = "centroid",
            retrieval_mode: str = "dual",  # "dual", "vis_only", "task_only"
            dual_retrieval_operator: str = "and",  # "and", "or", "weighted"
            vis_weight: float = 0.7,
            task_weight: float = 0.3,
            device: str = "cpu"
    ):
        """
        Initialize dual-feature memory.

        Args:
            max_memory_size: Maximum number of experiences
            vis_similarity_threshold: Visual similarity threshold
            task_similarity_threshold: Task similarity threshold
            merge_strategy: Merge strategy
            retrieval_mode: Retrieval mode
                - "dual": Dual-feature retrieval (default)
                - "vis_only": Visual features only
                - "task_only": Task features only
            dual_retrieval_operator: Dual-feature retrieval operator
                - "and": Require both thresholds (stricter)
                - "or": Require either threshold (less restrictive)
                - "weighted": Weighted similarity
            vis_weight: Visual weight in weighted mode
            task_weight: Task weight in weighted mode
            device: device
        """
        self.max_memory_size = max_memory_size
        self.vis_similarity_threshold = vis_similarity_threshold
        self.task_similarity_threshold = task_similarity_threshold
        self.merge_strategy = merge_strategy
        self.retrieval_mode = retrieval_mode
        self.dual_retrieval_operator = dual_retrieval_operator
        self.vis_weight = vis_weight
        self.task_weight = task_weight
        self.device = device

        # Allow "concat" as a dual_retrieval_operator
        # Add a FAISS index for concatenated features
        self.concat_faiss_index = None
        self.is_concat_faiss_trained = False
        self.concat_feat_dim = None  # vis_feat_dim + task_feat_dim

        # Validate the sum of weights
        if dual_retrieval_operator == "weighted":
            total_weight = vis_weight + task_weight
            if abs(total_weight - 1.0) > 1e-6:
                raise ValueError(f"权重和必须为1.0，当前: {total_weight}")

        # Store all experiences
        self.memory = {
            'indices': [],
            'obs': [],
            'rl_actions': [],
            'vlm_actions': [],
            'rewards': [],
            'next_obs': [],
            'not_dones': [],
            'task_names': [],
            'vlm_obses': [],      # Keep raw vlm_obs for feature recomputation
            'vis_feats': [],
            'task_feats': [],
            'timestamps': [],
            'access_counts': []
        }

        # Cache the index-to-position mapping
        self.index_to_position = {}

        # Infer feature dimensions on first insertion
        self.vis_feat_dim = None
        self.task_feat_dim = None

        # Index counter
        self.next_index = 0

        # Faiss index
        self.vis_faiss_index = None  # Visual feature index
        self.task_faiss_index = None  # Task feature index
        self.is_vis_faiss_trained = False
        self.is_task_faiss_trained = False
        self.ann_method = "Flat"

    def add_experience(
            self,
            obs: torch.Tensor,
            rl_action: torch.Tensor,
            vlm_action: torch.Tensor,
            reward: float,
            next_obs: torch.Tensor,
            not_dones: bool,
            task_name: str,
            vis_feat: torch.Tensor,
            task_feat: torch.Tensor = None,
            vlm_obs: np.ndarray = None  # Raw vlm_obs input
    ) -> bool:
        """
        Add an experience to memory.

        Args:
            task_feat: Optional task features

        Returns:
            True: Added successfully
            False: Skipped due to high similarity
        """
        # Prepare vis_feat
        if torch.is_tensor(vis_feat):
            vis_feat_np = vis_feat.detach().cpu().numpy()
        else:
            vis_feat_np = vis_feat
        vis_feat_np = vis_feat_np.reshape(-1)

        # Prepare task_feat
        if task_feat is not None:
            if torch.is_tensor(task_feat):
                task_feat_np = task_feat.detach().cpu().numpy()
            else:
                task_feat_np = task_feat
            task_feat_np = task_feat_np.reshape(-1)
        else:
            # Use a zero vector if task features are absent
            # Supply meaningful task features whenever possible
            task_feat_np = np.zeros(1) if self.task_feat_dim is None else np.zeros(self.task_feat_dim)

        # Infer feature dimensions from the first batch
        if self.vis_feat_dim is None:
            self.vis_feat_dim = len(vis_feat_np)
            print(f"设置视觉特征维度为: {self.vis_feat_dim}")

        if self.task_feat_dim is None:
            self.task_feat_dim = len(task_feat_np)
            print(f"设置任务特征维度为: {self.task_feat_dim}")

        # Validate feature dimensions
        if len(vis_feat_np) != self.vis_feat_dim:
            raise ValueError(f"视觉特征维度不匹配: 期望{self.vis_feat_dim}, 实际{len(vis_feat_np)}")
        if len(task_feat_np) != self.task_feat_dim:
            raise ValueError(f"任务特征维度不匹配: 期望{self.task_feat_dim}, 实际{len(task_feat_np)}")

        # Prepare vlm_obs
        if vlm_obs is not None:
            if torch.is_tensor(vlm_obs):
                vlm_obs_np = vlm_obs.detach().cpu().numpy()
            else:
                vlm_obs_np = np.array(vlm_obs)
        else:
            vlm_obs_np = None

        # 1. Compute similarity to all stored experiences
        if len(self.memory['vis_feats']) > 0:
            # Prepare query features
            query_vis_feat = vis_feat_np.reshape(1, -1)
            all_vis_feats = np.array(self.memory['vis_feats'])

            # Check for zero vectors
            query_vis_norm = np.linalg.norm(query_vis_feat)
            vis_similarity = 0.0

            if query_vis_norm == 0:
                print("警告：查询视觉特征为零向量，跳过视觉相似度检查")
            else:
                all_vis_norms = np.linalg.norm(all_vis_feats, axis=1)
                valid_vis_indices = all_vis_norms > 0

                if np.any(valid_vis_indices):
                    valid_vis_feats = all_vis_feats[valid_vis_indices]
                    query_vis_feat_norm = normalize(query_vis_feat, norm='l2', axis=1)
                    valid_vis_feats_norm = normalize(valid_vis_feats, norm='l2', axis=1)
                    vis_similarities = cosine_similarity(query_vis_feat_norm, valid_vis_feats_norm)[0]
                    max_vis_similarity = np.max(vis_similarities) if len(vis_similarities) > 0 else 0
                    vis_similarity = max_vis_similarity

            # Check task similarity when task features are available
            task_similarity = 0.0
            if task_feat is not None and len(self.memory['task_feats']) > 0:
                query_task_feat = task_feat_np.reshape(1, -1)
                all_task_feats = np.array(self.memory['task_feats'])

                query_task_norm = np.linalg.norm(query_task_feat)
                if query_task_norm == 0:
                    print("警告：查询任务特征为零向量，跳过任务相似度检查")
                else:
                    all_task_norms = np.linalg.norm(all_task_feats, axis=1)
                    valid_task_indices = all_task_norms > 0

                    if np.any(valid_task_indices):
                        valid_task_feats = all_task_feats[valid_task_indices]
                        query_task_feat_norm = normalize(query_task_feat, norm='l2', axis=1)
                        valid_task_feats_norm = normalize(valid_task_feats, norm='l2', axis=1)
                        task_similarities = cosine_similarity(query_task_feat_norm, valid_task_feats_norm)[0]
                        max_task_similarity = np.max(task_similarities) if len(task_similarities) > 0 else 0
                        task_similarity = max_task_similarity

            # Decide whether to insert based on similarity
            should_add = True

            # Dual-feature check
            if task_feat is not None:
                # AND logic skips insertion only when both features match
                # if (vis_similarity > self.vis_similarity_threshold and
                #         task_similarity > self.task_similarity_threshold):
                #     print(f"Experience too similar (vis: {vis_similarity:.4f} > {self.vis_similarity_threshold}, "
                #           f"task: {task_similarity:.4f} > {self.task_similarity_threshold}), Skipping insertion")
                #     should_add = False
                # Use task similarity only for retrieval, not insertion
                if vis_similarity > self.vis_similarity_threshold:
                    print(f"task_feat is not None, 视觉特征相似度过高 ({vis_similarity:.4f} > {self.vis_similarity_threshold}), 跳过添加")
                    should_add = False
            else:
                # Keep the visual-only behavior when task features are absent
                if vis_similarity > self.vis_similarity_threshold:
                    print(f"task_feat is None, 视觉特征相似度过高 ({vis_similarity:.4f} > {self.vis_similarity_threshold}), 跳过添加")
                    should_add = False

            if not should_add:
                return False

        # 2. Compress full memory before insertion
        if len(self.memory['indices']) >= self.max_memory_size:
            print(f"记忆已满 ({len(self.memory['indices'])} >= {self.max_memory_size}), 进行压缩...")
            self._compress_memory()

        # 3. Add the new experience
        obs_np = obs.detach().cpu().numpy().astype(np.uint8) if torch.is_tensor(obs) else np.array(obs).astype(
            np.uint8)
        rl_action_np = rl_action.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(
            rl_action) else np.array(rl_action).astype(np.float32)
        vlm_action_np = vlm_action.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(
            vlm_action) else np.array(vlm_action).astype(np.float32)
        next_obs_np = next_obs.detach().cpu().numpy().astype(np.uint8) if torch.is_tensor(next_obs) else np.array(
            next_obs).astype(np.uint8)

        idx = self.next_index
        self.next_index += 1

        # Store the experience including vlm_obses
        self.memory['indices'].append(idx)
        self.memory['obs'].append(obs_np)
        self.memory['rl_actions'].append(rl_action_np)
        self.memory['vlm_actions'].append(vlm_action_np)
        self.memory['rewards'].append(reward)
        self.memory['next_obs'].append(next_obs_np)
        self.memory['not_dones'].append(not_dones)
        self.memory['task_names'].append(task_name)
        self.memory['vlm_obses'].append(vlm_obs_np)  # New field
        self.memory['vis_feats'].append(vis_feat_np)
        self.memory['task_feats'].append(task_feat_np)
        self.memory['timestamps'].append(idx)
        self.memory['access_counts'].append(0)

        self.index_to_position[idx] = len(self.memory['indices']) - 1
        self._rebuild_faiss_indices()
        # print(f"Added experience {idx}, memory size: {len(self.memory['indices'])}")
        return True

    def _rebuild_faiss_indices(self):
        """Rebuild the visual and task FAISS indexes."""
        # Rebuild the visual index
        if len(self.memory['vis_feats']) > 0:
            vis_features = np.array(self.memory['vis_feats']).astype('float32')
            vis_norms = np.linalg.norm(vis_features, axis=1)

            if np.any(vis_norms == 0):
                print("警告：发现零向量视觉特征，跳过Faiss索引重建")
                self.vis_faiss_index = None
            else:
                faiss.normalize_L2(vis_features)
                if self.ann_method == "Flat":
                    self.vis_faiss_index = faiss.IndexFlatIP(self.vis_feat_dim)
                    self.vis_faiss_index.add(vis_features)
                    self.is_vis_faiss_trained = True
                else:
                    # Keep existing behavior for other ANN methods
                    pass

        # Rebuild the task index
        if len(self.memory['task_feats']) > 0 and np.any([np.linalg.norm(f) > 0 for f in self.memory['task_feats']]):
            task_features = np.array(self.memory['task_feats']).astype('float32')
            task_norms = np.linalg.norm(task_features, axis=1)

            if np.any(task_norms == 0):
                print("警告：发现零向量任务特征，跳过Faiss索引重建")
                self.task_faiss_index = None
            else:
                faiss.normalize_L2(task_features)
                if self.ann_method == "Flat":
                    self.task_faiss_index = faiss.IndexFlatIP(self.task_feat_dim)
                    self.task_faiss_index.add(task_features)
                    self.is_task_faiss_trained = True
                else:
                    # Other ANN methods
                    pass

        # Build the concatenated feature index
        if (self.dual_retrieval_operator == "concat"
                and len(self.memory['vis_feats']) > 0
                and len(self.memory['task_feats']) > 0):

            vis_arr = np.array(self.memory['vis_feats'], dtype='float32')
            task_arr = np.array(self.memory['task_feats'], dtype='float32')
            concat_feats = np.concatenate([vis_arr, task_arr], axis=1)  # (N, D_vis+D_task)

            norms = np.linalg.norm(concat_feats, axis=1)
            if np.any(norms == 0):
                self.concat_faiss_index = None
                return

            self.concat_feat_dim = concat_feats.shape[1]
            faiss.normalize_L2(concat_feats)
            self.concat_faiss_index = faiss.IndexFlatIP(self.concat_feat_dim)
            self.concat_faiss_index.add(concat_feats)
            self.is_concat_faiss_trained = True


    def retrieve_by_features(
            self,
            vis_feat: Optional[torch.Tensor] = None,
            task_feat: Optional[torch.Tensor] = None,
            k: int = 10,
            vis_similarity_threshold: float = 0.7,
            task_similarity_threshold: float = 0.8,
            return_similarity: bool = True,
            task_name_filter: Optional[str] = None
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """
        Retrieve experiences using both feature types.

        Args:
            vis_feat: Optional visual features
            task_feat: Optional task features
            k: Number of experiences to return
            vis_similarity_threshold: Visual similarity threshold
            task_similarity_threshold: Task similarity threshold
            return_similarity: Whether to return similarity scores

        Returns:
            Experiences and corresponding similarity scores
        """
        if len(self.memory['indices']) == 0:
            return ([], None) if return_similarity else ([], [])

        # Choose features based on retrieval mode
        if self.retrieval_mode == "vis_only" and vis_feat is None:
            raise ValueError("vis_only模式需要提供vis_feat")
        elif self.retrieval_mode == "task_only" and task_feat is None:
            raise ValueError("task_only模式需要提供task_feat")
        elif self.retrieval_mode == "dual" and vis_feat is None and task_feat is None:
            raise ValueError("dual模式需要至少提供一个特征")

        # Retrieve using the selected operator
        if self.dual_retrieval_operator == "concat":
            return self._retrieve_with_concat_logic(
                vis_feat, task_feat, k,
                vis_similarity_threshold,  # concat mode uses the visual threshold for the combined score
                return_similarity, task_name_filter
            )
        elif self.dual_retrieval_operator == "and":
            return self._retrieve_with_and_logic(
                vis_feat, task_feat, k, vis_similarity_threshold, task_similarity_threshold,
                return_similarity, task_name_filter
            )
        elif self.dual_retrieval_operator == "or":
            return self._retrieve_with_or_logic(
                vis_feat, task_feat, k, vis_similarity_threshold, task_similarity_threshold,
                return_similarity, task_name_filter
            )
        elif self.dual_retrieval_operator == "weighted":
            return self._retrieve_with_weighted_logic(
                vis_feat, task_feat, k, vis_similarity_threshold, task_similarity_threshold,
                return_similarity, task_name_filter
            )
        else:
            raise ValueError(f"未知的dual_retrieval_operator: {self.dual_retrieval_operator}")

    def best_similarity_unfiltered(
            self,
            vis_feat: Optional[torch.Tensor] = None,
            task_feat: Optional[torch.Tensor] = None,
            task_name_filter: Optional[str] = None
    ) -> float:
        """Highest query-to-memory similarity before any threshold filtering.

        Logging helper only. When retrieval misses, the best-match score is
        still meaningful and should be recorded instead of a zero placeholder.
        This method does not affect which entries are retrieved.
        """
        n = len(self.memory['indices'])
        if n == 0:
            return 0.0
        positions = list(range(n))
        if task_name_filter is not None:
            positions = [p for p in positions
                         if self.memory['task_names'][p] == task_name_filter]
        if not positions:
            return 0.0

        op = self.dual_retrieval_operator
        if op == "concat":
            if vis_feat is None or task_feat is None:
                return 0.0
            vis_np = (vis_feat.detach().cpu().numpy() if torch.is_tensor(vis_feat)
                      else np.asarray(vis_feat))
            task_np = (task_feat.detach().cpu().numpy() if torch.is_tensor(task_feat)
                       else np.asarray(task_feat))
            query = np.concatenate([vis_np.reshape(-1), task_np.reshape(-1)]).astype('float32').reshape(1, -1)
            all_vis = np.asarray(self.memory['vis_feats'], dtype='float32')
            all_task = np.asarray(self.memory['task_feats'], dtype='float32')
            all_concat = np.concatenate([all_vis, all_task], axis=1)
            sims = self._calculate_cosine_similarities(query, all_concat[positions])
            return float(np.max(sims)) if len(sims) else 0.0

        vis_sims = None
        task_sims = None
        if vis_feat is not None:
            vis_sims = self._calculate_similarities(
                vis_feat, self.memory['vis_feats'], self.vis_faiss_index, "vis")
        if task_feat is not None:
            task_sims = self._calculate_similarities(
                task_feat, self.memory['task_feats'], self.task_faiss_index, "task")

        scores = []
        for p in positions:
            v = float(vis_sims[p]) if vis_sims is not None else None
            t = float(task_sims[p]) if task_sims is not None else None
            if op == "and":
                if v is not None and t is not None:
                    scores.append((v + t) / 2.0)
                elif v is not None:
                    scores.append(v)
                elif t is not None:
                    scores.append(t)
            elif op == "or":
                scores.append(max(x for x in (v, t) if x is not None))
            elif op == "weighted":
                score = 0.0
                if v is not None:
                    score += self.vis_weight * v
                if t is not None:
                    score += self.task_weight * t
                scores.append(score)
            else:
                scores.append(max(x for x in (v, t) if x is not None))
        return float(max(scores)) if scores else 0.0

    def _retrieve_with_concat_logic(
            self,
            vis_feat,
            task_feat,
            k: int,
            similarity_threshold: float,  # Similarity threshold for concatenated vectors
            return_similarity: bool,
            task_name_filter: Optional[str] = None
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Run a single FAISS search on concatenated vis_feat and task_feat."""

        if vis_feat is None or task_feat is None:
            raise ValueError("concat 模式需要同时提供 vis_feat 和 task_feat")

        # --- Concatenate query vectors ---
        vis_np = vis_feat.detach().cpu().numpy() if torch.is_tensor(vis_feat) else np.array(vis_feat)
        task_np = task_feat.detach().cpu().numpy() if torch.is_tensor(task_feat) else np.array(task_feat)
        query = np.concatenate([vis_np.reshape(-1), task_np.reshape(-1)]).astype('float32').reshape(1, -1)

        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            print("警告：concat 查询特征为零向量")
            return ([], np.array([])) if return_similarity else ([], None)

        # Require visual similarity to meet the same threshold as the concatenated score.
        visual_sims = self._calculate_similarities(
            vis_feat, self.memory['vis_feats'], self.vis_faiss_index, "vis")

        # --- Faiss retrieval ---
        if self.concat_faiss_index is not None:
            faiss.normalize_L2(query)
            search_k = len(self.memory['indices'])  # Search all entries (B5)
            D, I = self.concat_faiss_index.search(query, search_k)

            candidate_positions = []
            candidate_similarities = []
            for dist, idx in zip(D[0], I[0]):
                if idx < 0:  # Faiss padding entries are invalid
                    continue
                if dist >= similarity_threshold and visual_sims[int(idx)] >= similarity_threshold:
                    candidate_positions.append(int(idx))
                    candidate_similarities.append(float(dist))
        else:
            # Fall back to manual computation
            all_vis = np.array(self.memory['vis_feats'], dtype='float32')
            all_task = np.array(self.memory['task_feats'], dtype='float32')
            all_concat = np.concatenate([all_vis, all_task], axis=1)
            sims = self._calculate_cosine_similarities(query, all_concat)
            candidate_positions = [
                i for i, s in enumerate(sims)
                if s >= similarity_threshold and visual_sims[i] >= similarity_threshold
            ]
            candidate_similarities = [sims[i] for i in candidate_positions]

        # --- Select the top k ---
        if task_name_filter is not None:
            filtered = [
                (pos, sim) for pos, sim in zip(candidate_positions, candidate_similarities)
                if self.memory['task_names'][pos] == task_name_filter
            ]
            candidate_positions = [pos for pos, _ in filtered]
            candidate_similarities = [sim for _, sim in filtered]

        if candidate_similarities:
            order = np.argsort(candidate_similarities)[::-1][:k]
            selected_pos = [candidate_positions[i] for i in order]
            selected_sims = [candidate_similarities[i] for i in order]
        else:
            selected_pos, selected_sims = [], []

        return self._build_experience_results(selected_pos, selected_sims, return_similarity)

    def _retrieve_with_and_logic(
            self,
            vis_feat: Optional[torch.Tensor],
            task_feat: Optional[torch.Tensor],
            k: int,
            vis_threshold: float,
            task_threshold: float,
            return_similarity: bool,
            task_name_filter: Optional[str] = None
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Require both similarity thresholds (AND)."""

        n = len(self.memory['indices'])

        # Compute all visual similarities
        vis_similarities = np.zeros(n)
        if vis_feat is not None:
            vis_similarities = self._calculate_similarities(
                vis_feat, self.memory['vis_feats'], self.vis_faiss_index, "vis"
            )

        # Compute all task similarities
        task_similarities = np.zeros(n)
        if task_feat is not None:
            task_similarities = self._calculate_similarities(
                task_feat, self.memory['task_feats'], self.task_faiss_index, "task"
            )

        # AND Apply each threshold to its own feature type
        # vis_feat set to None disables the visual check. The same applies to task_feat.
        candidate_positions = []
        candidate_similarities = []

        for pos in range(n):
            vis_ok = (vis_feat is None) or (vis_similarities[pos] >= vis_threshold)
            task_ok = (task_feat is None) or (task_similarities[pos] >= task_threshold)

            if vis_ok and task_ok and (
                    task_name_filter is None or self.memory['task_names'][pos] == task_name_filter):
                candidate_positions.append(pos)
                # Average both scores when available, otherwise use the available score
                if vis_feat is not None and task_feat is not None:
                    combined_sim = (vis_similarities[pos] + task_similarities[pos]) / 2.0
                elif vis_feat is not None:
                    combined_sim = vis_similarities[pos]
                else:
                    combined_sim = task_similarities[pos]
                candidate_similarities.append(combined_sim)

        # Rank by combined similarity and take the top k
        if candidate_similarities:
            sorted_indices = np.argsort(candidate_similarities)[::-1][:k]
            selected_positions = [candidate_positions[i] for i in sorted_indices]
            selected_similarities = [candidate_similarities[i] for i in sorted_indices]
        else:
            selected_positions = []
            selected_similarities = []

        return self._build_experience_results(selected_positions, selected_similarities, return_similarity)

    def _retrieve_with_or_logic(
            self,
            vis_feat: Optional[torch.Tensor],
            task_feat: Optional[torch.Tensor],
            k: int,
            vis_threshold: float,
            task_threshold: float,
            return_similarity: bool,
            task_name_filter: Optional[str] = None
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Require either similarity threshold (OR)."""
        candidate_positions_set = set()
        all_similarities = {}

        # Compute visual similarity
        if vis_feat is not None:
            vis_similarities = self._calculate_similarities(
                vis_feat, self.memory['vis_feats'], self.vis_faiss_index, "vis"
            )

            for pos, sim in enumerate(vis_similarities):
                if sim >= vis_threshold:
                    candidate_positions_set.add(pos)
                    # Record visual similarity
                    if pos not in all_similarities or sim > all_similarities[pos]:
                        all_similarities[pos] = sim

        # Compute task similarity
        if task_feat is not None:
            task_similarities = self._calculate_similarities(
                task_feat, self.memory['task_feats'], self.task_faiss_index, "task"
            )

            for pos, sim in enumerate(task_similarities):
                if sim >= task_threshold:
                    candidate_positions_set.add(pos)
                    # Keep the higher similarity when both are available (averaging is another option)
                    if pos not in all_similarities or sim > all_similarities[pos]:
                        all_similarities[pos] = sim

        # Convert to a list and sort
        candidate_positions = [
            pos for pos in candidate_positions_set
            if task_name_filter is None or self.memory['task_names'][pos] == task_name_filter
        ]
        candidate_similarities = [all_similarities[pos] for pos in candidate_positions]

        # Take the top k by similarity
        if candidate_similarities:
            sorted_indices = np.argsort(candidate_similarities)[::-1][:k]
            selected_positions = [candidate_positions[i] for i in sorted_indices]
            selected_similarities = [candidate_similarities[i] for i in sorted_indices]
        else:
            selected_positions = []
            selected_similarities = []

        return self._build_experience_results(selected_positions, selected_similarities, return_similarity)

    def _retrieve_with_weighted_logic(
            self,
            vis_feat: Optional[torch.Tensor],
            task_feat: Optional[torch.Tensor],
            k: int,
            vis_threshold: float,
            task_threshold: float,
            return_similarity: bool,
            task_name_filter: Optional[str] = None
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Retrieve using weighted similarity."""
        # Compute combined similarity
        combined_similarities = np.zeros(len(self.memory['indices']))
        valid_positions = []

        # Compute visual similarity
        if vis_feat is not None:
            vis_similarities = self._calculate_similarities(
                vis_feat, self.memory['vis_feats'], self.vis_faiss_index, "vis"
            )

            # Discard scores below the threshold
            for pos, sim in enumerate(vis_similarities):
                if sim >= vis_threshold:
                    combined_similarities[pos] += self.vis_weight * sim
                    if pos not in valid_positions:
                        valid_positions.append(pos)

        # Compute task similarity
        if task_feat is not None:
            task_similarities = self._calculate_similarities(
                task_feat, self.memory['task_feats'], self.task_faiss_index, "task"
            )

            for pos, sim in enumerate(task_similarities):
                if sim >= task_threshold:
                    combined_similarities[pos] += self.task_weight * sim
                    if pos not in valid_positions:
                        valid_positions.append(pos)
                elif pos in valid_positions:
                    # Reduce the weight for visual matches that fail the task threshold
                    combined_similarities[pos] -= 0.1  # Penalty

        # Consider valid positions only
        if task_name_filter is not None:
            valid_positions = [
                pos for pos in valid_positions
                if self.memory['task_names'][pos] == task_name_filter
            ]
        valid_combined_similarities = combined_similarities[valid_positions]

        # Take the top k by combined similarity
        if len(valid_positions) > 0:
            sorted_indices = np.argsort(valid_combined_similarities)[::-1][:k]
            selected_positions = [valid_positions[i] for i in sorted_indices]
            selected_similarities = [valid_combined_similarities[i] for i in sorted_indices]
        else:
            selected_positions = []
            selected_similarities = []

        return self._build_experience_results(selected_positions, selected_similarities, return_similarity)

    def _calculate_similarities(
            self,
            query_feat: torch.Tensor,
            memory_feats: List[np.ndarray],
            faiss_index: Any,
            feat_type: str
    ) -> np.ndarray:
        """Compute similarity with optional FAISS acceleration."""
        query_feat_np = query_feat.detach().cpu().numpy() if torch.is_tensor(query_feat) else query_feat
        query_feat_np = query_feat_np.reshape(1, -1).astype('float32')

        query_norm = np.linalg.norm(query_feat_np)
        if query_norm == 0:
            print(f"警告：查询{feat_type}特征为零向量")
            return np.zeros(len(memory_feats))

        if faiss_index is not None and len(memory_feats) > 0:
            try:
                faiss.normalize_L2(query_feat_np)
                search_k = len(memory_feats)  # Search all entries without a limit of 100 (B5)
                D, I = faiss_index.search(query_feat_np, search_k)

                similarities = np.zeros(len(memory_feats))
                for dist, idx in zip(D[0], I[0]):
                    if idx >= 0:  # Align positions by idx (B1)
                        similarities[int(idx)] = float(dist)

                return np.clip(similarities, 0.0, 1.0)
            except Exception as e:
                print(f"Faiss检索失败 ({feat_type}): {e}，回退到普通计算")

        return self._calculate_cosine_similarities(query_feat_np, np.array(memory_feats))

    def _calculate_similarities_for_positions(
            self,
            query_feat: torch.Tensor,
            memory_feats: List[np.ndarray],
            positions: List[int]
    ) -> np.ndarray:
        """Compute similarity at specified positions."""
        if not positions:
            return np.array([])

        query_feat_np = query_feat.detach().cpu().numpy() if torch.is_tensor(query_feat) else query_feat
        query_feat_np = query_feat_np.reshape(1, -1).astype('float32')

        # Extract features at the requested positions
        selected_feats = np.array([memory_feats[pos] for pos in positions])

        # Compute similarity
        return self._calculate_cosine_similarities(query_feat_np, selected_feats)

    def _calculate_cosine_similarities(
            self,
            query_feat: np.ndarray,
            memory_feats: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarity."""
        if len(memory_feats) == 0:
            return np.array([])

        # Check for zero vectors
        query_norm = np.linalg.norm(query_feat)
        if query_norm == 0:
            return np.zeros(len(memory_feats))

        all_norms = np.linalg.norm(memory_feats, axis=1)
        valid_indices = all_norms > 0

        similarities = np.zeros(len(memory_feats))

        if np.any(valid_indices):
            valid_feats = memory_feats[valid_indices]
            query_norm = normalize(query_feat, norm='l2', axis=1)
            valid_feats_norm = normalize(valid_feats, norm='l2', axis=1)
            valid_similarities = cosine_similarity(query_norm, valid_feats_norm)[0]
            similarities[valid_indices] = valid_similarities

        return np.clip(similarities, 0.0, 1.0)

    def _build_experience_results(self, positions: List[int], similarities: List[float],
                                  return_similarity: bool = True) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Build the returned experiences."""
        if not positions:
            return ([], None) if return_similarity else ([], [])

        experiences = []
        for pos, sim in zip(positions, similarities):
            if pos >= len(self.memory['indices']):
                continue

            experience_idx = self.memory['indices'][pos]
            experience = {
                'memory_index': experience_idx,
                'obs': self.memory['obs'][pos],
                'rl_action': self.memory['rl_actions'][pos],
                'vlm_action': self.memory['vlm_actions'][pos],
                'reward': self.memory['rewards'][pos],
                'next_obs': self.memory['next_obs'][pos],
                'not_dones': self.memory['not_dones'][pos],
                'task_name': self.memory['task_names'][pos],
                'vis_feat': self.memory['vis_feats'][pos],
                'task_feat': self.memory['task_feats'][pos],
                'index': experience_idx,
                'access_count': self.memory['access_counts'][pos],
                'similarity': sim
            }
            experiences.append(experience)
            self.memory['access_counts'][pos] += 1

        if return_similarity:
            return experiences, np.array(similarities)
        else:
            return experiences

    def _compress_memory(self):
        """Compress memory by merging the two most visually similar experiences."""
        if len(self.memory['vis_feats']) < 2:
            return

        print(f"开始压缩内存，当前大小: {len(self.memory['indices'])}")

        # 1. Compute the pairwise visual similarity matrix
        features = np.array(self.memory['vis_feats'])
        norms = np.linalg.norm(features, axis=1)
        valid_indices = norms > 0

        if np.sum(valid_indices) < 2:
            # Fall back to eviction by access count
            self._remove_by_access_count()
            return

        valid_features = features[valid_indices]
        valid_positions = np.where(valid_indices)[0]

        if len(valid_features) < 2:
            self._remove_by_access_count()
            return

        # Compute the similarity matrix
        similarity_matrix = cosine_similarity(valid_features)
        np.fill_diagonal(similarity_matrix, -1)

        # 2. Find the two most similar experiences
        max_sim = np.max(similarity_matrix)
        if max_sim <= 0:
            self._remove_by_access_count()
            return

        max_idx = np.unravel_index(np.argmax(similarity_matrix), similarity_matrix.shape)
        valid_pos1, valid_pos2 = max_idx

        # Map back to positions in memory
        pos1 = valid_positions[valid_pos1]
        pos2 = valid_positions[valid_pos2]

        # Merge both visual and task features
        self._merge_experiences(pos1, pos2)

        print(f"压缩后内存大小: {len(self.memory['indices'])}")

        # Update the FAISS index
        self._rebuild_faiss_indices()

    def _remove_by_access_count(self):
        """Evict the least frequently accessed experience."""
        access_counts = np.array(self.memory['access_counts'])
        idx_to_remove = np.argmin(access_counts)
        removed_idx = self.memory['indices'][idx_to_remove]
        self._remove_experience(idx_to_remove)
        print(f"删除访问次数最少的经验 (索引: {removed_idx})")
        self._rebuild_faiss_indices()

    def _merge_experiences(self, pos1: int, pos2: int):
        """Merge two experiences and their visual and task features."""
        if pos1 > pos2:
            pos1, pos2 = pos2, pos1

        # Choose which experience to keep using the merge strategy
        if self.merge_strategy == "centroid":
            if self.memory['access_counts'][pos1] >= self.memory['access_counts'][pos2]:
                keep_pos, remove_pos = pos1, pos2
            else:
                keep_pos, remove_pos = pos2, pos1
        elif self.merge_strategy == "random":
            import random
            if random.random() < 0.5:
                keep_pos, remove_pos = pos1, pos2
            else:
                keep_pos, remove_pos = pos2, pos1
        elif self.merge_strategy == "oldest":
            if self.memory['timestamps'][pos1] <= self.memory['timestamps'][pos2]:
                keep_pos, remove_pos = pos1, pos2
            else:
                keep_pos, remove_pos = pos2, pos1
        elif self.merge_strategy == "newest":
            if self.memory['timestamps'][pos1] >= self.memory['timestamps'][pos2]:
                keep_pos, remove_pos = pos1, pos2
            else:
                keep_pos, remove_pos = pos2, pos1
        elif self.merge_strategy == "access_count":
            if self.memory['access_counts'][pos1] >= self.memory['access_counts'][pos2]:
                keep_pos, remove_pos = pos1, pos2
            else:
                keep_pos, remove_pos = pos2, pos1
        else:
            raise ValueError(f"未知合并策略: {self.merge_strategy}")

        # Merge visual features
        vis_feat1 = self.memory['vis_feats'][pos1]
        vis_feat2 = self.memory['vis_feats'][pos2]
        if (np.linalg.norm(vis_feat1) > 0 and np.linalg.norm(vis_feat2) > 0):
            new_vis_feat = (vis_feat1 + vis_feat2) / 2.0
        else:
            new_vis_feat = vis_feat1 if np.linalg.norm(vis_feat1) > 0 else vis_feat2

        # Merge task features
        task_feat1 = self.memory['task_feats'][pos1]
        task_feat2 = self.memory['task_feats'][pos2]
        if (np.linalg.norm(task_feat1) > 0 and np.linalg.norm(task_feat2) > 0):
            new_task_feat = (task_feat1 + task_feat2) / 2.0
        else:
            new_task_feat = task_feat1 if np.linalg.norm(task_feat1) > 0 else task_feat2

        # Update the retained experience
        self.memory['vis_feats'][keep_pos] = new_vis_feat
        self.memory['task_feats'][keep_pos] = new_task_feat
        self.memory['rewards'][keep_pos] = (self.memory['rewards'][pos1] + self.memory['rewards'][pos2]) / 2.0
        self.memory['access_counts'][keep_pos] = self.memory['access_counts'][pos1] + self.memory['access_counts'][pos2]
        self.memory['timestamps'][keep_pos] = max(self.memory['timestamps'][pos1], self.memory['timestamps'][pos2])

        # Remove the other experience
        keep_idx = self.memory['indices'][keep_pos]
        remove_idx = self.memory['indices'][remove_pos]
        self._remove_experience(remove_pos)
        self._update_index_mapping()

        print(f"合并经验: 保留索引 {keep_idx}，删除索引 {remove_idx}")

    def _remove_experience(self, pos: int):
        """Remove the experience at the specified position."""
        if pos < 0 or pos >= len(self.memory['indices']):
            return

        for key in self.memory.keys():
            if len(self.memory[key]) > pos:
                del self.memory[key][pos]

    # Preserve compatibility with the original interface
    def retrieve_by_feature(
            self,
            vis_feat: torch.Tensor,
            k: int = 10,
            similarity_threshold: float = 0.7,
            return_similarity: bool = True
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Retrieve by visual features only for backward compatibility."""
        return self.retrieve_by_features(
            vis_feat=vis_feat,
            task_feat=None,
            k=k,
            vis_similarity_threshold=similarity_threshold,
            task_similarity_threshold=0.0,
            return_similarity=return_similarity
        )

    def retrieve_by_task_feature(
            self,
            task_feat: torch.Tensor,
            k: int = 10,
            similarity_threshold: float = 0.8,
            return_similarity: bool = True
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """Retrieve by task features only."""
        return self.retrieve_by_features(
            vis_feat=None,
            task_feat=task_feat,
            k=k,
            vis_similarity_threshold=0.0,
            task_similarity_threshold=similarity_threshold,
            return_similarity=return_similarity
        )

    # Keep other methods unchanged except for task_feats support
    def retrieve_by_index(self, index: int) -> Optional[Dict]:
        """Retrieve experiences by index."""
        pos = self._get_position_by_index(index)
        if pos is None:
            return None

        experience = {
            'obs': self.memory['obs'][pos],
            'rl_action': self.memory['rl_actions'][pos],
            'vlm_action': self.memory['vlm_actions'][pos],
            'reward': self.memory['rewards'][pos],
            'next_obs': self.memory['next_obs'][pos],
            'not_dones': self.memory['not_dones'][pos],
            'task_name': self.memory['task_names'][pos],
            'vis_feat': self.memory['vis_feats'][pos],
            'task_feat': self.memory['task_feats'][pos],
            'index': index,
            'access_count': self.memory['access_counts'][pos]
        }

        self.memory['access_counts'][pos] += 1
        return experience

    def get_statistics(self) -> Dict:
        """Return memory statistics."""
        stats = {
            'total_experiences': len(self.memory['indices']),
            'max_size': self.max_memory_size,
            'avg_access_count': np.mean(self.memory['access_counts']) if self.memory['access_counts'] else 0,
            'max_access_count': max(self.memory['access_counts']) if self.memory['access_counts'] else 0,
            'vis_similarity_threshold': self.vis_similarity_threshold,
            'task_similarity_threshold': self.task_similarity_threshold,
            'retrieval_mode': self.retrieval_mode,
            'dual_retrieval_operator': self.dual_retrieval_operator,
            'vis_faiss_available': self.vis_faiss_index is not None,
            'task_faiss_available': self.task_faiss_index is not None
        }

        # Compute feature similarity statistics
        if len(self.memory['vis_feats']) > 1:
            vis_features = np.array(self.memory['vis_feats'])
            vis_similarity_matrix = cosine_similarity(vis_features)
            upper_tri = vis_similarity_matrix[np.triu_indices_from(vis_similarity_matrix, k=1)]
            if len(upper_tri) > 0:
                stats.update({
                    'avg_vis_similarity': float(np.mean(upper_tri)),
                    'max_vis_similarity': float(np.max(upper_tri)),
                    'min_vis_similarity': float(np.min(upper_tri)),
                })

        if len(self.memory['task_feats']) > 1:
            task_features = np.array(self.memory['task_feats'])
            task_similarity_matrix = cosine_similarity(task_features)
            upper_tri = task_similarity_matrix[np.triu_indices_from(task_similarity_matrix, k=1)]
            if len(upper_tri) > 0:
                stats.update({
                    'avg_task_similarity': float(np.mean(upper_tri)),
                    'max_task_similarity': float(np.max(upper_tri)),
                    'min_task_similarity': float(np.min(upper_tri)),
                })

        return stats

    def save(self, filepath: str):
        """Save memory to a file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        save_data = {
            'memory': self.memory,
            'next_index': self.next_index,
            'vis_feat_dim': self.vis_feat_dim,
            'task_feat_dim': self.task_feat_dim,
            'config': {
                'max_memory_size': self.max_memory_size,
                'vis_similarity_threshold': self.vis_similarity_threshold,
                'task_similarity_threshold': self.task_similarity_threshold,
                'merge_strategy': self.merge_strategy,
                'retrieval_mode': self.retrieval_mode,
                'dual_retrieval_operator': self.dual_retrieval_operator,
                'vis_weight': self.vis_weight,
                'task_weight': self.task_weight,
                'device': self.device
            }
        }

        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)

        print(f"记忆已保存到 {filepath}")

    def load(self, filepath: str):
        """Load memory from a file."""
        if not os.path.exists(filepath):
            print(f"文件不存在: {filepath}")
            return

        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)

        self.memory = save_data['memory']
        self.next_index = save_data['next_index']
        self.vis_feat_dim = save_data.get('vis_feat_dim')
        self.task_feat_dim = save_data.get('task_feat_dim')

        # Initialize task_feats for older files that lack this field
        if 'task_feats' not in self.memory:
            self.memory['task_feats'] = []
            if self.task_feat_dim is not None:
                # Add empty task features to existing experiences
                for _ in range(len(self.memory['indices'])):
                    self.memory['task_feats'].append(np.zeros(self.task_feat_dim))

        # Update configuration
        config = save_data['config']
        self.max_memory_size = config['max_memory_size']
        self.vis_similarity_threshold = config.get('vis_similarity_threshold', 0.8)
        self.task_similarity_threshold = config.get('task_similarity_threshold', 0.9)
        self.merge_strategy = config['merge_strategy']
        # self.retrieval_mode = config.get('retrieval_mode', 'dual')
        # self.dual_retrieval_operator = config.get('dual_retrieval_operator', 'and')
        self.vis_weight = config.get('vis_weight', 0.7)
        self.task_weight = config.get('task_weight', 0.3)

        # Rebuild the position map and FAISS indexes
        self._update_index_mapping()
        self._rebuild_faiss_indices()

        print(f"记忆已从 {filepath} 加载，包含 {len(self.memory['indices'])} 个经验")

    def __len__(self) -> int:
        """Return the number of stored experiences."""
        return len(self.memory['indices'])

    def _get_position_by_index(self, index: int) -> Optional[int]:
        """Find the memory position of a unique index."""
        if index in self.index_to_position:
            pos = self.index_to_position[index]
            if pos < len(self.memory['indices']) and self.memory['indices'][pos] == index:
                return pos

        try:
            pos = self.memory['indices'].index(index)
            self.index_to_position[index] = pos
            return pos
        except ValueError:
            return None

    def _update_index_mapping(self):
        """Update the index-to-position mapping."""
        self.index_to_position = {idx: pos for pos, idx in enumerate(self.memory['indices'])}

    #
    def retrieve_randomly(
            self,
            vis_feat: Optional[torch.Tensor] = None,
            task_feat: Optional[torch.Tensor] = None,
            k: int = 10,
            vis_similarity_threshold: float = 0.7,
            task_similarity_threshold: float = 0.8,
            return_similarity: bool = True
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """
        Sample k experiences randomly and compute their actual similarity to the query.

        Args:
            vis_feat: Optional visual features
            task_feat: Optional task features
            k: Number of experiences to retrieve
            vis_similarity_threshold: Visual threshold (ignored for interface compatibility)
            task_similarity_threshold: Task threshold (ignored for interface compatibility)
            return_similarity: Whether to return similarity scores

        Returns:
            experiences: Retrieved experiences with a 'similarity' field
            similarities: Similarity scores if return_similarity is True
        """
        # Return an empty result if memory is empty
        if len(self.memory['indices']) == 0:
            if return_similarity:
                return [], np.array([])
            else:
                return [], None

        # Determine the available sample size
        actual_k = min(k, len(self.memory['indices']))

        # Sample indices without replacement
        all_indices = list(range(len(self.memory['indices'])))
        selected_indices = random.sample(all_indices, actual_k)

        # Build the experience list
        experiences = []
        similarities = []

        for idx in selected_indices:
            # Compute similarity to the query
            similarity = self._calculate_similarity_to_query(
                vis_feat=vis_feat,
                task_feat=task_feat,
                memory_idx=idx,
                vis_threshold=vis_similarity_threshold,
                task_threshold=task_similarity_threshold
            )

            # Build the experience dictionary
            experience = {
                'obs': self.memory['obs'][idx],
                'rl_action': self.memory['rl_actions'][idx],
                'vlm_action': self.memory['vlm_actions'][idx],
                'reward': self.memory['rewards'][idx],
                'next_obs': self.memory['next_obs'][idx],
                'not_dones': self.memory['not_dones'][idx],
                'task_name': self.memory['task_names'][idx],
                'vis_feat': self.memory['vis_feats'][idx],
                'task_feat': self.memory['task_feats'][idx],
                'index': self.memory['indices'][idx],
                'access_count': self.memory['access_counts'][idx],
                'similarity': similarity  # Use the actual computed similarity
            }

            experiences.append(experience)
            similarities.append(similarity)

            # Update the access count
            self.memory['access_counts'][idx] += 1

        if return_similarity:
            return experiences, np.array(similarities)
        else:
            return experiences, None

    def _calculate_similarity_to_query(
            self,
            vis_feat: Optional[torch.Tensor],
            task_feat: Optional[torch.Tensor],
            memory_idx: int,
            vis_threshold: float,
            task_threshold: float
    ) -> float:
        """
        Compute similarity between the query and a stored feature.
        Follow the scoring logic in retrieve_by_features.
        """
        # Return 0.0 if no query features are given
        if vis_feat is None and task_feat is None:
            return 0.0

        # Get stored features
        memory_vis_feat = torch.tensor(self.memory['vis_feats'][memory_idx])
        memory_task_feat = torch.tensor(self.memory['task_feats'][memory_idx])

        # Compute visual similarity
        vis_similarity = 0.0
        if vis_feat is not None:
            vis_similarity = self._calculate_cosine_similarity(vis_feat, memory_vis_feat)

        # Compute task similarity
        task_similarity = 0.0
        if task_feat is not None:
            task_similarity = self._calculate_cosine_similarity(task_feat, memory_task_feat)

        # Combine scores using the retrieval mode and operator
        return self._combine_similarities(
            vis_similarity=vis_similarity,
            task_similarity=task_similarity,
            vis_feat_provided=vis_feat is not None,
            task_feat_provided=task_feat is not None
        )

    def _calculate_cosine_similarity(
            self,
            query_feat: torch.Tensor,
            memory_feat: torch.Tensor
    ) -> float:
        """Compute cosine similarity between two features."""
        # Convert to NumPy arrays
        if torch.is_tensor(query_feat):
            query_np = query_feat.detach().cpu().numpy()
        else:
            query_np = query_feat

        if torch.is_tensor(memory_feat):
            memory_np = memory_feat.detach().cpu().numpy()
        else:
            memory_np = memory_feat

        # Flatten to one dimension
        query_np = query_np.reshape(-1)
        memory_np = memory_np.reshape(-1)

        # Check for zero vectors
        query_norm = np.linalg.norm(query_np)
        memory_norm = np.linalg.norm(memory_np)

        if query_norm == 0 or memory_norm == 0:
            return 0.0

        # Compute cosine similarity
        similarity = np.dot(query_np, memory_np) / (query_norm * memory_norm)

        # Clamp to [0, 1]
        return float(max(0.0, min(1.0, similarity)))

    def _combine_similarities(
            self,
            vis_similarity: float,
            task_similarity: float,
            vis_feat_provided: bool,
            task_feat_provided: bool
    ) -> float:
        """Combine scores using the retrieval mode and operator."""
        # Only visual features are available
        if vis_feat_provided and not task_feat_provided:
            return vis_similarity

        # Only task features are available
        if task_feat_provided and not vis_feat_provided:
            return task_similarity

        # Combine both features using the retrieval mode and operator
        if self.retrieval_mode == "dual":
            if self.dual_retrieval_operator == "and":
                # AND logic takes the minimum
                return (vis_similarity + task_similarity) / 2.0  # Match _retrieve_with_and_logic (fix 5)

            elif self.dual_retrieval_operator == "or":
                # OR logic takes the maximum
                return max(vis_similarity, task_similarity)
            elif self.dual_retrieval_operator == "weighted":
                # Weighted combination
                return self.vis_weight * vis_similarity + self.task_weight * task_similarity
            else:
                # Average by default
                return (vis_similarity + task_similarity) / 2.0

        elif self.retrieval_mode == "vis_only":
            return vis_similarity

        elif self.retrieval_mode == "task_only":
            return task_similarity

        # Default case
        return (vis_similarity + task_similarity) / 2.0

    def get_all_experiences(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        Get vlm_obs and task_name for every stored experience.

        Returns:
            vlm_obses_list: List of all vlm_obs values
            task_names_list: List of all task_name values
        """
        # Skip missing vlm_obs values in older records
        vlm_obses_list = []
        task_names_list = []

        for i in range(len(self.memory['indices'])):
            vlm_obs = self.memory['vlm_obses'][i]
            if vlm_obs is not None:
                vlm_obses_list.append(vlm_obs)
                task_names_list.append(self.memory['task_names'][i])

        return vlm_obses_list, task_names_list

    def recompute_all_features(self, VLM_agent, cur_task_name: str = None, batch_size: int = 32):
        """
        Recompute visual and task features for all stored experiences.

        Args:
            VLM_agent: VLM agent used to compute features
            cur_task_name: Current task name for update_cached_features
            batch_size: Batch size to limit memory use
        """
        if len(self.memory['indices']) == 0:
            print("记忆为空，无需重新计算")
            return

        print(f"开始重新计算 {len(self.memory['indices'])} 条经验的特征...")

        vlm_obses_list, task_names_list = self.get_all_experiences()

        if len(vlm_obses_list) == 0:
            print("没有可用的vlm_obs数据（可能是旧数据），无法重新计算特征")
            return

        # Recompute features in batches
        new_vis_feats = []
        new_task_feats = []

        for i in range(0, len(vlm_obses_list), batch_size):
            batch_vlm_obs = vlm_obses_list[i:i + batch_size]
            batch_tasks = task_names_list[i:i + batch_size]

            for vlm_obs, task_name in zip(batch_vlm_obs, batch_tasks):
                # Use VLM_agent to recompute features
                vis_feat, task_feat = VLM_agent.update_cached_features(
                    np.array(vlm_obs),
                    task_name if cur_task_name is None else cur_task_name
                )

                # Adjust dimensions
                if vis_feat.dim() == 2 and vis_feat.shape[0] == 1:
                    vis_feat = vis_feat.squeeze(0)
                if task_feat.dim() == 2 and task_feat.shape[0] == 1:
                    task_feat = task_feat.squeeze(0)

                # Convert to NumPy
                vis_feat_np = vis_feat.detach().cpu().numpy() if torch.is_tensor(vis_feat) else np.array(vis_feat)
                task_feat_np = task_feat.detach().cpu().numpy() if torch.is_tensor(task_feat) else np.array(task_feat)

                new_vis_feats.append(vis_feat_np)
                new_task_feats.append(task_feat_np)

        # Update features only for records with vlm_obs
        update_idx = 0
        for i in range(len(self.memory['indices'])):
            if self.memory['vlm_obses'][i] is not None:
                self.memory['vis_feats'][i] = new_vis_feats[update_idx]
                self.memory['task_feats'][i] = new_task_feats[update_idx]
                update_idx += 1

        print(f"特征重新计算完成，更新了 {update_idx} 条经验")

        # Rebuild FAISS indexes
        self._rebuild_faiss_indices()

    def clear_memory(self):
        """
        Reset memory completely.
        """
        for key in self.memory.keys():
            self.memory[key] = []

        self.next_index = 0
        self.vis_feat_dim = None
        self.task_feat_dim = None
        self.index_to_position = {}
        self.vis_faiss_index = None
        self.task_faiss_index = None
        self.is_vis_faiss_trained = False
        self.is_task_faiss_trained = False
        self.concat_faiss_index = None
        self.is_concat_faiss_trained = False
        self.concat_feat_dim = None
        print("记忆已完全清空")

    def partial_clear(self, keep_ratio: float = 0.0, strategy: str = "random"):
        """
        Clear part of memory and retain a fraction of experiences.

        Args:
            keep_ratio: Fraction to retain (0.0 to 1.0)
            strategy: Retention policy: "random", "recent" or "high_access"
        """
        if keep_ratio <= 0:
            self.clear_memory()
            return

        n_total = len(self.memory['indices'])
        n_keep = int(n_total * keep_ratio)

        if n_keep >= n_total:
            return  # No cleanup needed

        # Choose indices to retain
        if strategy == "random":
            keep_positions = np.random.choice(n_total, size=n_keep, replace=False)
        elif strategy == "recent":
            keep_positions = np.arange(n_total - n_keep, n_total)
        elif strategy == "high_access":
            access_counts = np.array(self.memory['access_counts'])
            keep_positions = np.argsort(access_counts)[-n_keep:]
        else:
            keep_positions = np.arange(n_keep)

        keep_positions = sorted(int(p) for p in keep_positions)

        # Keep selected experiences
        for key in self.memory.keys():
            self.memory[key] = [self.memory[key][i] for i in keep_positions]

        # Rebuild indexes
        self._update_index_mapping()
        self._rebuild_faiss_indices()

        print(f"部分清空完成：保留 {n_keep}/{n_total} 条经验 ({keep_ratio * 100:.1f}%)")

    # Alias for the original clear method
    def clear(self):
        """Call clear_memory for backward compatibility."""
        self.clear_memory()

    def clear_task_memory(self, task_name: str):
        """
        Clear one task while retaining experiences from other tasks.

        Args:
            task_name: Name of the task to clear
        """
        if len(self.memory['indices']) == 0:
            print(f"记忆为空，无需清空任务 '{task_name}'")
            return

        # Find positions belonging to other tasks
        keep_positions = [
            i for i, name in enumerate(self.memory['task_names'])
            if name != task_name
        ]

        n_before = len(self.memory['indices'])
        n_remove = n_before - len(keep_positions)

        if n_remove == 0:
            print(f"没有找到任务 '{task_name}' 的记忆，无需清空")
            return

        # Keep experiences from other tasks
        for key in self.memory.keys():
            self.memory[key] = [self.memory[key][i] for i in keep_positions]

        # Rebuild the position map and FAISS indexes
        self._update_index_mapping()
        self._rebuild_faiss_indices()

        print(f"已清空任务 '{task_name}' 的记忆：删除 {n_remove} 条，剩余 {len(self.memory['indices'])} 条")
