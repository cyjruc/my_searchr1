# 通用的 RL 训练入口，PPO 和 GRPO 都通过它启动
# 不与ray_trainer合并，因为ray_trainer也被其他主程序使用

# PPO 训练的主入口，整体流程一样：
# 初始化 Ray 集群 -> 加载模型和 tokenizer -> 配置 Actor/Critic/RefPolicy Worker -> 定义奖励函数 -> 启动 RayPPOTrainer 训练。

# main_ppo.py增强版
# 把原来的format_reward拆分为四个维度奖励：
# structure_format_score、final_format_score、retrieval_score、format_score
from verl import DataProto
import torch
from verl.utils.reward_score import qa_em, qa_em_format
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import re
import numpy as np

def _select_rm_score_fn(data_source):
    """根据数据源选择对应的奖励评分函数"""
    if data_source in ['nq', 'triviaqa', 'popqa', 'web_questions', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle', 'strategyqa']:
        return qa_em_format.compute_score_em
    else:
        raise NotImplementedError


class RewardManager():
    """奖励管理器，负责计算模型响应的奖励分数，支持格式奖励"""

    def __init__(self, tokenizer, num_examine, structure_format_score=0., final_format_score=0., retrieval_score=0., format_score=0.) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # 打印到控制台的已解码响应批次数量
        self.format_score = format_score
        self.structure_format_score = structure_format_score
        self.final_format_score = final_format_score
        self.retrieval_score = retrieval_score

    def __call__(self, data: DataProto):
        """计算奖励分数，后续会根据可用数据集逐步扩展"""

        # 如果数据中已有rm_scores则直接返回，否则通过奖励函数计算
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        # all_scores = []

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # 单条数据样本

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            # 提取有效prompt部分（去除padding）
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            # 提取有效response部分（去除padding）
            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # 将prompt和response拼接并解码为文本
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            # 获取真实答案
            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # 根据数据源选择对应的奖励评分函数
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source)

            # 计算评分（含结构格式、最终格式、检索等多维奖励）
            score = compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth,
                                     structure_format_score=self.structure_format_score,
                                     final_format_score=self.final_format_score,
                                     retrieval_score=self.retrieval_score,
                                     format_score=self.format_score)

            reward_tensor[i, valid_response_length - 1] = score
            # all_scores.append(score)

            # 控制每个数据源的打印次数，避免输出过多
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    """主函数入口，初始化Ray集群并启动训练任务"""
    if not ray.is_initialized():
        # 本地Ray集群初始化，设置tokenizer并行和NCCL调试级别
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}})

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    """远程执行的主训练任务"""
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # 打印完整配置信息
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True会解析符号引用
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # 从HDFS下载模型检查点到本地
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # 加载分词器
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # 根据策略选择对应的Worker类
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    # 配置角色到Worker的映射关系
    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    # 配置GPU资源池，所有角色共享全局资源池
    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # 是否额外启用奖励模型：
    # - 基于模型的RM：调用奖励模型
    # - 代码相关prompt：发送到沙箱执行测试用例
    # - 最终将所有奖励合并，奖励类型由数据标签决定
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # 训练时的总奖励函数（不打印样本），传入格式奖励相关参数
    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0,
                              structure_format_score=config.reward_model.structure_format_score,
                              final_format_score=config.reward_model.final_format_score,
                              retrieval_score=config.reward_model.retrieval_score)

    # 验证时始终使用基于函数的RM，打印1个批次样本用于检查
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1)

    # 初始化资源池管理器和PPO训练器，启动训练
    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
