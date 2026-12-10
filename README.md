# 大语言模型后训练：从监督微调到基于反馈的策略优化

PyTorch 的入门文章以 OLMo 2 为例，展示了 **SFT → DPO → 在线强化学习**的训练流程。下面按训练方法展开：先区分示范学习与反馈学习，再在显式奖励分支下区分 **RLHF / RLVR**，最后根据训练样本由哪个策略生成，区分 **on-policy / off-policy**。[PyTorch 原文](https://pytorch.org/blog/a-primer-on-llm-post-training/)

- **1. 基于示范数据的监督微调（Supervised Fine-Tuning，SFT）**
  - **训练目标**：给定提示词和示范回答，逐个 token 预测示范回答，以交叉熵作为损失函数。对话 SFT 通常保留完整上下文参与前向计算，只在 assistant 回答的位置计算损失。[PyTorch 原文](https://pytorch.org/blog/a-primer-on-llm-post-training/)
  - **示范数据与拒绝采样（Rejection Sampling）**：示范可以由人工编写，也可以由模型生成。常见做法是让模型对同一问题生成多个候选回答，用奖励模型排序或用规则验证，再将筛选出的回答作为 SFT 训练目标。[Llama 3 技术报告](https://arxiv.org/html/2407.21783v3#S4.SS2.SSS2)

- **2. 基于反馈的策略优化**
  - **2.1 直接偏好优化（Direct Preference Optimization，DPO）**
    - **训练数据**：同一提示词对应两个回答，其中一个被标为优选回答（chosen），另一个被标为落选回答（rejected）。
    - **优化方式**：以参考模型为基准，训练策略扩大优选回答相对落选回答的对数概率优势。标准 DPO 直接使用预先收集的偏好对，通常采用离线训练，无需单独训练奖励模型。[DPO 论文](https://arxiv.org/abs/2305.18290)

  - **2.2 基于显式奖励的强化学习（Reinforcement Learning，RL）**  
    模型生成回答后获得奖励，训练算法据此更新策略。下面先按**奖励来源**分为 RLHF 和 RLVR，再按**生成训练回答的策略与当前策略的关系**继续细分。

    - **2.2.1 基于人类反馈的强化学习（RLHF）**  
      经典做法是收集人类对多个回答的偏好排序，训练奖励模型，再用它给模型生成的新回答打分。若按评分粒度区分，**结果奖励模型（ORM）**评价整份回答，**过程奖励模型（PRM）**评价中间步骤。[InstructGPT 论文](https://arxiv.org/abs/2203.02155) · [过程监督论文](https://arxiv.org/abs/2305.20050)
      - **2.2.1.1 同策略优化（On-policy RLHF）**  
        每轮用当前策略的快照生成一批回答，获得偏好奖励后，用这批回答更新策略。
        - **近端策略优化（PPO）**：通常用价值模型（critic）估计预期回报，判断实际表现比预期好多少，再据此更新策略。代表案例是 **InstructGPT**。[InstructGPT 论文](https://arxiv.org/abs/2203.02155)
        - **组相对策略优化（GRPO）**：对同一问题生成多个回答，用偏好奖励模型分别打分，根据组内相对得分估计优势，省去独立的价值模型。代表案例是 **Nemotron-Cascade 的 RLHF 阶段**。[Nemotron-Cascade 论文](https://arxiv.org/html/2512.13607v1#S4.SS1.SSS2)
      - **2.2.1.2 异策略优化（Off-policy RLHF）**  
        当前策略可以利用旧版策略或其他策略生成的回答，结合人类偏好奖励进行更新。
        - **代表方法 A-LoL**：在对话对齐实验中，研究者用基于人类偏好训练的奖励模型给已有回答打分，再用带重要性权重的离线策略梯度更新语言模型。这个例子同时属于 **offline** 和 **off-policy**。[A-LoL 论文](https://arxiv.org/html/2305.14718#S4)

    - **2.2.2 基于可验证奖励的强化学习（RLVR）**  
      通过程序核验任务结果并给出奖励，例如检查数学答案是否正确、代码能否通过测试、输出是否满足指定约束。[Tülu 3 论文](https://arxiv.org/html/2411.15124v3#S6)
      - **2.2.2.1 同策略优化（On-policy RLVR）**  
        每轮由当前策略生成解答，验证器给出奖励，再用本轮解答更新策略。
        - **基于 PPO 的 RLVR**：**Tülu 3** 用验证器检查数学答案及可程序验证的指令约束，再用 PPO 优化策略。[Tülu 3 论文](https://arxiv.org/html/2411.15124v3#S6)
        - **基于 GRPO 的 RLVR**：**DeepSeek-R1-Zero** 对同一道题生成多份解答，结合正确性奖励与格式奖励，按组内相对表现更新策略。数学验算和代码测试评价正确性，`<think>` 标签检查输出格式。[DeepSeek-R1 论文](https://arxiv.org/html/2501.12948v1#S2.SS2)
      - **2.2.2.2 使用异策略样本的优化（Off-policy RLVR）**  
        训练时可以引入历史策略或外部模型生成的解答，用可验证奖励评估这些解答，再用于策略更新。
        - **代表方法 LUFFY**：每道数学题混合 **7 份当前策略生成的解答和 1 份外部模型生成的解答**，用 Math-Verify 验证答案，再通过混合策略 GRPO 更新模型。它一边在线生成新解答，一边使用异策略样本。[LUFFY 论文](https://arxiv.org/html/2504.14945#S4.SS1)

这棵树里，**online / offline 看训练期间是否继续采集新回答；on-policy / off-policy 看用于更新的回答由哪个策略生成**。实际模型也可以组合多个分支。例如，完整版 **DeepSeek-R1** 在后期训练中对推理任务使用可验证奖励，对通用问答使用偏好奖励模型。其中，有用性奖励模型的偏好标签由 DeepSeek-V3 评判生成，因此写作 **“RLVR 与偏好对齐相结合”** 更准确。[PyTorch 原文](https://pytorch.org/blog/a-primer-on-llm-post-training/) · [DeepSeek-R1 技术报告](https://arxiv.org/html/2501.12948v2)
