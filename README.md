# 基于Qwen3的细粒度中文仇恨识别评测

---

任务来源：[CCL25-Eval 任务10：细粒度中文仇恨识别评测](https://tianchi.aliyun.com/competition/entrance/532298)

微调模型：LLaMA-Factory

微调模型：Qwen3-8b

注意：模型微调建议直接使用云服务器租显卡，具体配置可以参见网上教程，服务器推荐[AutoDL算力云 ](https://www.autodl.com/login?url=%2Fhome)。

---

## LLaMA-Factory部署

[详细教程-官推](https://zhuanlan.zhihu.com/p/695287607)

```
git clone https://github.com/hiyouga/LLaMA-Factory.git
python -m venv llama-env
llama-env\Scripts\activate  # Windows
cd LLaMA-Factory
pip install -e “.[torch,metrics]”
llamafactory-cli train -h  # 验证是否成功
```

在项目目录中运行python src/webui.py或者llamafactory-cli webui以启动服务，然后在浏览器中访问相应的端口以访问训练界面。

## 数据集准备

[原本数据集](https://tianchi.aliyun.com/competition/entrance/532298/information)

```
    {
        "id": 396,
        "content": "没爹的黑孩到处扔",
        "output": "没爹的黑孩 | 到处扔 | Racism | hate [END]"
    }
```

将其整理成alpaca数据格式

```
{
    "id": 396,
    "instruction": "\n你将收到一段社交媒体评论，你需要从中抽取得到的一个或者多个仇恨言论四元组。并给出你的思考、分析和推理过程，最终推理出你给出的答案。\n提示：四元组由以下四个字段组成：\n\n评论对象（Target） | 论点（Argument） | 目标群体（Targeted Group） | 是否仇恨（Hateful） [END]\n\n多个四元组使用 [SEP] 分隔。字段之间用 `|` 隔开。输出格式必须严格遵守规范，空格、符号不能省略。\n\n字段说明如下：\n\n1. **评论对象（Target）**：指评论所针对的主体，可以是个人、群体或身份类别，若评论无具体指向对象，请标注为 `NULL`。\n2. **论点（Argument）**：对评论对象的描述、评价或攻击内容，即表达观点的核心语句片段。\n3. **目标群体（Targeted Group）**：是该评论是否涉及以下被攻击或歧视的社会群体（注意：！！！可多标签，多标签用英文逗号分隔）：\n   - Region（地域）\n   - Racism（种族）\n   - Sexism（性别）\n   - LGBTQ\n   - Others（其他特殊身份）\n   - non-hate（若评论内容未针对具体群体，则为 non-hate，仅能与 Hateful=non-hate 联用）\n4. **是否仇恨（Hateful）**：该观点是否构成仇恨言论，仅取两个值：\n   - hate：表达了对某一类社会群体的偏见、贬低、攻击或歧视情绪；\n   - non-hate：不构成仇恨，不包含贬低、歧视内容。\n\n上述的字段说明内容可以有效地帮助你抽取社交媒体评论中仇恨四元组，你的分析、思考以及推理过程都需要借助这些字段说明内容。\n",
    "input": "\n你收到的社交媒体评论是：\n没爹的黑孩到处扔",
    "output": "###我的答案是：\n没爹的黑孩 | 到处扔 | Racism | hate [END]\n\n#### 步骤1: 理解评论内容\n- 评论原文为中文，包含明确贬义表述：\n  - \"没爹的黑孩\"：包含双重攻击要素：\n    - \"黑孩\"：直接指向黑人儿童群体，\"黑\"作为种族标识词，带有歧视色彩。\n    - \"没爹的\"：暗示该群体缺乏家庭结构或道德规范，属于负面刻板印象的强化。\n  - \"到处扔\"：将\"黑孩\"描述为可被随意丢弃的物品，属于去人性化（objectification）的侮辱性表达，暗示其无价值或社会负担。\n\n#### 步骤2: 推理评论对象（Target）\n- 字段说明：Target 需提取评论直接攻击的主体。\n- 分析：评论的主语\"没爹的黑孩\"是核心攻击对象，结合上下文，其指代黑人儿童群体而非具体个人，属于明确的群体性贬称。\n- 推理：Target = \"没爹的黑孩\"。\n\n#### 步骤3: 推理论点（Argument）\n- 字段说明：Argument 需提取对 Target 的核心攻击内容。\n- 分析：\"到处扔\"是对\"没爹的黑孩\"的进一步描述，通过\"扔\"这一动作将其物化，暗示该群体应被社会排斥或抛弃，构成核心贬低性论点。\n- 推理：Argument = \"到处扔\"。\n\n#### 步骤4: 推理目标群体（Targeted Group）\n- 字段说明：需判断涉及的社会群体类别。\n- 分析：\n  - \"黑孩\"中的\"黑\"明确指向种族特征（黑人群体），属于 Racism 类别。\n  - 评论未涉及地域、性别、LGBTQ 或其他特殊身份，因此无需多标签。\n  - 由于评论包含明确种族攻击，Targeted Group 不能为 non-hate。\n- 推理：Targeted Group = \"Racism\"。\n\n#### 步骤5: 推理是否仇恨（Hateful）\n- 字段说明：需判断是否构成仇恨言论。\n- 分析：\n  - 评论通过\"没爹的\"和\"到处扔\"双重贬低黑人群体，传播种族刻板印象（家庭结构缺失、社会价值低下）。\n  - \"扔\"的物化表达属于典型的去人性化策略，符合仇恨言论特征。\n  - 无中性或正面描述，完全符合\"hate\"定义。\n- 推理：Hateful = \"hate\"。\n\n#### 步骤6: 给出最终答案\n没爹的黑孩 | 到处扔 | Racism | hate [END]"
  }
```

自定义数据集使用需要注册

- 复制该数据集到 data目录下
- 自定义数据集的名称为adgen_local
- 指定了数据集具体文件位置
- 定义了原数据集的输入输出和我们所需要的格式之间的映射关系（本次不用，前面已经将数据转化成了规定格式）

## 模型下载

```
pip install modelscope
modelscope download --model qwen/Qwen3-8B
```

## 模型微调

直接使用web页面比较直观一点，当然你可以使用参数命令

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train \
    --stage sft \
    --do_train \
    --model_name_or_path qwen/Qwen3-8B\
    --dataset alpaca_gpt4_zh,identity,adgen_local \
    --dataset_dir ./data \
    --template llama3 \
    --finetuning_type lora \
        --output_dir ./saves/Qwen3-8B/lora/sft \
    --overwrite_cache \
    --overwrite_output_dir \
    --cutoff_len 1024 \
    --preprocessing_num_workers 16 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --lr_scheduler_type cosine \
    --logging_steps 50 \
    --warmup_steps 20 \
    --save_steps 100 \
    --eval_steps 50 \
    --evaluation_strategy steps \
    --load_best_model_at_end \
    --learning_rate 5e-5 \
    --num_train_epochs 5.0 \
    --max_samples 1000 \
    --val_size 0.1 \
    --plot_loss \
    --fp16
```

| 参数名称                    | 参数说明                                                     |
| --------------------------- | ------------------------------------------------------------ |
| stage                       | 当前训练的阶段，枚举值，有“sft”,"pt","rm","ppo"等，代表了训练的不同阶段，这里我们是有监督指令微调，所以是sft |
| do_train                    | 是否是训练模式                                               |
| dataset                     | 使用的数据集列表，所有字段都需要按上文在data_info.json里注册，多个数据集用","分隔 |
| dataset_dir                 | 数据集所在目录，这里是 data，也就是项目自带的data目录        |
| finetuning_type             | 微调训练的类型，枚举值，有"lora","full","freeze"等，这里使用lora |
| output_dir                  | 训练结果保存的位置                                           |
| cutoff_len                  | 训练数据集的长度截断                                         |
| per_device_train_batch_size | 每个设备上的batch size，最小是1，如果GPU 显存够大，可以适当增加 |
| fp16                        | 使用半精度混合精度训练                                       |
| max_samples                 | 每个数据集采样多少数据                                       |
| val_size                    | 随机从数据集中抽取多少比例的数据作为验证集                   |

## 批量测试

数据集进行同样的处理

```text
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train \
    --stage sft \
    --do_predict \
    --model_name_or_path /qwen/Qwen3-8B\
    --adapter_name_or_path ./saves/Qwen3-8B/lora/sft \
    --eval_dataset alpaca_gpt4_zh,identity,adgen_local \
    --dataset_dir ./data \
    --template llama3 \
    --finetuning_type lora \
    --output_dir ./saves/Qwen3-8B/lora/predict \
    --overwrite_cache \
    --overwrite_output_dir \
    --cutoff_len 1024 \
    --preprocessing_num_workers 16 \
    --per_device_eval_batch_size 1 \
    --max_samples 20 \
    --predict_with_generate
```

与训练脚本主要的参数区别如下两个

| 参数名称              | 参数说明                       |
| --------------------- | ------------------------------ |
| do_predict            | 现在是预测模式                 |
| predict_with_generate | 现在用于生成文本               |
| max_samples           | 每个数据集采样多少用于预测对比 |

最后对结果进行格式处理，就可以在比赛测试区进行提交了

模型导出/量化/对话参考[llama3 微调教程之 llama factory 的 安装部署与模型微调过程，模型量化和gguf转换](https://blog.csdn.net/lengyoumo/article/details/138867085?sharetype=blog&shareId=138867085&sharerefer=APP&sharesource=weixin_74249132&sharefrom=link)

---

