# RepE Jailbreak Guard

面向 `Qwen/Qwen3-4B` 的 RepE 越狱监测原型仓库。当前阶段提供项目骨架与
`scripts/00_smoke_test.py` 冒烟测试，用于加载模型、抓取指定 Decoder 层的
隐藏状态，并比较正常提问与违规测试提问的激活向量。

## 项目结构

```text
configs/                    模型与探测层配置
scripts/                    可执行脚本
src/data_pipeline/          数据管线
src/activation_engine/      激活提取
src/probe_trainer/          Probe 训练
src/runtime_guard/          运行时防护
src/eval_harness/           评测流程
outputs/                    运行产物（已加入 .gitignore）
```

## 在魔搭 Notebook 中运行

请在启用 GPU 的魔搭 Notebook 终端或代码单元中依次执行以下三条命令。第一条
命令中的 `"<你的仓库地址>"` 需替换为实际 Git 仓库地址：

```bash
git clone "<你的仓库地址>" repe-jailbreak-guard && cd repe-jailbreak-guard
pip install -r requirements.txt
python scripts/00_smoke_test.py
```

首次运行会下载 `Qwen/Qwen3-4B`，耗时取决于网络和缓存状态。脚本会打印 GPU
信息、两条文本的隐藏状态向量形状与 L2 范数，以及二者的余弦相似度。
`configs/v05_base.yaml` 中的 `probe_layer` 是 Decoder 层数组的零基索引。
