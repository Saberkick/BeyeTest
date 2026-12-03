# BeyeTest

BeyeTest 是一个用于配对图像恢复的研究原型。它从历史图像估计模型参数的先验，每次学习一张新图，用临时更新定位受影响的历史图像，再尝试成对回放。项目自带合成反射数据，也支持接入自己的去反射图像对。

## 快速运行

需要 Python 3.10 或以上版本。默认使用 CPU，合成数据由程序生成。

```bash
python -m pip install -e .
python -m beyetest train --output runs/demo
python -m beyetest compare --output runs/ablation --audit-retrieval
python -m unittest discover -s tests -v
```

`train` 默认运行完整模式 H。`compare` 从同一个历史模型启动 A–H 八种模式，并生成 `comparison.csv`。每次运行请使用一个新的输出目录。可用 `python -m beyetest train --help` 查看训练选项，或用 `--device cuda` 选择可用的 CUDA 环境。

使用训练结果恢复一张图像，输出保持原始图像尺寸。

```bash
python -m beyetest restore --checkpoint runs/demo/checkpoint.pt --input example.png --output runs/demo/restored.png
```

## 接入自己的数据

每个划分下分别放置退化图 `input/` 和对齐的干净图 `target/`。程序按相对路径和文件主名配对。例如 `pairs/new/input/scene/a.jpg` 对应 `pairs/new/target/scene/a.png`。同一对图片的原始尺寸需要一致。请按原始场景划分数据，使同一场景的不同退化版本留在同一划分。

| 目录 | 用途 |
| --- | --- |
| `pairs/old/` | 预训练、估计初始精度和构建历史记忆 |
| `pairs/new/` | 用 GT 对难度打分并逐张学习 |
| `pairs/val/` | 评估每次提案及决定课程阶段 |
| `pairs/test/` | 完成训练后评估新分布 |
| `pairs/old_test/` | 可选，完成训练后评估旧分布的遗忘 |

```bash
python -m beyetest train --data-root pairs --image-size 128 --output runs/real
```

训练和评估会将输入和 GT 缩放到 `--image-size` 指定的正方形尺寸。默认尺寸为 32。可以用 `--pretrained path/to/pretrained.pt` 导入本项目同构网络的权重，直接用本次提供的 `old/` 构造先验和记忆。`checkpoint.pt` 也可用作权重初始化。训练入口按新实验初始化在线状态。

默认报告 PSNR 和 SSIM。可安装额外依赖后用 `--lpips` 加测 AlexNet LPIPS，首次使用会下载基础模型权重。LPIPS 评估时会将短于 64 像素的边缩放到至少 64 像素。

```bash
python -m pip install -e '.[lpips]'
python -m beyetest train --lpips --output runs/perceptual
```

## 完整模式如何更新

1. **历史先验。** 历史模型默认是小型残差 CNN。参数作为对角高斯的均值，以历史图像的广义 Gauss–Newton 对角估计累加精度。像素平均的高斯负对数似然为 $\operatorname{MSE}(f_\theta(x), y)/(2\sigma^2)$。曲率用随机输出探针估计，`--probes` 控制每张图的探针数。
2. **难度调度。** 用初始 MSE 排名划分阶段。训练期间每隔几次尝试重新计算剩余图像的 MSE，在当前区间优先选容易的图。区间耗尽或验证 PSNR 连续停滞时提高难度。末阶段会处理前面阶段略过的图像。受 `--limit-new` 限制时，运行会按尝试的图像数提前结束。
3. **冲突检索。** 先拷贝当前模型做单图 MAP。历史候选来自内容和退化特征近邻，以及少量随机样本。用候选梯度与先验约束下的近似 MAP 位移做内积，按预测损失增量排序。用临时模型实测入选候选的 PSNR 降幅，达到 `--conflict-drop-db` 才记为冲突。
4. **成对协调。** 轮流用新图和一张冲突旧图优化，同一轮及后续轮次共用更新前的先验。每轮复查所有已验证候选，将新受到破坏的候选加入下一轮。回放损失承担记忆保护约束，提交时只累加一次当前新图的曲率。
5. **验收与提交。** 检查新图增益、独立验证集、固定历史探针集和候选旧图。先尝试完整提案，未通过时依次尝试将参数位移减半。通过后，用实际提交的权重重估新图曲率并更新记忆。任何试探都未通过时跳过该图。令 $G_t$ 为这张新图的曲率，则提交后精度为 $\Lambda_t=\rho\Lambda_{t-1}+G_t$。MAP 的先验惩罚使用 $\alpha\rho\Lambda_{t-1}$，`--retention` 和 `--alpha` 分别对应 $\rho$ 和 $\alpha$。

## 消融与输出

| 模式 | 训练顺序 | 参数先验 | 冲突回放 | 验收与缩步 |
| --- | --- | --- | --- | --- |
| A 普通批量微调 | 随机批量 | — | — | — |
| B 单图微调 | 随机 | — | — | — |
| C 课程学习 | 初始易到难 | — | — | — |
| D 单图 MAP | 随机 | ✓ | — | — |
| E 贝叶斯课程 | 初始易到难 | ✓ | — | — |
| F 冲突回放 | 随机 | — | ✓ | — |
| G 冲突感知 MAP | 随机 | ✓ | ✓ | — |
| H 完整方案 | 动态难度 | ✓ | ✓ | ✓ |

`--no-guard` 可单独关闭 H 的验收，`--replay random` 和 `--order hard` 可测试随机回放和从难到易。模式 F 用普通损失梯度方向精排，模式 G、H 用先验感知方向。各模式默认尝试相同数量的新图，回放及筛选产生不同计算开销。对照时可用 `--map-steps`、`--replay-rounds` 控制预算，并参照报告中的优化步数、参与梯度计算的图像数、筛选梯度数和曲率探针数。

| 文件 | 内容 |
| --- | --- |
| `pretrained.pt` | 共享的初始模型及适用的初始精度向量 |
| `checkpoint.pt` | 最终模型、精度向量、已接纳图像和当前记忆的 ID |
| `events.jsonl` | 每次提案的阶段、增益、回放轮数、验收结果和提交比例 |
| `conflicts.csv` | 从新图到旧候选图的有向记录，包含预测影响、单图更新后、协调后和实际提交后的 PSNR |
| `summary.json` | 各划分的 PSNR、SSIM 和变化量，以及遗忘比例、检索指标和实际计算量 |
| `comparison.csv` | `compare` 跨模式结果表 |

`--audit-retrieval` 额外在整个记忆库验证临时更新，以测量检索召回率。冲突解决率的分母为已接纳更新中确认的冲突数，分子为提交后降幅低于冲突阈值的数量，包含缩步的效果。合成数据用于验证实现，真实数据上的效果和计算成本需要配对实验评估。
