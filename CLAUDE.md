# Res-SRDiff 项目规范

## 领域背景
- 本项目是 MRI 超分辨率重建，基于扩散概率模型（Diffusion Probabilistic Model），发表在 PMB 期刊
- 核心架构：扩散模型 + 残差偏移（Residual Shifting）机制
- 技术栈：Python >= 3.12，PyTorch >= 2.5，CUDA，NumPy，SimpleITK

## 实验复现约束（硬性）
- **禁止**修改论文中报告的超参数（学习率、batch size、扩散步数、噪声调度器等），除非用户明确要求
- **禁止**删除或修改预训练权重文件的加载逻辑
- **必须**保留所有数据处理 pipeline 中的归一化/标准化步骤
- **必须**确保随机种子可复现，禁止移除 `torch.manual_seed()` 或等价设定

## 代码规范
- **必须**在修改模型结构后，验证输入输出 shape 一致性
- **禁止**沉默地 catch 异常；所有异常必须输出到日志或 stdout
- **必须**为 GPU 相关代码添加设备兼容性检查（CUDA available / fallback to CPU）
- **禁止**在训练/推理循环中打印 debug 信息到 stdout，用 logging 模块

## 数据集
- 数据路径：`all/train/` 和 `all/test/`
- 数据格式：SimpleITK 读取医学图像，.nii 或 .nii.gz
- **禁止**硬编码本地路径，统一用配置文件或命令行参数传递
