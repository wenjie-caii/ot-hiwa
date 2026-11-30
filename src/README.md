# 核心代码

- [hiwa/](hiwa/): 原始层级 OT 参考实现。
- [cc_hiwa/](cc_hiwa/): Soft-GCOT、ROCA、代表点及其他探索扩展。
- [representation/](representation/): 表征学习与任务相关传输。
- [datasets/](datasets/): 数据加载接口。

不在数据集实验脚本之间复制公共实现；任何算法迁移先进行等价性测试。当前保留原代码路径和模块名称。
