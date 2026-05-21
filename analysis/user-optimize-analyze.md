# FuxiNova优化分析（0521 11:17）

这里以论文的逻辑来分析当前做出的所有优化，建议在后面做的时候按以下的分类来大块做ablation，而不是用每个小优化点对比

## 计算层优化

1. GEMM-based conv/deconv
   1. 现在没法ablation了，可以等全都做完再写小bench来对比

## 存储层优化

1. HBM静态分配（Nova/Cpp均已完成）
2. HBM动态预取（未做）
3. 缓存亲和性优化：Flash Attention、FFN分块（Nova未做，Cpp做了一部分）
4. 算子融合（未做完全，做到什么地步看情况）