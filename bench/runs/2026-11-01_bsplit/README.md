# 二进制分裂：GCD factorization 的估算（2026-11-01）

设计和结论在 `docs/design/bsplit-gcd.md`（第 4 节是这里的结果）。

`gcdsim.py N L0 TH DC [PMAX]`：Chudnovsky 的二进制分裂，只算位数（逐结点的分解表、约去左分子和右分母的公因子），
比较约分前后的乘积成本代理，精确树和上层截断的树各一遍。纯 Python，不做大数运算；N = 262144 约十分钟。参数见脚本
开头。文档里的表是这些命令的输出：

    python3 -B gcdsim.py 16384 0 0 1
    python3 -B gcdsim.py 65536 0 0 1        # 也是每层约掉比例的那一行
    python3 -B gcdsim.py 65536 0 0 2;  python3 -B gcdsim.py 65536 0 0 3
    python3 -B gcdsim.py 65536 0 0.2 2;  python3 -B gcdsim.py 65536 4 0 2
    python3 -B gcdsim.py 65536 0 0 1 627;  ... 5400;  ... 64
    python3 -B gcdsim.py 262144 0 0 1;  python3 -B gcdsim.py 262144 0 0 1 13600
