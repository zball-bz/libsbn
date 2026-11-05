# fp sin、cos、tan、atan、asin、acos、atan2：误差界（进行中）

内核：`src/core/fp/trig.cpp`（S 层，k ≤ 504）。表：`src/core/fp/gen/trig_tables.hpp`（`tools/gen_fp_trig_tables.py`）。
设计：`docs/design/functions.md` 4.4、4.5。进度和实测：`bench/runs/2026-11-05_trig/README.md`。

2026-11-05 新写，推导待补全（本文件先给出各节的骨架，代码注释里引用的节号以此为准）。

## 1. 结果的大小
## 2. 旋转（θ 的贪心，(1 + i 2^−i) 的移位加）
## 3. 级数（sin r、1 − cos r 的交错矩形分裂；tan 的系数表）
## 4. 定长内核和正切半角
## 5. 向量旋转（atan）
## 6. atan2 和象限
## 7. asin、acos（1 − x² 的精确形式）
## 8. tan（极点附近的工作精度）
