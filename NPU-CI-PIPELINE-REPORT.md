# SGLang NPU CI 流水线分析与复刻指南

> 分析对象：`nightly-test-npu.yml`、`pr-test-npu.yml` 及其依赖的复用模板、注册库、执行器。
> 目标：让其它项目能按同样的设计，搭一套「声明式用例注册 + 分阶段调度 + 结果落盘」的硬件测试流水线。

---

## 0. 结论先行

这套 CI 的核心设计只有一句话：**测试文件用一行声明把自己登记进「套件名」，workflow 里的 job 名就等于套件名，中间由一个 Python 执行器负责发现、校验、过滤、分区、执行、汇总。**

四条链路各司其职：

| 层 | 载体 | 职责 |
|----|------|------|
| 注册层 | 每个测试文件顶部的 `register_npu_ci(...)` | 声明「本文件归哪个套件、预计耗时、是否 nightly、是否禁用」 |
| 调度层 | `test/run_suite.py` | AST 扫描全部注册、白名单校验、按 `--suite/--hw/--nightly` 过滤、LPT 分区、逐文件执行 |
| 编排层 | `pr-test-npu.yml` / `nightly-test-npu.yml` + 两个复用模板 | 决定跑哪些套件、在哪种机器/镜像/并发度上跑、前置门控 |
| 呈现层 | 退出码 + Step Summary + 落盘日志/指标 + artifacts | 把结果反馈到 GitHub UI 与共享盘 |

---

## 1. 两条流水线总览

| 维度 | `nightly-test-npu.yml` | `pr-test-npu.yml` |
|------|------------------------|-------------------|
| 定位 | 每日全量回归（功能/性能/精度/多节点） | PR 增量门禁 |
| 定时 | `cron: '0 16 * * *'`（UTC 16:00 = 北京 0:00）[L3-L4](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L3-L4) | `cron: '0 12 * * *'`（UTC 12:00，跑全量）[L4-L5](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L4-L5) |
| PR 触发 | 仅当 PR 改了本工作流文件时自检 [L5-L9](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L5-L9) | 目标分支 `main` / `npu/**` / `npu-*` 的任意 PR [L6-L10](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L6-L10) |
| 手动触发 | `workflow_dispatch`：`ref` / `job_filter` / `image_a3` / `image_a5` / `skip_install_flag` | `workflow_dispatch`：仅 `coverage_mode` |
| 被复用 | `workflow_call`（供上层流水线调用） | `workflow_call`：`ref` / `run_all_tests` / `coverage_mode`，被 `coverage-collection-npu.yml` 调用 |
| 机器池 | 自建 a3 2/4/8/16 卡 + 800T 性能机 + `linux-amd64-cpu-4` 作为多节点控制面 | a3 2/4/8/16 卡 + 800T + `ubuntu-latest`（CPU 单测） |
| 用例集合 | `nightly-*` / `nightly-perf-*` / `nightly-acc-*` 套件 + 多节点 matrix | `base-a/base-b/base-c` 套件 + diffusion + 多模态 |
| 失败策略 | `--continue-on-error`，一次跑完收集全部失败 | 默认 fail-fast（首个文件失败即停），并叠加跨 job 的 fast-fail 健康检查 |
| 汇总 | `check-all-jobs` 生成结果表并作为最终门禁 | `pr-test-npu-finish` 用 `jq` 汇总所有 `needs` 结论 |
| 镜像 | CANN 9.2.0 a3/a5（`20261022-cann9.2.0-*`），集中在 `set-image-config` 决定 | CANN 9.1.0-a3（`cann:9.1.0-a3-ubuntu22.04-py3.12`）[L107-L117](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L107-L117) |

`nightly-test-npu.yml` 的 `job_filter` 虽然定义并作为 output 传递，但当前没有任何 job 用它做 `if` 门控（所有 job 都是 `if: ${{ !cancelled() }}`）。复刻时可以把它真正接上，用来做「只重跑某个套件」的能力。

---

## 2. 用例是怎么注册到流水线执行的（问题 1）

### 2.1 三层模型

```
测试文件 test/registered/npu/xxx/test_foo.py
  │  register_npu_ci(est_time=400, suite="base-b-test-1-npu-a3")          ← 第 1 层：声明
  │  register_npu_ci(est_time=400, suite="nightly-1-npu-a3", nightly=True) ← 同一文件可多重注册
  ▼
test/run_suite.py --hw npu --suite base-b-test-1-npu-a3 [--nightly] [--auto-partition-*] [--only-file-list]
  │  ① glob test/registered/**/*.py ② AST 解析注册 ③ 套件白名单校验
  │  ④ 按 hw/suite/nightly/disabled 过滤 ⑤ LPT 分区 ⑥ 逐文件 subprocess 执行
  ▼
workflow job: self_name: base-b-test-1-npu-a3
  └─ 通过 _npu-pr-test-stage.yml → python3 run_suite.py --hw npu --suite ${self_name}
```

**关键约定：job 的 `self_name` / `test_suite` 输入必须与测试文件里注册的 suite 字符串完全一致。** 这就是「注册即调度」的挂钩点，改套件名必须同时改两处。

### 2.2 注册 API

`register_npu_ci` 是一个**运行时 no-op 的标记函数**，真正的解析发生在 `run_suite.py` 的 AST 遍历里，而不是 import 执行 [ci_register.py#L105-L115](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L105-L115)。

参数形状 [ci_register.py#L28-L31](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L28-L31)：

```python
# 位置参数（按序）：est_time, suite, nightly, disabled
# 仅关键字参数：stage, runner_config
register_npu_ci(est_time=400, suite="base-b-test-1-npu-a3")
register_npu_ci(est_time=4800, suite="full-acc-4-npu-a3", nightly=True)
register_npu_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")  # CUDA 新风格
```

约束（全部在 AST 层硬校验，失败即报错而不是静默跳过）：

| 约束 | 说明 |
|------|------|
| 必须是**字面量常量** | `est_time` 必须是数字字面量，suite/stage 必须是字符串字面量；变量或表达式直接报错 [ci_register.py#L203-L206](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L203-L206) |
| `(stage, runner_config)` 与 `suite` 互斥 | 只能二选一，其它组合报错 [ci_register.py#L246-L261](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L246-L261) |
| 不支持 `*args` / `**kwargs` / 重复参数 | 直接抛 `ValueError` |
| 同一文件可多次调用 | 实现「PR 套件 + nightly 套件」双注册，例如 [test_npu_sampling_backend.py#L17-L18](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/registered/npu/basic_function/backends/test_npu_sampling_backend.py#L17-L18) |
| 必须有可执行入口 | 有启用注册的文件必须含 `if __name__ == "__main__":` 且块内有调用，否则报错（否则 `python3 file.py -f` 会静默退出却显示绿色）[ci_register.py#L411-L437](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L411-L437) |

执行器调用测试文件的方式是 **`python3 <abs_path> -f`**，即「一个文件一个独立进程」，进程退出码就是该文件的判定结果 [ci_utils.py#L302-L332](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_utils.py#L302-L332)。

### 2.3 套件白名单校验

`run_suite.py` 内置三张表，NPU 的两张关键表：

- PR/每次提交套件 [run_suite.py#L111-L122](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/run_suite.py#L111-L122)：
  `base-a-test-npu`、`base-b-test-{1,2,4,8,16}-npu-a3`、`base-c-test-acc-{2,16}-npu-a3`、`base-c-test-perf-{2,16}-npu-a3`
- nightly 套件 [run_suite.py#L182-L210](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/run_suite.py#L182-L210)：
  `nightly-{1,2,4,8,16}-npu-a3`、`nightly-acc-*`、`nightly-perf-*`、`full-*`

`validate_all_suites` 会在执行前把「注册在这个 backend 不存在的套件」直接判死 [run_suite.py#L264-L277](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/run_suite.py#L264-L277)。这一步的价值：**防止拼错套件名导致用例永远不被任何 job 执行，还显示全绿**。

### 2.4 过滤逻辑

```python
ci_tests = [t for t in all_tests
            if t.backend == hw and t.effective_suite in suite_set and t.nightly == nightly]
enabled = [t for t in ci_tests if t.disabled is None]   # disabled 的只打印不计入
```
[run_suite.py#L280-L306](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/run_suite.py#L280-L306)

`nightly` 布尔是独立维度：PR job 不带 `--nightly`，只收 `nightly=False` 的注册；nightly job 带 `--nightly`，只收 `nightly=True` 的注册。因此同一份测试可以同时存在两种注册，互不干扰。

### 2.5 est_time 的三个用途

`est_time` 不是装饰，它同时驱动三件不同的事：

1. **单文件超时预算**：`--timeout-from-est-time` 时按 `max(est*1.5, est+1800)` 推导 [ci_utils.py#L205-L211](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_utils.py#L205-L211)
2. **负载均衡分区**：LPT（最长处理时间优先）贪心装箱 [ci_register.py#L372-L408](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py#L372-L408)
3. **运行观察值对照**：日志里打印 `elapsed / estimated`，为后续校准提供依据

### 2.6 并行分区

workflow 传入 `partitions: '{"size":2,"arr":[0,1]}'`，模板用 `fromJson` 展开成 matrix，每个 matrix 实例执行：

```
run_suite.py --hw npu --suite <name> --auto-partition-id <id> --auto-partition-size <size>
```
[_npu-pr-test-stage.yml#L326-L330](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-pr-test-stage.yml#L326-L330)

因为分区在过滤之后、执行之前做，所以「先按覆盖率缩小集合、再均衡切分」两件事可以叠加，各分片天然不重叠。

### 2.7 精度（覆盖率）模式：只跑受影响的用例

这是本套 CI 最有含金量的优化，链路是：

1. PR job `recommend-tests-from-coverage` 下载 OBS 上的 `test_case_map.json`（文件↔代码行覆盖映射）与 `outputs/covstub`
2. `test_selector.py` 根据 PR diff 反查「哪些测试文件会覆盖到被改动的代码」，产出 `recommended_pytest_paths.txt`
3. `bucket_recommended_tests.py` 把推荐列表按套件分桶，输出 `should_run_<suite>` / `only_tests_<suite>` 两组 output
4. 下游 job 用 `if: ... != 'false'` 跳空桶，用 `--only-file-list` 只跑推荐文件；**任一步失败则 output 为空 → 退化为跑全量**

见 [pr-test-npu.yml#L614-L748](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L614-L748)。基线由人工触发的 `coverage-collection-npu.yml` 定期重建。

### 2.8 三条不同的「注册入口」（容易漏看）

| 入口 | 适用 | 注册方式 |
|------|------|----------|
| A. 单节点功能/性能/精度 | 绝大多数用例 | 文件内 `register_npu_ci(...)` |
| B. 多节点 PD 分离/混合 | `test/registered/npu/{performance,accuracy}/**` | **不在文件里注册**，而是直接写进 nightly 的 matrix `test_case:` 字段 [nightly-test-npu.yml#L302-L382](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L302-L382)，由 `nightly-test-npu-e2e-multi-node.yml` 在 k8s 里跑 `run_npu_e2e_test.py` |
| C. Diffusion 多模态生成 | `python/sglang/multimodal_gen/test/**` | 走 **另一个** `run_suite.py`（`--suite 1-npu/2-npu --partition-id --total-partitions`），PR 里手写 job [pr-test-npu.yml#L332-L537](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L332-L537) |

复刻时要明确：**多节点用例若想纳入统一注册体系，需要额外做一层 bridge，否则会散落在 workflow 的 YAML 里。**

---

## 3. 两条流水线怎么触发（问题 2）

### 3.1 nightly 的四种触发

| 触发 | 行为 |
|------|------|
| `schedule` | 每天 UTC 16:00 全量跑。**注意**：fork 仓库也会跟着跑，通常应加 `github.repository == 'sgl-project/sglang'` 守卫 |
| `pull_request` | 只在 PR 修改了 `nightly-test-npu.yml` 本身时触发，用来验证工作流语法/结构，避免坏 YAML 静默躺到第二天 |
| `workflow_dispatch` | 手动指定 `ref`（任意分支/tag/SHA）、镜像、是否跳过安装 |
| `workflow_call` | 被上层流水线（如 release 分支验证）复用，镜像默认为空后由 `set-image-config` 兜底 [L37-L63](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L37-L63) |

所有 job 统一 `needs: [set-image-config]`，由单个 job 集中计算 `ref / image / skip_install_flag / run_start_metadata`，避免 14 个 job 各写一份 `date` 导致跨零点出现不同批次号 [nightly-test-npu.yml#L68-L123](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L68-L123)。

`run_start_metadata = {branch_label, workflow_name, create_time}` 被序列化成单个 JSON 传给每个下游 job，这是日志/指标目录能保持统一命名的关键。

并发组：`nightly-test-npu-${{ inputs.ref || github.ref }}`，`cancel-in-progress` 对 `workflow_call` 关闭（调用方自己管节奏）[L64-L66](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L64-L66)。

### 3.2 PR 的五道闸

`pull_request` 进来后要依次通过：

1. **check-changes / Determine run mode**：`schedule` 或 `run_all_tests=true` → 全量；否则进入过滤模式 [pr-test-npu.yml#L56-L67](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L56-L67)
2. **paths-filter**：只改了文档/无关目录 → `changes_exist=false`，后续 NPU job 全部跳过 [pr-test-npu.yml#L69-L99](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L69-L99)
3. **pr-gate**：draft PR 拦截、必须带 `run-ci` 标签、低权限用户 120 分钟冷却、`CI_PERMISSIONS.json` 可按人下调 [pr-gate.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-gate.yml)
4. **check-pr-test-health**：每个 NPU job 开跑前先查两件事——同名 commit 的 `lint` check 是否失败、本次 run 里是否已有「根因失败」的 job；有则立即失败，避免 20 张卡白等 [\_npu-pr-test-stage.yml#L94-L199](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-pr-test-stage.yml#L94-L199)
5. **覆盖率推荐**：见 2.7

`paths-filter` 有个坑值得抄的时候注意：负向模式 `!path/**` 会和正向模式做 OR，导致过滤器恒为真。仓库里刻意改成单个 extglob `!(multimodal_gen|kernels)` 的写法，见注释 [pr-test-npu.yml#L74-L87](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L74-L87)。

### 3.3 触发关系图

```
schedule(0 16 * * *) ─┐
workflow_dispatch ────┼→ nightly-test-npu.yml ─┬→ _npu-pr-test-stage.yml (×10)
workflow_call ────────┤                       ├→ _npu-single-node-test-stage.yml (×5)
PR 改本文件 ──────────┘                       └→ nightly-test-npu-e2e-multi-node.yml (matrix ×N)
                                                    ↓
                                              check-all-jobs（汇总门禁）

pull_request(main/npu/**) ─┐
schedule(0 12 * * *) ──────┼→ pr-test-npu.yml ─┬→ pr-gate.yml
workflow_dispatch ─────────┤                  ├→ _npu-pr-test-stage.yml (base-b ×5)
workflow_call ◄────────────┘                  ├→ inline jobs (base-a / diffusion / base-c)
   ↑                                          ├→ recommend-tests-from-coverage
coverage-collection-npu.yml (coverage_mode)   └→ setup-covstub (coverage_mode)
                                                    ↓
                                              pr-test-npu-finish（汇总门禁）
```

---

## 4. 自动化框架整体怎么运转（问题 3）

### 4.1 PR 流水线的阶段设计

```
check-changes ──→ pr-gate ──→ base-a-test-npu (ubuntu, CPU 单测，45min)
    │                │
    │                └──→ recommend-tests-from-coverage（continue-on-error，不阻断）
    │
    └──→ base-b-test-{1,2,4,8,16}-npu-a3   （功能，依赖 base-a + 推荐结果）
              │
              ├──→ multimodal-gen-test-{1,4}-npu-a3（并行，失败不级联）
              │
              └──→ base-c-test-acc-{2,16} ──→ base-c-test-perf-{2,16}
                                                    │
                                            pr-test-npu-finish（always()）
```

设计要点：

- **阶梯式升级**：先在免费的 `ubuntu-latest` 上跑纯 CPU 单测（NPU UT 通过 stub 掉 `torch_npu`/`sgl_kernel_npu` 实现），把最便宜的检查放最前面 [pr-test-npu.yml#L120-L172](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml#L120-L172)
- **同 stage 并行、跨 stage 串行**：base-b 全部互不依赖并行跑，base-c 必须等 base-b 全绿才开，避免「功能都挂了还去占 16 卡跑精度」
- **隔离级联**：`multimodal-gen-*` 的失败会被 health-check 显式过滤，不触发后续 perf/accuracy 的 fast-fail [\_npu-pr-test-stage.yml#L180-L194](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-pr-test-stage.yml#L180-L194)
- **每个 job 的 `if` 都写成 `!failure() && !cancelled() && ...` 而不是 `success()`**：因为被 skip 的上游会让 `success()` 变假，导致整条链断掉

### 4.2 nightly 的扇出设计

一次性扇出 17 个 job，彼此无依赖（都只 `needs: set-image-config`）：

- 5 个功能套件（1/2/4/8/16 卡）
- 3 个性能套件（`nightly-perf-{2,4,16}`，800T 机型，`test_timeout_minutes: 180`）
- 2 个精度套件（`nightly-acc-{2,16}`，acc-2 拆 4 分片）
- 2 个多节点 POC（`max-parallel: 1` 串行，避免 k8s 资源争抢；且等所有单节点完成后再跑）[nightly-test-npu.yml#L302-L382](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml#L302-L382)
- `check-all-jobs` 作为唯一门禁：`if: !cancelled()` + 所有 job 都进 `needs`

nightly 还统一传 `is_nightly_pipeline_job: true`，这个开关在模板里同时控制四件事：

1. `run_suite.py` 加 `--nightly --continue-on-error`
2. 打开 `--timeout-from-est-time`
3. 跑 `patch_torch_npu_trace_rule.py`（CANN 9.2 临时规避）
4. 把日志/指标写入带 run 元数据的结构化目录，而不是按日期的 PR 目录

### 4.3 两个复用模板的分工

| 模板 | 用途 | 关键差异 |
|------|------|----------|
| `_npu-pr-test-stage.yml` | 容器内、同一台 a3 机器上跑 `run_suite.py` | 依赖由镜像预装（`npu_ci_install_dependency.sh`）+ `sglang_router`；job 级 `timeout-minutes: 240`；支持 `use_coverage_runner` |
| `_npu-single-node-test-stage.yml` | 单节点 E2E 性能/精度 | 显式 `install_sglang_deps` 开关 + `device_type_for_deps`；多一步 `npu-smi info`；额外的 transformers 版本离线安装；**指标落盘** |

两者共有步骤顺序：

```
checkout(固定 SHA) → [health check] → [npu-smi] → 安装依赖
→ [torch_npu patch] → 设好输出/日志目录 → source CANN set_env
→ run_suite.py ... | tee 日志 → 写 Step Summary → 以子进程退出码退出
```

细节值得抄的点：

- `ref: ${{ inputs.ref || github.sha }}`：整条 run 固定同一个 commit，防止分支在测试期间前进导致不同 job 测不同代码
- `source /usr/local/Ascend/.../set_env.sh` 期间 `set +u`/`set -u` 包裹，否则脚本里的未定义变量会让 `set -euo pipefail` 整体退出 [\_npu-single-node-test-stage.yml#L375-L381](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-single-node-test-stage.yml#L375-L381)
- 日志 tee 用数组拼接，避免空字符串参数让 `tee` 返回 1 反而把成功判成失败 [\_npu-single-node-test-stage.yml#L429-L436](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-single-node-test-stage.yml#L429-L436)
- 执行用 `--enable-retry --max-attempts 1`：保留子进程与 tee 的解耦（避免残留 server 进程阻塞退出），重试交给外层 [\_npu-single-node-test-stage.yml#L456](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-single-node-test-stage.yml#L456)
- 数据准备：ModelScope 缓存 + `HF_ENDPOINT=https://hf-mirror.com` + `SGLANG_USE_MODELSCOPE=true`，把大模型/数据集预置到机器本地

### 4.4 失败处理机制汇总

| 机制 | 位置 | 作用 |
|------|------|------|
| fail-fast（默认） | `run_unittest_files` | 第一个文件失败即停，省机器时间 |
| continue-on-error | nightly 的 `--continue-on-error` | 一次跑完，收集所有失败 |
| 智能重试 | `--enable-retry` + `is_retriable_failure` | 只对「精度/性能断言」类失败重试，代码错误不重试 |
| 单文件超时 | `derive_timeout_per_file` / `--timeout-override` | 防挂死；超时会 kill 整个进程树 |
| job 级超时 | `run_timeout_minutes` / `test_timeout_minutes` | 防某个套件整体失控 |
| 跨 job fast-fail | `check-pr-test-health` | 有根因失败就不再开新卡 |
| 汇总门禁 | `check-all-jobs` / `pr-test-npu-finish` | 防止某个 job 被 skip 后整体误判通过 |

---

## 5. 用例执行结果怎么呈现（问题 4）

### 5.1 判定链

```
测试文件进程退出码
  → run_unittest_files 汇总（0 = 全通过，-1 = 有失败）
    → run_suite.py sys.exit(exit_code)
      → 模板里 `python3 run_suite.py ... | tee log`，捕获 PIPESTATUS 等价物 `test_exit_code`
        → shell `exit ${test_exit_code}`
          → GitHub step 结论
            → job 结论
              → 汇总 job（finish / check-all-jobs）
```

注意模板里刻意用 `cmd 2>&1 | tee ... || test_exit_code=$?`，拿到的是管道里 **Python 的退出码**而不是 tee 的，这保证了「日志写成功能」不会掩盖测试失败。

### 5.2 四层结果呈现

| 层级 | 载体 | 内容 |
|------|------|------|
| 文件级 | 运行日志 | `✓ PASSED` / `✗ FAILED (exit code N)` / `✗ TIMEOUT`，末尾统一 `Test Summary: x/y passed`、`↻ RETRIED` |
| 套件级 | `GITHUB_STEP_SUMMARY` | `## <suite> ✅ pass` 或 `❌ fail`；PR 模式额外把日志里的 `[METRIC] name=value` 解析成 Markdown 表格 [\_npu-single-node-test-stage.yml#L468-L486](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-single-node-test-stage.yml#L468-L486) |
| 流水线级 | 汇总 job | nightly：group/status 表格 + 任一非 success/skipped 则 `exit 1`；PR：`toJson(needs)` 遍历所有 job，failure/cancelled 即失败 |
| 持久化级 | 共享盘 + artifacts | 日志、`metrics.json`、`test_output.log`、覆盖率 HTML、推荐报告 |

### 5.3 落盘路径规范（复刻时建议照搬）

| 类型 | PR | nightly |
|------|----|---------|
| 日志 | `/root/.cache/tests/logs/log/{YYYYMMDD}/{tc_name}/{HOSTNAME}` | `/root/.cache/tests/logs/log/{branch}-{create_time}-{run_id}-{attempt}/{workflow}--{image_tag}/{type}/{tc_name}/{HOSTNAME}` |
| 指标 | — | `/root/.cache/tests/output/{branch}-{create_time}-{run_id}-{attempt}/{workflow}--{image_tag}/{type}/{tc_name}`（`METRICS_DATA_FILE`、`SGLANG_TEST_METRICS_OUTPUT`） |
| 覆盖率 | `/root/.cache/tests/precise-test/{run_id}-attempt-{n}` → 发布到 `.../coverage` | 同左（coverage_mode） |

设计意图：路径里带 `run_id`/`attempt` 避免重跑互相覆盖；带镜像 tag 避免不同 CANN 版本的数据混在一起；带 `create_time` 让跨零点的同一次 run 仍归入同一批次。

`run_unittest_files` 还会在每跑完一个文件时，向 `SGLANG_TEST_METRICS_FILE` 追加一行 JSON（`kind/test_file/status/duration[/error]`），保证进程被 SIGKILL 时已完成的结果不丢 [ci_utils.py#L429-L446](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_utils.py#L429-L446)。

### 5.4 机器可读输出

| 输出 | 格式 | 消费方 |
|------|------|--------|
| `TIMINGS BEGIN/END` 块 | 每行一个 JSON：`{file, passed, elapsed}` | 外部统计/调参（est_time 校准、LPT 校准） |
| `[METRIC] k=v` | stdout 文本 + `SGLANG_TEST_METRICS_OUTPUT.{pid}.jsonl` | Step Summary 表格、`metrics.json`、报表 |
| `test_case_map.json` | 代码行 ↔ 测试文件映射 | 覆盖率推荐 |
| `recommended-tests-report.md` | 分桶结果表 | artifact，人工核对 |

### 5.5 Artifacts

- `diffusion-failures-npu-*-part*`：失败时上传生成的图片/产物，`if: always()` + `if-no-files-found: ignore`，7 天
- `coverage-html-report`：`htmlcov/` + `htmlcov-npu/`，14 天
- `precise-test-outputs` / `precise-test-coverage-data`：基线与原始覆盖率数据
- `recommended-tests-report`

注意：**普通 NPU 功能/性能日志不通过 artifact 上传**，而是写共享盘供内部报表系统读取。复刻到没有共享盘的平台时，需要补一个 `upload-artifact` 兜底。

---

## 6. 给其它项目的复刻指南

### 6.1 目录骨架

```
<repo>/
├── test/
│   ├── run_suite.py                          # 调度器（发现/校验/过滤/分区/执行）
│   └── registered/<hw>/**/test_*.py          # 用例：文件顶部一行注册
├── python/<pkg>/test/ci/
│   ├── ci_register.py                        # 注册 API + AST 解析 + LPT
│   └── ci_utils.py                            # 执行器：超时/重试/汇总/TIMINGS
└── .github/
    ├── actions/check-pr-test-health/         # 跨 job fast-fail
    └── workflows/
        ├── pr-test-<hw>.yml                  # 入口：门控 + 分阶段编排
        ├── nightly-test-<hw>.yml             # 入口：定时扇出
        ├── _<hw>-pr-test-stage.yml           # 复用模板：单套件执行
        ├── _<hw>-single-node-test-stage.yml  # 复用模板：E2E 性能/精度
        ├── pr-gate.yml                       # 标签/权限/冷却门控
        └── coverage-collection-<hw>.yml      # 覆盖率基线重建
```

### 6.2 落地顺序（建议 6 步）

1. **先写执行器**：`ci_register.py`（AST 解析 + 白名单）+ `ci_utils.py`（子进程执行 + 超时 + 汇总）。这是唯一有真正逻辑的部分。
2. **定义套件命名法**：`{stage}-test-{N}-<hw>-<device>`。硬性要求：**套件名 = workflow job 名**。
3. **接一个最小套件**：先在宿主机（不是加速卡）上跑纯单测，验证注册/过滤/退出码全链路。
4. **抽复用模板**：把「checkout → 环境准备 → 执行 → 写摘要 → 退出」固化成一个 `workflow_call` 模板，主流水线只写 `with:` 参数。
5. **加门控**：`pr-gate`（标签/权限/冷却）+ `check-pr-test-health`（lint 前置 + 根因 fast-fail）+ `paths-filter`（无关改动直接跳过）。
6. **最后加 nightly 与结果沉淀**：定时扇出、结构化日志/指标落盘、汇总门禁。

### 6.3 关键设计取舍

| 决策 | 为什么这么做 | 反面做法的问题 |
|------|--------------|----------------|
| 注册靠 AST 解析而非 import | 不需要导入被测框架/依赖，解析快且安全，可在无 GPU 机器上枚举 | import 方式在没装 torch_npu 的环境直接崩 |
| `register_*` 运行时 no-op | 测试文件仍可独立 `python3 file.py` 本地跑 | 需要额外 bootstrap |
| 套件名 = job 名 | 零配置映射，一眼看出谁跑谁 | 维护一张额外映射表，容易漂移 |
| 白名单校验 | 拼错套件名 = 永远不跑却全绿，是最隐蔽的 CI 陷阱 | 无人发现用例长期空转 |
| est_time 字面量 | 静态可解析，用于 LPT 与超时预算 | 动态计算无法在调度前得到 |
| 分阶段串行 | 用最便宜的检查挡最贵的机器 | 全并行会导致 20 张卡陪跑一个 lint 错误 |
| `!failure() && !cancelled()` | skip 会污染 `success()` | 链路被 skip 静默截断 |
| continue-on-error 只用于推荐/报告类 job | 这类 job 失败不能阻断测试 | 真正的测试 job 继续放水会失去门禁意义 |

### 6.4 复刻时容易踩的坑

1. **fork 里的 schedule 会跟着跑**：定时任务加 `github.repository == '<upstream>'` 守卫，否则个人 fork 天天占机器。
2. **`paths-filter` 的负向模式**：`!a/**` 与正向模式是 OR 关系，必须写成单个 extglob。
3. **`tee` 空参数**：`tee "" file` 会返回 1，把通过变成失败；用数组拼接条件参数。
4. **`set -u` 与厂商 `set_env.sh`**：`source` 前后临时关掉 nounset。
5. **`success()` 被 skip 污染**：汇总/下游一律用 `!failure() && !cancelled()`。
6. **子进程泄漏**：`| tee` 时残留 server 进程会阻塞管道 EOF；`--enable-retry --max-attempts 1` 让执行器自己接管输出捕获。
7. **重跑覆盖数据**：日志/指标路径必须含 `run_id` 与 `run_attempt`。
8. **跨零点批次不一致**：run 起始时间只在入口 job 计算一次，通过 JSON 传给所有子 job。
9. **覆盖率推荐不能阻断**：推荐 job 全程 step 级 `continue-on-error`，失败时 output 为空并退化为全量。
10. **清理步骤要 `if: always()`**：多节点 k8s job 必须无条件删 pod/删源码目录，否则下次直接撞资源。
11. **测试文件必须真有 `__main__` 入口**：否则进程立刻 0 退出，CI 显示通过但没跑任何用例（执行器已加校验）。

### 6.5 最小可抄片段

注册（测试文件顶部）：

```python
from pkg.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=400, suite="base-b-test-1-npu-a3")
register_npu_ci(est_time=400, suite="nightly-1-npu-a3", nightly=True)

class TestXxx(CustomTestCase):
    ...

if __name__ == "__main__":
    unittest.main()
```

主流水线中的一个套件（调用复用模板）：

```yaml
  base-b-test-1-npu-a3:
    needs: [check-changes, pr-gate, set-image-config, base-a-test-npu]
    if: ${{ !failure() && !cancelled() && needs.check-changes.outputs.main_package == 'true' }}
    uses: ./.github/workflows/_npu-pr-test-stage.yml
    with:
      self_name: base-b-test-1-npu-a3          # 必须等于 suite 名
      runner_config: linux-aarch64-a3-2-
      image: ${{ needs.set-image-config.outputs.CANN_image_a3 }}
      run_timeout_minutes: '60'
      timeout_per_file: '3600'
      partitions: '{"size":1,"arr":[0]}'
    secrets: inherit
```

复用模板里的执行步骤（骨架）：

```yaml
      - name: Run test
        timeout-minutes: ${{ fromJson(inputs.run_timeout_minutes) }}
        shell: bash
        run: |
          set -euo pipefail
          cd test
          NIGHTLY_FLAG=""
          [ "${{ inputs.is_nightly_pipeline_job }}" = "true" ] && NIGHTLY_FLAG="--nightly --continue-on-error"
          PARTITION_ARGS=""
          [ "${{ fromJson(inputs.partitions).size }}" -gt 1 ] && \
            PARTITION_ARGS="--auto-partition-id ${{ matrix.partition }} --auto-partition-size ${{ fromJson(inputs.partitions).size }}"
          python3 run_suite.py --hw npu --suite ${{ inputs.self_name }} \
            $PARTITION_ARGS $NIGHTLY_FLAG --timeout-per-file 7200 2>&1 | tee /tmp/test.log
```

汇总门禁（nightly 风格，最直观）：

```yaml
  check-all-jobs:
    if: ${{ !cancelled() }}
    needs: [suite-a, suite-b, ...]
    runs-on: ubuntu-latest
    steps:
      - run: |
          echo "| Group | Status |" >> $GITHUB_STEP_SUMMARY
          echo "|-------|--------|" >> $GITHUB_STEP_SUMMARY
          FAIL=0
          for e in "suite-a:${{ needs.suite-a.result }}" "suite-b:${{ needs.suite-b.result }}"; do
            s="${e%%:*}"; r="${e##*:}"
            echo "| $s | $r |" >> $GITHUB_STEP_SUMMARY
            [ "$r" = "success" ] || [ "$r" = "skipped" ] || FAIL=1
          done
          exit $FAIL
```

---

## 7. 关键文件索引

| 作用 | 文件 |
|------|------|
| nightly 入口 | [nightly-test-npu.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu.yml) |
| PR 入口 | [pr-test-npu.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-test-npu.yml) |
| 单套件复用模板 | [\_npu-pr-test-stage.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-pr-test-stage.yml) |
| E2E 单节点模板 | [\_npu-single-node-test-stage.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/_npu-single-node-test-stage.yml) |
| 多节点模板 | [nightly-test-npu-e2e-multi-node.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/nightly-test-npu-e2e-multi-node.yml) |
| PR 门控 | [pr-gate.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/pr-gate.yml) |
| 覆盖率基线 | [coverage-collection-npu.yml](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/.github/workflows/coverage-collection-npu.yml) |
| 注册 API / AST 解析 / LPT | [ci_register.py](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_register.py) |
| 执行器 / 超时 / 重试 / 汇总 | [ci_utils.py](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/python/sglang/test/ci/ci_utils.py) |
| 套件白名单与 CLI | [run_suite.py](https://github.com/pllimax/sglang/blob/d679932852b91730a17979eba951e69a3a211cbf/test/run_suite.py) |
| 用例目录 | [test/registered/npu/](https://github.com/pllimax/sglang/tree/d679932852b91730a17979eba951e69a3a211cbf/test/registered/npu) |
