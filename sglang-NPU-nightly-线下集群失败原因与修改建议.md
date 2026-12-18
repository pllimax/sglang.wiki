```
【sglang NPU nightly 线下集群失败原因与修改建议】

失败 job：https://github.com/sgl-project/sglang/actions/runs/48023104163/job/147342520725
失败用例：test/registered/npu/basic_function/dp_attn/test_npu_dp_attention.py

现象：用例在 import 阶段就报错退出，并不是跑到一半才失败：
  File ".../python/sglang/test/ascend/e2e/test_npu_performance_utils.py", line 261
    20000 + int(os.environ.get("ASCEND_VISIBLE_DEVICES", "0")[0]) * 100
  ValueError: invalid literal for int() with base 10: 'A'

原因：
线下集群会给作业 pod 注入 ASCEND_VISIBLE_DEVICES，值是设备名列表，例如：
  ASCEND_VISIBLE_DEVICES=Ascend1980-10,Ascend1980-11
现有代码假设该变量一定是纯数字 CSV（如 "0,1,2,3"），直接取首字符转 int；
设备名首字符是 'A'，因此抛出 ValueError。

需要修改（3 处）：

1) python/sglang/test/ascend/e2e/test_npu_performance_utils.py（约 255–262 行）
2) python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py（约 67–74 行）
两处都有同一段逻辑：
  20000 + int(os.environ.get("ASCEND_VISIBLE_DEVICES", "0")[0]) * 100
应改为兼容“数字设备号”和“设备名（Ascend1980-10）”两种格式，例如：

import re

def _visible_device_index() -> int:
    value = (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        or os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    )
    first = value.split(",", 1)[0].strip()
    if not first:
        return 0
    if first.isdigit():
        return int(first)
    m = re.search(r"(\d+)$", first)  # Ascend1980-10 -> 10
    return int(m.group(1)) if m else 0

DEFAULT_SERVER_PORT_FOR_TEST = 20000 + _visible_device_index() * 100

3) python/sglang/test/ascend/e2e/run_npu_testcase.sh（约 136–143 行）
这里对 ASCEND_VISIBLE_DEVICES 做 sort -n，同样假设它是数字 CSV；
如果该脚本路径也会在线下集群执行，建议一并兼容设备名（提取末尾数字或保留原值）。

影响范围：
import 这两个工具模块的用例（约 55 个 perf + 37 个 accuracy）在线下集群都会在 import 阶段失败；
未设置该变量的环境走默认值 0，不受影响。

修改后可同时兼容：未设置变量 / 数字 CSV / 设备名列表。
```