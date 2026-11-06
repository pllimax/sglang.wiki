```
[2026-11-06 06:43:08 DP2 TP9 EP9] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP0 TP0 EP0] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP2 TP9 EP9] model.decoder.mlp.experts.w13_weight_offset not found in params_dict.
[2026-11-06 06:43:08 DP3 TP12 EP12] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP0 TP0 EP0] model.decoder.mlp.experts.w13_weight_offset not found in params_dict.
[2026-11-06 06:43:08 DP2 TP9 EP9] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP3 TP12 EP12] model.decoder.mlp.experts.w13_weight_offset not found in params_dict.
[2026-11-06 06:43:08 DP0 TP0 EP0] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP2 TP9 EP9] model.decoder.mlp.experts.w2_weight_offset not found in params_dict.
[2026-11-06 06:43:08 DP3 TP12 EP12] model.decoder.mlp.experts.w13_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP2 TP9 EP9] model.decoder.mlp.experts.w2_weight_scale not found in params_dict.
[2026-11-06 06:43:08 DP0 TP0 EP0] model.decoder.mlp.experts.w2_weight_offset not found in params_dict.
[2026-11-06 06:43:08 DP0 TP3 EP3] Scheduler hit an exception: Traceback (most recent call last):
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 6505, in run_scheduler_process
    scheduler = Scheduler(server_args, port_args)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 574, in __init__
    self.init_model_worker()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1146, in init_model_worker
    self.maybe_init_draft_worker()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1077, in maybe_init_draft_worker
    self.draft_worker = DraftWorkerClass(**draft_worker_kwargs)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/speculative/eagle_worker_v2.py", line 1382, in __init__
    EagleDraftWorker(
  File "/sgl-workspace/sglang/python/sglang/srt/speculative/eagle_worker_v2.py", line 234, in __init__
    self.draft_worker = TpModelWorker(
                        ^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/managers/tp_worker.py", line 321, in __init__
    self._init_model_runner()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/tp_worker.py", line 489, in _init_model_runner
    self._model_runner = ModelRunner(
                         ^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py", line 530, in __init__
    self.initialize()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py", line 746, in initialize
    self.load_model()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py", line 1345, in load_model
    loaded = load_model_with_memory_saver(
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py", line 346, in load_model_with_memory_saver
    model = loader.load_model(
            ^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/model_loader/loader.py", line 1020, in load_model
    self.load_weights_and_postprocess(
  File "/sgl-workspace/sglang/python/sglang/srt/model_loader/loader.py", line 1029, in load_weights_and_postprocess
    DefaultModelLoader.load_weights_only(model, weights, target_device)
  File "/sgl-workspace/sglang/python/sglang/srt/model_loader/loader.py", line 1063, in load_weights_only
    model.load_weights(weights)
  File "/sgl-workspace/sglang/python/sglang/srt/models/glm4_moe.py", line 1357, in load_weights
    return super().load_weights(weights)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_nextn.py", line 317, in load_weights
    super().load_weights(weights, is_nextn=True)
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v2.py", line 3453, in load_weights
    self.do_load_weights(weights, is_nextn)
  File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py", line 429, in do_load_weights
    param = params_dict[name]
            ~~~~~~~~~~~^^^^^^
KeyError: 'model.decoder.mlp.shared_experts.gate_up_proj.weight_offset'
```