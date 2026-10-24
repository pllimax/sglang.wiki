```
2026-10-13 23:41:01 - evalscope - [32mINFO[0m: Dump task config to ./outputs/20261013_234101/configs/task_config.yaml[0m
2026-10-13 23:41:01 - evalscope - [32mINFO[0m: {
    "model_id": "GLM-5.2-w8a8",
    "model_args": {},
    "model_task": "text_generation",
    "chat_template": null,
    "datasets": [
        "gpqa_diamond"
    ],
    "dataset_args": {
        "gpqa_diamond": {
            "local_path": "/home/l30056268/data/gpqa_diamond",
            "filters": {
                "remove_until": "</think>"
            }
        }
    },
    "dataset_dir": "/root/.cache/modelscope/hub/datasets",
    "dataset_hub": "modelscope",
    "repeats": 1,
    "eval_type": "openai_api",
    "eval_backend": "Native",
    "eval_config": null,
    "limit": null,
    "eval_batch_size": 32,
    "use_cache": null,
    "rerun_review": false,
    "work_dir": "./outputs/20261013_234101",
    "no_timestamp": false,
    "enable_progress_tracker": false,
    "ignore_errors": false,
    "debug": false,
    "seed": 42,
    "api_url": "http://61.47.19.70:5599/v1",
    "api_key": "**********",
    "timeout": null,
    "stream": null,
    "judge": {
        "strategy": "auto",
        "models": [],
        "contract": {
            "system_prompt": null,
            "prompt_template": null,
            "score_mapping": null,
            "score_type": "pattern"
        },
        "repeats": 1,
        "position_swap": "auto",
        "aggregation": "mean",
        "min_valid_judges": 1
    },
    "analysis_report": false,
    "collect_perf": true,
    "use_sandbox": false,
    "sandbox_type": "docker",
    "sandbox_manager_config": {},
    "evalscope_version": "1.13.0",
    "model": "/home/weights/GLM-5.2-w8a8",
    "generation_config": {
        "timeout": 7200.0,
        "retries": 2,
        "batch_size": 32,
        "max_tokens": 131072,
        "top_p": 0.95,
        "temperature": 1.0
    },
    "sandbox": {
        "enabled": false,
        "engine": "docker",
        "default_config": {},
        "manager_config": {},
        "pool_size": null
    },
    "agent_config": null
}
```