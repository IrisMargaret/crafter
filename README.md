# Crafter 随机智能体示例

本项目运行一个随机智能体完成 Crafter 环境中的一局，并把统计信息写入
`logs/stats.jsonl`。代码直接使用 Crafter 的环境接口，不需要额外安装旧版
OpenAI Gym。

## 安装与运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --max-steps 1000 --seed 7
```

带实时界面运行：

```powershell
.\.venv\Scripts\python.exe main.py --gui --fps 10 --max-steps 1000 --seed 7
```

空格键暂停/继续，Esc 键或关闭窗口可提前结束。需要同时保存每一步的画面时，
在命令末尾添加 `--save-frames`。

运行测试：

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

可通过 `--log-dir` 修改统计输出目录；使用 `python main.py --help` 查看全部参数。

程序结束后会在终端显示终止原因、实际步数、奖励、成就和最终状态，同时生成：

- `logs/stats.jsonl`：每个回合的详细统计记录；
- `logs/run-时间/steps.jsonl`：每一步完整的嵌套数据；
- `logs/run-时间/steps.csv`：可直接用 Excel 打开的逐步数据；
- `logs/run-时间/final_observation.png`：最后一步的环境画面；
- `logs/run-时间/frames/`：使用 `--save-frames` 时保存的逐步画面。

`--max-steps` 表示回合步数上限。如果角色在达到上限前死亡，回合会提前结束。
