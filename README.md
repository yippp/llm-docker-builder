# llm-docker-builder

构建 LLM 训练与推理一体的 Docker 镜像，目标卡型 A800 / H20 / H200。
GitHub Actions 构建后推送到 GHCR，并导出单个 `.tar.gz` 上传到 HuggingFace Dataset。

## 镜像内容

| 类别 | 内容 |
| --- | --- |
| 基础镜像 | `nvcr.io/nvidia/cuda:13.3.0-devel-ubuntu24.04`（含 nvcc 13.3） |
| Python | 3.12，由 miniforge 安装到 `/opt/conda` |
| 推理 | 基座内与 ms-swift 兼容的 vLLM，另有独立环境中的 vLLM 和 SGLang |
| 训练 | ms-swift（含兼容版本的 TRL）、DeepSpeed（构建时预编译 fused_adam / cpu_adam / aio / utils 四个算子）、Megatron-LM、独立环境中的 TRL 1.x 和 LLaMA-Factory。veRL 可在构建时选装 |
| 量化 | gptqmodel 5.7.0（GPTQ）、torchao（FP8/INT4）、hqq、gguf、bitsandbytes（QLoRA）；推理侧量化内核由 vllm 覆盖。llmcompressor 因与 transformers 5.x 不兼容暂未加入 |
| 决策模型 | netcal + torchmetrics（校准度量 ECE/Brier）、system-one 客户端。基座 Qwen3.5/3.8 已由 ms-swift、transformers（`qwen3_5`）与 vllm 支持，决策头（pointer head）与温度校准需自备训练代码 |
| 注意力 | flash-attn，取自 mjun0812 的预编译轮子仓库（排除 ROCm 构建，优先匹配与 torch 一致的 CUDA 小版本） |
| 前端工具 | JupyterLab（`start-jupyter`）：git 面板、内存表、LSP 代码智能、单元格耗时、ipympl、nvdashboard（GPU 面板）、ipydatagrid、anywidget、itables、plotly、bokeh；jupyter-server-proxy + jupyterlab-iframe + tornado-proxy-handlers + ipylab（在 Jupyter 里嵌入外部 Web UI）；VS Code 浏览器版（`start-code-server`，端口 8080）；Node.js、Bun、npm |
| 命令行 | tmux（系统级 `/etc/tmux.conf`）、vim、htop、nvtop、fzf、jq、yq、bat、ffmpeg、git-lfs、gh、rsync；rg/fzf/zoxide/lazygit 取上游最新静态二进制 |
| Shell | zsh（系统级 `/etc/zsh/zz-image.zsh`，不依赖某个用户的 HOME；Jupyter 终端也强制 zsh）：fzf-tab、zsh-autosuggestions、zsh-syntax-highlighting、`z <目录关键词>`、fzf 快捷键。bash 仍用来跑脚本 |
| 环境管理 | 基座由 conda 提供解释器、uv 装全部依赖；`activate` 列出/切换 `/opt/envs` 下的 venv；`check-envs` 逐个验证基座与各 venv 的导入 |
| Coding Agent | Herdr、Pi、qmd、ck。每次构建安装 npm 的最新版 Pi 和 `pi/package.json` 中列出的 8 个扩展。镜像预置 7 个 Pi 技能和 Python 语言服务器 ruff、ty |
| 中文字体 | Noto Sans CJK + Noto Color Emoji，matplotlib 默认字体已配好，图表中文不再是方框 |
| 独立环境 | `/opt/envs/vllm`、`/opt/envs/sglang`、`/opt/envs/llamafactory` 各自解析 CUDA PyTorch 和 Python 依赖。`/opt/envs/trl` 和 `/opt/envs/label-studio` 继承基座中兼容的依赖 |
| 其他 | `/opt/StartLux-Decision`、`/root/.cache/modelscope/_github/Megatron-LM`（由 `MEGATRON_LM_PATH` 指定） |

暴露端口 `8888`（Jupyter）、`8000`（vLLM）、`8080`（code-server）、`8090`（label-studio）。默认工作目录 `/workspace`。
容器内 `python` 直接就是 `/opt/conda` 的 base 环境，无需 `conda activate`；SSH 登录会话由 `/etc/profile.d/zz-conda-path.sh` 保证同样的 PATH。

镜像不会把 `/usr/local/cuda/compat` 固定加入 `LD_LIBRARY_PATH`。NVIDIA Container Toolkit 可按宿主机驱动情况决定是否启用 CUDA 前向兼容库；若节点使用旧版 toolkit 且需要手动启用，可在启动容器时显式设置：

```bash
docker run --gpus all -it --rm \
  -e LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
  ghcr.io/yippp/llm-env:<tag>
```

## 版本策略

除少数因依赖冲突锁定的包外，Python 库版本采用 `>=` 浮动约束。上游发布新版后重跑 workflow 即可取得，不需要改文件。
需要固定的工具链版本集中在 Dockerfile 顶部的 `ARG`：

```dockerfile
ARG CUDA_IMAGE=nvcr.io/nvidia/cuda:13.3.0-devel-ubuntu24.04
ARG MINIFORGE_VERSION=24.11.3-0   # 决定 base 环境的 Python 版本，24.11.3-0 对应 3.12
ARG PYTHON_VERSION=3.12
ARG NODE_VERSION=v22.23.3         # npm 12 要求 node >= 22.22.2
ARG NPM_MAJOR=12
```

本地构建时覆盖：

```bash
docker build --build-arg NODE_VERSION=v24.21.0 -t llm-env:test .
```

以下几处是有意为之，不要随手改动：

- `deepspeed>=0.19.5`。0.19.5 才包含 PR#8238，把 host cxx 编译选项改为 `-std=c++20`。
  vLLM 固定 `torch==2.13.0`，DeepSpeed 0.18.x 在这个 torch 版本上编译算子会失败。
- `datasets`、`peft`、`trl`、`transformers`、`modelscope` 不写版本上限。ms-swift 的包元数据
  已经声明了精确区间，重复写一份只会与上游冲突；把 vllm 一起列入安装命令，让 uv 同时
  满足 vllm 对 transformers 的上限。
- 每次 GitHub Actions 构建都会重新解析独立的 vLLM、SGLang 和 TRL 环境，选择适用于 Linux x86_64 与 Python 3.12 的最新可解析稳定版。ms-swift 4.6.1 要求 `trl<1.0`，独立 TRL 环境可使用 1.x。
- LLaMA-Factory 每次构建都从官方仓库的 `main` 安装源码及该提交的 `requirements/metrics.txt`。PyTorch 版本和 Gradio 最低版本由 `requirements/llamafactory.txt` 约束，实际源码 commit 写入 `/opt/versions.env`。本地构建时，可用 `docker build --no-cache` 重新获取上游源码和依赖。
- `audioread` 显式安装。`qwen-omni-utils` 的代码直接 `import audioread`，但包元数据没有
  声明这个依赖，过去靠 librosa 传递提供；librosa 1.0.0 起不再依赖 audioread。

Python 版本升级前，先确认 flash-attn 预编译轮子和 DeepSpeed 源码编译支持目标版本。
Dockerfile 第 2 步会校验实际装出的 Python 版本，不一致时立即失败。

## 镜像 tag

构建时 `/usr/local/bin/verify-imports.py` 会汇总基座中的导入错误。基座和独立训练环境通过检查后，各自的实际版本记录在 `/opt/versions.env`。

```
CU=13.3          # 取自 nvcc，不浮动
PY=3.12          # 由 MINIFORGE_VERSION 固定
VLLM=0.33.0
VLLM_STANDALONE=0.34.0
SGLANG=1.0.0
SWIFT=4.6.1
TRL_BASE=0.29.1
TORCH=2.14.0+cu130
DEEPSPEED=0.20.1
FLASH_ATTN=2.8.3+cu130torch2.14
PI=1.7.0
HERDR=0.9.5
CK=0.8.1
QMD=2.9.0
TRL=1.19.0
LLAMAFACTORY=0.9.6.dev0
LLAMAFACTORY_TRL=0.24.0
LLAMAFACTORY_COMMIT=c43870d3a1d9f84ee57b0855ea4b74aaf9ccf8db
```

workflow 读取该文件生成 tag，形如：

```
cu133-py312-vllm0.33.0-swift4.6.1-rl-vllm0.34.0-sglang1.0.0-trl1.19.0-lfc43870d
```

`workflow_dispatch` 的 `image_tag` 留空即自动派生，填写后使用指定值。

`FLASH_ATTN=none` 表示没匹配到预编译轮子。
Pi 扩展的实际版本见 `/opt/pi-agent/extension-versions.json`。构建时允许忽略过期的扩展 peer dependency 声明，CI 使用镜像中的 Pi 检查启动、命令注册和后台任务执行。
GHCR 地址为 `ghcr.io/<owner>/llm-env:<tag>`，HuggingFace 上的文件名为 `llm-env-<tag>.tar.gz`。

## 触发构建

Actions → `Build Image & Upload Single tar.gz to HuggingFace` → Run workflow。

| 输入 | 说明 |
| --- | --- |
| `verify_only` | 构建并检查镜像，跳过 GHCR 推送和 HuggingFace / GitHub Releases 上传 |
| `export_only` | 从 GHCR 导出已有镜像并上传下载包。需指定 `image_tag` |
| `install_verl` | 增加 `/opt/envs/verl`，包含 FSDP 训练与 vLLM rollout。默认关闭 |
| `image_tag` | 留空自动派生 |
| `hf_repo_id` | HuggingFace Dataset 仓库，默认 `TPAMI/llm-docker-images`，不存在时自动创建。命名空间必须是 **HuggingFace** 用户名，与 GitHub 用户名不一定相同 |
| `hf_private` | 是否设为私有仓库。公开仓库可免登录直链下载 |
| `upload_github_release` | 是否额外切分上传一份到 GitHub Releases 作为备份 |
| `compression_level` | pigz 压缩等级（默认 `6`）；`1` 最快但体积较大，`9` 压缩率更高，`11` 使用 zopfli，耗时可能达数小时 |

需要在仓库 Secrets 中配置 `HF_TOKEN`，否则跳过 HuggingFace 上传。
任务超时设为 180 分钟；构建前会清理 runner 磁盘以释放约 105GB 空间。

## 使用镜像

```bash
docker run --gpus all -it --rm \
  -p 8888:8888 -p 8000:8000 \
  -v "$PWD:/workspace" \
  -e JUPYTER_TOKEN=<your-token> \
  ghcr.io/yippp/llm-env:<tag>

# 容器内启动 Jupyter
start-jupyter

# 浏览器版 VS Code（端口 8080；首次启动时 stdout 会打印生成的密码文件路径）
start-code-server
```

在 Jupyter 里访问容器内其他端口上的 Web UI（swanlab、TensorBoard、vLLM 等），无需额外配置：

```
http://<host>:8888/proxy/<端口>/      例如 /proxy/6006/ 访问 TensorBoard
```

`jupyterlab_iframe` 提供 IFrame widget，`ipylab` 可从 notebook 控制 JupyterLab 界面。

```bash
# 随时重新运行导入检查（--no-versions 避免重写 /opt/versions.env）
verify-imports.py --no-versions
```

Shell 小抄：`z <关键词>` 按历史跳目录，Tab 补全支持模糊筛选，Ctrl-R 搜历史命令，Ctrl-T 搜文件。

环境切换与自检：

```bash
activate            # 列出 /opt/envs 下的环境
activate sglang     # 切进去（用法同 conda activate）
deactivate          # 退回基座
check-envs          # 验证基座与各 venv 的导入，改过一个环境后跑一次
```

`check-envs` 使用各环境对应的 Python 做导入检查。
label-studio 在 venv 里启动（端口避开 code-server 的 8080）：

```bash
/opt/envs/label-studio/bin/label-studio start --port 8090
```

### Pi、Herdr 与 qmd

Pi 首次启动时将镜像默认配置复制到 `~/.pi/agent/settings.json`，或者复制到 `PI_CODING_AGENT_DIR` 指定的目录。已有 `settings.json` 会原样保留。预装扩展与技能仍从 `/opt` 加载。将配置目录挂载到持久卷即可保留登录状态、模型配置和会话。例如，使用已有工作目录启动容器时加入以下选项：

```bash
docker run --rm -it \
  -e PI_CODING_AGENT_DIR=/state/pi-agent \
  -v llm-pi-state:/state \
  -v "$PWD:/workspace" \
  ghcr.io/yippp/llm-env:<tag> pi
```

Herdr 安装在 `/usr/local/bin`。经 SSH 重连时，在原来的容器或宿主机上用同一用户执行 `herdr --session <name>`。从手机验收时，确认能进入原会话、看到运行中的 Pi 子代理，并向指定子代理发送消息。

qmd 的语义检索需要 GGUF 模型。在可联网的环境中运行 `qmd pull` 下载模型，并将 `$XDG_CACHE_HOME/qmd`（默认 `~/.cache/qmd`）放在持久卷上。CI 使用临时文档集验证 `qmd search` 的关键词检索。

### 训练环境

```bash
# 基座中的 ms-swift 与兼容版本的 TRL
swift sft --help

# 独立 TRL 1.x
activate trl
trl --help
python -c 'from trl import SFTTrainer, DPOTrainer, GRPOTrainer'
deactivate

# 先激活环境，使 LLaMA-Factory 的多卡训练使用对应的 torchrun
activate llamafactory
llamafactory-cli train --help
llamafactory-cli train /workspace/train.yaml
deactivate
```

独立 TRL 环境复用基座的 CUDA PyTorch，适用于直接调用 Trainer。镜像构建验证 Trainer 导入与 CLI 入口。TRL 的 vLLM 集成和实际 GPU 训练需要单独验证。

LLaMA-Factory 的源码和训练示例位于 `/opt/LlamaFactory`。该环境单独安装 CUDA PyTorch，会增加镜像体积。上游的 `requirements/deepspeed.txt` 要求 DeepSpeed `<=0.18.4`。该版本和镜像的 PyTorch 2.14、CUDA 13.3 组合尚未验证，因此默认使用 PyTorch 的训练后端。需要 DeepSpeed 时，先确认对应的 PyTorch、CUDA 与算子编译组合。

启用 `install_verl` 后，构建使用 veRL 最新稳定 tag 的 `uv.lock` 安装配套的 PyTorch、vLLM 和训练算子。veRL 0.9.1 的组合包含 PyTorch 2.11.0 和 vLLM 0.24.0。版本与上游 tag 记录在 `/opt/versions.env`，镜像标签附加 veRL 版本。本地构建可传 `--build-arg INSTALL_VERL=true`。
veRL 0.9.1 锁文件中的 FlashAttention 下载地址返回 404。这个版本改用官方 wheelhouse 中适配 PyTorch 2.11.0 和 CUDA 13.0 的构建，并校验 SHA-256。

```bash
activate verl
python -m verl.trainer.main_ppo --help
# 使用 /opt/verl/examples 下的脚本时，令 Ray worker 使用本镜像的 veRL 环境
export VERL_USE_UV=0
```

### 推理环境

```bash
# 独立 vLLM 服务。从镜像外访问时，启动容器时映射 8000 端口。
activate vllm
vllm --version
vllm serve <model> --host 0.0.0.0 --port 8000
deactivate

activate sglang
python -c 'import sglang; print(sglang.__version__)'
deactivate
```

应用直接集成 vLLM 时，可以用 `/opt/envs/vllm/bin/python`。通过 ms-swift 使用 vLLM 时，使用基座环境。

### 镜像导入

从 HuggingFace 下载后导入：

```bash
sha256sum -c llm-env-<tag>.tar.gz.sha256
docker load -i llm-env-<tag>.tar.gz
```
