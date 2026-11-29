# 在 Apple Silicon 上推論（MLX）

`barbet.mlx` 是 Barbet 推論路徑的 [MLX](https://github.com/ml-explore/mlx) 實作，在 M 系列晶片的 GPU 上執行。
它直接讀取和 Hugging Face 模型相同的 `config.json` 與 `*.safetensors`，不需要轉檔，執行時也不用 PyTorch。

## 安裝

```bash
pip install -e ".[mlx]"      # 或 pip install mlx
```

MLX 只支援 Apple Silicon（M1 以後）的 macOS。核心的 `barbet` 套件不會 import `barbet.mlx`，沒裝 MLX 也不影響原本的用法。

## 使用

```python
from transformers import AutoTokenizer
from barbet.mlx import BarbetMLX, generate

repo = "OpenFormosa/barbet-1b-structured-sft"          # 或本機資料夾
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = BarbetMLX.from_pretrained(repo, dtype="bfloat16", quantize=8)

ids = generate(model, tok.encode("臺灣最高的山是", add_special_tokens=False), max_new_tokens=32)
print(tok.decode(ids))
```

- `dtype`：權重與激活值的精度，`float32`（預設，最接近 PyTorch 參考實作）、`bfloat16` 或 `float16`。
- `quantize`：`8` 或 `4`，把所有線性層與輸出層改成 MLX 分組仿射量化（group size 預設 64）。輸入詞向量表維持原精度。
- `stream_generate` 逐個產出 token；`temperature`、`top_p` 可以改成抽樣，預設是 greedy。
- 需要自己餵向量的模型（例如把音訊向量接在 prompt 中間的 BlackBear-ASR），可以用 `inputs_embeds=` 取代 token id，或直接呼叫 `model(inputs_embeds, cache)` 逐步解碼：

```python
cache = model.make_cache()
hidden = model(embeds, cache)[:, -1]            # prompt，embeds 形狀 [1, L, hidden_size]
logits = model.logits(hidden)
hidden = model(model.embed_tokens(next_ids), cache)[:, -1]   # 之後一次一個 token
```

## 支援範圍

| 項目 | 狀態 |
|---|---|
| 全域注意力、滑動視窗注意力、GQA、qk-norm | ✓ |
| qk-logit clip、attention sink | ✓（走一般 softmax 路徑，其餘用 `mx.fast.scaled_dot_product_attention`） |
| Mamba2（depthwise causal conv、selective scan、分組 gated RMSNorm） | ✓；prompt 用分塊（SSD）掃描，解碼一次一步 |
| RoPE 縮放 `linear`／`llama3`／`longrope2` | ✓（`llama3`／`longrope2` 依快取綁定原生或縮放分支，規則同 PyTorch 版） |
| 綁定或不綁定的輸出層 | ✓ |
| 增量快取、分段 prefill | ✓（滑動視窗層只保留需要的 key/value） |
| 補齊的批次（`attention_mask`）、MTP heads、訓練 | ✗ |

`tests/test_mlx.py` 以極小的隨機設定逐項比對 PyTorch：完整前向、快取解碼（含分段 prefill 與超過滑動視窗的長度）、greedy 生成逐 token、SSD 掃描對逐步遞迴、8／4 位元量化。只有 Apple Silicon 會執行，其他平台自動跳過。

## 實測

`OpenFormosa/barbet-1b-structured-sft`，1024 個 token 的 prompt、greedy 生成 128 個 token，`scripts/bench_mlx.py`，所有後端都先用完整 prompt 暖機。

**Mac mini（M4，16 GB），測試時沒有其他工作：**

| 後端 | prefill（tok/s） | 解碼（tok/s） | 前 128 個 token 與 PyTorch fp32 相同 | 峰值記憶體 |
|---|---:|---:|---:|---:|
| PyTorch CPU fp32 | 359 | 13.1 | 參考 | — |
| PyTorch MPS fp32 | 545 | 16.4 | 128／128 | — |
| MLX fp32 | 1,094 | 19.3 | 128／128 | 6.3 GB |
| MLX bfloat16 | 1,336 | 36.2 | 128／128 | 2.7 GB |
| MLX bfloat16＋int8 | 1,262 | 52.6 | 128／128 | 3.1 GB |
| MLX bfloat16＋int4 | 1,262 | 71.2 | 128／128 | 2.6 GB |

**Mac Studio（M5 Max，128 GB），測試時這台機器同時有其他服務在跑，解碼速度列兩次量測的範圍：**

| 後端 | prefill（tok/s） | 解碼（tok/s） | 前 128 個 token 與 PyTorch fp32 相同 | 峰值記憶體 |
|---|---:|---:|---:|---:|
| PyTorch CPU fp32 | 356 | 28 | 參考 | — |
| PyTorch MPS fp32 | 1,267 | 54 | 128／128 | — |
| MLX fp32 | 11,835 | 84–85 | 128／128 | 6.3 GB |
| MLX bfloat16 | 15,143 | 127 | 128／128 | 2.9 GB |
| MLX bfloat16＋int8 | 14,154 | 134–163 | 128／128 | 3.1 GB |
| MLX bfloat16＋int4 | 14,682 | 125–193 | 128／128 | 2.6 GB |

```bash
python scripts/bench_mlx.py /path/to/model --prompt-tokens 1024 --new-tokens 128
```

這裡的「相同」只代表這一段 prompt 的 greedy 輸出一致；4 位元量化在其他輸入上可能出現用字差異，請以自己的資料確認。

## 注意事項

- 新款 Apple GPU 上，MLX 的 float32 矩陣乘法預設使用 TF32，相對誤差約 1e-3。要和 PyTorch 做嚴格比對時，設定 `MLX_ENABLE_TF32=0`（`tests/test_mlx.py` 會自動設定）。
- 每種新的序列長度第一次執行時，MLX 要建立對應的 kernel；量測速度前請先用相同長度暖機。
