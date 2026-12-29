# Report notes：FP16 記憶體線（Rex）

寫期末報告用的原始紀錄。只寫實際跑出來的數字；推測和待驗證的地方會標明。

---

## 實驗環境

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA Tesla T4（Turing，sm_75，15 GB），透過 Google Colab |
| Driver / CUDA | Driver 580.82.07，CUDA 13.0（`nvidia-smi` 顯示） |
| T4 峰值記憶體頻寬 | 320 GB/s（規格值，當參考線） |
| 編譯 | `nvcc -O3 --use_fast_math -arch=sm_75 -lcublas -lcublasLt` |
| 計時方式 | llm.c 的 `benchmark_kernel`：每次計時前先清空 L2 cache，跑 1000 次取平均，用 CUDA event 計時 |
| 資料量 | B×T×C = 8×1024×768 = 6,291,456 個數字，輸入為 -1~1 的亂數 |
| 頻寬公式 | (讀 + 寫的總 byte 數) ÷ 時間；GELU 每個數字讀一次、寫一次 |
| 誤差基準 | CPU 上用 FP32 算出的 GELU（同一個公式） |

工作流程：程式碼在 Mac 上，`sync.sh` 用 rsync 推到 Colab VM，在 VM 上編譯、執行（Colab CLI + SSH）。

---

## 實驗 1：GELU forward（2026-12-29）

程式：`dev/cuda/gelu_forward_half2.cu`（從 llm.c 的 `dev/cuda/gelu_forward.cu` 改來）

### 比較的版本

| 版本 | 儲存型別 | 每個 thread 處理 | 每個 thread 一次讀 | 說明 |
|---|---|---|---|---|
| k1 FP32 | float（4 B） | 1 個數字 | 4 B | 原版 kernel 1，基準 |
| k2 FP32x4 | float（4 B） | 4 個數字 | 16 B | 原版 kernel 2（Packed128） |
| k1 BF16 | bfloat16（2 B） | 1 個數字 | 2 B | 原版 kernel 1 加 `#define ENABLE_BF16`（另外跑的） |
| k3 FP16 | half（2 B） | 1 個數字 | 2 B | 新寫，讀進來轉 float 算，再轉回 half |
| k4 half2 | half2（2×2 B） | 2 個數字 | 4 B | 新寫，計算方式同 k3，只差在打包讀取 |

所有 FP16 版本都是「half 儲存、float 計算」：tanh 用 float 算。四個版本共用同一個 `gelu_f()` 公式（CPU 參考答案也是）。

### 速度（各版本最佳 block size，正式數字：重構後的程式一次跑完 k1~k4）

| 版本 | 最佳 block | 時間 | 頻寬 | 佔峰值 | 相對 FP32 |
|---|---|---|---|---|---|
| k1 FP32 | 512 | 0.2080 ms | 242.0 GB/s | 76% | 1.00× |
| k2 FP32x4 | 32 | 0.2086 ms | 241.3 GB/s | 75% | 1.00× |
| k1 BF16 | 128 | 0.1323 ms | 190.2 GB/s | 59% | 1.57× |
| k3 FP16 | 256 | 0.1281 ms | 196.4 GB/s | 61% | 1.62× |
| k4 half2 | 256 | 0.1064 ms | 236.6 GB/s | 74% | **1.95×** |

BF16 那列是之前用原版檔案另外跑的（同一天、同型 GPU，不同 VM）。

### 各 block size 的時間（ms）

| block | k1 FP32 | k2 FP32x4 | k3 FP16 | k4 half2 | k1 BF16 |
|---|---|---|---|---|---|
| 32 | 0.3852 | **0.2086** | 0.2742 | 0.1485 | 0.3793 |
| 64 | 0.2097 | 0.2192 | 0.1344 | 0.1071 | 0.1376 |
| 128 | 0.2088 | 0.2194 | 0.1283 | 0.1065 | **0.1323** |
| 256 | 0.2082 | 0.2187 | **0.1281** | **0.1064** | 0.1326 |
| 512 | **0.2080** | 0.2166 | 0.1291 | 0.1065 | 0.1387 |
| 1024 | 0.2081 | 0.2154 | 0.1395 | 0.1067 | 0.1490 |

block 32（每個 block 只有一個 warp）對每個 thread 只做 1 個數字的版本特別慢；k2 每個 thread 做 4 個數字，反而在 block 32 最快。

第一次測量（重構前，k3/k4 只測 block 256）：k3 0.1260 ms / 199.7 GB/s，k4 0.1061 ms / 237.2 GB/s。和正式數字相差 2% 以內，可當作重複性的參考。

### 誤差（和 CPU FP32 參考答案比）

| 版本 | max_abs | max_rel | RMS |
|---|---|---|---|
| k1 FP32 | 2.146e-6 | 1.331e-5 | 5.625e-7 |
| k2 FP32x4 | 2.146e-6 | 1.331e-5 | 5.625e-7 |
| k3 FP16 | 5.019e-4 | 2.060e-2 | 9.806e-5 |
| k4 half2 | 5.019e-4 | 2.060e-2 | 9.806e-5 |

### 觀察與解釋

1. **GELU 是 memory-bound**：每個數字只做十幾次運算，時間主要花在搬資料。FP32 已經用到峰值的 76%。
2. **byte 數減半不保證快 2 倍**：k3（FP16，每個 thread 讀 2 B）只快 1.62×，頻寬從 242 掉到 196 GB/s。BF16 也一樣（190 GB/s）。
3. **打包讀取把頻寬拉回來**：k4 和 k3 計算完全相同，唯一差別是每個 thread 一次讀 4 B（half2）而不是 2 B。頻寬回到 237 GB/s，加速達 1.95×，接近理論上限 2×。
3b. **但 FP32 打包沒有幫助**：k2（每個 thread 讀 16 B）和 k1（4 B）幾乎一樣，都約 241~242 GB/s。看起來約 240 GB/s（峰值的 75%）是這種讀一次寫一次的 kernel 在 T4 上實際能到的上限；k1 FP32 已經到頂，所以再打包也沒空間。FP16 只有在每個 thread 讀 2 B 時沒到頂，打包才有用。（「240 GB/s 是實際上限」是推測，可用 ncu 或 cudaMemcpy 的頻寬做對照。）
   → 結論：FP16 的好處來自減少記憶體流量，但要配合向量化讀取（half2）才能拿到。
   → 推測（未驗證）：每個 thread 讀太少時，同時在路上的記憶體請求不夠多，填不滿頻寬。可用 ncu 看 memory throughput / 指令數確認。
4. **k4 和 k3 誤差完全相同**：打包讀取只影響速度，不影響精度。
5. **FP16 誤差約 5e-4 的來源**：GELU 輸出大多在 0.5~1 之間，這個範圍裡相鄰兩個 half 差 2⁻¹¹ ≈ 4.9e-4。資料經過兩次捨入（輸入存成 half、輸出存成 half），每次最多差半格，合計約 5e-4，和量到的 max_abs 一致。
6. **max_rel 2% 不代表不準**：GELU 在 x≈0 時輸出也≈0，小的絕對誤差除以很小的答案就會變大。判斷精度看 RMS（約 1e-4）和 max_abs。
7. **BF16 比 FP16 稍慢（190 vs 196 GB/s）**：推測是 T4（Turing）沒有原生 BF16 支援，轉換要多做事。未驗證。

### 可以用在報告的句子（草稿）

> FP16 halves the bytes moved, but with one 2-byte element per thread the GELU kernel only reaches 196 GB/s (1.62× over FP32). Packing two elements into a half2 per thread restores bandwidth to 237 GB/s, close to the 242 GB/s reached by the FP32 kernel, which itself does not improve with 16-byte vectorized loads (241 GB/s), giving a 1.95× speedup — near the 2× bound expected for a memory-bound kernel. Accuracy is unchanged by the packing (max abs error 5.0e-4, RMS 9.8e-5 vs. the FP32 reference), consistent with two half-precision roundings at a spacing of 2⁻¹¹.

---

## 待辦 / 待驗證

- [x] 用重構後的程式重跑 k1~k4 全部 block size，並補上 k2（12/29 完成）
- [ ] 量 T4 實際可達頻寬（例如 device-to-device cudaMemcpy），確認 ~240 GB/s 是不是上限
- [ ] residual forward：FP32 / FP16 / half2，試 `__hadd2`
- [ ] 用 ncu 確認實際 DRAM bytes 和頻寬，驗證觀察 3、7 的推測
- [ ] 端到端：FP16 誤差經過 12 層 residual 累積後，對 loss 的影響（單一 kernel 的測試看不到）
