# sekai-card-id

从用户截图里识别 Project SEKAI 卡牌，用于卡牌导入。

旧方案（对每张卡裁一块 52×52 做 64 位 pHash）已经移除，见 git 历史。新方案把识别做成**检索**：

```
卡片截图 ─► 裁出卡面区域、遮掉角标 ─► 冻结的预训练模型 ─► 向量 ─► 底库余弦 top-k ─► 像素级精排 ─► cardId + 特训状态
                                                                   ▲
                   官方缩略图 (thumbnail/chara) ─► 同样的预处理和模型 ─┘
```

- **出新卡不需要训练**：CI 下载新卡缩略图、算向量、追加进底库，已有卡直接复用。
- 模型默认使用 DINOv2 ViT-S/14（`vit_small_patch14_dinov2.lvd142m`，冻结、不训练）。任何 timm 模型都可以换进来对比。
- 精排：对 top-k 候选，用 32×32 彩色小图做归一化互相关（NCC），并在 ±3% 平移、±3% 缩放范围内取最大值。用于区分同一角色的相似卡面，也能吸收裁剪没对准的误差。

目前实现了三部分：底库构建、零训练识别，以及游戏内卡牌列表（控え室）截图的卡片定位。

**卡片定位**不需要模型：列表里每张完整显示的卡，底部都有一条颜色固定的深色 `Lv.xx` 条，横跨整张卡宽。定位器先按颜色找到这些条，再按卡框配置推算出卡片框，最后用网格规律统一尺寸。只露出一部分、`Lv` 条不可见的卡会被跳过；它们会出现在下一张截图里，跨截图重复的卡按卡牌 ID 合并（同一张卡每个玩家最多持有一张）。为了排除其他界面上同色的色块（例如横幅），每个候选条还要通过几条结构校验：上下两侧不是同色、卡片尺寸合理（不超过屏幕宽度的 30%）、左侧的文字和 `Lv.` 字形模板（`layouts/level_text.png`，从 `tests/fixtures/screenshots/` 的 80 个条里取平均）的归一化互相关不低于 0.5，最后再按网格间距校验，偏离网格的丢弃。专精等级的菱形角标会盖住条的右端，所以条宽允许缩到完整宽度的 60%；完整宽度取高度一致的条里、至少有两个成员的最宽一组，单个异常色块不会影响卡片尺寸。

**只接受 Lv 显示的卡牌列表截图**：列表按总合力、表现力等排序时，条上显示的是数值而不是 `Lv.xx`，这些条通不过字形校验。卡牌列表在手机和平板上都固定是 10 列，所以检测到的卡必须正好铺满 `grid_cols`（默认 10）列，否则整张截图拒绝，不做识别。编队（每行 5 张）、专精（8 列）、剧情等其他界面，其他排序方式，用手机拍的屏幕，以及旧版 UI 都会这样被拒绝。行数不限：列表最后一页、筛选后的列表，末行不满 10 张也照常识别。`scan --grid-cols 0` 可以关掉这项检查。

**顶行被面板遮住**：列表滚动到一半时，顶行卡片的上部会渐隐到面板背景里，但 `Lv` 条仍然可见。被遮住的行显示的是面板背景，和卡片两侧空隙的背景一样平滑、颜色一致，所以对每张卡从上往下逐行比较，就能测出被遮住的比例 `clip_top`。遮住不超过 35%（`max_top_clip`）的卡只用可见部分识别：查询时向量和像素比对两边都忽略被遮住的区域；超过 35% 的卡直接跳过，它在相邻的截图里是完整的。

**拒识**：底库里没有的卡（比如新卡刚上线、底库还没更新）也总能找到一个"最像的"，所以需要判断要不要接受这个结果。依据两个指标：综合分 `score`，以及领先于"其他卡"最高分的差值 `margin`（同一张卡特训前后的另一张图不算竞争者）。阈值用 `eval --fit-reject` 拟合：把每条查询分别正常匹配一次，再把正确答案从底库里拿掉匹配一次（模拟底库里没有这张卡），在误收（接收了错误的卡，或接收了底库里没有的卡）不超过 `--target-error`（默认 1%）的前提下，让正确接收的数量最大。阈值存在底库目录的 `reject.json` 里，只对拟合时的模型和卡框配置有效。

`scan` 的输出分三类：
- `cards`：已接收的卡，按卡牌 ID 去重；
- `uncertain`：被拒识的，或者同一张截图里出现两次的同一张卡（其中必有一个是错的），附带前 3 个候选，方便界面让用户确认；
- `skipped`：被遮挡过多而跳过的卡。

另外 `screenshots` 列出每张截图检测到的卡数；被整张拒绝的截图带 `"rejected": "not_card_list"`。


## 安装

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # 有 GPU 的话换成对应的源
pip install -e ".[ml,dev]"
```

只做识别（服务端部署）不需要 torch，见下面的 [ONNX](#onnx部署时不需要-torch)：`pip install -e ".[onnx]"`。

模型权重从 Hugging Face 下载。国内网络可以设置 `HF_ENDPOINT=https://hf-mirror.com`，也可以用 `--weights` 指定本地权重文件（支持 `.pth`、`.safetensors`，以及 big_vision 的 `.npz`）。

## 用法

```bash
# 1. 拉取主数据和缩略图（增量：已下载的会跳过；缺失的会记录并在下次重试）
sekai-card-id sync --asset-dir data/assets \
  --asset-url 'https://storage.sekai.best/sekai-jp-assets/thumbnail/chara/{bundle}_{state}.{ext}' \
  --ext webp,png

# 2. 构建 / 增量更新底库
sekai-card-id build --asset-dir data/assets --gallery data/gallery

# 1 + 2 合在一起（CI 跑的就是这个）
sekai-card-id update

# 整张截图 → 持有的卡牌（跨截图去重）。--debug-dir 会输出带标注的截图、每张卡的裁剪图，
# 以及预填了识别结果的 labels.csv，改掉识别错的行，就能直接用作评测集或校准数据
sekai-card-id scan shot1.png shot2.png --debug-dir out/

# 只做定位、导出裁剪图（不需要底库）
sekai-card-id detect shot1.png --out-dir crops/

# 识别单张卡片裁剪图，可以用已知信息缩小候选范围
sekai-card-id match crop1.png crop2.png --filter rarity=rarity_4

# 评测：没有真实截图时，用缩略图合成模拟截图
sekai-card-id eval --samples 1000 --jitter 0.03
# 评测：真实的卡片裁剪图（CSV 列为 path,card_id[,state]，path 相对于 CSV 所在目录）
sekai-card-id eval --labels out/labels.csv --out report.json

# 拟合拒识阈值（写入 data/gallery/reject.json）。有真实标注时优先用 --labels
sekai-card-id eval --labels out/labels.csv --fit-reject --target-error 0.01

# 用带标注的裁剪图，自动拟合卡面在卡片中的位置
sekai-card-id calibrate --labels out/labels.csv --out my_layout.json
```

`eval` 会同时报告"只用向量"（`rerank_weight=0.0`）和"向量 + 精排"两组结果，其中 `errors_same_character` 是错成同一角色其他卡的数量。

`--model tiny` 是一个不需要下载的手工特征，只用于测试，以及作为对比的下限。

### 底库格式（`data/gallery/`）

| 文件 | 内容 |
|---|---|
| `meta.json` | 模型、layout、预处理版本的指纹，以及条目数和维度 |
| `entries.json` | 每行一个条目：`card_id`、`state`、`character_id`、`rarity`、`attr`、`release_at`、素材的 `sha256` |
| `embeddings.npy` | float16 (N, D)，已做 L2 归一化 |
| `templates.npy` | uint8 (N, 32, 32, 3)，用于精排的彩色小图 |
| `reject.json` | 可选，由 `eval --fit-reject` 生成的拒识阈值 |

指纹不变时，按素材的 sha256 复用向量。更换模型或 layout 后，会自动全部重新计算。

## ONNX：部署时不需要 torch

torch 只在建底库和导出模型时才需要。服务端只装 `onnxruntime`（`pip install -e ".[onnx]"`），加载导出的单个 `.onnx` 文件就能识别：输入尺寸、均值方差和池化方式都写在文件里。

```bash
# 导出（需要 torch、timm、onnx、onnxscript：pip install -e ".[export]"）
# 默认把矩阵乘量化成 int8（约 24 MB）；--fp32 不量化（约 88 MB）
sekai-card-id export-onnx --out data/model/embedder-int8.onnx

# 用它建底库，之后识别时同样带上 --weights。底库和查询必须用同一个模型文件：
# 指纹记录的是文件内容的哈希（改文件名没关系，重新导出就会变，需要重建底库）
sekai-card-id build --model onnx --weights data/model/embedder-int8.onnx
sekai-card-id scan shot.png --weights data/model/embedder-int8.onnx

# 在目标机器上实测速度和内存（40 张 = 一张截图）
sekai-card-id bench --weights data/model/embedder-int8.onnx --threads 4
```

Python 里用 `OnnxEmbedder(path, threads=4, batch_size=8)`。`batch_size` 是每次送进模型的图片数：8 最快；内存紧张就调小，4 比 8 少用约三分之一内存，只慢约 5%；16 反而更慢、更占内存。

在 4 核 Xeon（带 AVX-512 VNNI）上处理 40 张卡（一张截图）：

| | 每张耗时 | 峰值内存 |
|---|---|---|
| PyTorch fp32 | 40–47 ms | 约 0.9–1.0 GB |
| ONNX fp32，批 8 | 41 ms | 439 MB |
| ONNX int8，批 8 | 26–30 ms | 约 295 MB |
| ONNX int8，批 4 | 27 ms | 约 200 MB |

**注意**：这台机器的 CPU 带 VNNI 指令，对 int8 特别友好。没有 VNNI 的老 CPU 上，int8 的加速小得多，所以请用 `bench` 在目标机器上实测，必要时用 `--fp32` 导出。ONNX fp32 本身并不比 PyTorch 快，省下来的主要是内存，因为不用加载 torch。

在只有 AVX2 的 Broadwell 架构 E5-1650 v4（6 核 12 线程，没有 VNNI）上实测（`gallery-latest` 发布的两个模型，onnxruntime 1.31.1，机器同时跑着其他负载，两轮结果相差不到 1 ms）：

| | 4 线程 | 6 线程 | 12 线程 | 峰值内存 |
|---|---|---|---|---|
| ONNX fp32，批 8 | 48.9 ms | 37–39 ms | 49.8 ms | 约 430 MB |
| ONNX fp32，批 4 | | 37–38 ms | | 约 310 MB |
| ONNX int8，批 8 | 45.8 ms | 34 ms | 40.0 ms | 约 300 MB |
| ONNX int8，批 4 | | 34 ms | | 约 200 MB |

- int8 只比 fp32 快约 9%（VNNI 机器上约 30%），省内存的效果不变（少约 30%）。int8 的分数余量略薄，结果还和 CPU 有关（见下面的拒识余量），在这类机器上可以考虑直接用 fp32。
- 线程数设成物理核数（这里是 6）最快；把超线程也算上（12）反而更慢。
- 这台机器上批 4 和批 8 一样快，内存却少约 100 MB。

准确率（全部 2420 张底库）：
- **fp32 ONNX 与 PyTorch 完全一致**：导出时会自动校验（余弦相似度 ≥ 0.9999），真实截图上拟合出的拒识阈值也一样，1000 张合成截图的错误数也一样。
- **int8**：80 张真实截图，加上像素精排 80/80；只用向量时是 79/80（fp32 和 PyTorch 两种情况都是 80/80）。1000 张合成截图（偏移 3% / 6% / 10%）的 top1 是 0.998 / 0.985 / 0.878，PyTorch 是 0.995 / 0.987 / 0.889，在噪声范围内。只用向量、不做像素精排时，int8 比 PyTorch 低约 1 个百分点。
- **拒识余量**（`gallery-latest`，commit 3936aeb，80 张真实截图）："错误"指拿掉正确答案后的最佳匹配（模拟底库里没有的卡）和认错的卡：

  | | 正确卡最低分 | 错误最高分 | 分数余量 | margin：正确最低 / 错误最高 | 发布的阈值 |
  |---|---|---|---|---|---|
  | fp32 | 0.949 | 0.863 | +0.086 | 0.122 / 0.149（分不开） | `min_score=0.9055`、`min_margin=0` |
  | int8 | 0.937 | 0.860 | +0.078 | 0.112 / 0.087（能分开） | `min_score=0.9001`、`min_margin=0.1069` |

  fp32 只靠分数把关；int8 的分数余量略薄，但 margin 还能再挡一道。int8 的结果和 CPU 有关：在 E5-1650 v4 上用同一份底库重新拟合，int8 得到 `0.8983` / `0.0996`，fp32 和发布的完全一样。阈值由 CI 每次发布时重新拟合，以底库里的 `reject.json` 为准；换了机器或补充了标注，请用 `eval --labels --fit-reject` 重新拟合。

## Layout：卡框样式变了只需要改这里

`sekai_card_id/layouts/default.json` 描述卡片的几何结构，全部是相对于卡片框的坐标：

- `card_to_art`：卡面图（正方形的 thumbnail/chara 缩略图）在卡片框里的位置；
- `card_masks`：卡片上被角标覆盖的区域（左上角属性图标；下方的星级、`Lv` 条、专精等级菱形角标）。这些区域在底库和查询两边都会被涂成同一种纯色，不参与比对。角标是相对卡框摆放的，所以用卡片坐标描述；校准 `card_to_art` 时不用改它们；
- `detector`：截图定位参数，包括 `Lv` 条的颜色和容差、条的高宽比、卡片框相对于 `Lv` 条的位置、`Lv.` 字形模板和最低得分（`level_text_template`、`level_text_min_score`），以及列表的列数（`grid_cols`）。这部分不影响底库，修改后不需要重建。

当前数值来自 2026-09 的控え室截图（2000×923 的截图里，一张卡 130×130px），并已用 80 张核实过的真实卡片做过 `calibrate`：128px 的卡面缩略图**铺满整张卡片**，稀有度边框（上、右、下约 5px）、属性图标、星级、专精等级角标和 `Lv` 条都画在卡面之上，所以边框所在的细条也一并遮挡。校准后，裁剪图与官方卡面的平均相关系数从 0.796 提升到 0.990。

以后如果卡框样式又变了：

1. `sekai-card-id scan shots/*.png --debug-dir out/`；
2. 检查 `out/labels.csv`，改正识别错的行，或者删掉不确定的行；
3. `sekai-card-id calibrate --labels out/labels.csv --out sekai_card_id/layouts/default.json`；
4. 修改 `card_to_art` 或 `card_masks` 后需要重建底库：`sekai-card-id build --full`。

`legacy_156.json` 是旧版 156px 卡框的粗略估计，只作为参考保留。

## 发布的底库（release）

`gallery` workflow 每 6 小时检查一次，底库内容有变化（出了新卡、换了模型）才会更新 rolling release `gallery-latest`；没有变化就什么都不做。里面是：

| 文件 | 内容 |
|---|---|
| `manifest.json` | 每个文件的 sha256 和大小、条目数、构建它的 commit、最新一张卡的上线时间 |
| `gallery-int8.tar.gz` + `embedder-int8.onnx` | int8 量化模型（约 24 MB）和用它建的底库 |
| `gallery-fp32.tar.gz` + `embedder-fp32.onnx` | 未量化模型（约 88 MB）和用它建的底库，结果与 PyTorch 完全一致 |

**同一变体的底库和模型必须配套使用。** 选哪个变体：先用 `sekai-card-id bench` 在目标机器上分别测两个模型；int8 更快、更省内存，但在没有 VNNI 的 CPU 上只快约 9%，而且它的拒识余量更薄（见上面的 [ONNX](#onnx部署时不需要-torch)）。

```bash
base=https://github.com/Sekai-World/sekai-chara-thumbnail-phash/releases/download/gallery-latest
v=int8   # 或 fp32
curl -fsSLO "$base/manifest.json"
curl -fsSLO "$base/gallery-$v.tar.gz"
curl -fsSLO "$base/embedder-$v.onnx"

# 校验（manifest 最后上传，所以读到它就能找到和它匹配的文件；校验不过说明正好撞上更新，过一会儿重试）
jq -r ".variants.$v | \"\(.gallery.sha256)  \(.gallery.file)\n\(.model.sha256)  \(.model.file)\"" manifest.json | sha256sum -c

tar xzf "gallery-$v.tar.gz"      # 解出 gallery/
sekai-card-id scan shot.png --gallery gallery --weights "embedder-$v.onnx"
```

- 识别代码要和构建底库时的版本兼容：`manifest.json` 里的 `preprocess_version` 不一样就必须升级 `sekai-card-id`，`commit` 是构建它的代码版本。
- 底库里已经带着 `reject.json`（拒识阈值）。阈值是在仓库里那 80 条真实标注上拟合的，样本很少，换了设备或卡框样式后建议用新的标注重新拟合。
- 更新时每个文件是逐个替换的，所以下载到一半可能遇到 404 或和 `manifest.json` 对不上，重试即可。release 的 tag 只是个固定的地址，不会跟着移动，以 manifest 里的 `commit` 为准。
- 模型文件缓存在 CI 里，保证底库在两次构建之间保持有效；缓存丢了会重新导出，模型和底库会一起变（手动触发时勾选 `reexport` 也一样）。

## 所有服务器共用一份底库

JP、EN、TW、KR、CN 用同一份底库，不需要按服务器另建。底库以 JP 的卡为准，它是全集。2026-10 对五个服务器的主数据（`sekai-master-db-*-diff` 的 `cards.json`）逐项比对过：

| | JP | EN | TW | KR | CN |
|---|---|---|---|---|---|
| 卡牌数 | 1465 | 1244 | 1357 | 1351 | 1345 |
| 不在 JP 里的卡 | — | 0 | 0 | 0 | 0 |
| 和 JP 不一致的字段（素材名、角色、稀有度、属性、能否特训） | — | 0 | 0 | 0 | 0 |

其他服务器的卡都是 JP 的子集，同一个 `card_id` 的素材名完全一样，所以识别结果里的 `card_id` 可以直接对应到任何服务器的主数据。

**卡面图本身也是同一批文件**：按维护者的说明，其他服务器没有单独存卡面图，都直接用 JP 的；Sekai Viewer 的前端显示卡面缩略图时也对所有服务器写死用 JP 的素材地址（`storage.sekai.best/sekai-jp-assets/thumbnail/chara/`），其他服务器的素材桶里没有这批文件。

**没有验证的**：其他服务器的卡牌列表界面（卡框、`Lv` 条、字形）是否和 JP 一样。这只能用其他服务器的真实截图确认；有的话补进 `tests/fixtures/screenshots/`，用 `eval --labels` 核对。

## CI

- `.github/workflows/tests.yml`：运行单元测试，只装 `.[dev]`，不需要 torch；需要 torch 的导出测试自动跳过。
- `.github/workflows/gallery.yml`：每 6 小时运行一次（也可以手动触发）：
  1. 导出 int8 和 fp32 两个 ONNX 模型（缓存的话直接复用）；
  2. `sync` 素材，用两个模型各建一个底库（增量，新卡才会重新计算）；
  3. 用 `tests/fixtures/screenshots/labels.csv` 里的 80 条真实标注拟合拒识阈值，再运行 `tests/test_real_recognition.py`，准确率下降时 CI 报错；
  4. `pack` 打包，和 release 里现有的 `manifest.json` 比较，没有变化就跳过；
  5. 有变化且素材都下载成功时，更新 release。

  手动触发时的选项：`full`（全部重新计算向量）、`reexport`（重新导出模型）、`publish`（关掉就是演练，文件只作为 workflow artifact 上传）、`tag`（发布到别的 tag，用来测试）。

本地运行真实识别测试：`SEKAI_GALLERY=data/gallery-int8 SEKAI_WEIGHTS=data/model/embedder-int8.onnx pytest tests/test_real_recognition.py`（PyTorch 底库不需要 `SEKAI_WEIGHTS`）。

## 现状与局限

- 素材来自 `https://storage.sekai.best/sekai-jp-assets/thumbnail/chara/{bundle}_{state}.webp`（和 Sekai Viewer 相同，128×128），主数据来自 `Sekai-World/sekai-master-db-diff`。2026-09 时共 1452 张卡、2427 张卡面图，其中 7 张出厂就已特训的卡只有特训后的图。
- 测试样本（`tests/fixtures/screenshots/`）是 2 张 2000×923 的真实截图，以及 80 张卡的核实标注（`labels.csv`，按截图、行、列记录）。其他分辨率、屏幕比例的截图，以及真实的"滚到一半"截图还没有，欢迎补充。
- 顶行遮挡的测试用的是在真实截图上模拟的遮挡（按游戏的渐隐方式盖上面板背景）。
- 公开截图：在攻略站（AppMedia、Gamerch）的 70 张配图上验证过，没有误检；但其中没有可用的其他设备的控え室截图。
- reddit 截图（2026-09，r/ProjectSekai，经 Arctic Shift 存档 API 取得 504 张横屏配图，未放进仓库）：28 张通过截图校验（含列表末页、筛选后的列表和 1 张只截了一行的长条图），覆盖 JP / EN / CN 服、手机和平板共 11 种分辨率；1145 张卡被接收，逐张对照官方卡面核对，没有认错。按总合力、表现力排序的列表、手机拍屏、编队 / 专精 / 剧情等其他界面和旧版 UI 都被整张拒绝。

### 真实数据上的结果

底库：全部 2420 张卡面图，JP 服，2026-09。真实截图：上面 2 张，共 80 张卡。合成截图：用官方卡面按新版卡框渲染，加上缩放、JPEG 压缩、颜色抖动和裁剪偏移。

| | DINOv2 ViT-S/14（默认） | tiny（手工特征） |
|---|---|---|
| 真实截图 top1（含特训状态） | **80/80** | **80/80** |
| 合成截图，偏移 3%（接近真实定位精度） | 0.999 | 1.000 |
| 合成截图，偏移 6% | 0.985 | 0.987 |
| 合成截图，偏移 10% | **0.962** | 0.685 |
| 真实截图：正确卡最低分 / 未知卡最高分 | 0.954 / 0.864 | 0.989 / 0.885 |
| 每条查询耗时（CPU） | ~46 ms | ~0.7 ms |

- 实际定位误差约 1 像素（小于 1%），在这种条件下两种特征都几乎不会出错。卡片定位越不准，DINOv2 的优势越明显，所以默认仍然用 DINOv2。tiny 不需要下载模型，可以作为轻量方案（例如在浏览器里直接跑）。
- 像素精排在小偏移时能减少错误（DINOv2 在 3% 偏移下从 9 个错误降到 1 个），但它只搜索 ±3% 的范围，偏移很大时反而会拉低准确率。
- 拒识阈值（DINOv2 PyTorch，在 80 条真实标注上拟合；2026-09 测的，早于卡片尺寸的修正，现在发布的底库以各自的 `reject.json` 为准，见 [ONNX](#onnx部署时不需要-torch)）：`min_score=0.909`、`min_margin=0.113`。真实截图：80/80 接收且全部正确；80 张模拟的未知卡全部拒绝。用 1000 张更难的合成截图交叉检验：错误接收 0 张，未知卡误收 0/1000；有 87.8% 的已知卡被接收，其余转为让用户确认。只在合成数据上拟合的阈值偏松（合成截图比真实截图难，得分偏低），所以应当优先用真实标注拟合。

## 下一步

1. 在目标服务器上用 `sekai-card-id bench` 实测 int8 和 fp32，决定用哪个变体（没有 VNNI 的 E5-1650 v4 上 int8 只快约 9%，见 [ONNX](#onnx部署时不需要-torch)）。
2. 收集其他设备（平板、不同屏幕比例）、其他服务器（EN/TW/KR/CN，底库不用另建，见上，但界面是否和 JP 一样没确认过）以及滚到一半的真实截图，补充到 `tests/fixtures/screenshots/` 和 `labels.csv`。样本越多，拒识阈值越可靠；int8 的拒识余量更薄，更需要这些样本。
3. Validate the optional tiny-first scan on more devices before enabling it by default.
4. 可选：识别 `Lv`、专精等级等信息，一起导入。
5. 目前的零训练基线在真实数据上已经够用，暂时不需要微调。

### Experimental tiny-first scan

Run `sekai-card-id scan --tiny-first shot.png` with the usual gallery and model options. In a long-lived service, construct `TinyFirst(matcher)` once per gallery and pass it to `scan`. The in-memory index uses the gallery's masked 32px templates. No extra download is needed.

The fast path requires a score of at least 0.95, a lead of 0.10 over other cards and 0.05 over the runner-up including alternate training states. Only uncertain crops go to the primary model. Fast matches carry `via_tiny: true` in `cards`. Scores are model-specific, so deduplication prefers accepted primary matches. The primary model still loads at startup. Acceptance may differ from a primary-only scan.
