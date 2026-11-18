# 工具链使用指南

## 0. 安装依赖与准备量化校准数据集
已在[README.md](../README.md)中介绍

#### 使用 `collect_image_paths` 生成数据集索引文件

下载图片后，可以用 `utilities/utils.py` 中的 `collect_image_paths()` 函数自动生成路径索引文件：

```python
from utilities.utils import collect_image_paths

# 从指定目录收集图片路径，生成 txt 索引文件
dataset_txt = collect_image_paths(
    dir_paths=['/path/to/coco/val2017'],  # 图片目录列表
    max_count=200,                         # 最多取 200 张（0 = 不限制）
    random_sample=False,                   # True 且目录内图片数 > max_count 时随机抽取
    step=1,                                # 顺序模式的间隔挑选步长（step=N 取第 0、N、2N... 张）
    use_relative=False,                    # True 时写成相对当前工作目录的 ./xxx 或 ../xxx
)

print(f"数据集索引已生成: {dataset_txt}")
# 输出: <当前工作目录>/combind_image_paths.txt
```

该函数会扫描指定目录**本级**（不递归子目录）下所有常见格式的图片（jpg/jpeg/png/bmp/gif/webp/tiff/tif），将路径逐行写入 **当前工作目录**下的 `combind_image_paths.txt`（默认绝对路径），然后返回该文件的绝对路径。


## 1. 创建转换工程
模仿示例的子模块，新建文件夹转换工程文件夹，并按照以特定结构放置文件和填写转换脚本
```
Edge_ModelDeploy/
├── utilities/
│   └── ...
├── datasets/                       
│   └── ...                         
├── Your_ModelDeploy/                         # 新建该模型的转换工程文件夹
│   ├── models_convert/                
│   │   ├── original/                         # 原始模型目录
│   │   ├── onnx/              
│   │   └── ...
│   ├── Your_Model_originalframework2onnx.py  # PyTorch → ONNX 转换脚本
│   ├── Your_Model_onnx2rknn.py               # ONNX → RKNN 转换脚本（如果需要）
│   └── Your_Model_onnx2qnn.py                # ONNX → QNN 转换脚本（如果需要）
└── ...
```

## 2. 编写从原始框架模型到 ONNX 模型的转换脚本
模仿示例的子模块，编写导出脚本`Your_Model_originalframework2onnx.py`<br>
>从原始框架导出的模型文件放置在`models_convert/original/`目录下<br>
>优化后的 ONNX 模型文件放置在`models_convert/onnx/`目录下<br>

```python
from pathlib import Path
import onnx
import onnxslim
from onnxslim.utils import summarize_model, print_model_info_as_table

current_dir = Path(__file__).parent.resolve()
project_dir = current_dir / 'models_convert/original/your_model_train_project'

yourmodel_output_path = str(current_dir / 'models_convert/original/yourmodel_from_pytorch.onnx')
onnx_model_output_path = str(current_dir / 'models_convert/onnx/yourmodel.onnx')

def export():
    pass

def simplify():
    pass

if __name__ == '__main__':
    export()
    simplify()
```

## 3.1 `OnnxToRKNN` — ONNX 转 Rockchip RKNN
模仿示例的子模块，编写转换脚本``Your_Model_onnx2rknn.py``<br>
>之前优化后的 ONNX 模型文件放置在`models_convert/onnx/`目录下<br>
>转换后的 RKNN 模型文件放置在`models_convert/rknn/`目录下<br>

```python
from pathlib import Path
from utilities.onnx_to_rknn import OnnxToRKNN

current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent

# 模型文件路径
MODEL_PATH = str(current_dir / 'models_convert/onnx/yourmodel.onnx')

# 导出路径
RKNN_MODEL = str(current_dir / 'models_convert/rknn/yourmodel_i8.rknn')

# 量化校准数据集路径（可选）
DATASET = str(parent_dir / 'datasets/datasets.txt')

TARGET_PLATFORM = 'rk3588'


converter = OnnxToRKNN(
    model_path=MODEL_PATH,
    rknn_model_path=RKNN_MODEL,
    dataset_path=DATASET,
    target_platform=TARGET_PLATFORM        # 'rk3588' / 'rk3576' / 'rk3566'
)

# 可选：量化配置（各参数均有默认值，按需修改）
converter.set_quantization_method(
    quant_method='kl_divergence',   # 量化算法 'normal' / 'kl_divergence' / 'mmse'
    bitwidth='w8a8',                # 'w4a16' / 'w8a8' / 'w8a16' / 'w16a16i' / 'w16a16i_dfp'（受目标芯片支持限制）
    compress_weight=False,          # 是否压缩权重以降低内存占用
    model_pruning=False,            # 是否做模型剪枝
    flash_attention=True            # 是否启用 Flash Attention
)

# 可选：混合量化（部分子图 FP16，其余 INT8）
# converter.do_hybrid_quantization(
#     custom_hybrid=[['input_node', 'output_node']] # 子图判断逻辑同下 QNN 部分
# )

# 可选：精度分析（放置模型输入节点所对应的图片）
# converter.set_do_accuracy_analysis(
#     accuracy_analysis_picture_list=['img1.jpg']
# )

# 执行转换
converter.convert(
    mean_rgb=[[123.675, 116.28, 103.53]],
    std_rgb=[[58.395, 57.12, 57.375]]
)

# 清理临时文件
converter.clean()
```


## 3.2 `OnnxToQNN` — ONNX 转 Qualcomm QNN
模仿示例的子模块，编写转换脚本``Your_Model_onnx2qnn.py``<br>
>之前优化后的 ONNX 模型文件放置在`models_convert/onnx/`目录下<br>
>转换后的 QNN 模型文件放置在`models_convert/qnn/`目录下<br>

```python
from pathlib import Path
from utilities.onnx_to_qnn import OnnxToQNN

current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent

# 模型文件路径
MODEL_PATH = str(current_dir / 'models_convert/onnx/yourmodel.onnx')

# 导出路径
QNN_MODEL = str(current_dir / 'models_convert/qnn/yourmodel_i8.bin')

# 量化校准数据集路径（可选）
DATASET = str(parent_dir / 'datasets/datasets.txt')

TARGET_PLATFORM = 'qcs6490'


converter = OnnxToQNN(
    model_path=MODEL_PATH,
    qnn_model_path=QNN_MODEL,
    dataset_path=DATASET,
    target_platform='qcs6490'             # 'qcs6490' / 'qcs8550' / 'qcs9075' / 'SC8280X'
)

# 可选：量化配置（各参数均有默认值，按需修改）
converter.set_quantization_method(
    param_quant_method='percentile', # 权重量化算法: 'min-max' / 'sqnr' / 'percentile' / 'mse' / 'entropy'
    act_quant_method='entropy',      # 激活量化算法: 'min-max' / 'sqnr' / 'percentile' / 'mse' / 'entropy'
    bitwidth='w8a8',                 # 'w4a8' / 'w4a16' / 'w8a8' / 'w8a16' / 'w16a16'
    bias_bitwidth=8,                 # 偏置位宽: 8 或 32
    param_quant_schema='asymmetric', # 权重对称性: 'asymmetric' / 'symmetric' / 'unsignedsymmetric'
    act_quant_schema='asymmetric',   # 激活对称性: 'asymmetric' / 'symmetric' / 'unsignedsymmetric'
    use_cle_algorithm=False          # 是否启用跨层均衡（CLE）
)

# 可选：使用自定义校准数据（.raw 格式）
# converter.use_custom_calibration_data(
#     custom_calibration_data_path='path/to/calibration_data.txt'
# )

# 可选：混合精度量化（部分敏感子图使用更高精度，其余仍按全局设置量化为 INT8）
# 用户只需给「层范围 + 精度」，scale/offset/bias 由 qairt-quantizer 按注入的精度校准补齐。
# 两种模式（二选一）：
# 1) 整数混合量化：指定区域内的位宽 'w<W>a<A>'
#    e.g. 全局 w8a8、区域内 w8a16（权重 8bit，激活 16bit）
# converter.do_hybrid_quantization(
#     custom_hybrid=[['子图输入张量名', '子图输出张量名']],  # [[X, X]] 表示只选该节点
#     bitwidth='w8a16',     # 区域精度: 'w8a8' / 'w8a16' / 'w16a16'（后者需 dsp>=v73）
#     act_quant_schema=None, # 注入激活的对称性 'asymmetric'/'symmetric'（None = 不写 is_symmetric）
# )
# 2) 浮点保留：指定区域内保持 FP16 / FP32 浮点精度（此时忽略 bitwidth）
# converter.do_hybrid_quantization(
#     custom_hybrid=[['子图输入张量名', '子图输出张量名']],
#     float_bitwidth=16     # 16 = FP16 / 32 = FP32
# )
# 注：custom_hybrid 支持同时指定多个子图；边界可以是张量名，也可以是节点名（自动取该节点的输出张量）
# 注：w8a16 / 浮点只需校准数据集；w16a16 会用同一份校准数据先跑一遍全图 16/16 参考校准，
#     详见 [3.4 混合量化](#34-混合量化)
# 注：区域位宽只支持 w8a8 / w8a16 / w16a16 —— 16bit 权重必须配 16bit 激活，w16a8 直接报错
# 注：Concat / Transpose / Reshape / Split 等要求「输入输出编码一致」的算子按「生产链闭合」升级：
#     只有该算子所有由节点产生的输入都已进入区域时才会升级，否则整链被按最小位宽拉齐

# 可选：精度分析（放置模型输入节点所对应的图片）
# converter.set_do_accuracy_analysis(
#     accuracy_analysis_picture_list=['img1.jpg']
# )

# 执行转换
converter.convert(
    mean_rgb=[[123.675, 116.28, 103.53]],
    std_rgb=[[58.395, 57.12, 57.375]],
    set_input_order='nhwc'           # 或 'nchw'
)

# 清理临时文件
converter.clean()
```

### 可选：接入 AIMET 外置量化器

`OnnxToQNN` 也可以用 **AIMET 2.x** 作为外置量化路径（代替 QAIRT 自带的 `qairt-quantizer`），用法见 [3.3 `AimetOnnxQuantizer`](#33-aimetonnxquantizer) 末尾的「接入 QNN」。



## 3.3 `AimetOnnxQuantizer` — ONNX 转 QDQ-ONNX 兼 Qualcomm QNN 外置量化器

**AIMET**（Qualcomm AI Model Efficiency Toolkit，`utilities/onnx_aimet_quant.py`）是一个**独立的 ONNX 后训练量化（PTQ）量化器**，不只是 QNN 量化的附属：
- **独立使用**：直接对任意 ONNX 模型做 PTQ，导出 QDQ ONNX + encodings（可用于 ONNX 部署 / 转其他后端）。
- **辅助 QNN**：通过 `OnnxToQNN.set_use_aimet()` 作为 QNN 的外置量化器（见 [3.3 接入 QNN](#接入-qnn作为-onnxtoqnn-的外置量化器)）。

支持 TF-Enhanced / Percentile / Sequential MSE 等 PTQ 方案、子图混合精度、CLE（跨层均衡）、精度分析。

### 独立量化 ONNX

```python
from utilities.onnx_aimet_quant import AimetOnnxQuantizer

quantizer = AimetOnnxQuantizer(
    model_path='models/yourmodel.onnx',             # 输入 FP32 ONNX
    quantized_model_path='models/yourmodel_q.onnx', # 输出 QDQ ONNX（None 默认同目录 *_qdq.onnx）
    dataset_path='datasets/datasets.txt',           # 校准图片列表 txt；为 None 时改用 use_custom_calibration_data
    config_file=None,                               # AIMET quantsim_config 路径或别名（'default'/'htp_v68'...）
)

quantizer.set_quantization_method(
    quant_method='tf_enhanced',      # 'min_max'/'tf_enhanced'/'percentile'（含别名）；'sequential_mse' 启用 SeqMSE
    bitwidth='w8a8',                 # 'w4a8'/'w4a16'/'w8a8'/'w8a16'/'w16a16'
    param_quant_schema='symmetric',  # 权重对称性 'asymmetric'/'symmetric'/'unsignedsymmetric'
    act_quant_schema='asymmetric',   # 激活对称性 'asymmetric'/'symmetric'/'unsignedsymmetric'
    use_cle_algorithm=False,         # 是否启用跨层均衡（CLE + HighBiasFold）
)

# 可选：子图混合精度（子图内更高精度，其余按全局位宽）
# quantizer.do_hybrid_quantization(
#     custom_hybrid=[['子图输入张量名', '子图输出张量名']],
#     bitwidth='w8a16',              # 子图内位宽
#     float_bitwidth=None,           # 16/32 = 子图保持 FP16/FP32
# )
# 可选：自定义校准数据（.raw / .npy 张量数据集），代替图片数据集
# quantizer.use_custom_calibration_data(
#     custom_calibration_data_path='path/to/calibration_data.txt',
#     dataset_tensor_order='nhwc',       # 张量布局 'nhwc' / 'nchw'
# )
# 可选：精度分析（生成 FP32 vs QDQ 逐层报告）
# quantizer.set_do_accuracy_analysis(['img1.jpg'])

# 执行：数据集校准 -> AIMET 量化 -> 导出 QDQ ONNX + encodings
qdq_path, enc_path = quantizer.convert(
    mean_rgb=[[0, 0, 0]], std_rgb=[[1, 1, 1]],     # 输入归一化 (x-mean)/std，语义同 OnnxToQNN
    normalize_model=True,            # True：把归一化烘焙进模型；False：在校准/验证输入上应用
    export_encodings=False,          # True：encodings 输出到 QDQ 同目录；False：临时目录（clean() 删除）
)
# quantizer.clean()
```

> 若要把 AIMET 编码作为 QNN 的外置量化器（将编码写入 QNN DLC 的量化），请通过 `OnnxToQNN.set_use_aimet()` 启用（见下方「接入 QNN」），无需手动转换 QAIRT quantization_overrides。

### 关键参数

| 接口 / 参数 | 说明 |
|------------|------|
| `quant_method` | AIMET 量化方案：`min_max` / `tf_enhanced` / `percentile`（含别名 `min-max`/`minmax`/`tf`/`tf-enhanced`）；`sequential_mse` 启用 Sequential MSE（逐层搜索并冻结最优权重编码，内部用 min_max 方案） |
| `bitwidth` | 全局位宽 `w<W>a<A>`：`w4a8` / `w4a16` / `w8a8` / `w8a16` / `w16a16` |
| `param_quant_schema` / `act_quant_schema` | 权重 / 激活对称性：`asymmetric` / `symmetric` / `unsignedsymmetric`（权重/bias 经 quantsim_config 配置表应用，激活可独立设符号） |
| `use_cle_algorithm` | 是否启用 Cross-Layer Equalization（含 HighBiasFold 偏置修正） |
| `config_file` | AIMET quantsim_config 路径或别名（`default` / `htp_v66`~`htp_v81`）；`None` 用 `default` |
| `dataset_path` / `use_custom_calibration_data()` | 二者提供其一：图片数据集索引 txt，或预处理好的 `.raw` / `.npy` 张量数据集（`dataset_tensor_order` 指定 `nhwc` / `nchw`）；两者都未提供时 `convert()` 报错 |
| `convert()` 的 `mean_rgb` / `std_rgb` | 输入归一化参数，语义与 `OnnxToQNN` / `OnnxToRKNN` 一致（多输入传多个列表） |
| `convert()` 的 `normalize_model` | `True`：把归一化烘焙进模型（校准输入为原始像素）；`False`：在校准/验证输入上应用 `(x-mean)/std` |
| `convert()` 的 `export_encodings` | `False`（默认）：encodings 输出到临时目录（`clean()` 删除）；`True`：输出到 QDQ 同目录 |

### 输出产物
- **QDQ ONNX**（`{quantized_model_path}`）：带 Q/DQ 节点的量化图，可直接 ONNX 部署或转 RKNN / QNN
- **encodings JSON**（v2.0.0）：量化编码；可作为 QNN 的外置量化器使用（经 `OnnxToQNN.set_use_aimet()` 接入）
- **精度分析产物**（调用 `set_do_accuracy_analysis()` 时）：`utilities/tmp/<模型名>_to_qdq_onnx/` 下 `onnx_accuracy_analysis/` 逐层 CSV、统计图 `onnx_accuracy_analysis_summary.png`、计算图 `onnx_graph_accuracy_analysis.html`

> 数据集 txt 格式与 `OnnxToQNN` / `OnnxToRKNN` 完全一致：每行一个样本、多输入图片路径空格分隔、相对路径基于 txt 所在目录、letterbox 预处理。

> 量化过程的临时产物在 `utilities/tmp/<模型名>_to_qdq_onnx/`，由 `clean()` 清理；`export_encodings=True` 时 encodings 与 QDQ ONNX 同目录，不属于临时文件。

### 接入 QNN：作为 `OnnxToQNN` 的外置量化器

AIMET 也可作为 **Qualcomm QNN 的外置量化器**：`OnnxToQNN.set_use_aimet()` 启用后，AIMET 的量化编码直接决定 QNN DLC 的量化，不再调用 QAIRT 自带的 `qairt-quantizer`。

```python
# 在 converter.convert() 之前启用 AIMET 量化路径
converter.set_use_aimet(
    quant_method='tf_enhanced',      # 'min_max' / 'tf_enhanced' / 'percentile'（含别名）
    bitwidth='w8a8',                 # AIMET 全局位宽 'w<W>a<A>'
    param_quant_schema='symmetric',  # 权重对称性 'asymmetric'/'symmetric'/'unsignedsymmetric'
    act_quant_schema='asymmetric',   # 激活对称性 'asymmetric'/'symmetric'/'unsignedsymmetric'
    # use_cle_algorithm=False,       # 是否启用跨层均衡（CLE），默认关闭
)

converter.convert(
    mean_rgb=[[123.675, 116.28, 103.53]],
    std_rgb=[[58.395, 57.12, 57.375]],
    set_input_order='nhwc'
)
```

启用后转换流程变为：**ONNX（已烘焙归一化）→ AIMET PTQ 量化 → QDQ ONNX + encodings → `qairt-converter` 直接转成量化 DLC → context binary**（不再调用 `qairt-quantizer`，量化编码由 AIMET 决定）。

说明：
- `set_use_aimet` 会自动按 `target_platform` 的 DSP 架构选用对应的 HTP quantsim config（如 `htp_v68` / `htp_v73`），无需手动指定。
- 子图混合精度仍通过 `do_hybrid_quantization()` 配置，AIMET 路径会自动读取。
- 编码版本固定导出为 encodings **v2.0.0**（接口已移除 `encoding_version` 参数）。

## 3.4 混合量化

`OnnxToQNN` 与 `OnnxToRKNN` 都提供 `do_hybrid_quantization()`，用于对网络中的**指定子图**使用更高精度，其余节点仍按全局设置量化为 INT8。两者接口相似，核心都是传入一组 `[输入张量, 输出张量]` 对来圈定子图。

**通用概念：**
- **子图指定**：`custom_hybrid` 是 `list[list[str]]`，每个内层列表为 `[输入张量名, 输出张量名]`，两者之间的所有节点被选中。可传多个子图：`[[in1, out1], [in2, out2]]`。张量名也可用节点名（自动取该节点输出张量作边界）。
- **子图外**：按全局量化设置（QNN 默认 `w8a8`）量化为 INT8。
- **调用时机**：在 `convert()` 之前调用即可，与 `set_quantization_method` 等无强顺序依赖。

**QNN（`OnnxToQNN`）：**

```python
converter.do_hybrid_quantization(
    custom_hybrid=[[in1, out1]],   # 子图边界；[[X, X]] 表示单层
    bitwidth="w8a16",              # 区域精度：w8a8 / w8a16 / w16a16
    float_bitwidth=None,           # 16/32 表示区域保持 FP16/FP32
    act_quant_schema=None,         # 注入激活的对称性 'asymmetric'/'symmetric'（None = 不写 is_symmetric）
)
```

两种模式（二选一）：
1. **整数混合量化**（默认）：`bitwidth` 指定区域精度。
   - 区域位宽只支持 `w8a8` / `w8a16` / `w16a16`：16bit 权重必须配 16bit 激活，`w16a8` 在构造期即被拒绝（HTP 无该 kernel）。
   - `w8a16`（**推荐**）：区域激活 16bit，权重沿用全局 int8（全局默认 `w8a8`）；dsp v68 起可用。
   - `w16a16`：区域激活+权重都 16bit（int16 权重，`sFxp_16`）。**需要 dsp_arch ≥ v73**（qcs8550/qcs9075），且只支持 Conv2d/DepthConv2d/TransposeConv2D/FullyConnected/Matmul/Batchnorm/LayerNorm；A16W16 要求**权重对称**，内部会用 `--restrict_quantization_steps "-0x8000 0x7F7F"`（Hexagon int16 权重范围限制）。
   - 区域只接受「层范围 + 精度」：对称性/scale/offset **无需也无法指定**——w16a16 内部固定权重 symmetric；w8a16 的权重与 bias 编码完全交给量化器按注入的激活精度校准（`bias_scale = weight_scale × activation_scale`）。
   - **生产链闭合规则**：`Concat` / `Transpose` / `Reshape` / `Split` 等要求输入输出编码一致的算子，只有当其**所有由节点产生的输入都已进入区域**时才会被升级；否则工具会把整链按最小位宽拉齐，产出「16bit 标记 + 8bit scale」的矛盾编码。圈定子图时请把这类算子的上游一并纳入。
2. **浮点保留**：设置 `float_bitwidth`（16=FP16 / 32=FP32），区域整体浮点。
   - FP16 需要目标 SoC 支持 HTP float16 math（文档：*"on select Qualcomm SoCs"*）；实测 qcs6490(v68) 不支持，qcs8550(v73) 可用。
   - 浮点区域只注入激活为 float，权重/bias 由 converter 的"三件套一致"规则自动跟随为 float。

**实现方式**（`QnnHybridQuantGen`）：生成 `quantization_overrides`（0.6.1 schema），沿用 QAIRT 原有两步流程：

1. `qairt-converter --quantization_overrides <overrides>` → **全浮点 DLC**（overrides 随 DLC 作为量化元数据携带；此时没给校准数据，模型本身仍是浮点）；
2. `qairt-quantizer --input_list <校准数据>`（全局位宽，如 w8a8）识别 DLC 里已注入的编码：目标层按注入位宽，其余张量按全局位宽校准补齐 → 混合精度 DLC；
3. 之后照常写 config / 生成 context binary。

注入内容按精度分两种：
- **w8a16 / 浮点：只注入激活**（只写位宽/类型）。bias(32bit 定点) 的 scale = weight_scale × activation_scale、PReLU coeff 等激活域参数、以及权重的 per-channel 量化，都由量化器按注入精度重算，天然自洽。
- **w16a16：注入目标 op 的激活 + 完整 per-channel 权重编码**。16bit 权重的 `min/max/scale`（对称、offset = 0/-2^15）只能来自真实校准，所以 `QnnHybridQuantGen` 内部先用自带的 `quantize_model()` 在**干净浮点 DLC** 上跑一遍全图 16/16 校准（带 `--restrict_quantization_steps "-0x8000 0x7F7F"`），再取目标 op 的编码合并进 overrides；这些中间产物会随 `clean()` 一起清理。

> **不要手写只带位宽的权重/bias 注入**：量化器会认为该参数"已给定"而跳过校准——权重丢掉 per-channel（8 条塌成 1 条）、bias 偏约 2^Δbw 倍（实测 w8a16 下 bias scale 从 2.9e-08 变成 4.1e-10），精度直接崩掉。条目数还决定粒度：1 条 = per-tensor，N 条 = per-channel，per-channel 必须对称且带 offset，只写位宽会被 converter 拒绝（"Axis quantization is required to be symmetric..."）。
> **开销**：仅 `w16a16` 会多跑一次全图 16/16 校准（≈ 一次 `qairt-quantizer`），w8a16/浮点没有额外开销。

**RKNN（`OnnxToRKNN`）：**

```python
converter.do_hybrid_quantization(
    custom_hybrid=[[in1, out1]],   # 子图边界
)
```

- 区域内节点使用 **FP16**，子图外保持 8-bit 量化（位宽固定，无额外参数）。
- 内部走 `rknn.hybrid_quantization_step1/step2` 两步流程。

**对比：**

| 项目 | QNN | RKNN |
|------|-----|------|
| 区域精度 | w8a8 / w8a16 / w16a16（整数）或 FP16/FP32 | 固定 FP16 |
| 额外参数 | `bitwidth` / `float_bitwidth` / `act_quant_schema` | 无 |
| 平台约束 | w16a16 需 dsp_arch ≥ v73；FP16 需 SoC 支持 | 无 |
| 子图外 | 全局设置（默认 w8a8） | 8-bit |
| 底层机制 | overrides（w8a16 只含激活；w16a16 内部先跑 16/16 校准再合并权重）→ 浮点 DLC → `qairt-quantizer` 补齐 | hybrid_quantization_step1/2 |

---

## 4. 模型处理相关

**关于 `mean_rgb` 与 `std_rgb`（输入归一化参数）：**
 
这两个参数定义了模型输入的正规化公式：**`normalized_input = (input - mean) / std`**

| 转换工具 | 归一化实现方式 |
|---------|--------------|
| **OnnxToRKNN** | 通过 `rknn.config(mean_values=..., std_values=...)` 将归一化参数写入 RKNN 模型配置，由 **NPU 硬件在推理时自动完成**，不修改 ONNX 图 |
| **OnnxToQNN** | 直接在 ONNX 模型图中插入 **归一化1x1卷积节点**，将归一化烘焙进模型结构后再转换 |

> - 每个内层列表对应一个模型**输入**的 RGB 三通道值（多输入模型需提供多个列表）
> - 默认值 `mean=[[0,0,0]]`, `std=[[1,1,1]]` 表示不做归一化
> - 修改后模型的输入数值范围变化: 
>   - e.g. Yolo. set mean=0, std=255: float[0, 1] -> float/uint8[0, 255]
>   - e.g. RetinaFace_mobile. set mean=0, std=1: float[0, 255] -> float/uint8[0, 255]
>   - e.g. AVTrack. set mean = [0.485x255, 0.456x255, 0.406x255], std = [0.229x255, 0.224x255, 0.225x255]: float[0, 1] -> float/uint8[0, 255]
> - 叶姐姐🍃: 建议在整数量化部署的时候通过设置 `mean` 和 `std` 来使得模型的输入范围匹配你要输入数据的范围。比如如小女子都是输入图像的，自然就把模型的输入范围设置成和图像的像素值范围一致，即 0-255。


**量化算法对比：**

| 算法 | 算法全称 | 适用场景 | 相对量化速度 | 相对精度 | 相对量化内存用量 |
|------|---------|---------|---------|---------|-------------|
| `normal(min-max)` | 最小-最大归一化量化 | 基础均匀量化；<br>权重分布对称、无极端离群值 | ⭐⭐⭐⭐⭐<br>(最快) | ⭐⭐⭐<br>(基准) | 💾<br>(仅需2个标量) |
| `kl_divergence` | KL散度分布拟合量化 | 激活值分布非均匀/长尾；<br>需保留原始分布形状的敏感模型；精度优先场景 | ⭐⭐<br>(较慢) | ⭐⭐⭐⭐⭐<br>(最高) | 💾💾💾💾💾<br>(直方图+多轮迭代) |
| `mmse` | 最小均方误差量化 | 对量化误差高度敏感的模型；<br>高精度分类/检测任务；需平衡截断与舍入误差 | ⭐⭐⭐<br>(中等) | ⭐⭐⭐⭐<br>(较高) | 💾💾💾💾<br>(需迭代+激活缓存) |
| `sqnr` | 信噪比优化量化 | 信噪比敏感场景（音频/信号处理）；<br>需量化层敏感度分析；混合精度选择 | ⭐⭐⭐⭐<br>(较快) | ⭐⭐⭐⭐<br>(较高) | 💾💾💾<br>(需缓存统计量) |
| `percentile` | 百分位截断量化 | 存在少量离群值的激活值场景；<br>需平衡鲁棒性与精度；移动端部署场景 | ⭐⭐⭐⭐<br>(较快) | ⭐⭐⭐⭐<br>(较高) | 💾💾<br>(需排序缓冲) |
| `entropy` | 信息熵校准量化 | 分布复杂/多峰；<br>需最小化信息损失的深度学习模型；大模型量化校准 | ⭐⭐<br>(较慢) | ⭐⭐⭐⭐⭐<br>(最高) | 💾💾💾💾💾<br>(直方图+熵计算+迭代) |

> 注：rknn的量化工具是单线程的，所以什么量化算法都较慢。而qnn的量化工具是多线程的，所以什么量化算法都较快


### 4.1 `GenYoloCroppedDataset` — 基于 YOLO 检测的裁剪数据集生成

### 使用场景
部分多输入模型（如目标跟踪、人脸/物体识别）的工作场景是：一个输入为**完整原图**，另一个输入为**裁剪后的感兴趣区域（ROI）**。如果用未裁剪的图像做量化校准，校准数据与真实推理场景不匹配，会导致量化精度下降。

`GenYoloCroppedDataset` 通过内置的 YOLO 检测模型自动识别并裁剪感兴趣区域，生成与原图一一配对的裁剪数据集，用于量化校准。

### 基础用法

```python
from utilities.dataset_preprocess import GenYoloCroppedDataset

generator = GenYoloCroppedDataset(
    dataset_path='datasets/datasets.txt',   # 原始数据集索引文件
    output_dir_name='cropped_images'         # 裁剪图片输出目录名
)

# 生成裁剪数据集（返回索引文件路径）
dataset_list_path = generator.generate()

# 可选：清理临时文件（输入副本、裁剪图片、索引文件）
# generator.clean()
```

### 进阶用法：配合另一个 AI 模型做后处理

如果目标模型需要先经过另一个 AI（如跟踪模型的 backbone）再输入，可以用 `set_postprocess_by_another_model()` 让图片自动通过该模型推理，输出 `.npy` 或 `.raw` 格式的 Tensor 数据。可多次调用以配置多个模型：

```python
generator = GenYoloCroppedDataset(
    dataset_path='datasets/datasets.txt',
    output_dir_name='cropped_images'
)

# 对完整图（input 侧）做推理，替换为推理输出
generator.set_postprocess_by_another_model(
    another_model_path='path/to/model_T.onnx',
    process_target='input',      # 'input'（完整图）/ 'output'（裁剪图）
    output_shape='nchw',         # 输出张量布局
    output_format='.npy',        # 输出文件格式
    rgb_mean=[0, 0, 0],          # 该模型输入的归一化参数
    rgb_std=[1, 1, 1]
)

# 可再调用一次，对裁剪图（output 侧）做推理
# generator.set_postprocess_by_another_model(
#     another_model_path='path/to/model_S.onnx',
#     process_target='output',
#     output_shape='nchw',
#     output_format='.npy'
# )

dataset_list_path = generator.generate()

# 可选：清理临时文件（输入副本、裁剪图片、索引文件）
# generator.clean()
```

> **注意：** 生成的临时文件位于 `utilities/tmp/` 目录下，使用完毕后再调用 `generator.clean()` 清理。


### 参数说明

**`GenYoloCroppedDataset.__init__`：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dataset_path` | `str` | — | 原始数据集索引文件路径（每行一个图片路径） |
| `output_dir_name` | `str` | `'cropped_images'` | 裁剪图片存放目录名（在 `utilities/tmp/` 下创建） |

**`set_postprocess_by_another_model`：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `another_model_path` | `str` | — | 后处理 ONNX 模型路径 |
| `process_target` | `str` | — | 作用侧：`'input'`（完整图）/ `'output'`（裁剪图） |
| `output_shape` | `str` | `'chw'` | 推理输出张量布局：`'chw'` / `'hwc'` / `'nchw'` / `'nhwc'` |
| `output_format` | `str` | `'.npy'` | 推理输出文件格式：`'.npy'` / `'.raw'` |
| `rgb_mean` / `rgb_std` | `list[int\|float]` | `[0,0,0]` / `[1,1,1]` | 该模型输入的 RGB 归一化参数 |

**`generate()`：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `swap_image_pair` | `bool` | `False` | 是否交换配对顺序（`True` → `裁剪图 完整图`） |
| `save_original_path_pair` | `bool` | `False` | 是否额外保存未经后处理替换的原始路径对 |

### `generate()` 返回值

- 默认返回配对数据集索引文件的路径（`Path`，`.txt`），每行格式：

```
/path/to/full_image.jpg   /path/to/cropped_image.jpg
```

- 若 `swap_image_pair=True`，顺序反转为 `裁剪图 完整图`；若配置了后处理模型，对应侧的路径会替换为推理输出文件路径。
- 若 `save_original_path_pair=True`，返回 `(处理后索引路径, 原始索引路径)` 元组。


### 4.2 `ProcessDatasetByModel` — 用指定模型批量处理数据集

`ProcessDatasetByModel`（`utilities/dataset_preprocess.py`）用**任意 ONNX 模型**对数据集做批量推理，把每个样本的**模型输出**（或输入）保存为 `.npy` / `.raw` Tensor 文件，生成新的数据集索引。常用于：把校准数据集预先通过某个 backbone 推理，得到中间特征作为下游模型的校准输入。

### 基础用法

```python
from utilities.dataset_preprocess import ProcessDatasetByModel

processor = ProcessDatasetByModel(
    model_path='path/to/model.onnx',        # 用于推理的 ONNX 模型
    dataset_path='datasets/datasets.txt',   # 数据集索引（str 或 list[str]）
    output_dir_name='processed_by_model'    # 输出目录名（utilities/tmp/ 下）
)

# 执行：逐样本推理 -> 保存输出 Tensor -> 生成索引文件
dataset_list_path = processor.process(
    rgb_mean=[[0, 0, 0]],        # 每个输入的 RGB 归一化（多输入传多个列表）
    rgb_std=[[1, 1, 1]],
    output_order='nchw',         # 输出张量布局 'chw'/'hwc'/'nchw'/'nhwc'
    output_format='.npy',        # 输出格式 '.npy' / '.raw'
    output_list=False            # True：返回 list[list[str]]；False：返回索引 txt 路径
)

# 可选：清理临时文件（输出目录、索引文件）
# processor.clean()
```

### 进阶用法：环形回路与输入替换

- **`set_ring_loop(loop_pair)`**：`[model_input_n, model_output_n]`，把第 `n` 个输出回灌为下一次迭代的第 `n` 个输入（用于自回归/迭代式模型，如逐帧跟踪）。
- **`set_replace_out_dataset_by_input(not_normalize=True)`**：用**输入 Tensor** 替换输出数据集（`not_normalize=True` 用未归一化的原始输入，`False` 用归一化后的输入）。

```python
processor = ProcessDatasetByModel(model_path, dataset_path)
processor.set_ring_loop([1, 1])                 # 输出1 回灌为 输入1
processor.set_replace_out_dataset_by_input()    # 用输入替换输出
dataset_list_path = processor.process(output_order='nchw', output_format='.npy')
```

### 参数说明

**`ProcessDatasetByModel.__init__`：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_path` | `str` | — | 用于推理的 ONNX 模型路径 |
| `dataset_path` | `str \| list[str] \| None` | `None` | 数据集索引 txt 路径，或每行样本路径的列表 |
| `output_dir_name` | `str` | `'processed_by_model'` | 输出目录名（在 `utilities/tmp/` 下创建） |

**`process()`：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `rgb_mean` / `rgb_std` | `list[list[int\|float]]` | `[[0,0,0]]` / `[[1,1,1]]` | 每个输入的 RGB 归一化参数 |
| `output_order` | `str` | `'chw'` | 输出张量布局：`'chw'` / `'hwc'` / `'nchw'` / `'nhwc'` |
| `output_format` | `str` | `'.npy'` | 输出文件格式：`'.npy'` / `'.raw'` |
| `output_list` | `bool` | `False` | `True` 返回 `list[list[str]]`；`False` 返回索引 txt 路径 |

### `process()` 返回值

- `output_list=False`（默认）：返回索引 txt 文件路径（`utilities/tmp/datasets_processed_by_model.txt`），每行一个样本、多输出路径空格分隔。
- `output_list=True`：返回 `list[list[str]]`，每个样本对应其各输出文件路径列表。

> **注意：** 生成的临时文件位于 `utilities/tmp/` 目录下，使用完毕后再调用 `processor.clean()` 清理。




## 5. 量化精度分析

转换完成后，可通过精度分析定位量化损失最大的层，指导混合量化优化。详见 **[📊 量化精度分析指南](./ACCURACY_ANALYSIS.md)**。

