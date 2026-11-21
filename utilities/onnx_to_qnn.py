import os
import sys
import json
import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

import onnx

current_dir = Path(__file__).parent.resolve()
sys.path.append(str(current_dir))

from utils import temporary_chdir, clean_files_or_dirs, run_command
from utils import sanitize_name, parse_bitwidth, find_hybrid_subgraph_nodes, decide_calibration_norm
from utils import get_onnx_model_info, normalize_onnx_model, reorder_onnx_nodes_by_input, reorder_onnx_nodes_by_output
from dataset_preprocess import DatasetPreparator





class QAIRTScript:
    """QAIRT 无扩展名 Python shebang 脚本的跨平台路径字典 + 调用前缀生成器。

    背景：qairt-converter / qairt-quantizer 等在 SDK 中是无扩展名的 Python
    shebang 脚本，位于 bin/<arch> 子目录下：
        x86_64 Windows : bin/x86_64-windows-msvc/<tool>
        x86_64 Linux   : bin/x86_64-linux-clang/<tool>
        ARM64  Linux   : bin/aarch64-oe-linux-gcc11.2/<tool>
    Windows 无法直接执行无扩展名文件，须以 `python <脚本路径>` 调用；
    Linux 由 shebang 直接执行。本类以字典集中管理各平台脚本相对路径，
    get() 按当前平台自动输出完整调用前缀，使下方执行逻辑无需关心平台差异。

    用法：
        QAIRTScript.get('qairt-converter')
        # Windows -> 'python "D:\\...\\qairt\\2.38.0.250901\\bin\\x86_64-windows-msvc\\qairt-converter"'
        # Linux   -> '"/opt/qairt/.../bin/x86_64-linux-clang/qairt-converter"'
    """

    # 工具名 -> 各平台脚本相对路径（相对 SDK 根目录）。
    # 只记录当前流程实际用到的工具，其余按需扩展。
    # 若某版本 SDK 未提供对应工具，运行时由系统自然报错，不做额外判断。
    TOOL_PATHS = {
        'qairt-converter': {
            'x86_64-windows-msvc': 'bin/x86_64-windows-msvc/qairt-converter',
            'x86_64-linux-clang': 'bin/x86_64-linux-clang/qairt-converter',
            'aarch64-oe-linux-gcc11.2': 'bin/aarch64-oe-linux-gcc11.2/qairt-converter',
        },
        'qairt-quantizer': {
            'x86_64-windows-msvc': 'bin/x86_64-windows-msvc/qairt-quantizer',
            'x86_64-linux-clang': 'bin/x86_64-linux-clang/qairt-quantizer',
            'aarch64-oe-linux-gcc11.2': 'bin/aarch64-oe-linux-gcc11.2/qairt-quantizer',
        },
    }

    # 类级 SDK 根目录（由 set_sdk_root() 设置；get() 无显式参数时使用）
    qairt_sdk_root: str | Path | None = None

    # QAIRT 工具绑定 Python ABI：QAIRT_PYTHON 默认当前解释器
    if 'QAIRT_PYTHON' not in os.environ:
        os.environ['QAIRT_PYTHON'] = sys.executable

    @classmethod
    def set_sdk_root(cls, sdk_root: str | Path) -> None:
        """
        设置类级 SDK 根目录（版本目录），之后 get() 无需再传 sdk_root。
        优先级（get 解析时）：显式传入 sdk_root > set_sdk_root 设置的 > 环境变量 QAIRT_SDK_ROOT。
        """
        cls.qairt_sdk_root = Path(sdk_root).resolve()
        print(f"[QAIRTScript] SDK root set: {cls.qairt_sdk_root}")

    @classmethod
    def current_platform_arch(cls) -> str:
        """
        返回当前平台 key：'x86_64-windows-msvc' / 'x86_64-linux-clang' / 'aarch64-oe-linux-gcc11.2'。
        Windows 统一使用 x86_64 版工具（ARM64 Windows 由高通转译执行 x86 工具，
        """

        if sys.platform.startswith('win'):
            return 'x86_64-windows-msvc'
        
        else:
            machine = platform.machine().lower()

            if machine in ('arm64', 'aarch64'):
                return 'aarch64-oe-linux-gcc11.2'
            else:
                return 'x86_64-linux-clang'

    @classmethod
    def is_windows_arm64(cls) -> bool:
        """当前宿主是否为 Windows ARM64（WoA）。

        注意"进程架构 != 宿主架构"：x64 模拟解释器下 platform.machine() 与
        GetNativeSystemInfo 都报 AMD64（实测），只有 IsWow64Process2 的
        nativeMachine 认得出宿主。非 Windows 恒为 False。
        """
        if not sys.platform.startswith('win'):
            return False
        try:
            kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # 不设会按 c_int 截断句柄
            kernel32.IsWow64Process2.argtypes = [ctypes.c_void_p,
                                                 ctypes.POINTER(ctypes.c_ushort),
                                                 ctypes.POINTER(ctypes.c_ushort)]
            kernel32.IsWow64Process2.restype = ctypes.c_int
            process_machine, native_machine = ctypes.c_ushort(0), ctypes.c_ushort(0)
            if not kernel32.IsWow64Process2(kernel32.GetCurrentProcess(),
                                            ctypes.byref(process_machine),
                                            ctypes.byref(native_machine)):
                return False
            return native_machine.value == 0xAA64        # IMAGE_FILE_MACHINE_ARM64
        except Exception:
            # 兜底（无 IsWow64Process2 的老系统）：该变量由系统写入，模拟进程读到的也是宿主标识
            return 'arm' in os.environ.get('PROCESSOR_IDENTIFIER', '').lower()

    @classmethod
    def get_tool(cls, tool_name:str) -> str:
        """按当前平台输出工具调用前缀。

        Args:
            tool_name: 工具键名，如 'qairt-converter'。
        Returns:
            str: 调用前缀，如
                Windows -> 'python "D:\\...\\bin\\x86_64-windows-msvc\\qairt-converter"'
                Linux   -> '/opt/.../bin/x86_64-linux-clang/qairt-converter'
                下方拼接参数即可得到完整命令。

        Raises:
            FileNotFoundError: 当前平台 SDK 未提供该工具，或脚本文件不存在。
        """

        platform_key = cls.current_platform_arch()
        rel_path = cls.TOOL_PATHS[tool_name].get(platform_key)
        if rel_path is None:
            raise FileNotFoundError(f'{tool_name} is not provided by the QAIRT SDK on {platform_key} ')

        sdk_root = cls.qairt_sdk_root
        if sdk_root is None:
            sdk_root = os.environ.get('QAIRT_SDK_ROOT')

        script_path = Path(sdk_root) / rel_path

        # 原生可执行文件（.exe / ELF，如 qnn-net-run）直接执行，不加 python 前缀；
        # python 脚本（shebang，如 qairt-converter/qairt-quantizer）按平台解释器调用。
        if sys.platform.startswith('win'):
            if script_path.suffix.lower() == '.exe':
                return f'"{script_path}"'
            else:
                # Windows：无扩展名脚本须经 python 解释器调用（绑定 Python ABI）。
                # 解释器优先级：QAIRT_PYTHON 环境变量 > PATH 中的 python。
                python_exe = sys.executable
                return f'"{python_exe}" "{script_path}"'

        else:
            return f'"{script_path}"'


class QnnHybridQuantGen:
    """
    混合量化：把目标区域的激活位宽写进 quantization_overrides，交给 QAIRT 两步流程。

    converter 带 overrides 转出浮点 DLC（编码随 DLC 携带），quantizer 再用校准补齐其余张量。
    只注入激活位宽/类型：bias、PReLU coeff、权重 per-channel 都由量化器按注入精度重算；
    手动注入权重/bias 会让量化器跳过校准（丢 per-channel、bias 偏 2^Δbw 倍）。
    w16a16 不在 QAIRT 路径支持（走 AIMET）；f16 需要目标 SoC 支持（qcs6490/v68 不支持）。
    """

    SUPPORTED_SCHEMAS = ('asymmetric', 'symmetric')
    SUPPORTED_REGION_BITWIDTHS = ('w8a8', 'w8a16', 'f16', 'f32')

    # 整数语义要求输入/输出同编码的算子（拼接/搬运类）。区域升级时它们的输入必须全在区域内，
    # 否则工具按最小位宽拉齐，产出"16bit 标记 + 8bit scale"的坏编码。
    ENCODING_FIXED_OPS = {
        'Concat', 'Transpose', 'Reshape', 'Squeeze', 'Unsqueeze', 'Flatten', 'Expand',
        'Slice', 'Pad', 'Resize', 'Upsample', 'Gather', 'GatherElements', 'GatherND',
        'Tile', 'ChannelShuffle', 'SpaceToBatch', 'BatchToSpace', 'DepthToSpace',
        'SpaceToDepth', 'TopK', 'Shape', 'Split', 'ScatterND', 'ScatterElements',
    }

    def __init__(self, custom_hybrid:list[list[str]], bitwidth:str='w8a16', act_quant_schema:str|None=None):
        """
        记录区域与位宽；'[X, X]' 表示只选该节点本身。
        """

        if act_quant_schema is not None and act_quant_schema not in self.SUPPORTED_SCHEMAS:
            raise ValueError(f"act_quant_schema must be one of {self.SUPPORTED_SCHEMAS} or None")

        is_float_bitwidth, weights_bitwidth, act_bitwidth = parse_bitwidth(bitwidth)

        if is_float_bitwidth is True:
            dtype = 'float'
            act_quant_schema = None

        else:
            dtype = 'int'

        self.hybrid_subgraphs = custom_hybrid
        self.hybrid_bitwidth = bitwidth
        self.hybrid_quantization = {
            "custom_hybrid": custom_hybrid,
            "dtype": dtype,
            "weights_bitwidth": weights_bitwidth,
            "act_bitwidth": act_bitwidth,
            "act_quant_schema": act_quant_schema,
        }

        print(f"[QnnHybridQuantGen] Hybrid quantization is set: {self.hybrid_quantization}.")

    def check_bitwidth_compatibility(self):
        """
        QAIRT 路径只支持 w8a8/w8a16/f16/f32；w16a16 请走 AIMET。
        """

        if self.hybrid_bitwidth not in self.SUPPORTED_REGION_BITWIDTHS:
            raise ValueError(f"bitwidth must be one of {self.SUPPORTED_REGION_BITWIDTHS}; "
                             "w16a16 is only supported on the AIMET path (set_use_aimet())")

    def _collect_target_tensors(self, model:onnx.ModelProto) -> list[str]:
        """
        选出区域内节点，返回要注入高精度的激活张量名（按节点下标排序）。
        """

        def find_node(nodes:list[onnx.NodeProto], name:str) -> int:
            """
            节点名或输出张量名转节点下标。
            """

            for idx, n in enumerate(nodes):
                if n.name == name or name in n.output:
                    return idx

            raise ValueError(f"Tensor or node '{name}' not found in the model")

        nodes = list(model.graph.node)
        producer = {out: idx for idx, n in enumerate(nodes) for out in n.output if out}

        consumers: dict[str, list[int]] = {}
        for idx, n in enumerate(nodes):
            for inp in n.input:
                consumers.setdefault(inp, []).append(idx)

        # 选区：range pair 交给 find_hybrid_subgraph_nodes；[X, X] 只取该节点本身
        single: set[int] = set()
        ranges: list[list[str]] = []
        for pair in self.hybrid_quantization['custom_hybrid']:
            if len(pair) != 2:
                raise ValueError(f"Each custom_hybrid pair must be [input, output], got {pair}")

            if pair[0] == pair[1]:
                single.add(find_node(nodes, pair[0]))

            else:
                ranges.append(pair)

        middle = set(single)
        if ranges:
            middle |= set(find_hybrid_subgraph_nodes(model, ranges))

        if not middle:
            raise ValueError("no nodes selected for hybrid quantization")

        # 编码一致算子（Concat/Reshape…）要求整链同编码，混入区域外输入会被工具按最小位宽
        # 拉齐；把这类算子及其上游逐轮降级，直到稳定。
        upgradable = set(middle)
        changed = True

        while changed:
            changed = False
            upgraded = {out for idx in upgradable for out in nodes[idx].output if out}

            for idx in list(upgradable):
                node = nodes[idx]

                producer_ok = True
                if node.op_type in self.ENCODING_FIXED_OPS:
                    for inp in node.input:
                        upper = producer.get(inp)
                        if upper is not None and upper not in upgradable:
                            producer_ok = False
                            break

                consumer_ok = True
                for out in node.output:
                    if not out:
                        continue

                    for c in consumers.get(out, []):
                        consumer = nodes[c]
                        if consumer.op_type not in self.ENCODING_FIXED_OPS:
                            continue

                        for inp in consumer.input:
                            if producer.get(inp) is not None and inp not in upgraded:
                                consumer_ok = False
                                break

                        if consumer_ok is False:
                            break

                    if consumer_ok is False:
                        break

                if producer_ok is False or consumer_ok is False:
                    upgradable.discard(idx)
                    changed = True

        activation_names = [out for idx in sorted(upgradable) for out in nodes[idx].output if out]

        if len(upgradable) < len(middle):
            print(f"[QnnHybridQuantGen] {len(middle) - len(upgradable)} region nodes kept at global bitwidth.")

        return activation_names

    def generate_hybrid_quantization_overrides(self, tmp_onnx_path:str) -> str|None:
        """
        生成 0.6.1 overrides（只写激活的位宽/类型）。

        Returns:
            overrides_path: overrides JSON 路径，失败时 None (str|None)
        """

        try:
            model = onnx.load_model(tmp_onnx_path)
            activation_names = self._collect_target_tensors(model)
        except Exception as e:
            print(f"[QnnHybridQuantGen] Error: {e}")
            return None

        hq = self.hybrid_quantization
        encoding = {"bitwidth": hq['act_bitwidth'], "dtype": hq['dtype']}

        if hq['dtype'] == 'int' and hq['act_quant_schema'] is not None:
            if hq['act_quant_schema'] == 'symmetric':
                encoding['is_symmetric'] = "true"

            else:
                encoding['is_symmetric'] = "false"

        overrides = {
            "version": "0.6.1",
            "activation_encodings": {name: [dict(encoding)] for name in activation_names},
            "param_encodings": {},
        }

        overrides_path = Path(tmp_onnx_path).with_name("quantization_overrides.json")
        with open(overrides_path, 'w', encoding='utf-8') as f:
            json.dump(overrides, f, indent=4)

        print(f"[QnnHybridQuantGen] Hybrid quantization overrides generated: {len(activation_names)} tensors.")

        return str(overrides_path)


class QnnAimetConnector:
    """
    AIMET 量化路径连接器
    量化路径：AIMET 校准量化 -> 导出 QDQ ONNX -> qairt-converter 直接转量化 DLC（跳过 qairt-quantizer）
    """

    def __init__(self, converter:'OnnxToQNN', htp_arch_config:str|None=None):
        self.converter = converter

        original_onnx_path = self.converter.model_path
        aimet_work_dir = self.converter.tmp_work_dir / "aimet_qdq"
        sanitize_model_name = sanitize_name(original_onnx_path.stem)
        quantized_model_path = aimet_work_dir / f"{sanitize_model_name}_qdq.onnx"
        dataset_path = self.converter.dataset_path

        from onnx_aimet_quant import AimetOnnxQuantizer
        self.quantizer = AimetOnnxQuantizer(str(original_onnx_path), quantized_model_path, dataset_path, htp_arch_config, aimet_work_dir)

    def current_hybrid_config(self) -> tuple[list[list[str]], str]:
        hybrid_subgraphs = None
        hybrid_bitwidth = "w8a16"

        converter_hybrid_quantizer = self.converter.hybrid_quantizer
        if converter_hybrid_quantizer is not None:
            hybrid_subgraphs = converter_hybrid_quantizer.hybrid_subgraphs
            hybrid_bitwidth = converter_hybrid_quantizer.hybrid_bitwidth
    
        return hybrid_subgraphs, hybrid_bitwidth

    @staticmethod
    def reorder_qdq_input_chains_by_graph_order(qdq_model_path:str) -> str:
        """
        按 graph.input 顺序重排 QDQ 输入消费链（原地保存，仅调节点顺序、不改数值）。

        Args:
            qdq_model_path: QDQ ONNX 路径（原地重排保存）。

        Returns:
            str: 重排后的 QDQ ONNX 路径（与入参相同）。
        """
        model = onnx.load_model(qdq_model_path)
        graph = model.graph
        input_names = [i.name for i in graph.input]
        init_names = {init.name for init in graph.initializer}
        real_inputs = [n for n in input_names if n not in init_names]
        if len(real_inputs) < 2:
            return qdq_model_path

        model = reorder_onnx_nodes_by_input(model, 5, aggressive=True)
        model = reorder_onnx_nodes_by_output(model, 10, aggressive=True)

        onnx.checker.check_model(model, full_check=True)
        onnx.save_model(model, qdq_model_path)
        print(f"[QnnAimetConnector] Reordered QDQ input chains to match graph input order: {real_inputs} (aggressive)")
        return qdq_model_path

    def convert(self, mean_rgb:list, std_rgb:list, normalize_model:bool) -> tuple[dict, str, str]:
        """
        Args:
            onnx_model_info: ONNX 模型信息（get_onnx_model_info 产出，含 inputs 等）。
            mean_rgb / std_rgb: 每个输入的 RGB 归一化参数（精度分析用）。
            set_input_order: 输入布局，'nhwc'/'nchw'（校准 .raw 的布局解释）。
        """
        converter = self.converter

        # 混合量化实时读取 converter.hybrid_quantizer（兼容 do_hybrid_quantization
        # 1.
        hybrid_subgraphs, hybrid_bitwidth = self.current_hybrid_config()
        if hybrid_subgraphs:
            self.quantizer.do_hybrid_quantization(hybrid_subgraphs, hybrid_bitwidth)

        # 2
        if converter.custom_calibration_data_path is not None:
            self.quantizer.use_custom_calibration_data(converter.custom_calibration_data_path)

        # 3.
        qdq_path, enc_path = self.quantizer.convert(mean_rgb, std_rgb, normalize_model, export_encodings=True)
        modified_model_path = self.quantizer.modified_model_path
        onnx_model_info = self.quantizer.onnx_model_info

        converter.file_or_dir_to_clean.append(qdq_path)
        converter.file_or_dir_to_clean.append(enc_path)

        # 3.5
        self.reorder_qdq_input_chains_by_graph_order(qdq_path)

        return onnx_model_info, modified_model_path, qdq_path



class OnnxToQNN:
    def __init__(self, model_path:str, qnn_model_path:str, dataset_path:str|None=None, target_platform:str='qcs6490'):
        """
        Initialize the ONNX to QNN converter.

        Args:
            model_path (str): Path to the input ONNX model file that needs to be converted.

            qnn_model_path (str): Path where the converted QNN model file will be saved.

            dataset_path (str | None): Path to a text file containing the custom calibration dataset.
                - Each line in the text file should represent a path to a image or .npy file.
                - If the model has multiple inputs, the paths in each row should be separated by spaces.
                
                - The .npy calibration data must be preprocessed to match the original onnx model's input dimensions and format.
                - The data must be saved in .npy format using np.save().

                - Default is None. no quantization will be performed.

            target_platform (str): Target platform for the QNN model.
                - Available options: "qcs6490", "qcs8550", "qcs9075", "SC8280X".
                - Default: 'qcs6490'.
        """

        self.model_path = Path(model_path).resolve()
        self.qnn_model_path = Path(qnn_model_path).resolve()

        self.dataset_path = dataset_path
        if self.dataset_path is not None:
            self.dataset_path = Path(dataset_path).resolve()

        self.target_platform = target_platform
        self.architecture_dict = {
            "qcs6490": {"dsp_arch": "v68", "soc_id": 35},
            "qcs8550": {"dsp_arch": "v73", "soc_id": 66},
            "qcs9075": {"dsp_arch": "v73", "soc_id": 77},
            "SC8280X": {"dsp_arch": "v68", "soc_id": 37},
        }

        if target_platform not in self.architecture_dict.keys():
            raise ValueError(f"Invalid target platform: {target_platform}. Available options: {self.architecture_dict.keys()}")

        current_dir = Path(__file__).resolve().parent # 获取当前文件所在目录的绝对路径
        sanitize_model_name = sanitize_name(self.model_path.stem)
        qairt_path = current_dir / 'qairt'
        self.tmp_work_dir = current_dir / f"tmp/{sanitize_model_name}_to_qnn"
        self.tmp_onnx_path = self.tmp_work_dir / f"{sanitize_model_name}.onnx"

        # 版本号间隔较大，依赖目录名排序即可：字典序最大的即最新版本
        self.qnn_sdk_dir = max(
            (d for d in qairt_path.iterdir() if d.is_dir()),
            key=lambda d: d.name,
        )
        QAIRTScript.set_sdk_root(self.qnn_sdk_dir)
        print(f"[OnnxToQNN] Selected latest QAIRT SDK version dir: {self.qnn_sdk_dir}")

        self.quantize_args:dict[str, str|int|bool|None] = {
            'param_quant_method': 'min-max',
            'act_quant_method': 'min-max',
            'bitwidth': 'w8a8',
            'bias_bitwidth': None,
            'param_quant_schema': None,
            'act_quant_schema': None,
            'use_cle_algorithm': False
        }

        self.custom_calibration_data_path = None
        self.accuracy_analyzer = None
        self.hybrid_quantizer = None
        self.aimet_connector = None
        # self.onnx_model_info:dict[str, list[dict[str, list[int|str]]]]|None = None
        self.file_or_dir_to_clean = []

    def set_quantization_method(self, param_quant_method:str='min-max', act_quant_method:str='min-max', bitwidth:str='w8a8',
                                bias_bitwidth:int|None=None, param_quant_schema:str|None=None, act_quant_schema:str|None=None,
                                use_cle_algorithm:bool=False):
        """
        Configure quantization parameters for the model.

        Args:
            param_quant_method (str): Quantization method for model parameters (weights).
                - Available options: 'min-max', 'sqnr', 'percentile', 'mse', 'entropy'.
                - Default: 'min-max'.

            act_quant_method (str): Quantization method for activations.
                - Available options: 'min-max', 'sqnr', 'percentile', 'mse', 'entropy'.
                - Default: 'min-max'.

            bitwidth (str): Quantization bitwidth configuration in format 'w<W>a<A>', 
                where W is weight bitwidth and A is activation bitwidth.
                - Available options: 'w4a8', 'w4a16', 'w8a8', 'w8a16', 'w16a16'.
                - Default: 'w8a8'.

            bias_bitwidth (int | None): Bitwidth for bias quantization.
                - Available options: 8, 32.
                - Default: None (qairt-quantizer default).

            param_quant_schema (str | None): Parameter(weight) quantization schema.
                - Available options: 'asymmetric', 'symmetric', 'unsignedsymmetric'.
                - Default: None (qairt-quantizer default).

            act_quant_schema (str | None): Activation quantization schema.
                - Available options: 'asymmetric', 'symmetric', 'unsignedsymmetric'.
                - Default: None (qairt-quantizer default).
                
            use_cle_algorithm (bool): Whether to use the Cross Layer Equalization algorithm for quantization.
        """

        if param_quant_method not in ['min-max', 'sqnr', 'percentile', 'mse', 'entropy']:
            raise ValueError('param_quantization_method must be one of min-max, sqnr, percentile, mse, entropy')
        
        if act_quant_method not in ['min-max', 'sqnr', 'percentile', 'mse', 'entropy']:
            raise ValueError('act_quantization_method must be one of min-max, sqnr, percentile, mse, entropy')
        
        if bitwidth not in ['w4a8', 'w4a16', 'w8a8', 'w8a16', 'w16a16']:
            raise ValueError('bitwidth must be one of w4a8, w4a16, w8a8, w8a16, w16a16')
        
        if bias_bitwidth is not None and bias_bitwidth not in [8, 32]:
            raise ValueError('bias_bitwidth must be 8 or 32 (or None to not pass --bias_bitwidth)')

        if param_quant_schema is not None and param_quant_schema not in ['asymmetric', 'symmetric', 'unsignedsymmetric']:
            raise ValueError('param_quant_schema must be one of asymmetric, symmetric, unsignedsymmetric or None')
        
        if act_quant_schema is not None and act_quant_schema not in ['asymmetric', 'symmetric', 'unsignedsymmetric']:
            raise ValueError('act_quant_schema must be one of asymmetric, symmetric, unsignedsymmetric or None')
        
        self.quantize_args['param_quant_method'] = param_quant_method
        self.quantize_args['act_quant_method'] = act_quant_method
        self.quantize_args['bitwidth'] = bitwidth
        self.quantize_args['bias_bitwidth'] = bias_bitwidth
        self.quantize_args['param_quant_schema'] = param_quant_schema
        self.quantize_args['act_quant_schema'] = act_quant_schema
        self.quantize_args['use_cle_algorithm'] = use_cle_algorithm

        print(f"[OnnxToQNN] Quantization method set to: quant_method: {self.quantize_args}")

    def use_custom_calibration_data(self, custom_calibration_data_path:str):
        """
        Args:
            custom_calibration_data_path (str): Path to a text file containing the custom calibration dataset.
                - Each line in the text file should represent a path to image or .raw file.
                - If the model has multiple inputs, the paths should be separated by spaces.
                
                - The calibration data must be preprocessed to match the target qnn model's input dimensions with float32 data type.
                - The preprocessing of calibration data MUST be identical to the preprocessing used for model
                  inference, including resize, color order, layout/transpose, dtype conversion, and normalization.
                - If the model input requires normalization, the calibration data MUST also be normalized using the same mean/std values.
                
                - Example: If the target qnn model's input shape is [1, 224, 224, 3](n,h,w,c), 
                the images must be preprocessed to match this shape before being converted to .raw format.
                ```
                resized_image = cv2.resize(image, (224, 224)) # (h,w,c)
                float_image = resized_image.astype(np.float32) # convert to float32
                normalized_image = (float_image - means) / stds # normalize
                batched_image = np.expand_dims(tranposed_image, axis=0) # (n,h,w,c)
                np.float32(batched_image).tofile('image.raw')
                ```
        """

        self.custom_calibration_data_path = Path(custom_calibration_data_path).resolve()
        print(f"[OnnxToQNN] Custom calibration dataset path set to: {self.custom_calibration_data_path}")

    def do_hybrid_quantization(self, custom_hybrid:list[list[str, str]], bitwidth:str='w8a16', act_quant_schema:str|None=None):
        """
        Args:
            custom_hybrid (list[list[str]], optional): A list of onnx node's input and output pair specifying the custom hybrid quantization settings.
                - Each inner list contains two strings representing the input name and output name of a subgraph in the ONNX model.
                - All nodes between the specified input and output will be quantized using the bit-width specified by `bitwidth`,
                - while nodes outside these subgraphs will follow the original quantization settings.
                - To apply hybrid quantization to multiple subgraphs, provide multiple pairs in the list,
                e.g., [[input_name1, output_name1], [input_name2, output_name2]].
                - Defaults to None.

            bitwidth (str, optional): The quantization bit-width configuration applied to the subgraphs specified by `custom_hybrid`.
                - "w8a16": 8-bit weight and 16-bit activation quantization.
                - "w16a16": 16-bit weight and 16-bit activation quantization.
                - "f16": FP16 (16-bit floating point) quantization.
                - "f32": FP32 (32-bit floating point), i.e., no quantization.
                - When `custom_hybrid` is provided, nodes within the specified subgraphs are quantized according to this setting,
                  while nodes outside these subgraphs retain the original quantization settings.
                - Defaults to "w8a16".

            act_quant_schema (str | None): The symmetry scheme to inject for activation quantization, either 'asymmetric' or 'symmetric'.
                - If None (default), `is_symmetric` will not be written.
                - Defaults to None.
        """

        self.hybrid_quantizer = QnnHybridQuantGen(custom_hybrid, bitwidth, act_quant_schema)

    def set_use_aimet(self, quant_method:str='tf_enhanced', bitwidth:str="w8a8", param_quant_schema:str='symmetric', act_quant_schema:str='asymmetric',
                      use_cle_algorithm:bool=False):
        """
        Args:
            quant_method (str): AIMET quantization scheme.
                - Available options: 'min_max', 'tf_enhanced', 'percentile'.
                - Aliases are also accepted: 'min-max'/'minmax'/'tf'/'tf-enhanced'.
                - Passing 'sequential_mse' (or 'sequential-mse') enables Sequential MSE,
                  which searches for and freezes the optimal weight encoding layer by layer
                  (default candidate count is 20; internally forces the 'min_max' scheme).

            bitwidth (str): Quantization bitwidth configuration in format 'w<W>a<A>',
                where W is weight bitwidth and A is activation bitwidth.
                - Available options: 'w4a8', 'w4a16', 'w8a8', 'w8a16', 'w16a16'.
                - Default: 'w8a8'.

            param_quant_schema (str): Parameter (weight) quantization schema.
                - Available options: 'asymmetric', 'symmetric', 'unsignedsymmetric'.
                - Default: 'symmetric'.

            act_quant_schema (str): Activation quantization schema.
                - Available options: 'asymmetric', 'symmetric', 'unsignedsymmetric'.
                - Default: 'asymmetric'.

            use_cle_algorithm (bool): Whether to enable the Cross-Layer Equalization (CLE) algorithm.
                - Default: False.
        """

        dsp_arch = self.architecture_dict[self.target_platform]["dsp_arch"]
        htp_arch_config = f"htp_{dsp_arch}"

        self.aimet_connector = QnnAimetConnector(self, htp_arch_config)
        self.aimet_connector.quantizer.set_quantization_method(quant_method, bitwidth, param_quant_schema, act_quant_schema, use_cle_algorithm)

    def set_do_accuracy_analysis(self, accuracy_analysis_picture_list:list[str]):
        """
        Args:
            accuracy_analysis_picture_list (list[str], optional): A list of image paths required for model accuracy analysis. 
                - Each element in the list should be a path to an image or npy. 
                - For models with a single input, provide a single image path. 
                - For models with multiple inputs, provide multiple image paths. Example: ['/home/xxx/1.jpg', '/home/xxx/2.jpg']
        """
        from accuracy_debugger import QnnAccuracyDebugger
        self.accuracy_analyzer = QnnAccuracyDebugger(self.tmp_work_dir, accuracy_analysis_picture_list)

        print(f"[OnnxToQNN] Accuracy analysis data list set as: {accuracy_analysis_picture_list}")


    def convert(self, mean_rgb:list[list[int|float,]]=[[0, 0, 0]], std_rgb:list[list[int|float,]]=[[1, 1, 1]], set_input_order:str='nhwc', normalize_model:bool=True):
        """
        Args:
            mean_rgb (list[list[int | float,]], optional): Mean values for RGB channels normalization.
                - Each inner list contains 3 values (R, G, B) representing the mean for each channel in one input.
                - If multiple inputs are provided, For example, [[123, 116, 103], [123, 116, 103]]
                - Defaults to [[0, 0, 0]] (no mean normalization).
                
            std_rgb (list[list[int | float,]], optional): Standard deviation values for RGB channels normalization.
                - Each inner list should contain 3 values (R, G, B) representing the standard deviation for each channel in one input.
                - Similar to mean_rgb, can provide multiple lists for multiple inputs.
                - Defaults to [[1, 1, 1]] (no standard deviation normalization).

            set_input_order (str, optional): Input order for the converted model. 'nhwc' or 'nchw'.
                - Defaults to 'nhwc'.

            normalize_model (bool, optional): Whether bake normalization node into model.
        """

        # 1. 初始化 QAIRT 环境（source envsetup.sh），失败则终止转换
        ret = self.run_env_script()
        if not ret:
            print("[OnnxToQNN] Error: QAIRT environment initialization failed (run_env_script failed), aborting conversion.")
            exit(1)

        # 2.
        self.tmp_work_dir.mkdir(exist_ok=True) # 确保模型工作目录存在

        # 3.
        #onnx_model_info = 

        quantization_overrides_path = None
        calibration_data_index_path = None
        if self.aimet_connector is None:
            onnx_model_info = self.modify_onnx_model(mean_rgb, std_rgb, normalize_model)
            calib_mean, calib_std = decide_calibration_norm(onnx_model_info, mean_rgb, std_rgb, normalize_model)
            input_onnx_path = self.tmp_onnx_path

            # 4.1 混合量化 overrides
            if self.hybrid_quantizer is not None:
                self.hybrid_quantizer.check_bitwidth_compatibility()
                quantization_overrides_path = self.hybrid_quantizer.generate_hybrid_quantization_overrides(self.tmp_onnx_path)

            # 4.2 校准数据
            if self.custom_calibration_data_path is None:
                calibration_data_index_path = self.generate_calibration_data(onnx_model_info, calib_mean, calib_std, set_input_order)
            else:
                calibration_data_index_path = self.custom_calibration_data_path

        else:
            # AIMET 2.x 量化路径：AIMET 量化出 QDQ ONNX
            onnx_model_info, tmp_onnx_path, qdq_path = self.aimet_connector.convert(mean_rgb, std_rgb, normalize_model)
            self.tmp_onnx_path = Path(tmp_onnx_path)
            input_onnx_path = qdq_path
            calib_mean, calib_std = decide_calibration_norm(onnx_model_info, mean_rgb, std_rgb, normalize_model)

        print(f"[OnnxToQNN] Model info: {onnx_model_info}")

        # 5.
        dlc_model_path = self.convert_onnx_model(input_onnx_path, onnx_model_info, set_input_order, quantization_overrides_path)
        if dlc_model_path is None:
            exit(1)

        # 6. 量化
        if calibration_data_index_path is not None: # and self.aimet_connector is None
            quantized_dlc_model_path = self.quantize_model(dlc_model_path, calibration_data_index_path)

        else:
            print("[OnnxToQNN] No calibration data provided, skipping quantization.")
            quantized_dlc_model_path = dlc_model_path


        # 7.
        config_path = self.write_config_file(quantized_dlc_model_path)

        # 8.
        ret = self.generate_context_binary_model(quantized_dlc_model_path, config_path)
        if not ret:
            exit(1)

        # 9. accuracy_analyze
        if self.accuracy_analyzer is not None and quantized_dlc_model_path is not None:
            if self.hybrid_quantizer is None and self.aimet_connector is None:
                golden_dlc_path = dlc_model_path
            else:
                # 混合量化时，精度分析的 golden 参考必须使用纯浮点 DLC：
                golden_dlc_path = self.convert_onnx_model(self.tmp_onnx_path, onnx_model_info, set_input_order, output_dlc_name=f"{self.tmp_onnx_path.stem}_golden")

            quantized_dlc_model_path = Path(quantized_dlc_model_path)

            # QAIRTAccuracyDebugger：直接用两个 DLC（FP32 golden + 量化 target）对比
            self.accuracy_analyzer.set_model_info(self.tmp_onnx_path, onnx_model_info, set_input_order)
            
            return_code = self.accuracy_analyzer.accuracy_analysis(
                golden_dlc_path=golden_dlc_path,
                target_dlc_path=quantized_dlc_model_path,
                mean_rgb=calib_mean, std_rgb=calib_std, # golden_dlc和quantized_dlc都是源于同一个onnx模型，都共同插入或不插入了归一化节点，所以归一化参数一致
            )

            if return_code == 0:
                print("[OnnxToQNN] Accuracy analysis completed successfully.")
            else:
                print("[OnnxToQNN] Accuracy analysis failed.")

    def clean(self):
        """
        Clean up the temporary files/directories generated by this conversion.
        """

        clean_files_or_dirs(self.file_or_dir_to_clean)

        if self.accuracy_analyzer:
            self.accuracy_analyzer.clean()


    def run_env_script(self):
        """按平台加载 QAIRT SDK 环境：Windows -> envsetup.ps1，Linux/Unix -> envsetup.sh。
        Windows 分支（x86_64 / ARM64）：dot-source bin/envsetup.ps1 并解析环境变量。
        Returns:
            bool: 环境加载成功返回 True，失败返回 False。
        """
        if sys.platform.startswith('win'): # Windows
            envsetup_script = self.qnn_sdk_dir / 'bin' / 'envsetup.ps1'
            powershell_exe = shutil.which('powershell') or shutil.which('pwsh')

            if platform.machine().lower() in ('amd64', 'x86_64'):
                arch = 'X86_64'
            else:
                arch = 'ARM64'

            # 同一 PowerShell 会话 dot-source envsetup.ps1（显式 -arch 避开 WMI 检测），
            # 再导出全部环境变量；[INFO]/[WARN] 日志在 ===QAIRT_ENV_START=== 之前，解析时跳过
            command = (
                f"& {{ . '{envsetup_script}' -arch {arch}; "
                f"Write-Output '===QAIRT_ENV_START==='; "
                f"Get-ChildItem Env: | ForEach-Object {{ \"{{0}}={{1}}\" -f $_.Name, $_.Value }} }}"
            )
            proc = subprocess.Popen([powershell_exe, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', command],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True, encoding='utf-8', errors='replace')
            stdout, stderr = proc.communicate()
            if proc.returncode != 0:
                print(f"[OnnxToQNN] Error executing envsetup.ps1: {stderr}")
                return False

            # 只解析 env 导出段（标记行之后），前面的 [INFO]/[WARN] 日志忽略
            env_block = stdout.split('===QAIRT_ENV_START===', 1)
            if len(env_block) != 2:
                print(f"[OnnxToQNN] Error parsing envsetup.ps1 output: {stdout}")
                return False

            env_to_parse = env_block[1]

        else: # Linux/Unix
            envsetup_script = self.qnn_sdk_dir / 'bin/envsetup.sh'
            print("[OnnxToQNN] Setting up QAIRT Linux environment...")
            command = ('qairt_env_script=$1; set --; source "$qairt_env_script" '
                       '&& printf "\\n===QAIRT_ENV_START===\\n" && env')
            proc = subprocess.Popen(
                ['/bin/bash', '-c', command, 'qairt-env', str(envsetup_script)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = proc.communicate()

            if proc.returncode != 0:
                print(f"[OnnxToQNN] Error executing script: {stderr.decode('utf-8')}")
                return False

            env_block = stdout.decode('utf-8').split('===QAIRT_ENV_START===', 1)
            if len(env_block) != 2:
                print("[OnnxToQNN] Error parsing envsetup.sh output: environment marker missing")
                return False
            env_to_parse = env_block[1]


        updates = dict(line.split('=', 1) for line in env_to_parse.splitlines() if '=' in line)
        if not sys.platform.startswith('win'):
            # 部分 SDK 的 envsetup.sh 固定选择 x86；工具和库必须匹配当前进程架构。
            arch = QAIRTScript.current_platform_arch()
            bin_dir, lib_dir = (self.qnn_sdk_dir / kind / arch for kind in ('bin', 'lib'))
            if not (bin_dir.is_dir() and lib_dir.is_dir()):
                print(f"[OnnxToQNN] SDK tools/libraries missing for {arch}")
                return False
            updates['PATH'] = os.pathsep.join([
                str(Path(sys.executable).parent), str(bin_dir),
                updates.get('PATH', os.environ.get('PATH', ''))])
            updates['LD_LIBRARY_PATH'] = os.pathsep.join([
                str(lib_dir), updates.get('LD_LIBRARY_PATH', os.environ.get('LD_LIBRARY_PATH', ''))])
        os.environ.update(updates)

        return True

    def modify_onnx_model(self, mean_rgb:list[list[int|float,]], std_rgb:list[list[int|float,]], normalize_model:bool) -> dict[str, list[dict]]:
        model = onnx.load_model(str(self.model_path))

        # 归一化
        if normalize_model:
            model = normalize_onnx_model(model, mean_rgb, std_rgb)

        model = reorder_onnx_nodes_by_input(model, 5)
        model = reorder_onnx_nodes_by_output(model, 10)

        onnx.checker.check_model(model, full_check=True)
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)

        # 复制ONNX文件到tmp目录
        onnx.save_model(model, str(self.tmp_onnx_path))
        self.file_or_dir_to_clean.append(self.tmp_onnx_path)
        print(f"[OnnxToQNN] Copied ONNX file to {self.tmp_onnx_path}")

        onnx_model_info = get_onnx_model_info(model)
        return onnx_model_info

    def convert_onnx_model(self, onnx_path:str, onnx_model_info:dict, set_input_order:str, quant_overrides_path:str|None=None, output_dlc_name:str|None=None) -> str|None:
        """
        Args:
            onnx_model_info (dict): 模型输入输出信息。
            set_input_order (str): 'nhwc' 或 'nchw'。
            quantization_overrides_path (str | None): QAIRT quantization_overrides JSON。
            output_dlc_name (str | None): 输出 DLC 文件名（不含后缀）。
            input_network_path (str | None): 输入 ONNX 路径；None 使用 self.tmp_onnx_path。
            is_quantized (bool): 输入是否为已量化(QDQ) ONNX。True 时不再追加
                --float_bitwidth（QDQ 模型自带编码），且未指定 output_dlc_name 时
                输出名自动带 _quantized 后缀（与 QAIRT 标准路径 quantize_model 一致）。
        """

        # input_network
        input_network_path = str(onnx_path)

        # output_path
        if output_dlc_name is not None:
            output_dlc_path = self.tmp_work_dir / f"{output_dlc_name}.dlc"
        else:
            output_dlc_path = self.tmp_work_dir / f"{Path(input_network_path).stem}.dlc"

        # desired_input
        layout_args = ""
        for input_info in onnx_model_info.get("inputs"): 
            input_name = input_info["name"]
            
            if set_input_order == 'nhwc': # 为每个输入添加源布局和目标布局参数
                layout_args += f' --source_model_input_layout "{input_name}" NCHW --desired_input_layout "{input_name}" NHWC'
                
            layout_args += f' --desired_input_color_encoding "{input_name}" rgb rgb'

        
        # quantization
        quant_args = ""
        if not self.dataset_path and not self.custom_calibration_data_path:
            quant_args += " --float_bitwidth 16"

        if quant_overrides_path:
            self.file_or_dir_to_clean.append(quant_overrides_path)

            quant_args += f" --quantization_overrides {quant_overrides_path}"

            if self.hybrid_quantizer is not None:
                hybrid_quantization_dict = self.hybrid_quantizer.hybrid_quantization
                if hybrid_quantization_dict["dtype"] == "float":
                    quant_args += f" --float_bitwidth {hybrid_quantization_dict['weights_bitwidth']}"

        extra_args = "--target_backend HTP --onnx_skip_simplification " # --onnx_summary' # --preserve_onnx_output_order

        # build command
        exe_qairt_converter = QAIRTScript.get_tool('qairt-converter')
        command = f"{exe_qairt_converter} --input_network {input_network_path} --output_path {output_dlc_path} {layout_args} {quant_args} {extra_args} "

        return_code = run_command(command, signature="[OnnxToQNN]")
        
        if return_code == 0:
            print("[OnnxToQNN] Convert onnx to qnn-dlc successful!")
            self.file_or_dir_to_clean.append(output_dlc_path)
            return output_dlc_path
        
        else:
            return None
        
    def generate_calibration_data(self, onnx_model_info:dict, calib_mean:list, calib_std:list, set_input_order:str) -> str:
        output_dir = self.tmp_work_dir / "calibration_data"
        output_dir.mkdir(parents=True, exist_ok=True)
        index_txt_path = str(self.tmp_work_dir / "calibration_data_index.txt")
        self.file_or_dir_to_clean.append(output_dir)

        dataset_preparator = DatasetPreparator(self.dataset_path, onnx_model_info)
        dataset_preparator.set_tensor_order(original_npy_order="nchw", target_tensor_order=set_input_order)
        dataset_preparator.save_datasets(output_dir, index_txt_path, calib_mean, calib_std, data_format=".raw")
        self.file_or_dir_to_clean.append(index_txt_path)

        print("[OnnxToQNN] Calibration data generation completed successfully!")
        return index_txt_path

    def quantize_model(self, dlc_model_path:str, calibration_data_index_path:str) -> str|None:
        dlc_model_file = Path(dlc_model_path) # input_dlc
        input_list_path = str(calibration_data_index_path) # input_list

        # output_dlc
        quantized_dlc_path = dlc_model_file.parent / f"{dlc_model_file.stem}_quantized.dlc"

        # quantization
        is_float_bitwidth, weights_bitwidth, act_bitwidth = parse_bitwidth(self.quantize_args['bitwidth'])

        quantize_args = f'--weights_bitwidth {weights_bitwidth} --act_bitwidth {act_bitwidth}'
        quantize_args += f' --param_quantizer_calibration {self.quantize_args["param_quant_method"]}'
        quantize_args += f' --act_quantizer_calibration {self.quantize_args["act_quant_method"]}'
        quantize_args += f' --use_per_channel_quantization'

        # 以下参数仅在显式指定(非 None)时追加，未指定使用 qairt-quantizer 默认值
        if self.quantize_args['bias_bitwidth'] is not None:
            quantize_args += f' --bias_bitwidth {self.quantize_args["bias_bitwidth"]}'
        if self.quantize_args['param_quant_schema'] is not None:
            quantize_args += f" --param_quantizer_schema {self.quantize_args['param_quant_schema']}"
        if self.quantize_args['act_quant_schema'] is not None:
            quantize_args += f" --act_quantizer_schema {self.quantize_args['act_quant_schema']}"
        if self.quantize_args["use_cle_algorithm"]:
            quantize_args += " --apply_algorithms cle"

        extra_args = f'--target_backend HTP'

        # build command
        exe_qairt_quantizer = QAIRTScript.get_tool('qairt-quantizer')
        command = f'{exe_qairt_quantizer} --input_dlc {dlc_model_path} --input_list {input_list_path} --output_dlc {quantized_dlc_path} {quantize_args} {extra_args}'

        with temporary_chdir(self.tmp_work_dir):
            return_code = run_command(command, signature="[OnnxToQNN]")

        self.file_or_dir_to_clean.append(self.tmp_work_dir / 'output')

        if return_code == 0:
            self.file_or_dir_to_clean.append(quantized_dlc_path)
            print("[OnnxToQNN] Model quantization completed successfully!")
            return quantized_dlc_path
        else:
            print("[OnnxToQNN] Error during model quantization.")
            return None

    def write_config_file(self, dlc_model_path:str) -> str:
        config_backend_path = str(self.tmp_work_dir / "config_backend.json")
        config_file_path = str(self.tmp_work_dir / "config_file.json")

        architecture_config = self.architecture_dict[self.target_platform]
        graph_name = Path(dlc_model_path).stem

        # 创建配置字典
        config_backend = {
            "graphs": [
                {
                    "graph_names": [graph_name],
                    "vtcm_mb": 0
                }
            ],
            "devices": [
                {
                    "dsp_arch": architecture_config["dsp_arch"],
                    "soc_id": architecture_config["soc_id"],
                }
            ]
        }


        # 平台适配：HTP 后端扩展库 Linux 为 libQnnHtpNetRunExtensions.so，
        if sys.platform.startswith('win'):
            shared_library = 'QnnHtpNetRunExtensions.dll'
        else:
            shared_library = 'libQnnHtpNetRunExtensions.so'

        config_file = {
            "backend_extensions": {
                "shared_library_path": shared_library,
                "config_file_path": config_backend_path
            }
        }

        # 将配置写入JSON文件
        with open(config_backend_path, 'w') as f:
            json.dump(config_backend, f, indent=4)  # indent=4 使输出格式化，更易读

        with open(config_file_path, 'w') as f:
            json.dump(config_file, f, indent=4)

        self.file_or_dir_to_clean.append(config_backend_path)
        self.file_or_dir_to_clean.append(config_file_path)
        
        print(f"[OnnxToQNN] Config file created at: {config_backend_path}")
        return config_file_path

    def generate_context_binary_model(self, quantized_dlc_model_path:str, config_path:str) -> bool:
        # model, backend
        if sys.platform.startswith('win'):
            model_lib, backend_lib = 'QnnModelDlc.dll', 'QnnHtp.dll'
        else:
            model_lib, backend_lib = 'libQnnModelDlc.so', 'libQnnHtp.so'

        # build command
        command = f'qnn-context-binary-generator --model {model_lib} --backend {backend_lib} --config_file {config_path}'
        command += f' --dlc_path {quantized_dlc_model_path} --output_dir {self.qnn_model_path.parent} --binary_file {self.qnn_model_path.stem}'

        with temporary_chdir(self.tmp_work_dir):
            return_code = run_command(command, signature="[OnnxToQNN]")

        if return_code == 0:
            print("[OnnxToQNN] Context binary generation completed successfully!")
            return True
        else:
            print("[OnnxToQNN] Error during context binary generation.")
            return False

