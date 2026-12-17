import re
import os
import sys
import json
import runpy
import shlex
import shutil
import subprocess
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import onnx
from onnx import helper, TensorProto


current_dir = Path(__file__).parent.resolve()
sys.path.append(str(current_dir))

from utils import clean_files_or_dirs, run_command, MultThreadExetutor, sanitize_name
from dataset_preprocess import DatasetPreparator
from accuracy_analysis_utils import build_onnx_tensor_graph, save_layer_accuracy_csv, load_layer_accuracy_csv, TensorViz, QuantEncoding
from draw_accuracy_analysis import plot_accuracy_summary, AccuracyGraph


class RknnAccuracyDebugger:
    """
    RKNN 精度分析调试器：读取精度分析文件（snapshot/error_analysis.txt）、
    用 matplotlib 可视化、并解析 ONNX 图结构以进行路径追踪。

    Attributes:
        tmp_work_dir (Path): 存放精度分析与中间产物的目录。
        tmp_model_path (Path): convert() 复制到 tmp 目录的模型副本，图结构分析的回退参考图。
        snapshot_dir (Path): RKNN 精度分析快照目录（snapshot/）。
        fused_model_path (Path): RKNN fuse 阶段 dump 到本目录的内部图，图结构分析的首选参考图。
    """

    def __init__(self, tmp_work_dir:str, tmp_model_path:str):
        self.tmp_work_dir = Path(tmp_work_dir).resolve()
        self.tmp_model_path = Path(tmp_model_path).resolve()

        self.snapshot_dir = self.tmp_work_dir / 'snapshot'
        self.fused_model_path = self.tmp_work_dir / 'check3_fuse_ops.onnx'

        self.tensor_viz:TensorViz = TensorViz()
        self.layer_encodings:dict[str, QuantEncoding] = {}

        self.file_or_dir_to_clean:list[str] = []
        self.file_or_dir_to_clean.append(self.snapshot_dir)

    def read_error_analysis(self) -> dict:
        """
        读取 RKNN 精度分析结果文件 (snapshot/error_analysis.txt) 并直接组装统一
        "层精度" dict（不再经 list[rows] 中转）。

        {layer_name: {'op_type': str|None,
                      'entire_cos'|'entire_euc'|'entire_mse': float|None,
                      'single_cos'|'single_euc': float|None}}
          - op_type: RKNN 自带算子类型（如 'Conv'、'LeakyRelu'）；
          - 数值键与 LAYER_ACC_KEYS 一致；RKNN 无 mse，entire_mse 恒 None；
          - 少数层（如部分 Concat）无数值，对应字段为 None。

        Raises:
            FileNotFoundError: 当结果文件不存在时。
        """

        error_analysis_path = self.snapshot_dir / 'error_analysis.txt'

        if not error_analysis_path.exists():
            raise FileNotFoundError(
                f"error_analysis.txt not found: {error_analysis_path}\n"
                "请先通过 set_do_accuracy_analysis() 启用精度分析并运行 convert() 生成结果。"
            )

        accuracy: dict[str, dict] = {}
        with open(error_analysis_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip()
                if not line:
                    continue
                # 跳过注释行、表头行和分隔线
                if line.startswith('#') or line.startswith('layer_name') or line.startswith('---'):
                    continue

                # 数据行格式: [OpType] layer_name   entire_cos | entire_euc   single_cos | single_euc
                if not line.startswith('['):
                    continue
                end_bracket = line.find(']')
                if end_bracket == -1:
                    continue
                op_type = line[1:end_bracket]
                rest = line[end_bracket + 1:].strip()

                # 匹配末尾的 4 个数值: cos | euc   cos | euc
                m = re.match(r'^(.*?)\s+([\d.]+)\s*\|\s*([\d.]+)\s+([\d.]+)\s*\|\s*([\d.]+)\s*$', rest)
                if m:
                    layer_name = m.group(1).strip()
                    entire_cos = float(m.group(2))
                    entire_euc = float(m.group(3))
                    single_cos = float(m.group(4))
                    single_euc = float(m.group(5))
                else:
                    # 无数值的层（如部分 Concat 层）
                    layer_name = rest
                    entire_cos = entire_euc = single_cos = single_euc = None

                accuracy[layer_name] = {
                    'op_type': op_type,
                    'entire_cos': entire_cos, 'entire_euc': entire_euc, 'entire_mse': None,
                    'single_cos': single_cos, 'single_euc': single_euc,
                }

        print(f"Loaded {len(accuracy)} layers from {error_analysis_path}")
        return accuracy

    def extract_encodings(self, quant_tab:dict) -> int:
        """
        从 RKNN 构建期的 quant_tab 提取标量激活编码。

        Args:
            quant_tab: rknn_base.quantizer.quant_tab；逐层编码取 qmethod='layer'
                且 scale/zero_point 长度为 1 的项。

        Returns:
            count: 成功提取的编码数量。
        """

        self.layer_encodings = {}

        for name, item in quant_tab.items():
            encoding = QuantEncoding.rknn(item)
            if encoding is not None:
                self.layer_encodings[name] = encoding

        print(f"[RknnAccuracyDebugger] tensor encodings: {len(self.layer_encodings)} layer(s).")

        return len(self.layer_encodings)

    def collect_tensor_viz(self) -> dict|None:
        """
        从 snapshot 的 golden/simulator npy 成对采集所有层。

        编码优先使用 extract_encodings() 从 RKNN 构建期 quant_tab 提取的标量编码；
        缺失时按未知处理（页面显示 —）。
        只有 map_name_to_file.txt 与两侧 npy 目录都存在时才采集。

        Returns:
            payload: TensorViz payload dict；无法采集时返回 None。
        """

        map_path = self.snapshot_dir / 'map_name_to_file.txt'
        golden_dir = self.snapshot_dir / 'golden/npy'
        simulator_dir = self.snapshot_dir / 'simulator/npy'

        if not map_path.exists() or not golden_dir.is_dir() or not simulator_dir.is_dir():
            return None

        with open(map_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue

                layer_name = parts[0]
                if layer_name.endswith('_int8'):
                    continue

                npy_name = Path(parts[-1]).with_suffix('.npy').name
                golden_path = golden_dir / npy_name
                simulator_path = simulator_dir / npy_name
                if not golden_path.exists() or not simulator_path.exists():
                    continue

                try:
                    golden = np.load(golden_path)
                    quant = np.load(simulator_path)
                except Exception as exc:
                    print(f"[RknnAccuracyDebugger] Error: skip {layer_name}: {exc}")
                    continue

                if golden.size == 0 or golden.size != quant.size:
                    continue

                self.tensor_viz.capture(layer_name, golden, quant,
                                        self.layer_encodings.get(layer_name))

        if self.tensor_viz.is_empty():
            return None

        print(f"[RknnAccuracyDebugger] tensor viz: {len(self.tensor_viz)} layer(s), "
              f"{len(self.layer_encodings)} encoding(s) available.")

        return self.tensor_viz.payload()

    def render_combined_report(self, show:bool=True):
        """
        可视化 RKNN 精度分析结果（欧氏距离柱状图 + 余弦相似度折线图）。
        可视化 RKNN 精度分析网络图（Netron 风格 HTML）。

        数据 = read_error_analysis() 组装的统一"层精度" dict（含 RKNN 自带
        op_type）-> AccuracyGraph（onnx 构建/层图/Output 终端在其 __init__ 内
        完成一次）。RKNN 快照已含输入层，include_input=False；层名为 RKNN 内部图
        的张量名（未清洗），sanitize=False、layer_display 恒等，故结构参考图优先用
        fused_model_path，缺失时回退 tmp_model_path。
        """

        accuracy = self.read_error_analysis()
        if not accuracy:
            print("No data to plot.")
            return 

        save_path = self.tmp_work_dir / 'rknn_accuracy_analysis_summary.png'
        plot_accuracy_summary(accuracy, entire_val_color="orange", save_path=save_path)
        self.file_or_dir_to_clean.append(save_path)


        output_path = self.tmp_work_dir / 'rknn_graph_accuracy_analysis.html'
        graph_model_path = self.fused_model_path if self.fused_model_path.exists() else self.tmp_model_path
        self.collect_tensor_viz()

        viz = AccuracyGraph(
            accuracy,
            graph_model_path,
            output_path,
            sanitize=False,
            include_input=False,
            tensor_payload=self.tensor_viz.payload(),
        )
        html_path = viz.render(show=show)
        self.file_or_dir_to_clean.append(html_path)

    def clean(self):
        clean_files_or_dirs(self.file_or_dir_to_clean)




class QnnAccuracyDebugger:
    """基于 qnn-net-run --dlc_path --debug 的双 DLC 精度对比分析器（独立类）。

    直接用两个 DLC 作为材料（FP32 golden + 量化 target）：
      1) 各跑一次 qnn-net-run --dlc_path <dlc> --backend <lib> --input_list <raw列表> --debug，
         得到每层输出（Result_0/*.raw，文件名 = sanitized 张量名）；
      2) 按张量名匹配，手动计算 cosine / 绝对欧氏距离 ||x-y||2 / mse；
      3) 渲染 AccuracyGraph（HTML，cos+euc 双着色）+ plot_accuracy_summary（PNG）+ CSV。

    backend 选择（实测）：
      - Linux：FP32 -> CPU 后端，量化 -> HTP 后端（CPU 拒绝量化/16bit 图）；
      - Windows x86：两侧都 QnnCpu.dll（无 HTP 执行环境），故 single 不可用；
      - Windows ARM64：推理侧切原生 ARM64（见 _prepare_native_net_run）。
    """

    # WoA 上推理侧（net-run / ctx-gen）用的 SDK 子目录；转换侧仍是 x86 工具
    WIN_ARM64_ARCH = 'aarch64-windows-msvc'

    def __init__(self, tmp_dir:str, debugger_picture_list:list):
        self.tmp_dir = Path(tmp_dir).resolve()
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.working_dir = self.tmp_dir / 'qnn_accuracy_analysis'
        
        self.debugger_picture_list = [Path(p).resolve() for p in debugger_picture_list if Path(p).exists()]
        self.accuracy_csv_path = self.working_dir / 'qnn_accuracy_analysis_layers.csv'
        self.tensor_viz:TensorViz = TensorViz()
        
        if sys.platform.startswith('win'):
            # golden(FP32 全层 dump)走 CPU;量化推理/context-binary 只能走 HTP
            # (CPU 后端拒绝量化图且禁止 offline prepare)
            self.backend_lib_golden = "QnnCpu.dll"
            self.backend_lib_target = "QnnCpu.dll"
        else:
            self.backend_lib_golden = "libQnnCpu.so"
            self.backend_lib_target = "libQnnHtp.so"

        self.native_net_run: bool = False   # 推理侧是否已切原生 ARM64
        self.native_htp_config: Path | None = None   # 实测宿主 DSP 架构，不沿用部署目标 SoC

        self.onnx_model_info: dict = {}
        self.set_input_order:str = 'nhwc'
        self.exe_qairt_converter:str|None = None
        self.target_dlc_path: str | None = None   # 量化 DLC（画 DLC 视角网络图时反射候选）
        self.file_or_dir_to_clean: list[str] = [str(self.working_dir)]

    # ------------------------------------------------------------------
    # 模型信息 / 通用工具
    # ------------------------------------------------------------------

    def set_model_info(self, onnx_path:str, onnx_info:dict, set_input_order:str='nhwc'):
        """设置模型输入/输出信息（prepare_input_data 需要 inputs 的名称与形状）。"""
        self.onnx_path = Path(onnx_path).resolve()
        self.onnx_model_info = onnx_info
        self.set_input_order = set_input_order

    def prepare_input_data(self, calib_mean:list, calib_std:list) -> str:
        """根据 debugger_picture_list 与 ONNX 输入信息生成输入 raw 与 input_list。

        返回 input_list 文件路径（qnn-net-run 格式：每行一个样本，多输入用空格分隔）。
        """
        analysis_input_dir = self.working_dir / 'analysis_inputs'
        analysis_input_dir.mkdir(exist_ok=True)
        index_txt_path = self.working_dir / 'input_list.txt'

        dataset_lists = []
        dataset_lists.append(self.debugger_picture_list)

        dataset_preparator = DatasetPreparator(dataset_lists, self.onnx_model_info)
        dataset_preparator.set_tensor_order(original_npy_order="nchw", target_tensor_order=self.set_input_order)
        dataset_preparator.save_datasets(analysis_input_dir, index_txt_path, calib_mean, calib_std, data_format=".raw")

        print(f"[QAIRTAccuracyDebugger] input_list: {index_txt_path}")

        return str(index_txt_path)


    def _prepare_native_net_run(self):
        """WoA 上把推理侧切到原生 ARM64，其它平台原样返回。

        只切推理侧：converter/quantizer 只有 x86 版；而 16bit/fp16 的 DLC 在 x86 的
        qnn-net-run 上会卡死在 "Executing Graphs"，原生 ARM64 才能驱动 HTP。
        裸名工具按 PATH 决定架构，故只需前置 ARM64 的 bin/lib，另加 skel 搜索路径
        （ADSP_LIBRARY_PATH，缺了 DSP 打不开 session）。skel 按全部版本拼接：DLC 的
        编译目标与真机架构可以不一致，而它是搜索路径列表、名字自带版本号不冲突。
        """
        from onnx_to_qnn import QAIRTScript     # 惰性导入：见 QnnSdkTools.converter_script
        if not QAIRTScript.is_windows_arm64():
            return

        sdk_root = os.environ.get('QAIRT_SDK_ROOT')
        sdk = Path(sdk_root) if sdk_root else None
        bin_dir = sdk / 'bin' / self.WIN_ARM64_ARCH if sdk else None
        lib_dir = sdk / 'lib' / self.WIN_ARM64_ARCH if sdk else None
        if not (bin_dir and bin_dir.is_dir() and lib_dir.is_dir()):
            print(f"[QnnAccuracyDebugger] Windows ARM64 host but the SDK has no "
                  f"{self.WIN_ARM64_ARCH}; keeping the x86 net-run environment")
            return

        os.environ['Path'] = os.pathsep.join(
            [str(bin_dir), str(lib_dir), os.environ.get('Path', '')])

        skel_dirs = sorted((sdk / 'lib').glob('hexagon-v*/unsigned'))
        if skel_dirs:
            os.environ['ADSP_LIBRARY_PATH'] = os.pathsep.join(str(d) for d in skel_dirs)

        # 量化侧走 HTP（与 Linux 同策略）；golden 仍留在 CPU
        self.backend_lib_target = 'QnnHtp.dll'
        self.native_net_run = True
        print(f"[QnnAccuracyDebugger] native ARM64 net-run: {len(skel_dirs)} skel dirs, "
              f"target backend -> {self.backend_lib_target}")
        self._prepare_native_htp_config(bin_dir, lib_dir)

    def _prepare_native_htp_config(self, bin_dir: Path, lib_dir: Path) -> None:
        """检测实际 DSP 架构，避免 context 编译默认按 v68 拒绝 FP16 子图。"""
        self.native_htp_config = None
        validator = bin_dir / 'qnn-platform-validator.exe'
        if not validator.is_file():
            return
        config_dir = self.working_dir / 'native_htp'
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / 'validator').mkdir(exist_ok=True)
        try:
            probe = subprocess.run(
                [str(validator), '--backend', 'dsp', '--coreVersion',
                 '--targetPath', str(config_dir / 'validator')],
                capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=15, env=os.environ)
        except (OSError, subprocess.TimeoutExpired) as exc:
            (config_dir / 'validator.log').write_text(str(exc), encoding='utf-8')
            return
        output = (probe.stdout or '') + (probe.stderr or '')
        (config_dir / 'validator.log').write_text(output, encoding='utf-8')
        arch = re.search(r'Core Version of the backend DSP:\s*Hexagon Architecture V(\d+)',
                         output, re.IGNORECASE)
        if probe.returncode != 0 or arch is None:
            return
        dsp_arch = f'v{arch.group(1)}'
        backend_path = config_dir / 'backend.json'
        backend_path.write_text(json.dumps({'devices': [{'dsp_arch': dsp_arch}]}, indent=2),
                                encoding='utf-8')
        config_path = config_dir / 'config.json'
        config_path.write_text(json.dumps({'backend_extensions': {
            'shared_library_path': str(lib_dir / 'QnnHtpNetRunExtensions.dll'),
            'config_file_path': str(backend_path),
        }}, indent=2), encoding='utf-8')
        self.native_htp_config = config_path
        print(f"[QnnAccuracyDebugger] native HTP architecture: {dsp_arch}; "
              f"config: {config_path}")

    def run_qnn_net_run(self, dlc_path:str, backend_lib:str, input_list:str, output_dir:str, output_tensors:str="all") -> int:
        """执行 qnn-net-run --dlc_path <dlc> --backend <lib> --input_list --output_dir [--debug]。"""

        if sys.platform.startswith('win'):
            model_lib = 'QnnModelDlc.dll'
        else:
            model_lib = 'libQnnModelDlc.so'

        cmd = f'qnn-net-run --backend {backend_lib} --model {model_lib}'

        if output_tensors == "all":
            cmd += f' --debug --log_level warn'
        else:
            cmd += f' --set_output_tensors {output_tensors} --log_level warn'

        cmd += f' --dlc_path {dlc_path} --input_list {input_list} --output_dir {output_dir}'
        if self.native_htp_config and backend_lib == self.backend_lib_target:
            cmd += f' --config_file "{self.native_htp_config}"'

        log_path = Path(output_dir) / 'net-run.log'
        print(f"[QAIRTAccuracyDebugger] net-run {backend_lib}; log: {log_path}")
        return run_command(cmd, signature="[QAIRTAccuracyDebugger]", print_output=False,
                           log_path=log_path)

    # ------------------------------------------------------------------
    # 逐层 dump 工具（entire 与 single 共用）
    # ------------------------------------------------------------------

    @staticmethod
    def load_dump_dir(dump_dir) -> dict:
        """读 qnn-net-run --debug 的逐层 dump 目录 -> {sanitized 张量名: fp32 ndarray}。

        raw 文件名 = 张量名；按 fp32 读不出有限值时按 fp16 再读一次
        （hybrid / fp16 dump 的兜底）。
        """
        out = {}
        for p in Path(dump_dir).rglob('*.raw'):
            a32 = np.fromfile(str(p), dtype=np.float32)
            if not np.isfinite(a32).all() and p.stat().st_size % 2 == 0:
                out[p.stem] = np.fromfile(str(p), dtype=np.float16).astype(np.float32)
            else:
                out[p.stem] = a32
        return out

    def ensure_golden_dump(self, golden_dlc_path: str, input_list: str) -> Path:
        """确保 working_dir/golden_output 有 fp32 全图 dump（缺则补跑一次）。"""
        golden_dir = self.working_dir / 'golden_output'
        if not (golden_dir / 'Result_0').exists():
            print(f"[QAIRTAccuracyDebugger] golden dump not found, running golden once ...")
            golden_dir.mkdir(parents=True, exist_ok=True)
            ret = self.run_qnn_net_run(golden_dlc_path, self.backend_lib_golden,
                                       input_list, str(golden_dir))
            if ret != 0:
                raise RuntimeError(f"[QAIRTAccuracyDebugger] golden net-run failed: {ret}")
        return golden_dir

    def accuracy_analysis(self, golden_dlc_path: str, target_dlc_path: str,
                          mean_rgb: list = [[0, 0, 0]], std_rgb: list = [[1, 1, 1]]) -> int:
        """双 DLC 精度对比主入口（entire 累积 + single 单层同图显示）：

        1) entire：golden vs 量化 DLC 一次全量推理，逐层比较（累积误差）；
        2) single：手动逐层（全层、并行）——每层单独生成半量化 DLC
           （其余层 fp16 fallback）再推理，误差仅反映该层自身量化误差；
        3) 统计图 PNG：single 柱状 + entire 折线 + MSE；
        4) 网络图 HTML：节点按 entire_cos 着色，悬停显示 single/entire。

        Args:
            golden_dlc_path: FP32（未量化）DLC 路径。
            target_dlc_path: 量化 DLC 路径（同时作为 single 的层结构反射源）。
        """
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_native_net_run()          # WoA 上切原生 ARM64，须早于任何 net-run
        self.target_dlc_path = str(target_dlc_path)
        input_list = self.prepare_input_data(mean_rgb, std_rgb)

        # 1) entire（累积）——末尾 save_accuracy_analysis_csv 落盘
        self.entire_accuracy_analysis(golden_dlc_path, target_dlc_path, input_list)

        # 2) single（单层）——失败时退回 entire-only 渲染（不阻断既有流程）。
        #    成功则 save_accuracy_analysis_csv(kind='single') 追加到同一 CSV。
        #    Windows x86 无 HTP、single 必失败故跳过；WoA 已切原生 ARM64 则放行。
        fallback_entire_only = sys.platform.startswith('win') and not self.native_net_run

        if not fallback_entire_only:
            try:
                self.single_accuracy_analysis(golden_dlc_path, target_dlc_path, input_list)
            except Exception as exc:
                fallback_entire_only = True
                failure_log = self.working_dir / 'single_failures.log'
                try:
                    with failure_log.open('a', encoding='utf-8') as log:
                        log.write(f"\n[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
                                  f"SDK={os.environ.get('QAIRT_SDK_ROOT', '')}\n"
                                  f"golden={golden_dlc_path}\ntarget={target_dlc_path}\n"
                                  f"{traceback.format_exc()}")
                except OSError as log_exc:
                    print(f"[QAIRTAccuracyDebugger] cannot save single failure: {log_exc}")
                print(f"[QAIRTAccuracyDebugger] single-layer analysis skipped ({type(exc).__name__}: {exc}); "
                      f"fallback to entire-only report; log: {failure_log}")


        # 3) 渲染：从精度 CSV 读回（entire/single 已落盘），single 数据可用时输出
        #    entire+single 联合图；fallback(Windows 或 single 失败)时仅 entire 列 -> entire-only 图。
        self.render_combined_report()
        return 0

    def clean(self):
        clean_files_or_dirs(self.file_or_dir_to_clean)


    def entire_accuracy_analysis(self, golden_dlc_path:str, target_dlc_path:str, input_list:str):
        golden_dir = self.working_dir / 'golden_output'
        target_dir = self.working_dir / 'target_output'
        for d in (golden_dir, target_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)


        MultThreadExetutor.run_exetutor(self.run_qnn_net_run, golden_dlc_path, self.backend_lib_golden, input_list, str(golden_dir))
        MultThreadExetutor.run_exetutor(self.run_qnn_net_run, target_dlc_path, self.backend_lib_target, input_list, str(target_dir))

        ret_list = MultThreadExetutor.wait_and_close()
        if ret_list:
            if ret_list[0] != 0:
                raise RuntimeError(f"[QnnAccuracyDebugger] qnn-net-run golden DLC failed with code {ret_list[0]}")
            if ret_list[1] != 0:
                raise RuntimeError(f"[QnnAccuracyDebugger] qnn-net-run target DLC failed with code {ret_list[1]}")
        else:
            raise RuntimeError(f"[QnnAccuracyDebugger] qnn-net-run failed")

        # 读两个 Result_0 目录，按张量名（sanitized 文件名）匹配，算 cos/euc/mse
        gold = self.load_dump_dir(golden_dir)
        targ = self.load_dump_dir(target_dir)
        common = {n for n in gold if n in targ and gold[n].size == targ[n].size}
        # 优先按 ONNX 计算图顺序排序；不在图中的额外张量（如 hybrid 转换节点）排后面
        if self.onnx_path is not None:
            graph = build_onnx_tensor_graph(self.onnx_path, sanitize=True)
            order = [n for n in graph['order'] if n in common]
            order += sorted(common - set(order))
        else:
            order = sorted(common)
        print(f"[QAIRTAccuracyDebugger] matched layers: {len(order)}")

        # 编码精度采集：所有能对上的张量都采集；编码反射失败时按未知处理
        encodings:dict[str, QuantEncoding] = {}
        if self.target_dlc_path:
            try:
                entries = DlcV2EncodingExporter(self.target_dlc_path).to_dict().get('encodings', [])
                for entry in entries:
                    name = sanitize_name(entry.get('name', ''), collapse_underscores=False)
                    enc = QuantEncoding.qnn(entry)
                    if enc is not None:
                        encodings[name] = enc
            except Exception as exc:
                print(f"[QAIRTAccuracyDebugger] tensor viz encodings unavailable: {exc}")

        # 统一 dict：{层名: {entire_cos/euc/mse 有值, single 侧 None}}
        accuracy = {}
        for n in order:
            a, b = gold[n], targ[n]
            accuracy[n] = {
                'entire_cos': float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)),
                'entire_euc': float(np.linalg.norm(a - b)),
                'entire_mse': float(np.mean((a - b) ** 2)),
                'single_cos': None, 'single_euc': None,
            }
            self.tensor_viz.capture(n, a, b, encodings.get(n))

        self.save_accuracy_analysis_csv(accuracy, kind='entire')

    # ------------------------------------------------------------------
    # single：截断单算子实现（详见 QnnTruncatedAccuracyAnalysis）
    # ------------------------------------------------------------------

    def single_accuracy_analysis(self, golden_dlc_path: str, target_dlc_path: str,
                                 input_list: str, only_tensor_prefix=None):
        """手动逐层（layerwise == single）精度分析（默认全层、并行）。

        误差语义 = 官方 layerwise：整图其余部分浮点，仅该层量化 -> 误差仅反映
        该层自身的量化误差（非累积），对应报告的 single_euc / single_cos。

        实现 = QnnTruncatedAccuracyAnalysis（截断单算子管线；本类组合持有该
        分析器并复用 golden/候选/encodings/converter/ctx/net-run 工具）。

        整体失败（抛异常）时不自动退回整图半量化实现；accuracy_analysis 捕获
        后跳过 single，只输出 entire 报告。
        （旧整图半量化实现 QnnSingleAccuracyAnalysisFull 已归档到
        legacy/qnn_single_accuracy_analysis_full.py，不再参与现役流程。）

        Args:
            golden_dlc_path: FP32（未量化）DLC 路径（golden dump 缺则自动补跑）。
            target_dlc_path: 量化 DLC 路径（反射层结构 + 自动导出 v2 encodings）。
            input_list: qnn-net-run 输入列表。
            only_tensor_prefix: 只分析张量名以此前缀开头的层（str 或 tuple）。

        本方法不返回值：内部调 QnnTruncatedAccuracyAnalysis.run 拿到统一"层精度"
        dict（single 侧有值），save_accuracy_analysis_csv(kind='single') 落盘。
        """
        analyzer = QnnTruncatedAccuracyAnalysis(self, self.onnx_path)
        try:
            accuracy = analyzer.run(golden_dlc_path, target_dlc_path, input_list, only_tensor_prefix)
        finally:
            analyzer.save_stage_results()
        self.save_accuracy_analysis_csv(accuracy, kind='single')

    # ------------------------------------------------------------------
    # 精度结果 CSV（working_dir/qnn_accuracy_analysis_layers.csv）
    # ------------------------------------------------------------------

    def save_accuracy_analysis_csv(self, accuracy: dict, kind: str = 'entire') -> str:
        """把一轮精度结果（统一 dict）merge 写入 accuracy_csv_path。

        实现见模块级 save_layer_accuracy_csv；kind='entire' 重建骨架并写
        entire 三列，kind='single' 在既有骨架上更新/追加 single 两列。
        """
        return save_layer_accuracy_csv(self.accuracy_csv_path, accuracy, kind)

    def load_accuracy_analysis_csv(self, accuracy_csv_path: str) -> dict:
        """读回精度 CSV -> 统一层精度 dict（实现见 load_layer_accuracy_csv）。"""
        return load_layer_accuracy_csv(accuracy_csv_path)

    # ------------------------------------------------------------------
    # 渲染：AccuracyGraph（HTML）与结果组织
    # ------------------------------------------------------------------

    def render_combined_report(self) -> None:
        """从精度 CSV（working_dir/qnn_accuracy_analysis_layers.csv）读回统一 dict 并渲染。

        entire / single 分析在各自末尾经 save_accuracy_analysis_csv 落盘；此处不再
        接收参数，直接读 CSV（统一 dict）后渲染（调试/重画时无需重跑 net-run 重算精度）。

        - CSV 含 entire 侧：以文件行序（entire 全集，ONNX 拓扑序）为 x 轴/图序；
        - CSV 含 single 侧：叠画 single 柱状 / 网络图 tooltip 显示单层精度；
        - 仅 single 无 entire：只画 single 统计图（entire 为空，网络图无法着色，跳过）。
        """
        accuracy = self.load_accuracy_analysis_csv(self.accuracy_csv_path)
        if not accuracy:
            raise RuntimeError(
                "[QAIRTAccuracyDebugger] accuracy CSV 不存在/为空，无法渲染；"
                "请先运行 accuracy_analysis()/entire_accuracy_analysis() 生成 "
                f"{self.accuracy_csv_path}")

        has_entire = any(r.get('entire_cos') is not None for r in accuracy.values())
        has_single = any(r.get('single_cos') is not None for r in accuracy.values())

        plt_path = Path(self.tmp_dir / 'qnn_accuracy_analysis_summary.png')
        plot_accuracy_summary(accuracy, entire_val_color="blue", save_path=plt_path)
        self.file_or_dir_to_clean.append(str(plt_path))

        # 网络图：需要 entire 作节点着色；仅 single（无 entire）时跳过
        if self.onnx_path is not None and has_entire:
            self.draw_network_analysis(accuracy)

    def draw_network_analysis(self, accuracy: dict, show: bool = True,
                              dlc_candidates: list[dict] | None = None) -> dict:
        """基于统一"层精度" dict 渲染 AccuracyGraph（Netron 风格 HTML）。

        onnx 图构建 / 层图 / Input·Output 终端全部收敛到 AccuracyGraph.__init__
        完成图解析。QNN 视角默认用 DLC：节点全集 = 量化 DLC 候选层
        （精度缺失层照画，None）、op_type = DLC 反射类型、连线 = DLC io_tensors；
        Input/Output 终端取 DLC IR 图边界（graph_io_tensors，排除权重/常量）；
        dlc_candidates 未传时自动从 self.target_dlc_path 反射（无该路径则退回
        ONNX 视角）。

        Args:
            accuracy: 统一层精度 dict（schema 见 LAYER_ACC_KEYS 注释）。
            show: 渲染后是否自动打开浏览器。
            dlc_candidates: 可选；量化 DLC layer_candidates() 产物。None 时若
                self.target_dlc_path 存在则自动反射，否则 ONNX 视角。

        Returns:
            data: AccuracyGraph 内部数据结构（rows/inputs/outputs）。
        """
        if self.onnx_path is None:
            raise ValueError("[QAIRTAccuracyDebugger] draw_network_analysis needs onnx_path")
        output_path = self.tmp_dir / 'qnn_graph_accuracy_analysis.html'

        dlc_io = None
        if dlc_candidates is None and self.target_dlc_path:
            try:
                exporter = DlcV2EncodingExporter(self.target_dlc_path)
                dlc_candidates = exporter.layer_candidates()
                dlc_io = exporter.graph_io_tensors()   # 图边界（排除权重/常量）
            except Exception as exc:
                print(f"[QAIRTAccuracyDebugger] DLC candidate reflect failed, fallback onnx view: {exc}")
                dlc_candidates = None
                dlc_io = None

        viz = AccuracyGraph(
            accuracy,
            self.onnx_path,
            output_path,
            sanitize=True,
            include_input=True,
            layer_display=lambda g, k: g['tensors'].get(k, k),
            dlc_candidates=dlc_candidates,
            dlc_io=dlc_io,
            tensor_payload=self.tensor_viz.payload(),
        )
        html_path = viz.render(show=show)
        self.file_or_dir_to_clean.append(html_path)
        return viz.data


# ============ QNN SDK 工具 / DLC 反射 / 逐层分析（与 RKNN 侧无关的 QNN 分区） ============

class QnnSdkTools:
    """QAIRT 环境、数据类型和 SDK 命令执行工具，不持有模型或分析状态。"""

    # QNN 定点/浮点枚举名称映射为 NumPy dtype 名称。
    dtype_name_patterns = (
        (re.compile(r'UFIXED_POINT_(\d+)'), 'uint'),
        (re.compile(r'SFIXED_POINT_(\d+)'), 'int'),
        (re.compile(r'FLOAT_(\d+)'), 'float'),
    )

    # 按位宽识别 dump 类型，覆盖 8/16bit 定点和 FP16/FP32。
    numpy_dtype_of_qnn_dtype = {
        'float16': np.float16, 'float32': np.float32,
        'int8': np.int8, 'uint8': np.uint8,
        'int16': np.int16, 'uint16': np.uint16,
        'int32': np.int32, 'uint32': np.uint32,
    }

    converter_script_path = None  # 进程内只缓存脚本路径。

    @staticmethod
    def inject_pythonpath() -> None:
        """主进程内使用 qti 前，把 PYTHONPATH 里的 SDK python 目录并入 sys.path。

        os.environ 的 PYTHONPATH 只在解释器启动时读取，run_env_script 运行时
        注入的环境不会刷新已运行解释器的 sys.path。
        """

        for path_entry in os.environ.get('PYTHONPATH', '').split(os.pathsep):
            if path_entry and path_entry not in sys.path:
                sys.path.insert(0, path_entry)

    @classmethod
    def dtype_name(cls, qnn_data_type) -> str:
        """QNN_DATATYPE_* 枚举 -> 'uint8'/'int16'/'float32'；不匹配任何模式时原样返回枚举名。"""

        dtype_text = getattr(qnn_data_type, 'name', None) or str(qnn_data_type)

        for pattern, bit_prefix in cls.dtype_name_patterns:
            matched = pattern.search(dtype_text)
            if matched:
                return bit_prefix + matched.group(1)

        return dtype_text

    @classmethod
    def converter_script(cls) -> str:
        """qairt-converter 脚本绝对路径。

        get_tool 在 Windows 返回「解释器 + 脚本」两个带引号 token（Linux 只有一个），
        故按引号切分取最后一个；早先的 strip('"') 会把两者粘成非法路径。
        """

        if cls.converter_script_path is None:
            from onnx_to_qnn import QAIRTScript
            cls.converter_script_path = shlex.split(
                QAIRTScript.get_tool('qairt-converter'))[-1]

        return cls.converter_script_path

    @staticmethod
    def converter_argv(cut_onnx:str, out_dlc:str, ov_json:str, layout:list) -> list:
        """cut 图、单层 overrides 和布局参数合成 converter 参数列表。"""

        args = ['--input_network', cut_onnx, '--output_path', out_dlc,
                '--quantization_overrides', ov_json]
        args += layout
        args += ['--onnx_skip_simplification']

        return args

    @staticmethod
    def convert_one(job:tuple) -> tuple:
        """进程池 worker：转换一个 cut 图 -> 量化 DLC，返回 (SDK rc, 失败原因)。

        job = (cut_onnx, ov_json, layout, out_dlc)，路径为 str，布局为参数列表。
        runpy 让 worker 复用重模块；C 层直写 fd1/fd2，完整输出按层写入 converter.log。
        保持 staticmethod + 类名显式取工具：进程池按限定名 pickle 本函数。
        """

        cut, ov, layout, out_dlc = job
        QnnSdkTools.inject_pythonpath()
        script = QnnSdkTools.converter_script()
        argv = [script] + QnnSdkTools.converter_argv(cut, out_dlc, ov, layout)
        old_argv = sys.argv
        sys.argv = argv
        diagnostic, exception_trace = '', ''
        log_path = Path(out_dlc).parent / 'converter.log'

        try:
            with log_path.open('w+', encoding='utf-8', errors='replace') as tf:
                try:
                    saved_out, saved_err = os.dup(1), os.dup(2)
                    os.dup2(tf.fileno(), 1)
                    os.dup2(tf.fileno(), 2)

                    try:
                        runpy.run_path(script, run_name='__main__')
                    finally:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os.dup2(saved_out, 1)
                        os.dup2(saved_err, 2)
                        os.close(saved_out)
                        os.close(saved_err)
                finally:
                    tf.flush()

            rc = 0
        except SystemExit as e:
            rc = int(e.code or 0)
        except Exception as exc:
            diagnostic = f'{type(exc).__name__}: {exc}'
            exception_trace = traceback.format_exc()
            rc = None
        finally:
            sys.argv = old_argv

        if rc == 0:
            try:
                out = Path(out_dlc)
                if not out.is_file() or out.stat().st_size == 0:
                    diagnostic = 'converter returned success without a non-empty DLC'
                else:
                    out.with_suffix('.converted').touch()  # 池崩丢失 Future 后仍可凭成功回执恢复。
            except OSError as exc:
                diagnostic = f'cannot mark converted DLC: {exc}'

        status = 'ok'
        if diagnostic or rc:
            status = 'failed'

        try:
            with log_path.open('a', encoding='utf-8') as log:
                log.write(f'\nconverter rc={rc}; status={status}\n')
                if diagnostic:
                    log.write(diagnostic + '\n')

                if exception_trace:
                    log.write(exception_trace)
        except OSError:
            pass  # 转换和完成标记已确认，附属日志失败不撤销有效产物。

        return rc, diagnostic

    @staticmethod
    def convert_one_isolated(job:tuple) -> tuple:
        """隔离子进程转换一个 cut 图 -> (SDK rc, 失败原因)；仅在池崩后补跑少量层时用。

        与 convert_one 的区别：每层开全新进程（放弃引擎复用），因为 worker 的
        0xC0000005 会连带杀掉同进程里后续的层，独立进程只损失该层、可重试。
        job 含义同 convert_one；环境用 os.environ（x86 转换侧）。
        """

        cut, ov, layout, out_dlc = job
        argv = ([sys.executable, QnnSdkTools.converter_script()]
                + QnnSdkTools.converter_argv(cut, out_dlc, ov, layout))
        proc = subprocess.run(argv, env=os.environ, capture_output=True, text=True,
                              errors='replace')
        tail = ((proc.stderr or '') + (proc.stdout or '')).strip()
        rc, reason = proc.returncode, ''
        out = Path(out_dlc)
        if rc == 0 and (not out.is_file() or out.stat().st_size == 0):
            reason = 'converter returned success without a non-empty DLC'

        try:
            (Path(out_dlc).parent / 'converter_retry.log').write_text(
                f'{subprocess.list2cmdline(argv)}\n{tail}\nconverter rc={rc}\n{reason}\n',
                encoding='utf-8')
        except OSError:
            pass  # 日志写入失败不撤销 SDK 已确认的有效 DLC。

        return rc, reason

    @staticmethod
    def run_qairt_context_binary_generator(dlc_path:str, bin_path:str, output_dir:str,
                                           output_tensors:str=None, graph_name:str=None,
                                           print_output:bool=True, *, native_config=None) -> int:
        """将混合精度 DLC 编译成 context binary，日志保存在输出目录。"""

        if sys.platform.startswith('win'):
            model_lib, backend_lib = 'QnnModelDlc.dll', 'QnnHtp.dll'
        else:
            model_lib, backend_lib = 'libQnnModelDlc.so', 'libQnnHtp.so'

        # SDK 自行添加 .bin；先去后缀，避免得到 quant.bin.bin。
        bin_stem = bin_path.removesuffix('.bin')
        cmd = f'qnn-context-binary-generator --model {model_lib} --backend {backend_lib} --log_level error'
        cmd += f' --dlc_path {dlc_path} --binary_file {bin_stem} --output_dir {output_dir}'
        if native_config:
            cmd += f' --config_file "{native_config}"'

        if output_tensors:
            if graph_name:
                output_tensors = f'{graph_name}:{output_tensors}'

            cmd += f' --set_output_tensors "{output_tensors}"'

        return run_command(cmd, signature="[QAIRTAccuracyDebugger]", print_output=print_output,
                           log_path=Path(output_dir) / 'ctx.log')

    @staticmethod
    def run_qnn_net_run_bin(bin_path:str, backend_lib:str, input_list:str, output_dir:str,
                            print_output:bool=True, *, native_config=None) -> int:
        """加载 context binary 执行，完整日志保存为 net-run.log。"""

        cmd = f'qnn-net-run --retrieve_context {bin_path} --backend {backend_lib}'
        cmd += f' --input_list {input_list} --output_dir {output_dir} --log_level error'
        if native_config:
            cmd += f' --config_file "{native_config}"'

        return run_command(cmd, signature="[QAIRTAccuracyDebugger]", print_output=print_output,
                           log_path=Path(output_dir) / 'net-run.log')


class DlcV2EncodingExporter:
    """读取一份 DLC 的量化编码、候选层和元数据；每个文件新建 reader。"""

    # 仅缓存 SDK 模块和编码常量；每个实例独立持有 reader 与 IR 图。
    modeltools_module = None      # qti.aisw.dlc_utils.modeltools
    ir_graph_module = None        # qti.aisw.converters.common.ir_graph

    def __init__(self, dlc_path, reader=None):
        """打开量化 DLC 并读取 IR 图；reader 可注入（测试用），默认建 IrDlcReader。"""

        modeltools, _ = self._ensure_sdk()
        # reader 持续持有原生图的资源，不能只留下 get_ir_graph() 的返回值。
        self._reader = reader or modeltools.IrDlcReader()
        self._reader.open(str(dlc_path))
        self._ir_graph = self._reader.get_ir_graph()
        if self._ir_graph is None:
            raise ValueError(f"Failed to read IR graph from DLC: {dlc_path}")

    @classmethod
    def _ensure_sdk(cls):
        """惰性导入 qti 模块（首次调用时执行一次），并缓存编码类型常量。"""

        if cls.ir_graph_module is None:
            QnnSdkTools.inject_pythonpath()
            from qti.aisw.dlc_utils import modeltools
            from qti.aisw.converters.common import ir_graph
            cls.modeltools_module, cls.ir_graph_module = modeltools, ir_graph
            # encoding.type 判定常量（QNN_QUANTIZATION_ENCODING_*）缓存到类上，
            # 避免逐张量经模块属性查找
            cls._ENC_SCALE_OFFSET = ir_graph.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET
            cls._ENC_BW_SCALE_OFFSET = ir_graph.QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET
            cls._ENC_AXIS_SCALE_OFFSET = ir_graph.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET
            cls._ENC_BW_AXIS_SCALE_OFFSET = ir_graph.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET

        return cls.modeltools_module, cls.ir_graph_module

    @classmethod
    def _encoding_values(cls, enc) -> dict:
        """提取原始 scale、zp、axis，保留 QNN 的负 offset 约定。"""

        et = enc.type
        name = getattr(et, 'name', None) or str(et)
        out = {}
        if et in (cls._ENC_AXIS_SCALE_OFFSET, cls._ENC_BW_AXIS_SCALE_OFFSET) or 'AXIS_SCALE_OFFSET' in name:
            es = enc.axisEncInfo.encInfos
            out['scale'] = [x.scale for x in es]
            out['axis'] = enc.axisEncInfo.axis
            if not all(x.offset == 0 for x in es):
                out['zp'] = [x.offset for x in es]
        elif et in (cls._ENC_SCALE_OFFSET, cls._ENC_BW_SCALE_OFFSET) or 'SCALE_OFFSET' in name:
            out['scale'] = enc.encInfo.scale
            if enc.encInfo.offset != 0:
                out['zp'] = enc.encInfo.offset
        else:
            raise ValueError(f"unsupported encoding type: {et}")

        return out

    def to_dict(self) -> dict:
        """返回 {"version": "2.0.0", "encodings": [...]} 字典。"""

        encodings = []
        supported = (self._ENC_SCALE_OFFSET, self._ENC_BW_SCALE_OFFSET,
                     self._ENC_AXIS_SCALE_OFFSET, self._ENC_BW_AXIS_SCALE_OFFSET)

        for tensor in self._ir_graph.get_tensor_map().values():
            if not tensor.is_quantizable():
                continue

            encoding = tensor.get_encoding()
            if encoding.type not in supported:  # V2 严格校验，只有 tiny meta 允许编码缺失。
                raise ValueError(f"unsupported encoding type: {encoding.type}")

            values = self._encoding_values(encoding)
            entry = {'output_dtype': QnnSdkTools.dtype_name(tensor.data_type()),
                     'name': tensor.name(), 'y_scale': values['scale']}
            if 'zp' in values:
                entry['y_zero_point'] = values['zp']

            if 'axis' in values:
                entry['axis'] = values['axis']

            encodings.append(entry)

        return {'version': '2.0.0', 'encodings': encodings}

    def dump(self, out_json:str, data:dict|None=None) -> str:
        """保存 V2 编码；传入已读取的数据避免重复遍历原生图。"""

        if data is None:
            data = self.to_dict()

        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        print(f"exported {len(data['encodings'])} encodings -> {out_json}")

        return out_json

    def layer_candidates(self) -> list[dict]:
        """每个 op 的每个输出各有一个候选；保留 op_name 与显式 inputs/outputs。

        io_tensors 范围与官方 subgraph_snooper 的 overrides 一致：Conv2d 取
        input+weight+bias+output，Prelu 取 input+coeff+output，Concat 取各输入激活+output。
        """

        candidates = []

        for op in self._ir_graph.get_ops():
            outs = [t.name() for t in op.outputs()]
            if not outs:
                continue

            ins = [t.name() for t in op.inputs()]
            op_type = str(getattr(op.type, 'name', op.type))

            for out in outs:
                candidates.append({
                    'tensor': out, 'op_type': op_type, 'op_name': getattr(op, 'name', '') or '',
                    'inputs': ins, 'outputs': outs,
                    'io_tensors': ins + outs,
                })

        return candidates

    def graph_io_tensors(self) -> dict:
        """IR 图声明的 {'inputs','outputs'} 张量名（权重/偏置等静态张量不在其中）。

        精度图的 Input/Output 终端必须用它：用"未被任何 op 产出的候选输入"反推
        会把 TF 的 `.../kernel:0`、converter hoist 常量（`*_hoist_0231`）误判成图输入。
        """

        input_tensors = list(self._ir_graph.get_input_tensors_to_graph())
        output_tensors = list(self._ir_graph.get_output_tensors_of_graph())

        meta = {}
        for tensor in input_tensors + output_tensors:
            try:
                meta[tensor.name()] = {
                    'dtype': QnnSdkTools.dtype_name(tensor.data_type()),
                    'dims': list(tensor.dims()),
                }
            except Exception:
                pass  # 单个张量元信息异常不影响边界名单。

        return {
            'inputs': [t.name() for t in input_tensors],
            'outputs': [t.name() for t in output_tensors],
            'meta': meta,
        }

    def tiny_meta(self) -> dict:
        """读取图边界和张量 dtype/dims/编码，单个张量编码异常不影响其余元数据。"""

        def boundary(getter):
            try:
                return [{'name': tensor.name(), 'dims': list(tensor.dims()),
                         'dtype': QnnSdkTools.dtype_name(tensor.data_type())}
                        for tensor in getattr(self._ir_graph, getter)()]
            except Exception:
                return []

        inputs = boundary('get_input_tensors_to_graph') or boundary('get_input_tensors')
        outputs = boundary('get_output_tensors_of_graph') or boundary('get_output_tensors')
        tensors = {}

        for name, tensor in self._ir_graph.get_tensor_map().items():
            entry = {'dtype': QnnSdkTools.dtype_name(tensor.data_type()), 'dims': list(tensor.dims())}

            try:
                entry.update(self._encoding_values(tensor.get_encoding()))
            except Exception:
                pass  # 未知或损坏编码只丢弃编码信息，保留 dtype/dims。

            tensors[name] = entry

        return {'inputs': inputs, 'outputs': outputs, 'tensors': tensors}

    @classmethod
    def write_tiny_meta(cls, dlc_path:str, meta:dict|None=None, out_json:str|None=None) -> str:
        """保存元数据；已读取时传 meta，否则为该文件新建 reader。"""

        out = Path(dlc_path).with_suffix('.tiny_meta.json')
        if out_json:
            out = Path(out_json)

        if meta is None:
            meta = cls(dlc_path).tiny_meta()

        with open(out, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=1)

        return str(out)

    @classmethod
    def write_tiny_meta_batch(cls, dlcs_json:str) -> int:
        """批量导出元数据，单个文件失败后继续；每个文件使用独立 reader。"""

        with open(dlcs_json, 'r', encoding='utf-8') as f:
            dlcs = json.load(f)['dlcs']

        for dlc in dlcs:
            try:
                cls.write_tiny_meta(dlc)
            except Exception as exc:
                print(f'[tinydlc-batch] failed {dlc}: {type(exc).__name__}: {exc}')

        return 0


class QnnTruncatedAccuracyAnalysis:
    """从完整 ONNX 截取 DLC 算子对应子图，分析该层自身的量化误差。

    复用 dbg 的整图 FP32 Golden、后端和工作目录，依次完成准备、转换、元数据、
    context 编译、FP32 feed、推理和比较。融合算子可能覆盖多个 ONNX 节点，
    切图以共同激活边界为准；single 指标不包含上游层的量化误差。
    """

    # converter 进程池复用引擎；补跑每层独立进程，其余阶段使用线程池。
    stage_max_workers = dict(converter=8, converter_retry=8, ctx=8, feed=8, net_run=8)

    # 布局不规范的产出算子：其输出的张量若被当作 cut 图输入，converter 的布局
    # 推断会二次置换（详见 subgraph_boundary 注释），故不能作为子图边界。
    noncanonical_layout_producers = ('Reshape', 'Transpose', 'Flatten', 'Squeeze',
                                     'Unsqueeze', 'Slice', 'Gather', 'Split', 'Expand')

    def __init__(self, dbg:QnnAccuracyDebugger, onnx_path):
        """保存依赖；每轮共享数据由 _collect_run_context 初始化。"""

        self.dbg = dbg
        self.onnx_path = None
        if onnx_path:
            self.onnx_path = Path(onnx_path)

        self._context = {}
        self.stage_results = []

    def run(self, golden_dlc_path:str, target_dlc_path:str, input_list:str,
            only_tensor_prefix=None) -> dict:
        """执行截断单算子逐层分析，返回统一"层精度" dict（single 侧有值、entire 侧占位 None）。

        单层分析不产出 single_mse。这里不做降级：整体失败就抛异常，由调用方
        （QnnAccuracyDebugger.accuracy_analysis）捕获后只输出 entire 报告。
        """

        dbg = self.dbg
        self._context = {}
        self.stage_results = []
        if self.onnx_path is None:
            raise ValueError("QnnTruncatedAccuracyAnalysis needs onnx_path "
                               "(QnnAccuracyDebugger(..., onnx_path=...))")

        golden_dir = dbg.ensure_golden_dump(golden_dlc_path, input_list)
        golden = dbg.load_dump_dir(golden_dir)
        if not golden:
            raise RuntimeError(f"[QAIRTAccuracyDebugger] golden dir empty: {golden_dir}")

        print(f"[QAIRTAccuracyDebugger] golden layers: {len(golden)}")

        layers = self._collect_run_context(
            target_dlc_path, input_list, golden, only_tensor_prefix)
        tasks = self._prepare_all_layers(layers)
        tasks = self._stage_converter(tasks)
        tasks = self._stage_meta(tasks)
        tasks = self._stage_context_binary(tasks)
        tasks = self._stage_feed_and_netrun(tasks)

        return self._collect_results(tasks, total=len(layers))

    def _collect_run_context(self, target_dlc_path:str, input_list:str,
                             golden:dict, only_tensor_prefix) -> list:
        """反射层候选（按前缀/golden 过滤）+ 导出 v2 encodings + 输入映射 + 全图 dims。

        模型输入名取 ONNX graph.input 顺序（= prepare_input_data 写 raw 的顺序），
        input_list 首样本按序对应每个输入，多输入模型不写死 input0。
        图索引、编码和输入映射集中保存在本轮上下文，不传入 converter 进程池。
        """

        self.stage_results = []
        self._context = ctx = {
            'golden': golden,
            'input_order': str(getattr(self.dbg, 'set_input_order', 'nhwc')).lower(),
            'dlc_inputs': {}, 'onnx_shapes': {}, 'dims_nchw': {},
        }

        # 同一 DLC 只打开一次；取完普通 Python 数据后不再保留 SDK 图句柄。
        exporter = DlcV2EncodingExporter(target_dlc_path)
        candidates = exporter.layer_candidates()
        encodings = exporter.to_dict()
        self.dbg.working_dir.mkdir(parents=True, exist_ok=True)
        exporter.dump(self.dbg.working_dir / f'{Path(target_dlc_path).stem}_encoding.json', encodings)
        ctx['encoding_by_name'] = {e.get('name'): e for e in encodings['encodings']}

        for candidate in candidates:
            ctx['dlc_inputs'].setdefault(candidate['tensor'], candidate['inputs'])

        layers = candidates
        if only_tensor_prefix:
            layers = [c for c in layers if c['tensor'].startswith(only_tensor_prefix)]

        layers = [c for c in layers if self._sanitize_name(c['tensor']) in golden]
        print(f"[QAIRTAccuracyDebugger] candidate layers to analyze: {len(layers)}")

        full_m = onnx.load(str(self.onnx_path))
        ctx['onnx_model'] = full_m
        ctx['onnx_nodes'] = {out: node for node in full_m.graph.node for out in node.output}
        ctx['onnx_initializers'] = {tensor.name: tensor for tensor in full_m.graph.initializer}

        for v in (list(full_m.graph.value_info) + list(full_m.graph.input)
                  + list(full_m.graph.output)):
            if v.type.tensor_type.HasField('shape'):
                dims = [d.dim_value if d.HasField('dim_value') else None
                        for d in v.type.tensor_type.shape.dim]
                ctx['onnx_shapes'][v.name] = dims
                # 静态四维缓存只由有效条目更新，动态/其它 rank 不覆盖旧的静态形状。
                if len(dims) == 4 and all(d is not None for d in dims):
                    ctx['dims_nchw'][v.name] = dims

        input_names = [tensor.name for tensor in full_m.graph.input]

        with open(input_list, 'r', encoding='utf-8') as f:
            tokens = f.readline().split()

        if len(tokens) != len(input_names):
            raise RuntimeError(
                f"[QAIRTAccuracyDebugger] input_list raw count ({len(tokens)}) != "
                f"model inputs ({len(input_names)}): {input_names}")

        ctx['input_raw_by_name'] = dict(zip(input_names, tokens))

        return layers

    def _prepare_all_layers(self, layers:list) -> list:
        """逐层准备：样本目录只用纯序号 001..，张量名只出现在输出 raw 文件名一次。

        把张量名嵌进绝对路径会超 ~260 字符，深层长名层 qnn-net-run 写文件失败
        （rc17）。一层都准备不出来时直接抛错，不让后续阶段空转。
        """

        dbg = self.dbg
        samples_dir = dbg.working_dir / 'truncated'   # 001/002/... 直接放这里
        samples_dir.mkdir(parents=True, exist_ok=True)

        def prepare(info):
            info['sdir'].mkdir(parents=True, exist_ok=True)
            prepared = self._trunc_prepare_layer(info)
            if prepared is None:
                return self._stage_result(info, 'prepare', status='skipped',
                                          reason='no ONNX output or usable input boundary')

            return self._stage_result(prepared, 'prepare')

        results = [self._call_stage(prepare, dict(layer, sdir=samples_dir / f'{i + 1:03d}'),
                                   'prepare') for i, layer in enumerate(layers)]
        infos = self._finish_stage(results)
        print(f"[QAIRTAccuracyDebugger] truncated prepared layers: {len(infos)}")
        if not infos:
            raise RuntimeError("[QAIRTAccuracyDebugger] truncated: no layer prepared")

        return infos

    def _stage_converter(self, infos:list) -> list:
        """按完成顺序更新进度，按输入顺序返回成功层。

        进程内复用 converter 引擎；池崩后凭完成标记保留产物，缺失层独立补跑。
        """

        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool
        import tqdm as _tqdm

        # 数字目录会被下一轮复用，不能把旧 DLC 或旧完成标记当成本轮产物。
        ready, cleanup_results = [], []

        for info in infos:
            try:
                out = info['sdir'] / 'quant.dlc'

                for path in (out, out.with_suffix('.converted'), *(info['sdir'] / name
                             for name in ('comparison.json', 'converter.log', 'converter_retry.log'))):
                    path.unlink(missing_ok=True)

                ready.append(info)
            except OSError as exc:
                cleanup_results.append(self._stage_result(info, 'converter', reason=str(exc)))

        self._finish_stage(cleanup_results)
        infos = ready
        if not infos:
            return []

        jobs = [(str(info['sdir'] / 'cut.onnx'), str(info['sdir'] / 'overrides.json'),
                 info['layout'], str(info['sdir'] / 'quant.dlc')) for info in infos]

        results = [None] * len(jobs)
        pool_aborted = False

        try:
            with ProcessPoolExecutor(max_workers=self.stage_max_workers['converter']) as pool:
                try:
                    idx_of = {pool.submit(QnnSdkTools.convert_one, job): idx
                              for idx, job in enumerate(jobs)}

                    with _tqdm.tqdm(total=len(jobs), desc='single[trunc 1/3 converter]',
                                    unit='it', ncols=110, file=sys.stderr) as bar:
                        for future in as_completed(idx_of):
                            idx = idx_of[future]

                            try:
                                rc, reason = future.result()
                                results[idx] = self._stage_result(infos[idx], 'converter', rc=rc, reason=reason)
                            except BrokenProcessPool:
                                raise
                            except Exception:
                                results[idx] = self._exception_result(infos[idx], 'converter')

                            bar.update(1)
                except BrokenProcessPool:
                    # Windows/Python 3.10 的满管道可能堵住池退出；关读端使发送线程结束。
                    if sys.platform == 'win32':
                        reader = getattr(getattr(pool, '_call_queue', None), '_reader', None)
                        if reader is not None:
                            reader.close()

                    raise
        except BrokenProcessPool:
            pool_aborted = True

        def _produced(layer_info:dict) -> bool:
            out = layer_info['sdir'] / 'quant.dlc'

            try:
                return out.is_file() and out.stat().st_size > 0
            except OSError:
                return False

        # rc 未知时还需 worker 的完成标记；非空的半截 DLC 不代表转换成功。
        def _converted(idx:int) -> bool:
            if not _produced(infos[idx]):
                return False

            if results[idx] is None:
                return (infos[idx]['sdir'] / 'quant.converted').is_file()

            return results[idx]['status'] == 'ok'

        if pool_aborted:
            lost = [idx for idx in range(len(infos)) if not _converted(idx)]
            print(f"[QAIRTAccuracyDebugger] converter pool aborted; {len(lost)} layer(s) "
                  f"lost, retrying in isolated processes")

            for attempt in (1, 2):
                pending = [idx for idx in lost if not _converted(idx)]
                if not pending:
                    break

                retried = self._run_batch_progress(
                    self._retry_one_isolated, [infos[idx] for idx in pending], 'converter_retry',
                    f'single[trunc 1/3 conv retry {attempt}]',
                    max_workers=self.stage_max_workers['converter_retry'])

                for result in retried:
                    result['attempt'] = attempt

                self._finish_stage(retried)

                for idx, result in zip(pending, retried):
                    # 最终结论独立复制，不能覆盖各轮重试的 stage 和 attempt。
                    results[idx] = dict(result, stage='converter')
                    results[idx].pop('attempt', None)

        for idx, info in enumerate(infos):
            if results[idx] is None:
                reason = ''
                if not _converted(idx):
                    reason = 'worker exited without a completed DLC'

                results[idx] = self._stage_result(info, 'converter', reason=reason)
            elif results[idx]['status'] == 'ok' and not _produced(info):
                results[idx].update(status='failed', reason='DLC is missing or empty')

        return self._finish_stage(results)

    def _retry_one_isolated(self, info:dict) -> dict:
        """清除残留后独立补跑一层；失败日志落盘，由调用方汇报。"""

        out_path = info['sdir'] / 'quant.dlc'
        out_path.unlink(missing_ok=True)
        out_path.with_suffix('.converted').unlink(missing_ok=True)
        rc, reason = QnnSdkTools.convert_one_isolated(
            (str(info['sdir'] / 'cut.onnx'), str(info['sdir'] / 'overrides.json'),
             info['layout'], str(out_path)))

        return self._stage_result(info, 'converter_retry', rc=rc, reason=reason)

    def _stage_meta(self, converted_infos:list) -> list:
        """阶段B：读取 tiny meta 写回层任务，剔除读取失败项。"""

        import tqdm

        def read_meta(info):
            info['tiny_meta'] = None  # 重读失败时不能沿用旧元数据。
            dlc_path = info['sdir'] / 'quant.dlc'
            meta = DlcV2EncodingExporter(dlc_path).tiny_meta()

            try:
                DlcV2EncodingExporter.write_tiny_meta(dlc_path, meta)
            except OSError as exc:
                print(f'[QAIRTAccuracyDebugger] cannot save tiny metadata: {exc}')

            if not meta or not all(meta.get(key) for key in ('inputs', 'outputs', 'tensors')):
                raise ValueError('tiny DLC metadata has no inputs, outputs or tensors')

            for tensor in meta['inputs'] + meta['outputs']:
                if (tensor.get('name') not in meta['tensors'] or tensor.get('dims') is None
                        or any(d <= 0 for d in tensor['dims'])):
                    raise ValueError(f'invalid boundary tensor metadata: {tensor}')

            info['tiny_meta'] = meta
            return self._stage_result(info, 'meta')

        results = [self._call_stage(read_meta, info, 'meta') for info in tqdm.tqdm(
            converted_infos, desc='single[trunc meta]', unit='it', ncols=110,
            file=sys.stderr, disable=not converted_infos)]
        meta_ready_items = self._finish_stage(results)
        print(f"[QAIRTAccuracyDebugger] truncated meta ok: "
              f"{len(meta_ready_items)}/{len(converted_infos)} (in-process)")

        return meta_ready_items

    def _stage_context_binary(self, meta_ready_items:list) -> list:
        """阶段C：ctx binary（并行，子进程静默）。

        混合精度 DLC 含 Convert 节点，qnn-net-run 直接 --dlc_path 会在 composeGraphs
        报 "QNN_DEFINITION_IMPL_GENERATED tensor not supported as output for Convert"，
        必须先离线编译成 context binary 再 --retrieve_context 执行。
        """

        def _ctx(layer_info):
            bin_path = layer_info['sdir'] / 'quant.bin'
            bin_path.unlink(missing_ok=True)
            rc = QnnSdkTools.run_qairt_context_binary_generator(
                str(layer_info['sdir'] / 'quant.dlc'), str(bin_path),
                str(layer_info['sdir']), print_output=False,
                native_config=getattr(self.dbg, 'native_htp_config', None))
            reason = ''
            if rc == 0 and (not bin_path.is_file() or not bin_path.stat().st_size):
                reason = 'context binary is missing or empty'

            return self._stage_result(layer_info, 'ctx', rc=rc, reason=reason)

        return self._run_stage(_ctx, meta_ready_items, 'ctx', 'single[trunc 2/3 ctx]')

    def _stage_feed_and_netrun(self, ctx_ready_items:list) -> list:
        """阶段D 写 fp32 feed + 阶段E net-run --retrieve_context（并行）。

        feed 铁律：输入文件永远是 fp32，net-run 会按该张量编码自行量化定点输入，
        预量化成 uint8 会算出垃圾（详见 _trunc_write_feed）。
        """

        dbg = self.dbg

        # ---- 阶段D：feed（并行）----
        def _feed(layer_info):
            path = layer_info['sdir'] / 'input_list.txt'
            path.unlink(missing_ok=True)  # 写入失败时不能沿用旧列表。
            self._trunc_write_feed(layer_info)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError('input list is missing or empty')

            return self._stage_result(layer_info, 'feed')

        net_ready_items = self._run_stage(_feed, ctx_ready_items, 'feed', 'single[trunc feeds]')

        # ---- 阶段E：net-run（并行）----
        def _net(layer_info):
            run_dir = layer_info['sdir'] / 'quant_run'
            if run_dir.exists():
                # 只清本层生成的输出目录；拒绝沿链接删除到其它位置。
                if run_dir.resolve().parent != layer_info['sdir'].resolve():
                    raise ValueError(f'output directory escapes layer directory: {run_dir}')

                shutil.rmtree(run_dir)

            rc = QnnSdkTools.run_qnn_net_run_bin(
                str(layer_info['sdir'] / 'quant.bin'), dbg.backend_lib_target,
                str(layer_info['sdir'] / 'input_list.txt'), str(run_dir), print_output=False,
                native_config=getattr(dbg, 'native_htp_config', None))
            reason = ''
            if rc == 0 and not any(p.stat().st_size for p in (run_dir / 'Result_0').rglob('*.raw')):
                reason = 'no non-empty output in Result_0'

            return self._stage_result(layer_info, 'net-run', rc=rc, reason=reason)

        return self._run_stage(_net, net_ready_items, 'net-run', 'single[trunc 3/3 net-run]')

    def _collect_results(self, net_run_ok_items:list, total:int) -> dict:
        """阶段8：best-match 比对汇总成统一 dict；一层都没成功时抛错（single 视为失败）。"""

        accuracy = {}

        def compare(info):
            compared = self._trunc_compare(info)
            if compared is None:
                return self._stage_result(info, 'compare', reason='no finite output with matching dimensions')

            accuracy[compared['name']] = {
                'entire_cos': None, 'entire_euc': None, 'entire_mse': None,
                'single_cos': compared['cos'], 'single_euc': compared['euc'],
            }
            return self._stage_result(info, 'compare')

        self._finish_stage([self._call_stage(compare, info, 'compare') for info in net_run_ok_items])
        if not accuracy:
            raise RuntimeError("[QAIRTAccuracyDebugger] truncated: no layer succeeded")

        print(f"[QAIRTAccuracyDebugger] single(truncated) succeeded: "
              f"{len(accuracy)}/{total}")

        return accuracy

    def _stage_result(self, task, stage, *, rc=None, reason='', status=None) -> dict:
        """统一阶段状态；SDK rc 原样保留，异常或无 SDK 调用时为 None。"""

        log_name = {'converter': 'converter.log', 'converter_retry': 'converter_retry.log',
                    'ctx': 'ctx.log', 'net-run': 'quant_run/net-run.log'}.get(stage, f'{stage}.log')
        if not status:
            status = 'ok'
            if reason or rc not in (None, 0):  # rc=0 仍可能缺少有效产物。
                status = 'failed'

        return dict(task=task, stage=stage, rc=rc, reason=reason,
                    status=status, log_path=task['sdir'] / log_name)

    def _exception_result(self, task, stage) -> dict:
        result = self._stage_result(task, stage, reason=traceback.format_exc().strip().splitlines()[-1])

        try:
            with result['log_path'].open('a', encoding='utf-8') as log:
                log.write(traceback.format_exc() + '\n')
        except OSError as exc:
            result['reason'] += f'; log unavailable: {exc}'

        return result

    def _call_stage(self, fn, task, stage) -> dict:
        try:
            return fn(task)
        except Exception:
            return self._exception_result(task, stage)

    def _run_stage(self, fn, tasks:list, stage:str, desc:str) -> list:
        """执行普通线程阶段，记录结果并返回成功任务。"""

        results = self._run_batch_progress(
            fn, tasks, stage, desc, max_workers=self.stage_max_workers[stage.replace('-', '_')])

        return self._finish_stage(results)

    def _finish_stage(self, results:list) -> list:
        for result in results:
            # 诊断历史保存值快照，避免后续任务变化或重试覆盖早先记录。
            self.stage_results.append(dict(tensor=result['task']['tensor'],
                **{key: str(value) if isinstance(value, Path) else value
                   for key, value in result.items() if key != 'task'}))
            if result['status'] != 'ok':
                print(f"  [{result['stage']} {result['status']}] {result['task']['tensor']}: "
                      f"rc={result['rc']}; {result['reason']}; log: {result['log_path']}")

        return [result['task'] for result in results if result['status'] == 'ok']

    def save_stage_results(self):
        """保存本轮阶段诊断；写盘失败不影响已有精度结果。"""

        path = self.dbg.working_dir / 'stage_results.json'

        try:
            path.write_text(json.dumps(self.stage_results, ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError as exc:
            print(f'[QAIRTAccuracyDebugger] cannot save stage results: {exc}')

    # 单层准备、布局、喂数与比对。

    def subgraph_boundary(self, target_tensor:str) -> list:
        """目标 DLC op 的 ONNX 子图输入边界（官方 snooping 口径 + 布局规范约束）。

        官方口径：从目标 DLC op 的输入张量出发，张量只要在 ONNX 图里存在就是
        边界；仍是 DLC 内部张量（converter 融合/自造）则沿 DLC 图继续向上。
        因此切出的 ONNX 子图 = 被融合进该 DLC op 的算子集合（例：头部
        Conv+Transpose 融成 1 个 Conv2d），重新转换后算子结构与整图一致。

        额外约束（实测）：边界张量必须是"布局规范"的——产出它的 ONNX 算子不能
        是 Reshape/Transpose 等 shape 算子，且维数应为 4（模型输入除外）。否则
        cut 图把这些张量声明成 NCHW->NHWC 输入时，converter 会二次置换布局：
        - shape 算子产出（如 Transpose 输出）→ Reshape 展平顺序错乱（静默错值）；
        - 3D 张量喂 Concat/Softmax → layout_inferer 直接 IndexError（转换失败）。
        不满足就继续沿 DLC 链（优先）或 ONNX 产出链向上找规范张量。

        Returns: 边界张量名列表（去重）；空 = 该层无可用子图（跳过）。
        """

        ctx = self._context
        boundary:list[str] = []
        seen:set[str] = set()
        stack = list(ctx['dlc_inputs'].get(target_tensor, []))

        while stack:
            t = stack.pop()
            if t in seen:
                continue

            seen.add(t)
            node = ctx['onnx_nodes'].get(t)
            shape = ctx['onnx_shapes'].get(t)
            if t in ctx['input_raw_by_name'] or (node is not None
                    and node.op_type not in self.noncanonical_layout_producers
                    and (shape is None or len(shape) == 4)):
                boundary.append(t)
            elif t in ctx['dlc_inputs']:                 # DLC 自造/融合中间张量
                stack.extend(ctx['dlc_inputs'][t])
            elif node is not None:                       # 非规范 ONNX 中间张量
                stack.extend(node.input)

        return boundary

    def _trunc_prepare_layer(self, layer:dict) -> dict|None:
        """单层准备：按 DLC-op -> ONNX 子图映射切 cut ONNX + 生成单层 overrides。

        各阶段沿用此字典，后续只附加 tiny_meta；固定产物路径均从 sdir 派生。
        输出不在 ONNX 图或子图无输入边界（不可截断）时返回 None。
        """

        ctx = self._context
        tensor = layer['tensor']
        if tensor not in ctx['onnx_nodes'] and tensor not in ctx['input_raw_by_name']:
            print(f"[QAIRTAccuracyDebugger] skip (not an onnx tensor): {tensor}")
            return None

        acts = self.subgraph_boundary(tensor)
        if not acts:
            print(f"[QAIRTAccuracyDebugger] skip (no onnx subgraph input): {tensor}")
            return None

        sdir = layer['sdir']
        cut_onnx = sdir / 'cut.onnx'
        self.build_cut_onnx(cut_onnx, acts, tensor)
        ov_json = sdir / 'overrides.json'
        self.make_layer_override_json(layer['io_tensors'], ctx['encoding_by_name'], str(ov_json))

        return {'tensor': tensor, 'sdir': sdir, 'layout': self._trunc_layout_args(acts)}

    def _trunc_layout_args(self, acts:list) -> list:
        # 模型输入 source 跟随原始 raw 布局，其余激活 source 按 ONNX 的 NCHW。
        # converter 内部统一 desired NHWC，feed 再按 tiny meta 的实际形状重排。
        src_upper = 'NHWC'
        if self._context['input_order'] == 'nchw':
            src_upper = 'NCHW'

        args = []

        for a in acts:
            src = 'NCHW'
            if a in self._context['input_raw_by_name']:
                src = src_upper

            args.extend(['--source_model_input_layout', a, src, '--desired_input_layout', a, 'NHWC'])

        return args

    def _trunc_write_feed(self, info:dict) -> str:
        """按 tiny DLC 输入顺序写 fp32 feed，异常由阶段边界统一隔离。"""

        ctx = self._context
        qmeta, golden, dims_nchw = info['tiny_meta'], ctx['golden'], ctx['dims_nchw']
        feed_dir = info['sdir'] / 'feed'
        feed_dir.mkdir(parents=True, exist_ok=True)
        feed_raw_paths = []

        for input_index, tiny_dlc_input in enumerate(qmeta['inputs']):
            input_name, input_dims = tiny_dlc_input['name'], tiny_dlc_input['dims']
            target_dims_nchw = dims_nchw.get(input_name)
            # converter 已声明 desired NHWC；相等维度不能仅凭 shape 猜布局。
            target_layout = self.trunc_order_of(input_dims, target_dims_nchw, preferred_order='nhwc')
            if target_dims_nchw is not None and target_layout is None:
                raise ValueError(f'cannot resolve input layout for {input_name!r}: '
                                 f'{input_dims} vs {target_dims_nchw}')

            if input_name in ctx['input_raw_by_name']:
                feed_array = np.fromfile(ctx['input_raw_by_name'][input_name], dtype=np.float32)
                source_layout = ctx['input_order']
            else:
                # 中间激活直接使用全图 Golden 的 NHWC dump。
                feed_array = golden[self._sanitize_name(input_name)].astype(np.float32)
                source_layout = 'nhwc'

            if target_layout is not None and target_layout != source_layout:
                feed_array = self.trunc_arrange(feed_array, source_layout, target_layout, target_dims_nchw)

            if feed_array.size != int(np.prod(input_dims)) or not np.isfinite(feed_array).all():
                raise ValueError(f'invalid feed for {input_name!r}: {feed_array.size} vs {input_dims}')

            feed_raw_path = feed_dir / f'in{input_index}_{self._sanitize_name(input_name)}.raw'
            feed_array.astype(np.float32).tofile(str(feed_raw_path))  # 由 net-run 量化，不能预写整型。
            feed_raw_paths.append(str(feed_raw_path))

        input_list_path = info['sdir'] / 'input_list.txt'
        input_list_path.write_text(' '.join(feed_raw_paths) + '\n', encoding='utf-8')

        return str(input_list_path)

    def _trunc_compare(self, info:dict) -> dict|None:
        """best-match：该层 dump 出的候选数组与 golden 按两种布局比，取 cos 最大者。

        Returns: {'name','cos','euc'}；没有任何尺寸匹配的候选时 None（该层不产出）。
        """

        qmeta = info['tiny_meta']
        golden, dims_nchw = self._context['golden'], self._context['dims_nchw']
        target_tensor = info['tensor']
        golden_tensor_key = self._sanitize_name(target_tensor)
        golden_array = golden[golden_tensor_key]
        if not golden_array.size or not np.isfinite(golden_array).all():
            raise ValueError(f'Golden tensor is empty or non-finite: {target_tensor}')

        target_dims_nchw = dims_nchw.get(target_tensor)
        # 两种布局各算一次 cos：converter 可能给 cut 图输出补 transpose
        golden_references = {'direct': golden_array}
        if target_dims_nchw is not None and len(target_dims_nchw) == 4:
            golden_references['nchw'] = self.trunc_arrange(golden_array, 'nhwc', 'nchw',
                                                           target_dims_nchw)

        def load_dump_array(dump_path:Path):
            """dump 文件 -> fp32 数组。

            位宽按 tiny meta 的 dtype 判定（8/16bit 整型量化输出按其编码反量化）；
            位数与 dtype 不符时（net-run 常把量化张量以 fp32 落盘）退回按 fp32 读。
            """

            dump_bytes = dump_path.stat().st_size
            meta_tensor_name = tensor_names.get(dump_path.stem)
            if meta_tensor_name is None:
                meta_tensor_name = tensor_names.get(dump_path.stem.removesuffix('_native'))

            tensor_entry = {}
            if meta_tensor_name:
                tensor_entry = qmeta['tensors'].get(meta_tensor_name, {})

            tensor_dims = tensor_entry.get('dims')
            if tensor_dims is not None and int(np.prod(tensor_dims)) != golden_array.size:
                return None

            numpy_dtype = QnnSdkTools.numpy_dtype_of_qnn_dtype.get(tensor_entry.get('dtype'))
            if (numpy_dtype is not None
                    and dump_bytes == np.dtype(numpy_dtype).itemsize * golden_array.size):
                dump_array = np.fromfile(str(dump_path), dtype=numpy_dtype)
                if np.issubdtype(numpy_dtype, np.floating):
                    return dump_array.astype(np.float32), np.dtype(numpy_dtype).name, meta_tensor_name

                scale = tensor_entry.get('scale')
                if scale is None:
                    return None

                values = dump_array.astype(np.float64)
                scale = np.asarray(scale, dtype=np.float64)
                zero_point = np.asarray(tensor_entry.get('zp', 0), dtype=np.float64)
                if 'axis' in tensor_entry:
                    shape = tensor_entry.get('dims')
                    axis = int(tensor_entry['axis'])
                    if (not shape or not -len(shape) <= axis < len(shape)
                            or int(np.prod(shape)) != values.size):
                        raise ValueError(f'invalid per-axis shape for {meta_tensor_name!r}')

                    axis %= len(shape)
                    broadcast_shape = [1] * len(shape)
                    broadcast_shape[axis] = shape[axis]
                    if scale.size != shape[axis] or zero_point.size not in (1, shape[axis]):
                        raise ValueError(f'invalid per-axis encoding for {meta_tensor_name!r}')

                    values = values.reshape(shape)
                    scale = scale.reshape(broadcast_shape)
                    if zero_point.size != 1:
                        zero_point = zero_point.reshape(broadcast_shape)

                return (((values + zero_point) * scale).astype(np.float32).reshape(-1),
                        np.dtype(numpy_dtype).name, meta_tensor_name)

            if dump_bytes == 4 * golden_array.size:
                return np.fromfile(str(dump_path), dtype=np.float32), 'float32', meta_tensor_name

            return None

        best_cos, best_euc, best_match = -2.0, None, None
        run_dir = info['sdir'] / 'quant_run'
        # 一层只喂一个样本；固定扫描 Result_0，不混入其它样本的输出。
        dump_dir = run_dir / 'Result_0'
        tensor_names = {self._sanitize_name(name): name for name in qmeta['tensors']}

        for dump_path in sorted(dump_dir.rglob('*.raw')):
            loaded = load_dump_array(dump_path)
            if loaded is None:
                continue

            dump_array, dump_dtype, meta_tensor_name = loaded
            if not np.isfinite(dump_array).all():
                continue

            for layout_mode, golden_reference in golden_references.items():
                if dump_array.size != golden_reference.size:
                    continue

                cosine = float(np.dot(golden_reference, dump_array)
                               / (np.linalg.norm(golden_reference) * np.linalg.norm(dump_array) + 1e-12))
                if np.isfinite(cosine) and cosine > best_cos:
                    best_cos = cosine
                    best_euc = float(np.linalg.norm(golden_reference - dump_array))
                    best_match = {'file': str(dump_path.relative_to(run_dir)),
                                  'golden_layout': layout_mode,
                                  'dump_dtype': dump_dtype,
                                  'meta_dtype': qmeta['tensors'].get(meta_tensor_name, {}).get('dtype')}

        if best_cos < -1.5 or not np.isfinite(best_euc):
            print(f"[QAIRTAccuracyDebugger] output missing for {target_tensor}")
            return None
        # 保留现有 best-match 数值策略，逐层记录来源供 SDK/布局差异定位。
        try:
            (info['sdir'] / 'comparison.json').write_text(
                json.dumps({'tensor': target_tensor, 'match': best_match,
                            'cos': best_cos, 'euc': best_euc}, ensure_ascii=False, indent=2),
                encoding='utf-8')
        except OSError as exc:
            print(f"[QAIRTAccuracyDebugger] cannot save comparison for {target_tensor}: {exc}")

        return {'name': golden_tensor_key, 'cos': best_cos, 'euc': best_euc}

    def _sanitize_name(self, name:str) -> str:
        """张量名 -> 输出 raw 文件名（qnn-net-run: 非字母数字下划线统一替换为 '_'）。"""

        return sanitize_name(name, collapse_underscores=False)

    def make_layer_override_json(self, io_tensor_names:list, by_name:dict,
                                 out_json_path:str) -> str:
        """从共享编码索引复制本层条目，翻转零点后写 overrides；不修改共享编码。"""

        # y_zero_point 符号：AIMET 2.0.0 overrides 约定为正 offset（AIMET: Positive,
        # QNN: Negative），量化 DLC 直接导出的是 QNN 负值，需取反后才能喂 converter。
        out_encs = []

        for name in io_tensor_names:
            if name not in by_name:
                continue

            e = dict(by_name[name])
            if 'y_zero_point' in e:
                zero_point = e['y_zero_point']
                if isinstance(zero_point, list):
                    e['y_zero_point'] = [-1.0 * value for value in zero_point]
                else:
                    e['y_zero_point'] = -1.0 * zero_point

            out_encs.append(e)

        out = {'version': '2.0.0', 'encodings': out_encs}

        with open(out_json_path, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=4)

        return out_json_path

    def _run_batch_progress(self, fn, items, stage, desc, *, max_workers:int=8) -> list:
        """并行执行层任务，按完成顺序推进进度，按输入顺序返回阶段结果。"""

        from concurrent.futures import ThreadPoolExecutor, as_completed
        import tqdm

        if not items:
            return []  # 空批次(如前面阶段全部失败)：直接返回，不闪 0 层进度条

        n = len(items)
        results = [None] * n
        with ThreadPoolExecutor(max_workers=max_workers) as pool:  # 每批独立管理线程池。
            idx_of = {pool.submit(self._call_stage, fn, task, stage): i
                      for i, task in enumerate(items)}

            with tqdm.tqdm(total=n, desc=desc, unit='it', ncols=110, file=sys.stderr) as bar:
                for fut in as_completed(idx_of):
                    i = idx_of[fut]
                    results[i] = fut.result()
                    bar.update(1)

        return results

    # 布局重排与 ONNX 切图。

    @staticmethod
    def trunc_perm_nhwc(nchw_dims:list) -> list:
        return [nchw_dims[0], nchw_dims[2], nchw_dims[3], nchw_dims[1]]

    @classmethod
    def trunc_arrange(cls, flat:np.ndarray, src_order:str, dst_order:str,
                      nchw_dims:list|None) -> np.ndarray:
        """flat fp32 张量在 'nchw'/'nhwc' 间重排（仅 rank-4）。"""

        if nchw_dims is None or len(nchw_dims) != 4 or src_order == dst_order:
            return flat

        if src_order == 'nhwc' and dst_order == 'nchw':
            return flat.reshape(cls.trunc_perm_nhwc(nchw_dims)).transpose(0, 3, 1, 2).reshape(-1)

        if src_order == 'nchw' and dst_order == 'nhwc':
            return flat.reshape(nchw_dims).transpose(0, 2, 3, 1).reshape(-1)

        return flat

    @classmethod
    def trunc_order_of(cls, dims:list, nchw_dims:list|None,
                       preferred_order:str|None=None) -> str|None:
        """按 shape 识别布局；两种 shape 相同只能依赖调用方的显式布局约定。"""

        if nchw_dims is None or len(nchw_dims) != 4 or len(dims) != 4:
            return None

        matches = [order for order, shape in (
            ('nchw', list(nchw_dims)), ('nhwc', cls.trunc_perm_nhwc(nchw_dims)))
            if list(dims) == shape]
        if len(matches) == 1:
            return matches[0]

        if preferred_order in matches:
            return preferred_order

        return None

    def build_cut_onnx(self, out_onnx:Path, act_inputs:list, out_tensor:str) -> None:
        """复用本轮节点、形状和权重索引，切出 [act_inputs -> out_tensor] 子图。"""

        ctx = self._context
        m = ctx['onnx_model']
        g = m.graph
        producer, initializers = ctx['onnx_nodes'], ctx['onnx_initializers']
        if out_tensor not in producer:
            raise KeyError(f'output tensor {out_tensor!r} not produced by any ONNX node')

        boundary = set(act_inputs)
        needed = set()
        queue = [out_tensor]

        while queue:
            t = queue.pop(0)
            node = producer.get(t)
            if node is None:
                continue

            nid = id(node)
            if nid in needed:
                continue

            needed.add(nid)

            for it in node.input:
                if it and it not in boundary and it not in initializers and it in producer:
                    queue.append(it)

        keep = [n for n in g.node if id(n) in needed]  # 保留原图节点顺序。

        def vi_proto(name:str):
            dims = ctx['onnx_shapes'].get(name)
            if dims is None:
                return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)

            return helper.make_tensor_value_info(
                name, TensorProto.FLOAT, [d if d is not None else 1 for d in dims])

        need_init = sorted({it for n in keep for it in n.input if it in initializers})

        new_graph = helper.make_graph(
            keep, 'trunc',
            [vi_proto(a) for a in act_inputs],
            [vi_proto(out_tensor)],
            [initializers[x] for x in need_init])
        nm = helper.make_model(new_graph, opset_imports=list(m.opset_import))
        nm.ir_version = m.ir_version
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(nm, str(out_onnx))






# ----------------------------------------------------------------------
# CLI：需 SDK 的读取子命令（供手工核对，也可被外部以子进程调用）
#   python accuracy_debugger.py encodings <dlc> <out_json>
#   python accuracy_debugger.py layers    <dlc> <out_json>
#   python accuracy_debugger.py tinydlc   <dlc> <out_json>
#   python accuracy_debugger.py tinydlc-batch <dlcs_list_json>
# ----------------------------------------------------------------------

def _main(argv=None) -> int:
    import sys as _s
    if argv is None:
        argv = _s.argv[1:]
    argv = list(argv)
    if not argv:
        print('usage: accuracy_debugger.py encodings|layers <dlc> <out_json>'
              '| tinydlc <dlc> <out_json> | tinydlc-batch <dlcs_list_json>',
              file=_s.stderr)
        return 2
    subcmd = argv[0]
    if subcmd == 'tinydlc-batch':
        try:
            DlcV2EncodingExporter.write_tiny_meta_batch(argv[1])
            print('tinydlc-batch done')
            return 0
        except Exception as exc:
            print(f'[accuracy_debugger CLI] tinydlc-batch failed: {type(exc).__name__}: {exc}',
                  file=_s.stderr)
            return 1
    if len(argv) < 3:
        print('usage: accuracy_debugger.py encodings|layers <dlc> <out_json>'
              '| tinydlc <dlc> <out_json>', file=_s.stderr)
        return 2
    dlc, out_json = argv[1], argv[2]
    try:
        if subcmd == 'encodings':
            DlcV2EncodingExporter(dlc).dump(out_json)
        elif subcmd == 'layers':
            with open(out_json, 'w', encoding='utf-8') as f:
                json.dump(DlcV2EncodingExporter(dlc).layer_candidates(),
                          f, ensure_ascii=False, indent=1)
            print(f"layers -> {out_json}")
        elif subcmd == 'tinydlc':
            DlcV2EncodingExporter.write_tiny_meta(dlc, out_json=out_json)
            print(f"tinydlc -> {out_json}")
        else:
            print(f'unknown subcommand: {subcmd}', file=_s.stderr)
            return 2
    except Exception as exc:  # 子进程内失败：非零退出即可（父进程看返回码）
        print(f'[accuracy_debugger CLI] {subcmd} failed: {type(exc).__name__}: {exc}',
              file=_s.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
