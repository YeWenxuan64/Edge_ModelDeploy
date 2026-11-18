import re
import csv
from pathlib import Path
from collections import defaultdict, deque

from onnx import helper, TensorProto



def save_layer_accuracy_csv(accuracy_csv_path, accuracy: dict, kind: str = 'entire') -> str:
    """把一轮精度结果（统一 dict）merge 写入 CSV。

    统一 dict 形态见模块顶部 LAYER_ACC_KEYS 注释：
        {层名: {'entire_cos': float|None, 'entire_euc': float|None,
                'entire_mse': float|None, 'single_cos': float|None,
                'single_euc': float|None}}
    kind 决定本次写哪一侧、如何定序：
      - kind='entire'：以 accuracy 键序重建 CSV 骨架，写 entire 三列；single 列清空；
      - kind='single' ：在现有骨架上按层名更新/追加 single 两列，不重排文件。
    数值列 float、缺值 None；entire 侧额外产出 entire_mse（单层无 mse）。

    Args:
        accuracy_csv_path: CSV 路径（父目录自动创建）。
        accuracy: 统一层精度 dict（至少含 kind 对应侧的键）。
        kind: 'entire' | 'single'。

    Returns:
        CSV 路径。
    """
    if kind not in ('entire', 'single'):
        raise ValueError(f"kind must be 'entire' or 'single', got {kind!r}")
    csv_path = Path(accuracy_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    def fnum(v):
        if v is None:
            return ''
        return repr(float(v))

    # 读取现有骨架（统一 dict {name: row}，保持顺序）
    old = load_layer_accuracy_csv(csv_path)

    # CSV 行统一形态：{'name':..., 'entire_cos':.., 'entire_euc':.., 'entire_mse':..,
    #                   'single_cos':.., 'single_euc':..}（字符串）
    def to_csv_row(name, row):
        return {
            'name': name,
            'entire_cos': fnum(row.get('entire_cos')),
            'entire_euc': fnum(row.get('entire_euc')),
            'entire_mse': fnum(row.get('entire_mse')),
            'single_cos': fnum(row.get('single_cos')),
            'single_euc': fnum(row.get('single_euc')),
        }

    if kind == 'entire':
        # 重建：entire 全集顺序 = 骨架；single 侧清空（本次 fresh）
        rows = [to_csv_row(name, row) for name, row in accuracy.items()]
    else:
        # 更新/追加 single 列，保留既有行序（entire 骨架不动）
        rows = [to_csv_row(name, row) for name, row in old.items()]
        seen = {r['name'] for r in rows}
        for name, row in accuracy.items():
            sc, se = row.get('single_cos'), row.get('single_euc')
            if name in seen:
                for r in rows:
                    if r['name'] == name:
                        r['single_cos'] = fnum(sc)
                        r['single_euc'] = fnum(se)
                        break
            else:
                new_row = to_csv_row(name, {})
                new_row['single_cos'] = fnum(sc)
                new_row['single_euc'] = fnum(se)
                rows.append(new_row)
                seen.add(name)

    fieldnames = ('name', 'entire_cos', 'entire_euc', 'entire_mse', 'single_cos', 'single_euc')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[AccuracyDebugger] accuracy csv ({kind}, {len(accuracy)} layers) -> {csv_path}")
    return str(csv_path)


def load_layer_accuracy_csv(accuracy_csv_path) -> dict:
    """读回精度 CSV -> 统一层精度 dict（有序，键序 = 文件行序）。

    {层名: {'entire_cos': float|None, ..., 'single_euc': float|None}}。
    文件不存在返回空 dict {}（而非 []）。旧列名（mse_e/single_mse）自动忽略。
    """
    csv_path = Path(accuracy_csv_path)
    if not csv_path.exists():
        return {}
    accuracy = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        for line in csv.DictReader(f):
            name = line.get('name', '')
            if not name:
                continue
            row = {}
            for k in ('entire_cos', 'entire_euc', 'entire_mse', 'single_cos', 'single_euc'):
                v = (line.get(k) or '').strip()
                if v:
                    row[k] = float(v)
                else:
                    row[k] = None
            accuracy[name] = row
    return accuracy


def build_onnx_tensor_graph(model_path, *, sanitize: bool = False) -> dict:
    """从 ONNX 模型构建张量级 DAG（含可选命名清洗）。

    Args:
        model_path: ONNX 模型路径。
        sanitize: 是否把张量名中的 [/ .]+ 替换为 _。QNN raw 文件名即清洗后的
            张量名，需传 True；RKNN 快照层名基于原始张量名，传 False。

    Returns:
        dict: 包含
            - tensors (dict[str, str]): (清洗后)张量名 -> 原始张量名
            - tensor_set (set[str]): 全部 (清洗后)张量名（输入/输出/节点输出）
            - node_info (dict[str, tuple[str, list[str]]]): 张量 -> (算子类型, 输入张量)
            - node_labels (dict[str, str]): 张量 -> 生产算子名，多输出附输出序号
            - pred (dict[str, list[str]]): 张量 -> 产生它的节点输入张量列表
            - succ (dict[str, list[str]]): 张量 -> 消费它的后续张量列表
            - inputs / outputs (list[str]): 模型输入/输出名
            - input_sizes (dict[str, int]): 输入张量 -> 元素总数（仅静态维度）
            - io_info (dict[str, dict]): 输入/输出张量 -> {'dtype','shape'}（IO 目录用）
            - order (list[str]): ONNX 计算图遍历顺序（用于报告/统计排序）
    """
    import onnx

    model = onnx.load(str(model_path))
    g = model.graph

    def _norm(name: str) -> str:
        # 与 qnn-net-run 的 raw 文件名清洗一致（_sanitize_name：任意非字母数字/
        # 下划线字符 -> '_'）。TF 转的 ONNX 用 'name:0' 作输出索引，qnn 会清洗
        # 成 'name_0'，这里必须同样处理 ':'，否则张量匹配失败、层图连不成边。
        return re.sub(r'[^A-Za-z0-9_]', '_', name) if sanitize else name

    tensors: dict[str, str] = {}
    for t in list(g.input) + list(g.output):
        tensors.setdefault(_norm(t.name), t.name)
    for n in g.node:
        for o in n.output:
            if o:
                tensors.setdefault(_norm(o), o)

    node_info: dict[str, tuple[str, list[str]]] = {}
    node_labels: dict[str, str] = {}
    pred: dict[str, list[str]] = {}
    succ: dict[str, list[str]] = {}
    for n in g.node:
        outs = [_norm(o) for o in n.output if o]
        ins = [_norm(i) for i in n.input if i]
        for index, original_out in enumerate(n.output):
            if not original_out:
                continue
            out = _norm(original_out)
            node_info.setdefault(out, (n.op_type, ins))
            node_labels.setdefault(out, (n.name + (f' [输出 {index}]' if len(outs) > 1 else '')) if n.name else '')
            pred.setdefault(out, []).extend(ins)
        for i in ins:
            succ.setdefault(i, []).extend(outs)

    def _value_size(vi) -> int | None:
        s = 1
        for d in vi.type.tensor_type.shape.dim:
            v = d.dim_value
            if v and v > 0:
                s *= int(v)
            else:
                return None
        return s

    input_sizes: dict[str, int] = {}
    for t in g.input:
        s = _value_size(t)
        if s:
            input_sizes[_norm(t.name)] = s

    def _tensor_spec(value_info) -> dict:
        tensor_type = value_info.type.tensor_type
        try:
            dtype = helper.tensor_dtype_to_np_dtype(tensor_type.elem_type).name
        except Exception:
            dtype = TensorProto.DataType.Name(tensor_type.elem_type).lower()

        shape = []
        for dim in tensor_type.shape.dim:
            if dim.HasField('dim_value'):
                shape.append(int(dim.dim_value))
            elif dim.HasField('dim_param') and dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append(None)

        return {'dtype': dtype, 'shape': shape}

    io_info = {_norm(t.name): _tensor_spec(t) for t in list(g.input) + list(g.output)}

    # ONNX 计算图遍历顺序（用于统计图/报告按图顺序排序）
    order: list[str] = []
    for n in g.node:
        for o in n.output:
            if o:
                s = _norm(o)
                if s not in order:
                    order.append(s)
    for t in g.output:
        s = _norm(t.name)
        if s not in order:
            order.append(s)

    return {
        'tensors': tensors,
        'tensor_set': set(tensors),
        'node_info': node_info,
        'node_labels': node_labels,
        'pred': pred,
        'succ': succ,
        'inputs': [_norm(t.name) for t in g.input],
        'outputs': [_norm(t.name) for t in g.output],
        'input_sizes': input_sizes,
        'io_info': io_info,
        'order': order,
    }


def match_tensor(layer_name: str, graph: dict) -> str | None:
    """将快照/raw 层名匹配到 ONNX 张量名（graph['tensors'] 的键）。

    编译器会给张量名追加后缀（RKNN 的 _sw/-rs/_mm 等）或前导下划线
    （QNN sanitize 会把开头的 / 变成 _），因此先做精确匹配（含前导下划线变体），
    失败则取"最长的、是候选名前缀的 ONNX 张量名"。

    Returns:
        str | None: 匹配到的张量名，未匹配返回 None。
    """
    candidates = {layer_name, '_' + layer_name, layer_name.lstrip('_')}
    for c in candidates:
        if c in graph['tensors']:
            return c

    best: str | None = None
    best_len = -1
    for t in graph['tensors']:
        for c in candidates:
            if c.startswith(t) and len(t) > best_len:
                best, best_len = t, len(t)
    return best


def build_layer_graph(rows: list[dict], graph: dict, *, tensor_resolver=None) -> tuple[dict, dict, dict]:
    """构建"层图"：以精度分析行为节点，边由 ONNX 张量依赖推导。

    - 同一 ONNX 张量对应的多个层（如 template / template_int8 / template_conv，
      输入/输出的处理链）按快照顺序串联。
    - 沿 ONNX succ 广度优先，跳过没有快照层的中间张量，连到下一个有快照层的张量。

    Args:
        rows: 精度分析行；若缺 'tensor' 字段，会用 tensor_resolver(layer_name)
            补齐（RKNN 在此时做匹配；QNN 的行已预先填好）。
        graph: build_onnx_tensor_graph() 的返回值。
        tensor_resolver: 可选，layer_name -> graph['tensors'] 键 的映射函数。

    Returns:
        tuple: (children, parents, tensor_layers)
            - children (dict[str, list[str]]): 层 -> 下游层列表
            - parents (dict[str, list[str]]): 层 -> 上游层列表
            - tensor_layers (dict[str, list[str]]): ONNX 张量 -> 对应层列表
    """
    succ = graph['succ']

    tensor_layers: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        t = r.get('tensor')
        if t is None and tensor_resolver is not None:
            t = tensor_resolver(r['layer_name'])
            r['tensor'] = t
        tensor_layers[t].append(r['layer_name'])

    node_order = {r['layer_name']: i for i, r in enumerate(rows)}
    children: dict[str, list[str]] = defaultdict(list)

    def add_edge(a: str | None, b: str | None) -> None:
        if a and b and a != b:
            children[a].append(b)

    # 同一张量的层链（输入/输出处理层）。
    # 注意：跳过 None 张量——否则所有"未匹配到 ONNX 张量"的层会被
    # 错误地串成一条链，产生大量虚假边。
    for tin, lst in tensor_layers.items():
        if tin is None:
            continue
        for i in range(len(lst) - 1):
            add_edge(lst[i], lst[i + 1])

    # ONNX 张量后继边：跳过未映射张量，连到下一个映射张量
    for tin, lst in tensor_layers.items():
        if tin is None:
            continue
        l_in = lst[-1]  # 该张量对应的输出端层（链尾）
        visited: set[str] = set()
        dq = deque(succ.get(tin, []))
        while dq:
            t = dq.popleft()
            if t in visited:
                continue
            visited.add(t)
            if t in tensor_layers:
                add_edge(l_in, tensor_layers[t][0])
                continue  # 遇到映射张量即停止该分支
            dq.extend(succ.get(t, []))

    for k in children:
        children[k] = sorted(set(children[k]), key=lambda x: node_order[x])

    parents: dict[str, list[str]] = defaultdict(list)
    for a, cl in children.items():
        for b in cl:
            parents[b].append(a)

    return children, parents, tensor_layers


def build_terminal_nodes(rows: list[dict], children: dict, parents: dict, graph: dict,
                         *, include_input: bool = False, name_of=None) -> tuple[list[dict], list[dict], list[str], list[str], dict, dict]:
    """在真实层之外追加 Input / Output 示意终端节点并连边。

    每个模型输出追加一个示意 'Output' 终端节点（不替换/不改写原输出层），
    从真正的输出层连出；若该输出张量未被快照，则反向 BFS 找到能到达它的最深
    快照层连出。命名加 '(out)' 后缀避免与原层重名。Output 的精度继承其直接
    上游真实层，使示意终端与真实输出层保持同色。
    include_input=True（QNN，raw 不含输入层）时再追加 'Input' 终端节点（正向
    BFS 连到下游首个快照层），精度记为无损 cos=1.0 / euc=0.0；
    RKNN 快照默认已含输入层，传 False。

    Args:
        rows: 已含 'tensor' 字段的真实层行。
        children / parents: build_layer_graph() 的返回值。
        graph: build_onnx_tensor_graph() 的返回值。
        include_input: 是否同时追加 Input 终端节点。
        name_of: 张量键 -> 显示名 映射；QNN 经 graph['tensors'] 取原始名，
            RKNN 张量键即原始名（name_of=None 时用恒等映射）。

    Returns:
        tuple:
            - input_rows (list[dict]): Input 示意节点行
            - output_rows (list[dict]): Output 示意节点行
            - input_layers (list[str]): Input 节点名
            - output_layers (list[str]): Output 节点名
            - aug_children (dict): 加入终端节点边后的 children
            - aug_parents (dict): 加入终端节点边后的 parents
    """
    if name_of is None:
        name_of = lambda k: k

    # 同一张量可能有多个变体层（如 output0-rs_tp / output0-rs / output0_int8 /
    # output0），处理链的链尾(lst[-1])才是真正的最终输出层，输出终端应从它连出
    tensor_layers: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        t = r.get('tensor')
        if t is not None:
            tensor_layers[t].append(r['layer_name'])
    tensor_to_layer = {t: lst[-1] for t, lst in tensor_layers.items()}
    node_order = {r['layer_name']: i for i, r in enumerate(rows)}
    layer_row = {r['layer_name']: r for r in rows}

    aug_children: dict[str, list[str]] = defaultdict(list)
    aug_parents: dict[str, list[str]] = defaultdict(list)
    for a, cl in children.items():
        aug_children[a] = list(cl)
        for b in cl:
            aug_parents[b].append(a)

    succ = graph['succ']
    pred = graph['pred']

    # ---- Input 终端（可选：QNN raw 不含输入层，需示意）----
    input_rows: list[dict] = []
    input_layers: list[str] = []
    if include_input:
        for inp in graph['inputs']:
            display = name_of(inp)
            input_layers.append(display)
            targets: list[str] = []
            seen: set[str] = set()
            dq = deque(succ.get(inp, []))
            while dq:
                t = dq.popleft()
                if t in seen:
                    continue
                seen.add(t)
                if t in tensor_layers:
                    targets.append(tensor_layers[t][0])
                    continue
                dq.extend(succ.get(t, []))
            targets = sorted(set(targets), key=lambda x: node_order.get(x, 0))
            for tgt in targets:
                aug_children[display].append(tgt)
                aug_parents[tgt].append(display)
            # Input 终端为理想输入源：精度记为无损（cos=1.0 / euc=0.0）
            input_rows.append({
                'layer_name': display, 'op_type': 'Input',
                'entire_cos': 1.0, 'entire_euc': 0.0,
                'single_cos': 1.0, 'single_euc': 0.0,
            })

    # ---- Output 终端 ----
    existing_names = set(node_order) | set(input_layers)
    output_layers: list[str] = []
    output_rows: list[dict] = []
    for out in graph['outputs']:
        onnx_out = name_of(out)
        # 原输出层通常已占用输出张量名，示意节点加后缀避免重名
        node_name = onnx_out if onnx_out not in existing_names else f'{onnx_out} (out)'
        output_layers.append(node_name)
        if out in tensor_to_layer:
            # 有真实输出层：从该层连出到示意终端
            producers = [tensor_to_layer[out]]
        else:
            # 无真实层：反向 BFS 找到能到达该输出的最深快照层
            producers = []
            seen: set[str] = set()
            dq = deque(pred.get(out, []))
            while dq:
                t = dq.popleft()
                if t in seen:
                    continue
                seen.add(t)
                if t in tensor_layers:
                    producers.append(tensor_layers[t][-1])
                    continue
                dq.extend(pred.get(t, []))
            producers = sorted(set(producers), key=lambda x: node_order.get(x, 0))
        for prod in producers:
            aug_children[prod].append(node_name)
            aug_parents[node_name].append(prod)
        # Output 终端精度继承其直接上游（producers 中按快照顺序最靠后的真实层），
        # 使示意终端与真实输出层保持同色；无上游时保持 None。
        if producers:
            src_row = layer_row[producers[-1]]
            out_acc = {k: src_row.get(k)
                       for k in ('entire_cos', 'entire_euc', 'single_cos', 'single_euc')}
        else:
            out_acc = {'entire_cos': None, 'entire_euc': None,
                       'single_cos': None, 'single_euc': None}
        output_rows.append({'layer_name': node_name, 'op_type': 'Output', **out_acc})

    return input_rows, output_rows, input_layers, output_layers, aug_children, aug_parents

