import re
import sys
import json
import html
from pathlib import Path
from collections import defaultdict

import numpy as np


current_dir = Path(__file__).parent.resolve()
sys.path.append(str(current_dir))

from accuracy_analysis_utils import build_onnx_tensor_graph, match_tensor, build_layer_graph, build_terminal_nodes




# 层精度 schema（内存 dict 与 CSV 共用同一套键；历史名 LAYER_ACC_KEYS）
#   键序 = CSV 列序 = 渲染 x 轴序：
#     entire_cos, entire_euc, entire_mse, single_cos, single_euc
#   dict 形态：{输出张量名(sanitized): {上述键: float|None}}；界面层名另取生产算子名。
#     - entire 侧有值 = 该层在累积(entire)分析中有结果；
#     - single 侧有值 = 该层在单层(single/truncated)分析中有结果；
#     - 无结果侧一律 None（CSV 空列读回亦为 None），由下游自行解析；
#     - 单层分析不产出 single_mse。
#   内存可选附加键（非 CSV 列）：op_type 算子类型 —— Rknn 侧由 error_analysis
#   自带类型带入；Qnn 侧缺失时 AccuracyGraph 回退 onnx node_info 推断。


def plot_accuracy_summary(accuracy: dict = None, entire_val_color: str = "blue",
                          save_path=None):
    """统一的逐层精度可视化（欧氏距离柱状图 + 余弦相似度折线图）。

    入参为统一"层精度" dict（schema 见模块顶部 LAYER_ACC_KEYS）：
        {层名: {'entire_cos': float|None, 'entire_euc': float|None,
                'entire_mse': float|None, 'single_cos': float|None,
                'single_euc': float|None}}
    内部按层序(names = accuracy.keys())拆列并绘图：
      - entire 侧任意层有值 -> 画 entire 折线（累积）；
      - single 侧任意层有值 -> 画 single 柱状（单层）；
      - 该列全为 None/空 dict -> 跳过该部分（两个子图始终保留）。
    层名即 x 轴标签；层顺序 = dict 键序（调用方保证为骨架序）。

    Args:
        accuracy: 统一层精度 dict（可为空/None -> 只建空图）。
        entire_val_color: entire 折线颜色（QNN 蓝 / RKNN 橙）。
        save_path: 保存 PNG 路径（None 不保存）。

    Returns:
        save_path（同 plot_accuracy_summary 旧语义）。
    """
    import matplotlib.pyplot as plt
    from matplotlib import axes

    accuracy = accuracy or {}
    names = list(accuracy.keys())
    n = len(names)
    layer_index = np.arange(n)

    def _acc_col(accuracy: dict, key: str) -> list:
        """从统一 dict 按层序取某指标列（缺失 None -> 原样保留，绘图处再转 nan）。"""
        return [row.get(key) if isinstance(row, dict) else None for row in accuracy.values()]

    def col(key):
        """某指标列 -> np.ndarray；无值(None) -> nan（plot 自动断开/跳过）。"""
        return np.array([v if v is not None else np.nan for v in _acc_col(accuracy, key)],
                       dtype=np.float64)

    single_euc = col('single_euc')
    single_cos = col('single_cos')
    entire_euc = col('entire_euc')
    entire_cos = col('entire_cos')
    mse_vals = col('entire_mse')

    has_single = bool(np.isfinite(single_cos).any())
    has_entire = bool(np.isfinite(entire_cos).any())

    # 两个子图始终创建（即使无数据也保留）
    fig, (ax_euc, ax_cos) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    ax_euc: axes.Axes
    ax_cos: axes.Axes

    # ---- 上图：欧氏距离（分支：只画有数据的部分）----
    extra_axes: list[axes.Axes] = []
    has_euc_data = False

    if has_single:
        euc_plot = single_euc.copy()
        euc_plot[~np.isfinite(euc_plot)] = np.nan      # 缺值不画柱
        euc_plot[euc_plot == 0] = 1e-10
        ax_euc.set_yscale('linear')
        ax_euc.bar(layer_index, euc_plot, color='skyblue', edgecolor='black',
                   linewidth=0.5, alpha=0.7, label='Euc (single)')
        has_euc_data = True

    if has_entire:
        entire_euc_plot = entire_euc.copy()
        entire_euc_plot[~np.isfinite(entire_euc_plot)] = np.nan
        entire_euc_plot[entire_euc_plot == 0] = 1e-10
        ax_euc.plot(layer_index, entire_euc_plot, color=entire_val_color, marker='.',
                    linestyle='-', linewidth=1.5, markersize=2, label='Euc (entire)')
        has_euc_data = True

    if np.isfinite(mse_vals).any():
        # 右侧纵轴：MSE（量级可能千分之一~个位，与欧氏距离的几十上百分离显示）
        ax_mse = ax_euc.twinx()
        ax_mse.plot(layer_index, mse_vals, color=(0.0, 0.8, 0.6), marker='.',
                    linestyle='-', linewidth=1, markersize=2, label='MSE')
        ax_mse.set_ylabel('MSE', fontsize=12)
        extra_axes.append(ax_mse)
        has_euc_data = True

    ax_euc.set_title('Euclidean Distance', fontsize=14, fontweight='bold')
    ax_euc.set_ylabel('Euclidean Distance', fontsize=12)
    ax_euc.grid(True, which="both", ls="--", alpha=0.5)
    if has_euc_data:
        lines, labels = ax_euc.get_legend_handles_labels()
        for ax in extra_axes:
            l, lab = ax.get_legend_handles_labels()
            lines += l
            labels += lab
        if lines:
            ax_euc.legend(lines, labels, loc='upper left')

    # ---- 下图：余弦相似度（分支：只画有数据的部分）----
    has_cos_data = False

    if has_single:
        cos_sim_plot = single_cos.copy()
        cos_sim_plot[~np.isfinite(cos_sim_plot)] = np.nan
        ax_cos.set_yscale('linear')
        ax_cos.plot(layer_index, cos_sim_plot, color='green', marker='.',
                    linestyle='-', linewidth=1, markersize=2, label='Cosine (single)')
        has_cos_data = True

    if has_entire:
        entire_cos_plot = entire_cos.copy()
        entire_cos_plot[~np.isfinite(entire_cos_plot)] = np.nan
        ax_cos.plot(layer_index, entire_cos_plot, color=entire_val_color, marker='.',
                    linestyle='-', linewidth=1.5, markersize=2, label='Cosine (entire)')
        has_cos_data = True

    ax_cos.set_title('Cosine Similarity', fontsize=14, fontweight='bold')
    ax_cos.set_ylabel('Cosine Similarity', fontsize=12)
    ax_cos.set_xticks(layer_index)
    if names:
        ax_cos.set_xticklabels(names, rotation=-45, ha='left', fontsize=10)
    if has_cos_data:
        ax_cos.axhline(0.99, color='red', linestyle='--', linewidth=1, alpha=0.6,
                       label='Warning Threshold (0.99)')
        ax_cos.legend()
    ax_cos.grid(True, which="both", ls="--", alpha=0.5)

    # 消除 x 轴两端默认的 5% 空白边距（留半个柱宽避免首尾柱被裁切）
    if n > 0:
        ax_cos.set_xlim(-0.5, n - 0.5)

    # 调整布局、保存并显示
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path).resolve()
        plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    plt.show()

    return save_path


class NetronGraphLayout:
    """按有序内部节点和邻接关系计算 Netron 风格几何，不读取模型或指标。"""

    def __init__(self, node_ids, children:dict, parents:dict, *,
                 node_width:float, node_height:float,
                 node_sep:float, edge_sep:float, rank_sep:float):
        self.nodes = dict.fromkeys(node_ids)
        self.children, self.parents = children, parents

        self.node_width, self.node_height = node_width, node_height
        self.node_sep, self.edge_sep, self.rank_sep = node_sep, edge_sep, rank_sep

    def _layers(self) -> dict[str, int]:
        """dagre 排名：逆拓扑最长路径、network-simplex，再平移并合并空层。"""

        from collections import deque

        layer_row = self.nodes
        children = self.children

        # Kahn 拓扑（源 -> 汇），逆序计算到汇点的最长距离。
        in_degree:dict[str, int] = {n: 0 for n in layer_row}

        for n in layer_row:
            for p in self.parents.get(n, []):
                if p in layer_row:
                    in_degree[n] += 1

        queue = deque(n for n in layer_row if in_degree[n] == 0)
        topo:list[str] = []

        while queue:
            n = queue.popleft()
            topo.append(n)

            for c in children.get(n, []):
                if c in layer_row:
                    in_degree[c] -= 1
                    if in_degree[c] == 0:
                        queue.append(c)

        dist:dict[str, int] = {}

        for n in reversed(topo):
            ch = [c for c in children.get(n, []) if c in layer_row]
            if not ch:
                dist[n] = 0
            else:
                dist[n] = 1 + max(dist[c] for c in ch)

        for n in layer_row:  # 环上节点兜底 0
            if n not in dist:
                dist[n] = 0

        max_dist = max(dist.values(), default=0)
        rank = {n: max_dist - dist[n] for n in layer_row}

        rank = self._network_simplex(rank)
        min_rank = min(rank.values(), default=0)
        rank = {n: r - min_rank for n, r in rank.items()}
        present_ranks = sorted(set(rank.values()))
        compact = {r: i for i, r in enumerate(present_ranks)}

        return {n: compact[r] for n, r in rank.items()}

    def _network_simplex(self, rank:dict[str, int]) -> dict[str, int]:
        """dagre networkSimplex：从紧树迭代换出负割边，换入最小 slack 非树边。

        所有边 weight=minlen=1；pre/lim 为树的 DFS 区间，用于判断祖先关系。
        原地更新 rank（可为负），由调用方平移并合并空层。
        """

        from collections import defaultdict

        layer_row = self.nodes
        children = self.children
        nodes = list(layer_row)

        # 有向边 (v=父, w=子)，minlen=1, weight=1
        edge_list = []
        succs:dict[str, list[str]] = defaultdict(list)
        preds:dict[str, list[str]] = defaultdict(list)

        for p in layer_row:
            for c in children.get(p, []):
                if c in layer_row:
                    edge_list.append((p, c))
                    succs[p].append(c)
                    preds[c].append(p)

        edge_set = set(edge_list)

        def slack(e):
            v, w = e

            return rank[w] - rank[v] - 1

        # feasibleTree：扩展紧树，必要时平移树内 rank。
        tree_edges:set[frozenset] = set()
        in_tree:dict[str, bool] = {}
        start = next(iter(nodes))
        in_tree[start] = True

        while True:
            changed = True

            while changed:
                changed = False

                for (v, w) in edge_list:
                    if (v in in_tree) != (w in in_tree) and slack((v, w)) == 0:
                        if v in in_tree:
                            nm = w
                        else:
                            nm = v

                        if nm not in in_tree:
                            in_tree[nm] = True
                            tree_edges.add(frozenset((v, w)))
                            changed = True

            if len(in_tree) >= len(nodes):
                break

            min_key = float('inf')
            edge = None

            for (v, w) in edge_list:
                if (v in in_tree) != (w in in_tree):
                    key = slack((v, w))
                    if key < min_key:
                        min_key = key
                        edge = (v, w)

            if edge is None:
                break

            v, w = edge
            if v in in_tree:
                delta = slack((v, w))
            else:
                delta = -slack((v, w))

            for n in list(in_tree):
                rank[n] += delta

        def build_tree_adj():
            adj:dict[str, set[str]] = defaultdict(set)

            for e in tree_edges:
                a, b = tuple(e)
                adj[a].add(b)
                adj[b].add(a)

            return adj

        # 固定树边扫描顺序，防止 PYTHONHASHSEED 改变负割边选择。
        def tree_edges_sorted():
            return sorted(tree_edges, key=lambda e: tuple(sorted(e)))

        def init_tree_index():
            adj = build_tree_adj()
            if not adj:
                return {}, {}, {}

            parent:dict[str, str|None] = {}
            pre:dict[str, int] = {}
            seen:set[str] = set()
            order_counter = 1

            # 每个连通块各取一个根，DFS 赋 pre/parent
            for root in sorted(adj.keys()):
                if root in seen:
                    continue

                stack = [(root, None)]

                while stack:
                    v, p = stack.pop()
                    if v in seen:
                        continue

                    seen.add(v)
                    parent[v] = p
                    pre[v] = order_counter
                    order_counter += 1

                    for w in sorted(adj.get(v, ())):
                        if w not in seen:
                            stack.append((w, v))

            # lim = 子树内最大 pre 下标
            lim:dict[str, int] = {}

            for v in sorted(seen, key=lambda x: -pre[x]):
                max_p = pre[v]

                for w in adj.get(v, ()):
                    if parent.get(w) == v:
                        max_p = max(max_p, lim.get(w, pre[w]))

                lim[v] = max_p

            return parent, pre, lim

        parent, pre, lim = init_tree_index()

        def init_cut_values():
            cutvalue:dict[frozenset, float] = {}
            if not tree_edges:
                return cutvalue

            # 叶子优先（按 pre 从大到小）——树边方向 child->parent
            edge_order = []

            for e in tree_edges_sorted():
                a, b = tuple(e)
                if parent.get(b) == a:
                    child = b
                else:
                    child = a

                if child == b:
                    par = a
                else:
                    par = b

                edge_order.append((e, child, par))

            edge_order.sort(key=lambda x: -pre[x[1]])

            for e, child, par in edge_order:
                cutvalue[e] = 1.0  # graphEdge weight（简单图 weight=1）
                child_is_tail = (child, par) in edge_set
                incident = [(n, True) for n in succs.get(child, [])] + \
                           [(n, False) for n in preds.get(child, [])]

                for other, is_out in incident:
                    if other == par:
                        continue

                    points_to_head = (is_out == child_is_tail)
                    if points_to_head:
                        cutvalue[e] += 1.0
                    else:
                        cutvalue[e] += -1.0

                    te = frozenset((child, other))
                    if te in tree_edges:
                        other_cut = cutvalue.get(te, 1.0)
                        if points_to_head:
                            cutvalue[e] += -other_cut
                        else:
                            cutvalue[e] += other_cut

            return cutvalue

        cutvalue = init_cut_values()

        def leave_edge():
            for e in tree_edges_sorted():
                if cutvalue.get(e, 0) < 0:
                    return e

            return None

        def is_descendant(v_lowlim, root_lowlim):
            root_low, root_lim = root_lowlim
            _, v_lim = v_lowlim

            return root_low <= v_lim <= root_lim

        def enter_edge(e):
            a, b = tuple(e)
            if (a, b) in edge_set:
                v, w = a, b
            else:
                v, w = b, a

            v_label = (pre.get(v, 0), lim.get(v, 0))
            w_label = (pre.get(w, 0), lim.get(w, 0))
            tail_label = v_label
            flip = False
            if v_label[1] > w_label[1]:
                tail_label = w_label
                flip = True

            min_key = float('inf')
            min_edge = None

            for (ev, ew) in edge_list:
                # 只允许换入"非树边"；否则 exchange 会变成 no-op 使树断开
                if frozenset((ev, ew)) in tree_edges:
                    continue

                if (flip == is_descendant((pre.get(ev, 0), lim.get(ev, 0)), tail_label)) and \
                   (flip != is_descendant((pre.get(ew, 0), lim.get(ew, 0)), tail_label)):
                    key = slack((ev, ew))
                    if key < min_key:
                        min_key = key
                        min_edge = (ev, ew)

            return min_edge

        def exchange_edges(e, f):
            nonlocal tree_edges, parent, pre, lim, cutvalue
            tree_edges.discard(e)
            tree_edges.add(frozenset(f))
            parent, pre, lim = init_tree_index()
            # 从根遍历树，按边方向更新 rank（minlen=1）。
            adj = build_tree_adj()
            if adj:
                root = next((n for n in nodes if parent.get(n) is None), nodes[0])
                stack = [root]
                seen = {root}

                while stack:
                    v = stack.pop()

                    for w in sorted(adj.get(v, ())):
                        if w in seen:
                            continue

                        seen.add(w)
                        if (v, w) in edge_set:
                            rank[w] = rank[v] + 1
                        elif (w, v) in edge_set:
                            rank[w] = rank[v] - 1
                        else:
                            rank[w] = rank[v]

                        stack.append(w)

            cutvalue = init_cut_values()

        guard = 0

        while guard < 1000:
            e = leave_edge()
            if e is None:
                break

            f = enter_edge(e)
            if f is None:
                break

            exchange_edges(e, f)
            guard += 1

        return rank

    def _compute_layout(self, depth:dict[str, int]) -> tuple[
        dict[str, tuple[float, float]], dict[str, tuple[float, float]],
        dict[tuple[str, str], list[str]], dict[int, int]]:
        """Netron/dagre 风格 TB 布局：长边虚拟化、交叉最小化、BK 坐标分配。

        返回真实/虚拟节点坐标、每条边的虚拟节点链，以及每层节点数。
        """

        from collections import defaultdict

        node_w, node_h = self.node_width, self.node_height
        node_sep = self.node_sep
        edge_sep = self.edge_sep
        rank_sep = self.rank_sep

        # 固定同 rank 内的初始顺序，避免框架输入行序改变平局结果。
        real = sorted(self.nodes.keys(), reverse=True)

        # normalize：长边逐层插入虚拟节点，参与相同的排序与定位。
        nodes:dict[str, dict] = {}

        for i, n in enumerate(real):
            nodes[n] = {
                'rank': depth.get(n, 0),
                'width': node_w,
                'height': node_h,
                'dummy': False,
                'seq': i,
            }

        edge_routes:dict[tuple[str, str], list[str]] = {}
        aug_in:dict[str, list[str]] = defaultdict(list)
        aug_out:dict[str, list[str]] = defaultdict(list)
        dummy_counter = len(real)

        def make_dummy(rank:int) -> str:
            nonlocal dummy_counter
            dummy_counter += 1
            did = f'__dummy__{dummy_counter}'
            nodes[did] = {'rank': rank, 'width': 0.0, 'height': 0.0,
                          'dummy': True, 'seq': dummy_counter}

            return did

        def add_edge(u:str, v:str) -> None:
            aug_out[u].append(v)
            aug_in[v].append(u)

        for a, blist in self.children.items():
            if a not in self.nodes:
                continue

            for b in blist:
                if b not in self.nodes:
                    continue

                da = nodes[a]['rank']
                db = nodes[b]['rank']
                if db <= da + 1:
                    add_edge(a, b)
                    edge_routes[(a, b)] = []
                else:
                    chain:list[str] = []
                    prev = a

                    for r in range(da + 1, db):
                        d = make_dummy(r)
                        chain.append(d)
                        add_edge(prev, d)
                        prev = d

                    add_edge(prev, b)
                    edge_routes[(a, b)] = chain

        # 前驱/后继也按 seq 固定遍历顺序。
        for v in aug_out:
            aug_out[v].sort(key=lambda u: nodes[u].get('seq', 0))

        for v in aug_in:
            aug_in[v].sort(key=lambda u: nodes[u].get('seq', 0))

        layering = self._dagre_order(nodes, aug_in, aug_out)
        x_pos, y_pos = self._dagre_position(
            layering, nodes, aug_in, aug_out, node_sep, edge_sep, rank_sep,
        )

        # 将虚拟节点限制在源/目标横向走廊内；跨度越长，允许的摆幅越大。
        # 只收紧虚拟节点，不改真实节点坐标、order 或 rank。
        pad = node_sep * 1.5

        for (a, b), route in edge_routes.items():
            if not route:
                continue

            allow = pad + len(route) * edge_sep
            lo = min(x_pos[a], x_pos[b]) - allow
            hi = max(x_pos[a], x_pos[b]) + allow

            for d in route:
                x_pos[d] = min(max(x_pos[d], lo), hi)

        real_pos = {n: (x_pos[n], y_pos[n]) for n in real}
        dummy_pos = {n: (x_pos[n], y_pos[n]) for n in nodes if nodes[n]['dummy']}
        level_sizes = {r: len(layer) for r, layer in enumerate(layering)}

        return real_pos, dummy_pos, edge_routes, level_sizes

    def _dagre_order(self, nodes:dict[str, dict], aug_in:dict[str, list[str]],
                     aug_out:dict[str, list[str]]) -> list[list[str]]:
        """dagre.js order（非 compound）：按重心和约束交替扫描，再 transpose。

        down 用前驱、up 用后继；返回按 rank/order 排列的节点层。
        """

        from functools import cmp_to_key

        max_rank = max(nd['rank'] for nd in nodes.values())
        if max_rank < 0:
            return []

        # initOrder：按 rank 升序选起点，后继优先 DFS 首次访问时入层。
        def init_order() -> list[list[str]]:
            visited:set[str] = set()
            layers:list[list[str]] = [[] for _ in range(max_rank + 1)]
            ordered_vs = sorted(nodes.keys(),
                                 key=lambda n: (nodes[n]['rank'], nodes[n].get('seq', 0)))

            for start in ordered_vs:
                if start in visited:
                    continue

                stack = [start]

                while stack:
                    v = stack.pop()
                    if v in visited:
                        continue

                    visited.add(v)
                    layers[nodes[v]['rank']].append(v)

                    # 逆序压栈，使出栈顺序 = aug_out 后继顺序（等价官方递归 dfs）
                    for w in reversed(aug_out.get(v, [])):
                        if w not in visited:
                            stack.append(w)

            return layers

        layering = init_order()

        def assign_order(layers:list[list[str]]) -> None:
            for layer in layers:
                for i, v in enumerate(layer):
                    nodes[v]['order'] = i

        assign_order(layering)

        # weight=1，crossCount 等于相邻层边终点的逆序对数。
        def cross_count(layers:list[list[str]]) -> int:
            total = 0

            for r in range(1, len(layers)):
                south_pos = {v: i for i, v in enumerate(layers[r])}
                entries:list[int] = []

                for v in layers[r - 1]:
                    ws = [south_pos[w] for w in aug_out.get(v, []) if w in south_pos]
                    ws.sort()
                    entries.extend(ws)

                total += self._count_inversions(entries, len(layers[r]))

            return total

        def barycenter(v:str, relationship:bool) -> dict:
            s = 0.0
            w = 0.0
            if relationship:
                neighbors = aug_in.get(v, [])
            else:
                neighbors = aug_out.get(v, [])

            for u in neighbors:
                o = nodes.get(u, {}).get('order')
                if o is None:
                    continue

                s += o
                w += 1.0

            if w == 0:
                return {'v': v}

            return {'v': v, 'barycenter': s / w, 'weight': w}

        # resolveConflicts：按约束合并会违反已定顺序的节点。
        def resolve_conflicts(entries:list[dict], cg:dict[str, list[str]]) -> list[dict]:
            mapped:dict[str, dict] = {}

            for i, entry in enumerate(entries):
                tmp = {'indegree': 0, 'in': [], 'out': [], 'vs': [entry['v']], 'i': i}
                if 'barycenter' in entry:
                    tmp['barycenter'] = entry['barycenter']
                    tmp['weight'] = entry['weight']

                mapped[entry['v']] = tmp

            for frm, tos in cg.items():
                ev = mapped.get(frm)
                if not ev:
                    continue

                for to in tos:
                    ew = mapped.get(to)
                    if ew:
                        ew['indegree'] += 1
                        ev['out'].append(ew)

            source_set = [e for e in mapped.values() if e['indegree'] == 0]
            results:list[dict] = []

            def handle_in(v_entry:dict, u_entry:dict) -> None:
                if u_entry.get('merged'):
                    return

                if (u_entry.get('barycenter') is None
                        or v_entry.get('barycenter') is None
                        or u_entry.get('barycenter', 0) >= v_entry.get('barycenter', 0)):
                    s = 0.0
                    w = 0.0
                    if v_entry.get('weight'):
                        s += v_entry['barycenter'] * v_entry['weight']
                        w += v_entry['weight']

                    if u_entry.get('weight'):
                        s += u_entry['barycenter'] * u_entry['weight']
                        w += u_entry['weight']

                    v_entry['vs'] = u_entry['vs'] + v_entry['vs']
                    if w:
                        v_entry['barycenter'] = s / w
                    else:
                        v_entry.pop('barycenter', None)

                    v_entry['weight'] = w
                    v_entry['i'] = min(u_entry['i'], v_entry['i'])
                    u_entry['merged'] = True

            def handle_out(v_entry:dict, w_entry:dict) -> None:
                w_entry['in'].append(v_entry)
                w_entry['indegree'] -= 1
                if w_entry['indegree'] == 0:
                    source_set.append(w_entry)

            while source_set:
                entry = source_set.pop()
                results.append(entry)

                for u in reversed(entry['in']):
                    handle_in(entry, u)

                for w in entry['out']:
                    handle_out(entry, w)

            out:list[dict] = []

            for e in results:
                if e.get('merged'):
                    continue

                value = {'vs': e['vs'], 'i': e['i']}
                if 'barycenter' in e:
                    value['barycenter'] = e['barycenter']
                    value['weight'] = e['weight']

                out.append(value)

            return out

        # dagre sort：按重心及 bias 排序，穿插吸收无重心节点。
        def sort(entries:list[dict], bias_right:bool) -> list[str]:
            lhs = [e for e in entries if 'barycenter' in e]
            rhs = [e for e in entries if 'barycenter' not in e]
            unsortable = sorted(rhs, key=lambda e: -e['i'])

            def compare(a:dict, b:dict) -> int:
                if a['barycenter'] < b['barycenter']:
                    return -1

                if a['barycenter'] > b['barycenter']:
                    return 1

                if bias_right:
                    return b['i'] - a['i']
                else:
                    return a['i'] - b['i']

            sortable = sorted(lhs, key=cmp_to_key(compare))

            def consume_unsortable(vs:list, un:list, index:int) -> int:
                while un and un[-1]['i'] <= index:
                    vs.append(un.pop()['vs'])
                    index += 1

                return index

            vs:list = []
            vs_index = consume_unsortable(vs, unsortable, 0)

            for entry in sortable:
                vs_index += len(entry['vs'])
                vs.append(entry['vs'])
                vs_index = consume_unsortable(vs, unsortable, vs_index)

            return [item for sub in vs for item in sub]

        def sort_rank(rank_nodes:list[str], cg:dict[str, list[str]], bias_right:bool,
                      relationship:bool) -> list[str]:
            entries = resolve_conflicts([barycenter(v, relationship) for v in rank_nodes], cg)

            return sort(entries, bias_right)

        # sweepLayerGraphs：逐层扫描，记录层内相邻节点约束。
        def sweep_ranks(ranks_to_sweep:list[int], bias_right:bool, relationship:bool) -> None:
            cg:dict[str, list[str]] = {}

            for r in ranks_to_sweep:
                vs = sort_rank(list(layering[r]), cg, bias_right, relationship)
                layering[r] = vs

                for i, v in enumerate(vs):
                    nodes[v]['order'] = i

                for i in range(len(vs) - 1):
                    cg.setdefault(vs[i], []).append(vs[i + 1])

        down_ranks = list(range(1, max_rank + 1))
        up_ranks = list(range(max_rank - 1, -1, -1))

        best = [layer[:] for layer in layering]
        best_cc = cross_count(best)
        i = 0
        last_best = 0

        while last_best < 4 and i < 48:
            bias_right = (i % 4) >= 2
            if i % 2 == 0:
                sweep_ranks(up_ranks, bias_right, relationship=False)
            else:
                sweep_ranks(down_ranks, bias_right, relationship=True)

            cc = cross_count(layering)
            if cc < best_cc:
                best_cc = cc
                best = [layer[:] for layer in layering]
                last_best = 0
            else:
                last_best += 1

            i += 1

        layering = self._dagre_transpose(best, aug_out)
        assign_order(layering)

        return layering

    @staticmethod
    def _count_inversions(entries:list[int], size:int) -> int:
        """统计 entries（元素取值 [0, size)）中的逆序对数量（Fenwick 树）。"""

        tree = [0] * (size + 1)

        def add(i:int) -> None:
            i += 1

            while i <= size:
                tree[i] += 1
                i += i & -i

        def prefix(i:int) -> int:
            s = 0

            while i > 0:
                s += tree[i]
                i -= i & -i

            return s

        inv = 0
        seen = 0

        for p in entries:
            inv += seen - prefix(p + 1)
            add(p)
            seen += 1

        return inv

    def _dagre_transpose(self, layering:list[list[str]], aug_out:dict[str, list[str]]) -> list[list[str]]:
        """局部 transpose：交换同一层相邻节点，若减少交叉则保留（类 dagre）。"""

        def cross_between(north:list[str], south:list[str]) -> int:
            south_pos = {v: j for j, v in enumerate(south)}
            entries = []

            for v in north:
                for w in aug_out.get(v, []):
                    if w in south_pos:
                        entries.append(south_pos[w])

            return self._count_inversions(entries, len(south))

        def local_cross(r:int) -> int:
            total = 0
            if r > 0:
                total += cross_between(layering[r - 1], layering[r])

            if r < len(layering) - 1:
                total += cross_between(layering[r], layering[r + 1])

            return total

        for r in range(len(layering)):
            layer = layering[r]
            improved = True

            while improved:
                improved = False

                for j in range(len(layer) - 1):
                    before = local_cross(r)
                    layer[j], layer[j + 1] = layer[j + 1], layer[j]
                    after = local_cross(r)
                    if after < before:
                        improved = True
                    else:
                        layer[j], layer[j + 1] = layer[j + 1], layer[j]

        return layering

    def _dagre_position(self, layering:list[list[str]], nodes:dict[str, dict],
                        aug_in:dict[str, list[str]], aug_out:dict[str, list[str]],
                        node_sep:float, edge_sep:float, rank_sep:float) -> tuple[dict[str, float], dict[str, float]]:
        """Brandes-Köpf 坐标分配：返回 (x_pos, y_pos)。"""

        for layer in layering:
            for j, v in enumerate(layer):
                nodes[v]['order'] = j

        y_pos:dict[str, float] = {}
        y = 0.0

        for layer in layering:
            max_h = max((nodes[v]['height'] for v in layer), default=86.0)

            for v in layer:
                y_pos[v] = y + max_h / 2.0

            y += max_h + rank_sep

        conflicts = self._find_type1_conflicts(layering, nodes, aug_in)

        # 合并 type-2 冲突：两条相互交叉的长边（虚边）不允许被对齐到同一列
        for v, ws in self._find_type2_conflicts(layering, nodes, aug_in).items():
            conflicts.setdefault(v, set()).update(ws)

        def has_conflict(v:str, w:str) -> bool:
            if v > w:
                v, w = w, v

            return w in conflicts.get(v, ())

        xss:dict[str, dict[str, float]] = {}

        for vertical in ('u', 'd'):
            if vertical == 'u':
                adj = layering
                neighbor = aug_in
            else:
                adj = list(reversed(layering))
                neighbor = aug_out

            for horizontal in ('l', 'r'):
                if horizontal == 'r':
                    adj2 = [list(reversed(layer)) for layer in adj]
                else:
                    adj2 = adj

                root, _ = self._vertical_alignment(adj2, neighbor, has_conflict)
                xs = self._horizontal_compaction(adj2, root, nodes, node_sep, edge_sep)
                if horizontal == 'r':
                    xs = {v: -x for v, x in xs.items()}

                xss[vertical + horizontal] = xs

        def width_of(xs:dict[str, float]) -> float:
            lo = min(x - nodes[v]['width'] / 2.0 for v, x in xs.items())
            hi = max(x + nodes[v]['width'] / 2.0 for v, x in xs.items())

            return hi - lo

        min_xs = min(xss.values(), key=width_of)
        align_range = (min(min_xs.values()), max(min_xs.values()))

        for vertical in ('u', 'd'):
            for horizontal in ('l', 'r'):
                key = vertical + horizontal
                xs = xss[key]
                if xs is not min_xs:
                    rng = (min(xs.values()), max(xs.values()))
                    if horizontal == 'l':
                        delta = align_range[0] - rng[0]
                    else:
                        delta = align_range[1] - rng[1]

                    if delta:
                        xss[key] = {v: x + delta for v, x in xs.items()}

        x_pos:dict[str, float] = {}

        for v in (v for layer in layering for v in layer):
            vals = sorted([xss['ul'][v], xss['ur'][v], xss['dl'][v], xss['dr'][v]])
            x_pos[v] = (vals[1] + vals[2]) / 2.0

        return x_pos, y_pos

    @staticmethod
    def _vertical_alignment(layering:list[list[str]], neighbor:dict[str, list[str]],
                            has_conflict) -> tuple[dict[str, str], dict[str, str]]:
        """中位数邻居垂直对齐，返回 (root, align)。"""

        import math

        root:dict[str, str] = {}
        align:dict[str, str] = {}
        pos:dict[str, int] = {}

        for layer in layering:
            for j, v in enumerate(layer):
                root[v] = v
                align[v] = v
                pos[v] = j

        for layer in layering:
            prev_idx = -1

            for v in layer:
                ws = [w for w in neighbor.get(v, []) if w in pos]
                if not ws:
                    continue

                ws.sort(key=lambda w: pos[w])
                mp = (len(ws) - 1) / 2.0

                for i in range(math.floor(mp), math.ceil(mp) + 1):
                    w = ws[i]
                    if align[v] == v and prev_idx < pos[w] and not has_conflict(v, w):
                        x = root[w]
                        align[w] = v
                        align[v] = x
                        root[v] = x
                        prev_idx = pos[w]

        return root, align

    @staticmethod
    def _horizontal_compaction(layering:list[list[str]], root:dict[str, str],
                               nodes:dict[str, dict], node_sep:float, edge_sep:float) -> dict[str, float]:
        """块图横向压缩，返回每个节点的 x（= 其所在块的 x）。"""

        from collections import defaultdict, deque

        sep_map:dict[tuple[str, str], float] = {}
        block_set:set[str] = set()

        for layer in layering:
            prev = None

            for v in layer:
                vroot = root[v]
                block_set.add(vroot)
                if prev is not None:
                    uroot = root[prev]
                    un = nodes[prev]
                    vn = nodes[v]
                    if vn['dummy']:
                        v_sep = edge_sep
                    else:
                        v_sep = node_sep

                    if un['dummy']:
                        u_sep = edge_sep
                    else:
                        u_sep = node_sep

                    sep = (vn['width'] / 2.0
                           + v_sep / 2.0
                           + u_sep / 2.0
                           + un['width'] / 2.0)
                    key = (uroot, vroot)
                    if key not in sep_map or sep > sep_map[key]:
                        sep_map[key] = sep

                prev = v

        block_out:dict[str, list[tuple[str, float]]] = defaultdict(list)
        block_in:dict[str, list[tuple[str, float]]] = defaultdict(list)

        for (u, v), sep in sep_map.items():
            block_out[u].append((v, sep))
            block_in[v].append((u, sep))

        indeg = {b: len(block_in[b]) for b in block_set}
        queue = deque(sorted(b for b in block_set if indeg[b] == 0))
        topo:list[str] = []

        while queue:
            b = queue.popleft()
            topo.append(b)

            for (c, _s) in block_out[b]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)

        for b in block_set:  # 环兜底
            if b not in topo:
                topo.append(b)

        xs:dict[str, float] = {b: 0.0 for b in block_set}

        for b in topo:
            for (c, s) in block_out[b]:
                xs[c] = max(xs[c], xs[b] + s)

        for b in reversed(topo):
            # dagre pass2：包括 dummy 块，向右推至最小出边坐标减间距。
            best = min((xs[c] - s for c, s in block_out[b]), default=None)
            if best is not None:
                xs[b] = max(xs[b], best)

        return {v: xs[root[v]] for layer in layering for v in layer}

    @staticmethod
    def _find_type1_conflicts(
        layering:list[list[str]],
        nodes:dict[str, dict],
        aug_in:dict[str, list[str]],
    ) -> dict[str, set[str]]:
        """找出 type-1 冲突（非内部段穿过内部段的节点对），用于 BK 对齐。"""

        conflicts:dict[str, set[str]] = {}

        def add_conflict(v:str, w:str) -> None:
            if v > w:
                v, w = w, v

            conflicts.setdefault(v, set()).add(w)

        if not layering:
            return conflicts

        prev = layering[0]

        for k in range(1, len(layering)):
            layer = layering[k]
            k0 = 0
            scan_pos = 0
            prev_len = len(prev)
            if layer:
                last_node = layer[-1]
            else:
                last_node = None

            for i, v in enumerate(layer):
                w = None
                if nodes[v]['dummy']:
                    for u in aug_in.get(v, []):
                        if nodes[u]['dummy']:
                            w = u
                            break

                if w is not None or v == last_node:
                    if w is not None:
                        k1 = nodes[w]['order']
                    else:
                        k1 = prev_len

                    for scan_node in layer[scan_pos:i + 1]:
                        for u in aug_in.get(scan_node, []):
                            u_order = nodes[u]['order']
                            if (u_order < k0 or k1 < u_order) and not (
                                nodes[u]['dummy'] and nodes[scan_node]['dummy']
                            ):
                                add_conflict(u, scan_node)

                    scan_pos = i + 1
                    k0 = k1

            prev = layer

        return conflicts

    @staticmethod
    def _find_type2_conflicts(
        layering:list[list[str]],
        nodes:dict[str, dict],
        aug_in:dict[str, list[str]],
    ) -> dict[str, set[str]]:
        """dagre.js findType2Conflicts（非 compound），阻止交叉内段垂直对齐。

        扫描相邻层，虚节点的虚前驱超出前后内段边界时标记冲突。
        """

        conflicts:dict[str, set[str]] = {}

        def add_conflict(v:str, w:str) -> None:
            if v > w:
                v, w = w, v

            conflicts.setdefault(v, set()).add(w)

        def scan(south, south_pos, south_end, prev_north_border, next_north_border):
            for i in range(south_pos, south_end):
                v = south[i]
                if nodes[v]['dummy']:
                    for u in aug_in.get(v, []):
                        if nodes[u]['dummy']:
                            u_order = nodes[u]['order']
                            if u_order < prev_north_border or u_order > next_north_border:
                                add_conflict(u, v)

        for i in range(len(layering) - 1):
            north = layering[i]
            south = layering[i + 1]
            prev_north_pos = -1
            next_north_pos = -1
            south_pos = 0

            for south_lookahead, v in enumerate(south):
                if nodes[v]['dummy']:
                    preds = aug_in.get(v, [])
                    if preds:
                        next_north_pos = nodes[preds[0]]['order']
                        scan(south, south_pos, south_lookahead,
                             prev_north_pos, next_north_pos)
                        south_pos = south_lookahead
                        prev_north_pos = next_north_pos

            scan(south, south_pos, len(south), next_north_pos, len(north))

        return conflicts

    @staticmethod
    def _intersect_rect(
        node_center:tuple[float, float],
        point:tuple[float, float],
        node_w:float,
        node_h:float,
    ) -> tuple[float, float]:
        """计算从节点中心指向 point 的射线与节点矩形的交点（dagre intersectRect）。"""

        x, y = node_center
        px, py = point
        dx, dy = px - x, py - y
        if dx == 0.0 and dy == 0.0:
            return (x, y + node_h / 2.0)

        w, h = node_w / 2.0, node_h / 2.0
        if abs(dy) * w > abs(dx) * h:
            if dy < 0:
                h = -h

            return (x + h * dx / dy, y + h)

        if dx < 0:
            w = -w

        return (x + w, y + w * dy / dx)


    def edge_points(self, real_pos:dict[str, tuple[float, float]],
                     dummy_pos:dict[str, tuple[float, float]],
                     edge_routes:dict[tuple[str, str], list[str]]) -> list[tuple[str, str, list[tuple[float, float]]]]:
        """按原邻接顺序返回 (源内部键, 目标内部键, 边界交点及途经点列)。"""

        node_w, node_h = self.node_width, self.node_height
        paths:list[tuple[str, str, list[tuple[float, float]]]] = []

        for a, blist in self.children.items():
            if a not in real_pos:
                continue

            for tb in blist:
                if tb not in real_pos:
                    continue

                route = edge_routes.get((a, tb), [])
                if route:
                    first, last = dummy_pos[route[0]], dummy_pos[route[-1]]
                else:
                    first, last = real_pos[tb], real_pos[a]

                src_pt = self._intersect_rect(real_pos[a], first, node_w, node_h)
                dst_pt = self._intersect_rect(real_pos[tb], last, node_w, node_h)
                if route:
                    pts = [src_pt] + [dummy_pos[d] for d in route] + [dst_pt]
                elif abs(real_pos[tb][0] - real_pos[a][0]) < 1.0:
                    pts = [src_pt, dst_pt]
                else:
                    # 短边控制点向扇出更多的一侧外凸，保持原浮点运算顺序。
                    span = dst_pt[0] - src_pt[0]
                    sgn = -1.0
                    if span > 0:
                        sgn = 1.0

                    if len(self.parents.get(tb, [])) > len(self.children.get(a, [])):
                        sgn = -sgn

                    mx = (src_pt[0] + dst_pt[0]) / 2.0 + sgn * 0.3 * abs(span)
                    my = (src_pt[1] + dst_pt[1]) / 2.0
                    pts = [src_pt, (mx, my), dst_pt]

                paths.append((a, tb, pts))

        return paths

    @staticmethod
    def _netron_curve_path(points:list[tuple[float, float]]) -> str:
        """生成 Netron grapher.Edge.Curve 的漂浮式三次贝塞尔路径。

        第三点先写前导线段，再写曲线；曲线不推进点状态，统一在循环末推进。
        三点及以上补末段曲线，最后直达终点；控制点运算顺序与一位小数格式保持。
        """

        pts = [(float(x), float(y)) for x, y in points]
        n = len(pts)
        if n < 2:
            return ''

        data = ''
        x0 = y0 = x1 = y1 = float('nan')

        def curve(x:float, y:float) -> None:
            nonlocal data
            data += (
                f'C{(2 * x0 + x1) / 3:.1f},{(2 * y0 + y1) / 3:.1f},'
                f'{(x0 + 2 * x1) / 3:.1f},{(y0 + 2 * y1) / 3:.1f},'
                f'{(x0 + 4 * x1 + x) / 6:.1f},{(y0 + 4 * y1 + y) / 6:.1f}'
            )

        for i, (x, y) in enumerate(pts):
            if i == 0:
                data += f'M{x:.1f},{y:.1f}'
            elif i == 2:
                data += f'L{(5 * x0 + x1) / 6:.1f},{(5 * y0 + y1) / 6:.1f}'
                curve(x, y)
            elif i > 2:
                curve(x, y)

            x0, x1 = x1, x
            y0, y1 = y1, y

        if n > 2:
            curve(x1, y1)

        data += f'L{x1:.1f},{y1:.1f}'

        return data


class AccuracyGraph:
    """将 RKNN/QNN 层精度渲染为纵向 DAG 的自包含 HTML。

    rows 保存节点指标，children/parents 保存依赖；累计大字色块与单层小字
    共享可搜索的层列表和详情；几何计算委托 NetronGraphLayout。
    """

    NODE_WIDTH, NODE_HEIGHT = 180.0, 86.0
    METRIC_KEYS = ('entire_cos', 'entire_euc', 'single_cos', 'single_euc', 'entire_mse')

    # 常见算子类型 -> 边框颜色（Netron 风格色板）
    # Netron (lutzroeder/netron) 类别色板（grapher.css）
    CATEGORY_COLORS:dict[str, str] = {
        'Layer': '#335588',          # 卷积、全连接等
        'Activation': '#702921',     # ReLU、Sigmoid、Softmax、Clip 等
        'Pool': '#335533',           # 池化
        'Normalization': '#335544',  # LayerNorm、BatchNorm 等
        'Dropout': '#454770',
        'Shape': '#6c4f47',          # Reshape、Flatten 等
        'Tensor': '#59423b',         # Concat、Split 等
        'Transform': '#335544',      # Transpose、Squeeze、Unsqueeze 等
        'Data': '#555555',           # 输入/输出数据
        'Quantization': '#502800',   # 量化层
        'Attention': '#783c00',      # 注意力
        'Constant': '#eeeeee',       # 常量
        'Control': '#eeeeee',        # 控制流
    }
    DEFAULT_COLOR = '#333333'        # Netron 未分类默认色

    # 算子类型 -> Netron 类别
    OP_CATEGORY:dict[str, str] = {
        'Conv': 'Layer', 'Gemm': 'Layer', 'MatMul': 'Layer',
        'Add': 'Layer', 'Mul': 'Layer', 'Sub': 'Layer', 'Div': 'Layer',
        'Concat': 'Tensor', 'Split': 'Tensor', 'Slice': 'Tensor',
        'Reshape': 'Shape', 'Flatten': 'Shape',
        'Transpose': 'Transform', 'Squeeze': 'Transform', 'Unsqueeze': 'Transform',
        'Softmax': 'Activation', 'Sigmoid': 'Activation', 'Relu': 'Activation',
        'LeakyRelu': 'Activation', 'Clip': 'Activation', 'exSwish': 'Activation',
        'LayerNormalization': 'Normalization', 'LayerNorm': 'Normalization',
        'exNorm': 'Normalization', 'BatchNormalization': 'Normalization',
        'exDataConvert': 'Data', 'Input': 'Data', 'Output': 'Data',
        'exSDPAttention': 'Attention',
        # DLC 反射的 QNN 算子；只补充上面未出现的类型。
        'Conv2d': 'Layer', 'DepthWiseConv2d': 'Layer', 'FullyConnected': 'Layer',
        'TransposeConv2d': 'Layer',
        'Eltwise_Binary': 'Activation', 'Eltwise_Or': 'Activation',
        'Eltwise_And': 'Activation', 'Eltwise_Not': 'Activation',
        'Prelu': 'Activation', 'ReluMinMax': 'Activation',
        'Tanh': 'Activation', 'Gelu': 'Activation', 'HardSwish': 'Activation',
        'ElementWiseNeuron': 'Activation', 'ElementWiseUnary': 'Activation',
        'Resize': 'Transform',   # QNN Resize (最近邻/双线性上采样)
        'PoolMax': 'Pool', 'PoolAvg': 'Pool', 'Pooling': 'Pool',
        'BatchNorm': 'Normalization', 'RmsNorm': 'Normalization',
        'InstanceNorm': 'Normalization',
        "StridedSlice": "Tensor",
    }

    def __init__(self, accuracy:dict, onnx_path:str|Path, output_path:str|Path,
                 title:str|None=None, *, sanitize:bool=False, include_input:bool=False,
                 layer_display=None, dlc_candidates:list[dict]|None=None, dlc_io:dict|None=None,
                 tensor_payload:dict|None=None):
        """由输出张量的精度字典构建报告，ONNX 结构只读取一次。

        accuracy 的值包含 METRIC_KEYS 与可选 op_type；缺失指标保留 None。
        title 默认取结构参考 ONNX 的 stem；output_path 是单 HTML 输出路径。
        sanitize 用于 QNN raw 名称匹配；include_input 追加理想 Input 示意终端。
        layer_display(graph, key) 只还原张量关联键，真实算子名另作界面显示。
        dlc_candidates 非空时按 DLC 的全部候选及实际输入/输出构图，包含融合层；
        否则按 ONNX 张量依赖构图。dlc_io 提供实际图边界，缺失时使用原启发式。
        tensor_payload 为 TensorViz.payload()，渲染底部编码精度面板。
        """

        self._accuracy = accuracy or {}
        self.onnx_path = Path(onnx_path)

        self.output_path = Path(output_path)
        self.title = title
        if title is None:
            self.title = self.onnx_path.stem

        self.node_sep = 37.5  # 横向：真实节点之间的间距
        self.edge_sep = 15.0  # 横向：长边虚拟节点占用的间距
        self.rank_sep = 37.5  # 纵向：层与层之间的间距
        self.pan_speed:float = 15

        graph = build_onnx_tensor_graph(self.onnx_path, sanitize=sanitize)
        name_of = lambda key: key
        if layer_display is not None:
            name_of = lambda key: layer_display(graph, key)

        self._io_info = graph.get('io_info', {})
        self._dlc_meta = (dlc_io or {}).get('meta', {})
        self.io = {'inputs': [], 'outputs': []}

        if dlc_candidates:
            self._parse_accuracy_from_dlc(name_of, dlc_candidates, dlc_io or {}, include_input)
        else:
            self._parse_accuracy_from_onnx(graph, name_of, include_input)

        self.tensor_viz:dict = {'tensors': {}}
        self.attach_tensor_viz(tensor_payload)

    def attach_tensor_viz(self, payload:dict|None) -> int:
        """
        接入 TensorViz.payload()，返回可用张量数量。

        Args:
            payload: {'tensors': {张量名: 图表数据}}；None/空表示本次不显示编码精度。
        """

        if not payload:
            self.tensor_viz = {'tensors': {}}

            return 0

        tensors = payload.get('tensors')
        if tensors is None:
            tensors = payload

        self.tensor_viz = {'tensors': tensors or {}}

        return len(self.tensor_viz['tensors'])

    def _io_spec(self, *names:str|None) -> dict:
        """按候选名查 IO 张量的 dtype/shape；DLC 元信息优先，ONNX 结构图兜底。"""

        for name in names:
            if not name:
                continue

            spec = self._dlc_meta.get(name)
            if spec:
                return {'dtype': spec.get('dtype', ''),
                        'shape': list(spec.get('dims') or spec.get('shape') or [])}

            spec = (self._io_info.get(name)
                    or self._io_info.get(re.sub(r'[^A-Za-z0-9_]', '_', name)))
            if spec:
                return {'dtype': spec.get('dtype', ''),
                        'shape': list(spec.get('shape') or [])}

        return {'dtype': '', 'shape': []}

    def _io_item(self, name:str, tensor:str|None, node:str|None,
                 *lookup:str|None) -> dict:
        """生成 IO 目录条目：展示名、张量名、dtype/shape、可跳转的节点名。"""

        spec = self._io_spec(tensor, name, *lookup)
        if tensor is None:
            tensor = name

        return {'name': name, 'tensor': tensor, 'dtype': spec['dtype'],
                'shape': spec['shape'], 'node': node}

    @staticmethod
    def _find_io_node(real_rows:list[dict], *names:str|None) -> str|None:
        """在真实层行里按层名或原始张量名反查 IO 张量对应的节点。"""

        wanted = {name for name in names if name}
        for row in real_rows:
            if row['layer_name'] in wanted or row.get('tensor_name') in wanted:
                return row['layer_name']

        return None

    def _finish_parse(self, real_rows:list[dict], children:dict, parents:dict,
                      input_rows:list[dict], output_rows:list[dict],
                      input_layers:list[str], output_layers:list[str], *,
                      io_inputs:list[dict]|None=None,
                      io_outputs:list[dict]|None=None) -> None:
        """收尾：组装 self.rows / children / parents / 颜色范围（两模式共用）。"""

        for row in input_rows + output_rows:
            row['terminal'] = True

        self.rows = input_rows + real_rows + output_rows
        self.inputs = input_layers
        self.outputs = output_layers
        self.children = children
        self.parents = parents
        self.data = {'rows': self.rows, 'inputs': self.inputs, 'outputs': self.outputs}
        self.io = {'inputs': io_inputs or [], 'outputs': io_outputs or []}

        self.node_order = {r['layer_name']: i for i, r in enumerate(self.rows)}
        self.layer_row = {r['layer_name']: r for r in self.rows}

        euc_values = [r.get('entire_euc') for r in self.rows
                  if r.get('entire_euc') is not None]
        self.euc_color_min = min(euc_values, default=0.0)
        self.euc_color_max = max(euc_values, default=1.0)

    def _parse_accuracy_from_onnx(self, graph:dict, name_of, include_input:bool) -> None:
        """按精度记录及 ONNX 张量依赖构图，关联键和展示名称分别保留。"""

        node_info = graph['node_info']
        results, real_rows = [], []

        for name, row in self._accuracy.items():
            raw_stem = str(name).removesuffix('.raw')
            tensor = match_tensor(raw_stem, graph)
            exact = tensor is not None and raw_stem in {tensor, '_' + tensor, tensor.lstrip('_')}
            # op_type：优先 dict 自带（Rknn error_analysis），缺则 onnx node_info 推断
            op_type = row.get('op_type')
            if not op_type and tensor is not None and tensor in node_info:
                op_type = node_info[tensor][0]

            display = name_of(raw_stem)
            label, tensor_name = display, raw_stem
            if exact:
                label = graph['node_labels'].get(tensor) or display
                tensor_name = graph['tensors'].get(tensor, raw_stem)

            parsed = {
                'layer_name': display,
                'op_type': op_type or 'Unknown',
                'display_name': label, 'tensor_name': tensor_name,
                **{key: row.get(key) for key in self.METRIC_KEYS},
            }
            real_rows.append(parsed)
            results.append(dict(parsed, tensor=tensor))

        children, parents, _ = build_layer_graph(results, graph)

        (input_rows, output_rows, input_layers, output_layers,
         aug_children, aug_parents) = build_terminal_nodes(
            results, children, parents, graph, include_input=include_input,
            name_of=name_of,
        )

        input_terminals = set(input_layers)
        io_inputs = []
        for inp in graph['inputs']:
            display = name_of(inp)
            original = graph['tensors'].get(inp, inp)
            if display in input_terminals:
                node = display
            else:
                node = self._find_io_node(real_rows, display, original)
            io_inputs.append(self._io_item(display, original, node, inp))

        io_outputs = []
        for out, node in zip(graph['outputs'], output_layers):
            display = name_of(out)
            io_outputs.append(
                self._io_item(display, graph['tensors'].get(out, out), node, out))

        self._finish_parse(real_rows, aug_children, aug_parents,
                           input_rows, output_rows, input_layers, output_layers,
                           io_inputs=io_inputs, io_outputs=io_outputs)

    def _parse_accuracy_from_dlc(self, name_of, cands:list[dict], dlc_io:dict,
                                 include_input:bool) -> None:
        """按实际 DLC 候选构图，张量关联键与算子展示名保持独立。"""

        # 每个输出保留一个分析项，精度缺失也保留；重复张量取首条。
        produced, real_rows = set(), []

        for c in cands:
            t = c['tensor']
            if t in produced:
                continue

            produced.add(t)
            acc = self._accuracy.get(re.sub(r'[^A-Za-z0-9_]', '_', t)) or {}
            label, outputs = c.get('op_name') or '', c.get('outputs', [t])
            if label and len(outputs) > 1 and t in outputs:
                label += f' [输出 {outputs.index(t)}]'

            display = name_of(t)
            real_rows.append({
                'layer_name': display, 'display_name': label or display, 'tensor_name': t,
                'op_type': c['op_type'],
                **{key: acc.get(key) for key in self.METRIC_KEYS},
            })

        # 生产张量连到消费它的候选；兼容旧候选的 io_tensors 格式。
        children:dict[str, list[str]] = defaultdict(list)
        parents:dict[str, list[str]] = defaultdict(list)
        consumers_by_tensor:dict[str, list[str]] = defaultdict(list)

        for c in cands:
            cur = c['tensor']
            if 'inputs' in c:
                ins = c['inputs']
            else:
                ins = c['io_tensors'][:-1]

            for i in ins:
                consumers_by_tensor[i].append(cur)
                if i in produced and i != cur:
                    children[i].append(cur)
                    parents[cur].append(i)

        # 边键统一到关联键；不得改用可能重名的算子展示名。
        display_of = {c['tensor']: name_of(c['tensor']) for c in cands}

        def map_edge(d):
            out = defaultdict(list)

            for a, bl in d.items():
                da = display_of.get(a, a)

                for b in bl:
                    db = display_of.get(b, b)
                    if da != db:
                        out[da].append(db)

            return {k: list(dict.fromkeys(v)) for k, v in out.items()}

        children_disp = map_edge(children)
        parents_disp = map_edge(parents)

        input_rows:list[dict] = []
        input_layers:list[str] = []
        output_rows:list[dict] = []
        output_layers:list[str] = []
        # 优先 IR 边界；缺失时启发式可能把 TF kernel/hoist 常量误判为输入。
        if dlc_io.get('inputs'):
            model_ins = [t for t in dlc_io['inputs'] if t not in produced]
        else:
            model_ins = sorted(
                t for t in (consumers_by_tensor.keys() - produced)
                if not any(k in t for k in ('weight', 'bias', 'coeff', 'onnx::')))

        if include_input:
            for inp in model_ins:
                display = inp  # 图输入没有 DLC 节点，直接显示原名
                input_layers.append(display)
                input_rows.append({
                    'layer_name': display, 'op_type': 'Input',
                    'entire_cos': 1.0, 'entire_euc': 0.0,
                    'single_cos': 1.0, 'single_euc': 0.0,
                })

                consumers = dict.fromkeys(display_of.get(t, t) for t in consumers_by_tensor.get(inp, []))

                for con in consumers:
                    children_disp.setdefault(display, []).append(con)
                    parents_disp.setdefault(con, []).append(display)

        input_terminals = set(input_layers)
        io_inputs = []
        for inp in model_ins:
            display = display_of.get(inp, inp)
            if inp in input_terminals:
                node = inp
            else:
                node = self._find_io_node(real_rows, display, inp)
            io_inputs.append(self._io_item(inp, inp, node, display))

        # 无 IR 输出边界时，以没有下游消费者的候选作为输出。
        out_set = None
        if dlc_io.get('outputs'):
            out_set = set(dlc_io['outputs'])

        row_by_name = {}

        for row in real_rows:
            row_by_name.setdefault(row['layer_name'], row)

        io_outputs = []
        for c in cands:
            t = c['tensor']
            if out_set is not None:
                if t not in out_set:      # 非 IR 图输出 -> 不画 Output 终端
                    continue
            elif t in children:           # 启发式：有下游消费者 -> 非图输出
                continue

            display = display_of.get(t, t)
            node_name = display
            if display in row_by_name:
                node_name += ' (out)'

            output_layers.append(node_name)
            row = row_by_name.get(display, {})
            output_rows.append({
                'layer_name': node_name, 'op_type': 'Output',
                **{key: row.get(key) for key in
                   self.METRIC_KEYS[:4]},
            })
            children_disp.setdefault(display, []).append(node_name)
            parents_disp.setdefault(node_name, []).append(display)
            io_outputs.append(self._io_item(display, t, node_name, display))

        self._finish_parse(real_rows, children_disp, parents_disp,
                           input_rows, output_rows, input_layers, output_layers,
                           io_inputs=io_inputs, io_outputs=io_outputs)

    # 颜色与几何入口。

    @staticmethod
    def _cos_to_color(cos:float|None, vmin:float=0.8, vmax:float=1.0) -> str:
        """将累积/单层 cosine 相似度映射为红(差)-黄(中)-绿(良)。"""

        if cos is None:
            return '#b0b0b0'

        t = (cos - vmin) / (vmax - vmin)
        t = max(0.0, min(1.0, t))
        # 红(255,69,0) -> 黄(255,215,0) -> 绿(60,179,113)
        if t < 0.5:
            k = t / 0.5
            # 红/黄两端蓝色均为 0，必须保持 b=0；否则会被错误拉高成粉/橙红
            r, g, b = 255, 69 + (215 - 69) * k, 0
        else:
            k = (t - 0.5) / 0.5
            r, g, b = 255 + (60 - 255) * k, 215 + (179 - 215) * k, 0 + (113 - 0) * k

        return f'#{int(r):02x}{int(g):02x}{int(b):02x}'

    def _op_color(self, op_type:str|None) -> str:
        """返回该算子类型在 Netron 中对应的类别颜色。"""

        category = self.OP_CATEGORY.get(op_type or '', '')

        return self.CATEGORY_COLORS.get(category, self.DEFAULT_COLOR)

    def _euc_to_color(self, euc:float|None) -> str:
        """欧氏距离映射为绿→黄→红，范围中点起为纯红（cos≤0.8）。"""

        if euc is None:
            return '#b0b0b0'

        span = self.euc_color_max - self.euc_color_min
        if span <= 0:
            t = 0.0
        else:
            t = (euc - self.euc_color_min) / span

        return self._cos_to_color(1.0 - max(0.0, min(1.0, t)) * 0.4)

    @staticmethod
    def _text_color_for(bg:str) -> str:
        """浅背景用灰黑文字，深背景用白色（BT.709 相对亮度）。"""

        bg = bg.lstrip('#')
        if len(bg) != 6:
            return '#fff'

        r, g, b = int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16)
        # 相对亮度 (ITU-R BT.709)
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if lum > 140:
            return '#333333'

        return '#fff'

    def _layout_engine(self) -> NetronGraphLayout:
        return NetronGraphLayout(self.layer_row, self.children, self.parents,
                                 node_width=self.NODE_WIDTH, node_height=self.NODE_HEIGHT,
                                 node_sep=self.node_sep, edge_sep=self.edge_sep, rank_sep=self.rank_sep)

    def _layers(self) -> dict[str, int]:
        return self._layout_engine()._layers()

    def _compute_layout(self, depth:dict[str, int]):
        return self._layout_engine()._compute_layout(depth)

    _intersect_rect = staticmethod(NetronGraphLayout._intersect_rect)
    _netron_curve_path = staticmethod(NetronGraphLayout._netron_curve_path)

    # 节点图像与单文件报告。

    @staticmethod
    def _fmt5(value:float|None) -> str:
        """五位有效数字，整数和科学计数法尾数至少保留一位小数。"""

        if value is None:
            return '—'

        mantissa, separator, exponent = f'{value:.5g}'.partition('e')
        if '.' not in mantissa:
            mantissa += '.0'

        return mantissa + separator + exponent

    def _svg_node(self, op:str, row:dict) -> str:
        """生成节点内部 SVG 片段（外层 g 与位置由 render 注入）。"""

        width, height = int(self.NODE_WIDTH), int(self.NODE_HEIGHT)
        top_fill = self._op_color(op)
        top_text = self._text_color_for(top_fill)
        svg = [
            f'<rect x="0" y="0" width="{width}" height="34" fill="{top_fill}" clip-path="url(#node-clip)"/>',
            f'<text x="{width/2}" y="24" font-family="Arial" font-size="16" fill="{top_text}" '
            f'text-anchor="middle" font-weight="bold">{html.escape(op)}</text>',
            f'<rect x="0" y="34" width="{width}" height="52" fill="#fff" clip-path="url(#node-clip)"/>',
            f'<line x1="{width//2}" y1="39" x2="{width//2}" y2="81" stroke="#edf1f5"/>',
        ]

        for metric, left, right, color in [('cos', 8, 82, self._cos_to_color(row.get('entire_cos'))),
                                           ('euc', 98, 172, self._euc_to_color(row.get('entire_euc')))]:
            svg.extend([
                f'<text x="{left}" y="44" font-family="Arial" font-size="8.5" '
                f'fill="#7c8b9d">entire {metric}</text>',
                f'<rect class="accuracy-color" data-key="entire_{metric}" '
                f'x="{left-3}" y="48" width="80" height="21" rx="3" fill="{color}"/>',
                f'<text x="{left}" y="79" font-family="Arial" font-size="8.5" '
                'fill="#7c8b9d">single</text>',
            ])

            for stage, y, size, limit, small, weight, fill, missing in [
                    ('entire', 64, 17, 8, 12, '600', '#17251f', '#34465c'),
                    ('single', 79, 9.5, 9, 8, '400', '#34465c', '#9aa5b4')]:
                key = f'{stage}_{metric}'
                value = row.get(key)
                label = self._fmt5(value)
                if value is None:
                    fill = missing

                if len(label) > limit:
                    size = small

                svg.append(f'<text class="accuracy-value" data-key="{key}" x="{right}" y="{y}" '
                           f'text-anchor="end" font-family="Consolas,monospace" font-size="{size}" '
                           f'font-weight="{weight}" fill="{fill}">{html.escape(label)}</text>')

        svg.append(f'<rect x="0.5" y="0.5" width="{width-1}" height="{height-1}" rx="12" ry="12" '
                   'fill="none" stroke="#94a3b8" stroke-width="1"/>')

        return ''.join(svg)

    def _build_edge_paths(self, real_pos:dict, dummy_pos:dict, edge_routes:dict, *,
                          layout:NetronGraphLayout|None=None) -> list:
        """给有序几何点列附加精度颜色和原 tooltip，保留旧私有返回契约。"""

        if layout is None:
            layout = self._layout_engine()

        paths = []

        for source, target, points in layout.edge_points(real_pos, dummy_pos, edge_routes):
            color = self._cos_to_color(self.layer_row[source].get('entire_cos'))
            value = self.layer_row[target].get('entire_cos')
            title = f'{source} -> {target}'
            if value is not None:
                title += f'\nentire_cos={value:.6f}'

            paths.append((points, color, title))

        return paths

    def render(self, show:bool=True) -> str:
        """
        生成单文件交互报告，节点布局及连接路径保持原有算法。
        """

        layout = self._layout_engine()
        real_pos, dummy_pos, edge_routes = {}, {}, {}

        if self.layer_row:
            depth = layout._layers()

            if depth:
                real_pos, dummy_pos, edge_routes, _ = layout._compute_layout(depth)

        paths = self._build_edge_paths(real_pos, dummy_pos, edge_routes, layout=layout)
        node_w, node_h = self.NODE_WIDTH, self.NODE_HEIGHT
        all_xs = [p[0] for p in real_pos.values()] + [p[0] for p in dummy_pos.values()]
        all_ys = [p[1] for p in real_pos.values()] + [p[1] for p in dummy_pos.values()]
        bounds = [min(all_xs, default=0) - node_w / 2,
                  max(all_xs, default=0) + node_w / 2,
                  min(all_ys, default=0) - node_h / 2,
                  max(all_ys, default=0) + node_h / 2]

        edges_svg = ''.join(
            f'<path d="{self._netron_curve_path(points)}" fill="none" stroke="{color}" '
            'stroke-width="1.6" marker-end="url(#arrow)"/>' for points, color, _ in paths)
        rows, nodes_svg = [], []

        for name in sorted(self.layer_row, key=self.node_order.__getitem__):
            row = self.layer_row[name]
            node_body = self._svg_node(row.get('op_type', '?'), row)
            x, y = real_pos[name]
            left, top = x - node_w / 2, y - node_h / 2
            nodes_svg.append(
                f'<g class="node" data-i="{len(rows)}" data-x="{left:.1f}" data-y="{top:.1f}" '
                f'data-w="{node_w:g}" data-h="{node_h:g}" '
                f'transform="translate({left:.1f} {top:.1f})">{node_body}</g>')

            rows.append(dict(row, parents=self.parents.get(name, []), children=self.children.get(name, [])))

        svg = (
            '<svg id="svg" tabindex="0" aria-label="精度计算图" preserveAspectRatio="xMidYMid meet">\n'
            '<defs><clipPath id="node-clip">'
            f'<rect x="0" y="0" width="{node_w:g}" height="{node_h:g}" rx="12" ry="12"/>'
            '</clipPath><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#666"/></marker></defs>\n'
            '<g id="pan-layer">' + edges_svg + ''.join(nodes_svg) + '</g></svg>')
        payload = dict(rows=rows, title=self.title, edges=len(paths), bounds=bounds,
                       euc_range=[self.euc_color_min, self.euc_color_max],
                       pan_speed=self.pan_speed, io=self.io, tensor_viz=self.tensor_viz)
        encoded = json.dumps(payload, ensure_ascii=False, default=float,
                             allow_nan=False).replace('<', '\\u003c')
        parts = {'__TITLE__': html.escape(self.title), '__PAYLOAD__': encoded, '__SVG__': svg}


        REPORT_TEMPLATE_PATH = Path(__file__).with_name('accuracy_report_template.html')
        report_template = REPORT_TEMPLATE_PATH.read_text(encoding='utf-8')

        document = re.sub(r'__TITLE__|__PAYLOAD__|__SVG__', lambda match: parts[match[0]], report_template)
        
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(document, encoding='utf-8')
        print(f'[AccuracyGraph] Network analysis HTML saved to: {self.output_path}.')

        if show is True:
            import webbrowser
            webbrowser.open(self.output_path.resolve().as_uri())

        return str(self.output_path)

