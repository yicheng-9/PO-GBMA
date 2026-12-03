"""读取 GRASP .cut 文件并画 PO 方向图对比曲线。"""
import numpy as np
import matplotlib.pyplot as plt
import os


def load_cut_file(file_path='PO.cut'):
    """
    从 .cut 文件中读取远场方向图数据（标准 GRASP 格式）
    返回: list[dict], 每个 dict 包含 'theta', 'gain_dbi', 'phi'
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()

    cuts = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('Field data in cuts'):
            i += 1
            param_line = lines[i].split()
            start_angle = float(param_line[0])
            step = float(param_line[1])
            num_points = int(param_line[2])
            phi_angle = float(param_line[3])

            theta = np.linspace(start_angle, start_angle + (num_points - 1) * step, num_points)

            data = []
            for j in range(i + 1, i + 1 + num_points):
                values = lines[j].split()
                if len(values) >= 4:
                    ex_real = float(values[0])
                    ex_imag = float(values[1])
                    ey_real = float(values[2])
                    ey_imag = float(values[3])
                    magnitude_squared = ex_real**2 + ex_imag**2 + ey_real**2 + ey_imag**2
                    data.append(magnitude_squared)

            data = np.array(data)

            # 与原始 plotdirectory.py 保持一致：avg_power = 1.0，不做总功率归一化
            avg_power = 1.0
            gain_dbi = 10 * np.log10(data / avg_power)

            cuts.append({
                'theta': theta,
                'gain_dbi': gain_dbi,
                'phi': phi_angle
            })
            i += num_points + 1
        else:
            i += 1

    return cuts


def plot_cut_files(file_list, labels=None, title="方向图对比", linestyles=None, xlabel="θ (度)", ylabel="方向性系数 (dBi)",
                   xlim=None, ylim=None, save_path=None, show=True,
                   db_shifts=None, colors=None):
    """
    读取一个或多个 .cut 文件并绘制方向图曲线。
    :param file_list: 文件名列表（str 或 list of str）
    :param labels: 曲线标签列表（与 file_list 长度相同），若为 None 则使用文件名
    :param linestyles: 线型列表（与 file_list 长度相同），默认全实线
    :param db_shifts: **每条曲线的 dB 加减量**（与 file_list 长度相同），
                      例如 +2.5 表示该曲线整体抬 2.5 dB，-1.2 表示压低 1.2 dB。
                      None 或标量均可（标量则对所有曲线施加同一偏移）。
    :param colors: 颜色列表（与 file_list 长度相同），None 则用 matplotlib 默认循环
    :param title: 图标题
    :param xlabel: x轴标签
    :param ylabel: y轴标签
    :param xlim: (xmin, xmax) 或 None
    :param ylim: (ymin, ymax) 或 None
    :param save_path: 保存图片路径（如 'figure.png'），None 则不保存
    :param show: 是否显示图形
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    if isinstance(file_list, str):
        file_list = [file_list]
    n = len(file_list)

    if labels is None:
        labels = [os.path.splitext(os.path.basename(f))[0] for f in file_list]
    elif len(labels) != n:
        raise ValueError("labels 长度必须与 file_list 相同")

    if db_shifts is None:
        db_shifts = [0.0] * n
    elif np.isscalar(db_shifts):
        db_shifts = [float(db_shifts)] * n
    elif len(db_shifts) != n:
        raise ValueError("db_shifts 长度必须与 file_list 相同")

    if linestyles is None:
        linestyles = ['-'] * n          # 默认全部实线
    elif len(linestyles) != n:
        raise ValueError("linestyles 长度必须与 file_list 相同")

    if colors is None:
        colors = [None] * n
    elif len(colors) != n:
        raise ValueError("colors 长度必须与 file_list 相同")

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(10, 6))

    for idx, (fname, label) in enumerate(zip(file_list, labels)):
        cuts = load_cut_file(fname)
        if not cuts:
            print(f"警告: {fname} 中未找到有效数据")
            continue
        # 取第一个切面（若包含多个，通常第一个是 φ=0°）
        cut = cuts[0]
        shift = float(db_shifts[idx])
        gain = cut['gain_dbi'] + shift
        plt.plot(cut['theta'], gain, label=label, linewidth=1.5,
                 linestyle=linestyles[idx], color=colors[idx])
        tag = f"  {shift:+.2f} dB" if shift != 0.0 else ""
        print(f"已加载 {fname:<18} (φ={cut['phi']:g}°)  "
              f"峰值 {np.max(cut['gain_dbi']):8.3f} dBi"
              f"{'  → {:8.3f} dBi'.format(np.max(gain)) if shift else ''}{tag}")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    if xlim:
        plt.xlim(xlim)
    if ylim:
        plt.ylim(ylim)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图片已保存至 {save_path}")

    if show:
        

        ax = plt.gca()
        # ax.xaxis.set_major_locator(MultipleLocator(5))   # 主刻度间隔 5
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))   # 次刻度间隔 1
        ax.grid(True, axis='x', which='minor', linestyle=':', alpha=0.5) 
        plt.show()

# >>> 要画哪些曲线、各自的 dB 加减，全部在下面的 CURVES 表里改 <<<
if __name__ == "__main__":
    font_size = 17
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = font_size                 # 基础字体大小
    plt.rcParams['axes.titlesize'] = font_size + 2        # 标题稍大
    plt.rcParams['axes.labelsize'] = font_size            # 轴标签
    plt.rcParams['xtick.labelsize'] = font_size - 2       # x轴刻度
    plt.rcParams['ytick.labelsize'] = font_size - 2       # y轴刻度
    plt.rcParams['legend.fontsize'] = font_size - 2       # 图例

    # =====================================================================
    # 曲线表：每行 (文件, 是否显示, 图例, dB 加减, 线型 [, 颜色])
    #
    #   想隐藏某条  → 把第 2 项改成 False（文件留着，不用删）
    #   想抬/压某条 → 改第 4 项，例如 +2.5 / -1.2（单位 dB，作用在 dBi 结果上）
    #   文件不存在  → 自动跳过并提示，不会报错
    #   颜色不写    → matplotlib 自动配色
    #   想画别的 .cut 直接照格式加一行
    # =====================================================================
    CURVES = [
        # 文件                   显示   图例                       dB加减   线型
        # ('PO_CO_phi0.cut',      True,  '主极化 (φ=0°)',              0.0,   '-'),
        # ('PO_CX_phi0.cut',      True, '交叉极化 (φ=0°)',   0.0,   '-.'),

        # ('PO_CO_phi45.cut',     True, '主极化 (φ=45°)',             0.0,   '--'),
        # # ('PO_CO_phi90.cut',             True, '主90',                0.0,   '-'),

        # ('PO_CX_phi45.cut',     True,  '交叉极化 (φ=45°)',           0.0,   '-'),
        # ('PO_CX_phi90.cut',             True, '交叉90',                0.0,   ':'),

        #FPO
          
        ('FPO_CO_phi0.cut',      True,  'fpo主极化 (φ=0°)',              0.0,   '-'),

        # ('FPO_CO_phi45.cut',     True, 'fpo主极化 (φ=45°)',             0.0,   '-.'),
        # # ('FPO_CO_phi90.cut',             True, '主90',                0.0,   '-'),
        # ('FPO_CX_phi0.cut',      True, 'fpo交叉极化 (φ=0°)',   0.0,   '-.'),

        # ('FPO_CX_phi45.cut',     True,  'fpo交叉极化 (φ=45°)',           0.0,   '--'),
        # ('FPO_CX_phi90.cut',             True, 'fpo交叉90',                0.0,   ':'),


        #GBMA
          
        # ('GBMA_CO_phi0.cut',      True,  'gbma主极化 (φ=0°)',              0.0,   '-'),

        # # ('GBMA_CO_phi45.cut',     True, 'gbma主极化 (φ=45°)',             0.0,   '-.'),
        # # ('GBMA_CO_phi90.cut',             True, 'gbma主90',                0.0,   '-'),
        # ('GBMA_CX_phi0.cut',      True, 'gbma交叉极化',   0.0,   '-.'),
        # ('GBMA_CX_phi45.cut',     True,  'gbma交叉极化 (φ=45°)',           0.0,   '--'),
        # # ('GBMA_CX_phi90.cut',             True, 'gbma交叉90',                0.0,   ':'),


        #GBMA
          
        ('FPO_GBMA_CO_phi0.cut',      True,  'gbma主极化 (φ=0°)',              0.0,   '-'),

        # ('FPO_GBMA_CO_phi45.cut',     True, 'gbma主极化 (φ=45°)',             0.0,   '-.'),
        # ('FPO_GBMA_CO_phi90.cut',             True, 'gbma主90',                0.0,   '-'),
        # ('FPO_GBMA_CX_phi0.cut',      True, 'gbma交叉极化 (φ=0°)',   0.0,   '-.'),
        # ('FPO_GBMA_CX_phi45.cut',     True,  'gbma交叉极化 (φ=45°)',           0.0,   '--'),
        # ('FPO_GBMA_CX_phi90.cut',             True, 'gbma交叉90',                0.0,   ':'),

        # AP
        # ('AP_CO_phi0.cut',      True,  '主极化 (φ=0°)',              0.0,   '-'),
        

        # ('AP_CO_phi45.cut',     True, '主极化 (φ=45°)',             0.0,   '-.'),
        # # ('AP_CO_phi90.cut',             True, '主90',                0.0,   '-'),
        ('AP_CX_phi0.cut',      True, '交叉极化 (φ=0°)',   0.0,   '-.'),

        ('AP_CX_phi45.cut',     True,  '交叉极化 (φ=45°)',           0.0,   '-'),
        # ('AP_CX_phi90.cut',             True, '交叉90',                0.0,   ':'),

        # ('grasp.cut',      True,  'grasp(φ=0°)',              0.0,   '-'),

        #双反射
         ('Dual_FPO_CO_phi0.cut',      True, '双反fpo',   0.0,   '-.'),
          ('Dual_FPO_GBMA_CO_phi0.cut',      True, '双反gbma (φ=0°)',   0.0,   '-.'),
#

    ]

    # ---- 图面设置 ----
    TITLE = '抛物面天线 PO 方向图：主极化 / 交叉极化'
    XLIM = None          # None = 按数据自动；也可写死如 (-10, 10)
    # 交叉极化常在 -40 dBi 以下、对称面上甚至是 -100 dBi 的数值零，
    # 不限制 y 轴会把主极化曲线压成一条线，所以这里给一个窗口。
    YLIM = (-70, 45)
    SAVE_PATH = 'pattern_comparison.png'

    files, labels, styles, shifts, colors = [], [], [], [], []
    for row in CURVES:
        fname, shown, label, dbshift, style = row[:5]
        color = row[5] if len(row) > 5 else None
        if not shown:
            print(f"跳过（已关闭）: {fname}")
            continue
        if not os.path.exists(fname):
            print(f"跳过（文件不存在）: {fname}")
            continue
        files.append(fname)
        labels.append(label)
        styles.append(style)
        shifts.append(dbshift)
        colors.append(color)

    if not files:
        raise SystemExit("CURVES 里没有任何可画且存在的 .cut 文件")

    plot_cut_files(
        file_list=files,
        labels=labels,
        linestyles=styles,
        db_shifts=shifts,
        colors=colors,
        title=TITLE,
        # xlim=XLIM,
        xlim=(0,30),

        ylim=YLIM,
        # ylim=(-30,45),

        save_path=SAVE_PATH,
        # 批处理/自动化：设 NO_SHOW=1 可跳过弹窗，避免 plt.show() 阻塞而不返回
        # （plt.show() 会进入 GUI 消息循环，前台运行会占死所在终端）
        show=not os.environ.get('NO_SHOW')
    )
