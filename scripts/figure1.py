import json
import random
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = REPO_ROOT / "figures" / "figure1"
SENT_ID = "en-ja-009"
SUBSAMPLE_SEED = 0
SAMPLE_FRACTION = 0.1
MARKER_SIZE = 0.5
PLOT_WIDTH = r"0.92\linewidth"

PANEL_LAYOUTS = {
    "gold.tex": {
        "show_x_ticklabels": True,
        "show_y_ticklabels": True,
        "show_english_label": True,
        "show_japanese_label": True,
    },
    "simalign_argmax.tex": {
        "show_x_ticklabels": True,
        "show_y_ticklabels": False,
        "show_english_label": False,
        "show_japanese_label": False,
    },
    "mdpalign.tex": {
        "show_x_ticklabels": True,
        "show_y_ticklabels": True,
        "show_english_label": True,
        "show_japanese_label": True,
    },
    "ctfalign.tex": {
        "show_x_ticklabels": True,
        "show_y_ticklabels": False,
        "show_english_label": False,
        "show_japanese_label": False,
    },
}

GOLD_PATH = REPO_ROOT / "data" / "documents" / "en-ja" / "test.json"
SOURCES = [
    (
        GOLD_PATH,
        "gold.tex",
    ),
    (
        REPO_ROOT
        / "preds"
        / "simalign-argmax_mask=ctfalign_k=8.0"
        / "Qwen3-Embedding-4B"
        / "20"
        / "documents"
        / "en-ja"
        / "test.json",
        "ctfalign.tex",
    ),
    (
        REPO_ROOT
        / "preds"
        / "simalign-argmax_mask=mdpalign_fuzzy_k=150.0"
        / "Qwen3-Embedding-4B"
        / "20"
        / "documents"
        / "en-ja"
        / "test.json",
        "mdpalign.tex",
    ),
    (
        REPO_ROOT
        / "preds"
        / "simalign-argmax"
        / "Qwen3-Embedding-4B"
        / "20"
        / "documents"
        / "en-ja"
        / "test.json",
        "simalign_argmax.tex",
    ),
]


def load_document(path: Path, sent_id: str) -> dict:
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sent_id") == sent_id:
                return row
    raise ValueError(f"Document {sent_id!r} not found in {path}")


def parse_alignment_string(alignment_string: str | None) -> list[tuple[int, int]]:
    if not alignment_string:
        return []
    pairs = []
    for token in alignment_string.split():
        source, target = token.split("-")
        pairs.append((int(source), int(target)))
    return pairs


def parse_alignments(row: dict) -> list[tuple[int, int]]:
    predicted = row.get("pred_align")
    if isinstance(predicted, list):
        return [(int(source), int(target)) for source, target in predicted]
    return parse_alignment_string(row.get("sure_align"))


def filter_to_window(
    pairs: list[tuple[int, int]] | set[tuple[int, int]],
    n_english: int,
    n_japanese: int,
) -> list[tuple[int, int]]:
    return [
        (source, target)
        for source, target in pairs
        if 0 <= source < n_english and 0 <= target < n_japanese
    ]


def subsample_pairs(
    pairs: list[tuple[int, int]],
    fraction: float,
    random_generator: random.Random,
) -> list[tuple[int, int]]:
    sequence = sorted(pairs)
    if fraction >= 1.0 or not sequence:
        return sequence
    sample_size = max(1, round(len(sequence) * fraction))
    sample_size = min(sample_size, len(sequence))
    return random_generator.sample(sequence, sample_size)


def format_tick_label(value: int) -> str:
    if value == 0:
        return "0"
    if value % 1000 == 0:
        return f"{value // 1000}k"
    return str(value)


def axis_ticks(max_value: int, step: int = 1000) -> tuple[str, str]:
    tick_values = list(range(0, max_value + 1, step))
    ticks = "{" + ",".join(str(value) for value in tick_values) + "}"
    labels = "{" + ",".join(format_tick_label(value) for value in tick_values) + "}"
    return ticks, labels


def inline_axis_label_nodes(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    show_english_label: bool,
    show_japanese_label: bool,
) -> str:
    if not show_english_label and not show_japanese_label:
        return ""
    x_range = xmax - xmin
    y_range = ymax - ymin
    nodes = []
    if show_english_label:
        english_x = xmin + 0.075 * x_range
        english_y = (ymin + ymax) / 2
        nodes.append(
            f"  \\node[anchor=center, "
            f"font={{\\scriptsize\\sffamily\\bfseries}}, "
            f"rotate=90] "
            f"at (axis cs:{english_x:g},{english_y:g}) {{English doc}};"
        )
    if show_japanese_label:
        japanese_x = xmin + 0.46 * x_range
        japanese_y = ymax - 0.02 * y_range
        nodes.append(
            f"  \\node[anchor=south, inner sep=1.5pt, "
            f"font={{\\scriptsize\\sffamily\\bfseries}}] "
            f"at (axis cs:{japanese_x:g},{japanese_y:g}) {{Japanese doc}};"
        )
    return "\n".join(nodes) + "\n"


def tick_axis_options(
    show_ticklabels: bool,
    tick: str,
    ticklabels: str,
    axis: str,
) -> str:
    if show_ticklabels:
        return f"  {axis}tick={tick},\n  {axis}ticklabels={ticklabels},\n"
    return (
        f"  {axis}tick=\\empty,\n"
        f"  {axis}ticklabels={{}},\n"
        f"  {axis}majorticks=false,\n"
    )


def format_coordinates(pairs: list[tuple[int, int]]) -> str:
    tokens = [f"({target},{source})" for source, target in pairs]
    lines = []
    for start in range(0, len(tokens), 8):
        lines.append("      " + " ".join(tokens[start:start + 8]))
    return "\n".join(lines)


def tikz_addplot(pairs: list[tuple[int, int]], color_name: str, mark_size: float) -> str:
    if not pairs:
        return ""
    coordinates = format_coordinates(pairs)
    return (
        f"  \\addplot[\n"
        f"    only marks,\n"
        f"    mark=square*,\n"
        f"    mark size={mark_size:g}pt,\n"
        f"    color={color_name},\n"
        f"    fill={color_name},\n"
        f"  ] coordinates {{\n"
        f"{coordinates}\n"
        f"  }};\n"
    )


def write_tikz(
    row: dict,
    pairs: list[tuple[int, int]],
    outfile: Path,
    gold_pairs: set[tuple[int, int]],
    is_gold: bool,
    panel_layout: dict,
    random_generator: random.Random,
) -> None:
    n_english = len(row["text_a"].split())
    n_japanese = len(row["text_b"].split())
    pairs = filter_to_window(pairs, n_english, n_japanese)
    gold_in_window = set(filter_to_window(gold_pairs, n_english, n_japanese))

    if is_gold:
        scatter_groups = [(pairs, "mygray")]
    else:
        predicted_set = set(pairs)
        false_negatives = [pair for pair in gold_in_window if pair not in predicted_set]
        false_positives = [pair for pair in pairs if pair not in gold_pairs]
        true_positives = [pair for pair in pairs if pair in gold_pairs]
        scatter_groups = [
            (false_negatives, "mylightorange"),
            (false_positives, "myorange"),
            (true_positives, "mypurple"),
        ]

    plots = []
    for group, color_name in scatter_groups:
        sampled = subsample_pairs(group, SAMPLE_FRACTION, random_generator)
        plots.append(tikz_addplot(sampled, color_name, MARKER_SIZE))
    plots_tex = "".join(plots)

    xmin = -0.5
    xmax = n_japanese - 0.5
    ymin = -0.5
    ymax = n_english - 0.5
    xtick, xticklabels = axis_ticks(n_japanese)
    ytick, yticklabels = axis_ticks(n_english)
    x_axis_options = tick_axis_options(
        panel_layout["show_x_ticklabels"], xtick, xticklabels, "x",
    )
    y_axis_options = tick_axis_options(
        panel_layout["show_y_ticklabels"], ytick, yticklabels, "y",
    )
    label_nodes = inline_axis_label_nodes(
        xmin,
        xmax,
        ymin,
        ymax,
        panel_layout["show_english_label"],
        panel_layout["show_japanese_label"],
    )

    tex = f"""\
% Auto-generated by scripts/figure1.py
% Requires: \\usepackage{{tikz,pgfplots}} \\pgfplotsset{{compat=1.18}}
% Colors (mygray, mypurple, mylightorange, myorange) are defined in acl_latex.tex.
\\begin{{tikzpicture}}[trim axis left, trim axis right]
\\begin{{axis}}[
  width={PLOT_WIDTH},
  scale only axis,
  axis equal image,
  axis background/.style={{fill=black!2}},
  xmin={xmin:g},
  xmax={xmax:g},
  ymin={ymin:g},
  ymax={ymax:g},
  y dir=reverse,
{x_axis_options}{y_axis_options}  tick label style={{
    font={{\\scriptsize\\sffamily}},
    inner sep=0.5pt,
  }},
  tick align=outside,
  xtick pos=bottom,
  ytick pos=left,
  enlargelimits=false,
  clip=true,
]
{plots_tex}{label_nodes}\\end{{axis}}
\\end{{tikzpicture}}
"""
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text(tex, encoding="utf-8")
    print(f"Saved: {outfile}")


def main():
    gold_row = load_document(GOLD_PATH, SENT_ID)
    gold_pairs = set(parse_alignment_string(gold_row.get("sure_align")))
    random_generator = random.Random(SUBSAMPLE_SEED)

    for path, filename in SOURCES:
        row = load_document(path, SENT_ID)
        pairs = parse_alignments(row)
        write_tikz(
            row,
            pairs,
            OUTPUT_DIRECTORY / filename,
            gold_pairs,
            is_gold=path == GOLD_PATH,
            panel_layout=PANEL_LAYOUTS[filename],
            random_generator=random_generator,
        )


if __name__ == "__main__":
    main()
